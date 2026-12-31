// Copyright 2026 the Ferment Authors
// SPDX-License-Identifier: Apache-2.0

//! Ferment patch: the host side of Masonry's `External` placeholders.
//!
//! A widget painted as [`PaintLayerMode::External`] leaves its border box to a
//! native layer that sits *under* the window's own layer. The window's scene
//! keeps painter order around it: everything painted before the placeholder is
//! cleared there (a transparent hole), everything painted after it — the
//! widget's children, later siblings, menus — stays on top.
//!
//! An *overlay* placeholder (the app gives an [`OverlaySource`] for it) keeps
//! the window's pixels instead: its native layer sits *over* the window's
//! layer, shows a line Core Animation moves by itself, and is masked where
//! Masonry's upper layers (menus, tooltips) cover it.
//!
//! [`PaintLayerMode::External`]: masonry_core::core::PaintLayerMode::External
use masonry_core::app::{VisualLayer, VisualLayerKind};
use masonry_core::core::WidgetId;
use masonry_core::imaging::record::Scene;
use masonry_core::imaging::{ClipRef, Composite, GeometryRef, GroupRef, Painter};
use masonry_core::kurbo::{Affine, Rect};
use masonry_core::peniko::{BlendMode, Color, Compose, Fill, Mix};
use masonry_imaging::Layer as ImagingLayer;

/// Windows: the application asked for native layers, and no window failed to
/// give them.
#[cfg(target_os = "windows")]
static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Realize `External` placeholders as native layers, from the first window on;
/// whether this platform can. On Windows every window then draws with DX12
/// into a DirectComposition tree; without this call it draws as before. Where
/// that fails, [`enabled`] turns false and windows draw as before.
pub fn enable() -> bool {
    #[cfg(target_os = "windows")]
    ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
    enabled()
}

/// Whether placeholders become native layers. Where they do not, a widget must
/// not paint as `External`.
pub fn enabled() -> bool {
    #[cfg(target_os = "windows")]
    return ENABLED.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(target_os = "windows"))]
    return cfg!(target_os = "macos");
}

#[cfg(target_os = "windows")]
pub(crate) fn give_up() {
    ENABLED.store(false, std::sync::atomic::Ordering::Relaxed);
}

/// The scale and offset of a picture of `picture` pixels that fill a layer of
/// `size` pixels with its part `contents` (`[x, y, width, height]` in unit
/// coordinates). Core Animation does this by itself.
pub fn picture_transform(size: [f64; 2], contents: [f64; 4], picture: [u32; 2]) -> Affine {
    let [x, y, width, height] = contents;
    let [w, h] = picture.map(|side| f64::from(side.max(1)));
    let scale = [
        size[0] / (w * width.max(1e-6)),
        size[1] / (h * height.max(1e-6)),
    ];
    Affine::new([
        scale[0],
        0.,
        0.,
        scale[1],
        -x * w * scale[0],
        -y * h * scale[1],
    ])
}

/// What `occluders` leave of `bounds`, as rectangles from top to bottom: bands
/// between the occluders' edges, with equal neighbours joined. DirectComposition
/// clips a visual to one rectangle, so an overlay shows in each of these.
pub fn uncovered(bounds: Rect, occluders: &[Rect]) -> Vec<Rect> {
    let covered: Vec<Rect> = occluders
        .iter()
        .map(|occluder| occluder.intersect(bounds))
        .filter(|rect| rect.area() > 0.)
        .collect();
    let mut edges: Vec<f64> = covered
        .iter()
        .flat_map(|rect| [rect.y0, rect.y1])
        .chain([bounds.y0, bounds.y1])
        .collect();
    edges.sort_by(f64::total_cmp);
    edges.dedup();
    let mut free: Vec<Rect> = Vec::new();
    for band in edges.windows(2) {
        let (top, bottom) = (band[0], band[1]);
        let mut cuts: Vec<Rect> = covered
            .iter()
            .filter(|rect| rect.y0 <= top && rect.y1 >= bottom)
            .copied()
            .collect();
        cuts.sort_by(|a, b| a.x0.total_cmp(&b.x0));
        let mut left = bounds.x0;
        for (start, end) in cuts
            .iter()
            .map(|cut| (cut.x0, cut.x1))
            .chain([(bounds.x1, bounds.x1)])
        {
            if start > left {
                let above = free
                    .iter_mut()
                    .find(|rect| (rect.x0, rect.x1, rect.y1) == (left, start, top));
                match above {
                    Some(rect) => rect.y1 = bottom,
                    None => free.push(Rect::new(left, top, start, bottom)),
                }
            }
            left = left.max(end);
        }
    }
    free
}

/// A placeholder of the frame: which widget, and where in window coordinates
/// (logical pixels) its native layer goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placeholder {
    /// The widget painted as `External`.
    pub widget_id: WidgetId,
    /// Its border box in window coordinates (logical pixels).
    pub bounds: Rect,
    /// Its native layer goes over the window's layer, and no hole is cut.
    pub above: bool,
}

/// What an overlay layer shows: one vertical line, staying or moving at a
/// constant speed. Core Animation moves it on every display frame, so the
/// window does not redraw for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlayLine {
    /// The line's left edge from the layer's left, in logical pixels, at `at`.
    pub x: f64,
    /// When the line was at `x`.
    pub at: std::time::Instant,
    /// Logical pixels per second; zero for a line that stays.
    pub speed: f64,
    /// Width in logical pixels.
    pub width: f64,
    /// sRGB, straight alpha.
    pub color: [f32; 4],
}

/// The content of an overlay layer. The host reads it whenever the event
/// loop is about to wait and applies a new generation.
pub trait OverlaySource: Send + Sync {
    /// A generation that changes with the line, and the line (`None`: none).
    fn line(&self) -> (u64, Option<OverlayLine>);
}

/// A scene that clears `bounds` (layer-local) to transparent, whatever was
/// painted there before. Destination-out with an opaque fill: Vello applies a
/// clip's coverage to the source, so outside the box (no coverage) the
/// destination stays; `Clear` would wipe whole tiles.
pub fn hole(bounds: Rect) -> Scene {
    let mut scene = Scene::new();
    let mut painter = Painter::new(&mut scene);
    let group = GroupRef {
        clip: Some(ClipRef::Fill {
            transform: Affine::IDENTITY,
            shape: GeometryRef::Rect(bounds),
            fill_rule: Fill::NonZero,
        }),
        composite: Composite::new(BlendMode::new(Mix::Normal, Compose::DestOut), 1.0),
        ..GroupRef::new()
    };
    painter.with_group(group, |painter| {
        painter.fill_rect(bounds, Color::BLACK);
    });
    scene
}

/// One scene per placeholder of `layers`, in their order: a hole, or nothing
/// for a placeholder whose layer goes `above` the window's.
pub fn holes(layers: &[VisualLayer], above: &dyn Fn(WidgetId) -> bool) -> Vec<Scene> {
    layers
        .iter()
        .filter_map(|layer| match layer.kind {
            VisualLayerKind::External { bounds } => Some(if above(layer.widget_id) {
                Scene::new()
            } else {
                hole(bounds)
            }),
            VisualLayerKind::Scene(_) => None,
        })
        .collect()
}

/// The placeholders of `layers` in window coordinates.
pub fn placeholders(layers: &[VisualLayer], above: &dyn Fn(WidgetId) -> bool) -> Vec<Placeholder> {
    layers
        .iter()
        .filter_map(|layer| match layer.kind {
            VisualLayerKind::External { bounds } => Some(Placeholder {
                widget_id: layer.widget_id,
                bounds: layer.transform.transform_rect_bbox(bounds),
                above: above(layer.widget_id),
            }),
            VisualLayerKind::Scene(_) => None,
        })
        .collect()
}

/// Every layer after the first scene, in painter order, with each placeholder
/// replaced by its hole from [`holes`]. With no placeholders this is the
/// plan's own overlay list.
pub fn overlays<'a>(layers: &'a [VisualLayer], holes: &'a [Scene]) -> Vec<ImagingLayer<'a>> {
    let mut holes = holes.iter();
    let mut seen_root = false;
    layers
        .iter()
        .filter_map(|layer| match &layer.kind {
            VisualLayerKind::Scene(_) if !seen_root => {
                seen_root = true;
                None
            }
            VisualLayerKind::Scene(scene) => Some(ImagingLayer {
                scene,
                transform: layer.transform,
            }),
            VisualLayerKind::External { .. } => holes.next().map(|hole| ImagingLayer {
                scene: hole,
                transform: layer.transform,
            }),
        })
        .collect()
}

/// A native layer the host keeps for one widget painted as `External` (under
/// the window's own layer, or over it for an overlay), reported to
/// [`AppDriver::on_external_layers`].
///
/// [`AppDriver::on_external_layers`]: crate::app::AppDriver::on_external_layers
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalLayer {
    /// The widget painted as `External`.
    pub widget_id: WidgetId,
    /// An overlay: over the window's layer, showing its [`OverlaySource`].
    pub above: bool,
    /// Where the layer is, in window coordinates (logical pixels).
    pub bounds: Rect,
    /// The layer's size in physical pixels: the drawable size to configure.
    pub width: u32,
    /// See [`width`](Self::width).
    pub height: u32,
    /// The window's scale factor when the layer was placed.
    pub scale: f64,
    /// The platform layer to present into.
    pub layer: NativeLayer,
    /// The EDR headroom of the window's screen, kept current by the host.
    pub headroom: ScreenHeadroom,
    /// How often the window's screen shows a new frame, kept current by the
    /// host.
    #[cfg(target_os = "windows")]
    pub refresh_rate: ScreenRefreshRate,
}

/// The refresh rate of the screen a window is on, as the host last read it. A
/// renderer presenting into the window's native layers from another thread
/// reads it here.
#[cfg(target_os = "windows")]
#[derive(Clone, Debug, Default)]
pub struct ScreenRefreshRate(std::sync::Arc<std::sync::atomic::AtomicU32>);

#[cfg(target_os = "windows")]
impl ScreenRefreshRate {
    /// Frames per second; `None` until the host has read a screen.
    pub fn get(&self) -> Option<f64> {
        let millihertz = self.0.load(std::sync::atomic::Ordering::Relaxed);
        (millihertz != 0).then(|| f64::from(millihertz) / 1_000.)
    }

    pub(crate) fn set(&self, millihertz: Option<u32>) {
        self.0.store(
            millihertz.unwrap_or_default(),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// The same window's refresh rate.
#[cfg(target_os = "windows")]
impl PartialEq for ScreenRefreshRate {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The EDR headroom of the screen a window is on, in multiples of SDR white,
/// as the host last read it on the main thread (`NSScreen` answers only
/// there): `(current, potential)`. A renderer presenting into the window's
/// native layers from another thread reads it here. The system raises the
/// current headroom only once a layer asks for EDR.
#[derive(Clone, Default)]
pub struct ScreenHeadroom(std::sync::Arc<std::sync::atomic::AtomicU64>);

impl ScreenHeadroom {
    /// `(current, potential)`; `None` until the host has read a screen.
    pub fn get(&self) -> Option<(f32, f32)> {
        let bits = self.0.load(std::sync::atomic::Ordering::Relaxed);
        (bits != 0).then(|| {
            (
                f32::from_bits((bits >> 32) as u32),
                f32::from_bits(bits as u32),
            )
        })
    }

    #[cfg(target_os = "macos")]
    fn set(&self, current: f32, potential: f32) {
        let bits = (u64::from(current.to_bits()) << 32) | u64::from(potential.to_bits());
        self.0.store(bits, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The same window's headroom.
impl PartialEq for ScreenHeadroom {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for ScreenHeadroom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ScreenHeadroom").field(&self.get()).finish()
    }
}

/// A platform layer: on macOS a `CAMetalLayer` under the window (for wgpu's
/// `SurfaceTargetUnsafe::CoreAnimationLayer`) or a plain `CALayer` over it; on
/// Windows a DirectComposition visual under the window's, with a composition
/// surface handle to present to (for `SurfaceTargetUnsafe::SurfaceHandle`), or
/// visuals over it. Hosts on other platforms do not realize placeholders yet
/// and never report one.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeLayer {
    #[cfg(target_os = "macos")]
    layer: objc2::rc::Retained<objc2_quartz_core::CALayer>,
    /// `None` for an overlay, which the host draws itself.
    #[cfg(target_os = "windows")]
    picture: Option<std::sync::Arc<crate::composition::Picture>>,
}

#[cfg(target_os = "windows")]
impl NativeLayer {
    /// The pixel size a picture's layer is laid out for. A renderer gives its
    /// swap chain the scale from its frames to this size
    /// (`IDXGISwapChain2::SetMatrixTransform`), which Windows applies together
    /// with the next frame.
    pub const PICTURE_SIZE: [u32; 2] = [1024, 1024];

    pub(crate) fn picture(picture: crate::composition::Picture) -> Self {
        Self {
            picture: Some(std::sync::Arc::new(picture)),
        }
    }

    pub(crate) fn overlay() -> Self {
        Self { picture: None }
    }

    pub(crate) fn as_picture(&self) -> Option<&crate::composition::Picture> {
        self.picture.as_deref()
    }

    /// The layer's composition surface handle; null when
    /// [`ExternalLayer::above`]. The handle stays open while a clone of this
    /// value is held, even after the host removes the layer from the window.
    pub fn as_ptr(&self) -> *mut core::ffi::c_void {
        self.as_picture()
            .map_or(std::ptr::null_mut(), crate::composition::Picture::surface)
    }

    /// Show only `[x, y, width, height]` of the layer's content, as on macOS.
    pub fn set_contents_rect(&self, contents: [f64; 4]) {
        if let Some(picture) = self.as_picture() {
            picture.set_contents(contents);
        }
    }

    /// Lay the layer out for frames of this pixel size in place of
    /// [`PICTURE_SIZE`](Self::PICTURE_SIZE), for a renderer whose swap chain
    /// takes no scale. It can reach the screen a refresh before or after the
    /// frame. Any thread.
    pub fn set_picture_size(&self, width: u32, height: u32) {
        if let Some(picture) = self.as_picture() {
            picture.set_picture_size(width, height);
        }
    }

    /// Nothing can be presented into this layer: the app draws its pictures in
    /// its windows from now on, see [`AppDriver::on_native_layers_lost`]. Any
    /// thread.
    ///
    /// [`AppDriver::on_native_layers_lost`]: crate::app::AppDriver::on_native_layers_lost
    pub fn refuse(&self) {
        if let Some(picture) = self.as_picture() {
            picture.refuse();
        }
    }
}

#[cfg(target_os = "macos")]
impl NativeLayer {
    /// The layer's pointer (a `CAMetalLayer` unless [`ExternalLayer::above`]).
    /// The layer stays alive while a clone of this value is held, even after
    /// the host removes it from the window.
    pub fn as_ptr(&self) -> *mut core::ffi::c_void {
        objc2::rc::Retained::as_ptr(&self.layer).cast_mut().cast()
    }

    /// Show only `[x, y, width, height]` of the layer's content, in unit
    /// coordinates of the content, scaled to the layer's bounds (Core
    /// Animation's `contentsRect`): a picture cropped to fill its place.
    /// `[0, 0, 1, 1]` shows all of it. Main thread only, like the layer's place.
    pub fn set_contents_rect(&self, [x, y, width, height]: [f64; 4]) {
        use objc2_core_foundation::{CGPoint, CGRect, CGSize};
        use objc2_quartz_core::CATransaction;
        CATransaction::begin();
        CATransaction::setDisableActions(true);
        self.layer
            .setContentsRect(CGRect::new(CGPoint::new(x, y), CGSize::new(width, height)));
        CATransaction::commit();
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
impl NativeLayer {
    /// Platform layers exist only on macOS and Windows so far.
    pub fn set_contents_rect(&self, _: [f64; 4]) {}
}

// SAFETY: Metal lets any thread take drawables from a `CAMetalLayer` and
// present them, which is all a holder of this value does; the host changes
// the layer's place and an overlay's content only on the main thread.
#[cfg(target_os = "macos")]
#[allow(
    unsafe_code,
    reason = "a CAMetalLayer is presented to from a renderer thread"
)]
unsafe impl Send for NativeLayer {}
// SAFETY: as for `Send`; shared references only read the pointer.
#[cfg(target_os = "macos")]
#[allow(
    unsafe_code,
    reason = "a CAMetalLayer is presented to from a renderer thread"
)]
unsafe impl Sync for NativeLayer {}

/// The native layers of one window, one per placeholder of its last frame.
#[cfg(target_os = "macos")]
#[derive(Default)]
pub(crate) struct NativeLayers {
    layers: Vec<ExternalLayer>,
    /// The content of each overlay, with the generation shown and its line.
    overlays: std::collections::HashMap<WidgetId, Overlay>,
    /// Where upper Masonry layers covered the window at the last sync.
    occluders: Vec<Rect>,
    /// The window's screen's EDR headroom, shared with every layer.
    headroom: ScreenHeadroom,
    /// When the screen was last read.
    headroom_read: Option<std::time::Instant>,
}

/// How long a reading of the screen's headroom stands while the event loop
/// runs: brightness and the screen under the window change it.
#[cfg(target_os = "macos")]
const HEADROOM_READ: std::time::Duration = std::time::Duration::from_millis(500);

#[cfg(target_os = "macos")]
struct Overlay {
    source: std::sync::Arc<dyn OverlaySource>,
    shown: Option<u64>,
    line: Option<objc2::rc::Retained<objc2_quartz_core::CALayer>>,
}

#[cfg(target_os = "macos")]
impl NativeLayers {
    /// The view keeps these layers alive even after the window surface goes.
    pub(crate) fn detach(&self) {
        for external in &self.layers {
            external.layer.layer.removeFromSuperlayer();
        }
    }

    /// Whether the window shows no native layer.
    pub(crate) fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Keep one native layer per placeholder at its place, in one transaction
    /// without animations: an opaque `CAMetalLayer` directly under
    /// `window_layer`, or for an overlay a clipping `CALayer` directly over it,
    /// masked where `occluders` (window coordinates) cover it. Returns the
    /// full list when anything changed.
    pub(crate) fn sync(
        &mut self,
        window_layer: &objc2_quartz_core::CAMetalLayer,
        placeholders: &[Placeholder],
        sources: &std::collections::HashMap<WidgetId, std::sync::Arc<dyn OverlaySource>>,
        occluders: Vec<Rect>,
        scale: f64,
    ) -> Option<Vec<ExternalLayer>> {
        use objc2_core_foundation::{CGPoint, CGRect, CGSize};
        use objc2_quartz_core::{CALayer, CAMetalLayer, CATransaction};

        let unchanged = self.layers.len() == placeholders.len()
            && self
                .layers
                .iter()
                .zip(placeholders)
                .all(|(layer, placeholder)| {
                    layer.widget_id == placeholder.widget_id
                        && layer.bounds == placeholder.bounds
                        && layer.above == placeholder.above
                        && layer.scale == scale
                })
            && (self.occluders == occluders || !placeholders.iter().any(|p| p.above));
        if unchanged {
            return None;
        }
        let Some(root) = window_layer.superlayer() else {
            tracing::warn!("the window's layer has no superlayer: no native layers");
            return None;
        };
        let height = root.bounds().size.height;
        let flipped = root.isGeometryFlipped();
        CATransaction::begin();
        CATransaction::setDisableActions(true);
        let mut previous = std::mem::take(&mut self.layers);
        for placeholder in placeholders {
            let layer = match previous.iter().position(|layer| {
                layer.widget_id == placeholder.widget_id && layer.above == placeholder.above
            }) {
                Some(index) => previous.swap_remove(index).layer,
                None if placeholder.above => {
                    let layer = CALayer::new();
                    layer.setMasksToBounds(true);
                    root.insertSublayer_above(&layer, Some(window_layer));
                    NativeLayer { layer }
                }
                None => {
                    let layer = CAMetalLayer::new();
                    layer.setOpaque(true);
                    root.insertSublayer_below(&layer, Some(window_layer));
                    NativeLayer {
                        layer: objc2::rc::Retained::into_super(layer),
                    }
                }
            };
            let bounds = placeholder.bounds;
            let y = if flipped {
                bounds.y0
            } else {
                height - bounds.y1
            };
            layer.layer.setFrame(CGRect::new(
                CGPoint::new(bounds.x0, y),
                CGSize::new(bounds.width(), bounds.height()),
            ));
            layer.layer.setContentsScale(scale);
            if placeholder.above {
                mask(&layer.layer, bounds, &occluders, flipped);
            }
            self.layers.push(ExternalLayer {
                widget_id: placeholder.widget_id,
                above: placeholder.above,
                bounds,
                width: (bounds.width() * scale).round().max(1.) as u32,
                height: (bounds.height() * scale).round().max(1.) as u32,
                scale,
                layer,
                headroom: self.headroom.clone(),
            });
        }
        for gone in previous {
            gone.layer.layer.removeFromSuperlayer();
        }
        CATransaction::commit();
        self.overlays.retain(|id, _| {
            placeholders
                .iter()
                .any(|placeholder| placeholder.above && placeholder.widget_id == *id)
        });
        for placeholder in placeholders.iter().filter(|placeholder| placeholder.above) {
            let Some(source) = sources.get(&placeholder.widget_id) else {
                continue;
            };
            let overlay = self
                .overlays
                .entry(placeholder.widget_id)
                .or_insert_with(|| Overlay {
                    source: source.clone(),
                    shown: None,
                    line: None,
                });
            if !std::sync::Arc::ptr_eq(&overlay.source, source) {
                overlay.source = source.clone();
                overlay.shown = None;
            }
            // A resized layer shows its line again at the new size.
            overlay.shown = None;
        }
        self.occluders = occluders;
        tracing::info!(
            layers = ?self.layers.iter().map(|layer| (layer.widget_id, layer.above, layer.bounds, layer.width, layer.height)).collect::<Vec<_>>(),
            occluders = self.occluders.len(),
            flipped,
            "native layers for External widgets changed"
        );
        self.refresh_overlays(scale);
        self.refresh_headroom(true);
        Some(self.layers.clone())
    }

    /// Read the window's screen's EDR headroom into [`ScreenHeadroom`] when a
    /// layer under the window shows pictures: `now`, or when the last reading
    /// is older than [`HEADROOM_READ`].
    pub(crate) fn refresh_headroom(&mut self, now: bool) {
        if !now
            && self
                .headroom_read
                .is_some_and(|read| read.elapsed() < HEADROOM_READ)
        {
            return;
        }
        let Some(layer) = self.layers.iter().find(|layer| !layer.above) else {
            return;
        };
        self.headroom_read = Some(std::time::Instant::now());
        if let Some((current, potential)) = screen_headroom(&layer.layer.layer) {
            self.headroom.set(current, potential);
        }
    }

    /// Show each overlay's line when its source has a new generation.
    pub(crate) fn refresh_overlays(&mut self, scale: f64) {
        for layer in self.layers.iter().filter(|layer| layer.above) {
            let Some(overlay) = self.overlays.get_mut(&layer.widget_id) else {
                continue;
            };
            let (generation, line) = overlay.source.line();
            if overlay.shown == Some(generation) {
                continue;
            }
            overlay.shown = Some(generation);
            show_line(&layer.layer.layer, &mut overlay.line, line, scale);
        }
    }
}

/// `(current, potential)` EDR headroom of the screen showing `layer`: the
/// first layer delegate up from it is the window's view. Main thread only.
#[cfg(target_os = "macos")]
fn screen_headroom(layer: &objc2_quartz_core::CALayer) -> Option<(f32, f32)> {
    use objc2::rc::Retained;
    use objc2::runtime::NSObject;
    use objc2::{msg_send, sel};

    let mut next = layer.superlayer();
    let view = loop {
        let layer = next?;
        if let Some(delegate) = layer.delegate() {
            break delegate;
        }
        next = layer.superlayer();
    };
    #[allow(unsafe_code, reason = "asking AppKit for the window's screen")]
    // SAFETY: the host calls this on the main thread; `window` is sent only to
    // a delegate that answers it (the view), and both properties may be nil.
    unsafe {
        let answers: bool = msg_send![&*view, respondsToSelector: sel!(window)];
        if !answers {
            return None;
        }
        let window: Option<Retained<NSObject>> = msg_send![&*view, window];
        let screen: Option<Retained<NSObject>> = msg_send![&*window?, screen];
        let screen = screen?;
        let current: f64 = msg_send![&*screen, maximumExtendedDynamicRangeColorComponentValue];
        let potential: f64 = msg_send![
            &*screen,
            maximumPotentialExtendedDynamicRangeColorComponentValue
        ];
        (current.is_finite() && potential.is_finite()).then_some((current as f32, potential as f32))
    }
}

/// Hide `layer` (an overlay at window `bounds`) where `occluders` cover it:
/// an even-odd shape mask, the layer's box with a hole per occluder.
#[cfg(target_os = "macos")]
fn mask(layer: &objc2_quartz_core::CALayer, bounds: Rect, occluders: &[Rect], flipped: bool) {
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    use objc2_core_graphics::CGMutablePath;
    use objc2_quartz_core::{CAShapeLayer, kCAFillRuleEvenOdd};

    let covered: Vec<Rect> = occluders
        .iter()
        .map(|occluder| occluder.intersect(bounds))
        .filter(|rect| rect.area() > 0.)
        .collect();
    let local = |rect: Rect| {
        let y = if flipped {
            rect.y0 - bounds.y0
        } else {
            bounds.y1 - rect.y1
        };
        CGRect::new(
            CGPoint::new(rect.x0 - bounds.x0, y),
            CGSize::new(rect.width(), rect.height()),
        )
    };
    if covered.is_empty() {
        #[allow(unsafe_code, reason = "clearing a layer's mask")]
        // SAFETY: no mask layer is passed.
        unsafe {
            layer.setMask(None);
        }
        return;
    }
    let path = CGMutablePath::new();
    let whole = CGRect::new(
        CGPoint::new(0., 0.),
        CGSize::new(bounds.width(), bounds.height()),
    );
    for rect in std::iter::once(whole).chain(covered.into_iter().map(local)) {
        #[allow(unsafe_code, reason = "adding a rectangle to a new path")]
        // SAFETY: a null transform means none; the path is ours.
        unsafe {
            CGMutablePath::add_rect(Some(&path), std::ptr::null(), rect);
        }
    }
    let shape = CAShapeLayer::new();
    shape.setFrame(whole);
    shape.setPath(Some(&path));
    #[allow(unsafe_code, reason = "a Core Animation constant")]
    // SAFETY: an immutable framework constant.
    shape.setFillRule(unsafe { kCAFillRuleEvenOdd });
    #[allow(unsafe_code, reason = "setting a layer's mask")]
    // SAFETY: the shape layer is new and has no superlayer, as a mask must.
    unsafe {
        layer.setMask(Some(&shape));
    }
}

/// Show `line` in `layer` (an overlay): a sublayer of the line's width and
/// the layer's height that Core Animation moves at the line's speed until it
/// leaves on the right; a line that stays sits on whole device pixels.
#[cfg(target_os = "macos")]
fn show_line(
    layer: &objc2_quartz_core::CALayer,
    sublayer: &mut Option<objc2::rc::Retained<objc2_quartz_core::CALayer>>,
    line: Option<OverlayLine>,
    scale: f64,
) {
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    use objc2_core_graphics::CGColor;
    use objc2_foundation::{NSNumber, NSString};
    use objc2_quartz_core::{
        CABasicAnimation, CALayer, CAMediaTiming, CAMediaTimingFunction, CATransaction,
        kCAMediaTimingFunctionLinear,
    };

    CATransaction::begin();
    CATransaction::setDisableActions(true);
    match line {
        None => {
            if let Some(line) = sublayer {
                line.removeAllAnimations();
                line.setHidden(true);
            }
        }
        Some(line) => {
            let shown = sublayer.get_or_insert_with(|| {
                let shown = CALayer::new();
                shown.setAnchorPoint(CGPoint::new(0., 0.));
                layer.addSublayer(&shown);
                shown
            });
            let [r, g, b, a] = line.color.map(f64::from);
            shown.setBackgroundColor(Some(&CGColor::new_srgb(r, g, b, a)));
            shown.setContentsScale(scale);
            let size = layer.bounds().size;
            shown.setBounds(CGRect::new(
                CGPoint::new(0., 0.),
                CGSize::new(line.width, size.height),
            ));
            shown.setHidden(false);
            shown.removeAllAnimations();
            let elapsed = std::time::Instant::now()
                .saturating_duration_since(line.at)
                .as_secs_f64();
            let x = line.x + line.speed * elapsed;
            let end = size.width + line.width;
            if line.speed > 0. && x < end {
                shown.setPosition(CGPoint::new(end, 0.));
                let animation =
                    CABasicAnimation::animationWithKeyPath(Some(&NSString::from_str("position.x")));
                let from = NSNumber::new_f64(x);
                let to = NSNumber::new_f64(end);
                #[allow(unsafe_code, reason = "NSNumber values for a Core Animation key path")]
                // SAFETY: `position.x` animates a CGFloat; NSNumbers carry it.
                unsafe {
                    animation.setFromValue(Some(&from));
                    animation.setToValue(Some(&to));
                }
                animation.setDuration((end - x) / line.speed);
                #[allow(unsafe_code, reason = "a Core Animation constant")]
                // SAFETY: an immutable framework constant.
                let linear = unsafe { kCAMediaTimingFunctionLinear };
                animation.setTimingFunction(Some(&CAMediaTimingFunction::functionWithName(linear)));
                shown.addAnimation_forKey(&animation, Some(&NSString::from_str("overlay-line")));
            } else {
                let x = (x * scale).round() / scale;
                shown.setPosition(CGPoint::new(x, 0.));
            }
        }
    }
    CATransaction::commit();
}
