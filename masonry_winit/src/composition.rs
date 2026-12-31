// Copyright 2026 the Ferment Authors
// SPDX-License-Identifier: Apache-2.0

//! Ferment patch: the native layers of a window on Windows.
//!
//! The window and its layers are visuals of one DirectComposition tree: the
//! pictures under the window's own visual, the overlays over it. The window's
//! swap chain is made for its visual and not for the window itself, because
//! only then Windows reads its alpha, which the holes over the pictures need.
//!
//! A picture's swap chain belongs to the renderer that presents it, on its own
//! thread and device: the layer gives it a composition surface handle, and the
//! tree shows whatever is presented there. The event thread places the layer
//! and never waits for a picture.
use crate::external_layers::{
    ExternalLayer, NativeLayer, OverlayLine, OverlaySource, Placeholder, ScreenHeadroom,
    ScreenRefreshRate, picture_transform, uncovered,
};
use crate::vello_util::DeviceHandle;
use masonry_core::core::WidgetId;
use masonry_core::kurbo::Rect;
use std::collections::HashMap;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use windows::Win32::Foundation::{HANDLE, HWND};
use windows::Win32::Graphics::Direct2D::Common::D2D_RECT_F;
use windows::Win32::Graphics::DirectComposition::{
    DCOMPOSITION_BITMAP_INTERPOLATION_MODE_LINEAR, DCompositionCreateDevice2,
    DCompositionCreateSurfaceHandle, IDCompositionDevice, IDCompositionTarget, IDCompositionVisual,
};
use windows::core::{IUnknown, Interface, Result};
use windows_numerics::Matrix3x2;

/// `COMPOSITIONOBJECT_ALL_ACCESS` of `dcomp.h`.
const ALL_ACCESS: u32 = 3;

/// The device of a tree. Any thread may call DirectComposition, but a commit
/// sends what every thread changed so far, so changes that belong together are
/// made and committed under `batch`. No one waits for anything while holding it.
struct Device {
    raw: IDCompositionDevice,
    batch: Mutex<Batch>,
}

#[derive(Default)]
struct Batch {
    /// Something changed since the last commit.
    changed: bool,
    /// The window draws the frame these changes belong to: whoever changes
    /// something now leaves the commit to [`Composition::commit`].
    held: bool,
}

impl Device {
    fn batch(&self) -> MutexGuard<'_, Batch> {
        self.batch.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn visual(&self) -> Result<IDCompositionVisual> {
        #[allow(unsafe_code, reason = "DirectComposition call")]
        // SAFETY: the device is live.
        unsafe {
            self.raw.CreateVisual()
        }
    }

    /// Show what changed, unless the window's frame is still to come.
    fn commit(&self, batch: &mut Batch) -> Result<()> {
        if batch.held || !std::mem::take(&mut batch.changed) {
            return Ok(());
        }
        #[allow(unsafe_code, reason = "DirectComposition call")]
        // SAFETY: the device is live.
        unsafe {
            self.raw.Commit()
        }
    }
}

/// A composition surface handle and the content a visual shows from it.
fn surface_handle(device: &Device) -> Result<(OwnedHandle, IUnknown)> {
    #[allow(unsafe_code, reason = "DirectComposition calls")]
    // SAFETY: no security attributes; the new handle is owned here.
    unsafe {
        let handle =
            OwnedHandle::from_raw_handle(DCompositionCreateSurfaceHandle(ALL_ACCESS, None)?.0);
        let content = device
            .raw
            .CreateSurfaceFromHandle(HANDLE(handle.as_raw_handle()))?;
        Ok((handle, content))
    }
}

/// The tree of one window.
pub(crate) struct Composition {
    device: Arc<Device>,
    root: IDCompositionVisual,
    window: IDCompositionVisual,
    host: Weak<winit::window::Window>,
    /// Never read: the tree shows while its target lives.
    _target: IDCompositionTarget,
}

impl Composition {
    /// A tree for the window `hwnd`, which is `host`, with nothing in it yet.
    pub(crate) fn new(hwnd: isize, host: Weak<winit::window::Window>) -> Result<Self> {
        #[allow(unsafe_code, reason = "DirectComposition calls")]
        // SAFETY: the caller gives its own live window; every object is new.
        unsafe {
            let device = Device {
                raw: DCompositionCreateDevice2(None)?,
                batch: Mutex::default(),
            };
            let target = device
                .raw
                .CreateTargetForHwnd(HWND(hwnd as *mut core::ffi::c_void), false)?;
            let root = device.visual()?;
            let window = device.visual()?;
            root.AddVisual(&window, true, None)?;
            target.SetRoot(&root)?;
            Ok(Self {
                device: Arc::new(device),
                root,
                window,
                host,
                _target: target,
            })
        }
    }

    /// What the window's own surface presents into. It shows with its first
    /// frame.
    pub(crate) fn window_target(&self) -> wgpu::SurfaceTargetUnsafe {
        self.hold();
        self.device.batch().changed = true;
        wgpu::SurfaceTargetUnsafe::CompositionVisual(self.window.as_raw())
    }

    /// From here on every change, also one from another thread, waits for
    /// [`commit`](Self::commit): the layers move with the window's frame.
    pub(crate) fn hold(&self) {
        self.device.batch().held = true;
    }

    /// Show what changed. Called once the window's frame is on its way, so
    /// that a new surface never shows empty.
    pub(crate) fn commit(&self) {
        let mut batch = self.device.batch();
        batch.held = false;
        if let Err(error) = self.device.commit(&mut batch) {
            tracing::error!(%error, "committing the window's layers failed");
        }
    }
}

/// Where a picture shows: the layer's size in pixels, the part of the picture
/// in it (unit coordinates), and the size its frames count as.
#[derive(Clone, Copy, Debug)]
struct Place {
    size: [f64; 2],
    contents: [f64; 4],
    picture: [u32; 2],
}

impl Place {
    fn transform(&self) -> Matrix3x2 {
        let [m11, m12, m21, m22, m31, m32] =
            picture_transform(self.size, self.contents, self.picture)
                .as_coeffs()
                .map(|value| value as f32);
        Matrix3x2 {
            M11: m11,
            M12: m12,
            M21: m21,
            M22: m22,
            M31: m31,
            M32: m32,
        }
    }
}

/// One picture layer under the window's own visual.
pub(crate) struct Picture {
    device: Arc<Device>,
    /// Places and clips the layer.
    frame: IDCompositionVisual,
    /// Black while no picture has been presented, as a Metal layer is.
    back: IDCompositionVisual,
    visual: IDCompositionVisual,
    place: Mutex<Place>,
    surface: OwnedHandle,
    host: Weak<winit::window::Window>,
}

// SAFETY: DirectComposition takes calls from any thread ("the API is
// thread-safe", its architecture page); changes are batched under
// `Device::batch`, and the rest is `Send + Sync` itself.
#[allow(
    unsafe_code,
    reason = "a renderer thread tells a layer its picture's size"
)]
unsafe impl Send for Picture {}
// SAFETY: as for `Send`.
#[allow(
    unsafe_code,
    reason = "a renderer thread tells a layer its picture's size"
)]
unsafe impl Sync for Picture {}

impl PartialEq for Picture {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Picture")
            .field("surface", &self.surface)
            .finish()
    }
}

impl Picture {
    fn new(composition: &Composition, black: &Solid) -> Result<Self> {
        let device = composition.device.clone();
        let (surface, content) = surface_handle(&device)?;
        let (frame, back, visual) = (device.visual()?, device.visual()?, device.visual()?);
        #[allow(unsafe_code, reason = "DirectComposition calls")]
        // SAFETY: the visuals are new and belong to this tree's device.
        unsafe {
            back.SetContent(&black.content)?;
            visual.SetContent(&content)?;
            visual.SetBitmapInterpolationMode(DCOMPOSITION_BITMAP_INTERPOLATION_MODE_LINEAR)?;
            frame.AddVisual(&back, true, None)?;
            frame.AddVisual(&visual, true, &back)?;
            composition
                .root
                .AddVisual(&frame, false, &composition.window)?;
        }
        Ok(Self {
            device,
            frame,
            back,
            visual,
            place: Mutex::new(Place {
                size: [1., 1.],
                contents: [0., 0., 1., 1.],
                picture: crate::external_layers::NativeLayer::PICTURE_SIZE,
            }),
            surface,
            host: composition.host.clone(),
        })
    }

    /// The composition surface handle the picture is presented to.
    pub(crate) fn surface(&self) -> *mut core::ffi::c_void {
        self.surface.as_raw_handle()
    }

    /// Place the layer over `bounds` (pixels of the window). Whole pixels,
    /// outwards: the window's pixels cover what the hole leaves over.
    fn set_bounds(&self, bounds: Rect) -> Result<()> {
        let bounds = bounds.expand();
        let size = [bounds.width().max(1.), bounds.height().max(1.)];
        #[allow(unsafe_code, reason = "DirectComposition calls")]
        // SAFETY: live visuals of this tree.
        unsafe {
            self.frame.SetOffsetX2(bounds.x0 as f32)?;
            self.frame.SetOffsetY2(bounds.y0 as f32)?;
            self.frame.SetClip2(&clip(size))?;
            self.back.SetTransform2(&Solid::fill(size))?;
        }
        self.arrange(|place| place.size = size)
    }

    fn arrange(&self, change: impl FnOnce(&mut Place)) -> Result<()> {
        let mut place = self.place.lock().unwrap_or_else(PoisonError::into_inner);
        change(&mut place);
        #[allow(unsafe_code, reason = "DirectComposition call")]
        // SAFETY: a live visual of this tree, and a matrix it copies.
        unsafe {
            self.visual.SetTransform2(&place.transform())
        }
    }

    fn arrange_now(&self, change: impl FnOnce(&mut Place)) {
        let mut batch = self.device.batch();
        batch.changed = true;
        let arranged = self.arrange(change);
        if let Err(error) = arranged.and_then(|()| self.device.commit(&mut batch)) {
            tracing::error!(%error, "placing a picture in its layer failed");
        }
    }

    /// Nothing can be presented into the layer. Any thread.
    pub(crate) fn refuse(&self) {
        crate::external_layers::give_up();
        if let Some(host) = self.host.upgrade() {
            host.request_redraw();
        }
    }

    /// Show only this part of the picture, in unit coordinates.
    pub(crate) fn set_contents(&self, contents: [f64; 4]) {
        self.arrange_now(|place| place.contents = contents);
    }

    /// See [`NativeLayer::set_picture_size`](crate::external_layers::NativeLayer::set_picture_size).
    pub(crate) fn set_picture_size(&self, width: u32, height: u32) {
        self.arrange_now(|place| place.picture = [width, height]);
    }
}

fn clip(size: [f64; 2]) -> D2D_RECT_F {
    D2D_RECT_F {
        left: 0.,
        top: 0.,
        right: size[0] as f32,
        bottom: size[1] as f32,
    }
}

/// One colour as the content of any number of visuals. DirectComposition has no
/// plain colour, so this is a small swap chain on the window's own device.
struct Solid {
    /// Goes before the handle it presents to.
    surface: wgpu::Surface<'static>,
    content: IUnknown,
    color: Option<[f32; 4]>,
    _handle: OwnedHandle,
}

impl Solid {
    const SIDE: u32 = 8;

    fn new(composition: &Composition, gpu: Gpu<'_>) -> std::result::Result<Self, String> {
        let (handle, content) = surface_handle(&composition.device).map_err(|e| e.to_string())?;
        #[allow(unsafe_code, reason = "a surface on a composition surface handle")]
        // SAFETY: a valid handle, kept by the same value for longer than the surface.
        let surface = unsafe {
            gpu.instance
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::SurfaceHandle(
                    handle.as_raw_handle(),
                ))
        }
        .map_err(|error| error.to_string())?;
        surface.configure(
            &gpu.device.device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: wgpu::TextureFormat::Bgra8Unorm,
                width: Self::SIDE,
                height: Self::SIDE,
                present_mode: wgpu::PresentMode::Mailbox,
                desired_maximum_frame_latency: 2,
                alpha_mode: wgpu::CompositeAlphaMode::PreMultiplied,
                view_formats: Vec::new(),
                color_space: wgpu::SurfaceColorSpace::Auto,
            },
        );
        // On a lost device wgpu reports nothing here, and asking the surface
        // for a texture then panics.
        #[allow(unsafe_code, reason = "only looks for the DX12 swap chain")]
        // SAFETY: the surface is only read, while `surface` is alive.
        let configured = unsafe { surface.as_hal::<wgpu::hal::api::Dx12>() }
            .is_some_and(|surface| surface.swap_chain().is_some());
        if !configured {
            return Err("the surface of a layer's colour has no swap chain".into());
        }
        Ok(Self {
            surface,
            content,
            color: None,
            _handle: handle,
        })
    }

    /// Show `color` (sRGB, straight alpha).
    fn show(&mut self, gpu: Gpu<'_>, color: [f32; 4]) {
        if self.color == Some(color) {
            return;
        }
        let texture = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            status => {
                // The next line or layout asks again.
                tracing::debug!(?status, "no texture for a layer's colour");
                return;
            }
        };
        let [r, g, b, a] = color.map(f64::from);
        let mut encoder = gpu
            .device
            .device
            .create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Layer colour"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &texture.texture.create_view(&Default::default()),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: r * a,
                        g: g * a,
                        b: b * a,
                        a,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        gpu.device.queue.submit([encoder.finish()]);
        gpu.device.queue.present(texture);
        self.color = Some(color);
    }

    /// Scales the colour to `size` pixels.
    fn fill(size: [f64; 2]) -> Matrix3x2 {
        Matrix3x2 {
            M11: (size[0] / f64::from(Self::SIDE)) as f32,
            M12: 0.,
            M21: 0.,
            M22: (size[1] / f64::from(Self::SIDE)) as f32,
            M31: 0.,
            M32: 0.,
        }
    }
}

/// The window's GPU, to make colours with.
#[derive(Clone, Copy)]
pub(crate) struct Gpu<'a> {
    pub(crate) instance: &'a wgpu::Instance,
    pub(crate) device: &'a DeviceHandle,
}

/// An overlay's line over the window. A visual is clipped to one rectangle, so
/// an overlay that menus cover in part shows its line in each free rectangle.
struct Overlay {
    source: Arc<dyn OverlaySource>,
    shown: Option<u64>,
    color: Solid,
    strips: Vec<Strip>,
    /// The layer's box in the window, in logical pixels.
    bounds: Rect,
}

struct Strip {
    /// In window coordinates, logical pixels.
    rect: Rect,
    frame: IDCompositionVisual,
    line: IDCompositionVisual,
}

impl Overlay {
    /// Cover `bounds` except `occluders` (window coordinates, logical pixels).
    fn place(
        &mut self,
        composition: &Composition,
        bounds: Rect,
        occluders: &[Rect],
        scale: f64,
    ) -> Result<()> {
        self.clear(composition)?;
        self.bounds = bounds;
        for rect in uncovered(bounds, occluders) {
            let (frame, line) = (composition.device.visual()?, composition.device.visual()?);
            #[allow(unsafe_code, reason = "DirectComposition calls")]
            // SAFETY: new visuals of this tree's device.
            unsafe {
                frame.SetOffsetX2((rect.x0 * scale) as f32)?;
                frame.SetOffsetY2((rect.y0 * scale) as f32)?;
                frame.SetClip2(&clip([rect.width() * scale, rect.height() * scale]))?;
                frame.AddVisual(&line, true, None)?;
                composition
                    .root
                    .AddVisual(&frame, true, &composition.window)?;
            }
            self.strips.push(Strip { rect, frame, line });
        }
        // The line shows again in its new place.
        self.shown = None;
        Ok(())
    }

    /// Every strip goes, also when one cannot be removed.
    fn clear(&mut self, composition: &Composition) -> Result<()> {
        let mut result = Ok(());
        for strip in self.strips.drain(..) {
            #[allow(unsafe_code, reason = "DirectComposition call")]
            // SAFETY: the strip was added to this root.
            let removed = unsafe { composition.root.RemoveVisual(&strip.frame) };
            result = result.and(removed);
        }
        result
    }

    /// Show `line`; DirectComposition moves it at its speed until it leaves on
    /// the right. A line that stays sits on whole device pixels.
    fn show(
        &mut self,
        composition: &Composition,
        gpu: Gpu<'_>,
        line: Option<OverlayLine>,
        scale: f64,
    ) -> Result<()> {
        let Some(line) = line else {
            for strip in &self.strips {
                #[allow(unsafe_code, reason = "DirectComposition call")]
                // SAFETY: a live visual of this tree.
                unsafe {
                    strip.line.SetContent(None)?;
                }
            }
            return Ok(());
        };
        self.color.show(gpu, line.color);
        let elapsed = std::time::Instant::now()
            .saturating_duration_since(line.at)
            .as_secs_f64();
        let x = line.x + line.speed * elapsed;
        let end = self.bounds.width() + line.width;
        for strip in &self.strips {
            // From the layer's left to the strip's, in device pixels.
            let left = strip.rect.x0 - self.bounds.x0;
            let size = [
                (line.width * scale).max(1.),
                (strip.rect.height() * scale).max(1.),
            ];
            #[allow(unsafe_code, reason = "DirectComposition calls")]
            // SAFETY: live visuals of this tree, and an animation of its device.
            unsafe {
                strip.line.SetContent(&self.color.content)?;
                strip.line.SetTransform2(&Solid::fill(size))?;
                if line.speed > 0. && x < end {
                    let seconds = (end - x) / line.speed;
                    let animation = composition.device.raw.CreateAnimation()?;
                    animation.AddCubic(
                        0.,
                        ((x - left) * scale) as f32,
                        (line.speed * scale) as f32,
                        0.,
                        0.,
                    )?;
                    animation.End(seconds, ((end - left) * scale) as f32)?;
                    strip.line.SetOffsetX(&animation)?;
                } else {
                    let x = ((self.bounds.x0 + x) * scale).round();
                    strip.line.SetOffsetX2((x - strip.rect.x0 * scale) as f32)?;
                }
            }
        }
        Ok(())
    }
}

/// The native layers of one window, one per placeholder of its last frame.
#[derive(Default)]
pub(crate) struct NativeLayers {
    layers: Vec<ExternalLayer>,
    overlays: HashMap<WidgetId, Overlay>,
    /// Where upper Masonry layers covered the window at the last sync.
    occluders: Vec<Rect>,
    /// What a picture's layer shows before its first picture.
    black: Option<Solid>,
    /// Windows shows the layers in SDR: never read from a screen.
    headroom: ScreenHeadroom,
    /// The window's screen's refresh rate, shared with every layer.
    refresh_rate: ScreenRefreshRate,
    /// When it was last read.
    refresh_rate_read: Option<std::time::Instant>,
}

/// How long a reading of the screen's refresh rate stands: the window can move
/// to another screen, and the screen can change its mode.
const REFRESH_RATE_READ: std::time::Duration = std::time::Duration::from_secs(1);

impl NativeLayers {
    /// Whether the window shows no native layer.
    pub(crate) fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// The widgets whose place in the window is left to a layer.
    pub(crate) fn widgets(&self) -> Vec<WidgetId> {
        self.layers.iter().map(|layer| layer.widget_id).collect()
    }

    /// Keep one native layer per placeholder at its place: a picture directly
    /// under the window's visual, an overlay directly over it, cut where
    /// `occluders` (window coordinates) cover it. Returns the full list when
    /// anything changed. [`Composition::commit`] shows it.
    pub(crate) fn sync(
        &mut self,
        composition: &Composition,
        gpu: Gpu<'_>,
        placeholders: &[Placeholder],
        sources: &HashMap<WidgetId, Arc<dyn OverlaySource>>,
        occluders: Vec<Rect>,
        scale: f64,
    ) -> Option<Vec<ExternalLayer>> {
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
        self.place(composition, gpu, placeholders, sources, &occluders, scale);
        self.occluders = occluders;
        tracing::info!(
            layers = ?self.layers.iter().map(|layer| (layer.widget_id, layer.above, layer.bounds, layer.width, layer.height)).collect::<Vec<_>>(),
            occluders = self.occluders.len(),
            "native layers for External widgets changed"
        );
        self.refresh_overlays(composition, gpu, scale);
        Some(self.layers.clone())
    }

    /// One layer that fails leaves the others right: whatever is no longer
    /// shown always goes.
    fn place(
        &mut self,
        composition: &Composition,
        gpu: Gpu<'_>,
        placeholders: &[Placeholder],
        sources: &HashMap<WidgetId, Arc<dyn OverlaySource>>,
        occluders: &[Rect],
        scale: f64,
    ) {
        let failed = |error: &dyn std::fmt::Display| {
            tracing::error!(%error, "placing a native layer of the window failed");
        };
        let mut batch = composition.device.batch();
        batch.changed = true;
        let mut previous = std::mem::take(&mut self.layers);
        for placeholder in placeholders {
            let bounds = placeholder.bounds;
            let known = previous.iter().position(|layer| {
                layer.widget_id == placeholder.widget_id && layer.above == placeholder.above
            });
            let layer = if placeholder.above {
                known.map(|index| previous.swap_remove(index));
                NativeLayer::overlay()
            } else if let Some(index) = known {
                previous.swap_remove(index).layer
            } else {
                match self.new_picture(composition, gpu) {
                    Ok(picture) => NativeLayer::picture(picture),
                    Err(error) => {
                        failed(&error);
                        continue;
                    }
                }
            };
            if let Some(picture) = layer.as_picture()
                && let Err(error) = picture.set_bounds(bounds.scale_from_origin(scale))
            {
                failed(&error);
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
                refresh_rate: self.refresh_rate.clone(),
            });
        }
        for gone in previous {
            if let Some(picture) = gone.layer.as_picture() {
                #[allow(unsafe_code, reason = "DirectComposition call")]
                // SAFETY: the layer was added to this root.
                let removed = unsafe { composition.root.RemoveVisual(&picture.frame) };
                if let Err(error) = removed {
                    failed(&error);
                }
            }
        }
        let kept = |id: &WidgetId| {
            placeholders
                .iter()
                .any(|placeholder| placeholder.above && placeholder.widget_id == *id)
        };
        for (id, overlay) in &mut self.overlays {
            if !kept(id)
                && let Err(error) = overlay.clear(composition)
            {
                failed(&error);
            }
        }
        self.overlays.retain(|id, _| kept(id));
        for placeholder in placeholders.iter().filter(|placeholder| placeholder.above) {
            let Some(source) = sources.get(&placeholder.widget_id) else {
                continue;
            };
            let overlay = match self.overlays.entry(placeholder.widget_id) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    match Solid::new(composition, gpu) {
                        Ok(color) => entry.insert(Overlay {
                            source: source.clone(),
                            shown: None,
                            color,
                            strips: Vec::new(),
                            bounds: placeholder.bounds,
                        }),
                        Err(error) => {
                            failed(&error);
                            continue;
                        }
                    }
                }
            };
            overlay.source = source.clone();
            let placed = overlay.place(composition, placeholder.bounds, occluders, scale);
            if let Err(error) = placed {
                failed(&error);
            }
        }
    }

    fn new_picture(
        &mut self,
        composition: &Composition,
        gpu: Gpu<'_>,
    ) -> std::result::Result<Picture, String> {
        let black = match &mut self.black {
            Some(black) => black,
            none => none.insert(Solid::new(composition, gpu)?),
        };
        black.show(gpu, [0., 0., 0., 1.]);
        Picture::new(composition, black).map_err(|error| error.to_string())
    }

    /// Read the window's screen's refresh rate for its layers when the last
    /// reading is old.
    pub(crate) fn refresh_screen(&mut self, window: &winit::window::Window) {
        if self.layers.is_empty()
            || self
                .refresh_rate_read
                .is_some_and(|read| read.elapsed() < REFRESH_RATE_READ)
        {
            return;
        }
        self.refresh_rate_read = Some(std::time::Instant::now());
        self.refresh_rate.set(
            window
                .current_monitor()
                .and_then(|monitor| monitor.refresh_rate_millihertz()),
        );
    }

    /// Show each overlay's line when its source has a new generation.
    pub(crate) fn refresh_overlays(&mut self, composition: &Composition, gpu: Gpu<'_>, scale: f64) {
        for overlay in self.overlays.values_mut() {
            let (generation, line) = overlay.source.line();
            if overlay.shown == Some(generation) {
                continue;
            }
            overlay.shown = Some(generation);
            let mut batch = composition.device.batch();
            batch.changed = true;
            if let Err(error) = overlay.show(composition, gpu, line, scale) {
                tracing::error!(%error, "showing an overlay's line failed");
            }
        }
    }
}
