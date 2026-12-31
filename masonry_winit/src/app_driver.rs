// Copyright 2024 the Xilem Authors
// SPDX-License-Identifier: Apache-2.0

use std::fmt::Debug;
use std::hash::Hash;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};

use masonry_core::app::RenderRoot;
use masonry_core::core::{ErasedAction, WidgetId};
use tracing::field::DisplayValue;
use winit::event_loop::ActiveEventLoop;

use crate::app::MasonryState;
use crate::event_loop_runner::{NewWindow, Window};

/// Failure to create an immediately usable native window.
#[derive(Debug)]
pub enum WindowCreationError {
    /// An existing or queued window already owns this id.
    DuplicateId(WindowId),
    /// Creation must be requested again after the application resumes.
    Suspended,
    /// The platform refused to allocate a window.
    Os(winit::error::OsError),
}
impl std::fmt::Display for WindowCreationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateId(id) => write!(f, "Window {id:?} already exists"),
            Self::Suspended => {
                f.write_str("Cannot create a window while the application is suspended")
            }
            Self::Os(error) => std::fmt::Display::fmt(error, f),
        }
    }
}
impl std::error::Error for WindowCreationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Os(error) => Some(error),
            _ => None,
        }
    }
}

/// A unique and persistent identifier for a window.
///
/// [`MasonryState`] internally maps these to winit window ids ([`winit::window::WindowId`]).
/// Applications should only use this struct and not be concerned with the winit window ids.
/// When the application is suspended and resumed this id will stay the same, while the
/// winit window id will change.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct WindowId(pub(crate) NonZeroU64);

impl WindowId {
    /// Allocate a new, unique `WindowId`.
    pub fn next() -> Self {
        static WINDOW_ID_COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = WINDOW_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
        Self(id.try_into().unwrap())
    }

    /// A serialized representation of the `WindowId` for debugging purposes.
    pub fn trace(self) -> DisplayValue<NonZeroU64> {
        tracing::field::display(self.0)
    }
}

/// Context for the [`AppDriver`] trait.
#[derive(Debug)]
pub struct DriverCtx<'a> {
    state: &'a mut MasonryState,
    event_loop: &'a ActiveEventLoop,
}

impl<'a> DriverCtx<'a> {
    pub(crate) fn new(state: &'a mut MasonryState, event_loop: &'a ActiveEventLoop) -> Self {
        Self { state, event_loop }
    }
}

/// Access to Masonry's WGPU device state.
///
/// This is provided via [`AppDriver::on_wgpu_ready`] so applications can create GPU resources
/// (textures, pipelines, etc.) using the same `Device`/`Queue` as Masonry.
#[derive(Debug)]
pub struct WgpuContext<'a> {
    /// The application's graphics generation before this device was requested.
    pub generation: u64,
    /// The WGPU instance used by Masonry.
    pub instance: &'a wgpu::Instance,
    /// The WGPU adapter used to create the device.
    pub adapter: &'a wgpu::Adapter,
    /// The shared WGPU device.
    pub device: &'a wgpu::Device,
    /// The shared WGPU queue.
    pub queue: &'a wgpu::Queue,
}

/// Strategy for selecting `wgpu::Limits` when requesting the WGPU device.
#[derive(Clone, Debug, Default)]
pub enum WgpuLimits {
    /// Use `wgpu::Limits::default()`.
    #[default]
    Default,
    /// Use `adapter.limits()` (maximum supported by the selected adapter).
    Adapter,
    /// Use the provided limits.
    Custom(Box<wgpu::Limits>),
}

/// A trait for defining how your app interacts with the Masonry widget tree.
///
/// When launching your app with [`crate::app::run`], you need to provide
/// a type that implements this trait.
#[expect(unused_variables, reason = "Default impls doesn't use arguments")]
pub trait AppDriver {
    /// A hook which will be executed when a widget emits an `action`.
    ///
    /// This action is type-erased, and the type of action emitted will depend on.
    /// Each widget should document which types of action it might emit.
    fn on_action(
        &mut self,
        window_id: WindowId,
        ctx: &mut DriverCtx<'_>,
        widget_id: WidgetId,
        action: ErasedAction,
    );

    /// A hook which will be executed for async actions sent outside the widget tree.
    ///
    /// This is called when the winit event loop gets a [`MasonryUserEvent::AsyncAction`] event.
    ///
    /// [`MasonryUserEvent::AsyncAction`]: crate::app::MasonryUserEvent::AsyncAction
    fn on_async_action(
        &mut self,
        window_id: WindowId,
        ctx: &mut DriverCtx<'_>,
        action: ErasedAction,
    ) {
    }

    /// A hook which will be executed when the application starts, to allow initial configuration of the `MasonryState`.
    ///
    /// Use cases include loading fonts.
    ///
    /// There are circumstances under which this will be called multiple times during the lifecycle of your app.
    /// This is not intended to be the behaviour of Masonry Winit long-term, but this method should currently
    /// not assume it will only be called once (but should feel free to waste work if it is called multiple times,
    /// for example, as the mentioned circumstances are very rare).
    // TODO: Turn into something like on window created, or split into two.
    fn on_start(&mut self, state: &mut MasonryState) {}

    /// A hook called when a user has requested to close a window.
    fn on_close_requested(&mut self, window_id: WindowId, ctx: &mut DriverCtx<'_>) {
        ctx.exit();
    }

    /// Called when Masonry has created its WGPU device.
    fn on_wgpu_ready(&mut self, _wgpu: &WgpuContext<'_>) {}

    /// Current graphics generation. After a confirmed loss, advance this and
    /// send [`DropGraphics`](crate::app::MasonryUserEvent::DropGraphics).
    fn graphics_generation(&self) -> u64 {
        0
    }

    /// Whether repeated failures have stopped playback on the graphics card.
    fn graphics_stopped(&self) -> bool {
        false
    }

    /// Release application resources before Masonry drops the old device.
    fn on_graphics_dropped(&mut self) {}

    /// A window could not acquire a frame. Check the device before reporting
    /// a graphics loss. A surface can fail while the device is healthy.
    ///
    /// Return `true` to have window surfaces of this device made again. Only a
    /// driver that also advances [`graphics_generation`](Self::graphics_generation)
    /// after a loss may do so: on a lost device a new surface cannot be
    /// configured, and wgpu panics when a frame is then asked of it. With
    /// `false` the window keeps its last picture. Asked once per device.
    fn on_surface_lost(&mut self, _device: &wgpu::Device) -> bool {
        false
    }

    /// Supply an application renderer for a prepared frame on the window's device.
    /// Returning `None` selects Masonry's configured backend.
    fn render_window(
        &mut self,
        _target: masonry_imaging::texture_render::RenderTarget<'_>,
        _frame: masonry_imaging::PreparedFrame<'_>,
    ) -> Option<Result<(), Box<dyn std::error::Error>>> {
        None
    }

    /// Ferment patch: the native layers that show a window's `External`
    /// widgets changed — one appeared, moved, was resized or went away.
    /// `layers` is the window's full current list, in painter order; a window
    /// closed while it had layers reports an empty list once. Present into a
    /// layer with wgpu; the host places it under the window's own layer and
    /// removes it when its widget stops painting as `External`.
    fn on_external_layers(
        &mut self,
        _window_id: WindowId,
        _layers: &[crate::external_layers::ExternalLayer],
    ) {
    }

    /// Ferment patch: no window gets native layers any more (Windows without
    /// DX12 or DirectComposition, or a layer that takes no pictures). From now
    /// on no widget may paint as `External`; the host repaints those that did.
    /// Can be called more than once.
    fn on_native_layers_lost(&mut self) {}

    /// Ferment patch: the content of an `External` widget whose native layer
    /// goes *over* the window's own layer — no hole is cut; the host shows
    /// what the source describes there and masks it under menus and tooltips.
    /// `None` (the default) keeps the widget's layer under the window. Asked
    /// for every placeholder on every frame Masonry paints.
    fn external_overlay(
        &mut self,
        _window_id: WindowId,
        _widget_id: WidgetId,
    ) -> Option<std::sync::Arc<dyn crate::external_layers::OverlaySource>> {
        None
    }
}

impl DriverCtx<'_> {
    // TODO - Add method to create timer

    /// Access the [`RenderRoot`] of the given window.
    ///
    /// # Panics
    ///
    /// Panics if the window cannot be found.
    pub fn render_root(&mut self, window_id: WindowId) -> &mut RenderRoot {
        &mut self.window(window_id).render_root
    }

    /// Access the [`Window`] state of the given window.
    ///
    /// # Panics
    ///
    /// Panics if the window cannot be found.
    pub fn window(&mut self, window_id: WindowId) -> &mut Window {
        self.state.window_mut(window_id)
    }

    /// Creates a new window.
    ///
    /// # Panics
    ///
    /// Panics if the window id is already used by another window.
    pub fn create_window(&mut self, new_window: NewWindow) {
        self.state.create_window(self.event_loop, new_window);
    }

    /// Creates an immediately usable window, reporting platform/allocation errors.
    ///
    /// An error leaves the window registry unchanged. Unlike [`Self::create_window`],
    /// this does not queue creation while suspended: the caller retains ownership
    /// of retry policy and must request it again after resume.
    pub fn try_create_window(&mut self, new_window: NewWindow) -> Result<(), WindowCreationError> {
        self.state.try_create_window(self.event_loop, new_window)
    }

    /// Ferment patch: gives the native window of `window_id` the widget tree,
    /// base color and id of `new_window`. For the driver `window_id` is gone
    /// from then on, as after [`Self::close_window`].
    ///
    /// The native window keeps its place and state, and its last frame until the
    /// new content paints one. It takes the title and the smallest size of
    /// `new_window`; on macOS and Windows it grows if it is below that size. The
    /// other attributes are ignored, and so is `native_layers`: that stays as the
    /// window was created.
    ///
    /// # Panics
    ///
    /// Panics if the window cannot be found, or if the new window's id is already
    /// in use, by `window_id` itself or by another window.
    pub fn replace_window(&mut self, window_id: WindowId, new_window: NewWindow) {
        self.state.replace_window(window_id, new_window);
    }

    /// Closes the given window.
    ///
    /// # Panics
    ///
    /// Panics if the window cannot be found.
    pub fn close_window(&mut self, window_id: WindowId) {
        self.state.close_window(window_id);
    }

    /// Exits the application (stops the event loop).
    pub fn exit(&mut self) {
        self.state.exit = true;
    }
}
