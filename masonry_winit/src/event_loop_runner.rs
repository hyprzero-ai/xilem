// Copyright 2024 the Xilem Authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Debug;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant as PollInstant};

use accesskit_winit::Adapter;
use copypasta::nop_clipboard::NopClipboardContext;
use copypasta::{ClipboardContext, ClipboardProvider};
use masonry_core::app::{
    RenderRoot, RenderRootOptions, RenderRootSignal, VisualLayerKind, WindowSizePolicy,
};
use masonry_core::core::keyboard::{Key, KeyState};
use masonry_core::core::{
    DefaultProperties, ErasedAction, NewWidget, PointerEvent, TextEvent, Widget, WindowEvent,
};
use masonry_core::peniko::Color;
use masonry_core::util::Instant;
use masonry_imaging::PreparedFrame;
use masonry_imaging::texture_render::{
    RenderTarget as ImagingRenderTarget, Renderer as ImagingRenderer,
};
use tracing::{info, info_span, trace};
use ui_events_winit::{WindowEventReducer, WindowEventTranslation};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::error::EventLoopError;
use winit::event::{DeviceEvent as WinitDeviceEvent, DeviceId, WindowEvent as WinitWindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, OwnedDisplayHandle};
use winit::window::{CursorIcon, Window as WindowHandle, WindowAttributes, WindowId as HandleId};

use crate::app::{
    AppDriver, DriverCtx, WgpuLimits, masonry_resize_direction_to_winit, winit_ime_to_masonry,
};
use crate::app_driver::{WindowCreationError, WindowId};
use crate::vello_util::{RenderContext, RenderSurface};

/// The custom event type that we inject into winit's [`EventLoop`](winit::event_loop::EventLoop).
///
/// This represents the types that can be emitted during the event loop, but aren't emitted
/// by winit.
#[derive(Debug)]
pub enum MasonryUserEvent {
    /// An accessibility API emitted an event.
    ///
    /// This is how [`accesskit_winit`] routes its events to us.
    AccessKit(HandleId, accesskit_winit::WindowEvent),
    /// An action was emitted by something other than the widget tree.
    ///
    /// Higher-level GUI frameworks may send these to winit from background threads to wake up the event loop.
    AsyncAction(WindowId, ErasedAction),
    /// The application lost its graphics card. Discard devices created
    /// before this generation, keeping windows and event routing intact.
    DropGraphics(u64),
}

impl From<accesskit_winit::Event> for MasonryUserEvent {
    fn from(event: accesskit_winit::Event) -> Self {
        Self::AccessKit(event.window_id, event.window_event)
    }
}

/// A container for a window yet to be created.
///
/// This is stored inside [`MasonryState`] and will be created during the `resumed` event.
#[derive(Debug)]
pub struct NewWindow {
    /// The id is set by the App, and can be created using the [`WindowId::next()`] method.
    ///
    /// Once the window is created, it can be accessed using this `id` through the
    /// [`DriverCtx::window()`] method.
    pub id: WindowId,
    /// Window attributes for the winit's [`Window`].
    ///
    /// A default attribute can be created using [`Window::default_attributes()`].
    ///
    /// [`Window`]: crate::winit::window::Window
    /// [`Window::default_attributes()`]: crate::winit::window::Window::default_attributes()
    pub attributes: WindowAttributes,
    /// The widget which will take up the entire contents of the new window.
    pub root_widget: NewWidget<dyn Widget>,
    /// The base color of the window.
    pub base_color: Color,
    /// Ferment patch: `External` placeholders of this window may become native
    /// layers (see [`crate::external_layers::enable`]).
    pub native_layers: bool,
}

impl NewWindow {
    /// Creates a new window with an automatically assigned [`WindowId`].
    ///
    /// See the documentation on the fields of this type for details of the parameters.
    pub fn new(attributes: WindowAttributes, root_widget: NewWidget<dyn Widget + 'static>) -> Self {
        Self::new_with_id(WindowId::next(), attributes, root_widget)
    }

    /// Creates a new window with a custom assigned [`WindowId`].
    ///
    /// Use this when you need to specify a unique ID for the window, for example,
    /// for external tracking or state management.
    ///
    /// Every window you create should have a unique id.
    /// You should never recycle ids from previous windows, even after deleting them.
    pub fn new_with_id(
        id: WindowId,
        attributes: WindowAttributes,
        root_widget: NewWidget<dyn Widget + 'static>,
    ) -> Self {
        Self {
            id,
            attributes,
            root_widget,
            base_color: Color::BLACK,
            native_layers: true,
        }
    }

    /// Ferment patch: a window that never shows a native layer. On Windows its
    /// swap chain is then made for the window itself.
    pub fn without_native_layers(mut self) -> Self {
        self.native_layers = false;
        self
    }

    /// Sets the base color of the new window.
    ///
    /// The base color is the color of the background which all widgets in the window draw on top of.
    /// Masonry's current default theme assumes that this will be a very dark color for sufficient contrast.
    /// This is most useful for apps which want to for example support light mode.
    ///
    /// Please note that it is not currently supported to modify this once the app is running.
    /// This is not a fundamental limitation, and is only due to missing api design.
    pub fn with_base_color(mut self, base_color: Color) -> Self {
        self.base_color = base_color;
        self
    }
}

/// Per-Window state
pub struct Window {
    id: WindowId,
    pub(crate) handle: Arc<WindowHandle>,
    pub(crate) accesskit_adapter: Adapter,
    event_reducer: WindowEventReducer,
    former_click: FormerClick,
    pub(crate) render_root: RenderRoot,
    pub(crate) base_color: Color,
    gpu_frames: GpuFrames,
    frame_pace: FramePace,
    submitted_frames: u64,
    /// Ferment patch: the base color of the last frame shown, if the last
    /// plan Masonry painted reached the screen. An animation frame that
    /// changes nothing then keeps that frame (see `redraw`).
    shown: Option<Color>,
    #[cfg(target_os = "macos")]
    native_layers: crate::external_layers::NativeLayers,
    #[cfg(target_os = "windows")]
    native_layers: crate::composition::NativeLayers,
    /// The tree of this window's visual and its native layers. It outlives a
    /// surface (a minimized window has none): a window takes only one.
    #[cfg(target_os = "windows")]
    composition: Option<crate::composition::Composition>,
    /// Make that tree with the window's first surface.
    #[cfg(target_os = "windows")]
    composed: bool,
}

/// Coalesce dirty redraw requests onto the window's display cadence. This
/// schedules no animation or idle repaint and never changes project time.
#[derive(Default)]
struct FramePace {
    period: Option<Duration>,
    next: Option<PollInstant>,
}

impl FramePace {
    fn admit(&mut self, now: PollInstant, refresh_millihertz: Option<u32>) -> bool {
        let period = refresh_millihertz
            .filter(|rate| (1_000..=1_000_000).contains(rate))
            .map_or(Duration::from_nanos(16_666_667), |rate| {
                Duration::from_secs_f64(1000. / f64::from(rate))
            });
        if self.period != Some(period) {
            self.period = Some(period);
            self.next = None;
        }
        self.next = Some(match self.next {
            None => now + period,
            Some(next) if now < next => {
                // A drawable and the host sleep come from independent clocks.
                // Count an early wake in its own slot without moving the phase.
                let tolerance = (period / 8).min(Duration::from_millis(1));
                if next.duration_since(now) > tolerance {
                    return false;
                }
                next + period
            }
            Some(next) => {
                // Skip missed display slots, without a catch-up burst or drift.
                let until =
                    period.as_nanos() - now.duration_since(next).as_nanos() % period.as_nanos();
                now + Duration::from_nanos(until as u64)
            }
        });
        true
    }
}

/// Ferment patch: the further presses of a double click whose first press
/// replaced the content of its window ([`DriverCtx::replace_window`]) are not
/// for the new one.
#[derive(Default)]
struct FormerClick {
    going_on: bool,
}

impl FormerClick {
    /// Whether the new content takes this event.
    fn admit(&mut self, event: &PointerEvent) -> bool {
        let PointerEvent::Down(press) = event else {
            return true;
        };
        self.going_on &= press.state.count > 1;
        !self.going_on
    }
}

/// Bounded submissions on the existing renderer queue. Completion only retires
/// a token; it never retains a window or touches a removed widget tree.
#[derive(Default)]
struct GpuFrames {
    pending: VecDeque<Arc<AtomicBool>>,
    device: Option<usize>,
    deferred: bool,
    occluded: bool,
}

impl GpuFrames {
    const LIMIT: usize = 2;

    fn reset(&mut self) {
        *self = Self {
            occluded: self.occluded,
            ..Self::default()
        };
    }

    fn retire(&mut self) {
        while self
            .pending
            .front()
            .is_some_and(|done| done.load(Ordering::Acquire))
        {
            self.pending.pop_front();
        }
    }

    fn admit(&mut self, resizing: bool) -> bool {
        self.retire();
        let ready = self.has_capacity(resizing);
        self.deferred = !ready;
        ready
    }

    fn has_capacity(&self, resizing: bool) -> bool {
        self.pending.len() < Self::LIMIT && (!resizing || self.pending.is_empty())
    }

    fn submitted(&mut self, queue: &wgpu::Queue) {
        let done = Arc::new(AtomicBool::new(false));
        self.pending.push_back(done.clone());
        queue.on_submitted_work_done(move || done.store(true, Ordering::Release));
    }
}

/// All windows share a device request. A second redraw must not skip the
/// delay after the first window failed to get the card.
#[derive(Default)]
struct Graphics {
    generation: Option<u64>,
    deadline: Option<PollInstant>,
    attempts: u32,
    last_error: Option<String>,
    stopped: bool,
}

impl Graphics {
    fn lost(&mut self, generation: u64, stopped: bool, now: PollInstant) -> bool {
        if self.generation.is_some_and(|seen| seen >= generation) {
            return false;
        }
        let already_stopped = self.stopped && stopped;
        *self = Self {
            generation: Some(generation),
            stopped,
            ..Self::default()
        };
        // Give the editor a chance to show why the picture stopped.
        self.pause(now, already_stopped);
        true
    }

    fn pause(&mut self, now: PollInstant, stopped: bool) {
        let delay = if stopped {
            Duration::from_secs(16)
        } else {
            Duration::from_millis(250 << self.attempts.min(4))
        };
        self.deadline = Some(now + delay);
        self.attempts = self.attempts.saturating_add(1);
    }

    fn failed(&mut self, now: PollInstant, stopped: bool, reason: String) {
        if self.last_error.as_ref() != Some(&reason) {
            tracing::warn!(%reason, "waiting for window graphics");
            self.last_error = Some(reason);
        }
        self.pause(now, stopped);
    }

    fn retry(&mut self, now: PollInstant) -> bool {
        self.deadline.take_if(|deadline| *deadline <= now).is_some()
    }

    fn ready(&mut self) {
        self.last_error = None;
        self.attempts = 0;
    }
}

impl Window {
    pub(crate) fn new(
        window_id: WindowId,
        handle: Arc<WindowHandle>,
        accesskit_adapter: Adapter,
        root_widget: NewWidget<dyn Widget>,
        signal_sender: Sender<(WindowId, RenderRootSignal)>,
        default_properties: Arc<DefaultProperties>,
        base_color: Color,
        size: PhysicalSize<u32>,
        scale_factor: f64,
    ) -> Self {
        Self {
            id: window_id,
            handle,
            accesskit_adapter,
            event_reducer: WindowEventReducer::default(),
            former_click: FormerClick::default(),
            render_root: new_render_root(
                window_id,
                root_widget,
                signal_sender,
                default_properties,
                size,
                scale_factor,
            ),
            base_color,
            gpu_frames: GpuFrames::default(),
            frame_pace: FramePace::default(),
            submitted_frames: 0,
            shown: None,
            #[cfg(target_os = "windows")]
            composition: None,
            #[cfg(target_os = "windows")]
            composed: false,
            #[cfg(any(target_os = "macos", target_os = "windows"))]
            native_layers: Default::default(),
        }
    }

    /// Access the underlying [Winit window](WindowHandle) of this window.
    pub fn handle(&self) -> &winit::window::Window {
        &self.handle
    }

    /// Access the [`RenderRoot`] of this window.
    pub fn render_root(&mut self) -> &mut RenderRoot {
        &mut self.render_root
    }

    /// Access base color of this window.
    pub fn base_color(&mut self) -> &mut Color {
        &mut self.base_color
    }
}

/// The widget tree of a window, which reports its signals under the window's id.
fn new_render_root(
    window_id: WindowId,
    root_widget: NewWidget<dyn Widget>,
    signal_sender: Sender<(WindowId, RenderRootSignal)>,
    default_properties: Arc<DefaultProperties>,
    size: PhysicalSize<u32>,
    scale_factor: f64,
) -> RenderRoot {
    RenderRoot::new(
        root_widget,
        move |signal| {
            signal_sender.clone().send((window_id, signal)).unwrap();
        },
        RenderRootOptions {
            default_properties,
            use_system_fonts: true,
            size_policy: WindowSizePolicy::User,
            size,
            scale_factor,
            test_font: None,
        },
    )
}

impl Debug for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Window")
            .field("id", &self.id)
            .field("handle", &self.handle)
            .field("event_reducer", &self.event_reducer)
            .field("render_root", &self.render_root)
            .field("base_color", &self.base_color)
            .finish_non_exhaustive()
    }
}

/// The state of the Masonry application.
///
/// If you run Masonry from an external Winit event loop, create a
/// `MasonryState` via [`MasonryState::new`] and forward events to it via the appropriate method (e.g.,
/// calling [`handle_window_event`](MasonryState::handle_window_event) in [`window_event`](ApplicationHandler::window_event)).
pub struct MasonryState {
    /// The event loop is suspended when the app is e.g. in the background on Android.
    /// We aren't allowed to have any `Surface`s, and we also don't expect to receive any events.
    /// See [`ApplicationHandler::suspended()`] for details.
    is_suspended: bool,
    graphics: Graphics,
    render_cx: RenderContext,
    renderer: ImagingRenderer,
    async_presentation: bool,
    frame_pacing: bool,
    gpu_poll_deadline: Option<PollInstant>,
    // TODO: Winit doesn't seem to let us create these proxies from within the loop
    // The reasons for this are unclear
    event_loop_proxy: EventLoopProxy,
    #[cfg(feature = "tracy")]
    frame: Option<tracing_tracy::client::Frame>,

    window_id_to_handle_id: HashMap<WindowId, HandleId>,

    surfaces: HashMap<HandleId, RenderSurface<'static>>,
    windows: HashMap<HandleId, Window>,

    clipboard_cx: Box<dyn ClipboardProvider>,

    // Is `Some` if the most recently displayed frame was an animation frame.
    last_anim: Option<Instant>,
    signal_receiver: mpsc::Receiver<(WindowId, RenderRootSignal)>,

    signal_sender: Sender<(WindowId, RenderRootSignal)>,
    default_properties: Arc<DefaultProperties>,
    pub(crate) exit: bool,
    /// Windows that are scheduled to be created in the next resumed event.
    new_windows: Vec<NewWindow>,
    need_first_frame: Vec<HandleId>,
    /// Ferment patch: windows closed while they showed native layers. Once the
    /// driver's callbacks of an event return (`handle_signals` ends every
    /// event that calls them), the app learns that their layers went away
    /// (see `report_closed_layers`).
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    closed_with_layers: Vec<WindowId>,
    /// Ferment patch: the app knows that there are no native layers any more.
    #[cfg(target_os = "windows")]
    layers_lost: bool,
}

// TODO - Merge into MasonryState?
struct MainState {
    masonry_state: MasonryState,
    app_driver: Box<dyn AppDriver>,
}

/// The type of the event loop used by Masonry.
///
/// This *will* be changed to allow custom event types, but is implemented this way for expedience
pub type EventLoop = winit::event_loop::EventLoop<MasonryUserEvent>;
/// The type of the event loop builder used by Masonry.
///
/// This *will* be changed to allow custom event types, but is implemented this way for expedience
pub type EventLoopBuilder = winit::event_loop::EventLoopBuilder<MasonryUserEvent>;

/// A proxy used to send events to the event loop
pub type EventLoopProxy = winit::event_loop::EventLoopProxy<MasonryUserEvent>;

// --- MARK: RUN

/// Runs the app to completion.
///
/// This is usually one of the last functions called in your main function.
pub fn run(
    new_windows: Vec<NewWindow>,
    app_driver: impl AppDriver + 'static,
    default_properties: DefaultProperties,
) -> Result<(), EventLoopError> {
    let event_loop = EventLoop::with_user_event().build()?;

    run_with(event_loop, new_windows, app_driver, default_properties)
}

/// Runs the app with the provided event loop to completion.
pub fn run_with(
    // This is passed in mostly to allow configuring the Android app
    event_loop: EventLoop,
    new_windows: Vec<NewWindow>,
    app_driver: impl AppDriver + 'static,
    default_properties: DefaultProperties,
) -> Result<(), EventLoopError> {
    // If no tracing subscriber has been set before, we set our own. If one has
    // already been set, we get an error which we swallow.
    // By now, we're about to take control of the event loop. The user is unlikely
    // to try to set their own subscriber once the event loop has started.
    let _ = masonry_core::app::try_init_tracing();

    let mut main_state = MainState {
        masonry_state: MasonryState::new(
            event_loop.create_proxy(),
            event_loop.owned_display_handle(),
            new_windows,
            default_properties,
        ),
        app_driver: Box::new(app_driver),
    };

    event_loop.run_app(&mut main_state)
}

impl ApplicationHandler<MasonryUserEvent> for MainState {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.masonry_state
            .handle_resumed(event_loop, &mut *self.app_driver);
    }

    fn suspended(&mut self, event_loop: &ActiveEventLoop) {
        self.masonry_state.handle_suspended(event_loop);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        handle_id: HandleId,
        event: WinitWindowEvent,
    ) {
        self.masonry_state.handle_window_event(
            event_loop,
            handle_id,
            event,
            self.app_driver.as_mut(),
        );
    }

    fn device_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        device_id: DeviceId,
        event: WinitDeviceEvent,
    ) {
        self.masonry_state.handle_device_event(
            event_loop,
            device_id,
            event,
            self.app_driver.as_mut(),
        );
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: MasonryUserEvent) {
        self.masonry_state
            .handle_user_event(event_loop, event, self.app_driver.as_mut());
    }

    // The following have empty handlers, but adding this here for future proofing. E.g., memory
    // warning is very likely to be handled for mobile and we in particular want to make sure
    // external event loops can let masonry handle these callbacks.

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.masonry_state.handle_about_to_wait(event_loop);
    }

    fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: winit::event::StartCause) {
        self.masonry_state.handle_new_events(event_loop, cause);
    }

    fn exiting(&mut self, event_loop: &ActiveEventLoop) {
        self.masonry_state.handle_exiting(event_loop);
    }

    fn memory_warning(&mut self, event_loop: &ActiveEventLoop) {
        self.masonry_state.handle_memory_warning(event_loop);
    }
}

impl Debug for MasonryState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MasonryState")
            .field("is_suspended", &self.is_suspended)
            .field("renderer", &self.renderer)
            .field("event_loop_proxy", &self.event_loop_proxy)
            .field("window_id_to_handle_id", &self.window_id_to_handle_id)
            .field("surfaces", &self.surfaces)
            .field("windows", &self.windows)
            .field("last_anim", &self.last_anim)
            .field("signal_receiver", &self.signal_receiver)
            .field("signal_sender", &self.signal_sender)
            .field("default_properties", &self.default_properties)
            .field("exit", &self.exit)
            .field("new_windows", &self.new_windows)
            .field("need_first_frame", &self.need_first_frame)
            .finish_non_exhaustive()
    }
}

impl MasonryState {
    /// Creates the Masonry application's composition root.
    ///
    /// - `event_loop_proxy`: a queue provided by [`EventLoop::create_proxy`](winit::event_loop::EventLoop::create_proxy) to send custom events (mostly accessibility) to your event loop.
    /// - `display`: the display of your event loop, provided by [`EventLoop::owned_display_handle`](winit::event_loop::EventLoop::owned_display_handle).
    /// - `new_windows`: the initial list of windows.
    /// - `default_properties`: the default properties for all the widgets of the app.
    pub fn new(
        event_loop_proxy: EventLoopProxy,
        display: OwnedDisplayHandle,
        new_windows: Vec<NewWindow>,
        default_properties: DefaultProperties,
    ) -> Self {
        tracing::debug!(
            backend = ImagingRenderer::BACKEND_NAME,
            "selected Masonry Winit render backend"
        );

        // Same-binary rollback for native attribution.
        let async_presentation = std::env::var("FERMENT_UI_ASYNC_PRESENT").as_deref() != Ok("0");
        let render_cx = RenderContext::new(display, async_presentation);

        let (signal_sender, signal_receiver) = mpsc::channel::<(WindowId, RenderRootSignal)>();

        let clipboard_cx =
            ClipboardContext::new().map(|cx| -> Box<dyn ClipboardProvider> { Box::new(cx) });
        let clipboard_cx = if cfg!(target_os = "linux") {
            // If we're running on Linux, we might fail to get the clipboard context because
            // we're using Wayland, so we fall back to NopClipboardContext to be safe.
            clipboard_cx.unwrap_or_else(|_| Box::new(NopClipboardContext))
        } else {
            clipboard_cx.unwrap()
        };

        Self {
            is_suspended: true,
            graphics: Graphics::default(),
            render_cx,
            renderer: ImagingRenderer::new(),
            async_presentation,
            frame_pacing: std::env::var("FERMENT_UI_FRAME_PACING").as_deref() != Ok("0"),
            gpu_poll_deadline: None,
            event_loop_proxy,
            #[cfg(feature = "tracy")]
            frame: None,
            signal_receiver,

            last_anim: None,
            window_id_to_handle_id: HashMap::new(),
            windows: HashMap::new(),
            surfaces: HashMap::new(),

            clipboard_cx,

            signal_sender,
            default_properties: Arc::new(default_properties),
            exit: false,
            new_windows,
            need_first_frame: Vec::new(),
            #[cfg(any(target_os = "macos", target_os = "windows"))]
            closed_with_layers: Vec::new(),
            #[cfg(target_os = "windows")]
            layers_lost: false,
        }
    }

    /// Configure how Masonry requests the WGPU device (features and limits).
    ///
    /// This must be called before the first surface/device is created (i.e. before the first
    /// redraw). A good place is [`AppDriver::on_start`].
    ///
    /// `features` is best-effort: Masonry intersects it with `adapter.features()`, so unsupported
    /// feature bits are ignored.
    ///
    /// This method will return `false` if it was called too late and a device had already been
    /// created.
    pub fn set_wgpu_device_options(
        &mut self,
        features: wgpu::Features,
        limits: WgpuLimits,
    ) -> bool {
        self.render_cx.set_wgpu_device_options(features, limits)
    }

    /// Add extra WGPU features to request when creating the device.
    ///
    /// This must be called before the first surface/device is created (i.e. before the first
    /// redraw). A good place is [`AppDriver::on_start`].
    ///
    /// This method will return `false` if it was called too late and a device had already been
    /// created.
    pub fn add_wgpu_features(&mut self, features: wgpu::Features) -> bool {
        self.render_cx.add_wgpu_features(features)
    }

    /// Configure the WGPU limits strategy used when requesting the device.
    ///
    /// This must be called before the first surface/device is created (i.e. before the first
    /// redraw). A good place is [`AppDriver::on_start`].
    ///
    /// This method will return `false` if it was called too late and a device had already been
    /// created.
    pub fn set_wgpu_limits(&mut self, limits: WgpuLimits) -> bool {
        self.render_cx.set_wgpu_limits(limits)
    }

    // --- MARK: RESUMED
    /// Delegate method for [`ApplicationHandler::resumed()`].
    pub fn handle_resumed(&mut self, event_loop: &ActiveEventLoop, app_driver: &mut dyn AppDriver) {
        if !self.is_suspended {
            // Short-circuiting since we have already
            // handled the resumed event before this.
            return;
        }

        self.is_suspended = false;

        // Surfaces for existing windows will be recreated on-demand in the redraw method

        // Create new windows.
        if !self.new_windows.is_empty() {
            for new_window in std::mem::take(&mut self.new_windows) {
                self.create_window(event_loop, new_window);
            }
            // TODO: This is wrong in the case where the driver tries to create a window whilst suspended
            // The on_start would be called twice.
            app_driver.on_start(self);
        }

        self.handle_signals(event_loop, app_driver);
    }

    /// Open the first window after all previous roots were closed. Keep the
    /// device, renderer and event routing owned by this application instance.
    pub fn reopen(
        &mut self,
        event_loop: &ActiveEventLoop,
        window: NewWindow,
        driver: &mut dyn AppDriver,
    ) {
        debug_assert!(self.windows.is_empty());
        self.create_window(event_loop, window);
        if !self.is_suspended {
            driver.on_start(self);
            self.handle_signals(event_loop, driver);
        }
    }

    // --- MARK: SUSPENDED
    /// Delegate method for [`ApplicationHandler::suspended()`].
    pub fn handle_suspended(&mut self, _event_loop: &ActiveEventLoop) {
        if self.is_suspended {
            // Short-circuiting since we have already
            // handled the suspended event before this.
            return;
        }

        self.is_suspended = true;
        for window in self.windows.values_mut() {
            window.frame_pace = FramePace::default();
        }

        // All surfaces needs to be cleared when suspended.
        // They will be recreated when resumed.
        self.surfaces.clear();
    }

    pub(crate) fn create_window(&mut self, event_loop: &ActiveEventLoop, new_window: NewWindow) {
        if self.window_id_to_handle_id.contains_key(&new_window.id) {
            panic!(
                "attempted to create a window with id {:?} but a window with that id already exists",
                new_window.id
            );
        }

        if self.is_suspended {
            // Wait until resumed before creating the windows.
            self.new_windows.push(new_window);

            return;
        }

        self.try_create_window(event_loop, new_window)
            .expect("native window creation failed");
    }

    pub(crate) fn try_create_window(
        &mut self,
        event_loop: &ActiveEventLoop,
        new_window: NewWindow,
    ) -> Result<(), WindowCreationError> {
        if self.has_window(new_window.id) {
            return Err(WindowCreationError::DuplicateId(new_window.id));
        }
        if self.is_suspended {
            return Err(WindowCreationError::Suspended);
        }

        // TODO: move this check to modification of base_color once winit exposes window transparency state
        if !new_window.attributes.transparent && new_window.base_color.components[3] != 1. {
            tracing::warn!(
                window_id = ?new_window.id,
                "New window with non-opaque base color doesn't support transparency - \
                you should call `.with_transparent(true)` on the new window's `WindowAttributes`."
            );
        }

        let visible = new_window.attributes.visible;
        // We always create the window as invisible so that we can
        // render the first frame before showing it to avoid flashing.
        let handle = event_loop
            .create_window(new_window.attributes.with_visible(false))
            .map_err(WindowCreationError::Os)?;
        if visible {
            // We defer the rendering of the first frame to the handle_signals method because
            // we want to handle any signals caused by the initial layout before we render.
            self.need_first_frame.push(handle.id());
        }

        let adapter =
            Adapter::with_event_loop_proxy(event_loop, &handle, self.event_loop_proxy.clone());
        let handle = Arc::new(handle);

        let handle_id = handle.id();
        let scale_factor = handle.scale_factor();
        let size = content_size(&handle);

        #[cfg_attr(
            not(target_os = "windows"),
            expect(unused_mut, reason = "set on Windows")
        )]
        let mut window = Window::new(
            new_window.id,
            handle,
            adapter,
            new_window.root_widget,
            self.signal_sender.clone(),
            self.default_properties.clone(),
            new_window.base_color,
            size,
            scale_factor,
        );
        #[cfg(target_os = "windows")]
        {
            window.composed = new_window.native_layers;
        }

        tracing::debug!(window_id = window.id.trace(), handle=?handle_id, "creating window");
        self.window_id_to_handle_id.insert(window.id, handle_id);
        self.windows.insert(handle_id, window);
        Ok(())
    }

    /// Whether a window has this id, or one that waits to be created.
    fn has_window(&self, id: WindowId) -> bool {
        self.window_id_to_handle_id.contains_key(&id)
            || self.new_windows.iter().any(|window| window.id == id)
    }

    /// Ferment patch: see [`DriverCtx::replace_window`].
    pub(crate) fn replace_window(&mut self, window_id: WindowId, new_window: NewWindow) {
        let new_id = new_window.id;
        assert!(
            !self.has_window(new_id),
            "attempted to show a window with id {new_id:?} but a window with that id already exists",
        );
        tracing::debug!(
            window_id = window_id.trace(),
            new_window_id = new_id.trace(),
            "replacing window"
        );
        let handle_id = self
            .window_id_to_handle_id
            .remove(&window_id)
            .unwrap_or_else(|| panic!("could not find window for id {window_id:?}"));
        self.window_id_to_handle_id.insert(new_id, handle_id);
        let window = self.windows.get_mut(&handle_id).unwrap();

        // Set again on the native window what its content decides.
        window.handle.set_ime_allowed(false);
        window.handle.set_cursor(CursorIcon::Default);
        window.handle.set_title(&new_window.attributes.title);
        window
            .handle
            .set_min_inner_size(new_window.attributes.min_inner_size);

        // The native layers of the former content leave with the first frame of
        // the new one. Until then they keep their last picture, as the window does.
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        if !window.native_layers.is_empty() {
            self.closed_with_layers.push(window_id);
        }

        let access_tree_active = window.render_root.access_tree_active();
        window.render_root = new_render_root(
            new_id,
            new_window.root_widget,
            self.signal_sender.clone(),
            self.default_properties.clone(),
            content_size(&window.handle),
            window.handle.scale_factor(),
        );
        // The system tells a window these things once, not once for each content.
        if access_tree_active {
            window
                .render_root
                .handle_window_event(WindowEvent::EnableAccessTree);
        }
        if !window.handle.has_focus() {
            window
                .render_root
                .handle_text_event(TextEvent::WindowFocusChange(false));
        }
        window.id = new_id;
        window.base_color = new_window.base_color;
        window.former_click = FormerClick { going_on: true };
        window.shown = None;
        window.submitted_frames = 0;
        window.handle.request_redraw();
    }

    pub(crate) fn close_window(&mut self, window_id: WindowId) {
        tracing::debug!(window_id = window_id.trace(), "closing window");
        let window_id = self
            .window_id_to_handle_id
            .remove(&window_id)
            .unwrap_or_else(|| panic!("could not find window for id {window_id:?}"));
        // Ferment patch (#186): on Windows, dropping the winit window only posts its destroy
        // message, and after a quit the event loop ends before it handles that message. Hide
        // the window before its surface goes, so that it is never on screen without content
        // (Windows shows such a window white).
        #[cfg(target_os = "windows")]
        if let Some(window) = self.windows.get(&window_id) {
            window.handle.set_visible(false);
        }
        self.surfaces.remove(&window_id);
        let window = self.windows.remove(&window_id).unwrap();
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        if !window.native_layers.is_empty() {
            self.closed_with_layers.push(window.id);
        }

        // HACK: When we exit, on some systems (known to happen with Wayland on KDE),
        // the IME state gets preserved until the app next opens. We work around this by force-deleting
        // the IME state just before exiting.
        window.handle.set_ime_allowed(false);
    }

    // --- MARK: REDRAW
    fn redraw(&mut self, handle_id: HandleId, app_driver: &mut dyn AppDriver) {
        let _span = info_span!("redraw");
        let generation = app_driver.graphics_generation();
        if *self.graphics.generation.get_or_insert(generation) != generation {
            // DropGraphics is in the event queue. Do not touch the old device.
            return;
        }
        if self.graphics.stopped {
            self.graphics.stopped = app_driver.graphics_stopped();
        }
        if self.graphics.deadline.is_some() && !self.surfaces.contains_key(&handle_id) {
            return;
        }
        #[cfg(target_os = "windows")]
        self.report_lost_layers(app_driver);

        let window = self.windows.get_mut(&handle_id).unwrap();
        let size = window.render_root.size();
        if size.width == 0 || size.height == 0 {
            // Surface can't have a dimension of zero, remove the stale surface to save memory.
            self.surfaces.remove(&handle_id);
            window.gpu_frames.deferred = false;
            window.frame_pace = FramePace::default();
            window.shown = None;
            return;
        }

        #[cfg(target_os = "macos")]
        let acquiring = if let Some(drawables) = self
            .surfaces
            .get_mut(&handle_id)
            .and_then(|surface| surface.drawables.as_mut())
            .filter(|drawables| drawables.pending)
        {
            // A window must have a drawable before consuming a display slot.
            // Keep it until the GPU queue and frame clock both admit the frame.
            if !drawables.available() {
                return;
            }
            true
        } else {
            false
        };
        #[cfg(target_os = "windows")]
        let acquiring = if let Some(slots) = self
            .surfaces
            .get_mut(&handle_id)
            .and_then(|surface| surface.slots.as_mut())
            .filter(|slots| slots.pending || slots.paced)
        {
            // As on macOS: this frame took its display slot when it asked, and
            // keeps it until the GPU queue admits the frame too.
            if slots.pending && !slots.ended() {
                return;
            }
            slots.paced = true;
            true
        } else {
            false
        };
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        let acquiring = false;
        let software_paced =
            cfg!(target_os = "macos") && self.async_presentation && self.frame_pacing;

        if self.async_presentation {
            if let Some(device) = window.gpu_frames.device {
                // Poll only completed work. Waiting for a frame here serializes
                // native input, CPU encoding and GPU execution on the UI thread.
                if let Err(err) = self.render_cx.devices[device]
                    .device
                    .poll(wgpu::PollType::Poll)
                {
                    tracing::error!("Polling UI GPU completion failed: {err}");
                }
            }
            let resizing = self.surfaces.get(&handle_id).is_none_or(|surface| {
                surface.config.width != size.width || surface.config.height != size.height
            });
            if !window.gpu_frames.admit(resizing) {
                return;
            }
            if self.frame_pacing
                && (if software_paced {
                    acquiring || window.shown.is_none()
                } else {
                    !acquiring
                })
                && !window.frame_pace.admit(
                    PollInstant::now(),
                    window
                        .handle
                        .current_monitor()
                        .and_then(|monitor| monitor.refresh_rate_millihertz()),
                )
            {
                window.gpu_frames.deferred = true;
                return;
            }
        }

        #[cfg(target_os = "windows")]
        if let Some(slots) = self
            .surfaces
            .get_mut(&handle_id)
            .and_then(|surface| surface.slots.as_mut())
        {
            slots.paced = false;
        }

        let mut drawable = None;
        #[cfg(target_os = "macos")]
        if let Some(surface) = self.surfaces.get_mut(&handle_id)
            && let Some(drawables) = surface.drawables.as_mut().filter(|d| d.pending)
        {
            let result = drawables.take();
            if matches!(
                result,
                wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Validation
            ) {
                self.render_cx.devices[surface.dev_id].surface_lost(app_driver);
                if app_driver.graphics_generation() != generation {
                    return;
                }
            }
            let changing = surface.config.width != size.width
                || surface.config.height != size.height
                || surface.requested_mode.is_some()
                || surface.resizing != crate::vello_util::window_is_in_live_resize(&window.handle);
            if !changing {
                match result {
                    wgpu::CurrentSurfaceTexture::Success(texture)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => drawable = Some(texture),
                    wgpu::CurrentSurfaceTexture::Occluded => return,
                    wgpu::CurrentSurfaceTexture::Timeout => {
                        window.handle.request_redraw();
                        return;
                    }
                    // Retry acquisition on the ordinary native surface path, which
                    // can recover an outdated swap chain and reports other errors.
                    _ => window.shown = None,
                }
            }
        }

        // Get the existing surface or create a new one
        let surface = if let Some(surface) = self.surfaces.get_mut(&handle_id) {
            if let Some(mode) = surface.requested_mode.take() {
                self.render_cx.set_present_mode(surface, mode);
            }
            // The window might have been resized, make sure the surface dimensions match.
            if surface.config.width != size.width || surface.config.height != size.height {
                let _span = tracing::info_span!("Resizing surface").entered();
                self.render_cx
                    .resize_surface(surface, size.width, size.height);
            }
            surface
        } else {
            // A new surface shows nothing yet.
            window.shown = None;
            let mode = if software_paced {
                wgpu::PresentMode::AutoNoVsync
            } else {
                wgpu::PresentMode::AutoVsync
            };
            self.render_cx.prepare(generation);
            #[cfg(target_os = "windows")]
            let surface = match create_composed_surface(
                &mut self.render_cx,
                window,
                size,
                mode,
                app_driver,
                generation,
            ) {
                Ok(Some(surface)) => Ok(surface),
                Err(error) => Err(error),
                Ok(None) => {
                    if window.composed && !crate::external_layers::enabled() {
                        // Before this window paints; the others repaint once
                        // `report_lost_layers` runs.
                        window.composed = false;
                        app_driver.on_native_layers_lost();
                        if !window.native_layers.is_empty() {
                            repaint_layers(window);
                            window.native_layers = Default::default();
                            self.closed_with_layers.push(window.id);
                        }
                    }
                    create_surface(
                        &mut self.render_cx,
                        window.handle.clone(),
                        size,
                        mode,
                        app_driver,
                    )
                }
            };
            #[cfg(not(target_os = "windows"))]
            let surface = create_surface(
                &mut self.render_cx,
                window.handle.clone(),
                size,
                mode,
                app_driver,
            );
            let surface = match surface {
                Ok(surface) => surface,
                Err(error) => {
                    if let Some(device) = self.render_cx.devices.first() {
                        device.surface_lost(app_driver);
                    } else {
                        self.render_cx = self.render_cx.replacement();
                    }
                    if generation == app_driver.graphics_generation() {
                        self.graphics.failed(
                            PollInstant::now(),
                            app_driver.graphics_stopped(),
                            error.to_string(),
                        );
                    }
                    return;
                }
            };
            self.surfaces.insert(handle_id, surface);
            self.surfaces.get_mut(&handle_id).unwrap()
        };

        if generation != app_driver.graphics_generation() {
            return;
        }
        let now = Instant::now();
        // TODO: this calculation uses wall-clock time of the paint call, which
        // potentially has jitter.
        //
        // See https://github.com/linebender/druid/issues/85 for discussion.
        let last = self.last_anim.take();
        let elapsed = last.map(|t| now.duration_since(t)).unwrap_or_default();

        window
            .render_root
            .handle_window_event(WindowEvent::AnimFrame(elapsed));

        // If this animation will continue, store the time.
        // If a new animation starts, then it will have zero reported elapsed time.
        let animation_continues = window.render_root.needs_anim();
        self.last_anim = animation_continues.then_some(now);

        // Ferment patch: an animation frame that painted, moved and described
        // nothing new keeps the frame already on screen — no scene, no GPU
        // work, no present. Polls that ride on animation frames (a playing
        // clock, a pending save) then cost no window frames.
        if window.shown == Some(window.base_color) && !window.render_root.needs_redraw() {
            return;
        }

        #[cfg(target_os = "macos")]
        self.render_cx.sync_live_resize(surface, &window.handle);

        #[cfg(target_os = "macos")]
        if self.async_presentation
            && window.shown.is_some()
            && !surface.resizing
            && drawable.is_none()
        {
            if surface.drawables.is_none() {
                surface.drawables = crate::vello_util::Drawables::new(
                    surface.surface.clone(),
                    Arc::downgrade(&window.handle),
                )
                .ok();
            }
            if surface.drawables.as_mut().is_some_and(|d| d.begin()) {
                return;
            }
        }
        // On DX12 a free frame slot comes first, waited for on its own thread.
        // Painting before that would leave the frame without a place to go.
        #[cfg(target_os = "windows")]
        if self.async_presentation && self.render_cx.own_slot_wait {
            if surface.slots.is_none() {
                surface.slots = crate::vello_util::FrameSlots::new(
                    &surface.surface,
                    Arc::downgrade(&window.handle),
                );
            }
            if let Some(slots) = surface.slots.as_mut() {
                if window.shown.is_none() {
                    // A window's first frame goes out at once.
                    slots.take(&surface.surface);
                } else if slots.begin(&surface.surface) {
                    return;
                }
            }
        }
        // What changes in the layers from here on shows with this frame.
        #[cfg(target_os = "windows")]
        if let Some(composition) = &window.composition {
            composition.hold();
        }
        let (visual_layers, tree_update) = window.render_root.redraw();
        // Ferment patch: `External` placeholders become transparent holes in
        // painter order; their native layers sit under the window's layer.
        // An overlay (the app gives its content) keeps the window's pixels;
        // its layer sits over the window's.
        let sources: HashMap<_, _> = visual_layers
            .layers
            .iter()
            .filter(|layer| matches!(layer.kind, VisualLayerKind::External { .. }))
            .filter_map(|layer| {
                app_driver
                    .external_overlay(window.id, layer.widget_id)
                    .map(|source| (layer.widget_id, source))
            })
            .collect();
        let above = |widget| sources.contains_key(&widget);
        let holes = crate::external_layers::holes(&visual_layers.layers, &above);
        let overlays = crate::external_layers::overlays(&visual_layers.layers, &holes);
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            let mut placeholders =
                crate::external_layers::placeholders(&visual_layers.layers, &above);
            // In-window dialogs can make the editor inert without adding a
            // RenderRoot layer. Suppress its native overlay in that case.
            placeholders.retain(|layer| {
                !layer.above
                    || window
                        .render_root
                        .get_widget(layer.widget_id)
                        .is_some_and(|widget| !widget.ctx().is_inert())
            });
            let occluders = if sources.is_empty() {
                Vec::new()
            } else {
                window.render_root.upper_layer_bounds()
            };
            #[cfg(target_os = "macos")]
            let layers = RenderContext::window_layer(surface).and_then(|window_layer| {
                window.native_layers.sync(
                    &window_layer,
                    &placeholders,
                    &sources,
                    occluders,
                    window.handle.scale_factor(),
                )
            });
            #[cfg(target_os = "windows")]
            let layers = window.composition.as_ref().and_then(|composition| {
                window.native_layers.sync(
                    composition,
                    crate::composition::Gpu {
                        instance: self.render_cx.instance(),
                        device: &self.render_cx.devices[surface.dev_id],
                    },
                    &placeholders,
                    &sources,
                    occluders,
                    window.handle.scale_factor(),
                )
            });
            if let Some(layers) = layers {
                // A presenter asks for the screen's rate with its first frame.
                #[cfg(target_os = "windows")]
                window.native_layers.refresh_screen(&window.handle);
                app_driver.on_external_layers(window.id, &layers);
            }
        }
        let size = window.render_root.size();
        let root_layer = visual_layers
            .root_layer()
            .expect("paint should always produce a root layer");
        let VisualLayerKind::Scene(root_scene) = &root_layer.kind else {
            unreachable!("root_layer always returns a scene layer");
        };
        let frame = PreparedFrame::new(
            size.width,
            size.height,
            window.handle.scale_factor(),
            window.base_color,
            root_scene,
            &overlays,
        );
        let base_color = window.base_color;
        if generation != app_driver.graphics_generation() {
            return;
        }
        let first_frame = window.shown.is_none();
        let shown = Self::render(
            surface,
            window,
            frame,
            &self.render_cx,
            &mut self.renderer,
            app_driver,
            self.async_presentation,
            drawable.take(),
        );
        window.shown = shown.then_some(base_color);
        if first_frame && shown && self.graphics.deadline.is_none() {
            self.graphics.ready();
        }
        // The layers move with the frame that leaves room for them. Without one
        // they wait for the next.
        #[cfg(target_os = "windows")]
        if shown && let Some(composition) = &window.composition {
            composition.commit();
        }
        #[cfg(target_os = "windows")]
        if shown && let Some(slots) = surface.slots.as_mut() {
            slots.free = false;
            if animation_continues {
                // Wait for the next slot while this frame is in flight.
                slots.begin(&surface.surface);
            }
        }
        #[cfg(target_os = "macos")]
        if shown
            && animation_continues
            && !surface.resizing
            && let Some(drawables) = surface.drawables.as_mut()
        {
            // Request the next VSync drawable while this frame is in flight.
            // Waiting until the next software deadline can miss a display slot.
            drawables.begin();
        }
        #[cfg(feature = "tracy")]
        drop(self.frame.take());
        if let Some(tree_update) = tree_update {
            let _span = tracing::info_span!("Updating accessibility tree").entered();
            window.accesskit_adapter.update_if_active(|| tree_update);
        }
        if surface.lost && generation == app_driver.graphics_generation() {
            // A surface can be lost on its own. Recreate just this window's
            // surface, leaving other windows and the graphics device intact.
            self.surfaces.remove(&handle_id);
            self.graphics.failed(
                PollInstant::now(),
                app_driver.graphics_stopped(),
                "window surface lost".into(),
            );
        }
    }

    // --- MARK: RENDER
    #[expect(
        clippy::too_many_arguments,
        reason = "Uses one prepared frame and its drawable"
    )]
    fn render(
        surface: &mut RenderSurface<'_>,
        window: &mut Window,
        frame: PreparedFrame<'_>,
        render_cx: &RenderContext,
        renderer: &mut ImagingRenderer,
        app_driver: &mut dyn AppDriver,
        async_presentation: bool,
        drawable: Option<wgpu::SurfaceTexture>,
    ) -> bool {
        let dev_id = surface.dev_id;
        window.gpu_frames.device = Some(dev_id);
        let device = &render_cx.devices[dev_id].device;
        let queue = &render_cx.devices[dev_id].queue;
        let acquired = drawable.or_else(|| {
            let _span = tracing::info_span!("Acquiring surface texture").entered();
            Self::acquire_surface_texture(surface, window, render_cx)
        });
        let Some(surface_texture) = acquired else {
            if surface.lost {
                render_cx.devices[dev_id].surface_lost(app_driver);
            }
            return false;
        };

        let _render_span = tracing::info_span!(
            "Rendering Masonry window",
            backend = ImagingRenderer::BACKEND_NAME
        )
        .entered();
        let target = ImagingRenderTarget {
            adapter: &render_cx.devices[dev_id].adapter,
            device,
            queue,
            texture: &surface.target_texture,
            view: &surface.target_view,
        };
        let result = app_driver.render_window(target, frame).unwrap_or_else(|| {
            renderer
                .render_to_texture(target, frame)
                .map_err(Into::into)
        });
        if let Err(err) = result {
            tracing::error!(
                backend = ImagingRenderer::BACKEND_NAME,
                "Couldn't render Masonry content into target texture: {err}"
            );
            return false;
        }
        Self::present_surface(
            surface,
            surface_texture,
            window,
            device,
            queue,
            async_presentation,
        );
        true
    }

    fn acquire_surface_texture(
        surface: &mut RenderSurface<'_>,
        window: &Window,
        render_cx: &RenderContext,
    ) -> Option<wgpu::SurfaceTexture> {
        use wgpu::CurrentSurfaceTexture;

        let mut reconfigured = false;
        loop {
            match surface.surface.get_current_texture() {
                // TODO: in case of `Suboptimal`, wgpu recommends reconfiguring the surface. We
                // could consider adding a `RenderSurface::needs_reconfigure` flag, set it in
                // case of `Suboptimal`, and reconfigure before the next acquire.
                CurrentSurfaceTexture::Success(texture)
                | CurrentSurfaceTexture::Suboptimal(texture) => return Some(texture),
                CurrentSurfaceTexture::Outdated if !reconfigured => {
                    let size = window.handle.inner_size();
                    if size.width == 0 || size.height == 0 {
                        return None;
                    }
                    render_cx.resize_surface(surface, size.width, size.height);
                    reconfigured = true;
                }
                // wgpu recommends skipping the frame in these cases.
                reason @ (CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded) => {
                    tracing::debug!(
                        "Skipping frame, swap chain texture not available: '{reason:?}'"
                    );
                    return None;
                }
                other @ CurrentSurfaceTexture::Outdated => {
                    // This is a common occurrence on X11 and Xwayland with NVIDIA drivers
                    // when opening and resizing the window.
                    tracing::error!(
                        "Couldn't get swap chain texture after configuring. Cause: '{other:?}'"
                    );
                    return None;
                }
                CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Validation => {
                    surface.lost = true;
                    return None;
                }
            }
        }
    }

    fn present_surface(
        surface: &RenderSurface<'_>,
        surface_texture: wgpu::SurfaceTexture,
        window: &mut Window,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        async_presentation: bool,
    ) {
        // Copy the new surface content to the surface.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Surface Blit"),
        });
        surface.blitter.copy(
            device,
            &mut encoder,
            &surface.target_view,
            &surface_texture
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default()),
        );
        queue.submit([encoder.finish()]);
        if async_presentation {
            window.gpu_frames.submitted(queue);
        }
        window.handle.pre_present_notify();
        queue.present(surface_texture);
        window.submitted_frames = window.submitted_frames.saturating_add(1);
        if !async_presentation {
            let _render_poll_span =
                tracing::info_span!("Waiting for GPU to finish rendering").entered();
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
    }

    // --- MARK: WINDOW_EVENT
    /// Delegate method for [`ApplicationHandler::window_event()`].
    pub fn handle_window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        handle_id: HandleId,
        event: WinitWindowEvent,
        app_driver: &mut dyn AppDriver,
    ) {
        if self.is_suspended {
            tracing::warn!(
                ?event,
                "Got window event whilst suspended or before window created"
            );
            return;
        };

        let Some(window) = self.windows.get_mut(&handle_id) else {
            tracing::warn!(
                ?event,
                "Got window event for unknown window {:?}",
                handle_id
            );
            return;
        };

        let _span = info_span!("window_event", window_id = window.id.trace()).entered();
        #[cfg(feature = "tracy")]
        if self.frame.is_none() {
            self.frame = Some(tracing_tracy::client::non_continuous_frame!("Masonry"));
        }
        window
            .accesskit_adapter
            .process_event(&window.handle, &event);

        if !matches!(
            event,
            WinitWindowEvent::KeyboardInput {
                is_synthetic: true,
                ..
            }
        ) && let Some(wet) = window
            .event_reducer
            .reduce(window.handle.scale_factor(), &event)
        {
            match wet {
                WindowEventTranslation::Keyboard(k) => {
                    // TODO - Detect in Masonry code instead
                    let action_mod = if cfg!(target_os = "macos") {
                        k.modifiers.meta()
                    } else {
                        k.modifiers.ctrl()
                    };
                    if let Key::Character(c) = &k.key
                        && c.as_str().eq_ignore_ascii_case("v")
                        && action_mod
                        && k.state == KeyState::Down
                    {
                        match self.clipboard_cx.get_contents() {
                            Ok(text) => {
                                window
                                    .render_root
                                    .handle_text_event(TextEvent::ClipboardPaste(text));
                            }
                            Err(error) => {
                                tracing::warn!(?error, "Unable to read clipboard contents");
                                // Without text to paste it stays a key press,
                                // so app shortcuts still receive Cmd+V.
                                window.render_root.handle_text_event(TextEvent::Keyboard(k));
                            }
                        }
                    } else {
                        window.render_root.handle_text_event(TextEvent::Keyboard(k));
                    }
                }
                WindowEventTranslation::Pointer(p) => {
                    if window.former_click.admit(&p) {
                        window.render_root.handle_pointer_event(p);
                    }
                }
            }
        }

        match event {
            WinitWindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                window
                    .render_root
                    .handle_window_event(WindowEvent::Rescale(scale_factor));
            }
            WinitWindowEvent::RedrawRequested => {
                self.redraw(handle_id, app_driver);
            }
            WinitWindowEvent::CloseRequested => {
                app_driver.on_close_requested(window.id, &mut DriverCtx::new(self, event_loop));
            }
            WinitWindowEvent::Resized(size) => {
                window
                    .render_root
                    .handle_window_event(WindowEvent::Resize(size));
            }
            WinitWindowEvent::Ime(ime) => {
                let ime = winit_ime_to_masonry(ime);
                window.render_root.handle_text_event(TextEvent::Ime(ime));
            }
            WinitWindowEvent::Focused(new_focus) => {
                window
                    .render_root
                    .handle_text_event(TextEvent::WindowFocusChange(new_focus));
            }
            WinitWindowEvent::Occluded(occluded) => {
                window.gpu_frames.occluded = occluded;
                window.frame_pace = FramePace::default();
                // A hidden window may have completed layout and paint without
                // obtaining a drawable. Retry on exposure even when the GPU
                // queue had capacity and no further widget changes are due.
                if !occluded && (window.shown.is_none() || window.gpu_frames.deferred) {
                    window.handle.request_redraw();
                }
            }
            _ => (),
        }

        self.handle_signals(event_loop, app_driver);
        if self.exit {
            event_loop.exit();
        }
    }

    /// Ferment patch: each window closed while it showed native layers reports
    /// an empty list once, so the host stops presenting into them.
    fn report_closed_layers(&mut self, app_driver: &mut dyn AppDriver) {
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        for window in std::mem::take(&mut self.closed_with_layers) {
            app_driver.on_external_layers(window, &[]);
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        let _ = app_driver;
    }

    /// Ferment patch: once native layers are lost, the app draws its pictures
    /// in its windows, and each widget that left its place to a layer paints.
    #[cfg(target_os = "windows")]
    fn report_lost_layers(&mut self, app_driver: &mut dyn AppDriver) {
        if crate::external_layers::enabled() || std::mem::replace(&mut self.layers_lost, true) {
            return;
        }
        app_driver.on_native_layers_lost();
        for window in self.windows.values_mut() {
            if !window.native_layers.is_empty() {
                repaint_layers(window);
                window.handle.request_redraw();
            }
        }
    }

    // --- MARK: DEVICE_EVENT
    /// Delegate method for [`ApplicationHandler::device_event()`].
    pub fn handle_device_event(
        &mut self,
        _: &ActiveEventLoop,
        _: DeviceId,
        _: WinitDeviceEvent,
        _: &mut dyn AppDriver,
    ) {
    }

    fn drop_graphics(&mut self, generation: u64, driver: &mut dyn AppDriver) {
        if !self
            .graphics
            .lost(generation, driver.graphics_stopped(), PollInstant::now())
        {
            return;
        }
        driver.on_graphics_dropped();
        // Drop the request channels too. The acquisition threads exit without
        // making the event loop wait for a drawable or a DX12 frame slot.
        self.surfaces.clear();
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        for window in self.windows.values_mut() {
            if !window.native_layers.is_empty() {
                driver.on_external_layers(window.id, &[]);
            }
            // Core Animation retains layers attached to the view.
            #[cfg(target_os = "macos")]
            window.native_layers.detach();
            // Even an empty DirectComposition tree can keep the black Solid.
            window.native_layers = Default::default();
            #[cfg(target_os = "windows")]
            {
                window.composition = None;
            }
        }
        self.renderer = ImagingRenderer::new();
        for window in self.windows.values_mut() {
            window.gpu_frames.reset();
            window.frame_pace = FramePace::default();
            window.shown = None;
        }
        self.render_cx = self.render_cx.replacement();
    }

    // --- MARK: USER_EVENT
    /// Delegate method for [`ApplicationHandler::user_event()`].
    pub fn handle_user_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        event: MasonryUserEvent,
        app_driver: &mut dyn AppDriver,
    ) {
        match event {
            MasonryUserEvent::DropGraphics(generation) => {
                self.drop_graphics(generation, app_driver);
                return;
            }
            MasonryUserEvent::AccessKit(handle_id, event) => {
                let Some(window) = self.windows.get_mut(&handle_id) else {
                    tracing::warn!(handle = ?handle_id, "Got accesskit user event for unknown window");
                    return;
                };
                match event {
                    // Note that this event can be called at any time, even multiple times if
                    // the user restarts their screen reader.
                    accesskit_winit::WindowEvent::InitialTreeRequested => {
                        window
                            .render_root
                            .handle_window_event(WindowEvent::EnableAccessTree);
                    }
                    accesskit_winit::WindowEvent::ActionRequested(action_request) => {
                        window.render_root.handle_access_event(action_request);
                    }
                    accesskit_winit::WindowEvent::AccessibilityDeactivated => {
                        window
                            .render_root
                            .handle_window_event(WindowEvent::DisableAccessTree);
                    }
                }
            }
            MasonryUserEvent::AsyncAction(window_id, action) => {
                if !self.window_id_to_handle_id.contains_key(&window_id) {
                    tracing::warn!(id = ?window_id, "Got action user event for unknown window");
                    return;
                }
                app_driver.on_async_action(
                    window_id,
                    &mut DriverCtx::new(self, event_loop),
                    action,
                );
            }
        }

        self.handle_signals(event_loop, app_driver);
    }

    // --- MARK: EMPTY WINIT HANDLERS
    /// Delegate method for [`ApplicationHandler::about_to_wait()`].
    /// Call after choosing the host's control flow: pending GPU completions may
    /// shorten its sleep, never postpone an earlier application deadline.
    pub fn handle_about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        // Ferment patch: overlay lines follow their sources between frames,
        // without a window redraw; layers learn their screen's EDR headroom.
        #[cfg(target_os = "macos")]
        for window in self.windows.values_mut() {
            window
                .native_layers
                .refresh_overlays(window.handle.scale_factor());
            window.native_layers.refresh_headroom(false);
        }
        #[cfg(target_os = "windows")]
        for (handle, window) in &mut self.windows {
            let (Some(composition), Some(surface)) =
                (&window.composition, self.surfaces.get(handle))
            else {
                continue;
            };
            window.native_layers.refresh_screen(&window.handle);
            // Before its first frame a new surface would show empty.
            if window.shown.is_some() {
                window.native_layers.refresh_overlays(
                    composition,
                    crate::composition::Gpu {
                        instance: self.render_cx.instance(),
                        device: &self.render_cx.devices[surface.dev_id],
                    },
                    window.handle.scale_factor(),
                );
                composition.commit();
            }
        }
        if let Some(previous) = self.gpu_poll_deadline.take()
            && event_loop.control_flow() == ControlFlow::WaitUntil(previous)
        {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
        if !self.is_suspended && self.graphics.retry(PollInstant::now()) {
            for (handle, window) in &self.windows {
                if !self.surfaces.contains_key(handle) {
                    window.handle.request_redraw();
                }
            }
        }
        if !self.async_presentation && self.graphics.deadline.is_none() {
            return;
        }
        let devices: HashSet<_> = self
            .windows
            .iter()
            .filter(|(_, window)| !window.gpu_frames.pending.is_empty())
            .filter_map(|(_, window)| window.gpu_frames.device)
            .collect();
        for id in devices {
            if let Err(err) = self.render_cx.devices[id].device.poll(wgpu::PollType::Poll) {
                tracing::error!("Polling UI GPU completion failed: {err}");
            }
        }
        let mut pending = false;
        let now = PollInstant::now();
        let mut wake = self.graphics.deadline.filter(|_| !self.is_suspended);
        for (handle_id, window) in &mut self.windows {
            window.gpu_frames.retire();
            pending |= !window.gpu_frames.pending.is_empty();
            let size = window.render_root.size();
            let resizing = self.surfaces.get(handle_id).is_none_or(|surface| {
                surface.config.width != size.width || surface.config.height != size.height
            });
            if window.gpu_frames.deferred
                && !window.gpu_frames.occluded
                && !self.is_suspended
                && window.gpu_frames.has_capacity(resizing)
            {
                if let Some(next) = window.frame_pace.next.filter(|next| *next > now) {
                    wake = Some(wake.map_or(next, |earlier: PollInstant| earlier.min(next)));
                } else {
                    window.gpu_frames.deferred = false;
                    window.handle.request_redraw();
                }
            }
        }
        if pending {
            let poll = now + Duration::from_millis(2);
            wake = Some(wake.map_or(poll, |earlier| earlier.min(poll)));
        }
        if let Some(deadline) = wake {
            match event_loop.control_flow() {
                ControlFlow::Poll => (),
                ControlFlow::WaitUntil(earlier) if earlier <= deadline => (),
                _ => {
                    self.gpu_poll_deadline = Some(deadline);
                    event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
                }
            }
        }
    }

    /// Delegate method for [`ApplicationHandler::new_events()`].
    pub fn handle_new_events(&mut self, _: &ActiveEventLoop, _: winit::event::StartCause) {}

    /// Delegate method for [`ApplicationHandler::exiting()`].
    pub fn handle_exiting(&mut self, _: &ActiveEventLoop) {}

    /// Delegate method for [`ApplicationHandler::memory_warning()`].
    pub fn handle_memory_warning(&mut self, _: &ActiveEventLoop) {}

    // --- MARK: SIGNALS
    fn handle_signals(&mut self, event_loop: &ActiveEventLoop, app_driver: &mut dyn AppDriver) {
        if self.is_suspended {
            tracing::warn!("Tried to handle a signal whilst suspended");
            return;
        }

        let mut need_redraw = HashSet::<HandleId>::new();

        loop {
            let Some((window_id, signal)) = self.signal_receiver.try_iter().next() else {
                break;
            };

            let Some(handle_id) = self.window_id_to_handle_id.get(&window_id) else {
                tracing::warn!(id = ?window_id, signal = ?signal, "Got a signal for an unknown window");
                continue;
            };

            let window = self.windows.get_mut(handle_id).unwrap();
            let handle = &window.handle;

            match signal {
                RenderRootSignal::Action(action, widget_id) => {
                    let window_id = window.id;
                    trace!(
                        "Action {:?} on widget {:?}",
                        (*action).type_name(),
                        widget_id
                    );
                    app_driver.on_action(
                        window_id,
                        &mut DriverCtx::new(self, event_loop),
                        widget_id,
                        action,
                    );
                }
                RenderRootSignal::StartIme => {
                    handle.set_ime_allowed(true);
                }
                RenderRootSignal::EndIme => {
                    handle.set_ime_allowed(false);
                }
                RenderRootSignal::ImeMoved(position, size) => {
                    handle.set_ime_cursor_area(position, size);
                }
                RenderRootSignal::ClipboardStore(text) => {
                    self.clipboard_cx.set_contents(text).unwrap();
                }
                RenderRootSignal::RequestRedraw => {
                    need_redraw.insert(*handle_id);
                }
                RenderRootSignal::RequestAnimFrame => {
                    // TODO
                    need_redraw.insert(*handle_id);
                }
                RenderRootSignal::TakeFocus => {
                    handle.focus_window();
                }
                RenderRootSignal::SetCursor(cursor) => {
                    handle.set_cursor(cursor);
                }
                RenderRootSignal::SetSize(size) => {
                    // TODO - Handle return value?
                    let _ = handle.request_inner_size(size);
                }
                RenderRootSignal::SetTitle(title) => {
                    handle.set_title(&title);
                }
                RenderRootSignal::DragWindow => {
                    // TODO - Handle return value?
                    let _ = handle.drag_window();
                }
                RenderRootSignal::DragResizeWindow(direction) => {
                    // TODO - Handle return value?
                    let direction = masonry_resize_direction_to_winit(direction);
                    let _ = handle.drag_resize_window(direction);
                }
                RenderRootSignal::ToggleMaximized => {
                    handle.set_maximized(!handle.is_maximized());
                }
                RenderRootSignal::Minimize => {
                    handle.set_minimized(true);
                }
                RenderRootSignal::Exit => {
                    event_loop.exit();
                }
                RenderRootSignal::ShowWindowMenu(position) => {
                    handle.show_window_menu(position);
                }
                RenderRootSignal::WidgetSelectedInInspector(widget_id) => {
                    let Some(widget) = window.render_root.get_widget(widget_id) else {
                        return;
                    };
                    let widget_name = widget.short_type_name();
                    let display_name = if let Some(debug_text) = widget.get_debug_text() {
                        format!("{widget_name}<{debug_text}>")
                    } else {
                        widget_name.into()
                    };
                    info!("Widget selected in inspector: {widget_id} - {display_name}");
                }
                RenderRootSignal::NewLayer(_type, root, pos) => {
                    window.render_root.add_layer(root, pos);
                }
                RenderRootSignal::RemoveLayer(root_id) => window.render_root.remove_layer(root_id),
                RenderRootSignal::RepositionLayer(root_id, new_pos) => {
                    window.render_root.reposition_layer(root_id, new_pos);
                }
            }
        }

        // If an app creates a visible window, we firstly create it as invisible
        // and then render the first frame before making it visible to avoid flashing.
        for handle_id in std::mem::take(&mut self.need_first_frame) {
            self.redraw(handle_id, app_driver);
            let window = self.windows.get_mut(&handle_id).unwrap();
            window.handle.set_visible(true);
        }

        // If we're processing a lot of actions, we may have a lot of pending redraws.
        // We batch them up to avoid redundant requests.
        for handle_id in need_redraw {
            let window = self.windows.get(&handle_id).unwrap();
            window.handle.request_redraw();
        }
        self.report_closed_layers(app_driver);
        #[cfg(target_os = "windows")]
        self.report_lost_layers(app_driver);
    }

    fn handle_id(&self, window_id: WindowId) -> HandleId {
        *self
            .window_id_to_handle_id
            .get(&window_id)
            .unwrap_or_else(|| panic!("could not find window for id {window_id:?}"))
    }

    /// Successful native frame submissions for this live window. Deferred
    /// redraw requests are not frames. This is not GPU completion or scanout.
    pub fn submitted_frames(&self, window_id: WindowId) -> Option<u64> {
        self.window_id_to_handle_id
            .get(&window_id)
            .and_then(|id| self.windows.get(id))
            .map(|window| window.submitted_frames)
    }

    pub(crate) fn window_mut(&mut self, window_id: WindowId) -> &mut Window {
        let handle_id = self.handle_id(window_id);
        self.windows.get_mut(&handle_id).unwrap()
    }

    /// Returns true if app is currently suspended.
    ///
    /// See [`ApplicationHandler::suspended()`] for details.
    ///
    /// Short version: "suspended" is a notion that mostly applies to web and mobile apps,
    /// usually when the app is about to be put in cache.
    /// Suspended apps have no surfaces and receive no events.
    pub fn is_suspended(&self) -> bool {
        self.is_suspended
    }

    // TODO: Remove this method.
    // It's currently used to call register_fonts and set_focus_fallback.
    #[doc(hidden)]
    pub fn roots(&mut self) -> impl Iterator<Item = &mut RenderRoot> {
        self.windows
            .values_mut()
            .map(|window| &mut window.render_root)
    }

    /// Sets how frames are presented to the user.
    ///
    /// This affects what users commonly know as "VSync".
    pub fn set_present_mode(&mut self, window_id: WindowId, present_mode: wgpu::PresentMode) {
        let handle_id = self.handle_id(window_id);
        if let Some(surface) = self.surfaces.get_mut(&handle_id) {
            surface.requested_mode = Some(present_mode);
        }
        self.windows[&handle_id].handle.request_redraw();
    }
}

/// Ferment patch: a surface in the window's DirectComposition tree, with room
/// for native layers. `None` when nobody asked for layers or this computer
/// cannot give them; the window then draws as it would without them.
#[cfg(target_os = "windows")]
fn create_composed_surface(
    render_cx: &mut RenderContext,
    window: &mut Window,
    size: PhysicalSize<u32>,
    mode: wgpu::PresentMode,
    driver: &mut dyn AppDriver,
    generation: u64,
) -> Result<Option<RenderSurface<'static>>, Box<dyn std::error::Error>> {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};

    // A window that has a tree keeps it: Windows takes no swap chain of the
    // window itself beside one.
    if !window.composed || (window.composition.is_none() && !crate::external_layers::enabled()) {
        return Ok(None);
    }
    let mut candidate = None;
    let mut create = || -> Result<_, Box<dyn std::error::Error>> {
        let composition = match &window.composition {
            Some(composition) => composition,
            None => {
                let RawWindowHandle::Win32(handle) = window.handle.window_handle()?.as_raw() else {
                    return Err("not a Win32 window".into());
                };
                candidate.insert(crate::composition::Composition::new(
                    handle.hwnd.get(),
                    Arc::downgrade(&window.handle),
                )?)
            }
        };
        #[allow(unsafe_code, reason = "a surface on this window's own visual")]
        // SAFETY: the visual is live, and the surface keeps it.
        let surface = unsafe {
            render_cx
                .instance()
                .create_surface_unsafe(composition.window_target())
        }?;
        Ok(pollster::block_on(render_cx.create_render_surface(
            surface,
            size.width,
            size.height,
            mode,
            driver,
        ))?)
    };
    match create() {
        Ok(surface) => {
            if candidate.is_some() {
                window.composition = candidate;
            }
            Ok(Some(surface))
        }
        Err(error) => {
            if let Some(device) = render_cx.devices.first() {
                device.surface_lost(driver);
            }
            if driver.graphics_generation() != generation || render_cx.waiting_for_card() {
                return Err(error);
            }
            tracing::warn!(%error, "no native layers in this window; it shows pictures itself");
            window.composition = None;
            crate::external_layers::give_up();
            Ok(None)
        }
    }
}

/// Paint the widgets that left their place to a native layer.
#[cfg(target_os = "windows")]
fn repaint_layers(window: &mut Window) {
    for widget in window.native_layers.widgets() {
        if window.render_root.has_widget(widget) {
            window
                .render_root
                .edit_widget(widget, |mut widget| widget.ctx.request_render());
        }
    }
}

fn content_size(handle: &WindowHandle) -> PhysicalSize<u32> {
    // https://github.com/rust-windowing/winit/issues/2308
    if cfg!(target_os = "ios") {
        handle.outer_size()
    } else {
        handle.inner_size()
    }
}

fn create_surface(
    render_cx: &mut RenderContext,
    handle: Arc<WindowHandle>,
    size: PhysicalSize<u32>,
    mode: wgpu::PresentMode,
    driver: &mut dyn AppDriver,
) -> Result<RenderSurface<'static>, Box<dyn std::error::Error>> {
    Ok(pollster::block_on(render_cx.create_surface(
        handle,
        size.width,
        size.height,
        mode,
        driver,
    ))?)
}

#[cfg(test)]
mod presentation_tests {
    use masonry_core::core::{
        PointerButton, PointerButtonEvent, PointerInfo, PointerState, PointerType,
    };

    use super::*;

    #[test]
    fn drop_graphics_reopens_frame_admission_only_for_a_new_generation() {
        let mut graphics = Graphics {
            generation: Some(3),
            ..Graphics::default()
        };
        let mut frames = GpuFrames {
            device: Some(1),
            ..GpuFrames::default()
        };
        let old = Arc::new(AtomicBool::new(false));
        frames.pending.push_back(old.clone());
        assert!(!frames.admit(true), "old frame still owns the surface");

        let start = PollInstant::now();
        assert!(!graphics.lost(2, false, start));
        assert!(!graphics.lost(3, false, start));
        assert_eq!(graphics.deadline, None);
        assert!(graphics.lost(4, false, start));
        frames.reset();
        let due = start + Duration::from_millis(250);
        assert!(!graphics.lost(4, false, due));
        assert!(!graphics.retry(due - Duration::from_nanos(1)));
        assert!(graphics.retry(due));
        assert!(!graphics.retry(due), "one redraw per window");
        assert_eq!(frames.device, None);
        assert!(!frames.deferred);
        assert!(frames.admit(true), "can draw a new surface immediately");
        frames.pending.push_back(Arc::new(AtomicBool::new(false)));
        old.store(true, Ordering::Release);
        assert!(
            !frames.admit(true),
            "old completion cannot retire a new frame"
        );
    }

    #[test]
    fn a_refused_surface_waits_and_retries_without_counting_a_card_loss() {
        let mut graphics = Graphics {
            generation: Some(1),
            ..Graphics::default()
        };
        let mut now = PollInstant::now();
        for ms in [250, 500, 1000, 2000, 4000, 4000, 4000] {
            graphics.failed(now, false, "no surface".into());
            assert_eq!(graphics.generation, Some(1));
            now += Duration::from_millis(ms);
            assert!(!graphics.retry(now - Duration::from_nanos(1)));
            assert!(graphics.retry(now));
        }
        graphics.ready();
        assert!(graphics.last_error.is_none());
        graphics.failed(now, false, "no surface".into());
        assert_eq!(graphics.deadline, Some(now + Duration::from_millis(250)));
        assert!(graphics.lost(2, false, now));
        assert_eq!(graphics.deadline, Some(now + Duration::from_millis(250)));
    }

    #[test]
    fn stopped_editor_can_show_the_reason_but_waits_longer_after_another_loss() {
        let mut graphics = Graphics::default();
        let start = PollInstant::now();
        assert!(graphics.lost(3, true, start));
        let first = start + Duration::from_millis(250);
        assert!(graphics.retry(first));
        graphics.failed(first, true, "no card".into());
        let second = first + Duration::from_secs(16);
        assert!(graphics.retry(second));
        graphics.ready();
        assert!(graphics.lost(4, true, second));
        assert_eq!(graphics.deadline, Some(second + Duration::from_secs(16)));
    }

    #[test]
    fn display_cadence_coalesces_bursts_without_drifting_or_catching_up() {
        let mut pace = FramePace::default();
        let start = PollInstant::now();
        let period = Duration::from_secs_f64(1. / 120.);
        assert!(pace.admit(start, Some(120_000)));
        for micros in 1..7300 {
            assert!(!pace.admit(start + Duration::from_micros(micros), Some(120_000)));
        }
        for frame in 1..=120 {
            let slot = start + period * frame;
            // Timer delivery can be late; it must not move the next slot.
            assert!(pace.admit(slot + Duration::from_micros(200), Some(120_000)));
            assert_eq!(pace.next, Some(slot + period));
            assert!(!pace.admit(slot + Duration::from_micros(201), Some(120_000)));
        }
        let resumed = start + Duration::from_secs(30);
        assert!(pace.admit(resumed, Some(120_000)));
        assert!(pace.next.unwrap() > resumed);
        assert!(pace.next.unwrap() <= resumed + period);
        assert!(!pace.admit(resumed, Some(120_000)));
    }

    #[test]
    fn a_drawable_just_before_its_slot_preserves_the_display_phase() {
        let mut pace = FramePace::default();
        let start = PollInstant::now();
        let rate = Some(120_000);
        let period = Duration::from_secs_f64(1. / 120.);
        assert!(pace.admit(start, rate));
        let early = start + period - Duration::from_micros(250);
        assert!(pace.admit(early, rate));
        assert_eq!(pace.next, Some(start + period * 2));
        assert!(!pace.admit(start + period, rate));
    }

    #[test]
    fn windows_keep_independent_display_rates_and_reset_on_a_monitor_change() {
        let start = PollInstant::now();
        let mut fast = FramePace::default();
        let mut slow = FramePace::default();
        assert!(fast.admit(start, Some(120_000)));
        assert!(slow.admit(start, Some(60_000)));
        let halfway = start + Duration::from_secs_f64(1. / 120.);
        assert!(fast.admit(halfway, Some(120_000)));
        assert!(!slow.admit(halfway, Some(60_000)));
        assert!(slow.admit(halfway, Some(120_000)));
        assert_eq!(fast.next, slow.next);
        let mut unknown = FramePace::default();
        assert!(unknown.admit(start, None));
        assert_eq!(unknown.period, Some(Duration::from_nanos(16_666_667)));
        assert!(!unknown.admit(halfway, Some(0)));
    }

    #[test]
    fn the_rest_of_a_double_click_is_not_for_the_content_it_opened() {
        let pointer = PointerInfo {
            pointer_id: None,
            persistent_device_id: None,
            pointer_type: PointerType::Mouse,
        };
        let press = |count| {
            PointerEvent::Down(PointerButtonEvent {
                button: Some(PointerButton::Primary),
                pointer,
                state: PointerState {
                    count,
                    ..Default::default()
                },
            })
        };
        let mut click = FormerClick { going_on: true };
        assert!(!click.admit(&press(2)));
        assert!(click.admit(&PointerEvent::Leave(pointer)));
        assert!(!click.admit(&press(3)));
        assert!(click.admit(&press(1)));
        assert!(click.admit(&press(2)), "a double click of its own");
        assert!(FormerClick::default().admit(&press(2)));
    }

    #[test]
    fn in_flight_work_is_bounded_and_resize_waits_for_retirement() {
        let mut frames = GpuFrames::default();
        let first = Arc::new(AtomicBool::new(false));
        let second = Arc::new(AtomicBool::new(false));
        assert!(frames.admit(false));
        frames.pending.push_back(first.clone());
        assert!(frames.admit(false));
        frames.pending.push_back(second.clone());
        for _ in 0..1000 {
            assert!(!frames.admit(false));
            assert_eq!(frames.pending.len(), GpuFrames::LIMIT);
        }
        first.store(true, Ordering::Release);
        frames.retire();
        assert!(frames.deferred, "a saturated redraw still needs a retry");
        assert!(
            frames.has_capacity(false),
            "retry as soon as one slot is free"
        );
        assert!(
            !frames.has_capacity(true),
            "resize must drain the old surface"
        );
        assert!(frames.admit(false));
        assert!(
            !frames.admit(true),
            "a resize cannot reconfigure an in-flight surface"
        );
        second.store(true, Ordering::Release);
        assert!(frames.admit(true));
        assert!(frames.pending.is_empty());
        assert!(!frames.deferred);
    }

    #[test]
    fn late_completion_cannot_revive_a_closed_or_recreated_window() {
        let old = Arc::new(AtomicBool::new(false));
        let mut frames = GpuFrames::default();
        frames.pending.push_back(old.clone());
        frames = GpuFrames::default();
        let current = Arc::new(AtomicBool::new(false));
        frames.pending.push_back(current.clone());
        old.store(true, Ordering::Release);
        frames.retire();
        assert_eq!(frames.pending.len(), 1);
        assert!(!frames.admit(true));
        current.store(true, Ordering::Release);
        assert!(frames.admit(true));
    }

    #[test]
    #[ignore = "requires a real GPU; checks explicit device teardown, not a physical driver fault"]
    fn pending_completion_retires_after_device_destruction() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("A real adapter is required for this test");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("UI completion teardown test"),
            size: 4096,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, &[1; 4096]);
        queue.submit([]);
        let mut frames = GpuFrames::default();
        frames.submitted(&queue);
        device.destroy();
        let deadline = PollInstant::now() + Duration::from_secs(2);
        while !frames.pending.is_empty() && PollInstant::now() < deadline {
            let _ = device.poll(wgpu::PollType::Poll);
            frames.retire();
            if !frames.pending.is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(
            frames.pending.is_empty(),
            "destroyed device left a live token"
        );
        assert!(frames.admit(true));
    }
}
