// Copyright 2025 the Xilem Authors
// SPDX-License-Identifier: Apache-2.0

//! Simple helpers for managing wgpu state and surfaces.
//!
//! This module is based on [`vello::util`](https://docs.rs/vello/latest/vello/util/index.html) module with modifications
//! for transparent surfaces.

use wgpu::util::{TextureBlitter, TextureBlitterBuilder};
use wgpu::{
    self, BlendComponent, BlendFactor, BlendState, CompositeAlphaMode, Device, Instance,
    MemoryBudgetThresholds, MemoryHints, PresentMode, Surface, SurfaceConfiguration, Texture,
    TextureFormat, TextureUsages, TextureView,
};
use winit::event_loop::OwnedDisplayHandle;

use crate::app_driver::{AppDriver, WgpuContext, WgpuLimits};

#[derive(Debug)]
pub(crate) enum RenderSurfaceError {
    CreateSurface(wgpu::CreateSurfaceError),
    RequestDevice(wgpu::RequestDeviceError),
    NoCompatibleDevice,
    UnsupportedSurfaceFormat,
}

impl core::fmt::Display for RenderSurfaceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CreateSurface(err) => write!(f, "creating surface failed: {err}"),
            Self::RequestDevice(err) => write!(f, "requesting device failed: {err}"),
            Self::NoCompatibleDevice => write!(f, "no compatible WGPU device found"),
            Self::UnsupportedSurfaceFormat => write!(f, "unsupported surface format"),
        }
    }
}

impl std::error::Error for RenderSurfaceError {}

/// Simple render context that maintains wgpu state for rendering the pipeline.
pub(crate) struct RenderContext {
    instance: Option<Instance>,
    generation: u64,
    display: OwnedDisplayHandle,
    async_presentation: bool,
    first_card: Option<wgpu::AdapterInfo>,
    /// Created devices used by this context.
    ///
    /// Invariants:
    /// - Entries are append-only (never deleted or replaced).
    /// - Indices are stable for the lifetime of the `RenderContext`.
    ///
    /// Other parts of the library store indices into this vec (e.g. `RenderSurface::dev_id`) and
    /// assume they remain valid.
    pub devices: Vec<DeviceHandle>,
    /// Ferment patch: on DX12 the swap chain's frame slots are waited for by
    /// [`FrameSlots`], not inside `get_current_texture`.
    #[cfg(target_os = "windows")]
    pub own_slot_wait: bool,
    requested_features: wgpu::Features,
    requested_limits: WgpuLimits,
}

pub(crate) struct DeviceHandle {
    pub(crate) adapter: wgpu::Adapter,
    pub device: Device,
    pub queue: wgpu::Queue,
    /// The driver's answer to [`AppDriver::on_surface_lost`], once asked.
    surface_lost: std::cell::Cell<Option<bool>>,
}

impl DeviceHandle {
    /// Whether the driver wants lost window surfaces of this device made again.
    pub(crate) fn surface_lost(&self, driver: &mut dyn AppDriver) -> bool {
        if let Some(recreate) = self.surface_lost.get() {
            return recreate;
        }
        let recreate = driver.on_surface_lost(&self.device);
        if !recreate {
            tracing::error!(
                "window surface unavailable; this application does not handle graphics loss"
            );
        }
        self.surface_lost.set(Some(recreate));
        recreate
    }
}

fn same_card(first: &wgpu::AdapterInfo, candidate: &wgpu::AdapterInfo) -> bool {
    first.backend == candidate.backend
        && (first.vendor, first.device) == (candidate.vendor, candidate.device)
        && (first.device != 0 || first.name == candidate.name)
        && (first.device_pci_bus_id.is_empty()
            || first.device_pci_bus_id == candidate.device_pci_bus_id)
}

/// The graphics card windows draw on: PCI vendor and device ID, and name.
/// (Local patch.)
static CHOSEN_CARD: std::sync::OnceLock<(u32, u32, String)> = std::sync::OnceLock::new();

/// Draw every window on this graphics card: the adapter with these PCI vendor
/// and device IDs, or with this name where the graphics API reports no IDs
/// (Metal reports zeros). Set once, before the first window; `false` when a
/// card was already chosen. `WGPU_ADAPTER_NAME` still overrides it. (Local
/// patch.)
pub fn choose_card(vendor: u32, device: u32, name: &str) -> bool {
    CHOSEN_CARD.set((vendor, device, name.to_owned())).is_ok()
}

impl RenderContext {
    /// Creates a render context for windows on the given `display`.
    pub(crate) fn new(display: OwnedDisplayHandle, async_presentation: bool) -> Self {
        Self {
            display,
            async_presentation,
            instance: None,
            generation: 0,
            first_card: None,
            devices: Vec::new(),
            #[cfg(target_os = "windows")]
            own_slot_wait: false,
            requested_features: wgpu::Features::empty(),
            requested_limits: WgpuLimits::Default,
        }
    }

    /// A fresh instance must enumerate the adapters after the retry delay.
    /// A DXGI factory made before the card returned can still omit it.
    pub(crate) fn replacement(&self) -> Self {
        Self {
            first_card: self.first_card.clone(),
            requested_features: self.requested_features,
            requested_limits: self.requested_limits.clone(),
            ..Self::new(self.display.clone(), self.async_presentation)
        }
    }

    #[cfg(target_os = "windows")]
    pub(crate) fn waiting_for_card(&self) -> bool {
        self.first_card.is_some() && self.devices.is_empty()
    }

    pub(crate) fn instance(&self) -> &Instance {
        self.instance
            .as_ref()
            .expect("window surface has an instance")
    }

    pub(crate) fn prepare(&mut self, generation: u64) {
        if self.instance.is_some() {
            return;
        }
        self.generation = generation;
        // Windows presents with Vulkan or DX12. An OpenGL backend that only
        // lists adapters still makes a context, which loads the display
        // driver's OpenGL library; that library can crash while the process
        // exits. `WGPU_BACKEND` still selects OpenGL when asked for.
        let backends = wgpu::Backends::from_env().unwrap_or(if cfg!(windows) {
            wgpu::Backends::all() - wgpu::Backends::GL
        } else {
            wgpu::Backends::all()
        });
        let flags = wgpu::InstanceFlags::from_build_config().with_env();
        #[cfg_attr(
            not(target_os = "windows"),
            expect(unused_mut, reason = "set on Windows")
        )]
        let mut backend_options = wgpu::BackendOptions::from_env_or_default();
        // Ferment patch: DX12 would wait up to a second for a free frame slot
        // in `get_current_texture`, on the UI thread. `FrameSlots` waits for it.
        // A host that presents synchronously keeps wgpu's own wait.
        #[cfg(target_os = "windows")]
        {
            use wgpu::Dx12UseFrameLatencyWaitableObject as Waitable;
            let option = &mut backend_options.dx12.latency_waitable_object;
            if self.async_presentation && Waitable::from_env().is_none() {
                *option = Waitable::DontWait;
            }
            self.own_slot_wait = matches!(option, Waitable::DontWait);
        }
        self.instance = Some(Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags,
            backend_options,
            memory_budget_thresholds: MemoryBudgetThresholds::default(),
            // Some backends require the display to be present, like GLES.
            display: Some(Box::new(self.display.clone())),
        }));
    }

    pub(crate) fn set_wgpu_device_options(
        &mut self,
        features: wgpu::Features,
        limits: WgpuLimits,
    ) -> bool {
        if !self.devices.is_empty() {
            return false;
        }
        self.requested_features = features;
        self.requested_limits = limits;
        true
    }

    pub(crate) fn add_wgpu_features(&mut self, features: wgpu::Features) -> bool {
        if !self.devices.is_empty() {
            return false;
        }
        self.requested_features |= features;
        true
    }

    pub(crate) fn set_wgpu_limits(&mut self, limits: WgpuLimits) -> bool {
        if !self.devices.is_empty() {
            return false;
        }
        self.requested_limits = limits;
        true
    }

    /// Creates a new surface for the specified window and dimensions.
    pub(crate) async fn create_surface<'w>(
        &mut self,
        window: impl Into<wgpu::SurfaceTarget<'w>>,
        width: u32,
        height: u32,
        present_mode: PresentMode,
        driver: &mut dyn AppDriver,
    ) -> Result<RenderSurface<'w>, RenderSurfaceError> {
        self.create_render_surface(
            self.instance()
                .create_surface(window.into())
                .map_err(RenderSurfaceError::CreateSurface)?,
            width,
            height,
            present_mode,
            driver,
        )
        .await
    }

    /// Creates a new render surface for the specified window and dimensions.
    pub(crate) async fn create_render_surface<'w>(
        &mut self,
        surface: Surface<'w>,
        width: u32,
        height: u32,
        present_mode: PresentMode,
        driver: &mut dyn AppDriver,
    ) -> Result<RenderSurface<'w>, RenderSurfaceError> {
        let generation = self.generation;
        if driver.graphics_generation() != generation {
            return Err(RenderSurfaceError::NoCompatibleDevice);
        }
        let devices_before = self.devices.len();
        let dev_id = self.device(Some(&surface)).await?;
        if driver.graphics_generation() != generation {
            return Err(RenderSurfaceError::NoCompatibleDevice);
        }
        let device_handle = &self.devices[dev_id];
        if self.devices.len() != devices_before {
            // Install the application's error and device loss callbacks before
            // the first allocation or swap chain configuration on the device.
            driver.on_wgpu_ready(&WgpuContext {
                generation,
                instance: self.instance(),
                adapter: &device_handle.adapter,
                device: &device_handle.device,
                queue: &device_handle.queue,
            });
        }
        let capabilities = surface.get_capabilities(&device_handle.adapter);
        let format = capabilities
            .formats
            .into_iter()
            .find(|it| matches!(it, TextureFormat::Rgba8Unorm | TextureFormat::Bgra8Unorm))
            .ok_or(RenderSurfaceError::UnsupportedSurfaceFormat)?;

        const PREMUL_BLEND_STATE: BlendState = BlendState {
            alpha: BlendComponent::REPLACE,
            color: BlendComponent {
                src_factor: BlendFactor::SrcAlpha,
                dst_factor: BlendFactor::Zero,
                operation: wgpu::BlendOperation::Add,
            },
        };
        // TODO: check if the window is transparent then set alpha_mode accordingly
        // also, Opaque mode may help in saving power.
        // blocked on winit not exposing a way to check for transparency
        // Ferment patch: a swap chain for a DirectComposition visual lists every
        // mode but is only created as premultiplied (or opaque). One for a
        // window lists only opaque, so this is the window's layer tree.
        let composed = cfg!(windows)
            && device_handle.adapter.get_info().backend == wgpu::Backend::Dx12
            && capabilities
                .alpha_modes
                .contains(&CompositeAlphaMode::PreMultiplied);
        let (alpha_mode, blitter) = if !composed
            && capabilities
                .alpha_modes
                .contains(&CompositeAlphaMode::PostMultiplied)
        {
            (
                CompositeAlphaMode::PostMultiplied,
                // Ferment patch: Core Animation composites a layer's pixels as
                // premultiplied, while Vello writes separated alpha. Premultiply
                // in the blit — a no-op for opaque pixels — so the transparent
                // holes over native layers stay clear.
                if cfg!(target_os = "macos") {
                    TextureBlitterBuilder::new(&device_handle.device, format)
                        .blend_state(PREMUL_BLEND_STATE)
                        .build()
                } else {
                    TextureBlitter::new(&device_handle.device, format)
                },
            )
        } else if capabilities
            .alpha_modes
            .contains(&CompositeAlphaMode::PreMultiplied)
        {
            (
                CompositeAlphaMode::PreMultiplied,
                TextureBlitterBuilder::new(&device_handle.device, format)
                    .blend_state(PREMUL_BLEND_STATE)
                    .build(),
            )
        } else {
            // TODO: check if the only available mode is Inherit then log info that postmultipled blit is being used
            // TODO: check if non-opaque base color is used on unsupported device then warn
            let texture_blitter =
                if cfg!(windows) && device_handle.adapter.get_info().name.contains("AMD") {
                    tracing::info!(
                        "on Windows with AMD GPUs use premultiplied blitting even on opaque surface"
                    );
                    TextureBlitterBuilder::new(&device_handle.device, format)
                        .blend_state(PREMUL_BLEND_STATE)
                        .build()
                } else {
                    TextureBlitter::new(&device_handle.device, format)
                };
            (CompositeAlphaMode::Auto, texture_blitter)
        };

        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        let (target_texture, target_view) = create_targets(width, height, &device_handle.device);

        let surface = RenderSurface {
            surface: std::sync::Arc::new(surface),
            #[cfg(target_os = "macos")]
            drawables: None,
            #[cfg(target_os = "windows")]
            slots: None,
            requested_mode: None,
            config,
            dev_id,
            format,
            target_texture,
            target_view,
            blitter,
            resizing: false,
            lost: false,
        };
        self.configure_surface(&surface);
        if driver.graphics_generation() != generation {
            return Err(RenderSurfaceError::NoCompatibleDevice);
        }
        Ok(surface)
    }

    /// Resizes the surface to the new dimensions.
    pub(crate) fn resize_surface(&self, surface: &mut RenderSurface<'_>, width: u32, height: u32) {
        let (texture, view) = create_targets(width, height, &self.devices[surface.dev_id].device);
        // TODO: Use clever resize semantics to avoid thrashing the memory allocator during a resize
        // especially important on metal.
        surface.target_texture = texture;
        surface.target_view = view;
        surface.config.width = width;
        surface.config.height = height;
        self.configure_surface(surface);
    }

    /// Match the presentation mode to AppKit's actual interactive resize phase.
    /// A window zoom also delivers a resize event, outside that phase.
    #[cfg(target_os = "macos")]
    pub(crate) fn sync_live_resize(
        &self,
        surface: &mut RenderSurface<'_>,
        window: &winit::window::Window,
    ) {
        let resizing = window_is_in_live_resize(window);
        if surface.resizing == resizing {
            return;
        }
        if let Some(layer) = Self::window_layer(surface) {
            layer.setPresentsWithTransaction(resizing);
            tracing::debug!(target: "ferment.window.resize", resizing, "Metal live resize presentation");
            self.configure_surface(surface);
        }
        surface.resizing = resizing;
    }

    /// Ferment patch: the window's own `CAMetalLayer`, under which native
    /// layers for `External` widgets go.
    #[cfg(target_os = "macos")]
    pub(crate) fn window_layer(
        surface: &RenderSurface<'_>,
    ) -> Option<objc2::rc::Retained<objc2_quartz_core::CAMetalLayer>> {
        #[allow(
            unsafe_code,
            reason = "only reads the layer of a Metal HAL surface when the runtime backend is Metal"
        )]
        // SAFETY: `as_hal` hands out the backend surface only when its backend is Metal.
        unsafe {
            surface
                .surface
                .as_hal::<::wgpu::hal::api::Metal>()
                .map(|hal| hal.render_layer().lock().clone())
        }
    }

    pub(crate) fn set_present_mode(
        &self,
        surface: &mut RenderSurface<'_>,
        present_mode: PresentMode,
    ) {
        surface.config.present_mode = present_mode;
        self.configure_surface(surface);
    }

    fn configure_surface(&self, surface: &RenderSurface<'_>) {
        let device = &self.devices[surface.dev_id].device;
        surface.surface.configure(device, &surface.config);
        #[cfg(target_os = "macos")]
        if let Some(layer) = Self::window_layer(surface) {
            // The worker can only retire its surface after nextDrawable returns.
            layer.setAllowsNextDrawableTimeout(true);
        }
    }

    /// Finds or creates a compatible device handle id.
    pub(crate) async fn device(
        &mut self,
        compatible_surface: Option<&Surface<'_>>,
    ) -> Result<usize, RenderSurfaceError> {
        let compatible = match compatible_surface {
            Some(s) => self
                .devices
                .iter()
                .enumerate()
                .find(|(_, d)| d.adapter.is_surface_supported(s))
                .map(|(i, _)| i),
            None => (!self.devices.is_empty()).then_some(0),
        };
        match compatible {
            Some(id) => Ok(id),
            None => self.new_device(compatible_surface).await,
        }
    }

    async fn select_adapter(
        &self,
        compatible_surface: Option<&Surface<'_>>,
    ) -> Option<wgpu::Adapter> {
        if let Some(first) = &self.first_card {
            return self
                .instance()
                .enumerate_adapters(first.backend.into())
                .await
                .into_iter()
                .find(|adapter| {
                    same_card(first, &adapter.get_info())
                        && compatible_surface.is_none_or(|s| adapter.is_surface_supported(s))
                });
        }
        // The chosen card when it can present to this surface; otherwise the
        // usual choice, which `WGPU_ADAPTER_NAME` and `WGPU_POWER_PREF` steer.
        let chosen = match CHOSEN_CARD.get() {
            Some((vendor, device, name)) if std::env::var_os("WGPU_ADAPTER_NAME").is_none() => self
                .instance()
                .enumerate_adapters(wgpu::Backends::all())
                .await
                .into_iter()
                .find(|adapter| {
                    let info = adapter.get_info();
                    let card =
                        if (*vendor, *device) == (0, 0) || (info.vendor, info.device) == (0, 0) {
                            info.name.trim() == name
                        } else {
                            (info.vendor, info.device) == (*vendor, *device)
                        };
                    card && compatible_surface.is_none_or(|s| adapter.is_surface_supported(s))
                }),
            _ => None,
        };
        match chosen {
            Some(adapter) => Some(adapter),
            None => wgpu::util::initialize_adapter_from_env_or_default(
                self.instance(),
                compatible_surface,
            )
            .await
            .ok(),
        }
    }

    /// Creates a compatible device handle id.
    async fn new_device(
        &mut self,
        compatible_surface: Option<&Surface<'_>>,
    ) -> Result<usize, RenderSurfaceError> {
        let adapter = self
            .select_adapter(compatible_surface)
            .await
            .ok_or(RenderSurfaceError::NoCompatibleDevice)?;
        let supported_features = adapter.features();
        let required_limits = match &self.requested_limits {
            WgpuLimits::Default => wgpu::Limits::default(),
            WgpuLimits::Adapter => adapter.limits(),
            WgpuLimits::Custom(limits) => *limits.clone(),
        };

        let requested_features = wgpu::Features::CLEAR_TEXTURE | self.requested_features;
        let required_features = supported_features & requested_features;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features,
                required_limits,
                memory_hints: MemoryHints::default(),
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .map_err(RenderSurfaceError::RequestDevice)?;
        self.first_card.get_or_insert_with(|| adapter.get_info());
        let device_handle = DeviceHandle {
            adapter,
            device,
            queue,
            surface_lost: std::cell::Cell::new(None),
        };
        self.devices.push(device_handle);
        Ok(self.devices.len() - 1)
    }
}

/// Masonry renders into an intermediate texture because surface textures are not suitable for all
/// backend paths directly.
///
/// The Vello path needs storage binding for compute-based rendering, while the Vello Hybrid path
/// renders through a color attachment. We therefore provision one intermediate texture that
/// supports both backends and then blit to the surface.
fn create_targets(width: u32, height: u32, device: &Device) -> (Texture, TextureView) {
    let target_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        usage: TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_DST
            | TextureUsages::RENDER_ATTACHMENT,
        format: TextureFormat::Rgba8Unorm,
        view_formats: &[],
    });
    let target_view = target_texture.create_view(&wgpu::TextureViewDescriptor::default());
    (target_texture, target_view)
}

#[cfg(target_os = "macos")]
#[allow(
    unsafe_code,
    reason = "Read the live resize state of winit's borrowed AppKit view"
)]
pub(crate) fn window_is_in_live_resize(window: &winit::window::Window) -> bool {
    use objc2::{
        MainThreadMarker, msg_send,
        runtime::{AnyObject, Bool},
    };
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};

    let Some(_main_thread) = MainThreadMarker::new() else {
        return false;
    };
    let Ok(handle) = window.window_handle() else {
        return false;
    };
    let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
        return false;
    };
    // SAFETY: winit supplies a live NSView while `window` is borrowed. The
    // query is made on the main thread and no reference escapes the call.
    let view: &AnyObject = unsafe { handle.ns_view.cast().as_ref() };
    let resizing: Bool = unsafe { msg_send![view, inLiveResize] };
    resizing.as_bool()
}

/// Combination of surface and its configuration.
pub(crate) struct RenderSurface<'s> {
    pub lost: bool,
    pub surface: std::sync::Arc<Surface<'s>>,
    #[cfg(target_os = "macos")]
    pub drawables: Option<Drawables>,
    #[cfg(target_os = "windows")]
    pub slots: Option<FrameSlots>,
    pub requested_mode: Option<PresentMode>,
    pub config: SurfaceConfiguration,
    pub dev_id: usize,
    pub format: TextureFormat,
    pub target_texture: Texture,
    pub target_view: TextureView,
    pub blitter: TextureBlitter,
    pub resizing: bool,
}

// Metal may wait for the compositor to free a drawable even with zero GPU
// submissions in flight. Keep a single acquisition per visible surface off
// the event thread. A resize drains it before reconfiguring the swap chain.
#[cfg(target_os = "macos")]
pub(crate) struct Drawables {
    request: std::sync::mpsc::Sender<()>,
    result: std::sync::mpsc::Receiver<wgpu::CurrentSurfaceTexture>,
    pub pending: bool,
    ready: Option<wgpu::CurrentSurfaceTexture>,
}

#[cfg(target_os = "macos")]
impl Drawables {
    pub fn new(
        surface: std::sync::Arc<Surface<'static>>,
        window: std::sync::Weak<winit::window::Window>,
    ) -> std::io::Result<Self> {
        let (request, work) = std::sync::mpsc::channel();
        let (reply, result) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("hypr-drawable".into())
            .spawn(move || {
                while work.recv().is_ok() {
                    if reply.send(surface.get_current_texture()).is_err() {
                        break;
                    }
                    if let Some(window) = window.upgrade() {
                        window.request_redraw();
                    }
                }
            })?;
        Ok(Self {
            request,
            result,
            pending: false,
            ready: None,
        })
    }

    pub fn begin(&mut self) -> bool {
        debug_assert!(!self.pending);
        self.pending = self.request.send(()).is_ok();
        self.pending
    }

    pub fn available(&mut self) -> bool {
        use std::sync::mpsc::TryRecvError;
        if self.ready.is_none() {
            self.ready = match self.result.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some(wgpu::CurrentSurfaceTexture::Lost),
            };
        }
        self.ready.is_some()
    }

    pub fn take(&mut self) -> wgpu::CurrentSurfaceTexture {
        self.pending = false;
        self.ready.take().expect("drawable acquisition completed")
    }
}

/// Ferment patch: the DX12 counterpart of `Drawables`. A DX12 swap chain takes
/// a new frame only when it has a free slot, and that wait lasts up to a
/// refresh of the display (longer when the display stops). One wait per
/// visible surface runs off the event thread. It holds no texture, so a resize
/// loses nothing: a slot that came free stays free for the resized frame. The
/// wait must still end before the swap chain is configured again.
#[cfg(target_os = "windows")]
pub(crate) struct FrameSlots {
    request: std::sync::mpsc::Sender<SlotHandle>,
    result: std::sync::mpsc::Receiver<bool>,
    pub pending: bool,
    /// A slot is free and no frame has used it yet.
    pub free: bool,
    /// The frame that asked already has its display slot (see `FramePace`).
    pub paced: bool,
}

/// This thread's own copy of a swap chain's waitable object: the swap chain may
/// go away during the wait.
#[cfg(target_os = "windows")]
pub(crate) struct SlotHandle(std::os::windows::io::OwnedHandle);

#[cfg(target_os = "windows")]
impl SlotHandle {
    /// `None` when the surface is not on DX12 or its swap chain has no
    /// waitable object.
    fn of(surface: &Surface<'_>) -> Option<Self> {
        use std::os::windows::io::BorrowedHandle;
        #[allow(
            unsafe_code,
            reason = "only reads the waitable object of a DX12 swap chain"
        )]
        // SAFETY: `as_hal` hands out the surface only when its backend is DX12.
        // The handle is valid while the swap chain is, which the guard keeps,
        // and it is duplicated before the guard goes.
        unsafe {
            let hal = surface.as_hal::<::wgpu::hal::api::Dx12>()?;
            let handle = BorrowedHandle::borrow_raw(hal.waitable_handle()?.0);
            handle.try_clone_to_owned().ok().map(Self)
        }
    }

    /// Wait for a free slot and take it.
    fn wait(&self, timeout_ms: u32) -> bool {
        use std::os::windows::io::AsRawHandle;
        use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
        use windows::Win32::System::Threading::WaitForSingleObject;
        #[allow(unsafe_code, reason = "waiting on a handle this value owns")]
        // SAFETY: the handle is owned and open.
        let status = unsafe { WaitForSingleObject(HANDLE(self.0.as_raw_handle()), timeout_ms) };
        status == WAIT_OBJECT_0
    }
}

#[cfg(target_os = "windows")]
impl FrameSlots {
    /// As long as one wait lasts. The host then asks again while the window
    /// still has something to show.
    const TIMEOUT_MS: u32 = 1_000;

    /// `None` when the surface has no slots to wait for.
    pub fn new(
        surface: &Surface<'_>,
        window: std::sync::Weak<winit::window::Window>,
    ) -> Option<Self> {
        SlotHandle::of(surface)?;
        let (request, work) = std::sync::mpsc::channel::<SlotHandle>();
        let (reply, result) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("hypr-frame-slot".into())
            .spawn(move || {
                while let Ok(handle) = work.recv() {
                    if reply.send(handle.wait(Self::TIMEOUT_MS)).is_err() {
                        break;
                    }
                    if let Some(window) = window.upgrade() {
                        window.request_redraw();
                    }
                }
            })
            .ok()?;
        Some(Self {
            request,
            result,
            pending: false,
            free: false,
            paced: false,
        })
    }

    /// Take a slot that is free now, without waiting.
    pub fn take(&mut self, surface: &Surface<'_>) -> Option<SlotHandle> {
        if self.free {
            return None;
        }
        let handle = SlotHandle::of(surface)?;
        self.free = handle.wait(0);
        (!self.free).then_some(handle)
    }

    /// Ask for a slot; `false` when one is free now, or when waiting is not
    /// possible and the frame must go ahead.
    pub fn begin(&mut self, surface: &Surface<'_>) -> bool {
        debug_assert!(!self.pending, "one wait at a time");
        self.pending = self
            .take(surface)
            .is_some_and(|handle| self.request.send(handle).is_ok());
        self.pending
    }

    /// Whether the wait that was asked for has ended.
    pub fn ended(&mut self) -> bool {
        use std::sync::mpsc::TryRecvError;
        match self.result.try_recv() {
            Ok(free) => {
                self.pending = false;
                self.free = free;
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => self.pending = false,
        }
        !self.pending
    }
}

impl std::fmt::Debug for RenderSurface<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderSurface")
            .field("surface", &self.surface)
            .field("config", &self.config)
            .field("dev_id", &self.dev_id)
            .field("format", &self.format)
            .field("target_texture", &self.target_texture)
            .field("target_view", &self.target_view)
            .field("blitter", &"(Not Debug)")
            .field("resizing", &self.resizing)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_replacement_uses_the_same_card_and_backend_after_a_driver_restart() {
        let mut first = wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Dx12);
        first.vendor = 0x10de;
        first.device = 0x1f14;
        first.device_pci_bus_id = "0000:01:00.0".into();
        let mut candidate = first.clone();
        candidate.driver_info = "new driver".into();
        assert!(same_card(&first, &candidate));
        candidate.backend = wgpu::Backend::Vulkan;
        assert!(!same_card(&first, &candidate));
        candidate.backend = first.backend;
        candidate.device_pci_bus_id = "0000:02:00.0".into();
        assert!(!same_card(&first, &candidate));
        candidate.device_pci_bus_id.clear();
        assert!(!same_card(&first, &candidate));
        first.device_pci_bus_id.clear();
        candidate.vendor = 0x8086;
        assert!(!same_card(&first, &candidate));

        let mut metal =
            wgpu::AdapterInfo::new(wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Metal);
        metal.name = "Apple M2".into();
        let mut other = metal.clone();
        assert!(same_card(&metal, &other));
        other.name = "Apple M3".into();
        assert!(!same_card(&metal, &other));
    }

    #[test]
    fn requested_features_are_intersected_with_adapter_features() {
        let supported = wgpu::Features::CLEAR_TEXTURE;
        let options_features = wgpu::Features::TIMESTAMP_QUERY;

        let requested_features = wgpu::Features::CLEAR_TEXTURE | options_features;
        let required_features = supported & requested_features;
        assert_eq!(required_features, wgpu::Features::CLEAR_TEXTURE);
    }

    /// A swap chain's waitable object counts free slots; a semaphore stands in
    /// for it.
    #[cfg(target_os = "windows")]
    #[test]
    #[allow(unsafe_code, reason = "a semaphore stands in for a swap chain")]
    fn a_frame_slot_is_taken_once_and_waited_for_off_the_caller() {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::Threading::{CreateSemaphoreW, ReleaseSemaphore};

        // SAFETY: a new semaphore with one free slot, owned here.
        let semaphore =
            unsafe { OwnedHandle::from_raw_handle(CreateSemaphoreW(None, 1, 2, None).unwrap().0) };
        let handle = SlotHandle(semaphore.try_clone().unwrap());
        assert!(handle.wait(0), "the free slot is taken");
        assert!(!handle.wait(0), "and only once");
        let waiting = std::thread::spawn(move || handle.wait(5_000));
        // SAFETY: the semaphore is open.
        unsafe { ReleaseSemaphore(HANDLE(semaphore.as_raw_handle()), 1, None) }.unwrap();
        assert!(
            waiting.join().unwrap(),
            "a slot that comes free ends the wait"
        );
    }
}
