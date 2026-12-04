//! Cross-platform Vulkan 1.3 renderer for ZeroHourReloaded.
//!
//! Designed around `WW3D2::Renderer` semantics (`Core/Libraries/Source/WWVegas/WW3D2/Renderer.h`)
//! with Vulkan 1.3 dynamic rendering, `gpu-allocator`, WGSL->SPIR-V shaders via `naga`,
//! automatic discrete-GPU selection, and both windowed swapchain & headless offscreen targets.

pub mod buffer;
pub mod context;
pub mod error;
pub mod offscreen;
pub mod pipeline;
pub mod postprocess;
pub mod shader;
pub mod surface;
pub mod texture;
pub mod types;

use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use ash::vk;
use glam::{Mat4, Vec3};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use zhr_remaster::{RemasterJob, RemasterWorker};

use crate::buffer::{DynamicRingBuffer, GpuBuffer};
use crate::context::VkContext;
use crate::error::{Result, VkError};
use crate::offscreen::{OffscreenTarget, write_rgba8_png};
use crate::pipeline::{PipelineCache, PipelineKey};
use crate::postprocess::{HDR_FORMAT, PostProcessPipeline};
use crate::shader::{DepthCompare, DstBlend, ShaderKey, SrcBlend, StencilState};
use crate::surface::{HdrDisplayConfig, SwapchainState};
use crate::texture::{GpuTexture, SamplerCache};
use crate::types::{
    BufferId, ClearState, DeviceInfo, DrawUniforms, FogState, GpuLight, GraphicsMode,
    GraphicsSettings, RenderStats, SamplerDesc, TextureFormat, TextureId, VertexWw3d, Viewport,
    VkFrameTelemetry,
};

const FRAMES_IN_FLIGHT: usize = 2;
const DYNAMIC_UNIFORM_BYTES: usize = 12 * 1024 * 1024; // 12 MiB / frame (>30k draws)
const DYNAMIC_VERTEX_BYTES: usize = 96 * 1024 * 1024; // 96 MiB / frame (>1.5M tessellated verts)
const DYNAMIC_INDEX_BYTES: usize = 24 * 1024 * 1024; // 24 MiB / frame (>12M indices)
const MAX_TEXTURES: u32 = 16384;

struct CaptureEnv {
    png: Option<String>,
    frame: u64,
    stats: Option<String>,
}

static CAPTURE_ENV: OnceLock<CaptureEnv> = OnceLock::new();

fn next_resource_id(slot_count: usize) -> Result<u32> {
    u32::try_from(slot_count).map_err(|_| VkError::State("GPU resource IDs exhausted"))
}

/// Renderer configuration.
#[derive(Clone, Debug)]
pub struct RendererConfig {
    pub app_name: String,
    pub width: u32,
    pub height: u32,
    pub vsync: bool,
    pub enable_validation: bool,
    pub preferred_device_index: Option<usize>,
}

impl Default for RendererConfig {
    fn default() -> Self {
        Self {
            app_name: "ZeroHourReloaded".to_string(),
            width: 1280,
            height: 720,
            vsync: true,
            enable_validation: cfg!(debug_assertions),
            preferred_device_index: None,
        }
    }
}

enum RenderTarget {
    Headless(OffscreenTarget),
    Windowed(SwapchainState),
}

struct FrameSlot {
    cmd: vk::CommandBuffer,
    ui_cmd: vk::CommandBuffer,
    in_flight_fence: vk::Fence,
    timestamp_frame: Option<u64>,
    image_available: vk::Semaphore,
    uniform_ring: DynamicRingBuffer,
    uniform_set: vk::DescriptorSet,
    dynamic_vb: DynamicRingBuffer,
    dynamic_ib: DynamicRingBuffer,
    retired_textures: Vec<GpuTexture>,
    retired_buffers: Vec<GpuBuffer>,
}

struct TextureSlot {
    original: GpuTexture,
    remastered: Option<GpuTexture>,
    sampler: SamplerDesc,
}

impl TextureSlot {
    fn descriptor(&self, use_remastered: bool) -> vk::DescriptorSet {
        if use_remastered && let Some(texture) = &self.remastered {
            return texture.descriptor_set;
        }
        self.original.descriptor_set
    }
}

#[derive(Clone, Copy)]
enum Stage1Source {
    Texture,
    UiBackdrop,
    WaterDepth,
}

struct ActiveFrame {
    slot_index: usize,
    cmd: vk::CommandBuffer,
    cpu_begin_ms: f64,
    frame_time_sec: f32,
    frame_wind_blast: [f32; 4],
    swapchain_image_index: Option<u32>,
    target_image: vk::Image,
    target_view: vk::ImageView,
    target_old_layout: vk::ImageLayout,
    hdr_scene: usize,
    scene_before_ui: Option<usize>,
    depth_image: vk::Image,
    depth_view: vk::ImageView,
    color_format: vk::Format,
    depth_format: vk::Format,
    extent: vk::Extent2D,
    rendering_begun: bool,
    msaa_active: bool,
    msaa_samples_used: u32,
    has_3d_depth_writes: bool,
    ssao_applied: bool,
    smaa_applied: bool,
    backdrop_captured: bool,
    water_depth_captured: bool,
    last_3d_proj: Mat4,
    bound_pipeline_key: Option<PipelineKey>,
    bound_stencil: Option<StencilState>,
    bound_vb: Option<(vk::Buffer, vk::DeviceSize)>,
    bound_ib: Option<(vk::Buffer, vk::DeviceSize)>,
    last_uniform: Option<(DrawUniforms, u32)>,
    uniform_bound: bool,
    stage1_source: Stage1Source,
    last_texture: vk::DescriptorSet,
    last_texture1: vk::DescriptorSet,
}

impl ActiveFrame {
    fn invalidate_graphics_bindings(&mut self) {
        self.bound_pipeline_key = None;
        self.bound_stencil = None;
        self.uniform_bound = false;
        self.last_texture = vk::DescriptorSet::null();
        self.last_texture1 = vk::DescriptorSet::null();
    }

    fn bind_geometry(
        &mut self,
        device: &ash::Device,
        vb: (vk::Buffer, vk::DeviceSize),
        ib: (vk::Buffer, vk::DeviceSize),
    ) {
        // SAFETY: Both geometry buffers and offsets are valid for the current draw.
        unsafe {
            if self.bound_vb != Some(vb) {
                device.cmd_bind_vertex_buffers(self.cmd, 0, &[vb.0], &[vb.1]);
                self.bound_vb = Some(vb);
            }
            if self.bound_ib != Some(ib) {
                device.cmd_bind_index_buffer(self.cmd, ib.0, ib.1, vk::IndexType::UINT16);
                self.bound_ib = Some(ib);
            }
        }
    }
}

/// Main Vulkan 1.3 renderer instance (stateful interface matching `WW3D2::Renderer`).
pub struct VulkanRenderer {
    ctx: VkContext,
    target: Option<RenderTarget>,
    postprocess: Option<PostProcessPipeline>,
    ui_backdrop_set: vk::DescriptorSet,
    water_depth_set: vk::DescriptorSet,
    hdr_scene: usize,
    pipelines: PipelineCache,
    samplers: SamplerCache,
    uniform_pool: vk::DescriptorPool,
    texture_pool: vk::DescriptorPool,
    frames: Vec<FrameSlot>,
    timestamp_pool: Option<vk::QueryPool>,
    last_gpu_frame_ms: f64,
    last_gpu_frame_index: u64,
    last_frame_telemetry: Option<VkFrameTelemetry>,
    frame_cursor: usize,
    frame_number: u64,
    start_time: Instant,
    shader_time_override_sec: Option<f32>,
    frozen_time_sec: Option<f32>,
    paused_at: Option<Instant>,
    paused_accum_sec: f32,
    wireframe: bool,
    pending_capture: Option<(String, Option<String>)>,
    active_frame: Option<ActiveFrame>,

    // IDs are append-only slot indices. A stale handle or remaster job must never alias a new resource.
    buffers: Vec<Option<GpuBuffer>>,
    textures: Vec<Option<TextureSlot>>,
    live_texture_count: usize,
    remastered_texture_count: usize,
    remaster_worker: Option<RemasterWorker>,
    default_white_texture: TextureId,

    // WW3D2-compatible render state
    uniforms: DrawUniforms,
    uniform_dirty: bool,
    pipeline_dirty: bool,
    view_matrix: Mat4,
    cached_cam_pos: Vec3,
    proj_matrix: Mat4,
    view_proj: Mat4,
    view_proj_dirty: bool,
    mvp_dirty: bool,
    graphics: GraphicsSettings,
    material_hint: u32,
    wind_blast: Option<([f32; 3], f32, Instant)>,
    shader: ShaderKey,
    stencil: StencilState,
    active_texture: TextureId,
    active_texture1: TextureId,
    viewport: Viewport,
    pending_clear: Option<ClearState>,
    alpha_test_ref: f32,
    stats: RenderStats,
}

impl VulkanRenderer {
    /// Creates a headless offscreen Vulkan 1.3 renderer (for tests, screenshots, or tools).
    pub fn new_headless(config: RendererConfig) -> Result<Self> {
        let mut ctx = VkContext::new(
            &config.app_name,
            config.enable_validation,
            None,
            config.preferred_device_index,
            config.width,
            config.height,
        )?;
        let offscreen = OffscreenTarget::new(&mut ctx, config.width, config.height)?;
        let extent = vk::Extent2D {
            width: offscreen.width,
            height: offscreen.height,
        };
        Self::finish_init(ctx, RenderTarget::Headless(offscreen), extent)
    }

    /// Creates a windowed Vulkan 1.3 renderer presenting to a platform window (`raw-window-handle`).
    pub fn new_windowed(
        config: RendererConfig,
        display: RawDisplayHandle,
        window: RawWindowHandle,
    ) -> Result<Self> {
        let mut ctx = VkContext::new(
            &config.app_name,
            config.enable_validation,
            Some(display),
            config.preferred_device_index,
            config.width,
            config.height,
        )?;
        let swapchain = SwapchainState::new(
            &mut ctx,
            display,
            window,
            config.width,
            config.height,
            config.vsync,
        )?;
        let extent = swapchain.extent;
        Self::finish_init(ctx, RenderTarget::Windowed(swapchain), extent)
    }

    fn finish_init(mut ctx: VkContext, target: RenderTarget, extent: vk::Extent2D) -> Result<Self> {
        let pipelines = PipelineCache::new(&ctx.device)?;
        let mut samplers = SamplerCache::default();

        // Descriptor pool for per-frame set 0 (dynamic uniform buffer).
        let ubo_pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(FRAMES_IN_FLIGHT as u32)];
        let ubo_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(FRAMES_IN_FLIGHT as u32)
            .pool_sizes(&ubo_pool_sizes);
        // SAFETY: `ctx.device` is valid.
        let uniform_pool = unsafe { ctx.device.create_descriptor_pool(&ubo_pool_info, None)? };

        // Descriptor pool for set 1 textures (sampled image + sampler).
        let tex_pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(MAX_TEXTURES),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(MAX_TEXTURES),
        ];
        let tex_pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(MAX_TEXTURES)
            .pool_sizes(&tex_pool_sizes);
        // SAFETY: `ctx.device` is valid.
        let texture_pool = unsafe { ctx.device.create_descriptor_pool(&tex_pool_info, None)? };

        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for i in 0..FRAMES_IN_FLIGHT {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(ctx.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(2);
            // SAFETY: `ctx.command_pool` is valid.
            let cmds = unsafe { ctx.device.allocate_command_buffers(&alloc_info)? };

            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let sem_info = vk::SemaphoreCreateInfo::default();
            // SAFETY: `ctx.device` is valid.
            let (in_flight_fence, image_available) = unsafe {
                (
                    ctx.device.create_fence(&fence_info, None)?,
                    ctx.device.create_semaphore(&sem_info, None)?,
                )
            };

            let uniform_ring = DynamicRingBuffer::new(
                &mut ctx,
                &format!("zhr_uniform_ring_{i}"),
                DYNAMIC_UNIFORM_BYTES,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )?;
            let dynamic_vb = DynamicRingBuffer::new(
                &mut ctx,
                &format!("zhr_dynamic_vb_{i}"),
                DYNAMIC_VERTEX_BYTES,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            let dynamic_ib = DynamicRingBuffer::new(
                &mut ctx,
                &format!("zhr_dynamic_ib_{i}"),
                DYNAMIC_INDEX_BYTES,
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;

            let set_layouts = [pipelines.set0_uniform_layout];
            let ds_alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(uniform_pool)
                .set_layouts(&set_layouts);
            // SAFETY: Pool has enough sets.
            let uniform_set = unsafe { ctx.device.allocate_descriptor_sets(&ds_alloc)?[0] };

            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(uniform_ring.gpu.buffer)
                .offset(0)
                .range(std::mem::size_of::<DrawUniforms>() as u64)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(uniform_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .buffer_info(&buf_info)];
            // SAFETY: `uniform_set` and `uniform_ring.gpu.buffer` are valid.
            unsafe { ctx.device.update_descriptor_sets(&write, &[]) };

            frames.push(FrameSlot {
                cmd: cmds[0],
                ui_cmd: cmds[1],
                in_flight_fence,
                timestamp_frame: None,
                image_available,
                uniform_ring,
                uniform_set,
                dynamic_vb,
                dynamic_ib,
                retired_textures: Vec::new(),
                retired_buffers: Vec::new(),
            });
        }

        let (output_format, depth_sample_view, default_remastered) = match &target {
            RenderTarget::Headless(t) => (t.color_format, t.depth_sample_view, false),
            RenderTarget::Windowed(s) => (s.format, s.depth_sample_view, true),
        };
        let postprocess = PostProcessPipeline::new(
            &mut ctx,
            extent.width,
            extent.height,
            output_format,
            depth_sample_view,
            FRAMES_IN_FLIGHT,
        )?;
        let backdrop_layouts = [pipelines.set1_texture_layout, pipelines.set1_texture_layout];
        let backdrop_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(texture_pool)
            .set_layouts(&backdrop_layouts);
        // SAFETY: Pool has plenty of sets (`MAX_TEXTURES`).
        let extra_sets = unsafe { ctx.device.allocate_descriptor_sets(&backdrop_alloc)? };
        let ui_backdrop_set = extra_sets[0];
        let water_depth_set = extra_sets[1];
        write_sampled_texture_set(
            &ctx.device,
            ui_backdrop_set,
            postprocess.ui_backdrop_view(),
            postprocess.linear_sampler(),
        );
        write_sampled_texture_set(
            &ctx.device,
            water_depth_set,
            postprocess.water_depth_view(),
            postprocess.linear_sampler(),
        );
        let graphics = GraphicsSettings::from_env(default_remastered);

        // Built-in 1x1 opaque white texture so untextured draws always have a valid descriptor.
        let default_sampler =
            samplers.get_or_create(&ctx.device, SamplerDesc::default(), ctx.max_anisotropy)?;
        let white_tex = GpuTexture::new_2d(
            &mut ctx,
            "zhr_default_white",
            1,
            1,
            TextureFormat::Rgba8Unorm,
            &[255, 255, 255, 255],
            default_sampler,
            texture_pool,
            pipelines.set1_texture_layout,
        )?;
        let default_white_texture = TextureId(1);
        let textures = vec![
            None,
            Some(TextureSlot {
                original: white_tex,
                remastered: None,
                sampler: SamplerDesc::default(),
            }),
        ];

        let enable_remaster = default_remastered
            && std::env::var("ZHR_REMASTER_TEXTURES")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
        let remaster_worker = if enable_remaster {
            Some(RemasterWorker::with_defaults())
        } else {
            None
        };

        let timestamp_pool = if ctx.timestamp_valid_bits > 0 && ctx.timestamp_period_ns > 0.0 {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count((2 * FRAMES_IN_FLIGHT) as u32);
            // SAFETY: The graphics queue supports timestamps and the count is nonzero.
            match unsafe { ctx.device.create_query_pool(&info, None) } {
                Ok(pool) => Some(pool),
                Err(e) => {
                    log::warn!("Vulkan GPU timestamps unavailable: {e}");
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            ctx,
            target: Some(target),
            postprocess: Some(postprocess),
            ui_backdrop_set,
            water_depth_set,
            hdr_scene: 0,
            pipelines,
            samplers,
            uniform_pool,
            texture_pool,
            frames,
            timestamp_pool,
            last_gpu_frame_ms: -1.0,
            last_gpu_frame_index: 0,
            last_frame_telemetry: None,
            frame_cursor: 0,
            frame_number: 0,
            start_time: Instant::now(),
            shader_time_override_sec: None,
            frozen_time_sec: None,
            paused_at: None,
            paused_accum_sec: 0.0,
            wireframe: false,
            pending_capture: None,
            active_frame: None,
            buffers: vec![None],
            textures,
            live_texture_count: 1,
            remastered_texture_count: 0,
            remaster_worker,
            default_white_texture,
            uniforms: DrawUniforms::default(),
            uniform_dirty: true,
            pipeline_dirty: true,
            view_matrix: Mat4::IDENTITY,
            cached_cam_pos: Vec3::new(0.0, 0.0, 100.0),
            proj_matrix: Mat4::IDENTITY,
            view_proj: Mat4::IDENTITY,
            view_proj_dirty: false,
            mvp_dirty: false,
            graphics,
            material_hint: 0,
            wind_blast: None,
            shader: ShaderKey::OPAQUE_3D,
            stencil: StencilState::default(),
            active_texture: default_white_texture,
            active_texture1: default_white_texture,
            viewport: Viewport::full(extent.width, extent.height),
            pending_clear: None,
            alpha_test_ref: 0.5,
            stats: RenderStats::default(),
        })
    }

    // --- Device queries (maps 1:1 to WW3D2::Renderer::Get_Render_Device_*) ---

    pub fn device_info(&self) -> &DeviceInfo {
        &self.ctx.device_info
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.device_info.name
    }

    pub fn available_devices(&self) -> &[DeviceInfo] {
        &self.ctx.available_devices
    }

    pub fn selected_device_index(&self) -> usize {
        self.ctx.selected_device_index
    }

    pub fn resolution(&self) -> (u32, u32) {
        match self.target.as_ref().expect("render target alive") {
            RenderTarget::Headless(t) => (t.width, t.height),
            RenderTarget::Windowed(s) => (s.extent.width, s.extent.height),
        }
    }

    pub fn is_windowed(&self) -> bool {
        matches!(self.target, Some(RenderTarget::Windowed(_)))
    }

    pub fn is_frame_active(&self) -> bool {
        self.active_frame.is_some()
    }

    pub fn validation_active(&self) -> bool {
        self.ctx.validation_active
    }

    pub fn validation_error_count(&self) -> usize {
        self.ctx.validation_error_count()
    }

    pub fn last_frame_stats(&self) -> RenderStats {
        self.stats
    }

    /// The last submission's CPU statistics and the latest harvested GPU timestamp.
    /// GPU timing is -1 until a slot retires or an explicit capture/readback waits for it.
    pub fn last_frame_telemetry(&self) -> Option<VkFrameTelemetry> {
        self.last_frame_telemetry
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        if self.active_frame.is_some() {
            return Err(VkError::State("cannot resize while a frame is active"));
        }
        let (actual_w, actual_h, output_format, depth_sample_view) =
            match self.target.as_mut().expect("render target alive") {
                RenderTarget::Headless(old) => {
                    // SAFETY: Ensure GPU idle before replacing offscreen attachments.
                    unsafe { self.ctx.device.device_wait_idle()? };
                    let new_target = OffscreenTarget::new(&mut self.ctx, width, height)?;
                    let res = (
                        new_target.width,
                        new_target.height,
                        new_target.color_format,
                        new_target.depth_sample_view,
                    );
                    let prev = std::mem::replace(old, new_target);
                    prev.destroy(&mut self.ctx);
                    res
                }
                RenderTarget::Windowed(sc) => {
                    sc.resize(&mut self.ctx, width, height)?;
                    (
                        sc.extent.width,
                        sc.extent.height,
                        sc.format,
                        sc.depth_sample_view,
                    )
                }
            };
        if let Some(pp) = &mut self.postprocess {
            pp.resize(
                &mut self.ctx,
                actual_w,
                actual_h,
                output_format,
                depth_sample_view,
            )?;
            write_sampled_texture_set(
                &self.ctx.device,
                self.ui_backdrop_set,
                pp.ui_backdrop_view(),
                pp.linear_sampler(),
            );
            write_sampled_texture_set(
                &self.ctx.device,
                self.water_depth_set,
                pp.water_depth_view(),
                pp.linear_sampler(),
            );
            self.hdr_scene = 0;
        }
        self.viewport = Viewport::full(actual_w.max(1), actual_h.max(1));
        Ok(())
    }

    // --- Resource creation ---

    pub fn create_vertex_buffer(&mut self, vertices: &[VertexWw3d]) -> Result<BufferId> {
        let bytes = bytemuck::cast_slice(vertices);
        let id = BufferId(next_resource_id(self.buffers.len())?);
        let buf = GpuBuffer::new_static_with_data(
            &mut self.ctx,
            &format!("zhr_vb_{}", id.0),
            vk::BufferUsageFlags::VERTEX_BUFFER,
            bytes,
        )?;
        self.buffers.push(Some(buf));
        Ok(id)
    }

    pub fn create_index_buffer_u16(&mut self, indices: &[u16]) -> Result<BufferId> {
        let bytes = bytemuck::cast_slice(indices);
        let id = BufferId(next_resource_id(self.buffers.len())?);
        let buf = GpuBuffer::new_static_with_data(
            &mut self.ctx,
            &format!("zhr_ib_{}", id.0),
            vk::BufferUsageFlags::INDEX_BUFFER,
            bytes,
        )?;
        self.buffers.push(Some(buf));
        Ok(id)
    }

    /// Creates a persistent GPU vertex buffer directly in host-visible/ReBAR VRAM (zero `submit_immediate` stall).
    pub fn create_vertex_buffer_cached(&mut self, vertices: &[VertexWw3d]) -> Result<BufferId> {
        let bytes = bytemuck::cast_slice(vertices);
        let id = BufferId(next_resource_id(self.buffers.len())?);
        let mut buf = GpuBuffer::new(
            &mut self.ctx,
            &format!("zhr_cvb_{}", id.0),
            bytes.len() as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            gpu_allocator::MemoryLocation::CpuToGpu,
        )?;
        buf.write_bytes(0, bytes)?;
        self.buffers.push(Some(buf));
        Ok(id)
    }

    /// Creates a persistent GPU 16-bit index buffer directly in host-visible/ReBAR VRAM (zero `submit_immediate` stall).
    pub fn create_index_buffer_u16_cached(&mut self, indices: &[u16]) -> Result<BufferId> {
        let bytes = bytemuck::cast_slice(indices);
        let id = BufferId(next_resource_id(self.buffers.len())?);
        let mut buf = GpuBuffer::new(
            &mut self.ctx,
            &format!("zhr_cib_{}", id.0),
            bytes.len() as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            gpu_allocator::MemoryLocation::CpuToGpu,
        )?;
        buf.write_bytes(0, bytes)?;
        self.buffers.push(Some(buf));
        Ok(id)
    }

    pub fn destroy_buffer(&mut self, id: BufferId) -> Result<()> {
        let Some(slot @ Some(_)) = self.buffers.get_mut(id.0 as usize) else {
            return Ok(());
        };
        if let Some(af) = &self.active_frame {
            self.frames[af.slot_index]
                .retired_buffers
                .extend(slot.take());
        } else {
            // SAFETY: Outside an active frame, wait for GPU references before removing the slot.
            unsafe { self.ctx.device.device_wait_idle()? };
            slot.take()
                .expect("live buffer slot")
                .destroy(&mut self.ctx);
        }
        Ok(())
    }

    pub fn create_texture_2d(
        &mut self,
        width: u32,
        height: u32,
        format: TextureFormat,
        pixels: &[u8],
        sampler_desc: SamplerDesc,
    ) -> Result<TextureId> {
        let expected = format.expected_byte_size(width, height);
        if pixels.len() < expected {
            return Err(VkError::State("texture pixel buffer smaller than expected"));
        }
        let sampler =
            self.samplers
                .get_or_create(&self.ctx.device, sampler_desc, self.ctx.max_anisotropy)?;
        let id = TextureId(next_resource_id(self.textures.len())?);
        let tex = if let Some(af) = self.active_frame.as_mut()
            && !(af.msaa_active && af.rendering_begun)
        {
            let slot_index = af.slot_index;
            let cmd = af.cmd;
            if af.rendering_begun {
                af.rendering_begun = false;
                // SAFETY: Active dynamic rendering pass suspended cleanly before transfer commands.
                unsafe { self.ctx.device.cmd_end_rendering(cmd) };
            }
            GpuTexture::new_2d_recorded(
                &mut self.ctx,
                cmd,
                &mut self.frames[slot_index].retired_buffers,
                &format!("zhr_tex_{}", id.0),
                width,
                height,
                format,
                &pixels[..expected],
                sampler,
                self.texture_pool,
                self.pipelines.set1_texture_layout,
            )?
        } else {
            GpuTexture::new_2d(
                &mut self.ctx,
                &format!("zhr_tex_{}", id.0),
                width,
                height,
                format,
                &pixels[..expected],
                sampler,
                self.texture_pool,
                self.pipelines.set1_texture_layout,
            )?
        };
        self.textures.push(Some(TextureSlot {
            original: tex,
            remastered: None,
            sampler: sampler_desc,
        }));
        self.live_texture_count += 1;
        self.submit_texture_for_remaster(id, width, height, format, &pixels[..expected]);
        Ok(id)
    }

    /// Creates a 2D texture from a tightly-packed multi-mip pixel buffer (`mip_count` levels).
    pub fn create_texture_2d_mips(
        &mut self,
        width: u32,
        height: u32,
        mip_count: u32,
        format: TextureFormat,
        pixels: &[u8],
        sampler_desc: SamplerDesc,
    ) -> Result<TextureId> {
        let expected_base = format.expected_byte_size(width, height);
        if pixels.len() < expected_base {
            return Err(VkError::State("texture pixel buffer smaller than expected"));
        }
        let sampler =
            self.samplers
                .get_or_create(&self.ctx.device, sampler_desc, self.ctx.max_anisotropy)?;
        let id = TextureId(next_resource_id(self.textures.len())?);
        let tex = if let Some(af) = self.active_frame.as_mut()
            && !(af.msaa_active && af.rendering_begun)
        {
            let slot_index = af.slot_index;
            let cmd = af.cmd;
            if af.rendering_begun {
                af.rendering_begun = false;
                // SAFETY: Active dynamic rendering pass suspended cleanly before transfer commands.
                unsafe { self.ctx.device.cmd_end_rendering(cmd) };
            }
            GpuTexture::new_2d_with_mips_recorded(
                &mut self.ctx,
                cmd,
                &mut self.frames[slot_index].retired_buffers,
                &format!("zhr_tex_{}", id.0),
                width,
                height,
                mip_count,
                format,
                pixels,
                sampler,
                self.texture_pool,
                self.pipelines.set1_texture_layout,
            )?
        } else {
            GpuTexture::new_2d_with_mips(
                &mut self.ctx,
                &format!("zhr_tex_{}", id.0),
                width,
                height,
                mip_count,
                format,
                pixels,
                sampler,
                self.texture_pool,
                self.pipelines.set1_texture_layout,
            )?
        };
        self.textures.push(Some(TextureSlot {
            original: tex,
            remastered: None,
            sampler: sampler_desc,
        }));
        self.live_texture_count += 1;
        self.submit_texture_for_remaster(id, width, height, format, &pixels[..expected_base]);
        Ok(id)
    }

    fn submit_texture_for_remaster(
        &self,
        id: TextureId,
        width: u32,
        height: u32,
        format: TextureFormat,
        base_pixels: &[u8],
    ) {
        let Some(worker) = self.remaster_worker.as_ref() else {
            return;
        };
        if !(32..=512).contains(&width) || !(32..=512).contains(&height) {
            return;
        }
        let rgba8 = match format {
            TextureFormat::Rgba8Unorm => Some(base_pixels.to_vec()),
            TextureFormat::Bgra8Unorm => Some(zhr_remaster::bgra8_to_rgba8(base_pixels)),
            TextureFormat::Bc1RgbaUnorm => {
                zhr_remaster::decode_bc_to_rgba8(2, width, height, base_pixels)
            }
            TextureFormat::Bc2Unorm => {
                zhr_remaster::decode_bc_to_rgba8(3, width, height, base_pixels)
            }
            TextureFormat::Bc3Unorm => {
                zhr_remaster::decode_bc_to_rgba8(4, width, height, base_pixels)
            }
        };
        if let Some(rgba8) = rgba8 {
            if is_font_alpha_mask(&rgba8) {
                return;
            }
            worker.submit(RemasterJob {
                texture_id: id.0,
                width,
                height,
                rgba8,
            });
        }
    }

    /// Enables the background 2x texture remastering worker (used in tests or runtime opt-in).
    pub fn enable_texture_remastering(&mut self) {
        if self.remaster_worker.is_none() {
            self.remaster_worker = Some(RemasterWorker::with_defaults());
        }
    }

    pub fn remastered_texture_count(&self) -> usize {
        self.remastered_texture_count
    }

    pub fn destroy_texture(&mut self, id: TextureId) -> Result<()> {
        if id == self.default_white_texture {
            return Ok(());
        }
        if self.active_texture == id {
            self.active_texture = self.default_white_texture;
        }
        if self.active_texture1 == id {
            self.active_texture1 = self.default_white_texture;
        }
        let Some(slot @ Some(_)) = self.textures.get_mut(id.0 as usize) else {
            return Ok(());
        };
        if self.active_frame.is_none() {
            // SAFETY: Outside an active frame, wait idle before freeing texture/descriptor sets.
            unsafe { self.ctx.device.device_wait_idle()? };
        }
        let TextureSlot {
            original,
            remastered,
            ..
        } = slot.take().expect("live texture slot");
        self.live_texture_count -= 1;
        self.remastered_texture_count -= usize::from(remastered.is_some());
        let textures = std::iter::once(original).chain(remastered);
        if let Some(af) = &self.active_frame {
            self.frames[af.slot_index].retired_textures.extend(textures);
            return Ok(());
        }
        for tex in textures {
            let ds = tex.descriptor_set;
            tex.destroy(&mut self.ctx);
            // SAFETY: `texture_pool` was created with FREE_DESCRIPTOR_SET.
            unsafe {
                let _ = self
                    .ctx
                    .device
                    .free_descriptor_sets(self.texture_pool, &[ds]);
            }
        }
        Ok(())
    }

    // --- WW3D2 Render State Setters ---

    pub fn set_world(&mut self, m: Mat4) {
        let world = m.to_cols_array_2d();
        if bytemuck::bytes_of(&self.uniforms.world) != bytemuck::bytes_of(&world) {
            self.uniforms.world = world;
            self.mvp_dirty = true;
            self.uniform_dirty = true;
        }
    }

    pub fn set_view(&mut self, m: Mat4) {
        if self.update_view_matrix(m) {
            self.cached_cam_pos = if m.determinant().abs() > 1e-6 {
                m.inverse().w_axis.truncate()
            } else {
                Vec3::new(0.0, 0.0, 100.0)
            };
        } else if m == Mat4::IDENTITY {
            self.set_camera_position(Vec3::ZERO);
        }
    }

    fn update_view_matrix(&mut self, m: Mat4) -> bool {
        if bytemuck::bytes_of(&self.view_matrix) == bytemuck::bytes_of(&m) {
            return false;
        }
        self.view_matrix = m;
        self.uniforms.set_view(m);
        self.view_proj_dirty = true;
        self.uniform_dirty = true;
        true
    }

    fn set_camera_position(&mut self, position: Vec3) {
        self.uniform_dirty |= self.cached_cam_pos.to_array().map(f32::to_bits)
            != position.to_array().map(f32::to_bits);
        self.cached_cam_pos = position;
    }

    pub fn set_projection(&mut self, m: Mat4) {
        if bytemuck::bytes_of(&self.proj_matrix) != bytemuck::bytes_of(&m) {
            self.proj_matrix = m;
            self.uniforms.set_projection(m);
            self.view_proj_dirty = true;
            self.uniform_dirty = true;
        }
    }

    pub fn set_stencil(&mut self, stencil: StencilState) {
        self.pipeline_dirty |= self.stencil.pipeline_key() != stencil.pipeline_key();
        self.stencil = stencil;
    }

    pub fn set_world_identity(&mut self) {
        self.set_world(Mat4::IDENTITY);
    }

    pub fn set_view_identity(&mut self) {
        // The default screen view uses a synthetic camera position.
        self.update_view_matrix(Mat4::IDENTITY);
        self.set_camera_position(Vec3::new(0.0, 0.0, 100.0));
    }

    pub fn set_graphics_settings(&mut self, settings: GraphicsSettings) {
        self.uniform_dirty |= self.graphics.mode != settings.mode
            || self.graphics.pbr_lighting != settings.pbr_lighting;
        self.graphics = settings;
    }

    pub fn graphics_settings(&self) -> GraphicsSettings {
        self.graphics
    }

    pub fn set_material_hint(&mut self, hint: u32) {
        if self.material_hint != hint {
            self.material_hint = hint;
            self.uniform_dirty = true;
            self.pipeline_dirty |= self.wireframe;
        }
    }

    /// Registers a 3D battlefield explosion shockwave that whips nearby flags & canopies outward.
    pub fn add_wind_impulse(&mut self, x: f32, y: f32, z: f32, strength: f32) {
        if !strength.is_finite() || strength <= 0.01 {
            return;
        }
        let now = Instant::now();
        let clamped = strength.clamp(0.1, 4.0);
        // Keep the stronger impulse if an even larger blast is still actively decaying.
        if let Some((_, cur_str, cur_t)) = self.wind_blast {
            let dt = now.saturating_duration_since(cur_t).as_secs_f32();
            let decayed = cur_str * (-dt * 2.4).exp();
            if decayed > clamped * 1.15 {
                return;
            }
        }
        self.wind_blast = Some(([x, y, z], clamped, now));
        if let Some(af) = &mut self.active_frame {
            af.frame_wind_blast = [x, y, z, clamped];
            self.uniform_dirty = true;
        }
    }

    pub fn set_ambient(&mut self, color: Vec3) {
        let previous = self.uniforms.ambient_and_lighting;
        self.uniforms.set_ambient(color);
        self.uniform_dirty |= bytemuck::bytes_of(&previous)
            != bytemuck::bytes_of(&self.uniforms.ambient_and_lighting);
    }

    pub fn set_lighting_enabled(&mut self, enabled: bool) {
        if (self.uniforms.ambient_and_lighting[3] > 0.5) != enabled {
            self.uniforms.set_lighting_enabled(enabled);
            self.uniform_dirty = true;
            self.pipeline_dirty |= self.wireframe;
        }
    }

    pub fn set_light(&mut self, index: usize, light: GpuLight) {
        if let Some(current) = self.uniforms.lights.get_mut(index)
            && bytemuck::bytes_of(current) != bytemuck::bytes_of(&light)
        {
            *current = light;
            self.uniform_dirty = true;
        }
    }

    pub fn clear_light(&mut self, index: usize) {
        self.set_light(index, GpuLight::DISABLED);
    }

    pub fn set_fog(&mut self, fog: FogState) {
        let previous_color = self.uniforms.fog_color_and_enable;
        let previous_params = self.uniforms.fog_and_shader_params;
        self.uniforms.set_fog(fog);
        self.uniform_dirty |= bytemuck::bytes_of(&previous_color)
            != bytemuck::bytes_of(&self.uniforms.fog_color_and_enable)
            || bytemuck::bytes_of(&previous_params)
                != bytemuck::bytes_of(&self.uniforms.fog_and_shader_params);
    }

    pub fn set_shader(&mut self, shader: ShaderKey) {
        if self.shader != shader {
            self.shader = shader;
            self.uniform_dirty = true;
            self.pipeline_dirty = true;
        }
    }

    pub fn set_alpha_test_ref(&mut self, alpha_ref: f32) {
        let alpha_ref = alpha_ref.clamp(0.0, 1.0);
        self.uniform_dirty |= self.alpha_test_ref.to_bits() != alpha_ref.to_bits();
        self.alpha_test_ref = alpha_ref;
    }

    pub fn set_texture(&mut self, tex: Option<TextureId>) {
        self.active_texture = tex.unwrap_or(self.default_white_texture);
    }

    pub fn set_texture_stage(&mut self, stage: u32, tex: Option<TextureId>) {
        let id = tex.unwrap_or(self.default_white_texture);
        match stage {
            0 => self.active_texture = id,
            1 => self.active_texture1 = id,
            _ => {}
        }
    }

    pub fn set_texture_factor(&mut self, rgba: [f32; 4]) {
        self.uniform_dirty |=
            bytemuck::bytes_of(&self.uniforms.tfactor) != bytemuck::bytes_of(&rgba);
        self.uniforms.tfactor = rgba;
    }

    pub fn set_stage_state(
        &mut self,
        stage: u32,
        color_op: u32,
        color_args: u32,
        alpha_op: u32,
        alpha_args: u32,
    ) {
        let ops = [color_op, color_args, alpha_op, alpha_args];
        let current = match stage {
            0 => &mut self.uniforms.stage0_ops,
            1 => &mut self.uniforms.stage1_ops,
            _ => return,
        };
        self.uniform_dirty |= *current != ops;
        *current = ops;
    }

    pub fn set_tex_gen(&mut self, stage: u32, mode: u32, src_idx: u32, matrix: Option<Mat4>) {
        let (index, current_matrix) = match stage {
            0 => (0, &mut self.uniforms.tex_matrix0),
            1 => (2, &mut self.uniforms.tex_matrix1),
            _ => return,
        };
        let params = &mut self.uniforms.tex_gen_params;
        self.uniform_dirty |= params[index] != mode || params[index + 1] != src_idx;
        params[index] = mode;
        params[index + 1] = src_idx;
        if let Some(m) = matrix {
            let next = m.to_cols_array_2d();
            self.uniform_dirty |= bytemuck::bytes_of(current_matrix) != bytemuck::bytes_of(&next);
            *current_matrix = next;
        }
    }

    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.viewport = viewport;
        if let Some(af) = &self.active_frame
            && af.rendering_begun
        {
            let cmd = af.cmd;
            apply_viewport_and_scissor(&self.ctx.device, cmd, viewport);
        }
    }

    // --- Frame Lifecycle ---

    // The caller has already waited on the slot's fence. Never read its initial, unused queries.
    fn collect_gpu_timestamps(&mut self, slot_index: usize) {
        let Some(pool) = self.timestamp_pool else {
            return;
        };
        let Some(frame_index) = self.frames[slot_index].timestamp_frame.take() else {
            return;
        };
        if frame_index <= self.last_gpu_frame_index {
            return;
        }
        let mut ticks = [0u64; 2];
        // SAFETY: This slot's two queries belong to the pool and their submission has completed.
        let result = unsafe {
            self.ctx.device.get_query_pool_results(
                pool,
                (slot_index * 2) as u32,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        self.last_gpu_frame_index = frame_index;
        self.last_gpu_frame_ms = if result.is_ok() {
            // Mask the subtraction to handle devices whose timestamp counter wraps below 64 bits.
            let mask = u64::MAX >> (64 - self.ctx.timestamp_valid_bits);
            let elapsed_ticks = ticks[1].wrapping_sub(ticks[0]) & mask;
            elapsed_ticks as f64 * f64::from(self.ctx.timestamp_period_ns) / 1_000_000.0
        } else {
            -1.0
        };
    }

    pub fn begin_frame(&mut self) -> Result<()> {
        if self.active_frame.is_some() {
            return Err(VkError::State(
                "begin_frame called while a frame is already active",
            ));
        }

        let begin_start = Instant::now();
        let slot_index = self.frame_cursor;
        self.stats = RenderStats::default();

        let fence = self.frames[slot_index].in_flight_fence;
        let image_available = self.frames[slot_index].image_available;
        // SAFETY: `fence` belongs to `ctx.device`.
        unsafe { self.ctx.device.wait_for_fences(&[fence], true, u64::MAX)? };
        self.collect_gpu_timestamps(slot_index);

        let (
            swapchain_image_index,
            target_image,
            target_view,
            depth_image,
            depth_view,
            color_format,
            depth_format,
            extent,
            old_layout,
        ) = match self.target.as_ref().expect("render target alive") {
            RenderTarget::Headless(t) => (
                None,
                t.color_image,
                t.color_view,
                t.depth_image,
                t.depth_view,
                t.color_format,
                t.depth_format,
                vk::Extent2D {
                    width: t.width,
                    height: t.height,
                },
                t.color_layout,
            ),
            RenderTarget::Windowed(sc) => {
                // SAFETY: `swapchain` and `image_available` are valid.
                let (idx, _suboptimal) = unsafe {
                    sc.swapchain_loader.acquire_next_image(
                        sc.swapchain,
                        u64::MAX,
                        image_available,
                        vk::Fence::null(),
                    )?
                };
                (
                    Some(idx),
                    sc.images[idx as usize],
                    sc.views[idx as usize],
                    sc.depth_image,
                    sc.depth_view,
                    sc.format,
                    self.ctx.depth_format,
                    sc.extent,
                    vk::ImageLayout::UNDEFINED,
                )
            }
        };

        let slot = &mut self.frames[slot_index];
        slot.uniform_ring.reset();
        slot.dynamic_vb.reset();
        slot.dynamic_ib.reset();
        let retired: Vec<GpuTexture> = std::mem::take(&mut slot.retired_textures);
        let retired_bufs: Vec<GpuBuffer> = std::mem::take(&mut slot.retired_buffers);
        let cmd = slot.cmd;
        for buf in retired_bufs {
            buf.destroy(&mut self.ctx);
        }
        for tex in retired {
            let ds = tex.descriptor_set;
            tex.destroy(&mut self.ctx);
            // SAFETY: Fence was waited, so no in-flight commands reference `ds`.
            unsafe {
                let _ = self
                    .ctx
                    .device
                    .free_descriptor_sets(self.texture_pool, &[ds]);
            }
        }

        reset_and_begin(&self.ctx.device, cmd)?;
        let frame_now = Instant::now();
        let cpu_begin_ms = frame_now.duration_since(begin_start).as_secs_f64() * 1_000.0;
        if let Some(pool) = self.timestamp_pool {
            let query = (slot_index * 2) as u32;
            // SAFETY: The slot fence was waited, so its query pair can be reset and reused.
            unsafe {
                self.ctx.device.cmd_reset_query_pool(cmd, pool, query, 2);
                self.ctx.device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    pool,
                    query,
                );
            }
        }

        // Zero-stall async texture hot-swap: record up to 8 completed 2x remastered textures directly
        // into this frame's command buffer (ZERO `submit_immediate()` / `vkQueueWaitIdle()` stalls!).
        if let Some(worker) = self.remaster_worker.as_ref() {
            let finished = worker.poll_completed(8);
            for item in finished {
                let Some(Some(texture)) = self.textures.get_mut(item.texture_id as usize) else {
                    continue;
                };
                if let Ok(sampler) = self.samplers.get_or_create(
                    &self.ctx.device,
                    texture.sampler,
                    self.ctx.max_anisotropy,
                ) && let Ok(up_tex) = GpuTexture::new_2d_recorded(
                    &mut self.ctx,
                    cmd,
                    &mut self.frames[slot_index].retired_buffers,
                    &format!("zhr_tex_2x_{}", item.texture_id),
                    item.width,
                    item.height,
                    TextureFormat::Rgba8Unorm,
                    &item.albedo_rgba8,
                    sampler,
                    self.texture_pool,
                    self.pipelines.set1_texture_layout,
                ) {
                    if let Some(prev) = texture.remastered.replace(up_tex) {
                        self.frames[slot_index].retired_textures.push(prev);
                    } else {
                        self.remastered_texture_count += 1;
                    }
                }
            }
        }

        // Transition HDR scene color target -> COLOR_ATTACHMENT_OPTIMAL.
        let pp = self.postprocess.as_ref().expect("postprocess alive");
        let hdr_image = pp.hdr_image(self.hdr_scene);
        let barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(
                vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            )
            .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image(hdr_image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            )];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barrier);
        // SAFETY: Valid image barrier on recording command buffer.
        unsafe { self.ctx.device.cmd_pipeline_barrier2(cmd, &dep) };

        let msaa_active = self.graphics.mode != GraphicsMode::Classic
            && self.ctx.msaa_samples != vk::SampleCountFlags::TYPE_1
            && pp.hdr_msaa_view().is_some()
            && pp.depth_msaa_view().is_some();

        self.pending_clear = None;
        let (frame_time_sec, frame_wind_blast) = self.frame_animation(frame_now);
        self.uniform_dirty = true;
        self.active_frame = Some(ActiveFrame {
            slot_index,
            cmd,
            cpu_begin_ms,
            frame_time_sec,
            frame_wind_blast,
            swapchain_image_index,
            target_image,
            target_view,
            target_old_layout: old_layout,
            hdr_scene: self.hdr_scene,
            scene_before_ui: None,
            depth_image,
            depth_view,
            color_format,
            depth_format,
            extent,
            rendering_begun: false,
            msaa_active,
            msaa_samples_used: 1,
            has_3d_depth_writes: false,
            ssao_applied: false,
            smaa_applied: false,
            backdrop_captured: false,
            water_depth_captured: false,
            last_3d_proj: Mat4::IDENTITY,
            bound_pipeline_key: None,
            bound_stencil: None,
            bound_vb: None,
            bound_ib: None,
            last_uniform: None,
            uniform_bound: false,
            stage1_source: Stage1Source::Texture,
            last_texture: vk::DescriptorSet::null(),
            last_texture1: vk::DescriptorSet::null(),
        });
        Ok(())
    }

    /// Queues or executes a clear of the color and/or depth-stencil target.
    pub fn clear(&mut self, clear: ClearState) -> Result<()> {
        let Some(af) = &mut self.active_frame else {
            return Err(VkError::State("clear called outside begin_frame/end_frame"));
        };
        if !af.rendering_begun {
            self.pending_clear = Some(clear);
            self.ensure_rendering_begun()?;
        } else {
            // Mid-pass clear via vkCmdClearAttachments.
            let cmd = af.cmd;
            let mut attachments = Vec::new();
            if clear.clear_color {
                attachments.push(
                    vk::ClearAttachment::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .color_attachment(0)
                        .clear_value(vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: clear.color,
                            },
                        }),
                );
            }
            if clear.clear_depth_stencil {
                let has_stencil = matches!(
                    af.depth_format,
                    vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT
                );
                let mut aspect = vk::ImageAspectFlags::DEPTH;
                if has_stencil {
                    aspect |= vk::ImageAspectFlags::STENCIL;
                }
                attachments.push(
                    vk::ClearAttachment::default()
                        .aspect_mask(aspect)
                        .clear_value(vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: clear.depth,
                                stencil: clear.stencil,
                            },
                        }),
                );
            }
            if !attachments.is_empty() {
                let rects = [vk::ClearRect::default()
                    .rect(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: af.extent,
                    })
                    .base_array_layer(0)
                    .layer_count(1)];
                // SAFETY: Dynamic rendering is active with matching attachments.
                unsafe {
                    self.ctx
                        .device
                        .cmd_clear_attachments(cmd, &attachments, &rects);
                }
            }
        }
        Ok(())
    }

    fn ensure_rendering_begun(&mut self) -> Result<()> {
        let Some(af) = &mut self.active_frame else {
            return Err(VkError::State("draw called outside begin_frame/end_frame"));
        };
        if af.rendering_begun {
            return Ok(());
        }

        let clear = self.pending_clear.take().unwrap_or(ClearState {
            clear_color: false,
            clear_depth_stencil: false,
            ..Default::default()
        });

        let has_stencil = matches!(
            af.depth_format,
            vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT
        );

        let pp = self.postprocess.as_ref().expect("postprocess alive");
        let hdr_view = pp.hdr_view(af.hdr_scene);
        let pp_msaa = if af.msaa_active {
            pp.hdr_msaa_view().zip(pp.depth_msaa_view())
        } else {
            None
        };

        let color_att = [if let Some((hdr_msaa_view, _)) = pp_msaa {
            vk::RenderingAttachmentInfo::default()
                .image_view(hdr_msaa_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                .resolve_image_view(hdr_view)
                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(if clear.clear_color {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                // MSAA resolves inline into `hdr_view` and is never suspended/reloaded.
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: clear.color,
                    },
                })
        } else {
            vk::RenderingAttachmentInfo::default()
                .image_view(hdr_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(if clear.clear_color {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: clear.color,
                    },
                })
        }];

        let (depth_att, stencil_att) = if let Some((_, depth_msaa_view)) = pp_msaa {
            let d = vk::RenderingAttachmentInfo::default()
                .image_view(depth_msaa_view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
                .resolve_image_view(af.depth_view)
                .resolve_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(if clear.clear_depth_stencil {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: clear.depth,
                        stencil: clear.stencil,
                    },
                });
            let mut s = vk::RenderingAttachmentInfo::default()
                .image_view(depth_msaa_view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(if clear.clear_depth_stencil {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: clear.depth,
                        stencil: clear.stencil,
                    },
                });
            if !self.ctx.independent_resolve_none && self.ctx.stencil_resolve_sample_zero {
                s = s
                    .resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
                    .resolve_image_view(af.depth_view)
                    .resolve_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            }
            (d, s)
        } else {
            let d = vk::RenderingAttachmentInfo::default()
                .image_view(af.depth_view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(if clear.clear_depth_stencil {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: clear.depth,
                        stencil: clear.stencil,
                    },
                });
            (d, d)
        };

        let mut rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: af.extent,
            })
            .layer_count(1)
            .color_attachments(&color_att)
            .depth_attachment(&depth_att);
        if has_stencil {
            rendering_info = rendering_info.stencil_attachment(&stencil_att);
        }

        let cmd = af.cmd;
        // Dynamic rendering has no external subpass dependencies. Order attachment stores
        // and resolves before the next rendering scope loads, clears, or overwrites them.
        sync_rendering_attachments(&self.ctx.device, cmd);
        // SAFETY: Color and depth views are valid for the duration of the command buffer.
        unsafe {
            self.ctx.device.cmd_begin_rendering(cmd, &rendering_info);
        }
        apply_viewport_and_scissor(&self.ctx.device, cmd, self.viewport);
        af.rendering_begun = true;
        if pp_msaa.is_some() {
            af.msaa_samples_used = self.ctx.msaa_samples.as_raw();
        }
        Ok(())
    }

    fn flush_scene_postprocess(&mut self, entering_ui: bool) -> Result<()> {
        let Some(af) = &mut self.active_frame else {
            return Ok(());
        };
        if self.graphics.mode == GraphicsMode::Classic {
            return Ok(());
        }
        let wants_backdrop = entering_ui && self.material_hint == 2 && !af.backdrop_captured;
        let pp = self.postprocess.as_mut().expect("postprocess alive");

        if wants_backdrop && let Some(scene) = af.scene_before_ui {
            // The world command buffer is submitted before the UI command buffer. Append
            // the blur to the world here so earlier HUD draws cannot enter the backdrop.
            pp.capture_ui_backdrop(
                &self.ctx.device,
                self.frames[af.slot_index].cmd,
                af.slot_index,
                scene,
            )?;
            af.backdrop_captured = true;
            self.uniform_dirty = true;
        }

        let do_ssao = af.has_3d_depth_writes && !af.ssao_applied && self.graphics.pbr_lighting;
        let do_smaa = af.has_3d_depth_writes
            && !af.smaa_applied
            && self.graphics.post_fx
            && self.ctx.smaa_enabled;
        let capture_here = wants_backdrop
            && !af.backdrop_captured
            && (af.rendering_begun || af.has_3d_depth_writes);
        let finish_msaa_for_ui = entering_ui && af.msaa_active && af.has_3d_depth_writes;
        // Keep a place to append the blur before any UI touches the scene. Both command
        // buffers use the same slot and fence, so this requires no extra queue submission.
        let separate_ui = entering_ui
            && af.has_3d_depth_writes
            && af.scene_before_ui.is_none()
            && !af.backdrop_captured
            && !capture_here;
        if !do_ssao && !do_smaa && !capture_here && !finish_msaa_for_ui && !separate_ui {
            return Ok(());
        }

        let cmd = af.cmd;
        if af.rendering_begun {
            // SAFETY: Ending the world pass also resolves MSAA before sampling the scene.
            unsafe { self.ctx.device.cmd_end_rendering(cmd) };
            af.rendering_begun = false;
        }
        if do_ssao || do_smaa || finish_msaa_for_ui {
            self.pipeline_dirty |= af.msaa_active;
            af.msaa_active = false;
        }
        if do_ssao || do_smaa || capture_here {
            af.invalidate_graphics_bindings();
        }
        let mut fuse_ssao_into_smaa = false;
        if do_ssao {
            let ssao_computed = pp.apply_ssao(
                &self.ctx.device,
                cmd,
                af.slot_index,
                af.hdr_scene,
                af.depth_image,
                af.depth_format,
                af.last_3d_proj,
                self.graphics,
                !do_smaa,
            )?;
            fuse_ssao_into_smaa = do_smaa && ssao_computed;
            af.ssao_applied = true;
        }
        if do_smaa {
            pp.apply_smaa(
                &self.ctx.device,
                cmd,
                af.slot_index,
                af.hdr_scene,
                self.graphics,
                fuse_ssao_into_smaa,
            )?;
            af.hdr_scene = 1 - af.hdr_scene;
            af.smaa_applied = true;
        }
        if capture_here {
            pp.capture_ui_backdrop(&self.ctx.device, cmd, af.slot_index, af.hdr_scene)?;
            af.backdrop_captured = true;
            self.uniform_dirty = true;
        }
        if separate_ui {
            let ui_cmd = self.frames[af.slot_index].ui_cmd;
            reset_and_begin(&self.ctx.device, ui_cmd)?;
            af.scene_before_ui = Some(af.hdr_scene);
            af.cmd = ui_cmd;
            af.invalidate_graphics_bindings();
            af.bound_vb = None;
            af.bound_ib = None;
        }
        Ok(())
    }

    fn bind_draw_state(&mut self) -> Result<(vk::CommandBuffer, usize)> {
        let is_3d_pass =
            self.shader.depth_compare() != DepthCompare::Always || self.shader.depth_write();
        // Snapshot opaque 3D depth before the first water OR volumetric particle draw so both water
        // (Beer-Lambert refraction/foam/caustics) and volumetric smoke/fire/explosions (soft depth fade)
        // have exact per-pixel scene depth even on land-only maps.
        let needs_scene_depth = matches!(self.material_hint, 1 | 5 | 6);
        if is_3d_pass
            && needs_scene_depth
            && self.graphics.mode != GraphicsMode::Classic
            && self.graphics.pbr_lighting
            && self.active_frame.as_ref().is_some_and(|af| {
                af.rendering_begun && af.has_3d_depth_writes && !af.water_depth_captured
            })
        {
            let (cmd, slot_index, scene, depth_image, depth_format, proj) = {
                let af = self.active_frame.as_mut().expect("active frame");
                af.water_depth_captured = true;
                self.uniform_dirty = true;
                af.rendering_begun = false;
                // All opaque geometry, trees, and stencil shadows are already 4x MSAA resolved by
                // cmd_end_rendering below; translucent water & soft depth-faded particles render into
                // the resolved 1x targets (and still receive SMAA right after), avoiding a full 4x
                // MSAA reload + second resolve every frame.
                self.pipeline_dirty |= af.msaa_active;
                af.msaa_active = false;
                af.invalidate_graphics_bindings();
                (
                    af.cmd,
                    af.slot_index,
                    af.hdr_scene,
                    af.depth_image,
                    af.depth_format,
                    if self.proj_matrix.col(3).z.abs() > 1e-5 {
                        self.proj_matrix
                    } else {
                        af.last_3d_proj
                    },
                )
            };
            // SAFETY: `cmd_begin_rendering` was active before suspending for depth linearization.
            unsafe { self.ctx.device.cmd_end_rendering(cmd) };
            if let Some(pp) = &mut self.postprocess {
                pp.capture_water_depth(
                    &self.ctx.device,
                    cmd,
                    slot_index,
                    scene,
                    depth_image,
                    depth_format,
                    proj,
                )?;
            }
        }

        // When transitioning from 3D world (including stencil shadows) to 2D HUD/UI,
        // finish scene postprocessing and capture the backdrop only for frosted glass.
        if !is_3d_pass && !self.stencil.enabled {
            self.flush_scene_postprocess(true)?;
        }

        self.ensure_rendering_begun()?;
        let af = self
            .active_frame
            .as_mut()
            .ok_or(VkError::State("no active frame"))?;
        if is_3d_pass && self.shader.depth_write() && self.proj_matrix.col(3).z.abs() > 1e-5 {
            af.has_3d_depth_writes = true;
            af.last_3d_proj = self.proj_matrix;
        }
        let slot_index = af.slot_index;

        let cmd = af.cmd;
        if self.pipeline_dirty || af.bound_pipeline_key.is_none() {
            let draw_wireframe = self.wireframe
                && self.ctx.fill_mode_non_solid
                && is_3d_pass
                && self.shader.color_write()
                && self.shader.depth_write()
                && !(self.stencil.enabled && self.stencil.func == DepthCompare::Never)
                && (self.material_hint == 4
                    || (self.material_hint == 0 && self.uniforms.ambient_and_lighting[3] > 0.5))
                && self.shader.src_blend() == SrcBlend::One
                && self.shader.dst_blend() == DstBlend::Zero;
            let active_samples = if af.msaa_active {
                self.ctx.msaa_samples
            } else {
                vk::SampleCountFlags::TYPE_1
            };
            let pipeline_key = PipelineKey::new(
                self.shader,
                self.stencil.pipeline_key(),
                HDR_FORMAT,
                af.depth_format,
                draw_wireframe,
                active_samples,
            );
            if af.bound_pipeline_key != Some(pipeline_key) {
                let pso = self
                    .pipelines
                    .get_or_create(&self.ctx.device, pipeline_key)?;
                // SAFETY: Pipeline matches active dynamic rendering formats.
                unsafe {
                    self.ctx
                        .device
                        .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
                }
                af.bound_pipeline_key = Some(pipeline_key);
                self.stats.pipeline_binds += 1;
            }
            self.pipeline_dirty = false;
        }

        // Dynamic stencil masks & reference (zero PSO churn across shadow/occluder passes).
        // SAFETY: All pipelines enable STENCIL_COMPARE_MASK, STENCIL_WRITE_MASK, STENCIL_REFERENCE.
        unsafe {
            let face = vk::StencilFaceFlags::FRONT_AND_BACK;
            if af
                .bound_stencil
                .is_none_or(|s| s.compare_mask != self.stencil.compare_mask)
            {
                self.ctx
                    .device
                    .cmd_set_stencil_compare_mask(cmd, face, self.stencil.compare_mask);
            }
            if af
                .bound_stencil
                .is_none_or(|s| s.write_mask != self.stencil.write_mask)
            {
                self.ctx
                    .device
                    .cmd_set_stencil_write_mask(cmd, face, self.stencil.write_mask);
            }
            if af
                .bound_stencil
                .is_none_or(|s| s.reference != self.stencil.reference)
            {
                self.ctx
                    .device
                    .cmd_set_stencil_reference(cmd, face, self.stencil.reference);
            }
        }
        af.bound_stencil = Some(self.stencil);

        if self.uniform_dirty {
            self.update_draw_uniforms(is_3d_pass)?;
        }
        let af = self.active_frame.as_mut().expect("active frame");
        let slot = &self.frames[slot_index];
        if !af.uniform_bound {
            let dyn_offset = af.last_uniform.as_ref().expect("draw uniforms uploaded").1;
            // SAFETY: The set is valid and `dyn_offset` is aligned to device limits.
            unsafe {
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipelines.pipeline_layout,
                    0,
                    &[slot.uniform_set],
                    &[dyn_offset],
                );
            }
            af.uniform_bound = true;
        }

        // Keep 2D UI, HUD, and GDI font glyph atlases pixel-sharp; apply 2x remastering to 3D world geometry.
        let use_remastered_tex = is_3d_pass
            && self.graphics.remaster_textures
            && self.graphics.mode != GraphicsMode::Classic;

        let use_combiner = self.uniforms.stage0_ops[0] != 0;
        let tex_id = if use_combiner || self.shader.texturing_enabled() {
            self.active_texture
        } else {
            self.default_white_texture
        };
        let descriptor0 = self
            .textures
            .get(tex_id.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(VkError::InvalidHandle("texture"))?
            .descriptor(use_remastered_tex);
        let descriptor1 = match af.stage1_source {
            Stage1Source::UiBackdrop => self.ui_backdrop_set,
            Stage1Source::WaterDepth => self.water_depth_set,
            Stage1Source::Texture => {
                let tex1_id = if self.uniforms.stage1_ops[0] == 0 {
                    self.default_white_texture
                } else {
                    self.active_texture1
                };
                self.textures
                    .get(tex1_id.0 as usize)
                    .and_then(Option::as_ref)
                    .ok_or(VkError::InvalidHandle("texture1"))?
                    .descriptor(use_remastered_tex)
            }
        };

        for (set_index, bound, descriptor) in [
            (1, &mut af.last_texture, descriptor0),
            (2, &mut af.last_texture1, descriptor1),
        ] {
            if *bound != descriptor {
                // SAFETY: The selected texture or postprocess descriptor is valid for this draw.
                unsafe {
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipelines.pipeline_layout,
                        set_index,
                        &[descriptor],
                        &[],
                    );
                }
                *bound = descriptor;
                self.stats.texture_binds += 1;
            }
        }

        Ok((cmd, slot_index))
    }

    // Keep the uniform snapshot and its temporaries out of the clean draw path.
    #[inline(never)]
    fn update_draw_uniforms(&mut self, is_3d_pass: bool) -> Result<()> {
        let af = self.active_frame.as_mut().expect("active frame");
        // Sync dynamic shader flags into the per-draw uniform snapshot.
        if self.view_proj_dirty {
            self.view_proj = self.proj_matrix * self.view_matrix;
            self.view_proj_dirty = false;
            self.mvp_dirty = true;
        }
        if self.mvp_dirty {
            let world = Mat4::from_cols_array_2d(&self.uniforms.world);
            self.uniforms.mvp = (self.view_proj * world).to_cols_array_2d();
            self.mvp_dirty = false;
        }
        let mut draw_uniforms = self.uniforms;
        draw_uniforms.set_texturing(self.shader.texturing_enabled());
        draw_uniforms.set_alpha_test(self.shader.alpha_test_enabled(), self.alpha_test_ref);
        if !self.shader.fog_enabled() {
            draw_uniforms.fog_color_and_enable[3] = 0.0;
        }

        // Populate 3D PBR lighting & split-screen uniforms.
        let pbr_mode = if !self.graphics.pbr_lighting || self.graphics.mode == GraphicsMode::Classic
        {
            0.0
        } else if self.graphics.mode == GraphicsMode::SplitScreen {
            2.0
        } else {
            1.0
        };
        let cam_pos = self.cached_cam_pos;
        draw_uniforms.camera_pos_and_pbr = [cam_pos.x, cam_pos.y, cam_pos.z, pbr_mode];

        let is_additive = self.shader.dst_blend() == DstBlend::One
            && matches!(self.shader.src_blend(), SrcBlend::One | SrcBlend::SrcAlpha);
        let is_multiplicative =
            matches!(self.shader.src_blend(), SrcBlend::Zero | SrcBlend::DstColor)
                || self.shader.dst_blend() == DstBlend::SrcColor;
        let lighting_on = draw_uniforms.ambient_and_lighting[3] > 0.5;

        let is_3d_lit = is_3d_pass && lighting_on && !is_additive && !is_multiplicative;
        let is_hdr_emissive = is_3d_pass && is_additive;
        let is_3d_unlit_surface = is_3d_pass
            && !lighting_on
            && !is_additive
            && !is_multiplicative
            && !self.shader.blend_enabled();
        let split_x_pixels = (af.extent.width as f32) * 0.5;
        draw_uniforms.render_flags = [
            if is_3d_lit { 1.0 } else { 0.0 },
            if is_hdr_emissive { 1.0 } else { 0.0 },
            split_x_pixels,
            if is_3d_unlit_surface { 1.0 } else { 0.0 },
        ];
        let use_ui_glass = !is_3d_pass
            && self.material_hint == 2
            && self.graphics.mode != GraphicsMode::Classic
            && af.backdrop_captured;
        let stage1_free = self.uniforms.stage1_ops[0] == 0;
        let is_vol_smoke = is_3d_pass
            && self.material_hint == 5
            && self.graphics.mode != GraphicsMode::Classic
            && self.graphics.pbr_lighting;
        let is_vol_fire = is_3d_pass
            && self.material_hint == 6
            && self.graphics.mode != GraphicsMode::Classic
            && self.graphics.pbr_lighting;
        let use_water_depth = is_3d_pass
            && (self.material_hint == 1 || (matches!(self.material_hint, 5 | 6) && stage1_free))
            && self.graphics.mode != GraphicsMode::Classic
            && self.graphics.pbr_lighting
            && af.water_depth_captured;
        let is_cloth_flag = is_3d_pass
            && self.material_hint == 7
            && self.graphics.mode != GraphicsMode::Classic
            && self.graphics.pbr_lighting;
        let is_cloth_canopy = is_3d_pass
            && self.material_hint == 8
            && self.graphics.mode != GraphicsMode::Classic
            && self.graphics.pbr_lighting;
        let glass_hint = if use_ui_glass {
            if self.graphics.mode == GraphicsMode::SplitScreen {
                3.0
            } else {
                2.0
            }
        } else if is_cloth_flag {
            6.0
        } else if is_cloth_canopy {
            7.0
        } else if is_vol_fire {
            5.0
        } else if is_vol_smoke {
            4.0
        } else if is_3d_pass && self.material_hint == 1 {
            1.0
        } else {
            0.0
        };
        let screen_inv_w = if use_ui_glass || use_water_depth {
            1.0 / (af.extent.width.max(1) as f32)
        } else {
            0.0
        };
        let screen_inv_h = if use_ui_glass || use_water_depth {
            1.0 / (af.extent.height.max(1) as f32)
        } else {
            0.0
        };
        draw_uniforms.water_params = [af.frame_time_sec, glass_hint, screen_inv_w, screen_inv_h];
        draw_uniforms.wind_blast = af.frame_wind_blast;

        let uniform_bytes = bytemuck::bytes_of(&draw_uniforms);
        // Some state changes have no effect on the emitted uniforms. In that case,
        // keep the previous upload even on the dirty path.
        if af
            .last_uniform
            .as_ref()
            .is_none_or(|(previous, _)| bytemuck::bytes_of(previous) != uniform_bytes)
        {
            let slot = &mut self.frames[af.slot_index];
            let alignment = self.ctx.min_uniform_offset_alignment as usize;
            let offset = slot.uniform_ring.push_bytes(uniform_bytes, alignment)? as u32;
            af.last_uniform = Some((draw_uniforms, offset));
            af.uniform_bound = false;
        }
        af.stage1_source = if use_ui_glass {
            Stage1Source::UiBackdrop
        } else if use_water_depth {
            Stage1Source::WaterDepth
        } else {
            Stage1Source::Texture
        };
        self.uniform_dirty = false;
        Ok(())
    }

    /// Draws indexed triangles from static GPU vertex & index buffers.
    pub fn draw_indexed(
        &mut self,
        vb: BufferId,
        ib: BufferId,
        index_count: u32,
        first_index: u32,
        vertex_offset: i32,
    ) -> Result<()> {
        let vb_vk = self
            .buffers
            .get(vb.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(VkError::InvalidHandle("vertex buffer"))?
            .buffer;
        let ib_vk = self
            .buffers
            .get(ib.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(VkError::InvalidHandle("index buffer"))?
            .buffer;

        let (cmd, _) = self.bind_draw_state()?;
        self.active_frame
            .as_mut()
            .expect("active frame")
            .bind_geometry(&self.ctx.device, (vb_vk, 0), (ib_vk, 0));
        // SAFETY: Geometry and pipeline state are bound inside active rendering.
        unsafe {
            self.ctx
                .device
                .cmd_draw_indexed(cmd, index_count, 1, first_index, vertex_offset, 0);
        }
        self.stats.draw_calls += 1;
        self.stats.triangles += index_count / 3;
        Ok(())
    }

    /// Uploads transient vertices & 16-bit indices into the per-frame ring buffer and draws immediately.
    /// Ideal for WW3D2 `DynamicVBAccessClass` / `DynamicIBAccessClass`, particles, UI, and debug geometry.
    pub fn draw_dynamic(&mut self, vertices: &[VertexWw3d], indices: &[u16]) -> Result<()> {
        if vertices.is_empty() || indices.is_empty() {
            return Ok(());
        }
        let (cmd, slot_index) = self.bind_draw_state()?;

        let slot = &mut self.frames[slot_index];
        let vb_offset = slot
            .dynamic_vb
            .push_bytes(bytemuck::cast_slice(vertices), 16)?;
        let ib_offset = slot
            .dynamic_ib
            .push_bytes(bytemuck::cast_slice(indices), 4)?;
        let vb_vk = slot.dynamic_vb.gpu.buffer;
        let ib_vk = slot.dynamic_ib.gpu.buffer;

        self.active_frame
            .as_mut()
            .expect("active frame")
            .bind_geometry(&self.ctx.device, (vb_vk, vb_offset), (ib_vk, ib_offset));
        // SAFETY: Offsets lie inside the frame's dynamic ring buffers and match bound pipeline.
        unsafe {
            self.ctx
                .device
                .cmd_draw_indexed(cmd, indices.len() as u32, 1, 0, 0, 0);
        }
        self.stats.draw_calls += 1;
        self.stats.triangles += (indices.len() as u32) / 3;
        Ok(())
    }

    pub fn end_frame(&mut self) -> Result<()> {
        // Ensure a frame with only `begin_frame` + `clear` still executes the clear pass.
        if self
            .active_frame
            .as_ref()
            .is_some_and(|af| !af.rendering_begun)
            && self.pending_clear.is_some()
        {
            self.ensure_rendering_begun()?;
        }

        // For pure-3D frames with no 2D UI draws, apply SSAO before bloom + composite.
        self.flush_scene_postprocess(false)?;

        let af = self.active_frame.take().ok_or(VkError::State(
            "end_frame called without matching begin_frame",
        ))?;
        let slot = &self.frames[af.slot_index];
        let cmd = af.cmd;

        if af.rendering_begun {
            // SAFETY: `cmd_begin_rendering` was called for this frame.
            unsafe { self.ctx.device.cmd_end_rendering(cmd) };
        }

        // Execute HDR bloom + filmic tonemapping (or native HDR10 PQ / scRGB output) + CAS sharpening + A/B split-screen.
        let hdr_display = match &self.target {
            Some(RenderTarget::Windowed(sc)) => sc.hdr,
            _ => HdrDisplayConfig::default(),
        };
        if let Some(pp) = &mut self.postprocess {
            pp.execute(
                &self.ctx.device,
                cmd,
                af.slot_index,
                af.hdr_scene,
                af.target_image,
                af.target_view,
                af.target_old_layout,
                af.extent,
                self.graphics,
                hdr_display,
            )?;
        }

        let frame_number = self.frame_number + 1;
        let (capture_path, capture_stats_path) =
            if let Some((png, stats)) = self.pending_capture.take() {
                (Some(png), stats)
            } else {
                let capture = CAPTURE_ENV.get_or_init(|| CaptureEnv {
                    png: std::env::var("ZHR_VK_CAPTURE_PNG")
                        .ok()
                        .filter(|s| !s.is_empty()),
                    frame: std::env::var("ZHR_VK_CAPTURE_FRAME")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(30),
                    stats: std::env::var("ZHR_VK_STATS_LOG")
                        .ok()
                        .filter(|s| !s.is_empty()),
                });
                if capture.png.is_some() && frame_number == capture.frame {
                    (capture.png.clone(), capture.stats.clone())
                } else {
                    (None, None)
                }
            };
        let do_capture = capture_path.is_some();

        let capture_staging = if do_capture {
            let byte_len = (af.extent.width as usize) * (af.extent.height as usize) * 4;
            let staging = GpuBuffer::new(
                &mut self.ctx,
                "zhr_swapchain_capture",
                byte_len as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                gpu_allocator::MemoryLocation::GpuToCpu,
            )?;
            let subresource = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1);
            let to_src = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(af.target_image)
                .subresource_range(subresource)];
            let dep = vk::DependencyInfo::default().image_memory_barriers(&to_src);
            // SAFETY: Valid barrier inside active command buffer.
            unsafe { self.ctx.device.cmd_pipeline_barrier2(cmd, &dep) };

            let copy = [vk::BufferImageCopy::default()
                .buffer_offset(0)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: af.extent.width,
                    height: af.extent.height,
                    depth: 1,
                })];
            // SAFETY: Staging buffer fits `extent.width * extent.height * 4` bytes.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    af.target_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &copy,
                );
            }
            Some((staging, byte_len))
        } else {
            None
        };

        // For windowed targets, transition swapchain image to PRESENT_SRC_KHR.
        if af.swapchain_image_index.is_some() {
            let src_layout = if capture_staging.is_some() {
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            } else {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            };
            let src_stage = if capture_staging.is_some() {
                vk::PipelineStageFlags2::TRANSFER
            } else {
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
            };
            let src_access = if capture_staging.is_some() {
                vk::AccessFlags2::TRANSFER_READ
            } else {
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
            };
            let to_present = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .dst_access_mask(vk::AccessFlags2::NONE)
                .old_layout(src_layout)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(af.target_image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_mip_level(0)
                        .level_count(1)
                        .base_array_layer(0)
                        .layer_count(1),
                )];
            let dep = vk::DependencyInfo::default().image_memory_barriers(&to_present);
            // SAFETY: Valid image transition before present.
            unsafe { self.ctx.device.cmd_pipeline_barrier2(cmd, &dep) };
        }

        // SAFETY: Rendering has ended and `cmd` is still recording.
        unsafe {
            if let Some(pool) = self.timestamp_pool {
                self.ctx.device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    pool,
                    (af.slot_index * 2 + 1) as u32,
                );
            }
            self.ctx.device.end_command_buffer(cmd)?;
            if af.scene_before_ui.is_some() {
                self.ctx.device.end_command_buffer(slot.cmd)?;
            }
        }

        let cmd_bufs = [slot.cmd, cmd];
        let cmd_count = if af.scene_before_ui.is_some() { 2 } else { 1 };
        let window = match (af.swapchain_image_index, &self.target) {
            (Some(img_idx), Some(RenderTarget::Windowed(sc))) => Some((img_idx, sc)),
            _ => None,
        };
        let wait_sems = [slot.image_available];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let signal_sems;
        let mut submit = vk::SubmitInfo::default().command_buffers(&cmd_bufs[..cmd_count]);
        if let Some((img_idx, sc)) = window {
            signal_sems = [sc.render_finished[img_idx as usize]];
            submit = submit
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .signal_semaphores(&signal_sems);
        } else {
            signal_sems = [vk::Semaphore::null()];
        }

        // Reset here so a failed acquire or recording leaves the slot fence signaled.
        let fence = slot.in_flight_fence;
        // SAFETY: `begin_frame` waited for this slot's previous submission.
        unsafe { self.ctx.device.reset_fences(&[fence])? };
        let submit_start = Instant::now();
        // SAFETY: The command buffer is recorded and the synchronization objects are valid.
        unsafe {
            self.ctx
                .device
                .queue_submit(self.ctx.graphics_queue, &[submit], fence)?;
        }
        let cpu_submit_ms = submit_start.elapsed().as_secs_f64() * 1_000.0;
        self.frames[af.slot_index].timestamp_frame = self.timestamp_pool.map(|_| frame_number);
        self.frame_cursor = (af.slot_index + 1) % self.frames.len();
        self.frame_number = frame_number;
        self.hdr_scene = af.hdr_scene;

        let is_offscreen = window.is_none();
        let cpu_present_ms = if let Some((img_idx, sc)) = window {
            let swapchains = [sc.swapchain];
            let image_indices = [img_idx];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_sems)
                .swapchains(&swapchains)
                .image_indices(&image_indices);
            let present_start = Instant::now();
            // SAFETY: The submission transitions the image to PRESENT_SRC_KHR before signaling.
            let result = unsafe {
                sc.swapchain_loader
                    .queue_present(self.ctx.graphics_queue, &present_info)
            };
            let elapsed_ms = present_start.elapsed().as_secs_f64() * 1_000.0;
            match result {
                Ok(_) | Err(vk::Result::SUBOPTIMAL_KHR) => {}
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    log::info!("Swapchain out of date on present; caller should resize");
                }
                Err(e) => return Err(e.into()),
            }
            elapsed_ms
        } else {
            -1.0
        };
        if let Some(RenderTarget::Headless(t)) = &mut self.target {
            t.color_layout = if do_capture {
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            } else {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            };
        }

        if do_capture {
            // SAFETY: The frame fence covers the copy into the PNG staging buffer.
            unsafe { self.ctx.device.wait_for_fences(&[fence], true, u64::MAX)? };
            self.collect_gpu_timestamps(af.slot_index);
        }

        let (vram_used_bytes, vram_budget_bytes) = self.ctx.device_local_memory_usage_and_budget();
        self.last_frame_telemetry = Some(VkFrameTelemetry {
            frame_index: self.frame_number,
            width: af.extent.width,
            height: af.extent.height,
            draw_calls: self.stats.draw_calls,
            triangles: self.stats.triangles,
            pipeline_binds: self.stats.pipeline_binds,
            texture_binds: self.stats.texture_binds,
            live_textures: self.live_texture_count as u32,
            remastered_textures: self.remastered_texture_count as u32,
            msaa_samples: af.msaa_samples_used,
            smaa_enabled: u32::from(af.smaa_applied),
            graphics_mode: self.graphics.mode as u32,
            pbr_lighting: u32::from(self.graphics.pbr_lighting),
            post_fx: u32::from(self.graphics.post_fx),
            remaster_textures: u32::from(self.graphics.remaster_textures),
            mesh_smoothing: 0,
            is_offscreen: u32::from(is_offscreen),
            cpu_begin_ms: af.cpu_begin_ms,
            cpu_submit_ms,
            cpu_present_ms,
            gpu_frame_ms: self.last_gpu_frame_ms,
            vram_used_bytes,
            vram_budget_bytes,
        });

        if let (Some(path), Some((staging, byte_len))) = (capture_path, capture_staging) {
            let mut pixels = staging.mapped_slice()?[..byte_len].to_vec();
            let swap_rb = af.color_format == vk::Format::B8G8R8A8_UNORM
                || af.color_format == vk::Format::B8G8R8A8_SRGB;
            for px in pixels.chunks_exact_mut(4) {
                if swap_rb {
                    px.swap(0, 2);
                }
                px[3] = 255;
            }
            let _ = write_rgba8_png(Path::new(&path), af.extent.width, af.extent.height, &pixels);
            staging.destroy(&mut self.ctx);
            if let Some(stats_path) = capture_stats_path
                && !stats_path.is_empty()
            {
                let report = format!(
                    "device={}\nresolution={}x{}\nframe={}\ndraw_calls={}\ntriangles={}\npipeline_binds={}\ntexture_binds={}\nlive_textures={}\nremastered_textures={}\nvalidation_active={}\nvalidation_errors={}\n",
                    self.ctx.device_info.name,
                    af.extent.width,
                    af.extent.height,
                    self.frame_number,
                    self.stats.draw_calls,
                    self.stats.triangles,
                    self.stats.pipeline_binds,
                    self.stats.texture_binds,
                    self.live_texture_count,
                    self.remastered_texture_count,
                    self.ctx.validation_active,
                    self.ctx.validation_error_count(),
                );
                let _ = std::fs::write(stats_path, report);
            }
        }

        Ok(())
    }

    /// Uses a fixed shader clock while the override is set.
    pub fn set_shader_time_override(&mut self, seconds: Option<f32>) {
        self.shader_time_override_sec = seconds;
        if let Some(frame) = &mut self.active_frame {
            frame.frame_time_sec = seconds.or(self.frozen_time_sec).unwrap_or_else(|| {
                (self.start_time.elapsed().as_secs_f32() - self.paused_accum_sec).max(0.0)
            });
            self.uniform_dirty = true;
        }
    }

    fn frame_animation(&mut self, now: Instant) -> (f32, [f32; 4]) {
        let time = self
            .shader_time_override_sec
            .or(self.frozen_time_sec)
            .unwrap_or_else(|| {
                (now.saturating_duration_since(self.start_time).as_secs_f32()
                    - self.paused_accum_sec)
                    .max(0.0)
            });
        if let Some((pos, strength, start)) = self.wind_blast {
            let age = if self.frozen_time_sec.is_some() {
                0.0
            } else {
                now.saturating_duration_since(start).as_secs_f32()
            };
            let decayed = strength * (-age * 2.4).exp();
            if decayed > 0.015 {
                return (time, [pos[0], pos[1], pos[2], decayed]);
            }
            self.wind_blast = None;
        }
        (time, [0.0; 4])
    }

    /// Freezes or unfreezes the shader animation clock (cloth waves, water ripples, caustics,
    /// volumetric fire/smoke drift) cleanly without time-jumping on resume.
    pub fn set_freeze_time(&mut self, frozen: bool) {
        if frozen == self.frozen_time_sec.is_some() {
            return;
        }
        let now = Instant::now();
        if frozen {
            let sim_t = (now.saturating_duration_since(self.start_time).as_secs_f32()
                - self.paused_accum_sec)
                .max(0.0);
            self.frozen_time_sec = Some(sim_t);
            self.paused_at = Some(now);
        } else {
            if let Some(p_at) = self.paused_at.take() {
                let pause_dur = now.saturating_duration_since(p_at);
                self.paused_accum_sec += pause_dur.as_secs_f32();
                if let Some((pos, str0, t0)) = self.wind_blast {
                    self.wind_blast = Some((pos, str0, t0 + pause_dur));
                }
            }
            self.frozen_time_sec = None;
        }
        if self.active_frame.is_some() {
            let (frame_time_sec, frame_wind_blast) = self.frame_animation(now);
            let frame = self.active_frame.as_mut().expect("active frame");
            frame.frame_time_sec = frame_time_sec;
            frame.frame_wind_blast = frame_wind_blast;
            self.uniform_dirty = true;
        }
    }

    /// Toggles Vulkan `VK_POLYGON_MODE_LINE` wireframe rendering on opaque 3D lit meshes
    /// (for inspecting Smart Adaptive Tessellation triangle density side-by-side).
    pub fn set_wireframe(&mut self, enabled: bool) {
        self.pipeline_dirty |= self.wireframe != enabled;
        self.wireframe = enabled;
    }

    /// Schedules a one-shot PNG (+ optional stats file) capture on the very next `end_frame()`.
    pub fn request_capture(&mut self, png_path: String, stats_path: Option<String>) {
        self.pending_capture = Some((png_path, stats_path));
    }

    /// Reads back the last rendered headless frame as tightly-packed RGBA8 bytes (`width * height * 4`).
    pub fn readback_rgba8(&mut self) -> Result<Vec<u8>> {
        if self.active_frame.is_some() {
            return Err(VkError::State("call end_frame before readback_rgba8"));
        }
        let RenderTarget::Headless(offscreen) = self.target.as_mut().expect("render target alive")
        else {
            return Err(VkError::State(
                "readback_rgba8 is currently implemented for headless render targets",
            ));
        };
        let pixels = offscreen.readback_rgba8(&mut self.ctx)?;
        // Readback waited for the graphics queue, including the most recent frame.
        let latest_slot = (self.frame_cursor + self.frames.len() - 1) % self.frames.len();
        self.collect_gpu_timestamps(latest_slot);
        if let Some(stats) = &mut self.last_frame_telemetry {
            stats.gpu_frame_ms = self.last_gpu_frame_ms;
        }
        Ok(pixels)
    }

    /// Saves the last rendered headless frame directly to a PNG file.
    pub fn save_screenshot_png(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let (w, h) = self.resolution();
        let rgba = self.readback_rgba8()?;
        write_rgba8_png(path.as_ref(), w, h, &rgba)
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        self.remaster_worker = None;
        // SAFETY: Wait for GPU idle, then destroy all owned Vulkan objects before `ctx` drops.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            if let Some(pool) = self.timestamp_pool.take() {
                self.ctx.device.destroy_query_pool(pool, None);
            }
        }
        for b in self.buffers.drain(..).flatten() {
            b.destroy(&mut self.ctx);
        }
        for texture in self.textures.drain(..).flatten() {
            texture.original.destroy(&mut self.ctx);
            if let Some(remastered) = texture.remastered {
                remastered.destroy(&mut self.ctx);
            }
        }
        for frame in self.frames.drain(..) {
            for tex in frame.retired_textures {
                tex.destroy(&mut self.ctx);
            }
            for buf in frame.retired_buffers {
                buf.destroy(&mut self.ctx);
            }
            frame.uniform_ring.destroy(&mut self.ctx);
            frame.dynamic_vb.destroy(&mut self.ctx);
            frame.dynamic_ib.destroy(&mut self.ctx);
            unsafe {
                self.ctx.device.destroy_fence(frame.in_flight_fence, None);
                self.ctx
                    .device
                    .destroy_semaphore(frame.image_available, None);
            }
        }
        if let Some(pp) = self.postprocess.take() {
            pp.destroy(&mut self.ctx);
        }
        self.pipelines.destroy_all(&self.ctx.device);
        self.samplers.destroy_all(&self.ctx.device);
        unsafe {
            self.ctx
                .device
                .destroy_descriptor_pool(self.uniform_pool, None);
            self.ctx
                .device
                .destroy_descriptor_pool(self.texture_pool, None);
        }

        if let Some(target) = self.target.take() {
            match target {
                RenderTarget::Headless(off) => off.destroy(&mut self.ctx),
                RenderTarget::Windowed(sc) => sc.destroy(&mut self.ctx),
            }
        }
    }
}

/// Returns true when an RGBA8 texture is a pure white alpha mask (e.g. `Render2DSentenceClass`
/// GDI font glyph atlases), which must stay at native pixel-accurate resolution instead of being
/// passed through the 2x edge-directed texture upscaler.
fn is_font_alpha_mask(rgba8: &[u8]) -> bool {
    let mut has_transparent = false;
    let mut has_visible = false;
    for px in rgba8.chunks_exact(4) {
        if px[3] == 0 {
            has_transparent = true;
        } else {
            has_visible = true;
            if px[0] < 248 || px[1] < 248 || px[2] < 248 {
                return false;
            }
        }
    }
    has_transparent && has_visible
}

fn write_sampled_texture_set(
    device: &ash::Device,
    set: vk::DescriptorSet,
    view: vk::ImageView,
    sampler: vk::Sampler,
) {
    let img_info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let samp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&img_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&samp_info),
    ];
    // SAFETY: `set`, `view`, and `sampler` belong to `device`.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn reset_and_begin(device: &ash::Device, cmd: vk::CommandBuffer) -> Result<()> {
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: Both commands in the frame slot were retired by its fence.
    unsafe {
        device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
        device.begin_command_buffer(cmd, &begin)?;
    }
    Ok(())
}

fn sync_rendering_attachments(device: &ash::Device, cmd: vk::CommandBuffer) {
    let stages = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
        | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    // Attachment resolves, including depth/stencil resolves, run in COLOR_ATTACHMENT_OUTPUT.
    let writes =
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    let reads =
        vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(stages)
        .src_access_mask(writes)
        .dst_stage_mask(stages)
        .dst_access_mask(reads | writes)];
    let dep = vk::DependencyInfo::default().memory_barriers(&barrier);
    // SAFETY: Recorded outside dynamic rendering on the shared graphics queue.
    unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
}

fn apply_viewport_and_scissor(device: &ash::Device, cmd: vk::CommandBuffer, vp: Viewport) {
    // Negative height flips Vulkan NDC Y to match DirectX / WW3D2 Y-up clip coordinates
    // while keeping clockwise front-face winding identical to D3D8.
    let vk_vp = [vk::Viewport {
        x: vp.x as f32,
        y: (vp.y + vp.height) as f32,
        width: vp.width.max(1) as f32,
        height: -(vp.height.max(1) as f32),
        min_depth: vp.min_z,
        max_depth: vp.max_z,
    }];
    let vk_scissor = [vk::Rect2D {
        offset: vk::Offset2D {
            x: vp.x as i32,
            y: vp.y as i32,
        },
        extent: vk::Extent2D {
            width: vp.width.max(1),
            height: vp.height.max(1),
        },
    }];
    // SAFETY: Dynamic viewport and scissor states are enabled on all pipelines.
    unsafe {
        device.cmd_set_viewport(cmd, 0, &vk_vp);
        device.cmd_set_scissor(cmd, 0, &vk_scissor);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{look_at_lh, perspective_lh};

    #[test]
    fn identical_draw_uniforms_reuse_the_upload_until_a_transform_changes() {
        let mut renderer = VulkanRenderer::new_headless(RendererConfig {
            width: 32,
            height: 32,
            enable_validation: true,
            ..Default::default()
        })
        .unwrap();
        renderer.set_graphics_settings(GraphicsSettings::classic());
        renderer.set_shader(ShaderKey::UI_2D);
        let proj = crate::types::ortho_2d(32.0, 32.0);
        let view = Mat4::from_translation(Vec3::X);
        let world = Mat4::from_scale(Vec3::new(2.0, 3.0, 1.0));
        renderer.set_projection(proj);
        renderer.set_view(view);
        renderer.set_world(world);
        let vertices = [
            VertexWw3d::colored([0.0, 0.0, 0.0], [1.0; 4]),
            VertexWw3d::colored([8.0, 0.0, 0.0], [1.0; 4]),
            VertexWw3d::colored([0.0, 8.0, 0.0], [1.0; 4]),
        ];
        let indices = [0, 1, 2];
        renderer.begin_frame().unwrap();
        renderer.draw_dynamic(&vertices, &indices).unwrap();
        let slot = renderer.active_frame.as_ref().unwrap().slot_index;
        let offset = renderer.frames[slot].uniform_ring.offset;
        assert!(!renderer.uniform_dirty && !renderer.pipeline_dirty);
        assert_eq!(
            renderer.uniforms.mvp,
            (proj * view * world).to_cols_array_2d()
        );

        renderer.set_world(world);
        renderer.set_view(view);
        renderer.set_projection(proj);
        renderer.set_shader(ShaderKey::UI_2D);
        renderer.set_lighting_enabled(false);
        renderer.set_fog(FogState::default());
        renderer.set_stencil(StencilState {
            reference: 1,
            ..StencilState::default()
        });
        assert!(!renderer.uniform_dirty && !renderer.pipeline_dirty);
        renderer.draw_dynamic(&vertices, &indices).unwrap();
        assert_eq!(renderer.frames[slot].uniform_ring.offset, offset);
        assert_eq!(renderer.stats.pipeline_binds, 1);

        renderer.set_view_identity();
        assert!(renderer.uniform_dirty);
        renderer.draw_dynamic(&vertices, &indices).unwrap();
        assert_eq!(renderer.uniforms.mvp, (proj * world).to_cols_array_2d());
        assert!(renderer.frames[slot].uniform_ring.offset > offset);
        let offset = renderer.frames[slot].uniform_ring.offset;

        renderer.set_shader_time_override(Some(4.0));
        assert!(renderer.uniform_dirty);
        renderer.draw_dynamic(&vertices, &indices).unwrap();
        let frame = renderer.active_frame.as_ref().unwrap();
        assert_eq!(frame.last_uniform.as_ref().unwrap().0.water_params[0], 4.0);
        assert!(renderer.frames[slot].uniform_ring.offset > offset);
        assert_eq!(renderer.stats.pipeline_binds, 1);

        renderer.set_shader(ShaderKey::OPAQUE_3D);
        assert!(renderer.uniform_dirty && renderer.pipeline_dirty);
        renderer.draw_dynamic(&vertices, &indices).unwrap();
        assert!(!renderer.uniform_dirty && !renderer.pipeline_dirty);
        assert_eq!(renderer.stats.pipeline_binds, 2);
        renderer.end_frame().unwrap();
        renderer.readback_rgba8().unwrap();
        assert_eq!(renderer.validation_error_count(), 0);
    }

    #[test]
    fn headless_benchmark_reports_each_frame_and_fixes_water_time() {
        let mut renderer = VulkanRenderer::new_headless(RendererConfig {
            width: 96,
            height: 96,
            enable_validation: true,
            ..Default::default()
        })
        .unwrap();
        let has_timestamps =
            renderer.ctx.timestamp_valid_bits > 0 && renderer.ctx.timestamp_period_ns > 0.0;
        renderer.set_graphics_settings(GraphicsSettings::remastered());
        let texture = renderer
            .create_texture_2d(
                8,
                8,
                TextureFormat::Rgba8Unorm,
                &[24, 68, 112, 220].repeat(64),
                SamplerDesc::default(),
            )
            .unwrap();
        let vertices = [
            VertexWw3d::new([-40.0, -40.0, 0.0], [0.0, 0.0, 1.0], [1.0; 4], [0.0, 0.0]),
            VertexWw3d::new([40.0, -40.0, 0.0], [0.0, 0.0, 1.0], [1.0; 4], [4.0, 0.0]),
            VertexWw3d::new([40.0, 40.0, 0.0], [0.0, 0.0, 1.0], [1.0; 4], [4.0, 4.0]),
            VertexWw3d::new([-40.0, 40.0, 0.0], [0.0, 0.0, 1.0], [1.0; 4], [0.0, 4.0]),
        ];
        renderer.set_view(look_at_lh(Vec3::new(0.0, -45.0, 22.0), Vec3::ZERO, Vec3::Z));
        renderer.set_projection(perspective_lh(50.0f32.to_radians(), 1.0, 1.0, 200.0));
        renderer.set_shader(ShaderKey::ALPHA_BLEND);
        renderer.set_texture(Some(texture));
        renderer.set_material_hint(1);

        let mut render = |frame_index, seconds| {
            renderer.set_shader_time_override(seconds);
            renderer.begin_frame().unwrap();
            renderer
                .clear(ClearState {
                    clear_color: true,
                    clear_depth_stencil: true,
                    color: [0.04, 0.08, 0.14, 1.0],
                    ..Default::default()
                })
                .unwrap();
            renderer
                .draw_dynamic(&vertices, &[0, 1, 2, 0, 2, 3])
                .unwrap();
            renderer.end_frame().unwrap();
            let stats = renderer.last_frame_telemetry().unwrap();
            assert_eq!(stats.frame_index, frame_index);
            assert_eq!((stats.draw_calls, stats.triangles), (1, 2));
            assert_eq!(stats.cpu_present_ms, -1.0);
            let pixels = renderer.readback_rgba8().unwrap();
            let stats = renderer.last_frame_telemetry().unwrap();
            if has_timestamps {
                assert!(stats.gpu_frame_ms.is_finite() && stats.gpu_frame_ms >= 0.0);
            } else {
                assert_eq!(stats.gpu_frame_ms, -1.0);
            }
            pixels
        };
        let fixed = render(1, Some(1.25));
        assert!(
            fixed == render(2, Some(1.25)),
            "fixed time changed water pixels"
        );
        let changed = render(3, Some(18.5));
        assert!(
            fixed != changed,
            "changing shader time did not move the water"
        );
        assert!(
            render(4, None) != changed,
            "clearing the override left shader time fixed"
        );
        assert_eq!(renderer.validation_error_count(), 0);
    }

    #[test]
    fn headless_retires_timestamps_on_slot_reuse_or_capture() {
        let mut renderer = VulkanRenderer::new_headless(RendererConfig {
            width: 64,
            height: 64,
            enable_validation: true,
            ..Default::default()
        })
        .unwrap();
        renderer.set_graphics_settings(GraphicsSettings::classic());
        renderer.set_projection(crate::types::ortho_2d(64.0, 64.0));
        renderer.set_shader(ShaderKey::UI_2D);
        let has_timestamps = renderer.timestamp_pool.is_some();
        let capture = std::env::temp_dir().join(format!("zhr-wave1-{}.png", std::process::id()));
        for (i, completed_frame) in [0, 0, 1, 4, 4].into_iter().enumerate() {
            renderer.begin_frame().unwrap();
            assert_eq!(renderer.active_frame.as_ref().unwrap().slot_index, i % 2);
            renderer
                .clear(ClearState {
                    clear_color: true,
                    clear_depth_stencil: true,
                    color: [0.0, 0.0, 0.0, 1.0],
                    ..Default::default()
                })
                .unwrap();
            let color = [0.0, 0.1 * (i + 1) as f32, 0.0, 1.0];
            let vertices = [
                VertexWw3d::colored([0.0, 0.0, 0.0], color),
                VertexWw3d::colored([64.0, 0.0, 0.0], color),
                VertexWw3d::colored([64.0, 64.0, 0.0], color),
                VertexWw3d::colored([0.0, 64.0, 0.0], color),
            ];
            renderer
                .draw_dynamic(&vertices, &[0, 1, 2, 0, 2, 3])
                .unwrap();
            if i == 3 {
                renderer.request_capture(capture.to_string_lossy().into_owned(), None);
            }
            renderer.end_frame().unwrap();
            let stats = renderer.last_frame_telemetry().unwrap();
            assert_eq!(stats.frame_index, (i + 1) as u64);
            if has_timestamps && completed_frame > 0 {
                assert_eq!(renderer.last_gpu_frame_index, completed_frame);
                assert!(stats.gpu_frame_ms >= 0.0);
            } else {
                assert_eq!(stats.gpu_frame_ms, -1.0);
            }
        }
        let png = std::fs::read(&capture).unwrap();
        std::fs::remove_file(&capture).unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(png))
            .read_info()
            .unwrap();
        let mut captured = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut captured).unwrap();
        assert!((i32::from(captured[1]) - 102).abs() <= 2);
        let pixels = renderer.readback_rgba8().unwrap();
        assert!((i32::from(pixels[1]) - 128).abs() <= 2);
        assert_eq!(renderer.validation_error_count(), 0);
    }

    #[test]
    fn glass_after_hud_uses_the_same_scene_as_glass_before_hud() {
        const SIZE: u32 = 96;
        const INDICES: &[u16] = &[0, 1, 2, 0, 2, 3];
        let mut renderer = VulkanRenderer::new_headless(RendererConfig {
            width: SIZE,
            height: SIZE,
            enable_validation: true,
            ..Default::default()
        })
        .unwrap();
        renderer.set_graphics_settings(GraphicsSettings::remastered());
        renderer.set_shader_time_override(Some(0.0));
        let quad = |x0, y0, x1, y1, z, color| {
            [
                VertexWw3d::colored([x0, y0, z], color),
                VertexWw3d::colored([x1, y0, z], color),
                VertexWw3d::colored([x1, y1, z], color),
                VertexWw3d::colored([x0, y1, z], color),
            ]
        };
        let world = quad(-0.8, -0.8, 0.8, 0.8, 2.0, [0.17, 0.32, 0.58, 1.0]);
        let hud = quad(0.0, 0.0, 48.0, 96.0, 0.0, [0.95, 0.05, 0.5, 1.0]);
        let glass = quad(48.0, 0.0, 96.0, 96.0, 0.0, [0.03, 0.03, 0.03, 0.6]);
        let mut draw = |hud_first: bool, glass_enabled: bool| {
            renderer.begin_frame().unwrap();
            renderer
                .clear(ClearState {
                    clear_color: true,
                    clear_depth_stencil: true,
                    color: [0.02, 0.04, 0.08, 1.0],
                    ..Default::default()
                })
                .unwrap();
            renderer.set_projection(perspective_lh(0.9, 1.0, 0.1, 100.0));
            renderer.set_shader(ShaderKey::OPAQUE_3D_UNTEXTURED);
            renderer.draw_dynamic(&world, INDICES).unwrap();
            renderer.set_projection(crate::types::ortho_2d(SIZE as f32, SIZE as f32));
            renderer.set_shader(ShaderKey::UI_2D);
            if hud_first {
                renderer.draw_dynamic(&hud, INDICES).unwrap();
                let frame = renderer.active_frame.as_ref().unwrap();
                assert!(!frame.backdrop_captured && !frame.water_depth_captured);
                assert_eq!(frame.smaa_applied, renderer.ctx.smaa_enabled);
            }
            if glass_enabled {
                renderer.set_material_hint(2);
                renderer.draw_dynamic(&glass, INDICES).unwrap();
                renderer.set_material_hint(0);
                assert!(renderer.active_frame.as_ref().unwrap().backdrop_captured);
            }
            if !hud_first {
                renderer.draw_dynamic(&hud, INDICES).unwrap();
            }
            renderer.end_frame().unwrap();
            renderer.readback_rgba8().unwrap()
        };
        let glass_first = draw(false, true);
        let glass_late = draw(true, true);
        let no_glass = draw(true, false);
        assert!(
            glass_first == glass_late,
            "HUD pixels leaked into the backdrop"
        );
        assert!(
            no_glass != glass_late,
            "the frosted panel did not affect the image"
        );
        renderer.begin_frame().unwrap();
        renderer.end_frame().unwrap();
        let retained = renderer.readback_rgba8().unwrap();
        assert!(retained == no_glass, "the previous HDR scene was lost");
        assert_eq!(renderer.validation_error_count(), 0);
    }
}
