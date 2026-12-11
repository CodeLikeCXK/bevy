//! 离线 Virtual Lightmap 的 headless `wgpu` Compute Shader GPU 加速后端
//!
//! 仅将计算密集的 Pass 1（直接光 + 太阳软阴影）与 Pass 2（多跳间接反弹路径追踪）卸载到 GPU Compute，
//! BVH 构建、表面体素化、3×3 法线感知平滑、10×10 硬件边框打包与 LZ4 压缩保持在 CPU 端执行，
//! 保证与 CPU 后端输出格式 100% 一致；若环境无硬件 GPU 或超出显存/Buffer 限制，则优雅返回 `Err` 自动回退到 CPU 后端。

use std::num::NonZeroU64;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};

use crate::ktx2_writer::pack_rgb9e5;
use crate::vlm_baker::{
    BLUE_NOISE_SIZE, BakedLocalLight, BakedSunLight, QBVH_EMPTY, QbvhNode, ShadowTileRaster,
    SkySampler, TileCoord, TileData, VlmBakeConfig, VlmBvh, blue_noise_table,
    compute_firefly_max_lum, dither_unorm8_with_blue_noise, f32_to_f16_bits,
    shadow_texel_surface_pos_and_normal, texel_blue_noise_coords, texel_surface_pos_and_normal,
};

const WORKGROUP_SIZE: u32 = 64;
const DIRECT_CHUNK_TEXELS: u32 = 32_768;
const SHADOW_CHUNK_TEXELS: u32 = 65_536;
const PROBE_CHUNK_JOBS: u32 = 8_192;
const MAX_PROBE_SLICE_JOBS: usize = 65_536;
const BOUNCE_CHUNK_TEXELS: u32 = 16_384;
/// DX12 单 Storage Buffer (`ByteAddressBuffer`) 真实硬件描述符上限:
/// `D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP = 27` -> 2^27 × 4B (`R32_TYPELESS`) = 512 MB
const DX12_SAFE_MAX_STORAGE_BUFFER_BYTES: u64 = 512 * 1024 * 1024;
/// 单个热三角形 Storage Buffer 容量上限 (8,388,608 tris × 48B = 384 MB < 512 MB)，4 缓冲合计支持 ~33.55M 面
const TRIS_PER_BUFFER: usize = 8_388_608;
/// 单 `tris_cold` 缓冲 (16B/tri) 需 <= 512 MB (33,554,432 tris)，预留 4096 余量
const MAX_GPU_TRIS: usize = TRIS_PER_BUFFER * 4 - 4096;
/// 单次常驻显存的有效纹素窗口上限 (786,432 纹素 × 112B = 84 MB)
const MAX_ACTIVE_SLICE_TEXELS: usize = 786_432;
/// 独立阴影 Pass 单次滑窗纹素上限 (104.8 万纹素 × 32B = 32 MB)
const MAX_SHADOW_SLICE_TEXELS: usize = 1_048_576;
const DYNAMIC_PARAMS_SLOTS: usize = 256;
const TARGET_SUBMIT_MS: f64 = 10.0;
const TRI_FLAG_EMISSIVE: u32 = 1 << 16;
const TRI_FLAG_DOUBLE_SIDED: u32 = 1 << 17;
const TRI_FLAG_HAS_ALPHA_MASK: u32 = 1 << 18;

#[inline]
fn pack_level_and_bn(level: u32, bn_x: u32, bn_y: u32) -> u32 {
    (bn_x & 63) | ((bn_y & 63) << 6) | (level << 12)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBakeParams {
    active_offset: u32,
    active_count: u32,
    sample_start: u32,
    sample_batch_count: u32,

    total_samples: u32,
    bounce_salt: u32,
    sun_shadow_rays: u32,
    local_light_count: u32,

    table_mask: u32,
    search_count: u32,
    level_count: u32,
    sky_width: u32,

    sky_height: u32,
    node_count: u32,
    local_light_clearance: f32,
    local_light_radius: f32,

    sun_dir_and_cos_cone: [f32; 4],
    sun_color_and_illuminance: [f32; 4],

    base_texel_size: f32,
    gi_scale: f32,
    sky_yaw_rad: f32,
    sky_scale: f32,

    has_alpha_masks: u32,
    firefly_max_lum: f32,
    has_translucent: u32,
    tri_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTriHot {
    p0: [f32; 3],
    flags_and_pass: u32,
    e1: [f32; 3],
    geom_n_oct: u32,
    e2: [f32; 3],
    albedo_rgba8: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTriCold {
    n0_oct: u32,
    n1_oct: u32,
    n2_oct: u32,
    emissive_rgb9e5: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLocalLight {
    pos_and_range: [f32; 4],
    forward_and_inv_range_sq: [f32; 4],
    color_and_candela: [f32; 4],
    spot_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuActiveTexel {
    pos: [f32; 3],
    tile_texel_idx: u32,
    normal: [f32; 3],
    level_and_bn: u32,
    sun_direct_and_vis: [f32; 4],
    local_direct_and_pad: [f32; 4],
    indirect_and_pad: [f32; 4],
    local_grad_and_pad: [f32; 4],
    indirect_grad_and_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuShadowTexel {
    pos: [f32; 3],
    vis_out: f32,
    normal: [f32; 3],
    level_and_bn: u32,
}

const _: () = assert!(std::mem::size_of::<GpuBakeParams>() == 128);
const _: () = assert!(std::mem::size_of::<QbvhNode>() == 112);
const _: () = assert!(std::mem::size_of::<GpuTriHot>() == 48);
const _: () = assert!(std::mem::size_of::<GpuTriCold>() == 16);
const _: () = assert!(std::mem::size_of::<GpuLocalLight>() == 64);
const _: () = assert!(std::mem::size_of::<GpuActiveTexel>() == 112);
const _: () = assert!(std::mem::size_of::<GpuShadowTexel>() == 32);

#[inline]
fn spread_bits_10(mut x: u32) -> u32 {
    x &= 0x3FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[inline]
fn morton_tile_coords(c: TileCoord, min_u: i32, min_v: i32, min_w: i32) -> u32 {
    let ux = (c.tile_u - min_u).clamp(0, 1023) as u32;
    let uy = (c.tile_v - min_v).clamp(0, 1023) as u32;
    let uz = (c.w_slice - min_w).clamp(0, 1023) as u32;
    (spread_bits_10(ux) << 2) | (spread_bits_10(uy) << 1) | spread_bits_10(uz)
}

fn tile_coord_mins(coords: impl Iterator<Item = TileCoord>) -> (i32, i32, i32) {
    let mut min_u = i32::MAX;
    let mut min_v = i32::MAX;
    let mut min_w = i32::MAX;
    for c in coords {
        min_u = min_u.min(c.tile_u);
        min_v = min_v.min(c.tile_v);
        min_w = min_w.min(c.w_slice);
    }
    if min_u == i32::MAX {
        (0, 0, 0)
    } else {
        (min_u, min_v, min_w)
    }
}

struct GpuPacer {
    dispatches_per_submit: usize,
    accum_busy_ms: f64,
    duty_cycle: f32,
}

impl GpuPacer {
    fn new(initial_dispatches: usize, duty_cycle: f32) -> Self {
        Self {
            dispatches_per_submit: initial_dispatches.clamp(1, 64),
            accum_busy_ms: 0.0,
            duty_cycle: duty_cycle.clamp(0.30, 1.0),
        }
    }

    fn record_and_yield(&mut self, elapsed_ms: f64, submitted_count: usize, was_full_batch: bool) {
        if elapsed_ms < TARGET_SUBMIT_MS * 0.55 && was_full_batch && submitted_count == self.dispatches_per_submit {
            self.dispatches_per_submit = (self.dispatches_per_submit * 2).min(64);
        } else if elapsed_ms > TARGET_SUBMIT_MS * 1.5 {
            self.dispatches_per_submit = (self.dispatches_per_submit / 2).max(1);
        }
        self.accum_busy_ms += elapsed_ms;
        if self.duty_cycle < 0.995 && self.accum_busy_ms >= 11.0 {
            let idle_ratio = ((1.0 - self.duty_cycle) / self.duty_cycle.max(0.25)) as f64;
            let sleep_ms = (self.accum_busy_ms * idle_ratio).clamp(1.0, 3.0);
            std::thread::sleep(Duration::from_micros((sleep_ms * 1000.0) as u64));
            self.accum_busy_ms = 0.0;
        }
    }
}

#[inline]
fn pack_oct_normal(n_arr: [f32; 3]) -> u32 {
    let n = Vec3::from_array(n_arr).normalize_or(Vec3::Y);
    let sum = n.x.abs() + n.y.abs() + n.z.abs();
    let mut oct = if sum > 1e-8 {
        Vec2::new(n.x / sum, n.y / sum)
    } else {
        Vec2::ZERO
    };
    if n.z < 0.0 {
        let ox = (1.0 - oct.y.abs()) * if oct.x >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - oct.x.abs()) * if oct.y >= 0.0 { 1.0 } else { -1.0 };
        oct = Vec2::new(ox, oy);
    }
    let ix = (oct.x.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    let iy = (oct.y.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    ix | (iy << 16)
}

#[inline]
fn pack_unorm8x4(r: f32, g: f32, b: f32, a: f32) -> u32 {
    let c = |v: f32| -> u32 { (v.clamp(0.0, 1.0) * 255.0).round() as u32 };
    c(r) | (c(g) << 8) | (c(b) << 16) | (c(a) << 24)
}

fn check_buffer_limits(
    label: &str,
    size: u64,
    is_storage: bool,
    limits: &wgpu::Limits,
) -> Result<(), String> {
    if size > limits.max_buffer_size {
        return Err(format!(
            "Buffer `{label}` 大小 ({:.1} MB) 超出 GPU max_buffer_size ({:.1} MB)",
            size as f64 / (1024.0 * 1024.0),
            limits.max_buffer_size as f64 / (1024.0 * 1024.0)
        ));
    }
    let safe_max_storage =
        (limits.max_storage_buffer_binding_size as u64).min(DX12_SAFE_MAX_STORAGE_BUFFER_BYTES);
    if is_storage && size > safe_max_storage {
        return Err(format!(
            "Storage Buffer `{label}` 大小 ({:.1} MB) 超出硬件安全上限 ({:.1} MB)",
            size as f64 / (1024.0 * 1024.0),
            safe_max_storage as f64 / (1024.0 * 1024.0)
        ));
    }
    Ok(())
}

fn create_buffer_with_bytes(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
    is_storage: bool,
    limits: &wgpu::Limits,
) -> Result<wgpu::Buffer, String> {
    let size = bytes.len() as u64;
    check_buffer_limits(label, size, is_storage, limits)?;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .map_err(|e| format!("映射初始 Buffer `{label}` 失败: {e}"))?
        .copy_from_slice(bytes);
    buf.unmap();
    Ok(buf)
}

fn create_zeroed_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
    is_storage: bool,
    limits: &wgpu::Limits,
) -> Result<wgpu::Buffer, String> {
    check_buffer_limits(label, size, is_storage, limits)?;
    Ok(device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    }))
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_2d_unfilterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn pop_error_scopes(
    validation_scope: wgpu::ErrorScopeGuard,
    oom_scope: wgpu::ErrorScopeGuard,
    stage: &str,
) -> Result<(), String> {
    if let Some(err) = bevy_tasks::block_on(oom_scope.pop()) {
        let _ = bevy_tasks::block_on(validation_scope.pop());
        return Err(format!("GPU 显存不足 ({stage}): {err}"));
    }
    if let Some(err) = bevy_tasks::block_on(validation_scope.pop()) {
        return Err(format!("GPU 验证错误 ({stage}): {err}"));
    }
    Ok(())
}

fn readback_gpu_slice<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src_buf: &wgpu::Buffer,
    readback_buf: &wgpu::Buffer,
    dst: &mut [T],
) -> Result<(), String> {
    if dst.is_empty() {
        return Ok(());
    }
    let byte_len = std::mem::size_of_val(dst) as u64;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("vlm_readback_enc"),
    });
    encoder.copy_buffer_to_buffer(src_buf, 0, readback_buf, 0, byte_len);
    queue.submit(Some(encoder.finish()));

    let buf_slice = readback_buf.slice(0..byte_len);
    let (tx, rx) = mpsc::channel();
    buf_slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("GPU 回读等待失败: {e:?}"))?;
    rx.recv()
        .map_err(|e| format!("GPU 回读通道关闭: {e}"))?
        .map_err(|e| format!("GPU 回读映射失败: {e}"))?;
    {
        let mapped = buf_slice
            .get_mapped_range()
            .map_err(|e| format!("获取 GPU 回读视图失败: {e}"))?;
        let results: &[T] = bytemuck::cast_slice(&mapped);
        dst.copy_from_slice(results);
    }
    readback_buf.unmap();
    Ok(())
}

/// 可复用的 headless `wgpu` VLM 烘焙上下文：只上传一次 BVH 与冷/热分离三角形，
/// 先执行 GI Pass 1+2 并释放 GI 显存，再执行独立流式太阳阴影 Pass。
pub(crate) struct VlmGpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: wgpu::Limits,
    params_stride: usize,
    duty_cycle: f32,
    node_count: u32,
    tri_count: u32,
    has_alpha_masks: bool,
    has_translucent: bool,
    scene_gpu_bytes: usize,
    params_buf: wgpu::Buffer,
    bvh_buf: wgpu::Buffer,
    tris_0_buf: wgpu::Buffer,
    tris_1_buf: wgpu::Buffer,
    tris_2_buf: wgpu::Buffer,
    tris_3_buf: wgpu::Buffer,
    tris_cold_buf: wgpu::Buffer,
    alpha_data_buf: wgpu::Buffer,
    blue_noise_view: wgpu::TextureView,
    direct_bgl: wgpu::BindGroupLayout,
    direct_pipeline: wgpu::ComputePipeline,
    bounce_bgl: wgpu::BindGroupLayout,
    bounce_pipeline: wgpu::ComputePipeline,
    shadow_bgl: wgpu::BindGroupLayout,
    shadow_pipeline: wgpu::ComputePipeline,
    probe_bgl: wgpu::BindGroupLayout,
    probe_pipeline: wgpu::ComputePipeline,
}

impl VlmGpuContext {
    fn params_binding_resource(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.params_buf,
            offset: 0,
            size: NonZeroU64::new(std::mem::size_of::<GpuBakeParams>() as u64),
        })
    }

    fn submit_compute_batch<F>(
        &self,
        pacer: &mut GpuPacer,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        label: &str,
        params_list: &[GpuBakeParams],
        was_full_batch: bool,
        mut workgroups_fn: F,
    ) -> Result<f64, String>
    where
        F: FnMut(&GpuBakeParams) -> u32,
    {
        if params_list.is_empty() {
            return Ok(0.0);
        }
        debug_assert!(params_list.len() <= DYNAMIC_PARAMS_SLOTS);
        let param_bytes = std::mem::size_of::<GpuBakeParams>();
        let mut staging = vec![0u8; params_list.len() * self.params_stride];
        for (i, p) in params_list.iter().enumerate() {
            let off = i * self.params_stride;
            staging[off..off + param_bytes].copy_from_slice(bytemuck::bytes_of(p));
        }
        self.queue.write_buffer(&self.params_buf, 0, &staging);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(label),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            for (i, p) in params_list.iter().enumerate() {
                let dyn_off = (i * self.params_stride) as u32;
                pass.set_bind_group(0, bind_group, &[dyn_off]);
                pass.dispatch_workgroups(workgroups_fn(p).max(1), 1, 1);
            }
        }
        let t_submit = Instant::now();
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU {label} 同步失败: {e:?}"))?;
        let elapsed_ms = t_submit.elapsed().as_secs_f64() * 1000.0;
        pacer.record_and_yield(elapsed_ms, params_list.len(), was_full_batch);
        Ok(elapsed_ms)
    }

    pub(crate) fn new(bvh: &VlmBvh, duty_cycle: f32) -> Result<Self, String> {
        let t_init = Instant::now();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: Default::default(),
            display: None,
            backend_options: Default::default(),
        });

        let adapter = bevy_tasks::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .or_else(|_| {
            bevy_tasks::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: false,
                compatible_surface: None,
                ..Default::default()
            }))
        })
        .map_err(|e| format!("未找到可用的 GPU 适配器: {e}"))?;

        let adapter_info = adapter.get_info();
        if adapter_info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!(
                "仅检测到软件渲染适配器 `{}` ({:?})，回退至原生多线程 CPU 烘焙",
                adapter_info.name, adapter_info.backend
            ));
        }

        let adapter_limits = adapter.limits();
        if adapter_limits.max_storage_buffers_per_shader_stage < 12 {
            return Err(format!(
                "GPU `{}` 的 max_storage_buffers_per_shader_stage={} < 12，回退 CPU",
                adapter_info.name, adapter_limits.max_storage_buffers_per_shader_stage
            ));
        }
        if bvh.tris.len() > MAX_GPU_TRIS {
            return Err(format!(
                "场景 VLM 三角面数 ({}) 超出 4-Buffer GPU 上限 ({})",
                bvh.tris.len(),
                MAX_GPU_TRIS
            ));
        }

        let (device, queue) = bevy_tasks::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("makemeshlet_vlm_gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .map_err(|e| format!("无法创建 GPU 设备 `{}`: {e}", adapter_info.name))?;

        let limits = device.limits();
        let params_stride = (limits.min_uniform_buffer_offset_alignment as usize).max(256);
        let adapter_label = format!("{} ({:?})", adapter_info.name, adapter_info.backend);

        let gpu_nodes: &[QbvhNode] = if bvh.is_empty() {
            &[QbvhNode {
                child_min_x: [0.0; 4],
                child_max_x: [0.0; 4],
                child_min_y: [0.0; 4],
                child_max_y: [0.0; 4],
                child_min_z: [0.0; 4],
                child_max_z: [0.0; 4],
                children: [QBVH_EMPTY; 4],
            }]
        } else {
            &bvh.qbvh_nodes
        };

        let (gpu_tris_hot, gpu_tris_cold): (Vec<GpuTriHot>, Vec<GpuTriCold>) = if bvh.tris.is_empty()
        {
            (vec![GpuTriHot::zeroed()], vec![GpuTriCold::zeroed()])
        } else {
            let mut hot = Vec::with_capacity(bvh.tris.len());
            let mut cold = Vec::with_capacity(bvh.tris.len());
            for t in &bvh.tris {
                let mut flags_and_pass = f32_to_f16_bits(t.transmission_pass_prob) as u32;
                if t.emissive[0] + t.emissive[1] + t.emissive[2] > 0.05 {
                    flags_and_pass |= TRI_FLAG_EMISSIVE;
                }
                if t.double_sided {
                    flags_and_pass |= TRI_FLAG_DOUBLE_SIDED;
                }
                if t.alpha_mask_id != u32::MAX {
                    flags_and_pass |= TRI_FLAG_HAS_ALPHA_MASK;
                }
                hot.push(GpuTriHot {
                    p0: t.p0,
                    flags_and_pass,
                    e1: t.e1,
                    geom_n_oct: pack_oct_normal(t.geom_normal),
                    e2: t.e2,
                    albedo_rgba8: pack_unorm8x4(
                        t.albedo[0],
                        t.albedo[1],
                        t.albedo[2],
                        if t.double_sided { 1.0 } else { 0.0 },
                    ),
                });
                cold.push(GpuTriCold {
                    n0_oct: pack_oct_normal(t.n0),
                    n1_oct: pack_oct_normal(t.n1),
                    n2_oct: pack_oct_normal(t.n2),
                    emissive_rgb9e5: pack_rgb9e5(t.emissive[0], t.emissive[1], t.emissive[2]),
                });
            }
            (hot, cold)
        };

        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let params_buf = create_zeroed_buffer(
            &device,
            "vlm_params_ring",
            (DYNAMIC_PARAMS_SLOTS * params_stride) as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            false,
            &limits,
        )?;
        let bvh_buf = create_buffer_with_bytes(
            &device,
            "vlm_bvh_nodes",
            bytemuck::cast_slice(gpu_nodes),
            wgpu::BufferUsages::STORAGE,
            true,
            &limits,
        )?;
        let dummy_hot = [GpuTriHot::zeroed()];
        let tri_chunk = |slot: usize| -> &[GpuTriHot] {
            let start = slot * TRIS_PER_BUFFER;
            if gpu_tris_hot.len() > start {
                let end = (start + TRIS_PER_BUFFER).min(gpu_tris_hot.len());
                &gpu_tris_hot[start..end]
            } else {
                &dummy_hot
            }
        };
        let tris_0_buf = create_buffer_with_bytes(
            &device,
            "vlm_tris_hot_0",
            bytemuck::cast_slice(tri_chunk(0)),
            wgpu::BufferUsages::STORAGE,
            true,
            &limits,
        )?;
        let tris_1_buf = create_buffer_with_bytes(
            &device,
            "vlm_tris_hot_1",
            bytemuck::cast_slice(tri_chunk(1)),
            wgpu::BufferUsages::STORAGE,
            true,
            &limits,
        )?;
        let tris_2_buf = create_buffer_with_bytes(
            &device,
            "vlm_tris_hot_2",
            bytemuck::cast_slice(tri_chunk(2)),
            wgpu::BufferUsages::STORAGE,
            true,
            &limits,
        )?;
        let tris_3_buf = create_buffer_with_bytes(
            &device,
            "vlm_tris_hot_3",
            bytemuck::cast_slice(tri_chunk(3)),
            wgpu::BufferUsages::STORAGE,
            true,
            &limits,
        )?;
        let tris_cold_buf = create_buffer_with_bytes(
            &device,
            "vlm_tris_cold",
            bytemuck::cast_slice(&gpu_tris_cold),
            wgpu::BufferUsages::STORAGE,
            true,
            &limits,
        )?;

        let mut has_alpha_masks = false;
        // words[0] = alpha_table_offset (0xFFFF_FFFF = 无遮罩); 紧随 leaf_tri_indices; 其后为 alpha table + mask data
        let mut alpha_words: Vec<u32> = Vec::with_capacity(1 + bvh.leaf_tri_indices.len());
        alpha_words.push(u32::MAX);
        alpha_words.extend_from_slice(&bvh.leaf_tri_indices);
        if !bvh.alpha_masks.is_empty() && bvh.tris.iter().any(|t| t.alpha_mask_id != u32::MAX) {
            has_alpha_masks = true;
            let tri_count = bvh.tris.len();
            let alpha_table_offset = alpha_words.len() as u32;
            alpha_words[0] = alpha_table_offset;
            alpha_words.resize(alpha_words.len() + tri_count, u32::MAX);

            let mut mask_desc_offsets = Vec::with_capacity(bvh.alpha_masks.len());
            for mask in &bvh.alpha_masks {
                let desc_off = alpha_words.len() as u32;
                mask_desc_offsets.push(desc_off);
                let pixel_off = desc_off + 4;
                let wrap_packed =
                    (mask.wrap_u as u32 & 3) | ((mask.wrap_v as u32 & 3) << 2);
                alpha_words.push(pixel_off);
                alpha_words.push(mask.width);
                alpha_words.push(mask.height);
                alpha_words.push(wrap_packed);
                for chunk in mask.pixels.chunks(4) {
                    let mut w = 0u32;
                    for (bi, &b) in chunk.iter().enumerate() {
                        w |= (b as u32) << (bi * 8);
                    }
                    alpha_words.push(w);
                }
            }

            for (ti, tri) in bvh.tris.iter().enumerate() {
                if tri.alpha_mask_id != u32::MAX
                    && let Some(&desc_off) = mask_desc_offsets.get(tri.alpha_mask_id as usize)
                {
                    let rec_off = alpha_words.len() as u32;
                    alpha_words[alpha_table_offset as usize + ti] = rec_off;
                    alpha_words.push(tri.uv0[0].to_bits());
                    alpha_words.push(tri.uv0[1].to_bits());
                    alpha_words.push(tri.uv1[0].to_bits());
                    alpha_words.push(tri.uv1[1].to_bits());
                    alpha_words.push(tri.uv2[0].to_bits());
                    alpha_words.push(tri.uv2[1].to_bits());
                    alpha_words.push(desc_off);
                    alpha_words.push(tri.alpha_cutoff.to_bits());
                }
            }
        }
        if alpha_words.len() < 4 {
            alpha_words.resize(4, u32::MAX);
        }

        let alpha_data_buf = create_buffer_with_bytes(
            &device,
            "vlm_alpha_data",
            bytemuck::cast_slice(&alpha_words),
            wgpu::BufferUsages::STORAGE,
            true,
            &limits,
        )?;

        let bn_table = blue_noise_table();
        let bn_size = BLUE_NOISE_SIZE as u32;
        let blue_noise_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vlm_blue_noise_tex"),
            size: wgpu::Extent3d {
                width: bn_size,
                height: bn_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &blue_noise_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bn_table.rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bn_size * 4),
                rows_per_image: Some(bn_size),
            },
            wgpu::Extent3d {
                width: bn_size,
                height: bn_size,
                depth_or_array_layers: 1,
            },
        );
        let blue_noise_view = blue_noise_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vlm_bake_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("vlm_bake.wgsl").into()),
        });

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: NonZeroU64::new(std::mem::size_of::<GpuBakeParams>() as u64),
            },
            count: None,
        };

        let direct_entry_point = if bvh.has_translucent {
            "bake_direct_main"
        } else {
            "bake_direct_opaque_main"
        };
        let bounce_entry_point = if bvh.has_translucent {
            "bake_bounce_main"
        } else {
            "bake_bounce_opaque_main"
        };
        let shadow_entry_point = if bvh.has_translucent {
            "bake_shadow_only_main"
        } else {
            "bake_shadow_opaque_main"
        };
        let probe_entry_point = if bvh.has_translucent {
            "bake_probes_main"
        } else {
            "bake_probes_opaque_main"
        };

        let direct_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vlm_direct_bgl"),
            entries: &[
                uniform_entry,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, true),
                storage_entry(9, true),
                storage_entry(11, true),
                storage_entry(13, true),
                storage_entry(14, true),
                texture_2d_unfilterable_entry(15),
            ],
        });
        let direct_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vlm_direct_pl"),
            bind_group_layouts: &[Some(&direct_bgl)],
            immediate_size: 0,
        });
        let direct_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vlm_direct_pipeline"),
            layout: Some(&direct_pl),
            module: &shader,
            entry_point: Some(direct_entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let bounce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vlm_bounce_bgl"),
            entries: &[
                uniform_entry,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, true),
                storage_entry(9, true),
                storage_entry(11, true),
                storage_entry(13, true),
                storage_entry(14, true),
                texture_2d_unfilterable_entry(15),
                storage_entry(16, true),
            ],
        });
        let bounce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vlm_bounce_pl"),
            bind_group_layouts: &[Some(&bounce_bgl)],
            immediate_size: 0,
        });
        let bounce_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vlm_bounce_pipeline"),
            layout: Some(&bounce_pl),
            module: &shader,
            entry_point: Some(bounce_entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vlm_shadow_bgl"),
            entries: &[
                uniform_entry,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(9, true),
                storage_entry(10, false),
                storage_entry(11, true),
                storage_entry(13, true),
                storage_entry(14, true),
                texture_2d_unfilterable_entry(15),
            ],
        });
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vlm_shadow_pl"),
            bind_group_layouts: &[Some(&shadow_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vlm_shadow_pipeline"),
            layout: Some(&shadow_pl),
            module: &shader,
            entry_point: Some(shadow_entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let probe_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vlm_probe_bgl"),
            entries: &[
                uniform_entry,
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, true),
                storage_entry(9, true),
                storage_entry(11, true),
                storage_entry(12, false),
                storage_entry(13, true),
                storage_entry(14, true),
                texture_2d_unfilterable_entry(15),
                storage_entry(16, true),
            ],
        });
        let probe_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vlm_probe_pl"),
            bind_group_layouts: &[Some(&probe_bgl)],
            immediate_size: 0,
        });
        let probe_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vlm_probe_pipeline"),
            layout: Some(&probe_pl),
            module: &shader,
            entry_point: Some(probe_entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        pop_error_scopes(validation_scope, oom_scope, "GPU 上下文与管线初始化")?;

        let clamped_duty = if duty_cycle.is_finite() {
            duty_cycle.clamp(0.30, 1.0)
        } else {
            0.88
        };
        let scene_gpu_bytes = std::mem::size_of_val(gpu_nodes)
            + std::mem::size_of_val(gpu_tris_hot.as_slice())
            + std::mem::size_of_val(gpu_tris_cold.as_slice())
            + std::mem::size_of_val(alpha_words.as_slice());
        println!(
            "  [VLM-GPU] 已启用硬件加速: {} (管线={}, 占空比 {:.0}%, 场景 QBVH+Hot/ColdTri+Alpha 显存 {:.1} MB, 初始化 {:.2}s)",
            adapter_label,
            if bvh.has_translucent { "Translucent" } else { "OpaqueFast" },
            clamped_duty * 100.0,
            scene_gpu_bytes as f64 / (1024.0 * 1024.0),
            t_init.elapsed().as_secs_f64()
        );

        Ok(Self {
            device,
            queue,
            limits,
            params_stride,
            duty_cycle: clamped_duty,
            node_count: if bvh.is_empty() { 0 } else { bvh.qbvh_nodes.len() as u32 },
            tri_count: bvh.tris.len() as u32,
            has_alpha_masks,
            has_translucent: bvh.has_translucent,
            scene_gpu_bytes,
            params_buf,
            bvh_buf,
            tris_0_buf,
            tris_1_buf,
            tris_2_buf,
            tris_3_buf,
            tris_cold_buf,
            alpha_data_buf,
            blue_noise_view,
            direct_bgl,
            direct_pipeline,
            bounce_bgl,
            bounce_pipeline,
            shadow_bgl,
            shadow_pipeline,
            probe_bgl,
            probe_pipeline,
        })
    }

    /// 执行 GI Pass 1（直接光 + 太阳软阴影）与 Pass 2（多跳间接反弹），结束后自动释放 GI 显存缓冲。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bake_direct_and_bounces(
        &self,
        sun: &BakedSunLight,
        local_lights: &[BakedLocalLight],
        sky: &SkySampler,
        tile_table: &[[u32; 2]],
        table_mask: u32,
        search_count: u32,
        tile_list: &mut [TileData],
        effective_texel_size: f32,
        levels: u32,
        sun_shadow_rays: u32,
        cos_sun_cone: f32,
        firefly_max_lum: f32,
        config: &VlmBakeConfig,
    ) -> Result<(), String> {
        let (min_u, min_v, min_w) = tile_coord_mins(tile_list.iter().map(|t| t.coord));
        let mut active_entries: Vec<((u8, u8, u32, usize), GpuActiveTexel)> = Vec::new();
        for (ti, tile) in tile_list.iter().enumerate() {
            let level = tile.coord.level as u32;
            let dir_id = tile.coord.dir_id as u32;
            let texel_size = effective_texel_size * (1u32 << level) as f32;
            let morton = morton_tile_coords(tile.coord, min_u, min_v, min_w);
            for (k, tx) in tile.texels.iter().enumerate() {
                if tx.weight <= 0.0 {
                    continue;
                }
                let (p, n) = texel_surface_pos_and_normal(tx, dir_id, texel_size);
                let (bn_x, bn_y) = texel_blue_noise_coords(tile.coord, k);
                active_entries.push((
                    (tile.coord.level, tile.coord.dir_id, morton, k),
                    GpuActiveTexel {
                        pos: p.to_array(),
                        tile_texel_idx: (ti as u32) * 64 + (k as u32),
                        normal: n.to_array(),
                        level_and_bn: pack_level_and_bn(level, bn_x, bn_y),
                        sun_direct_and_vis: [0.0; 4],
                        local_direct_and_pad: [0.0; 4],
                        indirect_and_pad: [0.0; 4],
                        local_grad_and_pad: [0.0; 4],
                        indirect_grad_and_pad: [0.0; 4],
                    },
                ));
            }
        }

        if active_entries.is_empty() {
            return Ok(());
        }
        active_entries.sort_by_key(|(key, _)| *key);
        let mut active_texels: Vec<GpuActiveTexel> =
            active_entries.into_iter().map(|(_, t)| t).collect();

        let gpu_lights: Vec<GpuLocalLight> = if local_lights.is_empty() {
            vec![GpuLocalLight::zeroed()]
        } else {
            local_lights
                .iter()
                .map(|l| GpuLocalLight {
                    pos_and_range: [l.position.x, l.position.y, l.position.z, l.range],
                    forward_and_inv_range_sq: [l.forward.x, l.forward.y, l.forward.z, l.inv_range_sq],
                    color_and_candela: [l.color.x, l.color.y, l.color.z, l.candela],
                    spot_params: [
                        if l.is_spot { 1.0 } else { 0.0 },
                        l.cos_inner,
                        l.cos_outer,
                        0.0,
                    ],
                })
                .collect()
        };

        let gpu_sky: Vec<[f32; 4]> = if sky.pixels.is_empty() {
            vec![[0.0; 4]]
        } else {
            sky.pixels.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect()
        };

        let total_tile_texels = (tile_list.len() as u64) * 64;
        let tile_cache_bytes = (total_tile_texels.max(1)) * 16;

        let validation_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let max_slice_texels = active_texels.len().min(MAX_ACTIVE_SLICE_TEXELS);
        let max_slice_bytes = (max_slice_texels * std::mem::size_of::<GpuActiveTexel>()) as u64;
        let active_buf = create_zeroed_buffer(
            &self.device,
            "vlm_active_texels",
            max_slice_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            true,
            &self.limits,
        )?;
        let readback_buf = create_zeroed_buffer(
            &self.device,
            "vlm_active_readback",
            max_slice_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            false,
            &self.limits,
        )?;
        let tile_cache_a = create_zeroed_buffer(
            &self.device,
            "vlm_tile_cache_a",
            tile_cache_bytes,
            wgpu::BufferUsages::STORAGE,
            true,
            &self.limits,
        )?;
        let tile_cache_b = create_zeroed_buffer(
            &self.device,
            "vlm_tile_cache_b",
            tile_cache_bytes,
            wgpu::BufferUsages::STORAGE,
            true,
            &self.limits,
        )?;
        let lights_buf = create_buffer_with_bytes(
            &self.device,
            "vlm_lights",
            bytemuck::cast_slice(&gpu_lights),
            wgpu::BufferUsages::STORAGE,
            true,
            &self.limits,
        )?;
        let sky_buf = create_buffer_with_bytes(
            &self.device,
            "vlm_sky_pixels",
            bytemuck::cast_slice(&gpu_sky),
            wgpu::BufferUsages::STORAGE,
            true,
            &self.limits,
        )?;
        let table_buf = create_buffer_with_bytes(
            &self.device,
            "vlm_tile_table",
            bytemuck::cast_slice(tile_table),
            wgpu::BufferUsages::STORAGE,
            true,
            &self.limits,
        )?;

        let direct_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vlm_direct_bg"),
            layout: &self.direct_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_binding_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.bvh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.tris_0_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: active_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: tile_cache_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.tris_1_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: self.alpha_data_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.tris_2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: self.tris_3_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(&self.blue_noise_view),
                },
            ],
        });

        let make_bounce_bg = |label: &str, read_buf: &wgpu::Buffer, write_buf: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.bounce_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_binding_resource(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.bvh_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.tris_0_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: active_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: write_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: sky_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: table_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: read_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: self.tris_1_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: self.alpha_data_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: self.tris_2_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: self.tris_3_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::TextureView(&self.blue_noise_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: self.tris_cold_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let bounce_bg_a_to_b = make_bounce_bg("vlm_bounce_a_to_b", &tile_cache_a, &tile_cache_b);
        let bounce_bg_b_to_a = make_bounce_bg("vlm_bounce_b_to_a", &tile_cache_b, &tile_cache_a);

        pop_error_scopes(validation_scope, oom_scope, "GI 缓冲初始化")?;

        let gi_vram_mb = (self.scene_gpu_bytes
            + (max_slice_bytes as usize)
            + (tile_cache_bytes as usize) * 2
            + std::mem::size_of_val(tile_table)) as f64
            / (1024.0 * 1024.0);
        println!(
            "  [VLM-GPU] GI 阶段显存占用 {:.1} MB ({} 有效纹素)",
            gi_vram_mb,
            active_texels.len(),
        );

        let total_samples = config.samples.max(4);
        let mut base_params = GpuBakeParams {
            active_offset: 0,
            active_count: 0,
            sample_start: 0,
            sample_batch_count: 0,
            total_samples,
            bounce_salt: 0,
            sun_shadow_rays,
            local_light_count: local_lights.len() as u32,
            table_mask,
            search_count,
            level_count: levels,
            sky_width: sky.width,
            sky_height: sky.height,
            node_count: self.node_count,
            local_light_clearance: config.local_light_clearance.max(0.05),
            local_light_radius: config.local_light_radius.max(0.0),
            sun_dir_and_cos_cone: [
                sun.dir_to_light.x,
                sun.dir_to_light.y,
                sun.dir_to_light.z,
                cos_sun_cone,
            ],
            sun_color_and_illuminance: [sun.color.x, sun.color.y, sun.color.z, sun.illuminance],
            base_texel_size: effective_texel_size,
            gi_scale: config.gi_scale.max(0.0),
            sky_yaw_rad: sky.yaw_rad,
            sky_scale: sky.scale,
            has_alpha_masks: u32::from(self.has_alpha_masks),
            firefly_max_lum,
            has_translucent: u32::from(self.has_translucent),
            tri_count: self.tri_count,
        };

        let multi_slice = active_texels.len() > MAX_ACTIVE_SLICE_TEXELS;

        let validation_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let t_direct = Instant::now();
        let mut direct_pacer = GpuPacer::new(2, self.duty_cycle);
        for tex_slice in active_texels.chunks_mut(MAX_ACTIVE_SLICE_TEXELS) {
            self.queue
                .write_buffer(&active_buf, 0, bytemuck::cast_slice(tex_slice));
            let slice_len = tex_slice.len() as u32;
            let mut offset = 0u32;
            while offset < slice_len {
                let batch_limit = direct_pacer.dispatches_per_submit.min(DYNAMIC_PARAMS_SLOTS);
                let mut batch_params = Vec::with_capacity(batch_limit);
                for _ in 0..batch_limit {
                    if offset >= slice_len {
                        break;
                    }
                    let count = (slice_len - offset).min(DIRECT_CHUNK_TEXELS);
                    base_params.active_offset = offset;
                    base_params.active_count = count;
                    batch_params.push(base_params);
                    offset += count;
                }
                let full_batch = batch_params.len() == batch_limit;
                self.submit_compute_batch(
                    &mut direct_pacer,
                    &self.direct_pipeline,
                    &direct_bg,
                    "vlm_direct_pass",
                    &batch_params,
                    full_batch,
                    |p| p.active_count.div_ceil(WORKGROUP_SIZE),
                )?;
            }
            if multi_slice || config.bounces == 0 {
                readback_gpu_slice(&self.device, &self.queue, &active_buf, &readback_buf, tex_slice)?;
            }
        }
        println!(
            "  [VLM-GPU] GI 直接光烘焙完成 ({:.2}s)",
            t_direct.elapsed().as_secs_f64()
        );

        let sector_step = if total_samples <= 16 { 8u32 } else { 4u32 };
        let mut bounce_pacer = GpuPacer::new(1, self.duty_cycle);
        let mut dyn_bounce_chunk = BOUNCE_CHUNK_TEXELS;
        let mut read_is_a = true;
        for bounce in 0..config.bounces {
            let t_bounce = Instant::now();
            base_params.bounce_salt = bounce;
            let bounce_bg = if read_is_a {
                &bounce_bg_a_to_b
            } else {
                &bounce_bg_b_to_a
            };
            let is_last_bounce = bounce + 1 == config.bounces;

            for tex_slice in active_texels.chunks_mut(MAX_ACTIVE_SLICE_TEXELS) {
                if multi_slice {
                    self.queue
                        .write_buffer(&active_buf, 0, bytemuck::cast_slice(tex_slice));
                }
                let slice_len = tex_slice.len() as u32;
                let mut sector_start = 0u32;
                while sector_start < 8 {
                    let sector_batch = (8 - sector_start).min(sector_step);
                    let mut tex_offset = 0u32;
                    while tex_offset < slice_len {
                        let batch_limit = bounce_pacer.dispatches_per_submit.min(DYNAMIC_PARAMS_SLOTS);
                        let mut batch_params = Vec::with_capacity(batch_limit);
                        for _ in 0..batch_limit {
                            if tex_offset >= slice_len {
                                break;
                            }
                            let chunk_count = (slice_len - tex_offset).min(dyn_bounce_chunk);
                            base_params.active_offset = tex_offset;
                            base_params.active_count = chunk_count;
                            base_params.sample_start = sector_start;
                            base_params.sample_batch_count = sector_batch;
                            batch_params.push(base_params);
                            tex_offset += chunk_count;
                        }
                        let n_sent = batch_params.len();
                        let full_batch = n_sent == batch_limit;
                        let elapsed_ms = self.submit_compute_batch(
                            &mut bounce_pacer,
                            &self.bounce_pipeline,
                            bounce_bg,
                            "vlm_bounce_pass",
                            &batch_params,
                            full_batch,
                            |p| p.active_count.div_ceil(WORKGROUP_SIZE),
                        )?;
                        if n_sent == 1 && elapsed_ms > 22.0 && dyn_bounce_chunk > 4096 {
                            dyn_bounce_chunk = (dyn_bounce_chunk / 2).max(4096);
                        }
                    }
                    sector_start += sector_batch;
                }
                if multi_slice || is_last_bounce {
                    readback_gpu_slice(&self.device, &self.queue, &active_buf, &readback_buf, tex_slice)?;
                }
            }

            read_is_a = !read_is_a;
            println!(
                "  [VLM-GPU] GI 间接反弹 Bounce {}/{} 完成 ({} spp, {:.2}s)",
                bounce + 1,
                config.bounces,
                total_samples,
                t_bounce.elapsed().as_secs_f64()
            );
        }

        pop_error_scopes(validation_scope, oom_scope, "GI Compute 执行与回读")?;

        for item in &active_texels {
            let ti = (item.tile_texel_idx / 64) as usize;
            let k = (item.tile_texel_idx % 64) as usize;
            if let Some(tile) = tile_list.get_mut(ti) {
                let dst = &mut tile.texels[k];
                dst.sun_direct_over_pi = [
                    item.sun_direct_and_vis[0],
                    item.sun_direct_and_vis[1],
                    item.sun_direct_and_vis[2],
                ];
                dst.sun_vis = item.sun_direct_and_vis[3];
                dst.local_direct_over_pi = [
                    item.local_direct_and_pad[0],
                    item.local_direct_and_pad[1],
                    item.local_direct_and_pad[2],
                ];
                dst.indirect_over_pi = [
                    item.indirect_and_pad[0],
                    item.indirect_and_pad[1],
                    item.indirect_and_pad[2],
                ];
                dst.local_grad_lum = [
                    item.local_grad_and_pad[0],
                    item.local_grad_and_pad[1],
                    item.local_grad_and_pad[2],
                ];
                dst.indirect_grad_lum = [
                    item.indirect_grad_and_pad[0],
                    item.indirect_grad_and_pad[1],
                    item.indirect_grad_and_pad[2],
                ];
            }
        }

        Ok(())
    }

    /// 流式 GPU 计算独立高分辨率太阳阴影层：无需任何 GI `tile_cache_a/b`，固定 32 MB 滑窗即可支持百万+砖块。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bake_sun_shadow_streaming(
        &self,
        sun: &BakedSunLight,
        shadow_coords: &[TileCoord],
        shadow_rasters: &[ShadowTileRaster],
        shadow_texel_size: f32,
        sun_shadow_rays: u32,
        cos_sun_cone: f32,
        shadow_vis: &mut [[u8; 64]],
        shadow_filled: &mut [u64],
    ) -> Result<usize, String> {
        let mut total_active = 0usize;
        for raster in shadow_rasters {
            total_active += raster.texels.iter().filter(|x| x.weight > 0.0).count();
        }
        if total_active == 0 {
            return Ok(0);
        }

        let validation_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let slice_cap = total_active.min(MAX_SHADOW_SLICE_TEXELS);
        let slice_bytes = (slice_cap * std::mem::size_of::<GpuShadowTexel>()) as u64;
        let shadow_buf = create_zeroed_buffer(
            &self.device,
            "vlm_shadow_texels",
            slice_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            true,
            &self.limits,
        )?;
        let readback_buf = create_zeroed_buffer(
            &self.device,
            "vlm_shadow_readback",
            slice_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            false,
            &self.limits,
        )?;
        let shadow_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vlm_shadow_bg"),
            layout: &self.shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_binding_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.bvh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.tris_0_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.tris_1_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: shadow_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: self.alpha_data_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.tris_2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: self.tris_3_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(&self.blue_noise_view),
                },
            ],
        });
        pop_error_scopes(validation_scope, oom_scope, "Shadow 流式缓冲初始化")?;

        let mut base_params = GpuBakeParams {
            active_offset: 0,
            active_count: 0,
            sample_start: 0,
            sample_batch_count: 0,
            total_samples: 0,
            bounce_salt: 0,
            sun_shadow_rays,
            local_light_count: 0,
            table_mask: 0,
            search_count: 0,
            level_count: 1,
            sky_width: 0,
            sky_height: 0,
            node_count: self.node_count,
            local_light_clearance: 0.0,
            local_light_radius: 0.0,
            sun_dir_and_cos_cone: [
                sun.dir_to_light.x,
                sun.dir_to_light.y,
                sun.dir_to_light.z,
                cos_sun_cone,
            ],
            sun_color_and_illuminance: [sun.color.x, sun.color.y, sun.color.z, sun.illuminance],
            base_texel_size: shadow_texel_size,
            gi_scale: 0.0,
            sky_yaw_rad: 0.0,
            sky_scale: 0.0,
            has_alpha_masks: u32::from(self.has_alpha_masks),
            firefly_max_lum: 100.0,
            has_translucent: u32::from(self.has_translucent),
            tri_count: self.tri_count,
        };

        let mut host_batch: Vec<GpuShadowTexel> = Vec::with_capacity(slice_cap);
        let mut host_mapping: Vec<(u32, u8)> = Vec::with_capacity(slice_cap);

        let validation_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let t_shadow = Instant::now();
        let mut shadow_pacer = GpuPacer::new(2, self.duty_cycle);

        let mut flush_batch = |batch: &mut Vec<GpuShadowTexel>,
                               mapping: &mut Vec<(u32, u8)>,
                               params: &mut GpuBakeParams,
                               vis_out: &mut [[u8; 64]],
                               filled_out: &mut [u64]|
         -> Result<(), String> {
            if batch.is_empty() {
                return Ok(());
            }
            self.queue
                .write_buffer(&shadow_buf, 0, bytemuck::cast_slice(batch));
            let slice_len = batch.len() as u32;
            let mut offset = 0u32;
            while offset < slice_len {
                let batch_limit = shadow_pacer.dispatches_per_submit.min(DYNAMIC_PARAMS_SLOTS);
                let mut batch_params = Vec::with_capacity(batch_limit);
                for _ in 0..batch_limit {
                    if offset >= slice_len {
                        break;
                    }
                    let count = (slice_len - offset).min(SHADOW_CHUNK_TEXELS);
                    params.active_offset = offset;
                    params.active_count = count;
                    batch_params.push(*params);
                    offset += count;
                }
                let full_batch = batch_params.len() == batch_limit;
                self.submit_compute_batch(
                    &mut shadow_pacer,
                    &self.shadow_pipeline,
                    &shadow_bg,
                    "vlm_shadow_pass",
                    &batch_params,
                    full_batch,
                    |p| p.active_count.div_ceil(WORKGROUP_SIZE),
                )?;
            }

            readback_gpu_slice(&self.device, &self.queue, &shadow_buf, &readback_buf, batch)?;

            for (res, &(ti, k)) in batch.iter().zip(mapping.iter()) {
                let bn_x = res.level_and_bn & 63;
                let bn_y = (res.level_and_bn >> 6) & 63;
                let q = dither_unorm8_with_blue_noise(res.vis_out, bn_x, bn_y);
                let ti_usize = ti as usize;
                vis_out[ti_usize][k as usize] = q;
                filled_out[ti_usize] |= 1u64 << k;
            }

            batch.clear();
            mapping.clear();
            Ok(())
        };

        let (min_su, min_sv, min_sw) = tile_coord_mins(shadow_coords.iter().copied());
        let mut tile_order: Vec<usize> = (0..shadow_coords.len()).collect();
        tile_order.sort_by_key(|&ti| {
            let c = shadow_coords[ti];
            (c.level, c.dir_id, morton_tile_coords(c, min_su, min_sv, min_sw), ti)
        });

        for ti in tile_order {
            let coord = shadow_coords[ti];
            let raster = &shadow_rasters[ti];
            let level = coord.level as u32;
            let dir_id = coord.dir_id as u32;
            let texel_size = shadow_texel_size * (1u32 << level) as f32;
            for (k, tx) in raster.texels.iter().enumerate() {
                if tx.weight <= 0.0 {
                    continue;
                }
                let (p, n) = shadow_texel_surface_pos_and_normal(tx, dir_id, texel_size);
                let (bn_x, bn_y) = texel_blue_noise_coords(coord, k);
                host_batch.push(GpuShadowTexel {
                    pos: p.to_array(),
                    vis_out: 0.0,
                    normal: n.to_array(),
                    level_and_bn: pack_level_and_bn(level, bn_x, bn_y),
                });
                host_mapping.push((ti as u32, k as u8));

                if host_batch.len() >= slice_cap {
                    flush_batch(
                        &mut host_batch,
                        &mut host_mapping,
                        &mut base_params,
                        shadow_vis,
                        shadow_filled,
                    )?;
                }
            }
        }
        flush_batch(
            &mut host_batch,
            &mut host_mapping,
            &mut base_params,
            shadow_vis,
            shadow_filled,
        )?;

        pop_error_scopes(validation_scope, oom_scope, "Shadow 流式 Compute 与回读")?;
        println!(
            "  [VLM-GPU] 高精度太阳阴影层流式烘焙完成 ({} 有效纹素, {} rays/px, {:.2}s)",
            total_active,
            sun_shadow_rays,
            t_shadow.elapsed().as_secs_f64()
        );
        Ok(total_active)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bake_irradiance_probes(
        &self,
        sun: &BakedSunLight,
        cos_sun_cone: f32,
        sky: &SkySampler,
        tile_table: &[[u32; 2]],
        table_mask: u32,
        search_count: u32,
        tile_list: &[TileData],
        effective_texel_size: f32,
        levels: u32,
        spp: u32,
        jobs: &mut [crate::probe_baker::GpuProbeJob],
    ) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }

        let gpu_sky: Vec<[f32; 4]> = if sky.pixels.is_empty() {
            vec![[0.0; 4]]
        } else {
            sky.pixels.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect()
        };

        let tile_cache_host: Vec<[f32; 4]> = if tile_list.is_empty() {
            vec![[0.0; 4]]
        } else {
            let mut out = Vec::with_capacity(tile_list.len() * 64);
            for tile in tile_list {
                for tx in tile.texels.iter() {
                    if tx.filled || tx.weight > 0.0 {
                        if sun.illuminance > 0.0 && tx.sun_vis > 0.02 && tx.sun_vis < 0.98 {
                            out.push([tx.final_rgba[0], tx.final_rgba[1], tx.final_rgba[2], 2.0]);
                        } else {
                            out.push([
                                tx.sun_direct_over_pi[0] + tx.final_rgba[0],
                                tx.sun_direct_over_pi[1] + tx.final_rgba[1],
                                tx.sun_direct_over_pi[2] + tx.final_rgba[2],
                                1.0,
                            ]);
                        }
                    } else {
                        out.push([0.0; 4]);
                    }
                }
            }
            out
        };

        let table_slice: &[[u32; 2]] = if tile_table.is_empty() {
            &[[0, 0]]
        } else {
            tile_table
        };

        let validation_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let sky_buf = create_buffer_with_bytes(
            &self.device,
            "vlm_probe_sky",
            bytemuck::cast_slice(&gpu_sky),
            wgpu::BufferUsages::STORAGE,
            true,
            &self.limits,
        )?;
        let table_buf = create_buffer_with_bytes(
            &self.device,
            "vlm_probe_tile_table",
            bytemuck::cast_slice(table_slice),
            wgpu::BufferUsages::STORAGE,
            true,
            &self.limits,
        )?;
        let tile_cache_buf = create_buffer_with_bytes(
            &self.device,
            "vlm_probe_tile_cache",
            bytemuck::cast_slice(&tile_cache_host),
            wgpu::BufferUsages::STORAGE,
            true,
            &self.limits,
        )?;

        let slice_cap = jobs.len().min(MAX_PROBE_SLICE_JOBS);
        let slice_bytes = (slice_cap * std::mem::size_of::<crate::probe_baker::GpuProbeJob>()) as u64;
        let probe_buf = create_zeroed_buffer(
            &self.device,
            "vlm_probe_jobs",
            slice_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            true,
            &self.limits,
        )?;
        let readback_buf = create_zeroed_buffer(
            &self.device,
            "vlm_probe_readback",
            slice_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            false,
            &self.limits,
        )?;

        let probe_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vlm_probe_bg"),
            layout: &self.probe_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_binding_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.bvh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.tris_0_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: sky_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: tile_cache_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.tris_1_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: self.alpha_data_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: probe_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: self.tris_2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: self.tris_3_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(&self.blue_noise_view),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: self.tris_cold_buf.as_entire_binding(),
                },
            ],
        });

        let firefly_max_lum = compute_firefly_max_lum(sun, &[], sky);
        let mut base_params = GpuBakeParams {
            active_offset: 0,
            active_count: 0,
            sample_start: 0,
            sample_batch_count: spp,
            total_samples: spp,
            bounce_salt: 0x51A7_BEEF,
            sun_shadow_rays: 1,
            local_light_count: 0,
            table_mask,
            search_count,
            level_count: levels,
            sky_width: sky.width,
            sky_height: sky.height,
            node_count: self.node_count,
            local_light_clearance: 0.35,
            local_light_radius: 0.15,
            sun_dir_and_cos_cone: [
                sun.dir_to_light.x,
                sun.dir_to_light.y,
                sun.dir_to_light.z,
                cos_sun_cone,
            ],
            sun_color_and_illuminance: [sun.color.x, sun.color.y, sun.color.z, sun.illuminance],
            base_texel_size: effective_texel_size,
            gi_scale: 1.0,
            sky_yaw_rad: sky.yaw_rad,
            sky_scale: sky.scale,
            has_alpha_masks: u32::from(self.has_alpha_masks),
            firefly_max_lum,
            has_translucent: u32::from(self.has_translucent),
            tri_count: self.tri_count,
        };

        let mut probe_pacer = GpuPacer::new(2, self.duty_cycle);
        for job_slice in jobs.chunks_mut(slice_cap) {
            self.queue
                .write_buffer(&probe_buf, 0, bytemuck::cast_slice(job_slice));
            let slice_len = job_slice.len() as u32;
            let mut offset = 0u32;
            while offset < slice_len {
                let batch_limit = probe_pacer.dispatches_per_submit.min(DYNAMIC_PARAMS_SLOTS);
                let mut batch_params = Vec::with_capacity(batch_limit);
                for _ in 0..batch_limit {
                    if offset >= slice_len {
                        break;
                    }
                    let count = (slice_len - offset).min(PROBE_CHUNK_JOBS);
                    base_params.active_offset = offset;
                    base_params.active_count = count;
                    batch_params.push(base_params);
                    offset += count;
                }
                let full_batch = batch_params.len() == batch_limit;
                self.submit_compute_batch(
                    &mut probe_pacer,
                    &self.probe_pipeline,
                    &probe_bg,
                    "vlm_probe_pass",
                    &batch_params,
                    full_batch,
                    |p| p.active_count.div_ceil(WORKGROUP_SIZE),
                )?;
            }

            readback_gpu_slice(&self.device, &self.queue, &probe_buf, &readback_buf, job_slice)?;
        }

        pop_error_scopes(validation_scope, oom_scope, "Irradiance Probe Compute 与回读")?;
        Ok(())
    }
}
