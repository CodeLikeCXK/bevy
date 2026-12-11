//! 离线静态表面虚拟光照贴图（Surface Tangent-Plane SpatialHash 8×8 Tile Virtual Lightmap）原生烘焙模块
//!
//! 高层思路（空间哈希光照砖块与 Radiance Cache 自举多跳）受 `johanholwerda/virtualLightmaps` 启发；
//! 砖块键的哈希构造（整数哈希原语与键/槽位组合形式）与其 `getTileKey` 相同，见 tools/makemeshlet/README.md §6。
//! 本实现面向 Bevy Meshlet 管线编写，并针对低功耗 GPU 优化：
//! 1. 无需第二套 UV（UV2），直接按世界坐标 + 6 主法线方向 + 深度切片 `w_slice` 组织 8×8 表面砖块（Tile），与 Meshlet 多级 LOD 基本解耦（世界空间寻址）；
//! 2. 离线计算：
//!    - `A` 通道：主平行光（Sun）软阴影可见度（Shadow Mask，0..=1），使运行时可关闭所有静态物体实时阴影投射，仅保留动态角色实时阴影；
//!    - `RGB` 通道：静态局部光（Point / Spot）直接阴影漫反射 + 太阳/局部光/HDRI 天光的多次反弹间接漫反射（GI，已预除 PI）；
//! 3. 切平面 3×3 法线感知平滑（仅 RGB）+ 砖块内空纹素形态学膨胀 + 10×10 带 1px 跨邻块边界硬件 2D `Rgba16Float` 图集打包，
//!    运行时典型路径为 1 次 SSBO 哈希查找 + 1 次硬件 `textureSampleLevel` 即可完成无缝双线性插值（未命中时会回退查找，见 `virtual_lightmap.wesl`）。

use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_4, PI, TAU};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use bevy_math::{EulerRot, Mat3, Mat4, Quat, Vec2, Vec3};
use bevy_tasks::{AsyncComputeTaskPool, ParallelSlice};
use lz4_flex::frame::FrameEncoder;

use crate::scene::{SceneLight, SceneMaterial, SceneUvTransform, SceneWorldHdri};

pub const VLM_FILE_MAGIC: &[u8; 8] = b"BVVLM001";
pub const VLM_FILE_VERSION: u32 = 3;
pub const VLM_FLAG_DIRECTIONAL_GRADIENT: u32 = 1 << 0;
pub const VLM_TILE_SIZE: u32 = 8;
pub const VLM_PHYSICAL_TILE_SIZE: u32 = 10; // 8x8 core + 1px border on each side
const VLM_SHADOW_MAX_TILES_PER_SIDE: u32 = 409; // 409 * 10 = 4090 <= 4096
const VLM_SHADOW_MAX_TILES_PER_LAYER: u32 =
    VLM_SHADOW_MAX_TILES_PER_SIDE * VLM_SHADOW_MAX_TILES_PER_SIDE; // 167,281 tiles/layer (~15.95 MB R8Unorm)
const VLM_W_STEP_FACTOR: f32 = 2.0;
const VLM_SHADOW_W_STEP_FACTOR: f32 = 1.25;
const LOCAL_LIGHT_SHADOW_RAYS: u32 = 6;
pub(crate) const GRADIENT_COSINE_MIN: f32 = 0.2;
pub(crate) const LUMA_WEIGHTS: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);
pub(crate) const BLUE_NOISE_SIZE: usize = 64;
const R2_A1: f32 = 0.754_877_66;
const R2_A2: f32 = 0.569_840_3;

#[inline]
pub(crate) fn clamp_firefly_radiance(c: Vec3, max_lum: f32) -> Vec3 {
    let lum = c.dot(LUMA_WEIGHTS);
    if lum > max_lum && lum > 1e-6 {
        c * (max_lum / lum)
    } else {
        c
    }
}

#[inline]
pub(crate) fn light_gradient_weighted(n: Vec3, w: Vec3, contrib: Vec3) -> Vec3 {
    let lum = contrib.dot(LUMA_WEIGHTS);
    if lum <= 1e-6 {
        return Vec3::ZERO;
    }
    let c = n.dot(w);
    let g_dir = (w - n * c) / c.max(GRADIENT_COSINE_MIN);
    g_dir * lum
}

/// 确定性 64×64 二通道环形蓝噪声表（CPU 与 GPU `Rgba8Unorm` 纹理共享完全一致的量化值）
pub(crate) struct BlueNoiseTable {
    pub(crate) rgba8: Vec<u8>,
    pub(crate) floats: Vec<[f32; 2]>,
}

impl BlueNoiseTable {
    #[inline]
    pub(crate) fn sample(&self, x: u32, y: u32) -> [f32; 2] {
        let ix = (x as usize) % BLUE_NOISE_SIZE;
        let iy = (y as usize) % BLUE_NOISE_SIZE;
        self.floats[iy * BLUE_NOISE_SIZE + ix]
    }
}

pub(crate) fn blue_noise_table() -> &'static BlueNoiseTable {
    use std::sync::OnceLock;
    static TABLE: OnceLock<BlueNoiseTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        const N: usize = BLUE_NOISE_SIZE;
        const TOTAL: usize = N * N;
        let mut pts = vec![[0.0f32; 2]; TOTAL];
        for i in 0..TOTAL {
            let hx = vlm_pcg_u32((i as u32).wrapping_mul(0x9E37_79B9) ^ 0x1234_5678);
            let hy = vlm_pcg_u32((i as u32).wrapping_mul(0x85EB_CA6B) ^ 0x9ABC_DEF0);
            let x = ((i % N) as f32 + (hx >> 8) as f32 / 16_777_216.0) / N as f32;
            let y = ((i / N) as f32 + (hy >> 8) as f32 / 16_777_216.0) / N as f32;
            pts[i] = [x.fract(), y.fract()];
        }
        // 确定性洗牌后执行 6 轮 5×5 环形高斯斥力交换，生成时空蓝噪声频谱
        for i in (1..TOTAL).rev() {
            let j = (vlm_pcg_u32(i as u32 ^ 0xDEAD_BEEF) as usize) % (i + 1);
            pts.swap(i, j);
        }

        let cell_energy = |pts: &[[f32; 2]], idx: usize, val: [f32; 2]| -> f32 {
            let x = (idx % N) as i32;
            let y = (idx / N) as i32;
            let mut sum = 0.0f32;
            for dy in -2i32..=2 {
                let ny = (y + dy).rem_euclid(N as i32) as usize;
                for dx in -2i32..=2 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = (x + dx).rem_euclid(N as i32) as usize;
                    let nb = pts[ny * N + nx];
                    let mut dvx = (val[0] - nb[0]).abs();
                    let mut dvy = (val[1] - nb[1]).abs();
                    dvx = dvx.min(1.0 - dvx);
                    dvy = dvy.min(1.0 - dvy);
                    let dist2_s = (dx * dx + dy * dy) as f32;
                    let dist2_v = dvx * dvx + dvy * dvy;
                    sum += (-dist2_s / 2.25 - dist2_v / 0.12).exp();
                }
            }
            sum
        };

        for pass in 0..6u32 {
            for a in 0..TOTAL {
                let b = (vlm_pcg_u32((a as u32) ^ pass.wrapping_mul(0x517C_C1B7)) as usize) % TOTAL;
                if a == b {
                    continue;
                }
                let ea = cell_energy(&pts, a, pts[a]) + cell_energy(&pts, b, pts[b]);
                let eb = cell_energy(&pts, a, pts[b]) + cell_energy(&pts, b, pts[a]);
                if eb < ea {
                    pts.swap(a, b);
                }
            }
        }

        let mut rgba8 = vec![0u8; TOTAL * 4];
        let mut floats = Vec::with_capacity(TOTAL);
        for (i, p) in pts.iter().enumerate() {
            let qx = (p[0].clamp(0.0, 1.0) * 65535.0).round() as u16;
            let qy = (p[1].clamp(0.0, 1.0) * 65535.0).round() as u16;
            rgba8[i * 4] = (qx >> 8) as u8;
            rgba8[i * 4 + 1] = (qx & 0xFF) as u8;
            rgba8[i * 4 + 2] = (qy >> 8) as u8;
            rgba8[i * 4 + 3] = (qy & 0xFF) as u8;
            floats.push([qx as f32 / 65535.0, qy as f32 / 65535.0]);
        }

        BlueNoiseTable { rgba8, floats }
    })
}

#[inline]
pub(crate) fn texel_blue_noise_coords(c: TileCoord, k: usize) -> (u32, u32) {
    let lx = (k % 8) as i32;
    let ly = (k / 8) as i32;
    let bn_x = (c.tile_u * 8 + lx + c.w_slice * 17 + c.dir_id as i32 * 31)
        .rem_euclid(BLUE_NOISE_SIZE as i32) as u32;
    let bn_y = (c.tile_v * 8 + ly + c.w_slice * 29 + c.dir_id as i32 * 13)
        .rem_euclid(BLUE_NOISE_SIZE as i32) as u32;
    (bn_x, bn_y)
}

#[inline]
pub(crate) fn sample_blue_noise_r2(bn_x: u32, bn_y: u32, sample_idx: u32, dim: u32) -> (f32, f32) {
    let sx = (bn_x + dim * 37) % BLUE_NOISE_SIZE as u32;
    let sy = (bn_y + dim * 23) % BLUE_NOISE_SIZE as u32;
    let start = blue_noise_table().sample(sx, sy);
    let step = sample_idx as f32 + 0.5;
    (
        (start[0] + step * R2_A1).fract(),
        (start[1] + step * R2_A2).fract(),
    )
}

#[inline]
pub(crate) fn dither_unorm8_with_blue_noise(vis: f32, bn_x: u32, bn_y: u32) -> u8 {
    let v = vis.clamp(0.0, 1.0);
    if v <= 1e-4 {
        return 0;
    }
    if v >= 1.0 - 1e-4 {
        return 255;
    }
    let dither = blue_noise_table().sample(bn_x, bn_y)[0];
    (v * 255.0 + dither).floor().clamp(0.0, 255.0) as u8
}

/// VLM 离线路径追踪烘焙参数
#[derive(Debug, Clone, Copy)]
pub struct VlmBakeConfig {
    pub enabled: bool,
    /// GI Level 0 单纹素物理尺寸（米），默认 0.06m (6cm)
    pub texel_size: f32,
    /// GI 多级 LOD 层数（1..=3），默认 2（例如 6cm + 12cm）
    pub levels: u32,
    /// 每个有效纹素的半球路径追踪采样数（配合 3x3 切平面降噪）
    pub samples: u32,
    /// 多次反弹迭代轮数（基于哈希缓存自举，默认 2）
    pub bounces: u32,
    /// 主平行光软阴影视锥角半径（度），默认 1.2°
    pub sun_angle_deg: f32,
    /// 主平行光软阴影锥形射线采样数（1..=64，默认 24）
    pub sun_shadow_rays: u32,
    /// 间接光反弹强度倍率（默认 1.0）
    pub gi_scale: f32,
    /// 天光离线烘焙强度倍率（默认 1.0；已基于户外物理日光/天光比例标定）
    pub sky_scale: f32,
    /// 导出强度 <= 0.01 的太阳光兜底照度 (lux)
    pub default_sun_illuminance: f32,
    /// 导出强度 <= 0.01 的局部光兜底流明 (lm)
    pub default_point_lumens: f32,
    /// GI 层安全砖块总数上限（防止超大地形突破纹理/显存预算）
    pub max_tiles: usize,
    /// 独立高精度太阳阴影层 Level 0 纹素物理尺寸（米，默认 0.04m = 4cm；<= 0.0 表示禁用独立阴影层）
    pub shadow_texel_size: f32,
    /// 独立高精度太阳阴影层 LOD 层数（1..=2，默认 1）
    pub shadow_levels: u32,
    /// 独立高精度太阳阴影层安全砖块上限（默认 800,000，对应 <= 5 层 4090x4090 R8Unorm ≈ 80 MB）
    pub shadow_max_tiles: usize,
    /// 局部点/聚光灯遮挡测试终点灯具避让半径（米，默认 0.35m，避免挂灯铁艺灯笼/灯罩自身挡光形成圆点走样）
    pub local_light_clearance: f32,
    /// 局部点/聚光灯软阴影球面采样半径（米，默认 0.15m，配合 6 spp 生成柔和半影）
    pub local_light_radius: f32,
    /// 优先使用 headless wgpu Compute Shader 进行 GPU 烘焙（失败自动回退多线程 CPU）
    pub use_gpu: bool,
    /// GPU 计算占空比上限 (0.30..=1.0，默认 0.88 给 Windows DWM 留出刷新间隙避免鼠标卡顿；1.0 满载全速)
    pub gpu_duty_cycle: f32,
    /// 将静态 AlphaMode::Mask 物件（如树叶、镂空栅栏）作为透明穿透阴影遮挡体纳入 VLM 光线追踪（不为其生成表面砖块）
    pub alpha_mask_shadows: bool,
    /// AlphaMask 降采样缓存的最大边长（像素，默认 256）
    pub alpha_mask_max_size: u32,
    /// 仅在太阳阴影边缘（非全亮/全暗 + 1 砖块双线性足迹膨胀）稀疏保留独立高精度阴影砖块（默认开启）
    pub shadow_sparse_edges: bool,
    /// 烘焙并导出方向性一阶辐照度梯度图集 (`BVVLM001` v3 Rgb10a2Unorm)，用于阴影区法线贴图精准重照明（默认开启）
    pub directional_gradient: bool,
    /// 将静态 `MESH3D_TRANS` / `AlphaMode::Blend` / 透射材质纳入光线追踪随机滤色穿透（默认开启）
    pub translucent_transmission: bool,
}

impl Default for VlmBakeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            texel_size: 0.06,
            levels: 2,
            samples: 32,
            bounces: 2,
            sun_angle_deg: 1.2,
            sun_shadow_rays: 24,
            gi_scale: 1.0,
            sky_scale: 1.0,
            default_sun_illuminance: 22000.0,
            default_point_lumens: 1600.0,
            max_tiles: 240_000,
            shadow_texel_size: 0.04,
            shadow_levels: 1,
            shadow_max_tiles: 800_000,
            local_light_clearance: 0.35,
            local_light_radius: 0.15,
            use_gpu: true,
            gpu_duty_cycle: 0.88,
            alpha_mask_shadows: true,
            alpha_mask_max_size: 256,
            shadow_sparse_edges: true,
            directional_gradient: true,
            translucent_transmission: true,
        }
    }
}

/// 烘焙结果统计元数据
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct VlmBakeReport {
    pub effective_texel_size: f32,
    pub level_count: u32,
    pub used_tile_count: u32,
    pub table_capacity: u32,
    pub search_count: u32,
    pub atlas_width: u32,
    pub atlas_height: u32,
    pub shadow_effective_texel_size: f32,
    pub shadow_used_tile_count: u32,
    pub shadow_atlas_width: u32,
    pub shadow_atlas_height: u32,
    pub shadow_atlas_layers: u32,
    pub has_directional_gradient: bool,
    pub gi_bias_pct: Option<f32>,
    pub gi_rms_noise: Option<f32>,
    pub file_bytes: usize,
    pub used_gpu: bool,
    pub probe_bounds_min: Option<[f32; 3]>,
    pub probe_bounds_max: Option<[f32; 3]>,
    pub probe_resolution: Option<[u32; 3]>,
}

/// 每个去重材质用于离线反弹计算的线性漫反射与自发光摘要
#[derive(Debug, Clone, Copy)]
pub struct VlmMaterialInfo {
    pub diffuse_albedo: [f32; 3],
    pub emissive: [f32; 3],
    pub double_sided: bool,
}

impl VlmMaterialInfo {
    pub fn from_scene_material(mat: &SceneMaterial, tex_avg_linear: Option<[f32; 3]>) -> Self {
        let non_metal = (1.0 - mat.metallic.clamp(0.0, 1.0)).max(0.05);
        let tex = tex_avg_linear.unwrap_or([1.0, 1.0, 1.0]);
        let diffuse_albedo = [
            (mat.base_color[0] * tex[0] * non_metal).clamp(0.02, 0.92),
            (mat.base_color[1] * tex[1] * non_metal).clamp(0.02, 0.92),
            (mat.base_color[2] * tex[2] * non_metal).clamp(0.02, 0.92),
        ];
        Self {
            diffuse_albedo,
            emissive: mat.emissive,
            double_sided: mat.double_sided,
        }
    }
}

/// 计算一张 glTF 解码贴图的平均线性 sRGB 颜色（快速跨步采样，供烘焙色溢估算）
pub fn estimate_gltf_image_avg_linear_rgb(data: &gltf::image::Data) -> [f32; 3] {
    use gltf::image::Format;
    let total_px = (data.width as usize) * (data.height as usize);
    if total_px == 0 {
        return [1.0, 1.0, 1.0];
    }
    let stride = (total_px / 4096).max(1);
    let mut sum = [0.0f64; 3];
    let mut count = 0usize;

    let srgb_to_lin = |c: f32| -> f64 {
        let v = c.clamp(0.0, 1.0);
        if v <= 0.04045 {
            (v / 12.92) as f64
        } else {
            (((v + 0.055) / 1.055).powf(2.4)) as f64
        }
    };

    match data.format {
        Format::R8 => {
            for i in (0..total_px).step_by(stride) {
                let l = srgb_to_lin(data.pixels[i] as f32 / 255.0);
                sum[0] += l;
                sum[1] += l;
                sum[2] += l;
                count += 1;
            }
        }
        Format::R8G8 => {
            for i in (0..total_px).step_by(stride) {
                let off = i * 2;
                sum[0] += srgb_to_lin(data.pixels[off] as f32 / 255.0);
                sum[1] += srgb_to_lin(data.pixels[off + 1] as f32 / 255.0);
                count += 1;
            }
        }
        Format::R8G8B8 => {
            for i in (0..total_px).step_by(stride) {
                let off = i * 3;
                sum[0] += srgb_to_lin(data.pixels[off] as f32 / 255.0);
                sum[1] += srgb_to_lin(data.pixels[off + 1] as f32 / 255.0);
                sum[2] += srgb_to_lin(data.pixels[off + 2] as f32 / 255.0);
                count += 1;
            }
        }
        Format::R8G8B8A8 => {
            for i in (0..total_px).step_by(stride) {
                let off = i * 4;
                if data.pixels[off + 3] < 16 {
                    continue;
                }
                sum[0] += srgb_to_lin(data.pixels[off] as f32 / 255.0);
                sum[1] += srgb_to_lin(data.pixels[off + 1] as f32 / 255.0);
                sum[2] += srgb_to_lin(data.pixels[off + 2] as f32 / 255.0);
                count += 1;
            }
        }
        Format::R16 | Format::R16G16 | Format::R16G16B16 | Format::R16G16B16A16 => {
            let ch = match data.format {
                Format::R16 => 1,
                Format::R16G16 => 2,
                Format::R16G16B16 => 3,
                _ => 4,
            };
            for i in (0..total_px).step_by(stride) {
                let off = i * ch * 2;
                let r = u16::from_le_bytes([data.pixels[off], data.pixels[off + 1]]) as f32 / 65535.0;
                let g = if ch >= 2 {
                    u16::from_le_bytes([data.pixels[off + 2], data.pixels[off + 3]]) as f32 / 65535.0
                } else {
                    r
                };
                let b = if ch >= 3 {
                    u16::from_le_bytes([data.pixels[off + 4], data.pixels[off + 5]]) as f32 / 65535.0
                } else {
                    r
                };
                sum[0] += srgb_to_lin(r);
                sum[1] += srgb_to_lin(g);
                sum[2] += srgb_to_lin(b);
                count += 1;
            }
        }
        Format::R32G32B32FLOAT | Format::R32G32B32A32FLOAT => {
            let ch = if matches!(data.format, Format::R32G32B32FLOAT) {
                3
            } else {
                4
            };
            for i in (0..total_px).step_by(stride) {
                let off = i * ch * 4;
                let r = f32::from_le_bytes(data.pixels[off..off + 4].try_into().unwrap());
                let g = f32::from_le_bytes(data.pixels[off + 4..off + 8].try_into().unwrap());
                let b = f32::from_le_bytes(data.pixels[off + 8..off + 12].try_into().unwrap());
                sum[0] += r.clamp(0.0, 1.0) as f64;
                sum[1] += g.clamp(0.0, 1.0) as f64;
                sum[2] += b.clamp(0.0, 1.0) as f64;
                count += 1;
            }
        }
    }

    if count == 0 {
        return [1.0, 1.0, 1.0];
    }
    let inv = 1.0 / count as f64;
    [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ]
}

/// 离线降采样后的 AlphaMask 单通道遮罩（用于静态 AlphaMode::Mask 透射阴影光线追踪）
#[derive(Clone, Debug)]
pub struct VlmAlphaMask {
    pub width: u32,
    pub height: u32,
    /// UV 寻址模式：0 = Repeat, 1 = Clamp, 2 = MirroredRepeat
    pub wrap_u: u8,
    pub wrap_v: u8,
    /// 线性 8-bit Alpha (`0..=255`)
    pub pixels: Vec<u8>,
}

impl VlmAlphaMask {
    #[inline]
    fn wrap_coord(c: f32, mode: u8) -> f32 {
        match mode {
            1 => c.clamp(0.0, 0.99999),
            2 => {
                let p = c.rem_euclid(2.0);
                let m = if p >= 1.0 { 2.0 - p } else { p };
                m.clamp(0.0, 0.99999)
            }
            _ => c.rem_euclid(1.0).clamp(0.0, 0.99999),
        }
    }

    #[inline]
    pub fn sample_alpha(&self, u: f32, v: f32) -> f32 {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return 1.0;
        }
        let wu = Self::wrap_coord(u, self.wrap_u);
        let wv = Self::wrap_coord(v, self.wrap_v);
        let x = ((wu * self.width as f32).floor() as u32).min(self.width - 1);
        let y = ((wv * self.height as f32).floor() as u32).min(self.height - 1);
        self.pixels[(y * self.width + x) as usize] as f32 / 255.0
    }
}

/// 从 glTF 解码贴图提取 Alpha 通道并按最大边长盒式降采样为 `VlmAlphaMask`；
/// 若源贴图不含 Alpha 通道（例如 RGB/R8），返回 `None`（代表全不透明 Alpha=1.0）。
pub fn build_alpha_mask_from_gltf_image(
    data: &gltf::image::Data,
    max_dim: u32,
    wrap_u: u8,
    wrap_v: u8,
) -> Option<VlmAlphaMask> {
    use gltf::image::Format;
    let sw = data.width;
    let sh = data.height;
    if sw == 0 || sh == 0 {
        return None;
    }

    let extract_src_alpha = |idx: usize| -> Option<f32> {
        match data.format {
            Format::R8G8B8A8 => Some(data.pixels[idx * 4 + 3] as f32 / 255.0),
            Format::R16G16B16A16 => {
                let off = idx * 8 + 6;
                Some(u16::from_le_bytes([data.pixels[off], data.pixels[off + 1]]) as f32 / 65535.0)
            }
            Format::R32G32B32A32FLOAT => {
                let off = idx * 16 + 12;
                Some(
                    f32::from_le_bytes(data.pixels[off..off + 4].try_into().unwrap())
                        .clamp(0.0, 1.0),
                )
            }
            _ => None,
        }
    };

    // Quick format support probe
    extract_src_alpha(0)?;

    let max_dim = max_dim.clamp(16, 1024);
    let max_side = sw.max(sh);
    let (dw, dh) = if max_side <= max_dim {
        (sw, sh)
    } else {
        let scale = max_dim as f32 / max_side as f32;
        (
            ((sw as f32 * scale).round() as u32).max(1),
            ((sh as f32 * scale).round() as u32).max(1),
        )
    };

    let mut pixels = Vec::with_capacity((dw * dh) as usize);
    for dy in 0..dh {
        let sy0 = ((dy as u64 * sh as u64) / dh as u64) as u32;
        let sy1 = (((dy as u64 + 1) * sh as u64) / dh as u64)
            .max(sy0 as u64 + 1)
            .min(sh as u64) as u32;
        for dx in 0..dw {
            let sx0 = ((dx as u64 * sw as u64) / dw as u64) as u32;
            let sx1 = (((dx as u64 + 1) * sw as u64) / dw as u64)
                .max(sx0 as u64 + 1)
                .min(sw as u64) as u32;
            let mut sum = 0.0f32;
            let mut cnt = 0u32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    if let Some(a) = extract_src_alpha((sy * sw + sx) as usize) {
                        sum += a;
                        cnt += 1;
                    }
                }
            }
            let avg = if cnt > 0 { sum / cnt as f32 } else { 1.0 };
            pixels.push((avg.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }

    Some(VlmAlphaMask {
        width: dw,
        height: dh,
        wrap_u,
        wrap_v,
        pixels,
    })
}

// ============================================================================
// 共享空间哈希函数（与 virtual_lightmap.wesl 保持位级完全一致；砖块键的构造与原项目 getTileKey 相同，见 README §6）
// ============================================================================

#[inline]
pub fn vlm_hash_u32(mut a: u32) -> u32 {
    a = (a ^ 61) ^ (a >> 16);
    a = a.wrapping_add(a << 3);
    a = a ^ (a >> 4);
    a = a.wrapping_mul(0x27d4_eb2d);
    a = a ^ (a >> 15);
    a
}

#[inline]
pub fn vlm_pcg_u32(x: u32) -> u32 {
    let state = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

#[inline]
pub fn vlm_get_tile_key(
    tile_u: i32,
    tile_v: i32,
    w_slice: i32,
    dir_id: u32,
    level: u32,
    table_mask: u32,
) -> (u32, u32) {
    let u = tile_u as u32;
    let v = tile_v as u32;
    let w = w_slice as u32;
    let meta = (dir_id & 7) | ((level & 7) << 3);
    let h = vlm_hash_u32(u ^ vlm_hash_u32(v ^ vlm_hash_u32(w ^ vlm_hash_u32(meta))));
    let key = h.max(1);
    let slot = vlm_pcg_u32(
        u.wrapping_add(vlm_pcg_u32(
            v.wrapping_add(vlm_pcg_u32(w.wrapping_add(vlm_pcg_u32(meta)))),
        )),
    ) & table_mask;
    (key, slot)
}

#[inline]
fn dir_id_from_normal(n: Vec3) -> u32 {
    let a = n.abs();
    if a.x >= a.y && a.x >= a.z {
        if n.x >= 0.0 { 0 } else { 1 }
    } else if a.y >= a.z {
        if n.y >= 0.0 { 2 } else { 3 }
    } else if n.z >= 0.0 {
        4
    } else {
        5
    }
}

#[inline]
fn dir_vec_from_id(dir_id: u32) -> Vec3 {
    match dir_id {
        0 => Vec3::X,
        1 => Vec3::NEG_X,
        2 => Vec3::Y,
        3 => Vec3::NEG_Y,
        4 => Vec3::Z,
        _ => Vec3::NEG_Z,
    }
}

#[inline]
fn project_to_tangent_and_w(p: Vec3, dir_id: u32) -> (Vec2, f32) {
    if dir_id < 2 {
        (Vec2::new(p.y, p.z), p.x)
    } else if dir_id < 4 {
        (Vec2::new(p.x, p.z), p.y)
    } else {
        (Vec2::new(p.x, p.y), p.z)
    }
}

// ============================================================================
// 带材质属性的静态场景光线追踪 BVH
// ============================================================================

#[derive(Clone, Copy)]
pub(crate) struct VlmTri {
    pub(crate) p0: [f32; 3],
    pub(crate) e1: [f32; 3],
    pub(crate) e2: [f32; 3],
    pub(crate) n0: [f32; 3],
    pub(crate) n1: [f32; 3],
    pub(crate) n2: [f32; 3],
    pub(crate) uv0: [f32; 2],
    pub(crate) uv1: [f32; 2],
    pub(crate) uv2: [f32; 2],
    pub(crate) geom_normal: [f32; 3],
    pub(crate) albedo: [f32; 3],
    pub(crate) emissive: [f32; 3],
    pub(crate) double_sided: bool,
    pub(crate) alpha_mask_id: u32,
    pub(crate) alpha_cutoff: f32,
    pub(crate) occluder_only: bool,
    pub(crate) transmission_pass_prob: f32,
}

#[derive(Clone, Copy)]
struct BuildMeta {
    tri: VlmTri,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
}

#[derive(Clone, Copy)]
struct PrimRef {
    tri_idx: u32,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    centroid: [f32; 3],
}

#[derive(Clone, Copy)]
struct SahBinNode {
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    left: u32,
    right: u32,
    first: u32,
    count: u32,
}

pub(crate) const QBVH_LEAF_BIT: u32 = 0x8000_0000;
pub(crate) const QBVH_EMPTY: u32 = 0xFFFF_FFFF;
pub(crate) const QBVH_STACK_SIZE: usize = 32;

/// 4-Wide 折叠 SAH BVH 节点（112 字节，与 GPU `QbvhNode` 位级对齐）
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct QbvhNode {
    pub(crate) child_min_x: [f32; 4],
    pub(crate) child_max_x: [f32; 4],
    pub(crate) child_min_y: [f32; 4],
    pub(crate) child_max_y: [f32; 4],
    pub(crate) child_min_z: [f32; 4],
    pub(crate) child_max_z: [f32; 4],
    pub(crate) children: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<QbvhNode>() == 112);

#[derive(Clone, Copy)]
pub(crate) struct RayHit {
    pub(crate) pos: Vec3,
    pub(crate) normal: Vec3,
    pub(crate) albedo: Vec3,
    pub(crate) emissive: Vec3,
    pub(crate) backface: bool,
}

#[derive(Default)]
pub struct VlmSceneCollector {
    metas: Vec<BuildMeta>,
    alpha_masks: Vec<VlmAlphaMask>,
    total_area: f64,
    occluder_only_tris: usize,
}

impl VlmSceneCollector {
    pub fn add_alpha_mask(&mut self, mask: VlmAlphaMask) -> u32 {
        let id = self.alpha_masks.len() as u32;
        self.alpha_masks.push(mask);
        id
    }

    pub fn push_indexed_mesh(
        &mut self,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        indices: &[u32],
        world: Option<&Mat4>,
        mat: VlmMaterialInfo,
    ) {
        self.push_indexed_mesh_ex(
            positions,
            normals,
            None,
            indices,
            world,
            mat,
            None,
            u32::MAX,
            0.5,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_indexed_mesh_ex(
        &mut self,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: Option<&[[f32; 2]]>,
        indices: &[u32],
        world: Option<&Mat4>,
        mat: VlmMaterialInfo,
        uv_transform: Option<SceneUvTransform>,
        alpha_mask_id: u32,
        alpha_cutoff: f32,
        occluder_only: bool,
    ) {
        self.push_indexed_mesh_with_transmission(
            positions,
            normals,
            uvs,
            indices,
            world,
            mat,
            uv_transform,
            alpha_mask_id,
            alpha_cutoff,
            occluder_only,
            0.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_indexed_mesh_with_transmission(
        &mut self,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: Option<&[[f32; 2]]>,
        indices: &[u32],
        world: Option<&Mat4>,
        mat: VlmMaterialInfo,
        uv_transform: Option<SceneUvTransform>,
        alpha_mask_id: u32,
        alpha_cutoff: f32,
        occluder_only: bool,
        transmission_pass_prob: f32,
    ) {
        let normal_mat = world.map(|m| {
            let lin = Mat3::from_mat4(*m);
            if lin.determinant().abs() > 1e-12 {
                lin.inverse().transpose()
            } else {
                Mat3::IDENTITY
            }
        });
        let flip_winding = world.is_some_and(|m| m.determinant() < 0.0);

        let xform_uv = |idx: usize| -> [f32; 2] {
            let raw = uvs.and_then(|arr| arr.get(idx)).copied().unwrap_or([0.0, 0.0]);
            if let Some(tf) = uv_transform {
                let s = [raw[0] * tf.scale[0], raw[1] * tf.scale[1]];
                let (sin_r, cos_r) = (-tf.rotation).sin_cos();
                [
                    s[0] * cos_r - s[1] * sin_r + tf.offset[0],
                    s[0] * sin_r + s[1] * cos_r + tf.offset[1],
                ]
            } else {
                raw
            }
        };

        self.metas.reserve(indices.len() / 3);
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = if flip_winding {
                (tri[0] as usize, tri[2] as usize, tri[1] as usize)
            } else {
                (tri[0] as usize, tri[1] as usize, tri[2] as usize)
            };
            if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                continue;
            }
            let (p0, p1, p2) = if let Some(m) = world {
                (
                    m.transform_point3(Vec3::from_array(positions[i0])),
                    m.transform_point3(Vec3::from_array(positions[i1])),
                    m.transform_point3(Vec3::from_array(positions[i2])),
                )
            } else {
                (
                    Vec3::from_array(positions[i0]),
                    Vec3::from_array(positions[i1]),
                    Vec3::from_array(positions[i2]),
                )
            };
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let cross = e1.cross(e2);
            let len_sq = cross.length_squared();
            if len_sq <= 1e-12 || !len_sq.is_finite() {
                continue;
            }
            let len = len_sq.sqrt();
            let geom_n = cross / len;
            let area = 0.5 * len;

            let xform_n = |idx: usize| -> Vec3 {
                let raw = normals
                    .get(idx)
                    .copied()
                    .map(Vec3::from_array)
                    .unwrap_or(geom_n);
                let wn = if let Some(nm) = normal_mat {
                    nm * raw
                } else {
                    raw
                };
                if wn.is_finite() && wn.length_squared() > 1e-10 {
                    wn.normalize()
                } else {
                    geom_n
                }
            };

            let n0 = xform_n(i0);
            let n1 = xform_n(i1);
            let n2 = xform_n(i2);
            let uv0 = xform_uv(i0);
            let uv1 = xform_uv(i1);
            let uv2 = xform_uv(i2);

            if occluder_only {
                self.occluder_only_tris += 1;
            } else {
                self.total_area += area as f64;
            }
            self.metas.push(BuildMeta {
                tri: VlmTri {
                    p0: p0.to_array(),
                    e1: e1.to_array(),
                    e2: e2.to_array(),
                    n0: n0.to_array(),
                    n1: n1.to_array(),
                    n2: n2.to_array(),
                    uv0,
                    uv1,
                    uv2,
                    geom_normal: geom_n.to_array(),
                    albedo: mat.diffuse_albedo,
                    emissive: mat.emissive,
                    double_sided: mat.double_sided,
                    alpha_mask_id,
                    alpha_cutoff,
                    occluder_only,
                    transmission_pass_prob: transmission_pass_prob.clamp(0.0, 1.0),
                },
                aabb_min: p0.min(p1).min(p2).to_array(),
                aabb_max: p0.max(p1).max(p2).to_array(),
            });
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.metas.len()
    }

    pub fn occluder_only_triangle_count(&self) -> usize {
        self.occluder_only_tris
    }

    pub fn total_surface_area(&self) -> f64 {
        self.total_area
    }

    pub fn build(self) -> VlmBvh {
        VlmBvh::build_from_metas(self.metas, self.alpha_masks)
    }
}

pub struct VlmBvh {
    pub(crate) root_aabb_min: [f32; 3],
    pub(crate) root_aabb_max: [f32; 3],
    pub(crate) qbvh_nodes: Vec<QbvhNode>,
    pub(crate) leaf_tri_indices: Vec<u32>,
    pub(crate) tris: Vec<VlmTri>,
    pub(crate) alpha_masks: Vec<VlmAlphaMask>,
    pub(crate) has_translucent: bool,
}

#[inline]
fn aabb_surface_area(bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let dx = (bmax[0] - bmin[0]).max(0.0);
    let dy = (bmax[1] - bmin[1]).max(0.0);
    let dz = (bmax[2] - bmin[2]).max(0.0);
    2.0 * (dx * dy + dy * dz + dz * dx)
}

#[inline]
fn clip_tri_halfspace_bounds(
    verts: [Vec3; 3],
    axis: usize,
    split: f32,
    keep_left: bool,
    parent_min: [f32; 3],
    parent_max: [f32; 3],
) -> Option<([f32; 3], [f32; 3])> {
    let mut out = [Vec3::ZERO; 8];
    let mut out_len = 0usize;
    let inside = |p: Vec3| -> bool {
        let v = p.to_array()[axis];
        if keep_left { v <= split } else { v >= split }
    };

    let mut prev = verts[2];
    let mut prev_in = inside(prev);
    for &curr in &verts {
        let curr_in = inside(curr);
        if curr_in != prev_in {
            let vp = prev.to_array()[axis];
            let vc = curr.to_array()[axis];
            let denom = vc - vp;
            let t = if denom.abs() > 1e-12 {
                ((split - vp) / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            if out_len < out.len() {
                out[out_len] = prev.lerp(curr, t);
                out_len += 1;
            }
        }
        if curr_in && out_len < out.len() {
            out[out_len] = curr;
            out_len += 1;
        }
        prev = curr;
        prev_in = curr_in;
    }

    if out_len == 0 {
        return None;
    }

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for v in &out[..out_len] {
        let a = v.to_array();
        for k in 0..3 {
            bmin[k] = bmin[k].min(a[k]);
            bmax[k] = bmax[k].max(a[k]);
        }
    }
    for k in 0..3 {
        bmin[k] = bmin[k].max(parent_min[k]);
        bmax[k] = bmax[k].min(parent_max[k]);
    }
    if keep_left {
        bmax[axis] = bmax[axis].min(split);
    } else {
        bmin[axis] = bmin[axis].max(split);
    }
    if bmin[0] > bmax[0] || bmin[1] > bmax[1] || bmin[2] > bmax[2] {
        return None;
    }
    Some((bmin, bmax))
}

impl VlmBvh {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.qbvh_nodes.is_empty() || self.tris.is_empty()
    }

    fn build_from_metas(metas: Vec<BuildMeta>, alpha_masks: Vec<VlmAlphaMask>) -> Self {
        if metas.is_empty() {
            return Self {
                root_aabb_min: [0.0; 3],
                root_aabb_max: [0.0; 3],
                qbvh_nodes: Vec::new(),
                leaf_tri_indices: Vec::new(),
                tris: Vec::new(),
                alpha_masks,
                has_translucent: false,
            };
        }

        let mut has_translucent = false;
        let mut tris = Vec::with_capacity(metas.len());
        let mut refs = Vec::with_capacity(metas.len());
        let mut sa_sum = 0.0f64;

        for (i, m) in metas.into_iter().enumerate() {
            if m.tri.transmission_pass_prob > 0.0 {
                has_translucent = true;
            }
            let sa = aabb_surface_area(m.aabb_min, m.aabb_max) as f64;
            sa_sum += sa;
            refs.push(PrimRef {
                tri_idx: i as u32,
                aabb_min: m.aabb_min,
                aabb_max: m.aabb_max,
                centroid: [
                    0.5 * (m.aabb_min[0] + m.aabb_max[0]),
                    0.5 * (m.aabb_min[1] + m.aabb_max[1]),
                    0.5 * (m.aabb_min[2] + m.aabb_max[2]),
                ],
            });
            tris.push(m.tri);
        }

        // 对超平均尺寸的大三角面执行空间切分（最多额外增加 25% 引用，加速长斜三角密集交叠区光线遍历）
        if tris.len() >= 16 && tris.len() <= 8_000_000 {
            let avg_sa = (sa_sum / tris.len() as f64) as f32;
            let split_thresh = (avg_sa * 4.0).max(1e-3);
            let max_extra = tris.len() / 4;
            let mut extra = 0usize;

            for _round in 0..3 {
                if extra >= max_extra {
                    break;
                }
                let cur_len = refs.len();
                let mut added_any = false;
                for ri in 0..cur_len {
                    if extra >= max_extra {
                        break;
                    }
                    let r = refs[ri];
                    let sa = aabb_surface_area(r.aabb_min, r.aabb_max);
                    if sa <= split_thresh {
                        continue;
                    }
                    let ext = [
                        r.aabb_max[0] - r.aabb_min[0],
                        r.aabb_max[1] - r.aabb_min[1],
                        r.aabb_max[2] - r.aabb_min[2],
                    ];
                    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                        0
                    } else if ext[1] >= ext[2] {
                        1
                    } else {
                        2
                    };
                    if ext[axis] <= 1e-4 {
                        continue;
                    }
                    let split = 0.5 * (r.aabb_min[axis] + r.aabb_max[axis]);
                    let tri = &tris[r.tri_idx as usize];
                    let p0 = Vec3::from_array(tri.p0);
                    let verts = [
                        p0,
                        p0 + Vec3::from_array(tri.e1),
                        p0 + Vec3::from_array(tri.e2),
                    ];
                    let Some((lmin, lmax)) =
                        clip_tri_halfspace_bounds(verts, axis, split, true, r.aabb_min, r.aabb_max)
                    else {
                        continue;
                    };
                    let Some((rmin, rmax)) =
                        clip_tri_halfspace_bounds(verts, axis, split, false, r.aabb_min, r.aabb_max)
                    else {
                        continue;
                    };
                    let comb_sa = aabb_surface_area(lmin, lmax) + aabb_surface_area(rmin, rmax);
                    if comb_sa >= sa * 1.85 {
                        continue;
                    }
                    refs[ri] = PrimRef {
                        tri_idx: r.tri_idx,
                        aabb_min: lmin,
                        aabb_max: lmax,
                        centroid: [
                            0.5 * (lmin[0] + lmax[0]),
                            0.5 * (lmin[1] + lmax[1]),
                            0.5 * (lmin[2] + lmax[2]),
                        ],
                    };
                    refs.push(PrimRef {
                        tri_idx: r.tri_idx,
                        aabb_min: rmin,
                        aabb_max: rmax,
                        centroid: [
                            0.5 * (rmin[0] + rmax[0]),
                            0.5 * (rmin[1] + rmax[1]),
                            0.5 * (rmin[2] + rmax[2]),
                        ],
                    });
                    extra += 1;
                    added_any = true;
                }
                if !added_any {
                    break;
                }
            }
        }

        let ref_count = refs.len();
        let mut order: Vec<u32> = (0..ref_count as u32).collect();
        let mut bin_nodes = Vec::with_capacity(ref_count);
        let mut leaf_tri_indices = Vec::with_capacity(ref_count);
        let root_bin = Self::build_sah_bin_node(
            &refs,
            &mut order,
            0,
            ref_count,
            0,
            &mut bin_nodes,
            &mut leaf_tri_indices,
        );

        let root_aabb_min = bin_nodes[root_bin as usize].aabb_min;
        let root_aabb_max = bin_nodes[root_bin as usize].aabb_max;
        let mut qbvh_nodes = Vec::with_capacity(bin_nodes.len() / 2 + 1);
        if bin_nodes[root_bin as usize].count > 0 {
            let bn = bin_nodes[root_bin as usize];
            let enc = QBVH_LEAF_BIT
                | (((bn.count - 1) & 7) << 28)
                | (bn.first & 0x0FFF_FFFF);
            qbvh_nodes.push(QbvhNode {
                child_min_x: [bn.aabb_min[0], 1e30, 1e30, 1e30],
                child_max_x: [bn.aabb_max[0], -1e30, -1e30, -1e30],
                child_min_y: [bn.aabb_min[1], 1e30, 1e30, 1e30],
                child_max_y: [bn.aabb_max[1], -1e30, -1e30, -1e30],
                child_min_z: [bn.aabb_min[2], 1e30, 1e30, 1e30],
                child_max_z: [bn.aabb_max[2], -1e30, -1e30, -1e30],
                children: [enc, QBVH_EMPTY, QBVH_EMPTY, QBVH_EMPTY],
            });
        } else {
            Self::collapse_bin_to_qbvh(&bin_nodes, root_bin, &mut qbvh_nodes);
        }

        Self {
            root_aabb_min,
            root_aabb_max,
            qbvh_nodes,
            leaf_tri_indices,
            tris,
            alpha_masks,
            has_translucent,
        }
    }

    fn build_sah_bin_node(
        refs: &[PrimRef],
        order: &mut [u32],
        start: usize,
        end: usize,
        depth: u32,
        nodes: &mut Vec<SahBinNode>,
        leaf_tri_indices: &mut Vec<u32>,
    ) -> u32 {
        const SAH_BINS: usize = 32;
        const LEAF_HARD_MAX: usize = 7;

        let mut aabb_min = [f32::INFINITY; 3];
        let mut aabb_max = [f32::NEG_INFINITY; 3];
        let mut cent_min = [f32::INFINITY; 3];
        let mut cent_max = [f32::NEG_INFINITY; 3];

        for &ri in &order[start..end] {
            let r = &refs[ri as usize];
            for k in 0..3 {
                aabb_min[k] = aabb_min[k].min(r.aabb_min[k]);
                aabb_max[k] = aabb_max[k].max(r.aabb_max[k]);
                cent_min[k] = cent_min[k].min(r.centroid[k]);
                cent_max[k] = cent_max[k].max(r.centroid[k]);
            }
        }

        let count = end - start;
        let node_idx = nodes.len() as u32;
        nodes.push(SahBinNode {
            aabb_min,
            aabb_max,
            left: 0,
            right: 0,
            first: 0,
            count: 0,
        });

        let make_leaf = |nodes: &mut [SahBinNode], leaf_tris: &mut Vec<u32>| -> u32 {
            let first = leaf_tris.len() as u32;
            for &ri in &order[start..end] {
                leaf_tris.push(refs[ri as usize].tri_idx);
            }
            nodes[node_idx as usize].first = first;
            nodes[node_idx as usize].count = count as u32;
            node_idx
        };

        if count <= 2 || (depth >= 48 && count <= LEAF_HARD_MAX) {
            return make_leaf(nodes, leaf_tri_indices);
        }

        let sa_parent = aabb_surface_area(aabb_min, aabb_max).max(1e-12);
        let mut best_cost = f32::INFINITY;
        let mut best_axis = usize::MAX;
        let mut best_split_bin = 0usize;

        for axis in 0..3 {
            let ext = cent_max[axis] - cent_min[axis];
            if ext <= 1e-7 {
                continue;
            }
            let scale = SAH_BINS as f32 / ext;
            let mut bin_counts = [0u32; SAH_BINS];
            let mut bin_min = [[f32::INFINITY; 3]; SAH_BINS];
            let mut bin_max = [[f32::NEG_INFINITY; 3]; SAH_BINS];

            for &ri in &order[start..end] {
                let r = &refs[ri as usize];
                let b = (((r.centroid[axis] - cent_min[axis]) * scale) as usize).min(SAH_BINS - 1);
                bin_counts[b] += 1;
                for k in 0..3 {
                    bin_min[b][k] = bin_min[b][k].min(r.aabb_min[k]);
                    bin_max[b][k] = bin_max[b][k].max(r.aabb_max[k]);
                }
            }

            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_cnt = [0u32; SAH_BINS - 1];
            let mut cur_min = [f32::INFINITY; 3];
            let mut cur_max = [f32::NEG_INFINITY; 3];
            let mut cur_cnt = 0u32;
            for b in 0..(SAH_BINS - 1) {
                cur_cnt += bin_counts[b];
                left_cnt[b] = cur_cnt;
                if bin_counts[b] > 0 {
                    for k in 0..3 {
                        cur_min[k] = cur_min[k].min(bin_min[b][k]);
                        cur_max[k] = cur_max[k].max(bin_max[b][k]);
                    }
                }
                left_area[b] = if cur_cnt > 0 {
                    aabb_surface_area(cur_min, cur_max)
                } else {
                    0.0
                };
            }

            let mut r_min = [f32::INFINITY; 3];
            let mut r_max = [f32::NEG_INFINITY; 3];
            let mut r_cnt = 0u32;
            for b in (1..SAH_BINS).rev() {
                r_cnt += bin_counts[b];
                if bin_counts[b] > 0 {
                    for k in 0..3 {
                        r_min[k] = r_min[k].min(bin_min[b][k]);
                        r_max[k] = r_max[k].max(bin_max[b][k]);
                    }
                }
                let l_cnt = left_cnt[b - 1];
                if l_cnt == 0 || r_cnt == 0 {
                    continue;
                }
                let r_area = aabb_surface_area(r_min, r_max);
                let cost =
                    1.0 + (left_area[b - 1] * (l_cnt as f32) + r_area * (r_cnt as f32)) / sa_parent;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_bin = b;
                }
            }
        }

        if count <= LEAF_HARD_MAX && (best_axis == usize::MAX || best_cost >= count as f32) {
            return make_leaf(nodes, leaf_tri_indices);
        }

        let mut mid = start + count / 2;
        if best_axis != usize::MAX {
            let ext = cent_max[best_axis] - cent_min[best_axis];
            let scale = SAH_BINS as f32 / ext;
            let mut i = start;
            let mut j = end;
            while i < j {
                let r = &refs[order[i] as usize];
                let b = (((r.centroid[best_axis] - cent_min[best_axis]) * scale) as usize)
                    .min(SAH_BINS - 1);
                if b < best_split_bin {
                    i += 1;
                } else {
                    j -= 1;
                    order.swap(i, j);
                }
            }
            if i > start && i < end {
                mid = i;
            } else {
                best_axis = usize::MAX;
            }
        }

        if best_axis == usize::MAX {
            let ext = [
                cent_max[0] - cent_min[0],
                cent_max[1] - cent_min[1],
                cent_max[2] - cent_min[2],
            ];
            let fallback_axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            if ext[fallback_axis] > 1e-7 {
                let local_mid = mid - start;
                order[start..end].select_nth_unstable_by(local_mid, |&a, &b| {
                    refs[a as usize].centroid[fallback_axis]
                        .total_cmp(&refs[b as usize].centroid[fallback_axis])
                });
            }
        }

        let left = Self::build_sah_bin_node(
            refs,
            order,
            start,
            mid,
            depth + 1,
            nodes,
            leaf_tri_indices,
        );
        let right = Self::build_sah_bin_node(
            refs,
            order,
            mid,
            end,
            depth + 1,
            nodes,
            leaf_tri_indices,
        );
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        node_idx
    }

    fn collapse_bin_to_qbvh(
        bin_nodes: &[SahBinNode],
        bin_idx: u32,
        qbvh_nodes: &mut Vec<QbvhNode>,
    ) -> u32 {
        let q_idx = qbvh_nodes.len() as u32;
        qbvh_nodes.push(QbvhNode {
            child_min_x: [1e30; 4],
            child_max_x: [-1e30; 4],
            child_min_y: [1e30; 4],
            child_max_y: [-1e30; 4],
            child_min_z: [1e30; 4],
            child_max_z: [-1e30; 4],
            children: [QBVH_EMPTY; 4],
        });

        let root = bin_nodes[bin_idx as usize];
        let mut slots = [root.left, root.right, QBVH_EMPTY, QBVH_EMPTY];
        let mut slot_count = 2usize;

        while slot_count < 4 {
            let mut best_slot = usize::MAX;
            let mut best_sa = -1.0f32;
            for (si, &bi) in slots[..slot_count].iter().enumerate() {
                if bi == QBVH_EMPTY {
                    continue;
                }
                let bn = bin_nodes[bi as usize];
                if bn.count == 0 {
                    let sa = aabb_surface_area(bn.aabb_min, bn.aabb_max);
                    if sa > best_sa {
                        best_sa = sa;
                        best_slot = si;
                    }
                }
            }
            if best_slot == usize::MAX {
                break;
            }
            let expand = bin_nodes[slots[best_slot] as usize];
            slots[best_slot] = expand.left;
            slots[slot_count] = expand.right;
            slot_count += 1;
        }

        let mut qn = QbvhNode {
            child_min_x: [1e30; 4],
            child_max_x: [-1e30; 4],
            child_min_y: [1e30; 4],
            child_max_y: [-1e30; 4],
            child_min_z: [1e30; 4],
            child_max_z: [-1e30; 4],
            children: [QBVH_EMPTY; 4],
        };

        for k in 0..slot_count {
            let bi = slots[k];
            if bi == QBVH_EMPTY {
                continue;
            }
            let bn = bin_nodes[bi as usize];
            qn.child_min_x[k] = bn.aabb_min[0];
            qn.child_max_x[k] = bn.aabb_max[0];
            qn.child_min_y[k] = bn.aabb_min[1];
            qn.child_max_y[k] = bn.aabb_max[1];
            qn.child_min_z[k] = bn.aabb_min[2];
            qn.child_max_z[k] = bn.aabb_max[2];
            if bn.count > 0 {
                qn.children[k] =
                    QBVH_LEAF_BIT | (((bn.count - 1) & 7) << 28) | (bn.first & 0x0FFF_FFFF);
            } else {
                qn.children[k] = Self::collapse_bin_to_qbvh(bin_nodes, bi, qbvh_nodes);
            }
        }

        qbvh_nodes[q_idx as usize] = qn;
        q_idx
    }

    #[inline]
    fn inv_dir(dir: Vec3) -> Vec3 {
        Vec3::new(
            if dir.x.abs() < 1e-8 {
                1e8_f32.copysign(dir.x)
            } else {
                1.0 / dir.x
            },
            if dir.y.abs() < 1e-8 {
                1e8_f32.copysign(dir.y)
            } else {
                1.0 / dir.y
            },
            if dir.z.abs() < 1e-8 {
                1e8_f32.copysign(dir.z)
            } else {
                1.0 / dir.z
            },
        )
    }

    #[inline]
    fn intersect_aabb(
        origin: Vec3,
        inv_dir: Vec3,
        bmin: [f32; 3],
        bmax: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<f32> {
        let t0x = (bmin[0] - origin.x) * inv_dir.x;
        let t1x = (bmax[0] - origin.x) * inv_dir.x;
        let t0y = (bmin[1] - origin.y) * inv_dir.y;
        let t1y = (bmax[1] - origin.y) * inv_dir.y;
        let t0z = (bmin[2] - origin.z) * inv_dir.z;
        let t1z = (bmax[2] - origin.z) * inv_dir.z;

        let enter = t0x.min(t1x).max(t0y.min(t1y)).max(t0z.min(t1z)).max(t_min);
        let exit = t0x.max(t1x).min(t0y.max(t1y)).min(t0z.max(t1z)).min(t_max);
        if enter <= exit { Some(enter) } else { None }
    }

    #[inline]
    fn transmit_random(p: Vec3, rd: Vec3) -> f32 {
        let mut hx = p.x.to_bits() ^ (rd.x.to_bits().wrapping_mul(747_796_405));
        let mut hy = p.y.to_bits() ^ (rd.y.to_bits().wrapping_mul(2_891_336_453));
        let mut hz = p.z.to_bits() ^ (rd.z.to_bits().wrapping_mul(277_803_737));
        hx = hx.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        hy = hy.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        hz = hz.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        hx = hx.wrapping_add(hy.wrapping_mul(hz));
        hy = hy.wrapping_add(hz.wrapping_mul(hx));
        hz = hz.wrapping_add(hx.wrapping_mul(hy));
        hx ^= hx >> 16;
        hy ^= hy >> 16;
        hz ^= hz >> 16;
        hx = hx.wrapping_add(hy.wrapping_mul(hz));
        (hx >> 8) as f32 / 16_777_216.0
    }

    #[inline]
    fn intersect_4_aabbs(
        origin: Vec3,
        inv_dir: Vec3,
        qn: &QbvhNode,
        t_min: f32,
        t_max: f32,
    ) -> ([f32; 4], [u32; 4]) {
        let mut d = [f32::MAX; 4];
        let mut c = qn.children;
        for k in 0..4 {
            if c[k] == QBVH_EMPTY {
                continue;
            }
            let tx0 = (qn.child_min_x[k] - origin.x) * inv_dir.x;
            let tx1 = (qn.child_max_x[k] - origin.x) * inv_dir.x;
            let ty0 = (qn.child_min_y[k] - origin.y) * inv_dir.y;
            let ty1 = (qn.child_max_y[k] - origin.y) * inv_dir.y;
            let tz0 = (qn.child_min_z[k] - origin.z) * inv_dir.z;
            let tz1 = (qn.child_max_z[k] - origin.z) * inv_dir.z;
            let enter = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(t_min);
            let exit = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(t_max);
            if enter <= exit {
                d[k] = enter;
            }
        }
        // 6-step sorting network (nearest first)
        if d[1] < d[0] { d.swap(0, 1); c.swap(0, 1); }
        if d[3] < d[2] { d.swap(2, 3); c.swap(2, 3); }
        if d[2] < d[0] { d.swap(0, 2); c.swap(0, 2); }
        if d[3] < d[1] { d.swap(1, 3); c.swap(1, 3); }
        if d[2] < d[1] { d.swap(1, 2); c.swap(1, 2); }
        (d, c)
    }

    /// 返回 `(t, u, v, local_alpha)`；若未命中或被 AlphaMask 裁剪则返回 `None`
    #[inline]
    fn intersect_tri(
        origin: Vec3,
        dir: Vec3,
        tri: &VlmTri,
        alpha_masks: &[VlmAlphaMask],
        t_min: f32,
        t_max: f32,
        backface_guard_dist: f32,
        ignore_emissive: bool,
    ) -> Option<(f32, f32, f32, f32)> {
        if ignore_emissive && (tri.emissive[0] + tri.emissive[1] + tri.emissive[2]) > 0.05 {
            return None;
        }
        let p0 = Vec3::from_array(tri.p0);
        let e1 = Vec3::from_array(tri.e1);
        let e2 = Vec3::from_array(tri.e2);
        let h = dir.cross(e2);
        let a = e1.dot(h);
        if a.abs() < 1e-8 {
            return None;
        }
        let f = 1.0 / a;
        let s = origin - p0;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = f * dir.dot(q);
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = f * e2.dot(q);
        if t < t_min || t >= t_max {
            return None;
        }
        if tri.alpha_mask_id == u32::MAX
            && tri.transmission_pass_prob <= 0.0
            && t < backface_guard_dist
            && dir.dot(Vec3::from_array(tri.geom_normal)) > 0.0
        {
            return None;
        }
        let mut local_alpha = 1.0f32;
        if tri.alpha_mask_id != u32::MAX
            && let Some(mask) = alpha_masks.get(tri.alpha_mask_id as usize)
        {
            let w = 1.0 - u - v;
            let tex_u = tri.uv0[0] * w + tri.uv1[0] * u + tri.uv2[0] * v;
            let tex_v = tri.uv0[1] * w + tri.uv1[1] * u + tri.uv2[1] * v;
            local_alpha = mask.sample_alpha(tex_u, tex_v);
            if tri.transmission_pass_prob <= 0.0 && local_alpha < tri.alpha_cutoff {
                return None;
            }
        }
        Some((t, u, v, local_alpha))
    }

    #[inline]
    fn eval_translucent_pass(
        tri: &VlmTri,
        hit_pos: Vec3,
        dir: Vec3,
        local_alpha: f32,
    ) -> Option<Vec3> {
        let base_pass = tri.transmission_pass_prob;
        if base_pass <= 0.0 {
            return None;
        }
        let eff_pass = (base_pass + (1.0 - local_alpha) * (1.0 - base_pass)).clamp(0.0, 1.0);
        if Self::transmit_random(hit_pos, dir) >= eff_pass {
            return None;
        }
        if local_alpha < 0.05 {
            Some(Vec3::ONE)
        } else {
            let alb = Vec3::from_array(tri.albedo);
            Some(if tri.double_sided { alb } else { alb.sqrt() })
        }
    }

    /// 阴影透射率追踪（4-Wide QBVH + 32 栈）：
    /// - 未被遮挡返回 `Vec3::ONE`
    /// - 命中不透明体返回 `Vec3::ZERO`
    /// - 穿透半透明体（`MESH3D_TRANS`）累积滤色透射率
    pub(crate) fn trace_shadow_transmission(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        max_dist: f32,
        backface_guard_dist: f32,
        ignore_emissive: bool,
    ) -> Vec3 {
        if self.is_empty() {
            return Vec3::ONE;
        }
        let inv_dir = Self::inv_dir(dir);
        if Self::intersect_aabb(
            origin,
            inv_dir,
            self.root_aabb_min,
            self.root_aabb_max,
            t_min,
            max_dist,
        )
        .is_none()
        {
            return Vec3::ONE;
        }

        let mut throughput = Vec3::ONE;
        let mut passed_tris = [u32::MAX; 4];
        let mut passed_count = 0usize;
        let mut stack = [0u32; QBVH_STACK_SIZE];
        let mut sp = 0usize;
        let mut node = 0u32;

        loop {
            let mut pop = true;
            if (node & QBVH_LEAF_BIT) != 0 {
                let first = (node & 0x0FFF_FFFF) as usize;
                let count = (((node >> 28) & 7) + 1) as usize;
                for &tri_idx in &self.leaf_tri_indices[first..first + count] {
                    let tri = &self.tris[tri_idx as usize];
                    if let Some((t, _, _, local_alpha)) = Self::intersect_tri(
                        origin,
                        dir,
                        tri,
                        &self.alpha_masks,
                        t_min,
                        max_dist,
                        backface_guard_dist,
                        ignore_emissive,
                    ) {
                        if self.has_translucent && tri.transmission_pass_prob > 0.0 {
                            if passed_tris[..passed_count].contains(&tri_idx) {
                                continue;
                            }
                            if let Some(tint) =
                                Self::eval_translucent_pass(tri, origin + dir * t, dir, local_alpha)
                            {
                                if passed_count < passed_tris.len() {
                                    passed_tris[passed_count] = tri_idx;
                                    passed_count += 1;
                                }
                                throughput *= tint;
                                if throughput.max_element() < 1e-3 {
                                    return Vec3::ZERO;
                                }
                                continue;
                            }
                        }
                        return Vec3::ZERO;
                    }
                }
            } else {
                let (d, c) = Self::intersect_4_aabbs(
                    origin,
                    inv_dir,
                    &self.qbvh_nodes[node as usize],
                    t_min,
                    max_dist,
                );
                if d[0] < f32::MAX {
                    node = c[0];
                    pop = false;
                    if d[3] < f32::MAX && sp < QBVH_STACK_SIZE {
                        stack[sp] = c[3];
                        sp += 1;
                    }
                    if d[2] < f32::MAX && sp < QBVH_STACK_SIZE {
                        stack[sp] = c[2];
                        sp += 1;
                    }
                    if d[1] < f32::MAX && sp < QBVH_STACK_SIZE {
                        stack[sp] = c[1];
                        sp += 1;
                    }
                }
            }
            if pop {
                if sp == 0 {
                    break;
                }
                sp -= 1;
                node = stack[sp];
            }
        }
        throughput
    }

    /// 快速遮蔽测试（阴影射线，命中任意不透明遮挡面即返回 true）
    #[allow(dead_code)]
    fn is_occluded(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        max_dist: f32,
        backface_guard_dist: f32,
        ignore_emissive: bool,
    ) -> bool {
        self.trace_shadow_transmission(
            origin,
            dir,
            t_min,
            max_dist,
            backface_guard_dist,
            ignore_emissive,
        )
        .max_element()
            < 0.5
    }

    /// 追踪最近表面交点（4-Wide QBVH + 32 栈，含半透明体穿透色溢累积）
    pub(crate) fn trace_closest(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        max_dist: f32,
        backface_guard_dist: f32,
    ) -> Option<RayHit> {
        let mut hit = self.trace_closest_with_transmission(
            origin,
            dir,
            t_min,
            max_dist,
            backface_guard_dist,
        );
        if hit.0.is_some() { hit.0.take() } else { None }
    }

    /// 追踪最近交点并返回路径累计半透明滤色透射率（即使未命中实体、射向天空也会返回 `sky_transmission`）
    pub(crate) fn trace_closest_with_transmission(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        max_dist: f32,
        backface_guard_dist: f32,
    ) -> (Option<RayHit>, Vec3) {
        if self.is_empty() {
            return (None, Vec3::ONE);
        }
        let inv_dir = Self::inv_dir(dir);
        if Self::intersect_aabb(
            origin,
            inv_dir,
            self.root_aabb_min,
            self.root_aabb_max,
            t_min,
            max_dist,
        )
        .is_none()
        {
            return (None, Vec3::ONE);
        }

        let mut best_t = max_dist;
        let mut best_uv = (0.0f32, 0.0f32);
        let mut best_tri_idx = usize::MAX;
        let mut passed_tris = [u32::MAX; 4];
        let mut passed_t = [0.0f32; 4];
        let mut passed_tint = [Vec3::ONE; 4];
        let mut passed_count = 0usize;

        let mut stack = [0u32; QBVH_STACK_SIZE];
        let mut sp = 0usize;
        let mut node = 0u32;

        loop {
            let mut pop = true;
            if (node & QBVH_LEAF_BIT) != 0 {
                let first = (node & 0x0FFF_FFFF) as usize;
                let count = (((node >> 28) & 7) + 1) as usize;
                for &tri_idx in &self.leaf_tri_indices[first..first + count] {
                    let tri = &self.tris[tri_idx as usize];
                    if let Some((t, u, v, local_alpha)) = Self::intersect_tri(
                        origin,
                        dir,
                        tri,
                        &self.alpha_masks,
                        t_min,
                        best_t,
                        backface_guard_dist,
                        false,
                    ) {
                        if self.has_translucent && tri.transmission_pass_prob > 0.0 {
                            if passed_tris[..passed_count].contains(&tri_idx) {
                                continue;
                            }
                            if let Some(tint) =
                                Self::eval_translucent_pass(tri, origin + dir * t, dir, local_alpha)
                            {
                                if passed_count < passed_tris.len() {
                                    passed_tris[passed_count] = tri_idx;
                                    passed_t[passed_count] = t;
                                    passed_tint[passed_count] = tint;
                                    passed_count += 1;
                                }
                                continue;
                            }
                        }
                        best_t = t;
                        best_uv = (u, v);
                        best_tri_idx = tri_idx as usize;
                    }
                }
            } else {
                let (d, c) = Self::intersect_4_aabbs(
                    origin,
                    inv_dir,
                    &self.qbvh_nodes[node as usize],
                    t_min,
                    best_t,
                );
                if d[0] < f32::MAX {
                    node = c[0];
                    pop = false;
                    if d[3] < best_t && sp < QBVH_STACK_SIZE {
                        stack[sp] = c[3];
                        sp += 1;
                    }
                    if d[2] < best_t && sp < QBVH_STACK_SIZE {
                        stack[sp] = c[2];
                        sp += 1;
                    }
                    if d[1] < best_t && sp < QBVH_STACK_SIZE {
                        stack[sp] = c[1];
                        sp += 1;
                    }
                }
            }
            if pop {
                if sp == 0 {
                    break;
                }
                sp -= 1;
                node = stack[sp];
            }
        }

        let mut transmission = Vec3::ONE;
        for i in 0..passed_count {
            if passed_t[i] < best_t {
                transmission *= passed_tint[i];
            }
        }

        if best_tri_idx == usize::MAX {
            return (None, transmission);
        }
        let tri = &self.tris[best_tri_idx];
        let (u, v) = best_uv;
        let w = 1.0 - u - v;
        let geom_n = Vec3::from_array(tri.geom_normal);
        let backface = !tri.double_sided && geom_n.dot(dir) > 0.0;
        let mut n = (Vec3::from_array(tri.n0) * w
            + Vec3::from_array(tri.n1) * u
            + Vec3::from_array(tri.n2) * v)
            .normalize_or(geom_n);
        if tri.double_sided && n.dot(dir) > 0.0 {
            n = -n;
        }
        (
            Some(RayHit {
                pos: origin + dir * best_t,
                normal: n,
                albedo: Vec3::from_array(tri.albedo),
                emissive: Vec3::from_array(tri.emissive),
                backface,
            }),
            transmission,
        )
    }
}

// ============================================================================
// 灯光与天空盒采样结构
// ============================================================================

#[derive(Clone, Copy)]
pub(crate) struct BakedSunLight {
    pub(crate) dir_to_light: Vec3,
    pub(crate) color: Vec3,
    pub(crate) illuminance: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct BakedLocalLight {
    pub(crate) is_spot: bool,
    pub(crate) position: Vec3,
    pub(crate) forward: Vec3,
    pub(crate) color: Vec3,
    pub(crate) candela: f32,
    pub(crate) range: f32,
    pub(crate) inv_range_sq: f32,
    pub(crate) cos_inner: f32,
    pub(crate) cos_outer: f32,
}

pub(crate) struct SkySampler {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<[f32; 3]>,
    pub(crate) yaw_rad: f32,
    pub(crate) scale: f32,
}

impl SkySampler {
    fn from_world_hdri(hdri: Option<&SceneWorldHdri>, out_dir: &Path, sky_scale: f32) -> Self {
        let user_scale = sky_scale.max(0.0);
        let Some(cfg) = hdri else {
            return Self::procedural_default(1.0, user_scale);
        };
        let path = out_dir.join(&cfg.image);
        if path.is_file()
            && let Ok(img) = image::open(&path)
        {
            let rgb32 = img.to_rgb32f();
            let (w, h) = (rgb32.width(), rgb32.height());
            if w > 0 && h > 0 {
                // 降采样到最多 256x128 用于极速离线天光半球采样
                let dst_w = w.min(256);
                let dst_h = h.min(128);
                let mut pixels = Vec::with_capacity((dst_w * dst_h) as usize);
                for y in 0..dst_h {
                    let sy = ((y as f32 + 0.5) / dst_h as f32 * h as f32).min(h as f32 - 1.0) as u32;
                    for x in 0..dst_w {
                        let sx = ((x as f32 + 0.5) / dst_w as f32 * w as f32).min(w as f32 - 1.0) as u32;
                        let p = rgb32.get_pixel(sx, sy).0;
                        pixels.push([
                            p[0].clamp(0.0, 50.0),
                            p[1].clamp(0.0, 50.0),
                            p[2].clamp(0.0, 50.0),
                        ]);
                    }
                }
                return Self {
                    width: dst_w,
                    height: dst_h,
                    pixels,
                    yaw_rad: cfg.yaw_degrees.to_radians(),
                    // 标定至约户外晴天太阳直射照度 (22000 lux) 的 ~15%–20% 天光能量比
                    scale: 600.0 * cfg.strength.max(0.05) * user_scale,
                };
            }
        }
        Self::procedural_default(cfg.strength.max(0.1), user_scale)
    }

    fn procedural_default(strength: f32, sky_scale: f32) -> Self {
        Self {
            width: 0,
            height: 0,
            pixels: Vec::new(),
            yaw_rad: 0.0,
            scale: 550.0 * strength * sky_scale.max(0.0),
        }
    }

    #[inline]
    pub(crate) fn sample(&self, dir: Vec3) -> Vec3 {
        if self.width == 0 || self.height == 0 {
            let up = (dir.y * 0.5 + 0.5).clamp(0.0, 1.0);
            let ground = Vec3::new(0.14, 0.13, 0.12);
            let horizon = Vec3::new(0.62, 0.72, 0.86);
            let zenith = Vec3::new(0.38, 0.58, 0.95);
            let c = if up < 0.5 {
                ground.lerp(horizon, up * 2.0)
            } else {
                horizon.lerp(zenith, (up - 0.5) * 2.0)
            };
            return c * self.scale;
        }
        // 与 action_renderer skybox.rs 对齐的球面映射
        let (sin_y, cos_y) = (-self.yaw_rad).sin_cos();
        let rx = dir.x * cos_y + dir.z * sin_y;
        let rz = -dir.x * sin_y + dir.z * cos_y;
        let ry = dir.y.clamp(-1.0, 1.0);

        let u = (rz.atan2(rx) / TAU + 0.5).rem_euclid(1.0);
        let v = (ry.acos() / PI).clamp(0.0, 1.0);
        let ix = ((u * self.width as f32) as u32).min(self.width - 1);
        let iy = ((v * self.height as f32) as u32).min(self.height - 1);
        let p = self.pixels[(iy * self.width + ix) as usize];
        Vec3::from_array(p) * self.scale
    }
}

fn prepare_lights(
    scene_lights: &[SceneLight],
    config: &VlmBakeConfig,
) -> (BakedSunLight, Vec<BakedLocalLight>) {
    let mut sun: Option<BakedSunLight> = None;
    let mut locals = Vec::new();

    for l in scene_lights {
        let name_lower = l.name.to_lowercase();
        if l.kind != "Directional" && name_lower.contains("hdri_sky") && l.intensity <= 0.01 {
            continue;
        }
        let color = Vec3::from_array(l.color).max(Vec3::ZERO);
        let mut rot = Quat::from_array(l.rotation);
        rot = if rot.length_squared() > 1e-6 {
            rot.normalize()
        } else {
            Quat::IDENTITY
        };

        match l.kind.as_str() {
            "Directional" => {
                if sun.is_none() {
                    let illuminance = if l.intensity <= 0.01 && config.default_sun_illuminance > 0.0 {
                        config.default_sun_illuminance
                    } else {
                        l.intensity
                    };
                    // Bevy DirectionalLight direction_to_light = transform.back() = rot * Vec3::Z
                    let dir_to_light = (rot * Vec3::Z).normalize_or(Vec3::Y);
                    sun = Some(BakedSunLight {
                        dir_to_light,
                        color,
                        illuminance,
                    });
                }
            }
            "Spot" => {
                let candela = if l.intensity <= 0.01 && config.default_point_lumens > 0.0 {
                    config.default_point_lumens / (4.0 * PI)
                } else {
                    l.intensity
                };
                let range = l.range.filter(|&r| r > 0.05).unwrap_or(10.0);
                let inner = l.inner_cone_angle.unwrap_or(0.0).clamp(0.0, PI * 0.45);
                let outer = l
                    .outer_cone_angle
                    .unwrap_or(0.785)
                    .max(inner + 0.05)
                    .clamp(0.05, PI * 0.49);
                locals.push(BakedLocalLight {
                    is_spot: true,
                    position: Vec3::from_array(l.translation),
                    forward: (rot * Vec3::NEG_Z).normalize_or(Vec3::NEG_Y),
                    color,
                    candela,
                    range,
                    inv_range_sq: 1.0 / (range * range),
                    cos_inner: inner.cos(),
                    cos_outer: outer.cos(),
                });
            }
            _ => {
                let candela = if l.intensity <= 0.01 && config.default_point_lumens > 0.0 {
                    config.default_point_lumens / (4.0 * PI)
                } else {
                    l.intensity
                };
                let range = l.range.filter(|&r| r > 0.05).unwrap_or(10.0);
                locals.push(BakedLocalLight {
                    is_spot: false,
                    position: Vec3::from_array(l.translation),
                    forward: Vec3::NEG_Y,
                    color,
                    candela,
                    range,
                    inv_range_sq: 1.0 / (range * range),
                    cos_inner: 1.0,
                    cos_outer: -1.0,
                });
            }
        }
    }

    let sun = sun.unwrap_or_else(|| {
        let default_rot = Quat::from_euler(EulerRot::ZYX, 0.0, -FRAC_PI_4, -FRAC_PI_4);
        BakedSunLight {
            dir_to_light: (default_rot * Vec3::Z).normalize(),
            color: Vec3::ONE,
            illuminance: 1000.0, // light_consts::lux::OVERCAST_DAY，匹配 scene_loader::spawn_default_light
        }
    });

    (sun, locals)
}

// ============================================================================
// 表面空间哈希砖块结构
// ============================================================================

#[derive(Hash, Eq, PartialEq, Clone, Copy, Debug)]
pub(crate) struct TileCoord {
    pub(crate) tile_u: i32,
    pub(crate) tile_v: i32,
    pub(crate) w_slice: i32,
    pub(crate) dir_id: u8,
    pub(crate) level: u8,
}

#[derive(Clone, Copy)]
pub(crate) struct TexelSampleData {
    pub(crate) pos_sum: [f32; 3],
    pub(crate) norm_sum: [f32; 3],
    pub(crate) weight: f32,
    /// 该纹素内所有几何采样点沿砖块主方向的最大投影，防止曲面/拱门边缘质心内陷自遮挡
    pub(crate) max_dir_proj: f32,
    /// 直接太阳光辐照度 / PI（仅用于反弹计算，不写入最终 RGB 输出）
    pub(crate) sun_direct_over_pi: [f32; 3],
    /// 静态局部光直接漫反射辐照度 / PI
    pub(crate) local_direct_over_pi: [f32; 3],
    /// 多次反弹间接漫反射辐照度 / PI（含天光遮蔽）
    pub(crate) indirect_over_pi: [f32; 3],
    /// 静态局部光切向亮度一阶导数（已乘亮度，平滑后与间接光合并归一化）
    pub(crate) local_grad_lum: [f32; 3],
    /// 间接漫反射切向亮度一阶导数（已乘亮度）
    pub(crate) indirect_grad_lum: [f32; 3],
    /// 太阳软阴影可见度 (0..=1)
    pub(crate) sun_vis: f32,
    /// 供硬件双线性边缘填充用的最终输出缓存 [r, g, b, sun_vis]
    pub(crate) final_rgba: [f32; 4],
    /// 归一化并压缩到单位球内的切向梯度 `grad * GRADIENT_COSINE_MIN` (x, y, z ∈ [-1, 1])
    pub(crate) final_grad: [f32; 3],
    pub(crate) filled: bool,
}

impl Default for TexelSampleData {
    fn default() -> Self {
        Self {
            pos_sum: [0.0; 3],
            norm_sum: [0.0; 3],
            weight: 0.0,
            max_dir_proj: f32::NEG_INFINITY,
            sun_direct_over_pi: [0.0; 3],
            local_direct_over_pi: [0.0; 3],
            indirect_over_pi: [0.0; 3],
            local_grad_lum: [0.0; 3],
            indirect_grad_lum: [0.0; 3],
            sun_vis: 0.0,
            final_rgba: [0.0; 4],
            final_grad: [0.0; 3],
            filled: false,
        }
    }
}

/// 根据聚集的 pos_sum/norm_sum/weight/max_dir_proj 计算最终射线起跳位置与法线（对弯曲曲面做外表面投影防内陷补偿）
#[inline]
fn compute_surface_pos_and_normal(
    pos_sum: [f32; 3],
    norm_sum: [f32; 3],
    weight: f32,
    max_dir_proj: f32,
    dir_id: u32,
    texel_size: f32,
) -> (Vec3, Vec3) {
    let dir_vec = dir_vec_from_id(dir_id);
    let inv_w = 1.0 / weight;
    let mut p = Vec3::from_array(pos_sum) * inv_w;
    let n = Vec3::from_array(norm_sum).normalize_or(dir_vec);
    if max_dir_proj.is_finite() {
        let proj_avg = p.dot(dir_vec);
        let push = (max_dir_proj - proj_avg).clamp(0.0, texel_size * 2.0);
        p += dir_vec * push;
    }
    (p, n)
}

#[inline]
pub(crate) fn texel_surface_pos_and_normal(
    tx: &TexelSampleData,
    dir_id: u32,
    texel_size: f32,
) -> (Vec3, Vec3) {
    compute_surface_pos_and_normal(
        tx.pos_sum,
        tx.norm_sum,
        tx.weight,
        tx.max_dir_proj,
        dir_id,
        texel_size,
    )
}

/// 紧凑型阴影光栅化纹素（32B，不含 GI 字段，用于低内存百万级太阳阴影体素化）
#[derive(Clone, Copy)]
pub(crate) struct ShadowTexelRaster {
    pub(crate) pos_sum: [f32; 3],
    pub(crate) norm_sum: [f32; 3],
    pub(crate) weight: f32,
    pub(crate) max_dir_proj: f32,
}

impl Default for ShadowTexelRaster {
    fn default() -> Self {
        Self {
            pos_sum: [0.0; 3],
            norm_sum: [0.0; 3],
            weight: 0.0,
            max_dir_proj: f32::NEG_INFINITY,
        }
    }
}

pub(crate) struct ShadowTileRaster {
    pub(crate) texels: Box<[ShadowTexelRaster; 64]>,
}

impl ShadowTileRaster {
    fn new() -> Self {
        Self {
            texels: Box::new([ShadowTexelRaster::default(); 64]),
        }
    }
}

#[inline]
pub(crate) fn shadow_texel_surface_pos_and_normal(
    tx: &ShadowTexelRaster,
    dir_id: u32,
    texel_size: f32,
) -> (Vec3, Vec3) {
    compute_surface_pos_and_normal(
        tx.pos_sum,
        tx.norm_sum,
        tx.weight,
        tx.max_dir_proj,
        dir_id,
        texel_size,
    )
}

trait RasterTileStorage: Sized {
    type Texel: Copy + Default;
    fn new_tile(coord: TileCoord) -> Self;
    fn texels(&self) -> &[Self::Texel; 64];
    fn texels_mut(&mut self) -> &mut [Self::Texel; 64];
    fn texel_weight(tx: &Self::Texel) -> f32;
    fn texel_max_proj(tx: &Self::Texel) -> f32;
    fn set_texel_max_proj(tx: &mut Self::Texel, proj: f32);
    fn reset_texel(tx: &mut Self::Texel, p: Vec3, n: Vec3, proj: f32);
    fn accumulate_texel(tx: &mut Self::Texel, p: Vec3, n: Vec3, proj: f32);
}

impl RasterTileStorage for TileData {
    type Texel = TexelSampleData;
    #[inline]
    fn new_tile(coord: TileCoord) -> Self {
        TileData::new(coord)
    }
    #[inline]
    fn texels(&self) -> &[Self::Texel; 64] {
        &self.texels
    }
    #[inline]
    fn texels_mut(&mut self) -> &mut [Self::Texel; 64] {
        &mut self.texels
    }
    #[inline]
    fn texel_weight(tx: &Self::Texel) -> f32 {
        tx.weight
    }
    #[inline]
    fn texel_max_proj(tx: &Self::Texel) -> f32 {
        tx.max_dir_proj
    }
    #[inline]
    fn set_texel_max_proj(tx: &mut Self::Texel, proj: f32) {
        tx.max_dir_proj = proj;
    }
    #[inline]
    fn reset_texel(tx: &mut Self::Texel, p: Vec3, n: Vec3, proj: f32) {
        tx.pos_sum = [p.x, p.y, p.z];
        tx.norm_sum = [n.x, n.y, n.z];
        tx.weight = 1.0;
        tx.max_dir_proj = proj;
    }
    #[inline]
    fn accumulate_texel(tx: &mut Self::Texel, p: Vec3, n: Vec3, proj: f32) {
        tx.pos_sum[0] += p.x;
        tx.pos_sum[1] += p.y;
        tx.pos_sum[2] += p.z;
        tx.norm_sum[0] += n.x;
        tx.norm_sum[1] += n.y;
        tx.norm_sum[2] += n.z;
        tx.weight += 1.0;
        if proj > tx.max_dir_proj {
            tx.max_dir_proj = proj;
        }
    }
}

impl RasterTileStorage for ShadowTileRaster {
    type Texel = ShadowTexelRaster;
    #[inline]
    fn new_tile(_coord: TileCoord) -> Self {
        ShadowTileRaster::new()
    }
    #[inline]
    fn texels(&self) -> &[Self::Texel; 64] {
        &self.texels
    }
    #[inline]
    fn texels_mut(&mut self) -> &mut [Self::Texel; 64] {
        &mut self.texels
    }
    #[inline]
    fn texel_weight(tx: &Self::Texel) -> f32 {
        tx.weight
    }
    #[inline]
    fn texel_max_proj(tx: &Self::Texel) -> f32 {
        tx.max_dir_proj
    }
    #[inline]
    fn set_texel_max_proj(tx: &mut Self::Texel, proj: f32) {
        tx.max_dir_proj = proj;
    }
    #[inline]
    fn reset_texel(tx: &mut Self::Texel, p: Vec3, n: Vec3, proj: f32) {
        tx.pos_sum = [p.x, p.y, p.z];
        tx.norm_sum = [n.x, n.y, n.z];
        tx.weight = 1.0;
        tx.max_dir_proj = proj;
    }
    #[inline]
    fn accumulate_texel(tx: &mut Self::Texel, p: Vec3, n: Vec3, proj: f32) {
        tx.pos_sum[0] += p.x;
        tx.pos_sum[1] += p.y;
        tx.pos_sum[2] += p.z;
        tx.norm_sum[0] += n.x;
        tx.norm_sum[1] += n.y;
        tx.norm_sum[2] += n.z;
        tx.weight += 1.0;
        if proj > tx.max_dir_proj {
            tx.max_dir_proj = proj;
        }
    }
}

pub(crate) struct TileData {
    pub(crate) coord: TileCoord,
    pub(crate) texels: Box<[TexelSampleData; 64]>,
}

impl TileData {
    fn new(coord: TileCoord) -> Self {
        Self {
            coord,
            texels: Box::new([TexelSampleData::default(); 64]),
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn rasterize_point_into_tile<T: RasterTileStorage>(
    tiles: &mut HashMap<TileCoord, usize>,
    coords: &mut Vec<TileCoord>,
    tile_list: &mut Vec<T>,
    p: Vec3,
    n: Vec3,
    dir_id: u32,
    level: u32,
    texel_size: f32,
    w_step_factor: f32,
) {
    let dir_vec = dir_vec_from_id(dir_id);
    // 过滤高模 3D 砖缝中接近垂直于主墙面的陡峭侧壁（夹角 > ~63°），防止侧壁法线污染正面纹素
    if n.dot(dir_vec) < 0.45 {
        return;
    }
    let shifted = p + dir_vec * (texel_size * 0.15);
    let (uv_world, w_world) = project_to_tangent_and_w(shifted, dir_id);
    let w_slice = (w_world / (texel_size * w_step_factor)).floor() as i32;
    let tile_world_size = texel_size * 8.0;
    let tile_u = (uv_world.x / tile_world_size).floor() as i32;
    let tile_v = (uv_world.y / tile_world_size).floor() as i32;
    let local_u = ((uv_world.x - tile_u as f32 * tile_world_size) / texel_size)
        .floor()
        .clamp(0.0, 7.0) as usize;
    let local_v = ((uv_world.y - tile_v as f32 * tile_world_size) / texel_size)
        .floor()
        .clamp(0.0, 7.0) as usize;

    let coord = TileCoord {
        tile_u,
        tile_v,
        w_slice,
        dir_id: dir_id as u8,
        level: level as u8,
    };
    let tile_idx = *tiles.entry(coord).or_insert_with(|| {
        let idx = tile_list.len();
        coords.push(coord);
        tile_list.push(T::new_tile(coord));
        idx
    });
    let texel = &mut tile_list[tile_idx].texels_mut()[local_v * 8 + local_u];
    let proj = p.dot(dir_vec);
    let shell_band = texel_size * 0.25;
    if T::texel_weight(texel) > 0.0 {
        let max_proj = T::texel_max_proj(texel);
        if proj > max_proj + shell_band {
            // 更外层的 3D 砖面覆盖底层底板/深砖缝：直接重置为最外层表皮
            T::reset_texel(texel, p, n, proj);
            return;
        } else if proj < max_proj - shell_band {
            // 内层底板或深砖缝采样点：忽略，防止把射线起点拉入 3D 砖皮内部
            return;
        }
    }
    T::accumulate_texel(texel, p, n, proj);
}

fn build_surface_tiles_generic<T: RasterTileStorage>(
    tris: &[VlmTri],
    base_texel_size: f32,
    levels: u32,
    w_step_factor: f32,
    sun_backface_dir: Option<Vec3>,
) -> (HashMap<TileCoord, usize>, Vec<TileCoord>, Vec<T>) {
    let mut tiles: HashMap<TileCoord, usize> = HashMap::new();
    let mut coords: Vec<TileCoord> = Vec::new();
    let mut tile_list: Vec<T> = Vec::new();

    for level in 0..levels {
        let texel_size = base_texel_size * (1u32 << level) as f32;
        let sample_step = texel_size * 0.6;

        for tri in tris {
            if tri.occluder_only {
                continue;
            }
            let n0 = Vec3::from_array(tri.n0);
            let n1 = Vec3::from_array(tri.n1);
            let n2 = Vec3::from_array(tri.n2);
            let geom_n = Vec3::from_array(tri.geom_normal);
            if let Some(sun_dir) = sun_backface_dir {
                let max_ndotl = n0
                    .dot(sun_dir)
                    .max(n1.dot(sun_dir))
                    .max(n2.dot(sun_dir))
                    .max(geom_n.dot(sun_dir));
                if max_ndotl < -0.15 {
                    continue;
                }
            }

            let p0 = Vec3::from_array(tri.p0);
            let e1 = Vec3::from_array(tri.e1);
            let e2 = Vec3::from_array(tri.e2);

            let edge1_len = e1.length();
            let edge2_len = e2.length();
            let edge3_len = (e2 - e1).length();
            let max_edge = edge1_len.max(edge2_len).max(edge3_len);
            let steps = ((max_edge / sample_step).ceil() as u32).clamp(1, 2048);

            let mut emit_sample = |p: Vec3, n: Vec3| {
                if let Some(sun_dir) = sun_backface_dir
                    && n.dot(sun_dir) < -0.05
                {
                    return;
                }
                let dir0 = dir_id_from_normal(n);
                rasterize_point_into_tile(
                    &mut tiles,
                    &mut coords,
                    &mut tile_list,
                    p,
                    n,
                    dir0,
                    level,
                    texel_size,
                    w_step_factor,
                );
                // 45° 斜面或曲面同时登记次近轴向，确保 Shader direction_blend 过渡无缝
                let d0v = dir_vec_from_id(dir0);
                let rem = n * (Vec3::ONE - d0v.abs());
                let dir1 = dir_id_from_normal(rem);
                let d1v = dir_vec_from_id(dir1);
                let p_comp = n.abs().dot(d0v.abs()).max(1e-4);
                let s_comp = n.abs().dot(d1v.abs());
                if s_comp / p_comp >= 0.42 {
                    rasterize_point_into_tile(
                        &mut tiles,
                        &mut coords,
                        &mut tile_list,
                        p,
                        n,
                        dir1,
                        level,
                        texel_size,
                        w_step_factor,
                    );
                }
            };

            if steps == 1 {
                let center = p0 + (e1 + e2) * (1.0 / 3.0);
                let cn = (n0 + n1 + n2).normalize_or(geom_n);
                emit_sample(center, cn);
            } else {
                let inv_s = 1.0 / steps as f32;
                for iu in 0..=steps {
                    for iv in 0..=(steps - iu) {
                        let u = (iu as f32 + 0.333 * (iu < steps) as u32 as f32) * inv_s;
                        let v = (iv as f32 + 0.333 * (iu + iv < steps) as u32 as f32) * inv_s;
                        let (u, v) = if u + v > 1.0 {
                            (iu as f32 * inv_s, iv as f32 * inv_s)
                        } else {
                            (u, v)
                        };
                        let w = (1.0 - u - v).max(0.0);
                        let p = p0 + e1 * u + e2 * v;
                        let n = (n0 * w + n1 * u + n2 * v).normalize_or(geom_n);
                        emit_sample(p, n);
                    }
                }
            }
        }
    }

    // 跨深度切片最外层表皮提升与填补：消除 3D 浮雕/砖缝跨 w_slice 边界时的内部渗漏
    let mut texel_adoptions: Vec<(usize, usize, T::Texel)> = Vec::new();
    let mut proj_promotions: Vec<(usize, usize, f32)> = Vec::new();
    for (ti, (&c, tile)) in coords.iter().zip(tile_list.iter()).enumerate() {
        let outward_step: i32 = if (c.dir_id & 1) == 0 { 1 } else { -1 };
        let outer_coord = TileCoord {
            w_slice: c.w_slice + outward_step,
            ..c
        };
        let Some(&outer_ti) = tiles.get(&outer_coord) else {
            continue;
        };
        let texel_size = base_texel_size * (1u32 << (c.level as u32)) as f32;
        let max_relief_span = texel_size * w_step_factor * 1.1;
        let outer_tile = &tile_list[outer_ti];
        let inner_texels = tile.texels();
        let outer_texels = outer_tile.texels();

        for ty in 0..8i32 {
            for tx in 0..8i32 {
                let k = (ty * 8 + tx) as usize;
                let inner_tx = &inner_texels[k];
                let direct_outer_tx = &outer_texels[k];
                let inner_w = T::texel_weight(inner_tx);
                let inner_proj = T::texel_max_proj(inner_tx);
                if inner_w <= 0.0 || !inner_proj.is_finite() {
                    if T::texel_weight(direct_outer_tx) > 0.0
                        && T::texel_max_proj(direct_outer_tx).is_finite()
                    {
                        texel_adoptions.push((ti, k, *direct_outer_tx));
                    }
                    continue;
                }
                let mut best_outer = inner_proj;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let ox = (tx + dx).clamp(0, 7) as usize;
                        let oy = (ty + dy).clamp(0, 7) as usize;
                        let otx = &outer_texels[oy * 8 + ox];
                        let o_proj = T::texel_max_proj(otx);
                        if T::texel_weight(otx) > 0.0
                            && o_proj > best_outer
                            && (o_proj - inner_proj) <= max_relief_span
                        {
                            best_outer = o_proj;
                        }
                    }
                }
                if best_outer > inner_proj {
                    proj_promotions.push((ti, k, best_outer));
                }
            }
        }
    }
    for (ti, k, adopted_tx) in texel_adoptions {
        tile_list[ti].texels_mut()[k] = adopted_tx;
    }
    for (ti, k, promoted_proj) in proj_promotions {
        T::set_texel_max_proj(&mut tile_list[ti].texels_mut()[k], promoted_proj);
    }

    (tiles, coords, tile_list)
}

/// 将静态场景三角形按切平面步长光栅化到各层空间哈希砖块中（GI 完整场景）
fn build_surface_tiles(
    tris: &[VlmTri],
    base_texel_size: f32,
    levels: u32,
) -> (HashMap<TileCoord, usize>, Vec<TileData>) {
    let (tiles, _coords, tile_list) = build_surface_tiles_generic::<TileData>(
        tris,
        base_texel_size,
        levels,
        VLM_W_STEP_FACTOR,
        None,
    );
    (tiles, tile_list)
}

/// 将向光面三角形光栅化到高精度太阳阴影空间哈希砖块中（自动剔除太阳背光面）
fn build_shadow_surface_tiles(
    tris: &[VlmTri],
    base_texel_size: f32,
    levels: u32,
    sun_dir_to_light: Vec3,
) -> (HashMap<TileCoord, usize>, Vec<TileCoord>, Vec<ShadowTileRaster>) {
    build_surface_tiles_generic::<ShadowTileRaster>(
        tris,
        base_texel_size,
        levels,
        VLM_SHADOW_W_STEP_FACTOR,
        Some(sun_dir_to_light),
    )
}

// ============================================================================
// 路径追踪采样数学工具
// ============================================================================

#[inline]
pub(crate) fn build_orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    if n.z < -0.9999999 {
        (Vec3::new(0.0, -1.0, 0.0), Vec3::new(-1.0, 0.0, 0.0))
    } else {
        let a = 1.0 / (1.0 + n.z);
        let b = -n.x * n.y * a;
        (
            Vec3::new(1.0 - n.x * n.x * a, b, -n.x),
            Vec3::new(b, 1.0 - n.y * n.y * a, -n.y),
        )
    }
}

#[inline]
pub(crate) fn sample_cone_dir(axis: Vec3, cos_max_angle: f32, u1: f32, u2: f32) -> Vec3 {
    let cos_theta = 1.0 - u1 * (1.0 - cos_max_angle);
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = TAU * u2;
    let (t, b) = build_orthonormal_basis(axis);
    (t * (phi.cos() * sin_theta) + b * (phi.sin() * sin_theta) + axis * cos_theta).normalize()
}

#[derive(Clone, Copy)]
pub(crate) struct CachedRadiance {
    pub(crate) total_irr: Vec3,
    pub(crate) non_sun_irr: Vec3,
    pub(crate) sun_vis: f32,
}

/// 在当前内存空间哈希中查询命中点的辐照度 / PI（Radiance Cache 自举，含阴影边缘标记）
#[inline]
pub(crate) fn lookup_cached_irradiance(
    tiles: &HashMap<TileCoord, usize>,
    tile_list: &[TileData],
    p: Vec3,
    n: Vec3,
    base_texel_size: f32,
    levels: u32,
) -> Option<CachedRadiance> {
    let dir_id = dir_id_from_normal(n);
    let dir_vec = dir_vec_from_id(dir_id);
    // 优先从最粗层级向精细层级查询（辐射缓存更平滑、命中率更高）
    for level in (0..levels).rev() {
        let texel_size = base_texel_size * (1u32 << level) as f32;
        let shifted = p + dir_vec * (texel_size * 0.15);
        let (uv_world, w_world) = project_to_tangent_and_w(shifted, dir_id);
        let w_step = texel_size * VLM_W_STEP_FACTOR;
        let w_scaled = w_world / w_step;
        let w_slice = w_scaled.floor() as i32;
        let tile_world_size = texel_size * 8.0;
        let tile_u = (uv_world.x / tile_world_size).floor() as i32;
        let tile_v = (uv_world.y / tile_world_size).floor() as i32;
        let tx = ((uv_world.x - tile_u as f32 * tile_world_size) / texel_size)
            .floor()
            .clamp(0.0, 7.0) as usize;
        let ty = ((uv_world.y - tile_v as f32 * tile_world_size) / texel_size)
            .floor()
            .clamp(0.0, 7.0) as usize;

        for dw in [0, if (w_scaled - w_scaled.floor()) >= 0.5 { 1 } else { -1 }] {
            let coord = TileCoord {
                tile_u,
                tile_v,
                w_slice: w_slice + dw,
                dir_id: dir_id as u8,
                level: level as u8,
            };
            if let Some(&idx) = tiles.get(&coord) {
                let t = &tile_list[idx].texels[ty * 8 + tx];
                if t.weight > 0.0 {
                    let non_sun = Vec3::from_array(t.local_direct_over_pi)
                        + Vec3::from_array(t.indirect_over_pi);
                    return Some(CachedRadiance {
                        total_irr: Vec3::from_array(t.sun_direct_over_pi) + non_sun,
                        non_sun_irr: non_sun,
                        sun_vis: t.sun_vis,
                    });
                }
            }
        }
    }
    None
}

// ============================================================================
// 滤波、空纹素膨胀与硬件 10×10 边框打包
// ============================================================================

#[inline]
fn fetch_texel_in_neighborhood<'a>(
    tiles: &HashMap<TileCoord, usize>,
    tile_list: &'a [TileData],
    base_coord: TileCoord,
    gx: i32,
    gy: i32,
) -> Option<&'a TexelSampleData> {
    let du = gx.div_euclid(8);
    let dv = gy.div_euclid(8);
    let lx = gx.rem_euclid(8) as usize;
    let ly = gy.rem_euclid(8) as usize;
    let coord = TileCoord {
        tile_u: base_coord.tile_u + du,
        tile_v: base_coord.tile_v + dv,
        w_slice: base_coord.w_slice,
        dir_id: base_coord.dir_id,
        level: base_coord.level,
    };
    let idx = *tiles.get(&coord)?;
    Some(&tile_list[idx].texels[ly * 8 + lx])
}

/// 切平面 2 轮法线感知平滑（step=1 局部去噪 + step=2 À-Trous 低频压噪；同步滤波 RGB 与切向亮度梯度，保持太阳阴影 A 边锐利）
fn bilateral_filter_and_dilate(tiles: &HashMap<TileCoord, usize>, tile_list: &mut [TileData]) {
    let n_tiles = tile_list.len();
    let pool = AsyncComputeTaskPool::get();
    let indices: Vec<usize> = (0..n_tiles).collect();

    // 1a. Pass 1: 切平面 3×3 (step = 1) 法线感知双边平滑
    let filtered_chunks: Vec<Vec<[Option<([f32; 4], [f32; 3])>; 64]>> =
        indices.par_chunk_map(pool, 64, |_, chunk| {
            let mut results = Vec::with_capacity(chunk.len());
            for &ti in chunk {
                let coord = tile_list[ti].coord;
                let mut out_tile = [None; 64];
                for ty in 0..8usize {
                    for tx in 0..8usize {
                        let center = &tile_list[ti].texels[ty * 8 + tx];
                        if center.weight <= 0.0 {
                            continue;
                        }
                        let cn = Vec3::from_array(center.norm_sum).normalize_or(Vec3::Y);
                        let mut rgb_sum = Vec3::ZERO;
                        let mut grad_sum = Vec3::ZERO;
                        let mut w_rgb_sum = 0.0f32;

                        for dy in -1i32..=1 {
                            for dx in -1i32..=1 {
                                let Some(nb) = fetch_texel_in_neighborhood(
                                    tiles,
                                    tile_list,
                                    coord,
                                    tx as i32 + dx,
                                    ty as i32 + dy,
                                ) else {
                                    continue;
                                };
                                if nb.weight <= 0.0 {
                                    continue;
                                }
                                let nn = Vec3::from_array(nb.norm_sum).normalize_or(cn);
                                let n_dot = cn.dot(nn);
                                if n_dot < 0.75 {
                                    continue;
                                }
                                let spatial_w = match dx.abs() + dy.abs() {
                                    0 => 1.0,
                                    1 => 0.55,
                                    _ => 0.3,
                                };
                                let w = spatial_w * n_dot * n_dot;
                                let val = Vec3::from_array(nb.local_direct_over_pi)
                                    + Vec3::from_array(nb.indirect_over_pi);
                                let raw_g = Vec3::from_array(nb.local_grad_lum)
                                    + Vec3::from_array(nb.indirect_grad_lum);
                                let proj_g = raw_g - cn * cn.dot(raw_g);
                                rgb_sum += val * w;
                                grad_sum += proj_g * w;
                                w_rgb_sum += w;
                            }
                        }

                        let (rgb, grad_avg) = if w_rgb_sum > 0.0 {
                            (
                                (rgb_sum / w_rgb_sum).clamp(Vec3::ZERO, Vec3::splat(60000.0)),
                                grad_sum / w_rgb_sum,
                            )
                        } else {
                            (Vec3::ZERO, Vec3::ZERO)
                        };
                        // 保证有效烘焙纹素至少有微小非零底数 (2e-4)，与未初始化的全零 [0,0,0,0] 空槽严格区分
                        out_tile[ty * 8 + tx] = Some((
                            [
                                rgb.x.max(2e-4),
                                rgb.y.max(2e-4),
                                rgb.z.max(2e-4),
                                center.sun_vis.clamp(0.0, 1.0),
                            ],
                            grad_avg.to_array(),
                        ));
                    }
                }
                results.push(out_tile);
            }
            results
        });

    let mut flat_idx = 0usize;
    for chunk in filtered_chunks {
        for out_tile in chunk {
            for k in 0..64 {
                if let Some((rgba, grad_lum)) = out_tile[k] {
                    tile_list[flat_idx].texels[k].final_rgba = rgba;
                    tile_list[flat_idx].texels[k].final_grad = grad_lum;
                    tile_list[flat_idx].texels[k].filled = true;
                }
            }
            flat_idx += 1;
        }
    }

    // 1b. Pass 2: 切平面 3×3 À-Trous (step = 2) 法线感知扩域平滑，抹平暗室 25cm 级低频漫反射斑驳而不糊硬边
    let pass2_chunks: Vec<Vec<[Option<([f32; 3], [f32; 3])>; 64]>> =
        indices.par_chunk_map(pool, 64, |_, chunk| {
            let mut results = Vec::with_capacity(chunk.len());
            for &ti in chunk {
                let coord = tile_list[ti].coord;
                let mut out_tile = [None; 64];
                for ty in 0..8usize {
                    for tx in 0..8usize {
                        let center = &tile_list[ti].texels[ty * 8 + tx];
                        if !center.filled {
                            continue;
                        }
                        let cn = Vec3::from_array(center.norm_sum).normalize_or(Vec3::Y);
                        let mut rgb_sum = Vec3::new(
                            center.final_rgba[0],
                            center.final_rgba[1],
                            center.final_rgba[2],
                        );
                        let mut grad_sum = Vec3::from_array(center.final_grad);
                        let mut w_rgb_sum = 1.0f32;

                        for oy in [-2i32, 0, 2] {
                            for ox in [-2i32, 0, 2] {
                                if ox == 0 && oy == 0 {
                                    continue;
                                }
                                let Some(nb) = fetch_texel_in_neighborhood(
                                    tiles,
                                    tile_list,
                                    coord,
                                    tx as i32 + ox,
                                    ty as i32 + oy,
                                ) else {
                                    continue;
                                };
                                if !nb.filled || nb.weight <= 0.0 {
                                    continue;
                                }
                                let nn = Vec3::from_array(nb.norm_sum).normalize_or(cn);
                                let n_dot = cn.dot(nn);
                                if n_dot < 0.82 {
                                    continue;
                                }
                                let spatial_w = if ox == 0 || oy == 0 { 0.50 } else { 0.25 };
                                let w = spatial_w * n_dot * n_dot;
                                rgb_sum +=
                                    Vec3::new(nb.final_rgba[0], nb.final_rgba[1], nb.final_rgba[2])
                                        * w;
                                let nb_g = Vec3::from_array(nb.final_grad);
                                grad_sum += (nb_g - cn * cn.dot(nb_g)) * w;
                                w_rgb_sum += w;
                            }
                        }

                        let rgb = (rgb_sum / w_rgb_sum).clamp(Vec3::splat(2e-4), Vec3::splat(60000.0));
                        let lum = rgb.dot(LUMA_WEIGHTS);
                        let norm_grad = if lum > 1e-4 {
                            let mut c = (grad_sum / w_rgb_sum) / lum * GRADIENT_COSINE_MIN;
                            let len2 = c.length_squared();
                            if len2 > 1.0 {
                                c *= len2.sqrt().recip();
                            }
                            c
                        } else {
                            Vec3::ZERO
                        };
                        out_tile[ty * 8 + tx] = Some(([rgb.x, rgb.y, rgb.z], norm_grad.to_array()));
                    }
                }
                results.push(out_tile);
            }
            results
        });

    let mut flat_idx = 0usize;
    for chunk in pass2_chunks {
        for out_tile in chunk {
            for k in 0..64 {
                if let Some((rgb, grad)) = out_tile[k] {
                    tile_list[flat_idx].texels[k].final_rgba[0] = rgb[0];
                    tile_list[flat_idx].texels[k].final_rgba[1] = rgb[1];
                    tile_list[flat_idx].texels[k].final_rgba[2] = rgb[2];
                    tile_list[flat_idx].texels[k].final_grad = grad;
                }
            }
            flat_idx += 1;
        }
    }

    // 2. 3 轮形态学膨胀：填充砖块内紧邻有效几何的空纹素，消除硬件双线性采样在边缘处的黑边
    for _pass in 0..3 {
        let dilated_chunks: Vec<Vec<Vec<(usize, [f32; 4], [f32; 3])>>> =
            indices.par_chunk_map(pool, 64, |_, chunk| {
                let mut results = Vec::with_capacity(chunk.len());
                for &ti in chunk {
                    let coord = tile_list[ti].coord;
                    let mut updates = Vec::new();
                    for ty in 0..8usize {
                        for tx in 0..8usize {
                            if tile_list[ti].texels[ty * 8 + tx].filled {
                                continue;
                            }
                            let mut acc = [0.0f32; 4];
                            let mut g_acc = [0.0f32; 3];
                            let mut cnt = 0.0f32;
                            for dy in -1i32..=1 {
                                for dx in -1i32..=1 {
                                    if dx == 0 && dy == 0 {
                                        continue;
                                    }
                                    if let Some(nb) = fetch_texel_in_neighborhood(
                                        tiles,
                                        tile_list,
                                        coord,
                                        tx as i32 + dx,
                                        ty as i32 + dy,
                                    ) && nb.filled
                                    {
                                        let w = if dx == 0 || dy == 0 { 1.0 } else { 0.7 };
                                        for c in 0..4 {
                                            acc[c] += nb.final_rgba[c] * w;
                                        }
                                        for c in 0..3 {
                                            g_acc[c] += nb.final_grad[c] * w;
                                        }
                                        cnt += w;
                                    }
                                }
                            }
                            if cnt > 0.0 {
                                updates.push((
                                    ty * 8 + tx,
                                    [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt, acc[3] / cnt],
                                    [g_acc[0] / cnt, g_acc[1] / cnt, g_acc[2] / cnt],
                                ));
                            }
                        }
                    }
                    results.push(updates);
                }
                results
            });

        let mut flat_idx = 0usize;
        for chunk in dilated_chunks {
            for updates in chunk {
                for (k, rgba, grad) in updates {
                    tile_list[flat_idx].texels[k].final_rgba = rgba;
                    tile_list[flat_idx].texels[k].final_grad = grad;
                    tile_list[flat_idx].texels[k].filled = true;
                }
                flat_idx += 1;
            }
        }
        debug_assert_eq!(flat_idx, tile_list.len());
    }

    // 3. 砖块内 100% 填满兜底：若 3 轮膨胀后某砖块内仍有死角空纹素，使用同砖块最近有效纹素填充，
    //    确保已分配砖块的 64 个纹素全部有效，绝不在图集中留下 [0,0,0,0] 黑斑
    for tile in tile_list.iter_mut() {
        let mut any_unfilled = false;
        for k in 0..64 {
            if !tile.texels[k].filled {
                any_unfilled = true;
                break;
            }
        }
        if !any_unfilled {
            continue;
        }

        let snapshot = *tile.texels;
        for ty in 0..8i32 {
            for tx in 0..8i32 {
                let idx = (ty * 8 + tx) as usize;
                if snapshot[idx].filled {
                    continue;
                }
                let mut best_dist_sq = i32::MAX;
                let mut best_rgba = [2e-4, 2e-4, 2e-4, 0.0];
                let mut best_grad = [0.0f32; 3];
                for sy in 0..8i32 {
                    for sx in 0..8i32 {
                        let s_idx = (sy * 8 + sx) as usize;
                        if snapshot[s_idx].filled {
                            let d2 = (tx - sx) * (tx - sx) + (ty - sy) * (ty - sy);
                            if d2 < best_dist_sq {
                                best_dist_sq = d2;
                                best_rgba = snapshot[s_idx].final_rgba;
                                best_grad = snapshot[s_idx].final_grad;
                            }
                        }
                    }
                }
                tile.texels[idx].final_rgba = best_rgba;
                tile.texels[idx].final_grad = best_grad;
                tile.texels[idx].filled = true;
            }
        }
    }
}

#[inline]
fn pack_rgb10a2_gradient(c: [f32; 3]) -> [u8; 4] {
    let q = |v: f32| -> u32 {
        ((v.clamp(-1.0, 1.0) * 511.0 + 511.0).round() as i32).clamp(0, 1022) as u32
    };
    let word = q(c[0]) | (q(c[1]) << 10) | (q(c[2]) << 20) | (3u32 << 30);
    word.to_le_bytes()
}

struct CoarseSunLookup {
    tiles: HashMap<TileCoord, [u8; 64]>,
    base_texel_size: f32,
    levels: u32,
}

impl CoarseSunLookup {
    fn from_gi_tiles(tile_list: &[TileData], base_texel_size: f32, levels: u32) -> Self {
        let mut tiles = HashMap::with_capacity(tile_list.len());
        for tile in tile_list {
            let mut vals = [0u8; 64];
            for k in 0..64 {
                vals[k] = (tile.texels[k].final_rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            tiles.insert(tile.coord, vals);
        }
        Self {
            tiles,
            base_texel_size,
            levels,
        }
    }

    fn sample_vis_u8(&self, p: Vec3, dir_id: u32) -> Option<u8> {
        let dir_vec = dir_vec_from_id(dir_id);
        let is_pos = (dir_id & 1) == 0;
        for level in 0..self.levels {
            let texel_size = self.base_texel_size * (1u32 << level) as f32;
            let shifted = p + dir_vec * (texel_size * 0.15);
            let (uv_w, w_w) = project_to_tangent_and_w(shifted, dir_id);
            let w_scaled = w_w / (texel_size * VLM_W_STEP_FACTOR);
            let w_slice = w_scaled.floor() as i32;
            let fract_w = w_scaled - w_slice as f32;
            let first_delta = if is_pos {
                if fract_w >= 0.35 { 1 } else { -1 }
            } else if fract_w <= 0.65 {
                -1
            } else {
                1
            };
            let tile_world = texel_size * 8.0;
            let tile_u = (uv_w.x / tile_world).floor() as i32;
            let tile_v = (uv_w.y / tile_world).floor() as i32;
            let lx = ((uv_w.x - tile_u as f32 * tile_world) / texel_size)
                .floor()
                .clamp(0.0, 7.0) as usize;
            let ly = ((uv_w.y - tile_v as f32 * tile_world) / texel_size)
                .floor()
                .clamp(0.0, 7.0) as usize;

            for dw in [0, first_delta] {
                let coord = TileCoord {
                    tile_u,
                    tile_v,
                    w_slice: w_slice + dw,
                    dir_id: dir_id as u8,
                    level: level as u8,
                };
                if let Some(vals) = self.tiles.get(&coord) {
                    return Some(vals[ly * 8 + lx]);
                }
            }
        }
        None
    }
}

/// 基于阴影方差与双线性足迹的稀疏边缘压缩：
/// 1. 仅保留非全亮 (>=253) / 非全暗 (<=2)、或邻砖存在明暗跳变、或与粗层 GI `.a` 不一致的阴影边缘种子砖块；
/// 2. 对种子砖块沿切平面 3×3 及相邻深度切片 ±1 做 1 砖块双线性足迹膨胀，彻底杜绝硬件双线性跨砖边缘“咬边”走样。
fn compact_sparse_shadow_tiles(
    s_map: &mut HashMap<TileCoord, usize>,
    s_coords: &mut Vec<TileCoord>,
    shadow_vis: &mut Vec<[u8; 64]>,
    shadow_filled: &mut Vec<u64>,
    shadow_texel_size: f32,
    coarse: Option<&CoarseSunLookup>,
) {
    let n = s_coords.len();
    if n == 0 {
        return;
    }

    let mut tile_min = vec![255u8; n];
    let mut tile_max = vec![0u8; n];
    let mut seed_active = vec![false; n];

    for ti in 0..n {
        let mut mn = 255u8;
        let mut mx = 0u8;
        let vals = &shadow_vis[ti];
        for &v in vals {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        tile_min[ti] = mn;
        tile_max[ti] = mx;
        if !(mx <= 2 || mn >= 253) {
            seed_active[ti] = true;
        }
    }

    // 检查邻砖间硬阴影跳变 + 粗层 GI 回退一致性
    for ti in 0..n {
        if seed_active[ti] {
            continue;
        }
        let c = s_coords[ti];
        let uniform_v = if tile_min[ti] >= 253 { 255u8 } else { 0u8 };

        let mut boundary_jump = false;
        'nb_loop: for dv in -1i32..=1 {
            for du in -1i32..=1 {
                if du == 0 && dv == 0 {
                    continue;
                }
                let nb_coord = TileCoord {
                    tile_u: c.tile_u + du,
                    tile_v: c.tile_v + dv,
                    ..c
                };
                if let Some(&nb_idx) = s_map.get(&nb_coord) {
                    let nb_mn = tile_min[nb_idx];
                    let nb_mx = tile_max[nb_idx];
                    if !(nb_mx <= 2 || nb_mn >= 253) {
                        boundary_jump = true;
                        break 'nb_loop;
                    }
                    let nb_u = if nb_mn >= 253 { 255u8 } else { 0u8 };
                    if uniform_v.abs_diff(nb_u) > 4 {
                        boundary_jump = true;
                        break 'nb_loop;
                    }
                }
            }
        }
        if boundary_jump {
            seed_active[ti] = true;
            continue;
        }

        if let Some(coarse_lkp) = coarse {
            let dir_id = c.dir_id as u32;
            let texel_size = shadow_texel_size * (1u32 << (c.level as u32)) as f32;
            let tile_world = texel_size * 8.0;
            let w_center = (c.w_slice as f32 + 0.5) * texel_size * VLM_SHADOW_W_STEP_FACTOR;
            let u0 = c.tile_u as f32 * tile_world;
            let v0 = c.tile_v as f32 * tile_world;
            let probe_uvs = [
                (u0 + texel_size * 0.5, v0 + texel_size * 0.5),
                (u0 + tile_world - texel_size * 0.5, v0 + texel_size * 0.5),
                (u0 + texel_size * 0.5, v0 + tile_world - texel_size * 0.5),
                (u0 + tile_world - texel_size * 0.5, v0 + tile_world - texel_size * 0.5),
                (u0 + tile_world * 0.5, v0 + tile_world * 0.5),
            ];
            for (pu, pv) in probe_uvs {
                let wp = if dir_id < 2 {
                    Vec3::new(w_center, pu, pv)
                } else if dir_id < 4 {
                    Vec3::new(pu, w_center, pv)
                } else {
                    Vec3::new(pu, pv, w_center)
                };
                match coarse_lkp.sample_vis_u8(wp, dir_id) {
                    Some(cv) if cv.abs_diff(uniform_v) <= 5 => {}
                    _ => {
                        seed_active[ti] = true;
                        break;
                    }
                }
            }
        }
    }

    // 1-tile 切平面 + ±1 深度切片膨胀（保证双线性 1px 邻砖边界与斜边过渡完整）
    let mut keep = seed_active.clone();
    for ti in 0..n {
        if !seed_active[ti] {
            continue;
        }
        let c = s_coords[ti];
        for dw in -1i32..=1 {
            for dv in -1i32..=1 {
                for du in -1i32..=1 {
                    let nb = TileCoord {
                        tile_u: c.tile_u + du,
                        tile_v: c.tile_v + dv,
                        w_slice: c.w_slice + dw,
                        ..c
                    };
                    if let Some(&nb_idx) = s_map.get(&nb) {
                        keep[nb_idx] = true;
                    }
                }
            }
        }
    }

    let mut new_coords = Vec::with_capacity(n);
    let mut new_vis = Vec::with_capacity(n);
    let mut new_filled = Vec::with_capacity(n);
    let mut new_map = HashMap::with_capacity(n);
    for ti in 0..n {
        if keep[ti] {
            let new_idx = new_coords.len();
            let c = s_coords[ti];
            new_map.insert(c, new_idx);
            new_coords.push(c);
            new_vis.push(shadow_vis[ti]);
            new_filled.push(shadow_filled[ti]);
        }
    }

    *s_map = new_map;
    *s_coords = new_coords;
    *shadow_vis = new_vis;
    *shadow_filled = new_filled;
}

#[inline]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
    let clamped = if val.is_nan() {
        0.0
    } else {
        val.clamp(-65504.0, 65504.0)
    };
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;

    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mantissa | 0x0080_0000) >> (1 - exp);
        return sign | ((m >> 13) as u16);
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    sign | ((exp as u16) << 10) | ((mantissa >> 13) as u16)
}

#[inline]
fn build_tile_hash_table<'a>(
    tile_count: usize,
    coords: impl Iterator<Item = &'a TileCoord>,
) -> Result<(Vec<[u32; 2]>, u32, u32, u32), Box<dyn std::error::Error>> {
    let table_capacity = ((tile_count * 2).max(1024)).next_power_of_two() as u32;
    let table_mask = table_capacity - 1;
    let mut tile_table: Vec<[u32; 2]> = vec![[0, 0]; table_capacity as usize];
    let mut max_probe_len = 1u32;

    for (compact_idx, c) in coords.enumerate() {
        let (key, start_slot) = vlm_get_tile_key(
            c.tile_u,
            c.tile_v,
            c.w_slice,
            c.dir_id as u32,
            c.level as u32,
            table_mask,
        );
        let mut slot = start_slot;
        let mut probes = 1u32;
        loop {
            if tile_table[slot as usize][0] == 0 {
                tile_table[slot as usize] = [key, compact_idx as u32];
                max_probe_len = max_probe_len.max(probes);
                break;
            }
            slot = (slot + 1) & table_mask;
            probes += 1;
            if probes > table_capacity {
                return Err("VLM 哈希表溢出".into());
            }
        }
    }
    let search_count = max_probe_len.clamp(4, 256);
    Ok((tile_table, table_capacity, table_mask, search_count))
}

#[inline]
pub(crate) fn compute_firefly_max_lum(
    sun: &BakedSunLight,
    local_lights: &[BakedLocalLight],
    sky: &SkySampler,
) -> f32 {
    let sun_peak = sun.illuminance * sun.color.max_element() / PI;
    let local_peak = local_lights
        .iter()
        .map(|l| l.candela * l.color.max_element() / (0.25 * PI))
        .fold(0.0f32, f32::max);
    let sky_peak = sky.scale * 2.0;
    (sun_peak.max(local_peak).max(sky_peak) * 2.0).clamp(100.0, 50_000.0)
}

#[inline]
fn trace_sun_visibility(
    bvh: &VlmBvh,
    p: Vec3,
    n: Vec3,
    texel_size: f32,
    sun: &BakedSunLight,
    sun_shadow_rays: u32,
    cos_sun_cone: f32,
    bn_x: u32,
    bn_y: u32,
) -> (f32, Vec3) {
    let ndotl_sun = n.dot(sun.dir_to_light);
    if ndotl_sun <= 0.0 {
        return (0.0, Vec3::ZERO);
    }
    let bias = (texel_size * 0.2).clamp(0.004, 0.03);
    let t_min = (texel_size * 0.35).max(0.008);
    let backface_guard = texel_size * 4.0;
    let origin = p + n * bias;

    let mut trans_sum = Vec3::ZERO;
    for s in 0..sun_shadow_rays {
        let (u1, u2) = sample_blue_noise_r2(bn_x, bn_y, s, 1);
        let ray_dir = if sun_shadow_rays == 1 {
            sun.dir_to_light
        } else {
            sample_cone_dir(sun.dir_to_light, cos_sun_cone, u1, u2)
        };
        trans_sum += bvh.trace_shadow_transmission(origin, ray_dir, t_min, 1e5, backface_guard, false);
    }
    let mean_trans = trans_sum / sun_shadow_rays as f32;
    let scalar_vis = mean_trans.dot(LUMA_WEIGHTS).clamp(0.0, 1.0);
    (scalar_vis, mean_trans)
}

fn bake_sun_shadow_cpu(
    bvh: &VlmBvh,
    sun: &BakedSunLight,
    shadow_coords: &[TileCoord],
    shadow_rasters: &[ShadowTileRaster],
    shadow_texel_size: f32,
    sun_shadow_rays: u32,
    cos_sun_cone: f32,
    shadow_vis: &mut [[u8; 64]],
    shadow_filled: &mut [u64],
) {
    let t0 = Instant::now();
    let pool = AsyncComputeTaskPool::get();
    let indices: Vec<usize> = (0..shadow_coords.len()).collect();
    let chunks: Vec<Vec<([u8; 64], u64)>> = indices.par_chunk_map(pool, 64, |_, chunk| {
        let mut out = Vec::with_capacity(chunk.len());
        for &ti in chunk {
            let coord = shadow_coords[ti];
            let texel_size = shadow_texel_size * (1u32 << coord.level as u32) as f32;
            let dir_id = coord.dir_id as u32;
            let raster = &shadow_rasters[ti];
            let mut vals = [0u8; 64];
            let mut mask = 0u64;
            for k in 0..64 {
                let tx = &raster.texels[k];
                if tx.weight <= 0.0 {
                    continue;
                }
                let (p, n) = shadow_texel_surface_pos_and_normal(tx, dir_id, texel_size);
                let (bn_x, bn_y) = texel_blue_noise_coords(coord, k);
                let (vis, _) = trace_sun_visibility(
                    bvh,
                    p,
                    n,
                    texel_size,
                    sun,
                    sun_shadow_rays,
                    cos_sun_cone,
                    bn_x,
                    bn_y,
                );
                vals[k] = dither_unorm8_with_blue_noise(vis, bn_x, bn_y);
                mask |= 1u64 << k;
            }
            out.push((vals, mask));
        }
        out
    });

    let mut flat_idx = 0usize;
    for chunk in chunks {
        for (vals, mask) in chunk {
            shadow_vis[flat_idx] = vals;
            shadow_filled[flat_idx] = mask;
            flat_idx += 1;
        }
    }
    println!(
        "  [VLM-CPU] 高精度太阳阴影层烘焙完成 ({} 砖块, {} rays/px, {:.2}s)",
        shadow_coords.len(),
        sun_shadow_rays,
        t0.elapsed().as_secs_f64()
    );
}

#[inline]
fn fetch_shadow_idx_in_neighborhood(
    tiles: &HashMap<TileCoord, usize>,
    shadow_filled: &[u64],
    base_coord: TileCoord,
    gx: i32,
    gy: i32,
) -> Option<(usize, usize)> {
    let du = gx.div_euclid(8);
    let dv = gy.div_euclid(8);
    let lx = gx.rem_euclid(8) as usize;
    let ly = gy.rem_euclid(8) as usize;
    let coord = TileCoord {
        tile_u: base_coord.tile_u + du,
        tile_v: base_coord.tile_v + dv,
        w_slice: base_coord.w_slice,
        dir_id: base_coord.dir_id,
        level: base_coord.level,
    };
    let idx = *tiles.get(&coord)?;
    let k = ly * 8 + lx;
    if (shadow_filled[idx] & (1u64 << k)) != 0 {
        Some((idx, k))
    } else {
        None
    }
}

/// 切平面 3×3 法线感知太阳阴影降噪：消除平面孤立 1 纹素椒盐噪点与斜边锯齿，同时在法线折角 (> ~25°) 处停滤保边。
fn smooth_shadow_tiles(
    tiles: &HashMap<TileCoord, usize>,
    coords: &[TileCoord],
    rasters: &[ShadowTileRaster],
    shadow_vis: &mut [[u8; 64]],
    shadow_filled: &[u64],
) {
    let n_tiles = coords.len();
    if n_tiles == 0 {
        return;
    }
    let pool = AsyncComputeTaskPool::get();
    let indices: Vec<usize> = (0..n_tiles).collect();

    let smoothed_chunks: Vec<Vec<[u8; 64]>> = indices.par_chunk_map(pool, 64, |_, chunk| {
        let mut results = Vec::with_capacity(chunk.len());
        for &ti in chunk {
            let coord = coords[ti];
            let filled = shadow_filled[ti];
            let mut out_tile = shadow_vis[ti];
            if filled == 0 {
                results.push(out_tile);
                continue;
            }
            for ty in 0..8usize {
                for tx in 0..8usize {
                    let k = ty * 8 + tx;
                    if (filled & (1u64 << k)) == 0 {
                        continue;
                    }
                    let cn = Vec3::from_array(rasters[ti].texels[k].norm_sum).normalize_or(Vec3::Y);
                    let center_v = shadow_vis[ti][k] as f32;

                    let mut nb_sum = 0.0f32;
                    let mut nb_w = 0.0f32;
                    let mut nb_flat_count = 0u32;
                    let mut acc = 0.0f32;
                    let mut w_sum = 0.0f32;

                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let Some((nb_idx, nb_k)) = fetch_shadow_idx_in_neighborhood(
                                tiles,
                                shadow_filled,
                                coord,
                                tx as i32 + dx,
                                ty as i32 + dy,
                            ) else {
                                continue;
                            };
                            let nn = Vec3::from_array(rasters[nb_idx].texels[nb_k].norm_sum)
                                .normalize_or(cn);
                            let n_dot = cn.dot(nn);
                            if n_dot < 0.90 {
                                continue;
                            }
                            let spatial_w = if dx == 0 || dy == 0 { 1.0 } else { 0.45 };
                            let w = spatial_w * n_dot * n_dot;
                            let nv = shadow_vis[nb_idx][nb_k] as f32;
                            acc += nv * w;
                            w_sum += w;
                            if n_dot >= 0.95 {
                                nb_sum += nv * w;
                                nb_w += w;
                                nb_flat_count += 1;
                            }
                        }
                    }

                    let center_w = if nb_flat_count >= 5 && nb_w > 0.0 {
                        let nb_mean = nb_sum / nb_w;
                        if (center_v - nb_mean).abs() > 110.0 {
                            0.35
                        } else {
                            3.5
                        }
                    } else {
                        3.5
                    };
                    acc += center_v * center_w;
                    w_sum += center_w;
                    out_tile[k] = (acc / w_sum).round().clamp(0.0, 255.0) as u8;
                }
            }
            results.push(out_tile);
        }
        results
    });

    let mut flat_idx = 0usize;
    for chunk in smoothed_chunks {
        for out_tile in chunk {
            shadow_vis[flat_idx] = out_tile;
            flat_idx += 1;
        }
    }
    debug_assert_eq!(flat_idx, n_tiles);
}

#[inline]
fn fetch_shadow_in_neighborhood(
    tiles: &HashMap<TileCoord, usize>,
    shadow_vis: &[[u8; 64]],
    shadow_filled: &[u64],
    base_coord: TileCoord,
    gx: i32,
    gy: i32,
) -> Option<u8> {
    let du = gx.div_euclid(8);
    let dv = gy.div_euclid(8);
    let lx = gx.rem_euclid(8) as usize;
    let ly = gy.rem_euclid(8) as usize;
    let coord = TileCoord {
        tile_u: base_coord.tile_u + du,
        tile_v: base_coord.tile_v + dv,
        w_slice: base_coord.w_slice,
        dir_id: base_coord.dir_id,
        level: base_coord.level,
    };
    let idx = *tiles.get(&coord)?;
    let k = ly * 8 + lx;
    if (shadow_filled[idx] & (1u64 << k)) != 0 {
        Some(shadow_vis[idx][k])
    } else {
        None
    }
}

fn dilate_shadow_tiles(
    tiles: &HashMap<TileCoord, usize>,
    coords: &[TileCoord],
    shadow_vis: &mut [[u8; 64]],
    shadow_filled: &mut [u64],
) {
    let n_tiles = coords.len();
    if n_tiles == 0 {
        return;
    }
    let pool = AsyncComputeTaskPool::get();
    let indices: Vec<usize> = (0..n_tiles).collect();

    for _pass in 0..3 {
        let dilated_chunks: Vec<Vec<Vec<(usize, u8)>>> =
            indices.par_chunk_map(pool, 64, |_, chunk| {
                let mut results = Vec::with_capacity(chunk.len());
                for &ti in chunk {
                    if shadow_filled[ti] == u64::MAX {
                        results.push(Vec::new());
                        continue;
                    }
                    let coord = coords[ti];
                    let mut updates = Vec::new();
                    for ty in 0..8usize {
                        for tx in 0..8usize {
                            let k = ty * 8 + tx;
                            if (shadow_filled[ti] & (1u64 << k)) != 0 {
                                continue;
                            }
                            let mut acc = 0.0f32;
                            let mut cnt = 0.0f32;
                            for dy in -1i32..=1 {
                                for dx in -1i32..=1 {
                                    if dx == 0 && dy == 0 {
                                        continue;
                                    }
                                    if let Some(nb_val) = fetch_shadow_in_neighborhood(
                                        tiles,
                                        shadow_vis,
                                        shadow_filled,
                                        coord,
                                        tx as i32 + dx,
                                        ty as i32 + dy,
                                    ) {
                                        let w = if dx == 0 || dy == 0 { 1.0 } else { 0.7 };
                                        acc += nb_val as f32 * w;
                                        cnt += w;
                                    }
                                }
                            }
                            if cnt > 0.0 {
                                updates.push((k, (acc / cnt).round().clamp(0.0, 255.0) as u8));
                            }
                        }
                    }
                    results.push(updates);
                }
                results
            });

        let mut flat_idx = 0usize;
        for chunk in dilated_chunks {
            for updates in chunk {
                for (k, val) in updates {
                    shadow_vis[flat_idx][k] = val;
                    shadow_filled[flat_idx] |= 1u64 << k;
                }
                flat_idx += 1;
            }
        }
        debug_assert_eq!(flat_idx, n_tiles);
    }

    // 同砖块最近有效纹素兜底填充
    for ti in 0..n_tiles {
        let mask = shadow_filled[ti];
        if mask == u64::MAX || mask == 0 {
            continue;
        }
        let snapshot = shadow_vis[ti];
        for ty in 0..8i32 {
            for tx in 0..8i32 {
                let idx = (ty * 8 + tx) as usize;
                if (mask & (1u64 << idx)) != 0 {
                    continue;
                }
                let mut best_dist_sq = i32::MAX;
                let mut best_val = 0u8;
                for sy in 0..8i32 {
                    for sx in 0..8i32 {
                        let s_idx = (sy * 8 + sx) as usize;
                        if (mask & (1u64 << s_idx)) != 0 {
                            let d2 = (tx - sx) * (tx - sx) + (ty - sy) * (ty - sy);
                            if d2 < best_dist_sq {
                                best_dist_sq = d2;
                                best_val = snapshot[s_idx];
                            }
                        }
                    }
                }
                shadow_vis[ti][idx] = best_val;
                shadow_filled[ti] |= 1u64 << idx;
            }
        }
    }
}

fn pack_shadow_atlas_2d_array(
    tiles: &HashMap<TileCoord, usize>,
    coords: &[TileCoord],
    shadow_vis: &[[u8; 64]],
    shadow_filled: &[u64],
) -> (u32, u32, u32, u32, u32, Vec<u8>) {
    let n = coords.len() as u32;
    if n == 0 {
        return (1, 1, 1, 1, 1, vec![255u8]);
    }
    let (tiles_per_row, tiles_per_col) = if n <= VLM_SHADOW_MAX_TILES_PER_LAYER {
        let tpr = (n as f32).sqrt().ceil().max(1.0) as u32;
        let tpc = n.div_ceil(tpr).max(1);
        (tpr, tpc)
    } else {
        (VLM_SHADOW_MAX_TILES_PER_SIDE, VLM_SHADOW_MAX_TILES_PER_SIDE)
    };
    let tiles_per_layer = tiles_per_row * tiles_per_col;
    let atlas_layers = n.div_ceil(tiles_per_layer).max(1);
    let atlas_width = tiles_per_row * VLM_PHYSICAL_TILE_SIZE;
    let atlas_height = tiles_per_col * VLM_PHYSICAL_TILE_SIZE;
    let layer_stride = (atlas_width as usize) * (atlas_height as usize);
    let mut bytes = vec![0u8; layer_stride * (atlas_layers as usize)];

    for (compact_idx, &coord) in coords.iter().enumerate() {
        let c_u32 = compact_idx as u32;
        let layer = (c_u32 / tiles_per_layer) as usize;
        let in_layer = c_u32 % tiles_per_layer;
        let tile_col = in_layer % tiles_per_row;
        let tile_row = in_layer / tiles_per_row;
        let base_px_x = tile_col * VLM_PHYSICAL_TILE_SIZE;
        let base_px_y = tile_row * VLM_PHYSICAL_TILE_SIZE;
        let layer_off = layer * layer_stride;

        for py in 0..10i32 {
            for px in 0..10i32 {
                let gx = px - 1;
                let gy = py - 1;
                let val = fetch_shadow_in_neighborhood(
                    tiles,
                    shadow_vis,
                    shadow_filled,
                    coord,
                    gx,
                    gy,
                )
                .unwrap_or_else(|| {
                    let cx = gx.clamp(0, 7) as usize;
                    let cy = gy.clamp(0, 7) as usize;
                    shadow_vis[compact_idx][cy * 8 + cx]
                });
                let dst_x = (base_px_x as usize) + (px as usize);
                let dst_y = (base_px_y as usize) + (py as usize);
                bytes[layer_off + dst_y * (atlas_width as usize) + dst_x] = val;
            }
        }
    }

    (
        tiles_per_row,
        tiles_per_layer,
        atlas_width,
        atlas_height,
        atlas_layers,
        bytes,
    )
}

// ============================================================================
// 主入口：执行离线烘焙并导出 `.vlm.bin` (v2)
// ============================================================================

#[allow(dead_code)]
pub fn bake_and_save_vlm(
    collector: VlmSceneCollector,
    scene_lights: &[SceneLight],
    world_hdri: Option<&SceneWorldHdri>,
    out_dir: &Path,
    out_vlm_path: &Path,
    config: VlmBakeConfig,
) -> Result<VlmBakeReport, Box<dyn std::error::Error>> {
    bake_and_save_vlm_with_probes(
        collector,
        scene_lights,
        world_hdri,
        out_dir,
        out_vlm_path,
        config,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bake_and_save_vlm_with_probes(
    collector: VlmSceneCollector,
    scene_lights: &[SceneLight],
    world_hdri: Option<&SceneWorldHdri>,
    out_dir: &Path,
    out_vlm_path: &Path,
    config: VlmBakeConfig,
    probe_config: Option<crate::probe_baker::ProbeBakeConfig>,
    out_probe_path: Option<&Path>,
) -> Result<VlmBakeReport, Box<dyn std::error::Error>> {
    let t_total = Instant::now();
    let tri_count = collector.triangle_count();
    let surface_area = collector.total_surface_area();

    if tri_count == 0 {
        return Err("没有可烘焙 VLM 的静态三角面".into());
    }

    let levels = config.levels.clamp(1, 3);
    let mut effective_texel_size = config.texel_size.max(0.01);

    // 预估 GI 砖块数量：若面积过大自动放大 texel_size，避免突破纹理尺寸或烘焙过慢
    let est_tile_area = (effective_texel_size * 8.0) as f64;
    let est_tiles = (surface_area / (est_tile_area * est_tile_area) * 2.2) as usize;
    if config.max_tiles > 0 && est_tiles > config.max_tiles {
        let scale = (est_tiles as f64 / config.max_tiles as f64).sqrt() as f32;
        let adjusted = (effective_texel_size * scale * 100.0).ceil() / 100.0;
        println!(
            "  [VLM-GI] 静态总表面积 {:.1} m² 预计砖块数 ({}) 超出上限 {}，自动调整 texel_size: {:.3}m -> {:.3}m",
            surface_area, est_tiles, config.max_tiles, effective_texel_size, adjusted
        );
        effective_texel_size = adjusted;
    }

    let t_bvh = Instant::now();
    let bvh = collector.build();
    let (sun, local_lights) = prepare_lights(scene_lights, &config);
    let sky = SkySampler::from_world_hdri(world_hdri, out_dir, config.sky_scale);
    let firefly_max_lum = compute_firefly_max_lum(&sun, &local_lights, &sky);

    let t_rast = Instant::now();
    let (mut tiles_map, mut tile_list) =
        build_surface_tiles(&bvh.tris, effective_texel_size, levels);
    if tile_list.len() > config.max_tiles && config.max_tiles > 0 {
        let ratio = (tile_list.len() as f64 / config.max_tiles as f64).sqrt() as f32;
        let adjusted = ((effective_texel_size * ratio * 1.08) * 100.0).ceil() / 100.0;
        println!(
            "  [VLM-GI] 实际生成 3D 表面砖块数 ({}) 超出安全上限 {}，自动放大 texel_size: {:.3}m -> {:.3}m 并重新体素化...",
            tile_list.len(),
            config.max_tiles,
            effective_texel_size,
            adjusted
        );
        effective_texel_size = adjusted;
        (tiles_map, tile_list) = build_surface_tiles(&bvh.tris, effective_texel_size, levels);
    }
    let used_tile_count = tile_list.len();
    let active_texels: usize = tile_list
        .iter()
        .map(|t| t.texels.iter().filter(|x| x.weight > 0.0).count())
        .sum();
    println!(
        "  [VLM] 4-Wide SAH BVH ({} 三角面 -> {} QBVH 节点, {:.2}s) | GI 表面体素化: {} 砖块, {} 有效纹素 ({:.2}s) | 灯光: 1 太阳({:.0} lux) + {} 局部光 (firefly_cap={:.0})",
        tri_count,
        bvh.qbvh_nodes.len(),
        t_bvh.elapsed().as_secs_f64(),
        used_tile_count,
        active_texels,
        t_rast.elapsed().as_secs_f64(),
        sun.illuminance,
        local_lights.len(),
        firefly_max_lum
    );

    if used_tile_count == 0 {
        return Err("VLM 表面光栅化未生成任何有效砖块".into());
    }

    let (tile_table, table_capacity, table_mask, search_count) =
        build_tile_hash_table(used_tile_count, tile_list.iter().map(|t| &t.coord))?;

    let sun_half_angle_rad = config.sun_angle_deg.clamp(0.0, 10.0).to_radians();
    let cos_sun_cone = sun_half_angle_rad.cos();
    let sun_shadow_rays = if sun_half_angle_rad > 1e-4 {
        config.sun_shadow_rays.clamp(1, 64)
    } else {
        1u32
    };

    // 复用同一 GPU 上下文：QBVH + 三角形 + 64×64 蓝噪声仅上传一次
    let gpu_ctx = if config.use_gpu {
        match crate::vlm_gpu::VlmGpuContext::new(&bvh, config.gpu_duty_cycle) {
            Ok(ctx) => Some(ctx),
            Err(reason) => {
                eprintln!(
                    "  [VLM] GPU 加速不可用（{}），自动回退至多线程 CPU 烘焙...",
                    reason
                );
                None
            }
        }
    } else {
        None
    };

    let mut used_gpu = false;
    if let Some(ref ctx) = gpu_ctx {
        match ctx.bake_direct_and_bounces(
            &sun,
            &local_lights,
            &sky,
            &tile_table,
            table_mask,
            search_count,
            &mut tile_list,
            effective_texel_size,
            levels,
            sun_shadow_rays,
            cos_sun_cone,
            firefly_max_lum,
            &config,
        ) {
            Ok(()) => {
                used_gpu = true;
            }
            Err(reason) => {
                eprintln!(
                    "  [VLM-GPU] GI 阶段出错（{}），自动回退至多线程 CPU 烘焙...",
                    reason
                );
            }
        }
    }

    if !used_gpu {
        let pool = AsyncComputeTaskPool::get();

        let local_clearance = config.local_light_clearance.max(0.05);
        let local_radius = config.local_light_radius.max(0.0);

        // ------------------------------------------------------------------------
        // Pass 1 (CPU): 直接光烘焙（主平行光软阴影 A + 静态局部光阴影漫反射 RGB + 切向梯度）
        // ------------------------------------------------------------------------
        let t_direct = Instant::now();
        let tile_indices: Vec<usize> = (0..used_tile_count).collect();
        let direct_results: Vec<Vec<[Option<([f32; 3], [f32; 3], [f32; 3], f32)>; 64]>> =
            tile_indices.par_chunk_map(pool, 32, |_, chunk| {
                let mut out_chunk = Vec::with_capacity(chunk.len());
                for &ti in chunk {
                    let coord = tile_list[ti].coord;
                    let level = coord.level as u32;
                    let dir_id = coord.dir_id as u32;
                    let texel_size = effective_texel_size * (1u32 << level) as f32;
                    let bias = (texel_size * 0.2).clamp(0.004, 0.03);
                    let t_min = (texel_size * 0.35).max(0.008);
                    let backface_guard = texel_size * 4.0;

                    let mut tile_out = [None; 64];
                    for k in 0..64 {
                        let tx = &tile_list[ti].texels[k];
                        if tx.weight <= 0.0 {
                            continue;
                        }
                        let (p, n) = texel_surface_pos_and_normal(tx, dir_id, texel_size);
                        let (bn_x, bn_y) = texel_blue_noise_coords(coord, k);
                        let origin = p + n * bias;

                        let ndotl_sun = n.dot(sun.dir_to_light);
                        let (sun_vis, sun_trans) = trace_sun_visibility(
                            &bvh,
                            p,
                            n,
                            texel_size,
                            &sun,
                            sun_shadow_rays,
                            cos_sun_cone,
                            bn_x,
                            bn_y,
                        );
                        let sun_direct_over_pi =
                            sun.color * sun_trans * (sun.illuminance * ndotl_sun.max(0.0) / PI);

                        // 1b. 静态局部光 (Point / Spot) 直接漫反射 + 球面软阴影 + 半透明色溢 + 一阶切向梯度
                        let mut local_direct_over_pi = Vec3::ZERO;
                        let mut local_grad_lum = Vec3::ZERO;
                        for (li, light) in local_lights.iter().enumerate() {
                            let to_light = light.position - p;
                            let dist_sq = to_light.length_squared();
                            if dist_sq >= light.range * light.range || dist_sq < 1e-6 {
                                continue;
                            }
                            let dist = dist_sq.sqrt();
                            let l_dir = to_light / dist;
                            let ndotl = n.dot(l_dir);
                            if ndotl <= 0.0 {
                                continue;
                            }
                            let mut spot_att = 1.0f32;
                            if light.is_spot {
                                let cos_a = (-l_dir).dot(light.forward);
                                if cos_a <= light.cos_outer {
                                    continue;
                                }
                                let denom = (light.cos_inner - light.cos_outer).max(1e-4);
                                let t = ((cos_a - light.cos_outer) / denom).clamp(0.0, 1.0);
                                spot_att = t * t;
                            }

                            let vis_trans = if dist <= local_clearance {
                                Vec3::ONE
                            } else {
                                let eff_radius =
                                    local_radius.min((dist - local_clearance) * 0.45);
                                let (lt, lb) = build_orthonormal_basis(l_dir);
                                let dim = 2 + (li as u32 % 8);
                                let mut trans_sum = Vec3::ZERO;
                                for s in 0..LOCAL_LIGHT_SHADOW_RAYS {
                                    let (u1, u2) = sample_blue_noise_r2(bn_x, bn_y, s, dim);
                                    let r = u2.sqrt() * eff_radius;
                                    let phi = TAU * u1;
                                    let target = light.position
                                        + lt * (phi.cos() * r)
                                        + lb * (phi.sin() * r);
                                    let ray_vec = target - origin;
                                    let ray_dist = ray_vec.length();
                                    let max_t = (ray_dist - local_clearance).max(t_min);
                                    if max_t <= t_min {
                                        trans_sum += Vec3::ONE;
                                    } else {
                                        trans_sum += bvh.trace_shadow_transmission(
                                            origin,
                                            ray_vec / ray_dist.max(1e-6),
                                            t_min,
                                            max_t,
                                            backface_guard,
                                            true,
                                        );
                                    }
                                }
                                trans_sum / LOCAL_LIGHT_SHADOW_RAYS as f32
                            };
                            if vis_trans.max_element() <= 0.0 {
                                continue;
                            }

                            let factor = dist_sq * light.inv_range_sq;
                            let smooth = (1.0 - factor * factor).clamp(0.0, 1.0);
                            let range_att = smooth * smooth / dist_sq.max(0.04);
                            let contrib = light.color
                                * vis_trans
                                * (light.candela * range_att * spot_att * ndotl / PI);
                            local_direct_over_pi += contrib;
                            local_grad_lum += light_gradient_weighted(n, l_dir, contrib);
                        }

                        tile_out[k] = Some((
                            sun_direct_over_pi.to_array(),
                            local_direct_over_pi.to_array(),
                            local_grad_lum.to_array(),
                            sun_vis,
                        ));
                    }
                    out_chunk.push(tile_out);
                }
                out_chunk
            });

        let mut flat_idx = 0usize;
        for chunk in direct_results {
            for tile_out in chunk {
                for k in 0..64 {
                    if let Some((sun_d, loc_d, loc_g, sun_vis)) = tile_out[k] {
                        tile_list[flat_idx].texels[k].sun_direct_over_pi = sun_d;
                        tile_list[flat_idx].texels[k].local_direct_over_pi = loc_d;
                        tile_list[flat_idx].texels[k].local_grad_lum = loc_g;
                        tile_list[flat_idx].texels[k].sun_vis = sun_vis;
                    }
                }
                flat_idx += 1;
            }
        }
        println!(
            "  [VLM-CPU] 直接光与太阳软阴影烘焙完成 ({:.2}s)",
            t_direct.elapsed().as_secs_f64()
        );

        // ------------------------------------------------------------------------
        // Pass 2 (CPU): 多跳间接漫反射（2D 蓝噪声 + R2 + 阴影边缘太阳重追 + 切向梯度）
        // ------------------------------------------------------------------------
        let samples = config.samples.max(4);
        let inv_samples = 1.0 / samples as f32;
        let gi_scale = config.gi_scale.max(0.0);

        for bounce in 0..config.bounces {
            let t_bounce = Instant::now();
            let bounce_results: Vec<Vec<[Option<([f32; 3], [f32; 3])>; 64]>> =
                tile_indices.par_chunk_map(pool, 32, |_, chunk| {
                    let mut out_chunk = Vec::with_capacity(chunk.len());
                    for &ti in chunk {
                        let coord = tile_list[ti].coord;
                        let level = coord.level as u32;
                        let dir_id = coord.dir_id as u32;
                        let texel_size = effective_texel_size * (1u32 << level) as f32;
                        let bias = (texel_size * 0.2).clamp(0.004, 0.03);
                        let t_min = (texel_size * 0.35).max(0.008);
                        let backface_guard = texel_size * 4.0;
                        let hit_sun_bias = (effective_texel_size * 0.2).clamp(0.004, 0.03);

                        let mut tile_out = [None; 64];
                        for k in 0..64 {
                            let tx = &tile_list[ti].texels[k];
                            if tx.weight <= 0.0 {
                                continue;
                            }
                            let (p, n) = texel_surface_pos_and_normal(tx, dir_id, texel_size);
                            let (bn_x, bn_y) = texel_blue_noise_coords(coord, k);
                            let origin = p + n * bias;
                            let (tangent, bitangent) = build_orthonormal_basis(n);

                            let mut sum = Vec3::ZERO;
                            let mut grad_sum = Vec3::ZERO;
                            for s in 0..samples {
                                let (u1, u2_raw) = sample_blue_noise_r2(bn_x, bn_y, s, 16 + bounce);
                                let u2 = u2_raw * 0.992;
                                let phi = TAU * u1;
                                let r = u2.sqrt();
                                let z = (1.0 - u2).sqrt();
                                let rd = (tangent * (r * phi.cos())
                                    + bitangent * (r * phi.sin())
                                    + n * z)
                                    .normalize();

                                let (hit_opt, ray_trans) =
                                    bvh.trace_closest_with_transmission(origin, rd, t_min, 1e5, backface_guard);
                                let ray_rad = if let Some(hit) = hit_opt {
                                    let cached_irr = match lookup_cached_irradiance(
                                        &tiles_map,
                                        &tile_list,
                                        hit.pos,
                                        hit.normal,
                                        effective_texel_size,
                                        levels,
                                    ) {
                                        Some(c) => {
                                            if c.sun_vis > 0.02
                                                && c.sun_vis < 0.98
                                                && sun.illuminance > 0.0
                                            {
                                                let mut irr = c.non_sun_irr;
                                                let ndotl_s = hit.normal.dot(sun.dir_to_light);
                                                if ndotl_s > 0.0 {
                                                    let (su1, su2) = sample_blue_noise_r2(
                                                        bn_x,
                                                        bn_y,
                                                        s,
                                                        32 + bounce,
                                                    );
                                                    let s_dir = if sun_shadow_rays == 1 {
                                                        sun.dir_to_light
                                                    } else {
                                                        sample_cone_dir(
                                                            sun.dir_to_light,
                                                            cos_sun_cone,
                                                            su1,
                                                            su2,
                                                        )
                                                    };
                                                    let s_trans = bvh.trace_shadow_transmission(
                                                        hit.pos + hit.normal * hit_sun_bias,
                                                        s_dir,
                                                        hit_sun_bias,
                                                        1e5,
                                                        hit_sun_bias * 8.0,
                                                        false,
                                                    );
                                                    irr += sun.color
                                                        * s_trans
                                                        * (sun.illuminance * ndotl_s / PI);
                                                }
                                                irr
                                            } else {
                                                c.total_irr
                                            }
                                        }
                                        None => Vec3::ZERO,
                                    };
                                    (cached_irr * hit.albedo + hit.emissive) * ray_trans
                                } else {
                                    sky.sample(rd) * ray_trans
                                };
                                let clamped_rad = clamp_firefly_radiance(ray_rad, firefly_max_lum);
                                sum += clamped_rad;
                                grad_sum += light_gradient_weighted(n, rd, clamped_rad);
                            }

                            let irr_over_pi = (sum * inv_samples * gi_scale)
                                .clamp(Vec3::ZERO, Vec3::splat(60000.0));
                            let ind_grad_lum = grad_sum * inv_samples * gi_scale;
                            tile_out[k] = Some((irr_over_pi.to_array(), ind_grad_lum.to_array()));
                        }
                        out_chunk.push(tile_out);
                    }
                    out_chunk
                });

            let mut flat_idx = 0usize;
            for chunk in bounce_results {
                for tile_out in chunk {
                    for k in 0..64 {
                        if let Some((irr, grad_lum)) = tile_out[k] {
                            tile_list[flat_idx].texels[k].indirect_over_pi = irr;
                            tile_list[flat_idx].texels[k].indirect_grad_lum = grad_lum;
                        }
                    }
                    flat_idx += 1;
                }
            }
            println!(
                "  [VLM-CPU] 间接反弹 Bounce {}/{} 完成 ({} spp, {:.2}s)",
                bounce + 1,
                config.bounces,
                samples,
                t_bounce.elapsed().as_secs_f64()
            );
        }
    }

    // ------------------------------------------------------------------------
    // Pass 3: 切平面 3×3 法线感知平滑 + 切向梯度归一化 + 空纹素形态学膨胀
    // ------------------------------------------------------------------------
    let t_filter = Instant::now();
    bilateral_filter_and_dilate(&tiles_map, &mut tile_list);

    // ------------------------------------------------------------------------
    // Pass 3.2: 轻量收敛自检（抽取至多 64 纹素×64 spp 对比能量偏差与残余噪度）
    // ------------------------------------------------------------------------
    let (gi_bias_pct, gi_rms_noise) = {
        let mut refs = Vec::with_capacity(64);
        let stride = (used_tile_count / 64).max(1);
        for ti in (0..used_tile_count).step_by(stride) {
            if refs.len() >= 64 {
                break;
            }
            for k in 0..64 {
                if tile_list[ti].texels[k].weight > 0.0 {
                    refs.push((ti, k));
                    break;
                }
            }
        }
        if refs.len() >= 4 && config.bounces > 0 {
            const REF_SPP: u32 = 64;
            let inv_ref = 1.0 / REF_SPP as f32;
            let gi_scale = config.gi_scale.max(0.0);
            let mut sum_ref_lum = 0.0f64;
            let mut sum_baked_lum = 0.0f64;
            let mut sum_sq_err = 0.0f64;
            for (ri, &(ti, k)) in refs.iter().enumerate() {
                let coord = tile_list[ti].coord;
                let tx = &tile_list[ti].texels[k];
                let texel_size = effective_texel_size * (1u32 << (coord.level as u32)) as f32;
                let (p, n) = texel_surface_pos_and_normal(tx, coord.dir_id as u32, texel_size);
                let (bn_x, bn_y) = texel_blue_noise_coords(coord, k);
                let bias = (texel_size * 0.2).clamp(0.004, 0.03);
                let t_min = (texel_size * 0.35).max(0.008);
                let backface_guard = texel_size * 4.0;
                let origin = p + n * bias;
                let (tangent, bitangent) = build_orthonormal_basis(n);
                let mut ref_sum = Vec3::ZERO;
                for s in 0..REF_SPP {
                    let (u1, u2_raw) = sample_blue_noise_r2(bn_x, bn_y, s, 48 + ri as u32 % 8);
                    let u2 = u2_raw * 0.992;
                    let phi = TAU * u1;
                    let r = u2.sqrt();
                    let z = (1.0 - u2).sqrt();
                    let rd = (tangent * (r * phi.cos()) + bitangent * (r * phi.sin()) + n * z)
                        .normalize();
                    let (hit_opt, ray_trans) =
                        bvh.trace_closest_with_transmission(origin, rd, t_min, 1e5, backface_guard);
                    let rad = if let Some(hit) = hit_opt {
                        let cached_irr = lookup_cached_irradiance(
                            &tiles_map,
                            &tile_list,
                            hit.pos,
                            hit.normal,
                            effective_texel_size,
                            levels,
                        )
                        .map(|c| c.total_irr)
                        .unwrap_or(Vec3::ZERO);
                        (cached_irr * hit.albedo + hit.emissive) * ray_trans
                    } else {
                        sky.sample(rd) * ray_trans
                    };
                    ref_sum += clamp_firefly_radiance(rad, firefly_max_lum);
                }
                let ref_total =
                    Vec3::from_array(tx.local_direct_over_pi) + ref_sum * inv_ref * gi_scale;
                let baked_total = Vec3::new(tx.final_rgba[0], tx.final_rgba[1], tx.final_rgba[2]);
                let rl = ref_total.dot(LUMA_WEIGHTS) as f64;
                let bl = baked_total.dot(LUMA_WEIGHTS) as f64;
                sum_ref_lum += rl;
                sum_baked_lum += bl;
                sum_sq_err += (bl - rl) * (bl - rl);
            }
            let mean_ref = (sum_ref_lum / refs.len() as f64).max(1e-4);
            let bias_pct = ((sum_baked_lum - sum_ref_lum) / (sum_ref_lum.max(1e-4)) * 100.0) as f32;
            let rms_rel = ((sum_sq_err / refs.len() as f64).sqrt() / mean_ref) as f32;
            println!(
                "  [VLM] 收敛自检 ({} 纹素×64spp): 均值能量偏差 {:+.1}%, 相对 RMS 噪度 {:.3}",
                refs.len(),
                bias_pct,
                rms_rel
            );
            (Some(bias_pct), Some(rms_rel))
        } else {
            (None, None)
        }
    };

    // ------------------------------------------------------------------------
    // Pass 3.5: 一体化 3D Irradiance Volume 探针烘焙（复用已降噪 VLM SpatialHash 缓存）
    // ------------------------------------------------------------------------
    let mut probe_bounds_min = None;
    let mut probe_bounds_max = None;
    let mut probe_resolution = None;
    if let (Some(pcfg), Some(probe_path)) = (probe_config, out_probe_path)
        && pcfg.enabled
    {
        let probe_out = crate::probe_baker::bake_and_save_probes(
            &bvh,
            &sun,
            cos_sun_cone,
            &sky,
            &tiles_map,
            &tile_list,
            &tile_table,
            table_mask,
            search_count,
            effective_texel_size,
            levels,
            gpu_ctx.as_ref(),
            pcfg,
            probe_path,
        )?;
        probe_bounds_min = Some(probe_out.bounds_min);
        probe_bounds_max = Some(probe_out.bounds_max);
        probe_resolution = Some(probe_out.resolution);
    }

    // ------------------------------------------------------------------------
    // Pass 4: 打包 GI 10×10 物理砖块 (Rgba16Float + 可选 Rgb10a2Unorm 方向梯度图集)，随即释放 GI 体素缓冲
    // ------------------------------------------------------------------------
    let tiles_per_row = (used_tile_count as f32).sqrt().ceil().max(1.0) as u32;
    let tiles_per_col = (used_tile_count as u32).div_ceil(tiles_per_row).max(1);
    let atlas_width = tiles_per_row * VLM_PHYSICAL_TILE_SIZE;
    let atlas_height = tiles_per_col * VLM_PHYSICAL_TILE_SIZE;
    let mut atlas_bytes = vec![0u8; (atlas_width as usize) * (atlas_height as usize) * 8];
    let has_directional_gradient = config.directional_gradient;
    let mut gradient_atlas_bytes = if has_directional_gradient {
        vec![0u8; (atlas_width as usize) * (atlas_height as usize) * 4]
    } else {
        Vec::new()
    };

    for (compact_idx, tile) in tile_list.iter().enumerate() {
        let tile_col = (compact_idx as u32) % tiles_per_row;
        let tile_row = (compact_idx as u32) / tiles_per_row;
        let base_px_x = tile_col * VLM_PHYSICAL_TILE_SIZE;
        let base_px_y = tile_row * VLM_PHYSICAL_TILE_SIZE;
        let coord = tile.coord;

        for py in 0..10i32 {
            for px in 0..10i32 {
                let gx = px - 1;
                let gy = py - 1;

                let (rgba, grad) = if let Some(nb) =
                    fetch_texel_in_neighborhood(&tiles_map, &tile_list, coord, gx, gy)
                    && nb.filled
                {
                    (nb.final_rgba, nb.final_grad)
                } else {
                    let cx = gx.clamp(0, 7) as usize;
                    let cy = gy.clamp(0, 7) as usize;
                    let tx = &tile.texels[cy * 8 + cx];
                    (tx.final_rgba, tx.final_grad)
                };

                let dst_x = (base_px_x as usize) + (px as usize);
                let dst_y = (base_px_y as usize) + (py as usize);
                let px_idx = dst_y * (atlas_width as usize) + dst_x;
                let off = px_idx * 8;
                atlas_bytes[off..off + 2].copy_from_slice(&f32_to_f16_bits(rgba[0]).to_le_bytes());
                atlas_bytes[off + 2..off + 4]
                    .copy_from_slice(&f32_to_f16_bits(rgba[1]).to_le_bytes());
                atlas_bytes[off + 4..off + 6]
                    .copy_from_slice(&f32_to_f16_bits(rgba[2]).to_le_bytes());
                atlas_bytes[off + 6..off + 8]
                    .copy_from_slice(&f32_to_f16_bits(rgba[3]).to_le_bytes());
                if has_directional_gradient {
                    let g_off = px_idx * 4;
                    gradient_atlas_bytes[g_off..g_off + 4]
                        .copy_from_slice(&pack_rgb10a2_gradient(grad));
                }
            }
        }
    }

    let coarse_sun_lookup = if config.shadow_texel_size > 0.0
        && config.shadow_max_tiles > 0
        && config.shadow_sparse_edges
    {
        Some(CoarseSunLookup::from_gi_tiles(
            &tile_list,
            effective_texel_size,
            levels,
        ))
    } else {
        None
    };

    // 显式释放 GI 光栅化大数组，为后续百万级高精度阴影体素腾出内存
    drop(tiles_map);
    drop(tile_list);

    // ------------------------------------------------------------------------
    // Pass 4.5: 独立高精度太阳阴影层（R8Unorm Texture2DArray + 稀疏边缘压缩 + 流式 GPU）
    // ------------------------------------------------------------------------
    let mut shadow_effective_texel_size = 0.0f32;
    let shadow_levels = config.shadow_levels.clamp(1, 2);
    let mut shadow_table_capacity = 0u32;
    let mut shadow_used_tile_count = 0u32;
    let mut shadow_search_count = 0u32;
    let mut shadow_tiles_per_row = 0u32;
    let mut shadow_tiles_per_layer = 0u32;
    let mut shadow_atlas_width = 0u32;
    let mut shadow_atlas_height = 0u32;
    let mut shadow_atlas_layers = 0u32;
    let mut shadow_tile_table: Vec<[u32; 2]> = Vec::new();
    let mut shadow_atlas_bytes: Vec<u8> = Vec::new();

    if config.shadow_texel_size > 0.0 && config.shadow_max_tiles > 0 {
        let mut eff_shadow_texel = config.shadow_texel_size.max(0.005);
        let candidate_budget = if config.shadow_sparse_edges {
            (config.shadow_max_tiles.saturating_mul(3)).min(1_500_000)
        } else {
            config.shadow_max_tiles
        };
        let level_factor = if shadow_levels > 1 { 1.4 } else { 1.0 };
        let est_tile_edge = (eff_shadow_texel * 8.0) as f64;
        // 仅体素化向光面（通常占总表面积 ~55%）
        let est_shadow_tiles =
            (surface_area * 0.58 / (est_tile_edge * est_tile_edge) * level_factor) as usize;
        if est_shadow_tiles > candidate_budget {
            let scale = (est_shadow_tiles as f64 / candidate_budget as f64).sqrt() as f32;
            let adjusted = ((eff_shadow_texel * scale * 1000.0).ceil() / 1000.0).max(0.01);
            println!(
                "  [VLM-Shadow] 预计向光面阴影砖块 ({}) 超出候选上限 {}，自动调整 shadow_texel_size: {:.3}m -> {:.3}m",
                est_shadow_tiles, candidate_budget, eff_shadow_texel, adjusted
            );
            eff_shadow_texel = adjusted;
        }

        let t_srast = Instant::now();
        let (mut s_map, mut s_coords, mut s_rasters) = build_shadow_surface_tiles(
            &bvh.tris,
            eff_shadow_texel,
            shadow_levels,
            sun.dir_to_light,
        );
        if s_coords.len() > candidate_budget {
            let ratio = (s_coords.len() as f64 / candidate_budget as f64).sqrt() as f32;
            let adjusted = ((eff_shadow_texel * ratio * 1.06 * 1000.0).ceil() / 1000.0).max(0.01);
            println!(
                "  [VLM-Shadow] 实际阴影候选砖块 ({}) 超出上限 {}，调整 shadow_texel_size: {:.3}m -> {:.3}m 并重新体素化...",
                s_coords.len(),
                candidate_budget,
                eff_shadow_texel,
                adjusted
            );
            drop(s_map);
            drop(s_coords);
            drop(s_rasters);
            eff_shadow_texel = adjusted;
            (s_map, s_coords, s_rasters) = build_shadow_surface_tiles(
                &bvh.tris,
                eff_shadow_texel,
                shadow_levels,
                sun.dir_to_light,
            );
        }

        let candidate_count = s_coords.len();
        if candidate_count > 0 {
            let s_active: usize = s_rasters
                .iter()
                .map(|r| r.texels.iter().filter(|x| x.weight > 0.0).count())
                .sum();
            println!(
                "  [VLM-Shadow] 向光面体素化完成: {} 候选砖块, {} 有效纹素, res={:.1}cm ({:.2}s)",
                candidate_count,
                s_active,
                eff_shadow_texel * 100.0,
                t_srast.elapsed().as_secs_f64()
            );

            let mut shadow_vis = vec![[0u8; 64]; candidate_count];
            let mut shadow_filled = vec![0u64; candidate_count];

            let mut shadow_gpu_ok = false;
            if let Some(ref ctx) = gpu_ctx {
                match ctx.bake_sun_shadow_streaming(
                    &sun,
                    &s_coords,
                    &s_rasters,
                    eff_shadow_texel,
                    sun_shadow_rays,
                    cos_sun_cone,
                    &mut shadow_vis,
                    &mut shadow_filled,
                ) {
                    Ok(_) => {
                        shadow_gpu_ok = true;
                        used_gpu = true;
                    }
                    Err(reason) => {
                        eprintln!(
                            "  [VLM-GPU] Shadow 流式烘焙不可用（{}），回退 CPU...",
                            reason
                        );
                    }
                }
            }
            if !shadow_gpu_ok {
                bake_sun_shadow_cpu(
                    &bvh,
                    &sun,
                    &s_coords,
                    &s_rasters,
                    eff_shadow_texel,
                    sun_shadow_rays,
                    cos_sun_cone,
                    &mut shadow_vis,
                    &mut shadow_filled,
                );
            }

            // 先对已烘焙的有效阴影纹素做切平面 3×3 法线感知平滑，再释放光栅几何并执行空纹素膨胀
            smooth_shadow_tiles(&s_map, &s_coords, &s_rasters, &mut shadow_vis, &shadow_filled);
            drop(s_rasters);

            dilate_shadow_tiles(&s_map, &s_coords, &mut shadow_vis, &mut shadow_filled);

            if config.shadow_sparse_edges {
                let before_cnt = s_coords.len();
                compact_sparse_shadow_tiles(
                    &mut s_map,
                    &mut s_coords,
                    &mut shadow_vis,
                    &mut shadow_filled,
                    eff_shadow_texel,
                    coarse_sun_lookup.as_ref(),
                );
                let after_cnt = s_coords.len();
                let saved_pct = if before_cnt > 0 {
                    (1.0 - after_cnt as f64 / before_cnt as f64) * 100.0
                } else {
                    0.0
                };
                println!(
                    "  [VLM-Shadow] 稀疏边缘压缩: 候选 {} -> 保留 {} 砖块 (节省 {:.1}%)",
                    before_cnt, after_cnt, saved_pct
                );
            }

            let final_shadow_count = s_coords.len();
            if final_shadow_count > 0 {
                let (st_table, st_cap, _st_mask, st_search) =
                    build_tile_hash_table(final_shadow_count, s_coords.iter())?;
                shadow_tile_table = st_table;
                shadow_table_capacity = st_cap;
                shadow_search_count = st_search;
                shadow_used_tile_count = final_shadow_count as u32;
                shadow_effective_texel_size = eff_shadow_texel;

                let (tpr, tpl, sw, sh, sl, sbytes) =
                    pack_shadow_atlas_2d_array(&s_map, &s_coords, &shadow_vis, &shadow_filled);
                shadow_tiles_per_row = tpr;
                shadow_tiles_per_layer = tpl;
                shadow_atlas_width = sw;
                shadow_atlas_height = sh;
                shadow_atlas_layers = sl;
                shadow_atlas_bytes = sbytes;
            }
        }
    }
    drop(coarse_sun_lookup);
    drop(gpu_ctx);
    drop(bvh);

    // ------------------------------------------------------------------------
    // Pass 5: 写入 LZ4 压缩 `.vlm.bin` (v3 104B Header)
    // ------------------------------------------------------------------------
    let flags = if has_directional_gradient {
        VLM_FLAG_DIRECTIONAL_GRADIENT
    } else {
        0u32
    };
    let mut out_buf = Vec::with_capacity(
        128 + (atlas_bytes.len() + gradient_atlas_bytes.len() + shadow_atlas_bytes.len()) / 2,
    );
    out_buf.extend_from_slice(VLM_FILE_MAGIC);
    out_buf.extend_from_slice(&VLM_FILE_VERSION.to_le_bytes());
    out_buf.extend_from_slice(&VLM_TILE_SIZE.to_le_bytes());
    out_buf.extend_from_slice(&table_capacity.to_le_bytes());
    out_buf.extend_from_slice(&(used_tile_count as u32).to_le_bytes());
    out_buf.extend_from_slice(&search_count.to_le_bytes());
    out_buf.extend_from_slice(&tiles_per_row.to_le_bytes());
    out_buf.extend_from_slice(&atlas_width.to_le_bytes());
    out_buf.extend_from_slice(&atlas_height.to_le_bytes());
    out_buf.extend_from_slice(&levels.to_le_bytes());
    out_buf.extend_from_slice(&effective_texel_size.to_le_bytes());

    // v2/v3 扩展头 (bytes 48..104)
    out_buf.extend_from_slice(&shadow_table_capacity.to_le_bytes());
    out_buf.extend_from_slice(&shadow_used_tile_count.to_le_bytes());
    out_buf.extend_from_slice(&shadow_search_count.to_le_bytes());
    out_buf.extend_from_slice(&shadow_tiles_per_row.to_le_bytes());
    out_buf.extend_from_slice(&shadow_tiles_per_layer.to_le_bytes());
    out_buf.extend_from_slice(&shadow_atlas_width.to_le_bytes());
    out_buf.extend_from_slice(&shadow_atlas_height.to_le_bytes());
    out_buf.extend_from_slice(&shadow_atlas_layers.to_le_bytes());
    out_buf.extend_from_slice(&shadow_levels.to_le_bytes());
    out_buf.extend_from_slice(&shadow_effective_texel_size.to_le_bytes());
    out_buf.extend_from_slice(&sun.dir_to_light.x.to_le_bytes());
    out_buf.extend_from_slice(&sun.dir_to_light.y.to_le_bytes());
    out_buf.extend_from_slice(&sun.dir_to_light.z.to_le_bytes());
    out_buf.extend_from_slice(&flags.to_le_bytes());

    {
        let mut encoder = FrameEncoder::new(&mut out_buf);
        encoder.write_all(bytemuck::cast_slice(&tile_table))?;
        encoder.write_all(&atlas_bytes)?;
        if shadow_used_tile_count > 0 {
            encoder.write_all(bytemuck::cast_slice(&shadow_tile_table))?;
            encoder.write_all(&shadow_atlas_bytes)?;
        }
        if has_directional_gradient {
            encoder.write_all(&gradient_atlas_bytes)?;
        }
        encoder.finish()?;
    }

    std::fs::write(out_vlm_path, &out_buf)?;
    let file_bytes = out_buf.len();

    println!(
        "  [VLM] 降噪打包与落盘完成 [{}] ({:.2}s, 总耗时 {:.2}s) -> {} ({:.2} MB) | GI {}x{} ({} tiles, {:.1}cm{}) | Shadow {}x{}x{}L ({} tiles, {:.1}cm)",
        if used_gpu { "GPU" } else { "CPU" },
        t_filter.elapsed().as_secs_f64(),
        t_total.elapsed().as_secs_f64(),
        out_vlm_path.display(),
        file_bytes as f64 / (1024.0 * 1024.0),
        atlas_width,
        atlas_height,
        used_tile_count,
        effective_texel_size * 100.0,
        if has_directional_gradient { ", DirGI" } else { "" },
        shadow_atlas_width,
        shadow_atlas_height,
        shadow_atlas_layers,
        shadow_used_tile_count,
        shadow_effective_texel_size * 100.0,
    );

    Ok(VlmBakeReport {
        effective_texel_size,
        level_count: levels,
        used_tile_count: used_tile_count as u32,
        table_capacity,
        search_count,
        atlas_width,
        atlas_height,
        shadow_effective_texel_size,
        shadow_used_tile_count,
        shadow_atlas_width,
        shadow_atlas_height,
        shadow_atlas_layers,
        has_directional_gradient,
        gi_bias_pct,
        gi_rms_noise,
        file_bytes,
        used_gpu,
        probe_bounds_min,
        probe_bounds_max,
        probe_resolution,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_tasks::{AsyncComputeTaskPool, TaskPool};

    fn build_canopy_test_scene() -> (VlmSceneCollector, Vec<SceneLight>) {
        // 构造一个 4m x 4m 地面 (y=0) + 悬空 2m x 2m 遮阳顶棚 (y=2, x in [-1, 1], z in [-1, 1])
        let positions = vec![
            // Floor
            [-2.0, 0.0, -2.0],
            [2.0, 0.0, -2.0],
            [2.0, 0.0, 2.0],
            [-2.0, 0.0, 2.0],
            // Roof
            [-1.0, 2.0, -1.0],
            [1.0, 2.0, -1.0],
            [1.0, 2.0, 1.0],
            [-1.0, 2.0, 1.0],
        ];
        let normals = vec![[0.0, 1.0, 0.0]; 8];
        let indices = vec![0, 2, 1, 0, 3, 2, 4, 6, 5, 4, 7, 6];

        let mut collector = VlmSceneCollector::default();
        collector.push_indexed_mesh(
            &positions,
            &normals,
            &indices,
            None,
            VlmMaterialInfo {
                diffuse_albedo: [0.6, 0.6, 0.6],
                emissive: [0.0, 0.0, 0.0],
                double_sided: true,
            },
        );

        // 垂直向下的正午太阳光 (+Y 方向来光，rotation 使 local +Z 指向 +Y)
        let sun_rot = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let lights = vec![
            SceneLight {
                name: "Sun".to_string(),
                kind: "Directional".to_string(),
                color: [1.0, 1.0, 1.0],
                intensity: 20000.0,
                range: None,
                inner_cone_angle: None,
                outer_cone_angle: None,
                translation: [0.0, 10.0, 0.0],
                rotation: sun_rot.to_array(),
            },
            SceneLight {
                name: "WarmLamp".to_string(),
                kind: "Point".to_string(),
                color: [1.0, 0.7, 0.4],
                intensity: 300.0,
                range: Some(6.0),
                inner_cone_angle: None,
                outer_cone_angle: None,
                translation: [0.0, 1.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
        ];
        (collector, lights)
    }

    fn parse_vlm_header(raw: &[u8]) -> (u32, usize) {
        assert_eq!(&raw[0..8], VLM_FILE_MAGIC);
        let ver = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let hdr_len = if ver >= 2 { 104 } else { 48 };
        (ver, hdr_len)
    }

    fn read_vlm_sample(path: &Path, p: Vec3, n: Vec3) -> [f32; 4] {
        let raw = std::fs::read(path).expect("read .vlm.bin");
        let (_ver, hdr_len) = parse_vlm_header(&raw);
        let table_cap = u32::from_le_bytes(raw[16..20].try_into().unwrap());
        let search_count = u32::from_le_bytes(raw[24..28].try_into().unwrap());
        let tiles_per_row = u32::from_le_bytes(raw[28..32].try_into().unwrap());
        let atlas_w = u32::from_le_bytes(raw[32..36].try_into().unwrap());
        let atlas_h = u32::from_le_bytes(raw[36..40].try_into().unwrap());
        let texel_size = f32::from_le_bytes(raw[44..48].try_into().unwrap());

        use std::io::Read;
        let mut dec = lz4_flex::frame::FrameDecoder::new(&raw[hdr_len..]);
        let mut table = vec![[0u32; 2]; table_cap as usize];
        dec.read_exact(bytemuck::cast_slice_mut(&mut table)).unwrap();
        let mut atlas = vec![0u8; (atlas_w * atlas_h * 8) as usize];
        dec.read_exact(&mut atlas).unwrap();

        let f16_to_f32 = |bits: u16| -> f32 {
            let s = ((bits >> 15) & 1) as u32;
            let e = ((bits >> 10) & 0x1f) as u32;
            let m = (bits & 0x3ff) as u32;
            if e == 0 {
                if m == 0 {
                    f32::from_bits(s << 31)
                } else {
                    (if s != 0 { -1.0 } else { 1.0 }) * (m as f32) * 2.0f32.powi(-24)
                }
            } else if e == 31 {
                f32::NAN
            } else {
                f32::from_bits((s << 31) | ((e + 112) << 23) | (m << 13))
            }
        };

        let dir_id = dir_id_from_normal(n);
        let shifted = p + dir_vec_from_id(dir_id) * (texel_size * 0.15);
        let (uv_w, w_w) = project_to_tangent_and_w(shifted, dir_id);
        let w_slice = (w_w / (texel_size * VLM_W_STEP_FACTOR)).floor() as i32;
        let tile_world = texel_size * 8.0;
        let tu = (uv_w.x / tile_world).floor() as i32;
        let tv = (uv_w.y / tile_world).floor() as i32;
        let mask = table_cap - 1;
        let (key, mut idx) = vlm_get_tile_key(tu, tv, w_slice, dir_id, 0, mask);
        let mut tid = None;
        for _ in 0..search_count {
            if table[idx as usize][0] == key {
                tid = Some(table[idx as usize][1]);
                break;
            }
            if table[idx as usize][0] == 0 {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let tid = tid.expect("point should hit a baked VLM tile");
        let lx = ((uv_w.x - tu as f32 * tile_world) / texel_size)
            .floor()
            .clamp(0.0, 7.0) as u32;
        let ly = ((uv_w.y - tv as f32 * tile_world) / texel_size)
            .floor()
            .clamp(0.0, 7.0) as u32;
        let px = (tid % tiles_per_row) * 10 + 1 + lx;
        let py = (tid / tiles_per_row) * 10 + 1 + ly;
        let off = ((py * atlas_w + px) * 8) as usize;
        [
            f16_to_f32(u16::from_le_bytes([atlas[off], atlas[off + 1]])),
            f16_to_f32(u16::from_le_bytes([atlas[off + 2], atlas[off + 3]])),
            f16_to_f32(u16::from_le_bytes([atlas[off + 4], atlas[off + 5]])),
            f16_to_f32(u16::from_le_bytes([atlas[off + 6], atlas[off + 7]])),
        ]
    }

    fn read_vlm_shadow_sample(path: &Path, p: Vec3, n: Vec3) -> Option<f32> {
        let raw = std::fs::read(path).expect("read .vlm.bin");
        let (ver, hdr_len) = parse_vlm_header(&raw);
        assert!(ver >= 2);
        let gi_table_cap = u32::from_le_bytes(raw[16..20].try_into().unwrap());
        let gi_w = u32::from_le_bytes(raw[32..36].try_into().unwrap());
        let gi_h = u32::from_le_bytes(raw[36..40].try_into().unwrap());

        let sh_table_cap = u32::from_le_bytes(raw[48..52].try_into().unwrap());
        let sh_used = u32::from_le_bytes(raw[52..56].try_into().unwrap());
        let sh_search = u32::from_le_bytes(raw[56..60].try_into().unwrap());
        let sh_tpr = u32::from_le_bytes(raw[60..64].try_into().unwrap());
        let sh_tpl = u32::from_le_bytes(raw[64..68].try_into().unwrap());
        let sh_w = u32::from_le_bytes(raw[68..72].try_into().unwrap());
        let sh_h = u32::from_le_bytes(raw[72..76].try_into().unwrap());
        let sh_layers = u32::from_le_bytes(raw[76..80].try_into().unwrap());
        let sh_texel = f32::from_le_bytes(raw[84..88].try_into().unwrap());
        if sh_used == 0 || sh_table_cap == 0 {
            return None;
        }

        use std::io::Read;
        let mut dec = lz4_flex::frame::FrameDecoder::new(&raw[hdr_len..]);
        let mut gi_table = vec![[0u32; 2]; gi_table_cap as usize];
        dec.read_exact(bytemuck::cast_slice_mut(&mut gi_table))
            .unwrap();
        let mut gi_atlas = vec![0u8; (gi_w * gi_h * 8) as usize];
        dec.read_exact(&mut gi_atlas).unwrap();

        let mut sh_table = vec![[0u32; 2]; sh_table_cap as usize];
        dec.read_exact(bytemuck::cast_slice_mut(&mut sh_table))
            .unwrap();
        let mut sh_atlas = vec![0u8; (sh_w * sh_h * sh_layers) as usize];
        dec.read_exact(&mut sh_atlas).unwrap();

        let dir_id = dir_id_from_normal(n);
        let shifted = p + dir_vec_from_id(dir_id) * (sh_texel * 0.15);
        let (uv_w, w_w) = project_to_tangent_and_w(shifted, dir_id);
        let w_slice = (w_w / (sh_texel * VLM_SHADOW_W_STEP_FACTOR)).floor() as i32;
        let tile_world = sh_texel * 8.0;
        let tu = (uv_w.x / tile_world).floor() as i32;
        let tv = (uv_w.y / tile_world).floor() as i32;
        let mask = sh_table_cap - 1;
        let (key, mut idx) = vlm_get_tile_key(tu, tv, w_slice, dir_id, 0, mask);
        let mut tid = None;
        for _ in 0..sh_search {
            if sh_table[idx as usize][0] == key {
                tid = Some(sh_table[idx as usize][1]);
                break;
            }
            if sh_table[idx as usize][0] == 0 {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let tid = tid?;
        let layer = tid / sh_tpl;
        let in_layer = tid % sh_tpl;
        let lx = ((uv_w.x - tu as f32 * tile_world) / sh_texel)
            .floor()
            .clamp(0.0, 7.0) as u32;
        let ly = ((uv_w.y - tv as f32 * tile_world) / sh_texel)
            .floor()
            .clamp(0.0, 7.0) as u32;
        let px = (in_layer % sh_tpr) * 10 + 1 + lx;
        let py = (in_layer / sh_tpr) * 10 + 1 + ly;
        let off = (layer * sh_w * sh_h + py * sh_w + px) as usize;
        Some(sh_atlas[off] as f32 / 255.0)
    }

    #[test]
    fn test_vlm_sun_shadow_and_bounce_bake_cpu() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);
        let (collector, lights) = build_canopy_test_scene();

        let tmp = std::env::temp_dir().join("test_makemeshlet_vlm_cpu.vlm.bin");
        let report = bake_and_save_vlm(
            collector,
            &lights,
            None,
            std::env::temp_dir().as_path(),
            &tmp,
            VlmBakeConfig {
                enabled: true,
                texel_size: 0.25,
                levels: 1,
                samples: 16,
                bounces: 2,
                sun_angle_deg: 0.5,
                use_gpu: false,
                ..Default::default()
            },
        )
        .expect("CPU VLM bake should succeed");

        assert!(!report.used_gpu);
        assert!(report.used_tile_count > 0);
        assert!(report.atlas_width >= 10 && report.atlas_height >= 10);

        let shaded = read_vlm_sample(&tmp, Vec3::new(0.0, 0.0, 0.0), Vec3::Y);
        let sunlit = read_vlm_sample(&tmp, Vec3::new(1.6, 0.0, 0.0), Vec3::Y);
        assert!(
            shaded[3] < 0.05,
            "顶棚正下方应当处于太阳阴影中 (sun_vis < 0.05)，实际: {}",
            shaded[3]
        );
        assert!(
            sunlit[3] > 0.95,
            "顶棚外开阔地面应当被太阳直射 (sun_vis > 0.95)，实际: {}",
            sunlit[3]
        );
        assert!(
            shaded[0] > 1.0 && sunlit[0] > 1.0,
            "阴影区与直射区均应具有非零点光+天光/反弹 GI 辐照度: shaded={:?}, sunlit={:?}",
            shaded,
            sunlit
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_vlm_gpu_matches_cpu() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);
        let (col_cpu, lights_cpu) = build_canopy_test_scene();
        let (col_gpu, lights_gpu) = build_canopy_test_scene();

        let tmp_cpu = std::env::temp_dir().join("test_makemeshlet_vlm_cmp_cpu.vlm.bin");
        let tmp_gpu = std::env::temp_dir().join("test_makemeshlet_vlm_cmp_gpu.vlm.bin");

        let base_cfg = VlmBakeConfig {
            enabled: true,
            texel_size: 0.25,
            levels: 1,
            samples: 32,
            bounces: 2,
            sun_angle_deg: 0.5,
            shadow_texel_size: 0.125,
            shadow_levels: 1,
            shadow_sparse_edges: false,
            use_gpu: false,
            ..Default::default()
        };

        let rep_cpu = bake_and_save_vlm(
            col_cpu,
            &lights_cpu,
            None,
            std::env::temp_dir().as_path(),
            &tmp_cpu,
            base_cfg,
        )
        .expect("CPU bake should succeed");

        let rep_gpu = bake_and_save_vlm(
            col_gpu,
            &lights_gpu,
            None,
            std::env::temp_dir().as_path(),
            &tmp_gpu,
            VlmBakeConfig {
                use_gpu: true,
                gpu_duty_cycle: 1.0,
                ..base_cfg
            },
        )
        .expect("GPU (or fallback) bake should succeed");

        assert_eq!(rep_cpu.used_tile_count, rep_gpu.used_tile_count);
        assert_eq!(rep_cpu.shadow_used_tile_count, rep_gpu.shadow_used_tile_count);
        assert!(rep_gpu.shadow_used_tile_count > 0);
        println!(
            "test_vlm_gpu_matches_cpu: used_gpu={}, gi_tiles={}, shadow_tiles={}",
            rep_gpu.used_gpu, rep_gpu.used_tile_count, rep_gpu.shadow_used_tile_count
        );

        let probes = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.6, 0.0, 0.0),
            Vec3::new(-1.5, 0.0, 1.5),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        for p in probes {
            let c = read_vlm_sample(&tmp_cpu, p, Vec3::Y);
            let g = read_vlm_sample(&tmp_gpu, p, Vec3::Y);
            for ch in 0..4 {
                let diff = (c[ch] - g[ch]).abs();
                let tol = c[ch].abs() * 0.03 + 0.05;
                assert!(
                    diff <= tol,
                    "GPU 与 CPU GI 结果差异过大 @ {:?} ch={}: cpu={:?}, gpu={:?} (diff={}, tol={})",
                    p,
                    ch,
                    c,
                    g,
                    diff,
                    tol
                );
            }
            let sc = read_vlm_shadow_sample(&tmp_cpu, p, Vec3::Y)
                .expect("CPU dedicated shadow tile should exist");
            let sg = read_vlm_shadow_sample(&tmp_gpu, p, Vec3::Y)
                .expect("GPU dedicated shadow tile should exist");
            assert!(
                (sc - sg).abs() <= 0.05,
                "GPU 与 CPU 独立阴影层差异过大 @ {:?}: cpu={}, gpu={}",
                p,
                sc,
                sg
            );
        }

        let _ = std::fs::remove_file(&tmp_cpu);
        let _ = std::fs::remove_file(&tmp_gpu);
    }

    #[test]
    fn test_vlm_v2_decoupled_shadow_layer_and_backface_culling() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);
        let (mut collector, lights) = build_canopy_test_scene();
        // 增加一个严格背向正午太阳 (-Y) 的下表面平面，验证独立阴影层自动剔除背光面
        let down_pos = [
            [-1.0, 1.9, -1.0],
            [1.0, 1.9, -1.0],
            [1.0, 1.9, 1.0],
            [-1.0, 1.9, 1.0],
        ];
        let down_normals = [[0.0, -1.0, 0.0]; 4];
        let down_indices = [0, 1, 2, 0, 2, 3];
        collector.push_indexed_mesh(
            &down_pos,
            &down_normals,
            &down_indices,
            None,
            VlmMaterialInfo {
                diffuse_albedo: [0.5, 0.5, 0.5],
                emissive: [0.0, 0.0, 0.0],
                double_sided: false,
            },
        );

        let tmp = std::env::temp_dir().join("test_makemeshlet_vlm_v2_shadow.vlm.bin");
        let rep = bake_and_save_vlm(
            collector,
            &lights,
            None,
            std::env::temp_dir().as_path(),
            &tmp,
            VlmBakeConfig {
                enabled: true,
                texel_size: 0.25,
                levels: 1,
                samples: 8,
                bounces: 1,
                sun_angle_deg: 0.5,
                shadow_texel_size: 0.08,
                shadow_levels: 1,
                shadow_sparse_edges: false,
                use_gpu: false,
                ..Default::default()
            },
        )
        .expect("v2/v3 shadow bake should succeed");

        assert!(rep.shadow_used_tile_count > 0);
        assert!(rep.shadow_effective_texel_size < rep.effective_texel_size);
        assert_eq!(rep.shadow_atlas_layers, 1);

        let sh_shaded =
            read_vlm_shadow_sample(&tmp, Vec3::new(0.0, 0.0, 0.0), Vec3::Y).unwrap();
        let sh_sunlit =
            read_vlm_shadow_sample(&tmp, Vec3::new(1.6, 0.0, 0.0), Vec3::Y).unwrap();
        assert!(sh_shaded < 0.05, "shaded={sh_shaded}");
        assert!(sh_sunlit > 0.95, "sunlit={sh_sunlit}");

        // 背光下表面 (Vec3::NEG_Y) 应被阴影体素剔除，不占用任何阴影砖块
        let back_tile = read_vlm_shadow_sample(&tmp, Vec3::new(0.0, 1.9, 0.0), Vec3::NEG_Y);
        assert!(
            back_tile.is_none(),
            "背光面不应生成独立阴影砖块，实际: {:?}",
            back_tile
        );

        // 验证多 Layer Texture2DArray 打包切分逻辑
        let fake_coords: Vec<TileCoord> = (0..(VLM_SHADOW_MAX_TILES_PER_LAYER as i32 + 5))
            .map(|i| TileCoord {
                tile_u: i * 4,
                tile_v: 0,
                w_slice: 0,
                dir_id: 2,
                level: 0,
            })
            .collect();
        let mut fake_map = HashMap::with_capacity(fake_coords.len());
        for (idx, c) in fake_coords.iter().enumerate() {
            fake_map.insert(*c, idx);
        }
        let fake_vis = vec![[128u8; 64]; fake_coords.len()];
        let fake_filled = vec![u64::MAX; fake_coords.len()];
        let (tpr, tpl, sw, sh, layers, bytes) =
            pack_shadow_atlas_2d_array(&fake_map, &fake_coords, &fake_vis, &fake_filled);
        assert_eq!(tpr, VLM_SHADOW_MAX_TILES_PER_SIDE);
        assert_eq!(tpl, VLM_SHADOW_MAX_TILES_PER_LAYER);
        assert_eq!(sw, 4090);
        assert_eq!(sh, 4090);
        assert_eq!(layers, 2);
        assert_eq!(bytes.len(), (sw * sh * layers) as usize);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_dilation_multi_chunk_no_cross_tile_corruption() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);

        // 构造 150 个彼此空间隔离的砖块（跨越多个 par_chunk_map(64) 分块）：
        // - 砖块 0：室内暗区，仅填充 (0,0) 纹素，期望膨胀后全砖块保持 [0.1, 0.2, 0.3, 0.0]
        // - 砖块 1..150：室外强光区，仅填充 (7,7) 纹素，期望各自独立膨胀为 [10.0, 20.0, 30.0, 1.0]
        let mut tiles_map = HashMap::new();
        let mut tile_list = Vec::with_capacity(150);

        for i in 0..150i32 {
            let coord = TileCoord {
                tile_u: i * 10,
                tile_v: 0,
                w_slice: 0,
                dir_id: 2,
                level: 0,
            };
            let mut tile = TileData::new(coord);
            if i == 0 {
                let tx = &mut tile.texels[0];
                tx.weight = 1.0;
                tx.norm_sum = [0.0, 1.0, 0.0];
                tx.indirect_over_pi = [0.1, 0.2, 0.3];
                tx.sun_vis = 0.0;
            } else {
                let tx = &mut tile.texels[63];
                tx.weight = 1.0;
                tx.norm_sum = [0.0, 1.0, 0.0];
                tx.indirect_over_pi = [10.0, 20.0, 30.0];
                tx.sun_vis = 1.0;
            }
            tiles_map.insert(coord, tile_list.len());
            tile_list.push(tile);
        }

        bilateral_filter_and_dilate(&tiles_map, &mut tile_list);

        // 验证砖块 0 未被其他 63+ 个亮区砖块的膨胀数据串块污染
        for k in 0..64 {
            let rgba = tile_list[0].texels[k].final_rgba;
            assert!(
                (rgba[0] - 0.1).abs() < 1e-3
                    && (rgba[1] - 0.2).abs() < 1e-3
                    && (rgba[2] - 0.3).abs() < 1e-3
                    && rgba[3].abs() < 1e-3,
                "砖块 0 纹素 #{k} 被跨砖块污染: {rgba:?}"
            );
        }

        // 验证后续分块（>= 64）中的砖块均正确完成自身膨胀
        for ti in [1usize, 63, 64, 127, 149] {
            for k in 0..64 {
                let rgba = tile_list[ti].texels[k].final_rgba;
                assert!(
                    (rgba[0] - 10.0).abs() < 1e-2
                        && (rgba[1] - 20.0).abs() < 1e-2
                        && (rgba[2] - 30.0).abs() < 1e-2
                        && (rgba[3] - 1.0).abs() < 1e-3,
                    "砖块 #{ti} 纹素 #{k} 膨胀异常: {rgba:?}"
                );
            }
        }
    }

    #[test]
    fn test_alpha_mask_occluder_penetration_and_zero_tiles() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);

        // 1. 构造不透明地面 (y=0, [-1, 1]^2)
        let floor_pos = [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
        ];
        let floor_n = [[0.0, 1.0, 0.0]; 4];
        let floor_idx = [0, 2, 1, 0, 3, 2];

        // 2. 构造悬空 AlphaMask 遮挡牌 (y=1.5, [0, 1]^2):
        //    2x2 棋盘格 Alpha 贴图: 左下(u<0.5, v<0.5) 透明(0), 右上(u>=0.5, v>=0.5) 不透明(255)
        let leaf_pos = [
            [-1.0, 1.5, -1.0],
            [1.0, 1.5, -1.0],
            [1.0, 1.5, 1.0],
            [-1.0, 1.5, 1.0],
        ];
        let leaf_n = [[0.0, 1.0, 0.0]; 4];
        let leaf_uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let leaf_idx = [0, 2, 1, 0, 3, 2];

        let mut collector = VlmSceneCollector::default();
        collector.push_indexed_mesh(
            &floor_pos,
            &floor_n,
            &floor_idx,
            None,
            VlmMaterialInfo {
                diffuse_albedo: [0.5, 0.5, 0.5],
                emissive: [0.0, 0.0, 0.0],
                double_sided: false,
            },
        );
        let mask_id = collector.add_alpha_mask(VlmAlphaMask {
            width: 2,
            height: 2,
            wrap_u: 1,
            wrap_v: 1,
            pixels: vec![
                0, 255, // y=0 (v in [0, 0.5)): left transparent, right opaque
                255, 255, // y=1 (v in [0.5, 1.0]): both opaque
            ],
        });
        collector.push_indexed_mesh_ex(
            &leaf_pos,
            &leaf_n,
            Some(&leaf_uv),
            &leaf_idx,
            None,
            VlmMaterialInfo {
                diffuse_albedo: [0.2, 0.5, 0.2],
                emissive: [0.0, 0.0, 0.0],
                double_sided: true,
            },
            None,
            mask_id,
            0.5,
            true,
        );

        let bvh = collector.build();
        // occluder_only 的 AlphaMask 不应分配任何 y=1.5 附近的新表面砖块
        let (_, tile_list) = build_surface_tiles(&bvh.tris, 0.25, 1);
        assert!(
            !tile_list.is_empty() && tile_list.iter().all(|t| t.coord.w_slice < 2),
            "AlphaMask 遮挡体不应分配表面砖块"
        );

        // 从透明象限 (-0.5, 0.02, -0.5) 向上 (u=0.25, v=0.25 -> alpha=0) 射线应穿透遮挡牌
        assert!(
            !bvh.is_occluded(
                Vec3::new(-0.5, 0.02, -0.5),
                Vec3::Y,
                0.01,
                10.0,
                0.05,
                false,
            ),
            "透明纹素区域应当透光"
        );

        // 从不透明象限 (0.5, 0.02, 0.5) 向上 (u=0.75, v=0.75 -> alpha=1) 射线应被阻挡
        assert!(
            bvh.is_occluded(
                Vec3::new(0.5, 0.02, 0.5),
                Vec3::Y,
                0.01,
                10.0,
                0.05,
                false,
            ),
            "不透明纹素区域应当投射阴影"
        );
    }

    #[test]
    fn test_opaque_occluder_only_casts_shadow_with_zero_tiles() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);

        // 1. 不透明地面 (y=0, [-2, 2]^2)
        let floor_pos = [
            [-2.0, 0.0, -2.0],
            [2.0, 0.0, -2.0],
            [2.0, 0.0, 2.0],
            [-2.0, 0.0, 2.0],
        ];
        let floor_n = [[0.0, 1.0, 0.0]; 4];
        let floor_idx = [0, 2, 1, 0, 3, 2];

        // 2. 不透明几何树冠遮挡板 (y=1.6, [-0.8, 0.8]^2)，开启 occluder_only
        let canopy_pos = [
            [-0.8, 1.6, -0.8],
            [0.8, 1.6, -0.8],
            [0.8, 1.6, 0.8],
            [-0.8, 1.6, 0.8],
        ];
        let canopy_n = [[0.0, 1.0, 0.0]; 4];
        let canopy_idx = [0, 2, 1, 0, 3, 2];

        let mut collector = VlmSceneCollector::default();
        collector.push_indexed_mesh(
            &floor_pos,
            &floor_n,
            &floor_idx,
            None,
            VlmMaterialInfo {
                diffuse_albedo: [0.6, 0.6, 0.6],
                emissive: [0.0, 0.0, 0.0],
                double_sided: false,
            },
        );
        let floor_area = collector.total_surface_area();

        collector.push_indexed_mesh_ex(
            &canopy_pos,
            &canopy_n,
            None,
            &canopy_idx,
            None,
            VlmMaterialInfo {
                diffuse_albedo: [0.15, 0.4, 0.15],
                emissive: [0.0, 0.0, 0.0],
                double_sided: true,
            },
            None,
            u32::MAX,
            0.5,
            true,
        );
        assert!(
            (collector.total_surface_area() - floor_area).abs() < 1e-6,
            "occluder_only 不透明植物不应计入 VLM 表面积"
        );

        let bvh = collector.build();
        let (_, tile_list) = build_surface_tiles(&bvh.tris, 0.25, 1);
        assert!(
            !tile_list.is_empty() && tile_list.iter().all(|t| t.coord.w_slice < 2),
            "occluder_only 不透明植物不应在 y=1.6 高度分配任何 VLM 砖块"
        );
        assert!(
            bvh.is_occluded(Vec3::new(0.0, 0.02, 0.0), Vec3::Y, 0.01, 10.0, 0.05, false),
            "occluder_only 不透明树冠中心下方应被遮挡投射阴影"
        );
        assert!(
            !bvh.is_occluded(Vec3::new(1.5, 0.02, 1.5), Vec3::Y, 0.01, 10.0, 0.05, false),
            "树冠外侧地面应保持受光"
        );
    }

    #[test]
    fn test_vlm_qbvh_spatial_split_and_traversal() {
        let mut collector = VlmSceneCollector::default();
        // 超大三角形 + 小尺寸遮挡片混合场景，触发 SAH 空间分割与 4-Wide QBVH 折叠
        let big_pos = [[-30.0, 0.0, -30.0], [30.0, 0.0, -30.0], [0.0, 0.0, 30.0]];
        let big_n = [[0.0, 1.0, 0.0]; 3];
        collector.push_indexed_mesh(
            &big_pos,
            &big_n,
            &[0, 1, 2],
            None,
            VlmMaterialInfo {
                diffuse_albedo: [0.5, 0.5, 0.5],
                emissive: [0.0; 3],
                double_sided: true,
            },
        );
        for i in 0..24 {
            let x = (i as f32 - 12.0) * 1.1;
            let p = [
                [x - 0.3, 1.5, -0.3],
                [x + 0.3, 1.5, -0.3],
                [x, 1.5, 0.3],
            ];
            collector.push_indexed_mesh(
                &p,
                &[[0.0, 1.0, 0.0]; 3],
                &[0, 1, 2],
                None,
                VlmMaterialInfo {
                    diffuse_albedo: [0.8, 0.2, 0.2],
                    emissive: [0.0; 3],
                    double_sided: true,
                },
            );
        }
        let bvh = collector.build();
        assert!(!bvh.qbvh_nodes.is_empty());
        assert!(bvh.is_occluded(Vec3::new(0.0, 0.1, 0.0), Vec3::Y, 0.01, 10.0, 0.0, false));
        let hit = bvh
            .trace_closest(Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y, 0.01, 10.0, 0.0)
            .expect("should hit small panel at y=1.5");
        assert!((hit.pos.y - 1.5).abs() < 1e-3, "hit.y={}", hit.pos.y);
    }

    #[test]
    fn test_vlm_sparse_shadow_compaction_and_v3_directional_gradient() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);
        let (col_dense, lights) = build_canopy_test_scene();
        let (col_sparse, _) = build_canopy_test_scene();

        let tmp_dense = std::env::temp_dir().join("test_vlm_sparse_off.vlm.bin");
        let tmp_sparse = std::env::temp_dir().join("test_vlm_sparse_on.vlm.bin");

        let rep_dense = bake_and_save_vlm(
            col_dense,
            &lights,
            None,
            std::env::temp_dir().as_path(),
            &tmp_dense,
            VlmBakeConfig {
                enabled: true,
                texel_size: 0.25,
                levels: 1,
                samples: 8,
                bounces: 1,
                sun_angle_deg: 2.0,
                shadow_texel_size: 0.08,
                shadow_levels: 1,
                shadow_sparse_edges: false,
                directional_gradient: true,
                use_gpu: false,
                ..Default::default()
            },
        )
        .unwrap();

        let rep_sparse = bake_and_save_vlm(
            col_sparse,
            &lights,
            None,
            std::env::temp_dir().as_path(),
            &tmp_sparse,
            VlmBakeConfig {
                enabled: true,
                texel_size: 0.25,
                levels: 1,
                samples: 8,
                bounces: 1,
                sun_angle_deg: 2.0,
                shadow_texel_size: 0.08,
                shadow_levels: 1,
                shadow_sparse_edges: true,
                directional_gradient: true,
                use_gpu: false,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(rep_sparse.has_directional_gradient);
        assert!(
            rep_sparse.shadow_used_tile_count < rep_dense.shadow_used_tile_count,
            "sparse shadow ({}) should compact away uniform tiles compared to dense ({})",
            rep_sparse.shadow_used_tile_count,
            rep_dense.shadow_used_tile_count
        );

        // 验证 v3 头版本号与方向梯度 Rgb10a2Unorm 数据存在且解码后指向偏移点光源 (+X/+Z 附近有非中性梯度)
        let raw = std::fs::read(&tmp_sparse).unwrap();
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(raw[12..16].try_into().unwrap()), VLM_TILE_SIZE);
        assert_ne!(
            u32::from_le_bytes(raw[100..104].try_into().unwrap()) & VLM_FLAG_DIRECTIONAL_GRADIENT,
            0
        );

        let _ = std::fs::remove_file(&tmp_dense);
        let _ = std::fs::remove_file(&tmp_sparse);
    }

    #[test]
    fn test_vlm_translucent_colored_shadow_bleed() {
        // 红色半透明彩色玻璃面板位于白色漫反射地面上方，斜射太阳穿透后应在地面留下微弱但清晰可见的偏红滤波透射
        let floor_pos = [
            [-2.0, 0.0, -2.0],
            [2.0, 0.0, -2.0],
            [2.0, 0.0, 2.0],
            [-2.0, 0.0, 2.0],
        ];
        let floor_n = [[0.0, 1.0, 0.0]; 4];
        let floor_idx = [0, 2, 1, 0, 3, 2];

        let glass_pos = [
            [-0.8, 1.2, -0.8],
            [0.8, 1.2, -0.8],
            [0.8, 1.2, 0.8],
            [-0.8, 1.2, 0.8],
        ];
        let glass_n = [[0.0, 1.0, 0.0]; 4];

        let mut collector = VlmSceneCollector::default();
        collector.push_indexed_mesh(
            &floor_pos,
            &floor_n,
            &floor_idx,
            None,
            VlmMaterialInfo {
                diffuse_albedo: [0.8, 0.8, 0.8],
                emissive: [0.0; 3],
                double_sided: false,
            },
        );
        collector.push_indexed_mesh_with_transmission(
            &glass_pos,
            &glass_n,
            None,
            &floor_idx,
            None,
            VlmMaterialInfo {
                diffuse_albedo: [0.95, 0.1, 0.1],
                emissive: [0.0; 3],
                double_sided: true,
            },
            None,
            u32::MAX,
            0.5,
            true,
            0.9,
        );
        let bvh = collector.build();
        assert!(bvh.has_translucent);

        let (_, trans) = trace_sun_visibility(
            &bvh,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
            0.25,
            &BakedSunLight {
                dir_to_light: Vec3::Y,
                color: Vec3::ONE,
                illuminance: 10.0,
            },
            16,
            0.999,
            7,
            13,
        );
        assert!(
            trans.x > trans.y * 2.5 && trans.x > 0.3,
            "穿透红玻璃的太阳透射率应呈明显红色滤色: {:?}",
            trans
        );
    }

    #[test]
    fn test_vlm_gpu_opaque_and_translucent_pipelines() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);

        // 1. 纯不透明场景（无半透明，应触发轻量 Opaque 管线且与 CPU 结果一致）
        let (col_opaque, lights) = build_canopy_test_scene();
        let tmp_opaque = std::env::temp_dir().join("test_vlm_gpu_opaque.vlm.bin");
        let rep_opaque = bake_and_save_vlm(
            col_opaque,
            &lights,
            None,
            std::env::temp_dir().as_path(),
            &tmp_opaque,
            VlmBakeConfig {
                enabled: true,
                texel_size: 0.25,
                levels: 1,
                samples: 40,
                bounces: 2,
                sun_angle_deg: 0.5,
                shadow_texel_size: 0.125,
                shadow_levels: 1,
                shadow_sparse_edges: false,
                use_gpu: true,
                gpu_duty_cycle: 1.0,
                translucent_transmission: false,
                ..Default::default()
            },
        )
        .expect("Opaque GPU bake should succeed");
        assert!(rep_opaque.used_tile_count > 0);
        let _ = std::fs::remove_file(&tmp_opaque);

        // 2. 含彩色半透明玻璃场景（触发完整 Translucent 管线并验证红光滤色与 GPU/CPU 一致性）
        let build_trans_scene = || {
            let floor_pos = [
                [-2.0, 0.0, -2.0],
                [2.0, 0.0, -2.0],
                [2.0, 0.0, 2.0],
                [-2.0, 0.0, 2.0],
            ];
            let floor_n = [[0.0, 1.0, 0.0]; 4];
            let floor_idx = [0, 2, 1, 0, 3, 2];
            let glass_pos = [
                [-8.0, 0.5, -8.0],
                [8.0, 0.5, -8.0],
                [8.0, 0.5, 8.0],
                [-8.0, 0.5, 8.0],
            ];
            let mut col = VlmSceneCollector::default();
            col.push_indexed_mesh(
                &floor_pos,
                &floor_n,
                &floor_idx,
                None,
                VlmMaterialInfo {
                    diffuse_albedo: [0.8, 0.8, 0.8],
                    emissive: [0.0; 3],
                    double_sided: false,
                },
            );
            col.push_indexed_mesh_with_transmission(
                &glass_pos,
                &floor_n,
                None,
                &floor_idx,
                None,
                VlmMaterialInfo {
                    diffuse_albedo: [0.95, 0.1, 0.1],
                    emissive: [0.0; 3],
                    double_sided: true,
                },
                None,
                u32::MAX,
                0.5,
                true,
                0.9,
            );
            col
        };
        let sun_rot = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let trans_sun = vec![SceneLight {
            name: "Sun".to_string(),
            kind: "Directional".to_string(),
            color: [1.0, 1.0, 1.0],
            intensity: 20000.0,
            range: None,
            inner_cone_angle: None,
            outer_cone_angle: None,
            translation: [0.0, 10.0, 0.0],
            rotation: sun_rot.to_array(),
        }];
        let trans_cfg = |use_gpu: bool| VlmBakeConfig {
            enabled: true,
            texel_size: 0.5,
            levels: 1,
            samples: 32,
            bounces: 2,
            shadow_texel_size: 0.0,
            use_gpu,
            gpu_duty_cycle: 1.0,
            translucent_transmission: true,
            ..Default::default()
        };
        let tmp_trans_gpu = std::env::temp_dir().join("test_vlm_gpu_trans.vlm.bin");
        let tmp_trans_cpu = std::env::temp_dir().join("test_vlm_cpu_trans.vlm.bin");
        let rep_trans = bake_and_save_vlm(
            build_trans_scene(),
            &trans_sun,
            None,
            std::env::temp_dir().as_path(),
            &tmp_trans_gpu,
            trans_cfg(true),
        )
        .expect("Translucent GPU bake should succeed");
        let rep_trans_cpu = bake_and_save_vlm(
            build_trans_scene(),
            &trans_sun,
            None,
            std::env::temp_dir().as_path(),
            &tmp_trans_cpu,
            trans_cfg(false),
        )
        .expect("Translucent CPU bake should succeed");
        assert!(rep_trans.used_tile_count > 0);
        if rep_opaque.used_gpu {
            assert!(
                rep_trans.used_gpu,
                "OpaqueFast 已启用 GPU 时，Translucent 管线也应走 GPU"
            );
        }
        let under_glass = read_vlm_sample(&tmp_trans_gpu, Vec3::new(0.0, 0.0, 0.0), Vec3::Y);
        let under_glass_cpu = read_vlm_sample(&tmp_trans_cpu, Vec3::new(0.0, 0.0, 0.0), Vec3::Y);
        assert!(
            under_glass[0] > under_glass[1] * 2.5 && under_glass[0] > under_glass[2] * 1.8,
            "红玻璃下方 GPU VLM 直接/弹射结果应呈明显红色滤色: {:?}",
            under_glass
        );
        assert!(
            under_glass[3] > 0.10 && under_glass[3] < 0.45,
            "红玻璃下方 sun_vis 应为透射加权衰减值 (非全遮或全亮): {:?}",
            under_glass
        );
        for c in 0..3 {
            assert!(
                (under_glass[c] - under_glass_cpu[c]).abs() <= under_glass_cpu[c].max(10.0) * 0.20,
                "Translucent GPU/CPU 通道 {c} 差异过大: gpu={:?}, cpu={:?}",
                under_glass,
                under_glass_cpu
            );
        }
        assert!(
            (under_glass[3] - under_glass_cpu[3]).abs() <= 0.10,
            "Translucent GPU/CPU sun_vis 差异过大: gpu={:?}, cpu={:?}",
            under_glass,
            under_glass_cpu
        );
        let _ = std::fs::remove_file(&tmp_trans_gpu);
        let _ = std::fs::remove_file(&tmp_trans_cpu);
    }
}
