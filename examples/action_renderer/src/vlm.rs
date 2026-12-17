//! 静态表面虚拟光照贴图（Virtual Lightmap SpatialHash Tile `.vlm.bin`）加载与运行时控制模块
//!
//! 职责：
//! 1. 解析 `makemeshlet` 离线烘焙的 `.vlm.bin`（`BVVLM001` 格式，LZ4 压缩的紧凑哈希页表 + `10x10` 带边框 `Rgba16Float` 2D 图集）；
//! 2. 异步加载完成后自动写入 `bevy::pbr::VirtualLightmap` 资源，供 Meshlet 与标准 Mesh3d 渲染管线统一采样；
//! 3. 提供运行时快捷键：
//!    - `[V]`：一键开关 Virtual Lightmap（实时对比画质与帧率）
//!    - `[;]` / `[']`：实时微调 VLM 静态漫反射强度

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{
    mpsc::{self, Receiver},
    Arc, Mutex,
};

use bevy::{
    asset::{io::Reader, AssetLoader, LoadContext, RenderAssetUsages},
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    light::{IrradianceVolume, LightProbe},
    pbr::{GpuVirtualLightmapZone, VirtualLightmap},
    prelude::*,
    render::render_resource::{
        Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
    tasks::AsyncComputeTaskPool,
};
use lz4_flex::frame::FrameDecoder;
use thiserror::Error;

use crate::irradiance::IrradianceConfig;

const VLM_FILE_MAGIC: &[u8; 8] = b"BVVLM001";
const VLM_V1_HEADER_BYTES: usize = 48;
const VLM_V2_HEADER_BYTES: usize = 104;
const VLM_FLAG_DIRECTIONAL_GRADIENT: u32 = 1 << 0;
const VLM_ARRAY_ATLAS_SIZE: u32 = 4090;
const VLM_PRIMARY_TPR: u32 = 409;
const VLM_PRIMARY_TPL: u32 = VLM_PRIMARY_TPR * VLM_PRIMARY_TPR;
const VLM_NEIGHBOR_TPR: u32 = 681;
const VLM_NEIGHBOR_TPL: u32 = VLM_NEIGHBOR_TPR * VLM_NEIGHBOR_TPR;

#[derive(Asset, TypePath, Clone)]
pub struct VirtualLightmapAsset {
    pub texel_size_min: f32,
    pub level_count: u32,
    pub table_capacity: u32,
    pub used_tile_count: u32,
    pub search_count: u32,
    pub tiles_per_row: u32,
    pub atlas_width: u32,
    pub atlas_height: u32,
    pub shadow_texel_size_min: f32,
    pub shadow_level_count: u32,
    pub shadow_table_capacity: u32,
    pub shadow_used_tile_count: u32,
    pub shadow_search_count: u32,
    pub shadow_tiles_per_row: u32,
    pub shadow_tiles_per_layer: u32,
    pub shadow_atlas_width: u32,
    pub shadow_atlas_height: u32,
    pub shadow_atlas_layers: u32,
    pub sun_dir_to_light: Vec3,
    pub has_directional_gradient: bool,
    pub packed_gi_rgb9e5: bool,
    pub zone_grid: Vec4,
    pub primary_bounds_xz: Vec4,
    pub zones: [GpuVirtualLightmapZone; 4],
    pub tile_table: Arc<[[u32; 2]]>,
    pub pending_atlas_image: Arc<Mutex<Option<Image>>>,
    pub pending_shadow_atlas_image: Arc<Mutex<Option<Image>>>,
    pub pending_gradient_atlas_image: Arc<Mutex<Option<Image>>>,
    pub atlas_image: Arc<Mutex<Option<Handle<Image>>>>,
    pub shadow_atlas_image: Arc<Mutex<Option<Handle<Image>>>>,
    pub gradient_atlas_image: Arc<Mutex<Option<Handle<Image>>>>,
}

#[derive(Default, TypePath)]
pub struct VirtualLightmapLoader;

#[derive(Debug, Error)]
pub enum VirtualLightmapLoaderError {
    #[error("读取 .vlm.bin 文件失败: {0}")]
    Io(#[from] std::io::Error),
    #[error("无效的 .vlm.bin 文件魔数（非 BVVLM001）")]
    InvalidMagic,
    #[error("不支持的 .vlm.bin 版本: {0}")]
    UnsupportedVersion(u32),
    #[error(".vlm.bin 数据损坏或长度不足")]
    CorruptedData,
}

struct ParsedVlmRaw {
    texel_size_min: f32,
    level_count: u32,
    table_capacity: u32,
    used_tile_count: u32,
    search_count: u32,
    tiles_per_row: u32,
    atlas_width: u32,
    atlas_height: u32,
    shadow_texel_size_min: f32,
    shadow_level_count: u32,
    shadow_table_capacity: u32,
    shadow_used_tile_count: u32,
    shadow_search_count: u32,
    shadow_tiles_per_row: u32,
    shadow_tiles_per_layer: u32,
    shadow_atlas_width: u32,
    shadow_atlas_height: u32,
    shadow_atlas_layers: u32,
    sun_dir_to_light: Vec3,
    has_directional_gradient: bool,
    tile_table: Vec<[u32; 2]>,
    atlas_bytes: Vec<u8>,
    shadow_atlas_bytes: Vec<u8>,
    gradient_atlas_bytes: Vec<u8>,
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits & 0x7C00) >> 10;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 113u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[inline]
fn pack_rgb9e5(r: f32, g: f32, b: f32) -> u32 {
    const MAX_RGB9E5: f32 = 65408.0;
    let rc = if r.is_finite() { r.clamp(0.0, MAX_RGB9E5) } else { 0.0 };
    let gc = if g.is_finite() { g.clamp(0.0, MAX_RGB9E5) } else { 0.0 };
    let bc = if b.is_finite() { b.clamp(0.0, MAX_RGB9E5) } else { 0.0 };
    let max_c = rc.max(gc).max(bc);
    if max_c < 1.0 / ((1u32 << 24) as f32) {
        return 0;
    }
    let mut exp_shared = ((max_c.to_bits() >> 23) as i32) - 127 + 1 + 15;
    exp_shared = exp_shared.clamp(0, 31);
    let mut denom = 2.0f32.powi(exp_shared - 15 - 9);
    let max_m = (max_c / denom + 0.5).floor() as i32;
    if max_m == 512 {
        denom *= 2.0;
        exp_shared = (exp_shared + 1).min(31);
    }
    let rm = ((rc / denom + 0.5).floor() as u32).min(511);
    let gm = ((gc / denom + 0.5).floor() as u32).min(511);
    let bm = ((bc / denom + 0.5).floor() as u32).min(511);
    rm | (gm << 9) | (bm << 18) | ((exp_shared as u32) << 27)
}

#[inline]
fn decode_f16_rgb_pixel(src_f16: &[u8], px_idx: usize) -> [f32; 3] {
    let off = px_idx * 8;
    let r = f16_bits_to_f32(u16::from_le_bytes([src_f16[off], src_f16[off + 1]]));
    let g = f16_bits_to_f32(u16::from_le_bytes([src_f16[off + 2], src_f16[off + 3]]));
    let b = f16_bits_to_f32(u16::from_le_bytes([src_f16[off + 4], src_f16[off + 5]]));
    [r, g, b]
}

#[inline]
fn decode_f16_alpha_pixel(src_f16: &[u8], px_idx: usize) -> f32 {
    let off = px_idx * 8;
    f16_bits_to_f32(u16::from_le_bytes([src_f16[off + 6], src_f16[off + 7]]))
}

/// 从 `Rgba16Float` 源图集提取每个 GI 砖块内部 2×2 四象限（每象限 4×4 纹素，~0.34m）的平均粗太阳可见度（各 2-bit，0..=3），
/// 打包进单个 `u8` 以存入 `Rgb9e5Ufloat` 哈希表项高 8 位，消除稀疏阴影回退至 GI 时的大砖块锯齿。
fn compute_gi_tile_sun_vis_u8(
    src_f16: &[u8],
    src_w: u32,
    src_h: u32,
    src_tpr: u32,
    used_tiles: u32,
) -> Vec<u8> {
    if used_tiles == 0 || src_tpr == 0 {
        return Vec::new();
    }
    let mut out = vec![255u8; used_tiles as usize];
    for t in 0..used_tiles {
        let sc = t % src_tpr;
        let sr = t / src_tpr;
        let sx0 = sc * 10;
        let sy0 = sr * 10;
        if sx0 + 10 > src_w || sy0 + 10 > src_h {
            continue;
        }
        let mut packed = 0u8;
        for qy in 0..2u32 {
            for qx in 0..2u32 {
                let mut sum = 0.0f32;
                let y_start = 1 + qy * 4;
                let x_start = 1 + qx * 4;
                for ly in y_start..y_start + 4 {
                    let row_base = ((sy0 + ly) * src_w + sx0) as usize;
                    for lx in x_start..x_start + 4 {
                        let a = decode_f16_alpha_pixel(src_f16, row_base + (lx as usize));
                        if a.is_finite() {
                            sum += a.clamp(0.0, 1.0);
                        }
                    }
                }
                let avg = (sum / 16.0).clamp(0.0, 1.0);
                let q = (avg * 3.0).round().clamp(0.0, 3.0) as u8;
                packed |= q << ((qx + qy * 2) * 2);
            }
        }
        out[t as usize] = packed;
    }
    out
}

/// 将单区 `Rgba16Float`（8 字节/像素）GI 图集原位重打包为 `Rgb9e5Ufloat`（4 字节/像素），
/// 保持原有宽高与砖块行列布局不变，使 `vlm_gradient_atlas_texture` UV 1:1 完全兼容同时减半显存带宽。
fn repack_gi_atlas_inplace_rgb9e5(src_f16: &[u8], width: u32, height: u32) -> Vec<u8> {
    let px_count = (width as usize).saturating_mul(height as usize);
    let mut out = vec![0u8; px_count * 4];
    let available_px = (src_f16.len() / 8).min(px_count);
    for i in 0..available_px {
        let c = decode_f16_rgb_pixel(src_f16, i);
        let packed = pack_rgb9e5(c[0], c[1], c[2]);
        let off = i * 4;
        out[off..off + 4].copy_from_slice(&packed.to_le_bytes());
    }
    out
}

/// 将每砖粗太阳可见度 `u8` 打包进 GI 哈希表 `[key, tile_idx]` 的 `tile_idx` 高 8 位 `[24..32)`。
fn pack_gi_table_sun_vis(table_slice: &mut [[u32; 2]], tile_sun_vis: &[u8]) {
    for entry in table_slice.iter_mut() {
        if entry[0] == 0 {
            continue;
        }
        let tid = entry[1] & 0x00FF_FFFF;
        if tid < 0x00FF_FFFF {
            let vis = tile_sun_vis.get(tid as usize).copied().unwrap_or(255) as u32;
            entry[1] = tid | (vis << 24);
        }
    }
}

fn write_gi_tiles_rgb9e5(
    dst_bytes: &mut Vec<u8>,
    total_layers: &mut u32,
    base_layer: u32,
    tile_offset: u32,
    src_f16: &[u8],
    src_w: u32,
    src_h: u32,
    src_tpr: u32,
    used_tiles: u32,
    downsample_6x6: bool,
) {
    if used_tiles == 0 || src_tpr == 0 {
        return;
    }
    let (dst_tpr, dst_tpl, tile_stride) = if downsample_6x6 {
        (VLM_NEIGHBOR_TPR, VLM_NEIGHBOR_TPL, 6u32)
    } else {
        (VLM_PRIMARY_TPR, VLM_PRIMARY_TPL, 10u32)
    };
    let needed_layers = base_layer + (tile_offset + used_tiles).div_ceil(dst_tpl).max(1);
    let layer_px = (VLM_ARRAY_ATLAS_SIZE as usize) * (VLM_ARRAY_ATLAS_SIZE as usize);
    if needed_layers > *total_layers {
        *total_layers = needed_layers;
        dst_bytes.resize((needed_layers as usize) * layer_px * 4, 0);
    }

    const BIN_RANGES: [(u32, u32); 6] = [(0, 1), (1, 3), (3, 5), (5, 7), (7, 9), (9, 10)];

    for t in 0..used_tiles {
        let sc = t % src_tpr;
        let sr = t / src_tpr;
        let sx0 = sc * 10;
        let sy0 = sr * 10;
        if sx0 + 10 > src_w || sy0 + 10 > src_h {
            continue;
        }

        let global_idx = tile_offset + t;
        let dl = base_layer + global_idx / dst_tpl;
        let in_l = global_idx % dst_tpl;
        let dc = in_l % dst_tpr;
        let dr = in_l / dst_tpr;
        let dx0 = dc * tile_stride;
        let dy0 = dr * tile_stride;
        let layer_off = (dl as usize) * layer_px * 4;

        if downsample_6x6 {
            for (dy, &(sy_s, sy_e)) in BIN_RANGES.iter().enumerate() {
                for (dx, &(sx_s, sx_e)) in BIN_RANGES.iter().enumerate() {
                    let mut sum = [0.0f32; 3];
                    let mut cnt = 0.0f32;
                    for sy in sy_s..sy_e {
                        let row_base = ((sy0 + sy) * src_w + sx0) as usize;
                        for sx in sx_s..sx_e {
                            let c = decode_f16_rgb_pixel(src_f16, row_base + (sx as usize));
                            sum[0] += c[0].max(0.0);
                            sum[1] += c[1].max(0.0);
                            sum[2] += c[2].max(0.0);
                            cnt += 1.0;
                        }
                    }
                    let inv = 1.0 / cnt;
                    let packed = pack_rgb9e5(sum[0] * inv, sum[1] * inv, sum[2] * inv);
                    let dst_px = ((dy0 + dy as u32) * VLM_ARRAY_ATLAS_SIZE + (dx0 + dx as u32)) as usize;
                    let out_off = layer_off + dst_px * 4;
                    dst_bytes[out_off..out_off + 4].copy_from_slice(&packed.to_le_bytes());
                }
            }
        } else {
            for ly in 0..10u32 {
                let src_row_base = ((sy0 + ly) * src_w + sx0) as usize;
                let dst_row_base = ((dy0 + ly) * VLM_ARRAY_ATLAS_SIZE + dx0) as usize;
                for lx in 0..10u32 {
                    let c = decode_f16_rgb_pixel(src_f16, src_row_base + (lx as usize));
                    let packed = pack_rgb9e5(c[0], c[1], c[2]);
                    let out_off = layer_off + (dst_row_base + lx as usize) * 4;
                    dst_bytes[out_off..out_off + 4].copy_from_slice(&packed.to_le_bytes());
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_shadow_tiles_r8(
    dst_bytes: &mut Vec<u8>,
    total_layers: &mut u32,
    base_layer: u32,
    tile_offset: u32,
    src_r8: &[u8],
    src_w: u32,
    src_h: u32,
    src_tpr: u32,
    src_tpl: u32,
    used_tiles: u32,
    downsample_6x6: bool,
) {
    if used_tiles == 0 || src_tpr == 0 || src_tpl == 0 {
        return;
    }
    let (dst_tpr, dst_tpl, tile_stride) = if downsample_6x6 {
        (VLM_NEIGHBOR_TPR, VLM_NEIGHBOR_TPL, 6u32)
    } else {
        (VLM_PRIMARY_TPR, VLM_PRIMARY_TPL, 10u32)
    };
    let needed_layers = base_layer + (tile_offset + used_tiles).div_ceil(dst_tpl).max(1);
    let layer_px = (VLM_ARRAY_ATLAS_SIZE as usize) * (VLM_ARRAY_ATLAS_SIZE as usize);
    if needed_layers > *total_layers {
        *total_layers = needed_layers;
        dst_bytes.resize((needed_layers as usize) * layer_px, 255u8);
    }

    const BIN_RANGES: [(u32, u32); 6] = [(0, 1), (1, 3), (3, 5), (5, 7), (7, 9), (9, 10)];
    let src_layer_bytes = (src_w as usize) * (src_h as usize);

    for t in 0..used_tiles {
        let sl = t / src_tpl;
        let in_sl = t % src_tpl;
        let sc = in_sl % src_tpr;
        let sr = in_sl / src_tpr;
        let sx0 = sc * 10;
        let sy0 = sr * 10;
        let src_layer_off = (sl as usize) * src_layer_bytes;
        if sx0 + 10 > src_w || sy0 + 10 > src_h || src_layer_off + src_layer_bytes > src_r8.len() {
            continue;
        }

        let global_idx = tile_offset + t;
        let dl = base_layer + global_idx / dst_tpl;
        let in_dl = global_idx % dst_tpl;
        let dc = in_dl % dst_tpr;
        let dr = in_dl / dst_tpr;
        let dx0 = dc * tile_stride;
        let dy0 = dr * tile_stride;
        let dst_layer_off = (dl as usize) * layer_px;

        if downsample_6x6 {
            for (dy, &(sy_s, sy_e)) in BIN_RANGES.iter().enumerate() {
                for (dx, &(sx_s, sx_e)) in BIN_RANGES.iter().enumerate() {
                    let mut sum = 0u32;
                    let mut cnt = 0u32;
                    for sy in sy_s..sy_e {
                        let row_base = src_layer_off + ((sy0 + sy) * src_w + sx0) as usize;
                        for sx in sx_s..sx_e {
                            sum += src_r8[row_base + (sx as usize)] as u32;
                            cnt += 1;
                        }
                    }
                    let avg = ((sum + (cnt >> 1)) / cnt) as u8;
                    let d_off = dst_layer_off
                        + ((dy0 + dy as u32) * VLM_ARRAY_ATLAS_SIZE + (dx0 + dx as u32)) as usize;
                    dst_bytes[d_off] = avg;
                }
            }
        } else {
            for ly in 0..10u32 {
                let s_off = src_layer_off + ((sy0 + ly) * src_w + sx0) as usize;
                let d_off = dst_layer_off + ((dy0 + ly) * VLM_ARRAY_ATLAS_SIZE + dx0) as usize;
                dst_bytes[d_off..d_off + 10].copy_from_slice(&src_r8[s_off..s_off + 10]);
            }
        }
    }
}

fn parse_vlm_bytes(bytes: &[u8]) -> Result<ParsedVlmRaw, VirtualLightmapLoaderError> {
    if bytes.len() < VLM_V1_HEADER_BYTES {
        return Err(VirtualLightmapLoaderError::CorruptedData);
    }
    if &bytes[0..8] != VLM_FILE_MAGIC {
        return Err(VirtualLightmapLoaderError::InvalidMagic);
    }

    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    };
    let read_f32 = |off: usize| -> f32 {
        f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    };

    let version = read_u32(8);
    if version != 1 && version != 2 && version != 3 {
        return Err(VirtualLightmapLoaderError::UnsupportedVersion(version));
    }
    let header_bytes = if version >= 2 {
        if bytes.len() < VLM_V2_HEADER_BYTES {
            return Err(VirtualLightmapLoaderError::CorruptedData);
        }
        VLM_V2_HEADER_BYTES
    } else {
        VLM_V1_HEADER_BYTES
    };

    let _tile_size = read_u32(12);
    let table_capacity = read_u32(16);
    let used_tile_count = read_u32(20);
    let search_count = read_u32(24);
    let tiles_per_row = read_u32(28);
    let atlas_width = read_u32(32);
    let atlas_height = read_u32(36);
    let level_count = read_u32(40);
    let texel_size_min = read_f32(44);

    if table_capacity == 0
        || !table_capacity.is_power_of_two()
        || atlas_width == 0
        || atlas_height == 0
    {
        return Err(VirtualLightmapLoaderError::CorruptedData);
    }

    let (
        shadow_table_capacity,
        shadow_used_tile_count,
        shadow_search_count,
        shadow_tiles_per_row,
        shadow_tiles_per_layer,
        shadow_atlas_width,
        shadow_atlas_height,
        shadow_atlas_layers,
        shadow_level_count,
        shadow_texel_size_min,
        sun_dir_to_light,
        has_directional_gradient,
    ) = if version >= 2 {
        let s_cap = read_u32(48);
        let s_used = read_u32(52);
        let s_search = read_u32(56);
        let s_tpr = read_u32(60);
        let s_tpl = read_u32(64);
        let s_w = read_u32(68);
        let s_h = read_u32(72);
        let s_layers = read_u32(76);
        let s_levels = read_u32(80);
        let s_texel = read_f32(84);
        let sun_dir = Vec3::new(read_f32(88), read_f32(92), read_f32(96)).normalize_or(Vec3::Y);
        let flags = if version >= 3 { read_u32(100) } else { 0 };
        if s_used > 0
            && (s_cap == 0
                || !s_cap.is_power_of_two()
                || s_w == 0
                || s_h == 0
                || s_layers == 0
                || s_tpr == 0
                || s_tpl == 0)
        {
            return Err(VirtualLightmapLoaderError::CorruptedData);
        }
        (
            if s_used > 0 { s_cap } else { 0 },
            s_used,
            s_search,
            s_tpr,
            s_tpl,
            s_w,
            s_h,
            s_layers,
            s_levels,
            s_texel,
            sun_dir,
            version >= 3 && (flags & VLM_FLAG_DIRECTIONAL_GRADIENT) != 0,
        )
    } else {
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, Vec3::Y, false)
    };

    let mut decoder = FrameDecoder::new(&bytes[header_bytes..]);
    let total_table_len = (table_capacity as usize) + (shadow_table_capacity as usize);
    let mut tile_table_vec = vec![[0u32; 2]; total_table_len];
    decoder.read_exact(bytemuck::cast_slice_mut(
        &mut tile_table_vec[..table_capacity as usize],
    ))?;

    let atlas_byte_len = (atlas_width as usize) * (atlas_height as usize) * 8;
    let mut atlas_bytes = vec![0u8; atlas_byte_len];
    decoder.read_exact(&mut atlas_bytes)?;

    let shadow_atlas_bytes = if shadow_used_tile_count > 0 {
        decoder.read_exact(bytemuck::cast_slice_mut(
            &mut tile_table_vec[table_capacity as usize..],
        ))?;
        let sh_len = (shadow_atlas_width as usize)
            * (shadow_atlas_height as usize)
            * (shadow_atlas_layers as usize);
        let mut sh_bytes = vec![0u8; sh_len];
        decoder.read_exact(&mut sh_bytes)?;
        sh_bytes
    } else {
        vec![255u8]
    };

    let gradient_atlas_bytes = if has_directional_gradient {
        let grad_len = (atlas_width as usize) * (atlas_height as usize) * 4;
        let mut g_bytes = vec![0u8; grad_len];
        decoder.read_exact(&mut g_bytes)?;
        g_bytes
    } else {
        vec![0xFFu8, 0xDF, 0xFD, 0xDF]
    };

    Ok(ParsedVlmRaw {
        texel_size_min,
        level_count,
        table_capacity,
        used_tile_count,
        search_count,
        tiles_per_row,
        atlas_width,
        atlas_height,
        shadow_texel_size_min,
        shadow_level_count,
        shadow_table_capacity,
        shadow_used_tile_count,
        shadow_search_count,
        shadow_tiles_per_row,
        shadow_tiles_per_layer,
        shadow_atlas_width,
        shadow_atlas_height,
        shadow_atlas_layers,
        sun_dir_to_light,
        has_directional_gradient,
        tile_table: tile_table_vec,
        atlas_bytes,
        shadow_atlas_bytes,
        gradient_atlas_bytes,
    })
}

fn default_vlm_sampler() -> ImageSamplerDescriptor {
    let mut sampler_desc = ImageSamplerDescriptor::linear();
    sampler_desc.set_address_mode(ImageAddressMode::ClampToEdge);
    sampler_desc.set_filter(ImageFilterMode::Linear);
    sampler_desc.anisotropy_clamp = 1;
    sampler_desc
}

impl AssetLoader for VirtualLightmapLoader {
    type Asset = VirtualLightmapAsset;
    type Settings = ();
    type Error = VirtualLightmapLoaderError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        _load_context: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        let mut raw = parse_vlm_bytes(&bytes)?;
        drop(bytes);

        let sampler_desc = default_vlm_sampler();
        let has_shadow = raw.shadow_used_tile_count > 0;
        let use_packed_gi = has_shadow;

        let (mut atlas_img, atlas_w, atlas_h, gi_tpr, gi_tpl) = if use_packed_gi {
            let tile_sun_vis = compute_gi_tile_sun_vis_u8(
                &raw.atlas_bytes,
                raw.atlas_width,
                raw.atlas_height,
                raw.tiles_per_row,
                raw.used_tile_count,
            );
            pack_gi_table_sun_vis(
                &mut raw.tile_table[..raw.table_capacity as usize],
                &tile_sun_vis,
            );
            if raw.has_directional_gradient {
                let packed_bytes = repack_gi_atlas_inplace_rgb9e5(
                    &raw.atlas_bytes,
                    raw.atlas_width,
                    raw.atlas_height,
                );
                let img = Image::new(
                    Extent3d {
                        width: raw.atlas_width,
                        height: raw.atlas_height,
                        depth_or_array_layers: 1,
                    },
                    TextureDimension::D2,
                    packed_bytes,
                    TextureFormat::Rgb9e5Ufloat,
                    RenderAssetUsages::RENDER_WORLD,
                );
                (
                    img,
                    raw.atlas_width,
                    raw.atlas_height,
                    raw.tiles_per_row,
                    u32::MAX / 2,
                )
            } else {
                let mut packed_bytes = Vec::new();
                let mut layers = 0u32;
                write_gi_tiles_rgb9e5(
                    &mut packed_bytes,
                    &mut layers,
                    0,
                    0,
                    &raw.atlas_bytes,
                    raw.atlas_width,
                    raw.atlas_height,
                    raw.tiles_per_row,
                    raw.used_tile_count,
                    false,
                );
                let img = Image::new(
                    Extent3d {
                        width: VLM_ARRAY_ATLAS_SIZE,
                        height: VLM_ARRAY_ATLAS_SIZE,
                        depth_or_array_layers: layers.max(1),
                    },
                    TextureDimension::D2,
                    packed_bytes,
                    TextureFormat::Rgb9e5Ufloat,
                    RenderAssetUsages::RENDER_WORLD,
                );
                (
                    img,
                    VLM_ARRAY_ATLAS_SIZE,
                    VLM_ARRAY_ATLAS_SIZE,
                    VLM_PRIMARY_TPR,
                    VLM_PRIMARY_TPL,
                )
            }
        } else {
            let img = Image::new(
                Extent3d {
                    width: raw.atlas_width,
                    height: raw.atlas_height,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                raw.atlas_bytes,
                TextureFormat::Rgba16Float,
                RenderAssetUsages::RENDER_WORLD,
            );
            (img, raw.atlas_width, raw.atlas_height, raw.tiles_per_row, u32::MAX / 2)
        };
        atlas_img.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        atlas_img.sampler = ImageSampler::Descriptor(sampler_desc.clone());

        let mut shadow_img = Image::new(
            Extent3d {
                width: raw.shadow_atlas_width.max(1),
                height: raw.shadow_atlas_height.max(1),
                depth_or_array_layers: raw.shadow_atlas_layers.max(1),
            },
            TextureDimension::D2,
            raw.shadow_atlas_bytes,
            TextureFormat::R8Unorm,
            RenderAssetUsages::RENDER_WORLD,
        );
        shadow_img.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        shadow_img.sampler = ImageSampler::Descriptor(sampler_desc.clone());

        let mut gradient_img = Image::new(
            Extent3d {
                width: if raw.has_directional_gradient {
                    raw.atlas_width
                } else {
                    1
                },
                height: if raw.has_directional_gradient {
                    raw.atlas_height
                } else {
                    1
                },
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            raw.gradient_atlas_bytes,
            TextureFormat::Rgb10a2Unorm,
            RenderAssetUsages::RENDER_WORLD,
        );
        gradient_img.sampler = ImageSampler::Descriptor(sampler_desc);

        let mut zones = [GpuVirtualLightmapZone::default(); 4];
        zones[0] = GpuVirtualLightmapZone {
            gi_table: UVec4::new(
                0,
                raw.table_capacity.saturating_sub(1),
                raw.search_count.clamp(1, 256),
                0,
            ),
            gi_atlas: UVec4::new(gi_tpr.max(1), gi_tpl.max(1), 10 | (8 << 16), 0),
            shd_table: if has_shadow {
                UVec4::new(
                    raw.table_capacity,
                    raw.shadow_table_capacity.saturating_sub(1),
                    raw.shadow_search_count.clamp(1, 256),
                    0,
                )
            } else {
                UVec4::ZERO
            },
            shd_atlas: UVec4::new(
                raw.shadow_tiles_per_row.max(1),
                raw.shadow_tiles_per_layer.max(1),
                10 | (8 << 16),
                0,
            ),
            bounds_xz: Vec4::ZERO,
        };

        Ok(VirtualLightmapAsset {
            texel_size_min: raw.texel_size_min,
            level_count: raw.level_count,
            table_capacity: raw.table_capacity,
            used_tile_count: raw.used_tile_count,
            search_count: raw.search_count,
            tiles_per_row: gi_tpr,
            atlas_width: atlas_w,
            atlas_height: atlas_h,
            shadow_texel_size_min: raw.shadow_texel_size_min,
            shadow_level_count: raw.shadow_level_count,
            shadow_table_capacity: raw.shadow_table_capacity,
            shadow_used_tile_count: raw.shadow_used_tile_count,
            shadow_search_count: raw.shadow_search_count,
            shadow_tiles_per_row: raw.shadow_tiles_per_row,
            shadow_tiles_per_layer: raw.shadow_tiles_per_layer,
            shadow_atlas_width: raw.shadow_atlas_width,
            shadow_atlas_height: raw.shadow_atlas_height,
            shadow_atlas_layers: raw.shadow_atlas_layers,
            sun_dir_to_light: raw.sun_dir_to_light,
            has_directional_gradient: raw.has_directional_gradient,
            packed_gi_rgb9e5: use_packed_gi,
            zone_grid: Vec4::new(0.0, 0.0, 1.0, 0.0),
            primary_bounds_xz: Vec4::ZERO,
            zones,
            tile_table: raw.tile_table.into(),
            pending_atlas_image: Arc::new(Mutex::new(Some(atlas_img))),
            pending_shadow_atlas_image: Arc::new(Mutex::new(Some(shadow_img))),
            pending_gradient_atlas_image: Arc::new(Mutex::new(Some(gradient_img))),
            atlas_image: Arc::new(Mutex::new(None)),
            shadow_atlas_image: Arc::new(Mutex::new(None)),
            gradient_atlas_image: Arc::new(Mutex::new(None)),
        })
    }

    fn extensions(&self) -> &[&str] {
        &["vlm.bin"]
    }
}

/// 扫描场景目录自动发现 `.vlm.bin`（无需额外命令行参数）
pub fn find_vlm_file_in_dir(scene_dir: &Path) -> Option<String> {
    let entries = std::fs::read_dir(scene_dir).ok()?;
    for entry in entries.flatten() {
        let path: PathBuf = entry.path();
        if let Some(fname) = path.file_name().and_then(|s| s.to_str())
            && fname.ends_with(".vlm.bin")
        {
            return Some(fname.to_string());
        }
    }
    None
}

#[derive(Clone, Debug)]
pub struct ResolvedLightingZone {
    pub id: String,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub vlm_asset_path: String,
    pub vlm_disk_path: PathBuf,
    pub irradiance_asset_path: Option<String>,
    pub irradiance_bounds_min: Option<Vec3>,
    pub irradiance_bounds_max: Option<Vec3>,
}

#[derive(Resource, Clone)]
pub struct VlmConfig {
    pub asset_path: Option<String>,
    pub zones: Vec<ResolvedLightingZone>,
    pub enabled: bool,
    pub intensity: f32,
    pub sun_shadow_strength: f32,
    pub direction_blend: f32,
    pub level0_max_distance: f32,
    pub near_rt_shadow_fade: Vec2,
    pub allow_dir_gi: bool,
    pub dir_gi_max_distance: f32,
    pub dual_axis_max_distance: f32,
    pub level_blend_start: f32,
}

impl Default for VlmConfig {
    fn default() -> Self {
        Self {
            asset_path: None,
            zones: Vec::new(),
            enabled: true,
            intensity: 1.0,
            sun_shadow_strength: 1.0,
            direction_blend: 0.72,
            level0_max_distance: 15.0,
            near_rt_shadow_fade: Vec2::ZERO,
            allow_dir_gi: true,
            dir_gi_max_distance: 10.0,
            dual_axis_max_distance: 6.0,
            level_blend_start: 0.86,
        }
    }
}

#[derive(Resource, Clone, Default)]
pub struct VlmStatus {
    pub loaded: bool,
    pub uploading: bool,
    pub enabled: bool,
    pub used_tiles: u32,
    pub atlas_size: UVec2,
    pub texel_size_cm: f32,
    pub shadow_used_tiles: u32,
    pub shadow_texel_size_cm: f32,
    pub shadow_atlas_layers: u32,
    pub intensity: f32,
    pub has_directional_gradient: bool,
    pub packed_gi_rgb9e5: bool,
    pub dir_gi_max_distance: f32,
    pub dual_axis_max_distance: f32,
    pub vlm_quality_label: String,
    pub active_zone_id: Option<String>,
    pub zone_count: usize,
}

#[derive(Default)]
enum VlmUploadStage {
    #[default]
    Idle,
    PrepareDrain {
        handle: Handle<VirtualLightmapAsset>,
        wait_frames: u8,
    },
    GiUploaded {
        handle: Handle<VirtualLightmapAsset>,
        atlas_handle: Handle<Image>,
        wait_frames: u8,
    },
    ShadowUploaded {
        handle: Handle<VirtualLightmapAsset>,
        atlas_handle: Handle<Image>,
        shadow_atlas_handle: Handle<Image>,
        wait_frames: u8,
    },
    GradientUploaded {
        handle: Handle<VirtualLightmapAsset>,
        atlas_handle: Handle<Image>,
        shadow_atlas_handle: Handle<Image>,
        gradient_atlas_handle: Handle<Image>,
        wait_frames: u8,
    },
}

type WindowKey = (usize, [Option<usize>; 4]);

#[derive(Clone)]
struct WindowZoneInput {
    id: String,
    disk_path: PathBuf,
    bounds_min: Vec3,
    bounds_max: Vec3,
}

#[derive(Resource, Default)]
struct VlmRuntime {
    handle: Option<Handle<VirtualLightmapAsset>>,
    pending_handle: Option<Handle<VirtualLightmapAsset>>,
    pending_zone_id: Option<String>,
    active_zone_idx: Option<usize>,
    active_quadrant: Option<(u8, u8)>,
    active_window_key: Option<WindowKey>,
    building_window_key: Option<WindowKey>,
    building_label: Option<String>,
    pending_build_rx: Option<Mutex<Receiver<Result<VirtualLightmapAsset, String>>>>,
    last_build_time_secs: Option<f32>,
    last_build_cam_xz: Option<Vec2>,
    spawned_probe_zones: HashMap<usize, Entity>,
    upload_stage: VlmUploadStage,
    applied: bool,
    revision: u64,
}

pub struct VlmScenePlugin;

impl Plugin for VlmScenePlugin {
    fn build(&self, app: &mut App) {
        app.init_asset::<VirtualLightmapAsset>()
            .init_asset_loader::<VirtualLightmapLoader>()
            .init_resource::<VlmStatus>()
            .init_resource::<VlmRuntime>()
            .add_systems(Startup, load_vlm_asset)
            .add_systems(
                Update,
                (
                    update_zone_lighting,
                    activate_vlm_when_ready,
                    toggle_vlm,
                    adjust_vlm_intensity,
                    cycle_vlm_quality,
                )
                    .chain(),
            );
    }
}

fn load_vlm_asset(
    asset_server: Res<AssetServer>,
    config: Res<VlmConfig>,
    mut runtime: ResMut<VlmRuntime>,
    mut status: ResMut<VlmStatus>,
) {
    status.zone_count = config.zones.len();
    status.enabled = config.enabled && (config.asset_path.is_some() || !config.zones.is_empty());
    status.intensity = config.intensity;
    if config.zones.is_empty()
        && let Some(ref path) = config.asset_path
    {
        info!("正在异步加载预构建 Virtual Lightmap: {path}");
        let h = asset_server.load(path);
        runtime.handle = Some(h.clone());
        runtime.pending_handle = Some(h);
        runtime.pending_zone_id = None;
        runtime.applied = false;
    }
}

#[inline]
fn zone_xz_distance(cam: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let cx = cam.x.clamp(bmin.x, bmax.x);
    let cz = cam.z.clamp(bmin.z, bmax.z);
    let dx = cam.x - cx;
    let dz = cam.z - cz;
    (dx * dx + dz * dz).sqrt()
}

fn zone_contains_xz(z: &ResolvedLightingZone, x: f32, z_coord: f32) -> bool {
    const EPS: f32 = 0.25;
    x >= z.bounds_min.x - EPS
        && x <= z.bounds_max.x + EPS
        && z_coord >= z.bounds_min.z - EPS
        && z_coord <= z.bounds_max.z + EPS
}

fn find_zone_at_xz(zones: &[ResolvedLightingZone], x: f32, z_coord: f32) -> Option<usize> {
    zones
        .iter()
        .enumerate()
        .find(|(_, z)| zone_contains_xz(z, x, z_coord))
        .map(|(i, _)| i)
}

fn build_merged_vlm_window(
    primary_slot: usize,
    slot_specs: [Option<WindowZoneInput>; 4],
    split_x: f32,
    split_z: f32,
    primary_bounds_xz: Vec4,
) -> Result<VirtualLightmapAsset, String> {
    let mut merged_table: Vec<[u32; 2]> = Vec::new();
    let mut gi_bytes: Vec<u8> = Vec::new();
    let mut shd_bytes: Vec<u8> = Vec::new();
    let mut gpu_zones = [GpuVirtualLightmapZone::default(); 4];

    let mut total_gi_tiles = 0u32;
    let mut total_shd_tiles = 0u32;
    let mut total_gi_layers = 0u32;
    let mut total_shd_layers = 0u32;
    let mut ref_texel = 0.085f32;
    let mut ref_levels = 2u32;
    let mut ref_shd_texel = 0.067f32;
    let mut ref_shd_levels = 1u32;
    let mut ref_sun = Vec3::Y;

    // 先处理中心主区以确保全局参数优先取自中心区
    let mut order = [0usize; 4];
    order[0] = primary_slot;
    let mut oi = 1usize;
    for s in 0..4 {
        if s != primary_slot {
            order[oi] = s;
            oi += 1;
        }
    }

    let mut neighbor_gi_base_layer = 0u32;
    let mut neighbor_gi_cursor = 0u32;
    let mut neighbor_shd_base_layer = 0u32;
    let mut neighbor_shd_cursor = 0u32;

    for &slot in &order {
        let Some(ref spec) = slot_specs[slot] else {
            continue;
        };
        let file_bytes = std::fs::read(&spec.disk_path)
            .map_err(|e| format!("读取分区 '{}' ({}) 失败: {e}", spec.id, spec.disk_path.display()))?;
        let raw = parse_vlm_bytes(&file_bytes)
            .map_err(|e| format!("解析分区 '{}' 失败: {e}", spec.id))?;
        drop(file_bytes);

        if slot == primary_slot {
            ref_texel = raw.texel_size_min;
            ref_levels = raw.level_count;
            ref_shd_texel = raw.shadow_texel_size_min;
            ref_shd_levels = raw.shadow_level_count;
            ref_sun = raw.sun_dir_to_light;
        }

        let is_primary = slot == primary_slot;
        let gi_off = merged_table.len() as u32;
        merged_table.extend_from_slice(&raw.tile_table[..raw.table_capacity as usize]);
        let tile_sun_vis = compute_gi_tile_sun_vis_u8(
            &raw.atlas_bytes,
            raw.atlas_width,
            raw.atlas_height,
            raw.tiles_per_row,
            raw.used_tile_count,
        );
        pack_gi_table_sun_vis(
            &mut merged_table[gi_off as usize..gi_off as usize + raw.table_capacity as usize],
            &tile_sun_vis,
        );

        let (gi_layer_off, gi_tile_off) = if is_primary {
            write_gi_tiles_rgb9e5(
                &mut gi_bytes,
                &mut total_gi_layers,
                0,
                0,
                &raw.atlas_bytes,
                raw.atlas_width,
                raw.atlas_height,
                raw.tiles_per_row,
                raw.used_tile_count,
                false,
            );
            neighbor_gi_base_layer = total_gi_layers;
            (0, 0)
        } else {
            let off = neighbor_gi_cursor;
            write_gi_tiles_rgb9e5(
                &mut gi_bytes,
                &mut total_gi_layers,
                neighbor_gi_base_layer,
                off,
                &raw.atlas_bytes,
                raw.atlas_width,
                raw.atlas_height,
                raw.tiles_per_row,
                raw.used_tile_count,
                true,
            );
            neighbor_gi_cursor = neighbor_gi_cursor.saturating_add(raw.used_tile_count);
            (neighbor_gi_base_layer, off)
        };
        total_gi_tiles = total_gi_tiles.saturating_add(raw.used_tile_count);

        let (shd_table, shd_atlas) = if raw.shadow_used_tile_count > 0 {
            let so = merged_table.len() as u32;
            merged_table.extend_from_slice(&raw.tile_table[raw.table_capacity as usize..]);
            let (sl_off, st_off, shd_atlas_vec) = if is_primary {
                write_shadow_tiles_r8(
                    &mut shd_bytes,
                    &mut total_shd_layers,
                    0,
                    0,
                    &raw.shadow_atlas_bytes,
                    raw.shadow_atlas_width,
                    raw.shadow_atlas_height,
                    raw.shadow_tiles_per_row,
                    raw.shadow_tiles_per_layer,
                    raw.shadow_used_tile_count,
                    false,
                );
                neighbor_shd_base_layer = total_shd_layers;
                (0, 0, UVec4::new(VLM_PRIMARY_TPR, VLM_PRIMARY_TPL, 10 | (8 << 16), 0))
            } else {
                let off = neighbor_shd_cursor;
                write_shadow_tiles_r8(
                    &mut shd_bytes,
                    &mut total_shd_layers,
                    neighbor_shd_base_layer,
                    off,
                    &raw.shadow_atlas_bytes,
                    raw.shadow_atlas_width,
                    raw.shadow_atlas_height,
                    raw.shadow_tiles_per_row,
                    raw.shadow_tiles_per_layer,
                    raw.shadow_used_tile_count,
                    true,
                );
                neighbor_shd_cursor = neighbor_shd_cursor.saturating_add(raw.shadow_used_tile_count);
                (
                    neighbor_shd_base_layer,
                    off,
                    UVec4::new(VLM_NEIGHBOR_TPR, VLM_NEIGHBOR_TPL, 6 | (4 << 16), off),
                )
            };
            let _ = st_off;
            total_shd_tiles = total_shd_tiles.saturating_add(raw.shadow_used_tile_count);
            (
                UVec4::new(
                    so,
                    raw.shadow_table_capacity.saturating_sub(1),
                    raw.shadow_search_count.clamp(1, 256),
                    sl_off,
                ),
                shd_atlas_vec,
            )
        } else {
            (UVec4::ZERO, UVec4::ZERO)
        };

        gpu_zones[slot] = GpuVirtualLightmapZone {
            gi_table: UVec4::new(
                gi_off,
                raw.table_capacity.saturating_sub(1),
                raw.search_count.clamp(1, 256),
                gi_layer_off,
            ),
            gi_atlas: if is_primary {
                UVec4::new(VLM_PRIMARY_TPR, VLM_PRIMARY_TPL, 10 | (8 << 16), gi_tile_off)
            } else {
                UVec4::new(VLM_NEIGHBOR_TPR, VLM_NEIGHBOR_TPL, 6 | (4 << 16), gi_tile_off)
            },
            shd_table,
            shd_atlas,
            bounds_xz: Vec4::new(
                spec.bounds_min.x,
                spec.bounds_min.z,
                spec.bounds_max.x,
                spec.bounds_max.z,
            ),
        };
    }

    if total_gi_layers == 0 || gi_bytes.is_empty() {
        return Err("2x2 VLM 窗口未包含有效 GI 砖块".to_string());
    }
    if total_shd_layers == 0 || shd_bytes.is_empty() {
        total_shd_layers = 1;
        shd_bytes.resize(
            (VLM_ARRAY_ATLAS_SIZE as usize) * (VLM_ARRAY_ATLAS_SIZE as usize),
            255u8,
        );
    }

    let sampler_desc = default_vlm_sampler();
    let mut atlas_img = Image::new(
        Extent3d {
            width: VLM_ARRAY_ATLAS_SIZE,
            height: VLM_ARRAY_ATLAS_SIZE,
            depth_or_array_layers: total_gi_layers,
        },
        TextureDimension::D2,
        gi_bytes,
        TextureFormat::Rgb9e5Ufloat,
        RenderAssetUsages::RENDER_WORLD,
    );
    atlas_img.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..Default::default()
    });
    atlas_img.sampler = ImageSampler::Descriptor(sampler_desc.clone());

    let mut shadow_img = Image::new(
        Extent3d {
            width: VLM_ARRAY_ATLAS_SIZE,
            height: VLM_ARRAY_ATLAS_SIZE,
            depth_or_array_layers: total_shd_layers,
        },
        TextureDimension::D2,
        shd_bytes,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    shadow_img.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..Default::default()
    });
    shadow_img.sampler = ImageSampler::Descriptor(sampler_desc.clone());

    let mut gradient_img = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![0xFFu8, 0xDF, 0xFD, 0xDF],
        TextureFormat::Rgb10a2Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    gradient_img.sampler = ImageSampler::Descriptor(sampler_desc);

    let zone_slots_present = gpu_zones.iter().filter(|z| z.gi_table.z > 0).count().max(1);
    Ok(VirtualLightmapAsset {
        texel_size_min: ref_texel,
        level_count: ref_levels,
        table_capacity: gpu_zones[primary_slot].gi_table.y.saturating_add(1),
        used_tile_count: total_gi_tiles,
        search_count: gpu_zones[primary_slot].gi_table.z,
        tiles_per_row: VLM_PRIMARY_TPR,
        atlas_width: VLM_ARRAY_ATLAS_SIZE,
        atlas_height: VLM_ARRAY_ATLAS_SIZE,
        shadow_texel_size_min: ref_shd_texel,
        shadow_level_count: ref_shd_levels,
        shadow_table_capacity: if total_shd_tiles > 0 {
            gpu_zones[primary_slot].shd_table.y.saturating_add(1)
        } else {
            0
        },
        shadow_used_tile_count: total_shd_tiles,
        shadow_search_count: gpu_zones[primary_slot].shd_table.z,
        shadow_tiles_per_row: VLM_PRIMARY_TPR,
        shadow_tiles_per_layer: VLM_PRIMARY_TPL,
        shadow_atlas_width: VLM_ARRAY_ATLAS_SIZE,
        shadow_atlas_height: VLM_ARRAY_ATLAS_SIZE,
        shadow_atlas_layers: total_shd_layers,
        sun_dir_to_light: ref_sun,
        has_directional_gradient: false,
        packed_gi_rgb9e5: true,
        zone_grid: Vec4::new(split_x, split_z, zone_slots_present.max(2) as f32, 4.0),
        primary_bounds_xz,
        zones: gpu_zones,
        tile_table: merged_table.into(),
        pending_atlas_image: Arc::new(Mutex::new(Some(atlas_img))),
        pending_shadow_atlas_image: Arc::new(Mutex::new(Some(shadow_img))),
        pending_gradient_atlas_image: Arc::new(Mutex::new(Some(gradient_img))),
        atlas_image: Arc::new(Mutex::new(None)),
        shadow_atlas_image: Arc::new(Mutex::new(None)),
        gradient_atlas_image: Arc::new(Mutex::new(None)),
    })
}

/// 判断 2x2 VLM 滑窗是否受节流门保护：避免玩家在区界来回走动时 36 秒重建 9 次并阻塞全部流送；
/// 初次构建、包含的可用 Zone 数量变化或主 Zone 彻底切换时立即放行。
pub fn should_throttle_vlm_window_rebuild(
    now_secs: f32,
    last_build_secs: Option<f32>,
    cam_xz: Vec2,
    last_cam_xz: Option<Vec2>,
    prev_primary_idx: Option<usize>,
    new_primary_idx: usize,
) -> bool {
    let Some(prev_t) = last_build_secs else {
        return false;
    };
    if prev_primary_idx.is_some_and(|p| p != new_primary_idx) {
        return false;
    }
    let elapsed = (now_secs - prev_t).max(0.0);
    let moved = last_cam_xz.map_or(f32::INFINITY, |p| p.distance(cam_xz));
    elapsed < 6.0 && moved < 10.0
}

fn select_vlm_window_quadrant(
    look_x: f32,
    look_z: f32,
    primary_center_x: f32,
    primary_center_z: f32,
    prev_quad: Option<(u8, u8)>,
) -> (u8, u8) {
    const QUAD_HYSTERESIS_M: f32 = 5.5;
    let qx = match prev_quad {
        Some((0, _)) if look_x < primary_center_x + QUAD_HYSTERESIS_M => 0,
        Some((1, _)) if look_x > primary_center_x - QUAD_HYSTERESIS_M => 1,
        _ => {
            if look_x >= primary_center_x {
                1
            } else {
                0
            }
        }
    };
    let qz = match prev_quad {
        Some((_, 0)) if look_z < primary_center_z + QUAD_HYSTERESIS_M => 0,
        Some((_, 1)) if look_z > primary_center_z - QUAD_HYSTERESIS_M => 1,
        _ => {
            if look_z >= primary_center_z {
                1
            } else {
                0
            }
        }
    };
    (qx, qz)
}

fn update_zone_lighting(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    time: Res<Time>,
    config: Res<VlmConfig>,
    irradiance_config: Res<IrradianceConfig>,
    mut runtime: ResMut<VlmRuntime>,
    camera_query: Query<&GlobalTransform, With<Camera3d>>,
) {
    if config.zones.is_empty() || !config.enabled {
        return;
    }

    let (cam_pos, cam_fwd) = camera_query
        .iter()
        .next()
        .map(|tf| (tf.translation(), tf.forward().as_vec3()))
        .unwrap_or((Vec3::ZERO, Vec3::NEG_Z));

    const ZONE_HYSTERESIS_M: f32 = 5.0;
    let mut target_idx = None;
    if let Some(cur_idx) = runtime.active_zone_idx
        && let Some(cur) = config.zones.get(cur_idx)
        && cam_pos.x >= cur.bounds_min.x - ZONE_HYSTERESIS_M
        && cam_pos.x <= cur.bounds_max.x + ZONE_HYSTERESIS_M
        && cam_pos.z >= cur.bounds_min.z - ZONE_HYSTERESIS_M
        && cam_pos.z <= cur.bounds_max.z + ZONE_HYSTERESIS_M
    {
        target_idx = Some(cur_idx);
    }

    let primary_idx = target_idx.unwrap_or_else(|| {
        config
            .zones
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                zone_xz_distance(cam_pos, a.bounds_min, a.bounds_max)
                    .total_cmp(&zone_xz_distance(cam_pos, b.bounds_min, b.bounds_max))
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    });

    let pzone = &config.zones[primary_idx];
    let pcx = (pzone.bounds_min.x + pzone.bounds_max.x) * 0.5;
    let pcz = (pzone.bounds_min.z + pzone.bounds_max.z) * 0.5;
    let zw = (pzone.bounds_max.x - pzone.bounds_min.x).max(4.0);
    let zd = (pzone.bounds_max.z - pzone.bounds_min.z).max(4.0);

    let fwd_xz = Vec3::new(cam_fwd.x, 0.0, cam_fwd.z).normalize_or_zero();
    let look_pos = cam_pos + fwd_xz * 4.0;
    let prev_quad = if runtime.active_zone_idx == Some(primary_idx) {
        runtime.active_quadrant
    } else {
        None
    };
    let (qx, qz) = select_vlm_window_quadrant(look_pos.x, look_pos.z, pcx, pcz, prev_quad);
    runtime.active_quadrant = Some((qx, qz));

    // primary 占象限 (px_in_win, pz_in_win) 使得窗口中心对齐 split 十字线
    let (px_in_win, split_x) = if qx == 1 {
        (0usize, pzone.bounds_max.x)
    } else {
        (1usize, pzone.bounds_min.x)
    };
    let (pz_in_win, split_z) = if qz == 1 {
        (0usize, pzone.bounds_max.z)
    } else {
        (1usize, pzone.bounds_min.z)
    };
    let primary_slot = px_in_win + pz_in_win * 2;

    let mut slots: [Option<usize>; 4] = [None; 4];
    for sz in 0..2usize {
        for sx in 0..2usize {
            let slot = sx + sz * 2;
            if slot == primary_slot {
                slots[slot] = Some(primary_idx);
            } else {
                let sample_x = split_x + if sx == 0 { -zw * 0.5 } else { zw * 0.5 };
                let sample_z = split_z + if sz == 0 { -zd * 0.5 } else { zd * 0.5 };
                slots[slot] = find_zone_at_xz(&config.zones, sample_x, sample_z);
            }
        }
    }

    let window_key: WindowKey = (primary_idx, slots);
    let prev_primary_idx = runtime.active_zone_idx;
    if Some(primary_idx) != runtime.active_zone_idx {
        runtime.active_zone_idx = Some(primary_idx);
        // 保留激活 Zone 与最近最多 4 个邻区（共 <= 5 个）IrradianceVolume 以平滑混合动态角色光照
        let mut ranked: Vec<(usize, f32)> = config
            .zones
            .iter()
            .enumerate()
            .filter(|(_, z)| {
                z.irradiance_asset_path.is_some()
                    && z.irradiance_bounds_min.is_some()
                    && z.irradiance_bounds_max.is_some()
            })
            .map(|(i, z)| {
                let d = if i == primary_idx {
                    -1.0
                } else {
                    zone_xz_distance(cam_pos, z.bounds_min, z.bounds_max)
                };
                (i, d)
            })
            .collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
        ranked.truncate(5);

        let keep_indices: Vec<usize> = ranked.iter().map(|(i, _)| *i).collect();
        runtime.spawned_probe_zones.retain(|idx, entity| {
            if keep_indices.contains(idx) {
                true
            } else {
                commands.entity(*entity).despawn();
                false
            }
        });

        let irr_intensity = if irradiance_config.enabled {
            irradiance_config.intensity
        } else {
            0.0
        };
        for idx in keep_indices {
            if runtime.spawned_probe_zones.contains_key(&idx) {
                continue;
            }
            let z = &config.zones[idx];
            let (Some(path), Some(bmin), Some(bmax)) = (
                z.irradiance_asset_path.as_ref(),
                z.irradiance_bounds_min,
                z.irradiance_bounds_max,
            ) else {
                continue;
            };
            let tf = Transform::from_translation((bmin + bmax) * 0.5)
                .with_scale((bmax - bmin).max(Vec3::splat(0.1)));
            let entity = commands
                .spawn((
                    Name::new(format!("ZoneProbe:{}", z.id)),
                    tf,
                    LightProbe::default(),
                    IrradianceVolume {
                        voxels: asset_server.load(path),
                        intensity: irr_intensity,
                        affects_lightmapped_meshes: false,
                    },
                ))
                .id();
            runtime.spawned_probe_zones.insert(idx, entity);
        }
    }

    if Some(window_key) == runtime.active_window_key
        || Some(window_key) == runtime.building_window_key
    {
        return;
    }
    let now_secs = time.elapsed_secs();
    let cam_xz = Vec2::new(cam_pos.x, cam_pos.z);
    if runtime.active_window_key.is_some()
        && should_throttle_vlm_window_rebuild(
            now_secs,
            runtime.last_build_time_secs,
            cam_xz,
            runtime.last_build_cam_xz,
            prev_primary_idx,
            primary_idx,
        )
    {
        return;
    }
    runtime.last_build_time_secs = Some(now_secs);
    runtime.last_build_cam_xz = Some(cam_xz);

    let loaded_cnt = slots.iter().filter(|s| s.is_some()).count();
    let label = format!("{} [2x2:{}z]", pzone.id, loaded_cnt);
    info!(
        "后台构建 2x2 VLM 滑窗 -> '{}' (split=({:.1}, {:.1}), zones={:?})",
        label, split_x, split_z, slots
    );

    let slot_specs: [Option<WindowZoneInput>; 4] = std::array::from_fn(|s| {
        slots[s].map(|zi| {
            let z = &config.zones[zi];
            WindowZoneInput {
                id: z.id.clone(),
                disk_path: z.vlm_disk_path.clone(),
                bounds_min: z.bounds_min,
                bounds_max: z.bounds_max,
            }
        })
    });
    let primary_bounds_xz = Vec4::new(
        pzone.bounds_min.x,
        pzone.bounds_min.z,
        pzone.bounds_max.x,
        pzone.bounds_max.z,
    );

    let (tx, rx) = mpsc::channel();
    runtime.pending_build_rx = Some(Mutex::new(rx));
    runtime.building_window_key = Some(window_key);
    runtime.building_label = Some(label);
    AsyncComputeTaskPool::get()
        .spawn(async move {
            let _ = tx.send(build_merged_vlm_window(
                primary_slot,
                slot_specs,
                split_x,
                split_z,
                primary_bounds_xz,
            ));
        })
        .detach();
}

fn activate_vlm_when_ready(
    mut commands: Commands,
    config: Res<VlmConfig>,
    mut runtime: ResMut<VlmRuntime>,
    mut status: ResMut<VlmStatus>,
    mut vlm_assets: ResMut<Assets<VirtualLightmapAsset>>,
    mut images: ResMut<Assets<Image>>,
) {
    if let Some(ref rx_mutex) = runtime.pending_build_rx {
        let try_res = rx_mutex.lock().ok().map(|rx| rx.try_recv());
        match try_res {
            Some(Ok(Ok(built_asset))) => {
                // 先释放旧滑窗 VLM 显存再分帧上传新窗口，消除切窗瞬间双份 VLM + staging 峰值 OOM
                let had_prev = runtime.handle.is_some();
                if had_prev {
                    commands.remove_resource::<VirtualLightmap>();
                    runtime.handle = None;
                }
                let h = vlm_assets.add(built_asset);
                runtime.pending_handle = Some(h.clone());
                runtime.pending_zone_id = runtime.building_label.take();
                runtime.active_window_key = runtime.building_window_key.take();
                runtime.pending_build_rx = None;
                runtime.upload_stage = VlmUploadStage::PrepareDrain {
                    handle: h,
                    wait_frames: if had_prev { 4 } else { 2 },
                };
                runtime.applied = false;
                status.uploading = true;
                return;
            }
            Some(Ok(Err(err))) => {
                error!("后台构建 2x2 VLM 滑窗失败: {err}");
                runtime.pending_build_rx = None;
                runtime.building_window_key = None;
                runtime.building_label = None;
            }
            Some(Err(mpsc::TryRecvError::Disconnected)) | None => {
                runtime.pending_build_rx = None;
                runtime.building_window_key = None;
                runtime.building_label = None;
            }
            Some(Err(mpsc::TryRecvError::Empty)) => {}
        }
    }

    if runtime.applied {
        status.uploading = false;
        return;
    }
    let Some(target_handle) = runtime.pending_handle.clone().or_else(|| runtime.handle.clone()) else {
        status.uploading = false;
        return;
    };

    let stage = std::mem::take(&mut runtime.upload_stage);
    match stage {
        VlmUploadStage::Idle => {
            if vlm_assets.get(&target_handle).is_none() {
                return;
            }
            status.uploading = true;
            runtime.upload_stage = VlmUploadStage::PrepareDrain {
                handle: target_handle,
                wait_frames: 2,
            };
        }
        VlmUploadStage::PrepareDrain {
            handle,
            wait_frames,
        } => {
            if handle != target_handle {
                status.uploading = false;
                return;
            }
            if wait_frames > 0 {
                status.uploading = true;
                runtime.upload_stage = VlmUploadStage::PrepareDrain {
                    handle,
                    wait_frames: wait_frames - 1,
                };
                return;
            }
            let Some(asset) = vlm_assets.get(&handle) else {
                status.uploading = false;
                return;
            };
            let atlas_handle = {
                let mut cached = asset.atlas_image.lock().unwrap();
                if let Some(ref h) = *cached {
                    h.clone()
                } else {
                    let Some(atlas_img) = asset.pending_atlas_image.lock().unwrap().take() else {
                        return;
                    };
                    let h = images.add(atlas_img);
                    *cached = Some(h.clone());
                    h
                }
            };
            status.uploading = true;
            runtime.upload_stage = VlmUploadStage::GiUploaded {
                handle,
                atlas_handle,
                wait_frames: 5,
            };
        }
        VlmUploadStage::GiUploaded {
            handle,
            atlas_handle,
            wait_frames,
        } => {
            if handle != target_handle {
                status.uploading = false;
                return;
            }
            if wait_frames > 0 {
                status.uploading = true;
                runtime.upload_stage = VlmUploadStage::GiUploaded {
                    handle,
                    atlas_handle,
                    wait_frames: wait_frames - 1,
                };
                return;
            }
            let Some(asset) = vlm_assets.get(&handle) else {
                status.uploading = true;
                runtime.upload_stage = VlmUploadStage::GiUploaded {
                    handle,
                    atlas_handle,
                    wait_frames: 0,
                };
                return;
            };
            let shadow_atlas_handle = {
                let mut cached = asset.shadow_atlas_image.lock().unwrap();
                if let Some(ref h) = *cached {
                    h.clone()
                } else {
                    let Some(shadow_img) = asset.pending_shadow_atlas_image.lock().unwrap().take() else {
                        return;
                    };
                    let h = images.add(shadow_img);
                    *cached = Some(h.clone());
                    h
                }
            };
            status.uploading = true;
            runtime.upload_stage = VlmUploadStage::ShadowUploaded {
                handle,
                atlas_handle,
                shadow_atlas_handle,
                wait_frames: 4,
            };
        }
        VlmUploadStage::ShadowUploaded {
            handle,
            atlas_handle,
            shadow_atlas_handle,
            wait_frames,
        } => {
            if handle != target_handle {
                status.uploading = false;
                return;
            }
            if wait_frames > 0 {
                status.uploading = true;
                runtime.upload_stage = VlmUploadStage::ShadowUploaded {
                    handle,
                    atlas_handle,
                    shadow_atlas_handle,
                    wait_frames: wait_frames - 1,
                };
                return;
            }
            let Some(asset) = vlm_assets.get(&handle) else {
                status.uploading = true;
                runtime.upload_stage = VlmUploadStage::ShadowUploaded {
                    handle,
                    atlas_handle,
                    shadow_atlas_handle,
                    wait_frames: 0,
                };
                return;
            };
            let gradient_atlas_handle = if !config.allow_dir_gi || !asset.has_directional_gradient {
                let _ = asset.pending_gradient_atlas_image.lock().unwrap().take();
                let mut dummy = Image::new(
                    Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    TextureDimension::D2,
                    vec![0xFFu8, 0xDF, 0xFD, 0xDF],
                    TextureFormat::Rgb10a2Unorm,
                    RenderAssetUsages::RENDER_WORLD,
                );
                dummy.sampler = ImageSampler::Descriptor(default_vlm_sampler());
                images.add(dummy)
            } else {
                let mut cached = asset.gradient_atlas_image.lock().unwrap();
                if let Some(ref h) = *cached {
                    h.clone()
                } else {
                    let Some(grad_img) = asset.pending_gradient_atlas_image.lock().unwrap().take() else {
                        return;
                    };
                    let h = images.add(grad_img);
                    *cached = Some(h.clone());
                    h
                }
            };
            status.uploading = true;
            runtime.upload_stage = VlmUploadStage::GradientUploaded {
                handle,
                atlas_handle,
                shadow_atlas_handle,
                gradient_atlas_handle,
                wait_frames: if asset.has_directional_gradient && config.allow_dir_gi { 4 } else { 0 },
            };
        }
        VlmUploadStage::GradientUploaded {
            handle,
            atlas_handle,
            shadow_atlas_handle,
            gradient_atlas_handle,
            wait_frames,
        } => {
            if handle != target_handle {
                status.uploading = false;
                return;
            }
            if wait_frames > 0 {
                status.uploading = true;
                runtime.upload_stage = VlmUploadStage::GradientUploaded {
                    handle,
                    atlas_handle,
                    shadow_atlas_handle,
                    gradient_atlas_handle,
                    wait_frames: wait_frames - 1,
                };
                return;
            }
            let Some(asset) = vlm_assets.get(&handle) else {
                return;
            };

            runtime.handle = Some(handle);
            runtime.revision += 1;
            let effective_dir_gi = asset.has_directional_gradient && config.allow_dir_gi;
            let effective_dir_gi_dist = if effective_dir_gi {
                config.dir_gi_max_distance.max(0.0)
            } else {
                0.0
            };
            let resource = VirtualLightmap {
                enabled: config.enabled,
                intensity: config.intensity,
                sun_shadow_strength: config.sun_shadow_strength,
                direction_blend: config.direction_blend,
                level0_max_distance: config.level0_max_distance,
                texel_size_min: asset.texel_size_min,
                level_count: asset.level_count,
                table_capacity: asset.table_capacity,
                used_tile_count: asset.used_tile_count,
                search_count: asset.search_count,
                tiles_per_row: asset.tiles_per_row,
                atlas_width: asset.atlas_width,
                atlas_height: asset.atlas_height,
                shadow_texel_size_min: asset.shadow_texel_size_min,
                shadow_level_count: asset.shadow_level_count,
                shadow_table_capacity: asset.shadow_table_capacity,
                shadow_used_tile_count: asset.shadow_used_tile_count,
                shadow_search_count: asset.shadow_search_count,
                shadow_tiles_per_row: asset.shadow_tiles_per_row,
                shadow_tiles_per_layer: asset.shadow_tiles_per_layer,
                shadow_atlas_width: asset.shadow_atlas_width,
                shadow_atlas_height: asset.shadow_atlas_height,
                shadow_atlas_layers: asset.shadow_atlas_layers,
                sun_dir_to_light: asset.sun_dir_to_light,
                tile_table: Arc::clone(&asset.tile_table),
                atlas_image: atlas_handle,
                shadow_atlas_image: shadow_atlas_handle,
                gradient_atlas_image: gradient_atlas_handle,
                has_directional_gradient: effective_dir_gi,
                level_angle: 0.5,
                revision: runtime.revision,
                near_rt_shadow_fade: config.near_rt_shadow_fade,
                zone_grid: asset.zone_grid,
                primary_bounds_xz: asset.primary_bounds_xz,
                dir_gi_max_distance: effective_dir_gi_dist,
                dual_axis_max_distance: config.dual_axis_max_distance.max(0.0),
                level_blend_start: config.level_blend_start.clamp(0.5, 0.98),
                packed_gi_rgb9e5: asset.packed_gi_rgb9e5,
                zones: asset.zones,
            };

            info!(
                "Virtual Lightmap 就绪: GI {} 砖块 (表长={}, Atlas {}x{} {}, Level0={:.1}cm, levels={}{}, DirGI<={:.0}m, Dual<={:.0}m) | Shadow {} 砖块 ({}x{}x{}L, Level0={:.1}cm)",
                asset.used_tile_count,
                asset.table_capacity,
                asset.atlas_width,
                asset.atlas_height,
                if asset.packed_gi_rgb9e5 { "Rgb9e5" } else { "Rgba16F" },
                asset.texel_size_min * 100.0,
                asset.level_count,
                if effective_dir_gi { ", DirGI" } else { "" },
                effective_dir_gi_dist,
                config.dual_axis_max_distance.max(0.0),
                asset.shadow_used_tile_count,
                asset.shadow_atlas_width,
                asset.shadow_atlas_height,
                asset.shadow_atlas_layers,
                asset.shadow_texel_size_min * 100.0,
            );

            status.loaded = true;
            status.uploading = false;
            status.enabled = config.enabled;
            status.used_tiles = asset.used_tile_count;
            status.atlas_size = UVec2::new(asset.atlas_width, asset.atlas_height);
            status.texel_size_cm = asset.texel_size_min * 100.0;
            status.shadow_used_tiles = asset.shadow_used_tile_count;
            status.shadow_texel_size_cm = asset.shadow_texel_size_min * 100.0;
            status.shadow_atlas_layers = asset.shadow_atlas_layers;
            status.intensity = config.intensity;
            status.has_directional_gradient = effective_dir_gi;
            status.packed_gi_rgb9e5 = asset.packed_gi_rgb9e5;
            status.dir_gi_max_distance = effective_dir_gi_dist;
            status.dual_axis_max_distance = config.dual_axis_max_distance.max(0.0);
            status.vlm_quality_label = classify_vlm_quality_label(
                effective_dir_gi_dist,
                config.dual_axis_max_distance.max(0.0),
            );
            status.active_zone_id = runtime.pending_zone_id.clone();
            status.zone_count = config.zones.len();

            commands.insert_resource(resource);
            runtime.applied = true;
        }
    }
}

fn toggle_vlm(
    keys: Res<ButtonInput<KeyCode>>,
    mut config: ResMut<VlmConfig>,
    mut status: ResMut<VlmStatus>,
    mut vlm: Option<ResMut<VirtualLightmap>>,
) {
    if !keys.just_pressed(KeyCode::KeyV) {
        return;
    }
    let Some(ref mut vlm_res) = vlm else {
        return;
    };
    config.enabled = !config.enabled;
    vlm_res.enabled = config.enabled;
    status.enabled = config.enabled;
    info!(
        "Virtual Lightmap: {}",
        if config.enabled { "ON" } else { "OFF" }
    );
}

fn adjust_vlm_intensity(
    keys: Res<ButtonInput<KeyCode>>,
    mut config: ResMut<VlmConfig>,
    mut status: ResMut<VlmStatus>,
    mut vlm: Option<ResMut<VirtualLightmap>>,
) {
    let down = keys.just_pressed(KeyCode::Semicolon);
    let up = keys.just_pressed(KeyCode::Quote);
    if down == up {
        return;
    }
    let Some(ref mut vlm_res) = vlm else {
        return;
    };
    let next = if up {
        (config.intensity + 0.1).min(5.0)
    } else {
        (config.intensity - 0.1).max(0.0)
    };
    config.intensity = (next * 20.0).round() / 20.0;
    vlm_res.intensity = config.intensity;
    status.intensity = config.intensity;
    info!("Virtual Lightmap 强度调整为: {:.2}x", config.intensity);
}

pub(crate) fn classify_vlm_quality_label(dir_gi_dist: f32, dual_dist: f32) -> String {
    if dir_gi_dist <= 0.01 && dual_dist <= 0.01 {
        "Fast".to_string()
    } else if dir_gi_dist <= 12.0 && dual_dist <= 8.0 {
        "Bal".to_string()
    } else {
        "High".to_string()
    }
}

fn cycle_vlm_quality(
    keys: Res<ButtonInput<KeyCode>>,
    mut config: ResMut<VlmConfig>,
    mut status: ResMut<VlmStatus>,
    mut vlm: Option<ResMut<VirtualLightmap>>,
    mut governor: Option<ResMut<crate::scalability::ScalabilityGovernor>>,
) {
    if !keys.just_pressed(KeyCode::KeyG) {
        return;
    }
    let Some(ref mut vlm_res) = vlm else {
        return;
    };

    let cur_dir = vlm_res.dir_gi_max_distance;
    let cur_dual = vlm_res.dual_axis_max_distance;
    let (next_dir, next_dual, next_blend, label) = if cur_dir <= 0.01 && cur_dual <= 0.01 {
        (10.0, 6.0, 0.86, "Bal")
    } else if cur_dir <= 12.0 && cur_dual <= 8.0 {
        (18.0, 12.0, 0.80, "High")
    } else {
        (0.0, 0.0, 0.90, "Fast")
    };

    let applied_dir = if vlm_res.has_directional_gradient {
        next_dir
    } else {
        0.0
    };
    config.dir_gi_max_distance = applied_dir;
    config.dual_axis_max_distance = next_dual;
    config.level_blend_start = next_blend;
    vlm_res.dir_gi_max_distance = applied_dir;
    vlm_res.dual_axis_max_distance = next_dual;
    vlm_res.level_blend_start = next_blend;

    status.dir_gi_max_distance = applied_dir;
    status.dual_axis_max_distance = next_dual;
    status.vlm_quality_label = label.to_string();

    if let Some(ref mut gov) = governor {
        gov.manual_vlm_override = true;
        gov.base_dir_gi_dist = applied_dir;
        gov.base_dual_axis_dist = next_dual;
    }

    info!(
        "VLM 采样质量切换为 {label}: DirGI<={:.0}m, DualAxis<={:.0}m, BlendStart={:.2}",
        applied_dir, next_dual, next_blend
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16_bits_simple(val: f32) -> u16 {
        let b = val.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (b >> 13) & 0x03FF;
        if val == 0.0 {
            sign
        } else if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    fn unpack_rgb9e5(packed: u32) -> [f32; 3] {
        let exp = ((packed >> 27) & 0x1F) as i32;
        let scale = 2.0f32.powi(exp - 15 - 9);
        [
            ((packed & 0x1FF) as f32) * scale,
            (((packed >> 9) & 0x1FF) as f32) * scale,
            (((packed >> 18) & 0x1FF) as f32) * scale,
        ]
    }

    #[test]
    fn test_f16_and_rgb9e5_roundtrip() {
        for &v in &[0.0f32, 0.5, 1.0, 4.25] {
            let f16b = f32_to_f16_bits_simple(v);
            assert!((f16_bits_to_f32(f16b) - v).abs() < 1e-3);
        }
        let p = pack_rgb9e5(0.25, 1.5, 4.0);
        let u = unpack_rgb9e5(p);
        assert!((u[0] - 0.25).abs() < 0.02);
        assert!((u[1] - 1.5).abs() < 0.02);
        assert!((u[2] - 4.0).abs() < 0.02);
        assert_eq!(pack_rgb9e5(-1.0, f32::NAN, 0.0), 0);
    }

    #[test]
    fn test_repack_gi_6x6_downsample_preserves_borders() {
        let mut src = vec![0u8; 10 * 10 * 8];
        for y in 0..10usize {
            for x in 0..10usize {
                let off = (y * 10 + x) * 8;
                let val = if x == 0 || y == 0 || x == 9 || y == 9 { 2.0f32 } else { 0.5f32 };
                let bits = f32_to_f16_bits_simple(val).to_le_bytes();
                src[off..off + 2].copy_from_slice(&bits);
                src[off + 2..off + 4].copy_from_slice(&bits);
                src[off + 4..off + 6].copy_from_slice(&bits);
            }
        }
        let mut dst = Vec::new();
        let mut layers = 0u32;
        write_gi_tiles_rgb9e5(&mut dst, &mut layers, 0, 0, &src, 10, 10, 1, 1, true);
        assert_eq!(layers, 1);

        let read_px = |x: u32, y: u32| -> f32 {
            let off = ((y * VLM_ARRAY_ATLAS_SIZE + x) * 4) as usize;
            let p = u32::from_le_bytes(dst[off..off + 4].try_into().unwrap());
            unpack_rgb9e5(p)[0]
        };
        assert!((read_px(0, 0) - 2.0).abs() < 0.02);
        assert!((read_px(5, 5) - 2.0).abs() < 0.02);
        assert!((read_px(1, 1) - 0.5).abs() < 0.02);
        assert!((read_px(4, 4) - 0.5).abs() < 0.02);
    }

    #[test]
    fn test_shared_6x6_shadow_and_gi_compaction() {
        let mut gi_dst = Vec::new();
        let mut gi_layers = 1u32;
        let layer_px = (VLM_ARRAY_ATLAS_SIZE as usize) * (VLM_ARRAY_ATLAS_SIZE as usize);
        gi_dst.resize(layer_px * 4, 0);

        let mut src_gi = vec![0u8; 10 * 10 * 8];
        let mut src_shd = vec![200u8; 10 * 10];
        for y in 0..10usize {
            for x in 0..10usize {
                let off = (y * 10 + x) * 8;
                let bits = f32_to_f16_bits_simple(1.25f32).to_le_bytes();
                src_gi[off..off + 2].copy_from_slice(&bits);
                src_gi[off + 2..off + 4].copy_from_slice(&bits);
                src_gi[off + 4..off + 6].copy_from_slice(&bits);
                if x >= 1 && x <= 8 && y >= 1 && y <= 8 {
                    src_shd[y * 10 + x] = 40;
                }
            }
        }
        write_gi_tiles_rgb9e5(&mut gi_dst, &mut gi_layers, 1, 0, &src_gi, 10, 10, 1, 1, true);
        write_gi_tiles_rgb9e5(&mut gi_dst, &mut gi_layers, 1, 1, &src_gi, 10, 10, 1, 1, true);
        assert_eq!(gi_layers, 2);

        let mut shd_dst = Vec::new();
        let mut shd_layers = 0u32;
        write_shadow_tiles_r8(&mut shd_dst, &mut shd_layers, 0, 0, &src_shd, 10, 10, 1, 1, 1, true);
        write_shadow_tiles_r8(&mut shd_dst, &mut shd_layers, 0, 1, &src_shd, 10, 10, 1, 1, 1, true);
        assert_eq!(shd_layers, 1);

        // Tile #1 lives at col=1 (x=6..12) on layer 0
        assert_eq!(shd_dst[6], 200);
        assert_eq!(shd_dst[(VLM_ARRAY_ATLAS_SIZE as usize) + 7], 40);
    }

    #[test]
    fn test_pack_gi_table_sun_vis_preserves_id_and_shadow() {
        let mut src = vec![0u8; 20 * 10 * 8];
        // Tile 0 (cols 0..10): full shadow (alpha = 0.0)
        // Tile 1 (cols 10..20): full sun (alpha = 1.0)
        for y in 0..10usize {
            for x in 0..20usize {
                let off = (y * 20 + x) * 8;
                let a = if x >= 10 { 1.0f32 } else { 0.0f32 };
                let bits = f32_to_f16_bits_simple(a).to_le_bytes();
                src[off + 6..off + 8].copy_from_slice(&bits);
            }
        }
        let vis = compute_gi_tile_sun_vis_u8(&src, 20, 10, 2, 2);
        assert_eq!(vis, vec![0u8, 255u8]);

        let mut table = vec![[1234u32, 0u32], [5678u32, 1u32], [0u32, u32::MAX]];
        pack_gi_table_sun_vis(&mut table, &vis);
        assert_eq!(table[0][1] & 0x00FF_FFFF, 0);
        assert_eq!(table[0][1] >> 24, 0);
        assert_ne!(table[0][1], u32::MAX);
        assert_eq!(table[1][1] & 0x00FF_FFFF, 1);
        assert_eq!(table[1][1] >> 24, 255);
        assert_ne!(table[1][1], u32::MAX);
        assert_eq!(table[2][1], u32::MAX);
    }

    #[test]
    fn test_quad_sun_vis_separates_shadow_and_sun_halves() {
        let mut src = vec![0u8; 10 * 10 * 8];
        for y in 1..9usize {
            for x in 1..9usize {
                let off = (y * 10 + x) * 8;
                // Left half (lx 1..5) in shadow (0.0), right half (lx 5..9) in sun (1.0)
                let a = if x >= 5 { 1.0f32 } else { 0.0f32 };
                let bits = f32_to_f16_bits_simple(a).to_le_bytes();
                src[off + 6..off + 8].copy_from_slice(&bits);
            }
        }
        let vis = compute_gi_tile_sun_vis_u8(&src, 10, 10, 1, 1);
        // q00=0, q10=3 (bits 2..4), q01=0, q11=3 (bits 6..8) => 0b11_00_11_00 = 0xCC
        assert_eq!(vis, vec![0xCCu8]);
    }

    #[test]
    fn test_repack_gi_inplace_rgb9e5_preserves_layout_and_rgb() {
        let mut src = vec![0u8; 2 * 2 * 8];
        let colors = [[0.25f32, 0.5, 1.0], [2.0, 1.5, 0.5], [0.0, 0.0, 0.0], [4.0, 3.0, 2.0]];
        for (i, c) in colors.iter().enumerate() {
            let off = i * 8;
            src[off..off + 2].copy_from_slice(&f32_to_f16_bits_simple(c[0]).to_le_bytes());
            src[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits_simple(c[1]).to_le_bytes());
            src[off + 4..off + 6].copy_from_slice(&f32_to_f16_bits_simple(c[2]).to_le_bytes());
            src[off + 6..off + 8].copy_from_slice(&f32_to_f16_bits_simple(1.0).to_le_bytes());
        }
        let packed = repack_gi_atlas_inplace_rgb9e5(&src, 2, 2);
        assert_eq!(packed.len(), 2 * 2 * 4);
        for (i, expected) in colors.iter().enumerate() {
            let u = unpack_rgb9e5(u32::from_le_bytes(packed[i * 4..i * 4 + 4].try_into().unwrap()));
            assert!((u[0] - expected[0]).abs() < 0.03);
            assert!((u[1] - expected[1]).abs() < 0.03);
            assert!((u[2] - expected[2]).abs() < 0.03);
        }
    }

    #[test]
    fn test_vlm_window_quadrant_lookahead_preloads_east_garden() {
        // 相机位于 zone_0_0 (center_x = 16.0) 西侧 x = 10.0、此前窗口朝西 (0, 0)，
        // 但玩家朝东看 (+X 12m look-ahead => look_x = 22.0 >= 16.0 + 5.5)，应提前切到东象限 qx = 1 预加载花园光照区。
        let cam_x = 10.0f32;
        let pcx = 16.0f32;
        let pcz = 0.0f32;
        let (qx_east, _) = select_vlm_window_quadrant(cam_x + 12.0, 0.0, pcx, pcz, Some((0, 0)));
        assert_eq!(qx_east, 1, "east look-ahead should preload east garden VLM zones");

        // 朝西看向王座厅 (-X 10m => look_x = 0.0) 时继续保留西侧王座厅象限
        let (qx_west, _) = select_vlm_window_quadrant(cam_x - 10.0, 0.0, pcx, pcz, Some((0, 0)));
        assert_eq!(qx_west, 0, "west look-ahead should keep ThroneRoom VLM zones");
    }

    #[test]
    fn test_vlm_window_rebuild_throttled_under_cooldown_and_distance() {
        let p0 = Vec2::new(10.0, 0.0);
        // 同一 Zone 内仅间隔 2s、位移 3m 时，禁止频繁重建
        assert!(should_throttle_vlm_window_rebuild(
            12.0,
            Some(10.0),
            Vec2::new(13.0, 0.0),
            Some(p0),
            Some(7),
            7,
        ));
        // 超过 6s 后放行
        assert!(!should_throttle_vlm_window_rebuild(
            17.0,
            Some(10.0),
            Vec2::new(13.0, 0.0),
            Some(p0),
            Some(7),
            7,
        ));
        // 移动超过 10m 或切换到新主 Zone 时立即放行
        assert!(!should_throttle_vlm_window_rebuild(
            11.0,
            Some(10.0),
            Vec2::new(22.0, 0.0),
            Some(p0),
            Some(7),
            7,
        ));
        assert!(!should_throttle_vlm_window_rebuild(
            11.0,
            Some(10.0),
            Vec2::new(11.0, 0.0),
            Some(p0),
            Some(7),
            8,
        ));
    }
}
