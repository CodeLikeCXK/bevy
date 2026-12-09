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
use std::sync::{Arc, Mutex};

use bevy::{
    asset::{io::Reader, AssetLoader, LoadContext, RenderAssetUsages},
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    light::{IrradianceVolume, LightProbe},
    pbr::VirtualLightmap,
    prelude::*,
    render::render_resource::{
        Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
};
use lz4_flex::frame::FrameDecoder;
use thiserror::Error;

use crate::irradiance::IrradianceConfig;

const VLM_FILE_MAGIC: &[u8; 8] = b"BVVLM001";
const VLM_V1_HEADER_BYTES: usize = 48;
const VLM_V2_HEADER_BYTES: usize = 104;
const VLM_FLAG_DIRECTIONAL_GRADIENT: u32 = 1 << 0;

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

        // 显式使用 ClampToEdge + Linear 硬件双线性采样（配合 10x10 物理砖块 1px 邻居边框实现单次无缝采样）
        let mut sampler_desc = ImageSamplerDescriptor::linear();
        sampler_desc.set_address_mode(ImageAddressMode::ClampToEdge);
        sampler_desc.set_filter(ImageFilterMode::Linear);
        sampler_desc.anisotropy_clamp = 1;

        let mut atlas_img = Image::new(
            Extent3d {
                width: atlas_width,
                height: atlas_height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            atlas_bytes,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        atlas_img.sampler = ImageSampler::Descriptor(sampler_desc.clone());

        let mut shadow_img = Image::new(
            Extent3d {
                width: shadow_atlas_width.max(1),
                height: shadow_atlas_height.max(1),
                depth_or_array_layers: shadow_atlas_layers.max(1),
            },
            TextureDimension::D2,
            shadow_atlas_bytes,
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
                width: if has_directional_gradient { atlas_width } else { 1 },
                height: if has_directional_gradient { atlas_height } else { 1 },
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            gradient_atlas_bytes,
            TextureFormat::Rgb10a2Unorm,
            RenderAssetUsages::RENDER_WORLD,
        );
        gradient_img.sampler = ImageSampler::Descriptor(sampler_desc);

        Ok(VirtualLightmapAsset {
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
            tile_table: tile_table_vec.into(),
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

#[derive(Resource, Default)]
struct VlmRuntime {
    handle: Option<Handle<VirtualLightmapAsset>>,
    pending_handle: Option<Handle<VirtualLightmapAsset>>,
    pending_zone_id: Option<String>,
    active_zone_idx: Option<usize>,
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

fn update_zone_lighting(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    config: Res<VlmConfig>,
    irradiance_config: Res<IrradianceConfig>,
    mut runtime: ResMut<VlmRuntime>,
    camera_query: Query<&GlobalTransform, With<Camera3d>>,
) {
    if config.zones.is_empty() || !config.enabled {
        return;
    }

    let cam_pos = camera_query
        .iter()
        .next()
        .map(|tf| tf.translation())
        .unwrap_or(Vec3::ZERO);

    const ZONE_HYSTERESIS_M: f32 = 3.0;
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

    let chosen_idx = target_idx.unwrap_or_else(|| {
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

    if Some(chosen_idx) == runtime.active_zone_idx {
        return;
    }

    let zone = &config.zones[chosen_idx];
    info!("切换光照分区 Zone -> '{}' ({})", zone.id, zone.vlm_asset_path);
    runtime.active_zone_idx = Some(chosen_idx);
    runtime.pending_handle = Some(asset_server.load(&zone.vlm_asset_path));
    runtime.pending_zone_id = Some(zone.id.clone());
    runtime.upload_stage = VlmUploadStage::Idle;
    runtime.applied = false;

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
            let d = if i == chosen_idx {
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

fn activate_vlm_when_ready(
    mut commands: Commands,
    config: Res<VlmConfig>,
    mut runtime: ResMut<VlmRuntime>,
    mut status: ResMut<VlmStatus>,
    vlm_assets: Res<Assets<VirtualLightmapAsset>>,
    mut images: ResMut<Assets<Image>>,
) {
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
                wait_frames: 4,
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
            let gradient_atlas_handle = {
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
                wait_frames: if asset.has_directional_gradient { 4 } else { 0 },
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
                has_directional_gradient: asset.has_directional_gradient,
                level_angle: 0.5,
                revision: runtime.revision,
                near_rt_shadow_fade: config.near_rt_shadow_fade,
            };

            info!(
                "Virtual Lightmap 就绪: GI {} 砖块 (表长={}, Atlas {}x{}, Level0={:.1}cm, levels={}{}) | Shadow {} 砖块 ({}x{}x{}L, Level0={:.1}cm)",
                asset.used_tile_count,
                asset.table_capacity,
                asset.atlas_width,
                asset.atlas_height,
                asset.texel_size_min * 100.0,
                asset.level_count,
                if asset.has_directional_gradient { ", DirGI" } else { "" },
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
            status.has_directional_gradient = asset.has_directional_gradient;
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
