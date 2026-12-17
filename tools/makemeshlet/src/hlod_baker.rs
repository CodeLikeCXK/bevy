//! 双轨区块合并 HLOD（自动网格 + 手动逻辑分组 / 手工代理）离线烘焙模块
//!
//! 职责：
//! 1. 支持两种输入源：
//!    - `--hlod-only -i <existing.meshlet_scene.json> -o <out_dir>`（分钟级零重烘：直接从已有 `.meshlet_mesh` 解包 LOD0 几何与 KTX2 贴图）；
//!    - `--scene --hlod-auto` / `--hlod-only -i <scene.glb>`（由 `scene.rs` 收集静态结构与 `HLOD_PROXY` 手工代理）。
//! 2. 按 `Landmark + Architecture` 层级抽取建筑外壳，严格保证每个 `SceneChunk` 仅归属唯一一个 HLOD 集群（零重叠、零自踢）。
//! 3. 按材质金属性拆入 `matte` / `metal` 双共享桶，结合 `BaseColor` 贴图采样烘焙 sRGB 顶点色与焊接简化，导出轻量 `.mesh3d_lod` v2。

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use bevy_image::{ktx2_buffer_to_image, CompressedImageFormats};
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use bevy_pbr::experimental::meshlet::MeshletMesh;
use bevy_tasks::{AsyncComputeTaskPool, ParallelSlice, TaskPool};
use image::{imageops::FilterType, GenericImageView, RgbaImage};
use meshopt::{
    simplify, simplify_sloppy, simplify_with_attributes_and_locks, SimplifyOptions,
    VertexDataAdapter,
};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::lod_mesh::{save_mesh3d_lod_asset, Mesh3dLodAsset};
use crate::scene::{
    compute_local_aabb, sanitize_filename, transform_local_aabb, MeshletSceneManifest,
    SceneMaterial, SceneMeshletInstance, SceneUvTransform,
};
use crate::texture_export::strip_ktx2_high_mips_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HlodSimplifyMode {
    Simplify,
    Remesh,
    Auto,
}

impl Default for HlodSimplifyMode {
    fn default() -> Self {
        Self::Auto
    }
}

impl HlodSimplifyMode {
    pub fn from_cli_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "simplify" | "topo" => Self::Simplify,
            "remesh" | "voxel" | "surface_nets" => Self::Remesh,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Simplify => "simplify",
            Self::Remesh => "remesh",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HlodBakeConfig {
    pub enabled: bool,
    pub hlod_only: bool,
    pub cell_size: f32,
    pub switch_distance: f32,
    pub target_tris: usize,
    pub tiers: Vec<String>,
    pub groups_json: Option<PathBuf>,
    pub mode: HlodSimplifyMode,
    pub voxel_size: f32,
    pub atlas_size: u32,
    /// 单资产预减面参考绝对误差（米，默认 0.03）
    pub asset_error: f32,
    /// 单资产预减面面数安全阀倍率（默认 2.0）
    pub asset_cap_scale: f32,
    /// 可选主太阳光方向（指向光源的单位向量），用于为 HLOD 烘焙柔和宏观自阴影
    pub sun_dir_to_light: Option<[f32; 3]>,
}

impl Default for HlodBakeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            hlod_only: false,
            cell_size: 16.0,
            switch_distance: 25.0,
            target_tris: 12000,
            tiers: vec!["Landmark".to_string(), "Architecture".to_string()],
            groups_json: None,
            mode: HlodSimplifyMode::Auto,
            voxel_size: 0.12,
            atlas_size: 512,
            asset_error: 0.03,
            asset_cap_scale: 2.0,
            sun_dir_to_light: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneHlodPart {
    pub mesh: String,
    pub material_id: u32,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneHlodCluster {
    pub id: String,
    pub mode: String,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub switch_distance: f32,
    pub parts: Vec<SceneHlodPart>,
    pub child_chunks: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct HlodManualGroupRule {
    pub id: String,
    #[serde(default)]
    pub chunk_regex: Option<String>,
    #[serde(default)]
    pub name_regex: Option<String>,
    #[serde(default)]
    pub bounds_min: Option<[f32; 3]>,
    #[serde(default)]
    pub bounds_max: Option<[f32; 3]>,
    #[serde(default)]
    pub switch_distance: Option<f32>,
    #[serde(default)]
    pub target_tris: Option<usize>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct HlodGroupsOverrideFile {
    #[serde(default)]
    pub groups: Vec<HlodManualGroupRule>,
    #[serde(default)]
    pub exclude_chunk_regexes: Vec<String>,
    #[serde(default)]
    pub exclude_name_regexes: Vec<String>,
}

struct CompiledHlodRule {
    id: String,
    chunk_re: Option<Regex>,
    name_re: Option<Regex>,
    bounds_min: Option<Vec3>,
    bounds_max: Option<Vec3>,
    switch_distance: Option<f32>,
    target_tris: Option<usize>,
}

struct CompiledHlodOverrides {
    rules: Vec<CompiledHlodRule>,
    exclude_chunk_res: Vec<Regex>,
    exclude_name_res: Vec<Regex>,
}

impl CompiledHlodOverrides {
    fn load(path: Option<&Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let Some(p) = path else {
            return Ok(Self {
                rules: Vec::new(),
                exclude_chunk_res: Vec::new(),
                exclude_name_res: Vec::new(),
            });
        };
        let bytes = std::fs::read(p)?;
        let parsed: HlodGroupsOverrideFile = serde_json::from_slice(&bytes)
            .map_err(|e| format!("解析 --hlod-groups-json 失败 ({}): {e}", p.display()))?;
        let mut rules = Vec::with_capacity(parsed.groups.len());
        for g in parsed.groups {
            rules.push(CompiledHlodRule {
                id: sanitize_filename(&g.id),
                chunk_re: g
                    .chunk_regex
                    .as_deref()
                    .map(Regex::new)
                    .transpose()
                    .map_err(|e| format!("HLOD 规则 '{}' chunk_regex 无效: {e}", g.id))?,
                name_re: g
                    .name_regex
                    .as_deref()
                    .map(Regex::new)
                    .transpose()
                    .map_err(|e| format!("HLOD 规则 '{}' name_regex 无效: {e}", g.id))?,
                bounds_min: g.bounds_min.map(Vec3::from_array),
                bounds_max: g.bounds_max.map(Vec3::from_array),
                switch_distance: g.switch_distance,
                target_tris: g.target_tris,
            });
        }
        let exclude_chunk_res = parsed
            .exclude_chunk_regexes
            .iter()
            .map(|r| Regex::new(r))
            .collect::<Result<Vec<_>, _>>()?;
        let exclude_name_res = parsed
            .exclude_name_regexes
            .iter()
            .map(|r| Regex::new(r))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            rules,
            exclude_chunk_res,
            exclude_name_res,
        })
    }
}

/// HLOD 可共享局部网格数据（多个实例共享同一 Arc，彻底消除 28K+ 实例化场景的深拷贝爆内存）
#[derive(Clone)]
pub struct HlodSharedGeometry {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

/// 由 `scene.rs` 在遍历 glTF 时直接收集的单个 HLOD 几何实例
#[derive(Clone)]
pub struct HlodInputMesh {
    pub chunk_label: String,
    pub tier_short_label: String,
    pub instance_name: String,
    pub hlod_group: Option<String>,
    pub hlod_dist: Option<f32>,
    pub hlod_target_tris: Option<usize>,
    pub material_id: u32,
    pub world: Mat4,
    pub geom: Arc<HlodSharedGeometry>,
    pub world_aabb_min: [f32; 3],
    pub world_aabb_max: [f32; 3],
}

/// 由 Blender `HLOD_PROXY` 节点导出的手工远景代理条目
#[derive(Debug, Clone)]
pub struct ManualHlodProxyInput {
    pub group: String,
    pub mesh: String,
    pub material_id: u32,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub switch_distance: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HlodTierKind {
    Landmark,
    Architecture,
    Prop,
    Small,
    FoliageFar,
    FoliageNear,
}

impl HlodTierKind {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Landmark => "Landmark",
            Self::Architecture => "Arch",
            Self::Prop => "Prop",
            Self::Small => "Small",
            Self::FoliageFar => "FolFar",
            Self::FoliageNear => "FolNear",
        }
    }

    pub fn from_filter_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "landmark" => Some(Self::Landmark),
            "architecture" | "arch" => Some(Self::Architecture),
            "prop" => Some(Self::Prop),
            "small" => Some(Self::Small),
            "folfar" | "foliage_far" => Some(Self::FoliageFar),
            "folnear" | "foliage" | "foliage_near" => Some(Self::FoliageNear),
            _ => None,
        }
    }
}

fn has_foliage_keyword(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const KEYWORDS: &[&str] = &[
        "leaf", "leaves", "foliage", "ivy", "tree", "bush", "plant", "fern", "grass", "flower",
        "vine", "branch", "hedge", "shrub", "cypress", "canopy", "weed", "moss", "clover", "petal",
    ];
    KEYWORDS.iter().any(|kw| lower.contains(kw))
}

#[inline]
pub(crate) fn is_hlod_ignored_placeholder(name: &str, mesh_path: &str, mat_name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let m = mesh_path.to_ascii_lowercase();
    let mt = mat_name.to_ascii_lowercase();
    if n.contains("lightblocker") || m.contains("lightblocker") || mt.contains("lightblocker") {
        return true;
    }
    n == "placeholder"
        || n.starts_with("placeholder_")
        || n.contains("_placeholder")
        || m.contains("placeholder_")
}

/// 识别材质真实金属性，规避 glTF 2.0 `metallicFactor = 1.0 + mr_tex(B=0)` 导致的石材黑灰/锡纸化误判
#[inline]
pub fn is_true_metallic_material(mat: &SceneMaterial, sampled_metallic: Option<f32>) -> bool {
    if let Some(m) = sampled_metallic {
        return m >= 0.45;
    }
    if mat.metallic_roughness_texture.is_none() {
        return mat.metallic >= 0.45;
    }
    let low = mat.name.to_ascii_lowercase();
    const NON_METAL_HINTS: &[&str] = &[
        "stone", "marble", "limestone", "brick", "wall", "floor", "cobble", "plaster", "stucco",
        "wood", "timber", "bark", "foliage", "leaf", "leaves", "grass", "moss", "dirt", "soil",
        "cloth", "fabric", "curtain", "drape", "awning", "tarp", "roof_tile",
    ];
    if NON_METAL_HINTS.iter().any(|k| low.contains(k))
        && !["gold", "brass", "bronze", "gilt", "copper"]
            .iter()
            .any(|k| low.contains(k))
    {
        return false;
    }
    const METAL_HINTS: &[&str] = &[
        "gold", "brass", "bronze", "copper", "iron", "steel", "metal", "chrome", "silver",
        "gilt", "armor", "armour", "blade", "chain", "bell", "lantern", "chandeliers",
    ];
    METAL_HINTS.iter().any(|k| low.contains(k))
}

fn has_foliage_material_keyword(material_name: &str) -> bool {
    let low = material_name.to_ascii_lowercase();
    const KEYWORDS: &[&str] = &[
        "leaf", "leaves", "foliage", "ivy", "bush", "fern", "grass", "flower", "vine", "branch",
        "hedge", "shrub", "cypress", "canopy", "weed", "moss", "clover", "petal", "dypsis",
        "stem",
    ];
    KEYWORDS.iter().any(|kw| low.contains(kw))
}

fn has_clutter_keyword(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    const KEYWORDS: &[&str] = &[
        "lamp", "lantern", "chair", "table", "vase", "pot", "bowl", "firewood", "bundle", "book",
        "candle", "bench", "urn", "jar", "bottle",
    ];
    KEYWORDS.iter().any(|kw| low.contains(kw))
}

fn is_arch_canopy_exact(name: &str, material_name: &str) -> bool {
    let n_low = name.to_ascii_lowercase();
    let m_low = material_name.to_ascii_lowercase();
    const KEYWORDS: &[&str] = &[
        "awning", "tarp", "roof", "tent", "sail", "banner", "curtain", "dome", "vault", "arch",
        "wall", "kite_frame", "placeholder", "floor", "ceiling", "celling", "column", "pillar",
        "part0_", "cylinder", "stairs", "stair", "plinth", "ornament", "gate", "door", "window",
        "facade", "cornice", "railing", "balustrade", "balcony", "grate", "planter", "platform",
        "soilpatch", "portal", "masonry", "mortar", "stonefloor", "marblefloor", "limestone",
        "stone", "marble", "brick", "plaster", "stucco", "terrace",
    ];
    KEYWORDS
        .iter()
        .any(|kw| n_low.contains(kw) || m_low.contains(kw))
}

/// 与 `action_renderer/src/streaming.rs::classify_stream_tier` 完全对齐的分级推导
pub fn classify_hlod_stream_tier(
    explicit_tag: Option<&str>,
    is_mesh3d: bool,
    is_transparent: bool,
    name: &str,
    mesh_path: &str,
    material_name: &str,
    world_diag: f32,
) -> HlodTierKind {
    if let Some(raw) = explicit_tag {
        match raw.trim().to_ascii_lowercase().as_str() {
            "landmark" => return HlodTierKind::Landmark,
            "architecture" | "arch" => return HlodTierKind::Architecture,
            "prop" => return HlodTierKind::Prop,
            "small" => return HlodTierKind::Small,
            "foliage" | "foliage_near" => {
                return if is_transparent || world_diag < 3.0 {
                    HlodTierKind::FoliageNear
                } else {
                    HlodTierKind::FoliageFar
                };
            }
            "foliage_far" => return HlodTierKind::FoliageFar,
            _ => {}
        }
    }

    let is_fol_mat = has_foliage_material_keyword(material_name);
    let is_canopy_arch = !is_fol_mat && is_arch_canopy_exact(name, material_name);
    let bypass_foliage_suffix =
        !is_mesh3d && !is_transparent && !is_fol_mat && (world_diag >= 10.0 || is_canopy_arch);
    let is_fol = !bypass_foliage_suffix
        && (is_mesh3d
            || is_transparent
            || is_fol_mat
            || mesh_path.contains("_foliage")
            || has_foliage_keyword(name));
    if is_fol {
        return if is_transparent || world_diag < 3.0 {
            HlodTierKind::FoliageNear
        } else {
            HlodTierKind::FoliageFar
        };
    }

    if world_diag >= 10.0 {
        HlodTierKind::Landmark
    } else if world_diag >= 4.0
        || (world_diag >= 1.2 && is_canopy_arch && !has_clutter_keyword(name))
    {
        HlodTierKind::Architecture
    } else if world_diag >= 1.5 {
        HlodTierKind::Prop
    } else {
        HlodTierKind::Small
    }
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn wrap_uv_coord(coord: f32, mode: &str) -> f32 {
    if !coord.is_finite() {
        return 0.0;
    }
    match mode {
        "ClampToEdge" => coord.clamp(0.0, 0.999_99),
        "MirroredRepeat" => {
            let m = coord.rem_euclid(2.0);
            if m >= 1.0 {
                (2.0 - m).clamp(0.0, 0.999_99)
            } else {
                m.clamp(0.0, 0.999_99)
            }
        }
        _ => coord.rem_euclid(1.0),
    }
}

#[inline]
fn apply_uv_transform(uv: [f32; 2], tf: Option<&SceneUvTransform>) -> [f32; 2] {
    let Some(t) = tf else {
        return uv;
    };
    let sx = uv[0] * t.scale[0];
    let sy = uv[1] * t.scale[1];
    let (s, c) = t.rotation.sin_cos();
    [
        sx * c - sy * s + t.offset[0],
        sx * s + sy * c + t.offset[1],
    ]
}

fn to_non_srgb_bcn_format(fmt: wgpu::TextureFormat) -> Option<(wgpu::TextureFormat, u32)> {
    use wgpu::TextureFormat as TF;
    match fmt {
        TF::Bc1RgbaUnorm | TF::Bc1RgbaUnormSrgb => Some((TF::Bc1RgbaUnorm, 8)),
        TF::Bc2RgbaUnorm | TF::Bc2RgbaUnormSrgb => Some((TF::Bc2RgbaUnorm, 16)),
        TF::Bc3RgbaUnorm | TF::Bc3RgbaUnormSrgb => Some((TF::Bc3RgbaUnorm, 16)),
        TF::Bc4RUnorm | TF::Bc4RSnorm => Some((TF::Bc4RUnorm, 8)),
        TF::Bc5RgUnorm | TF::Bc5RgSnorm => Some((TF::Bc5RgUnorm, 16)),
        TF::Bc7RgbaUnorm | TF::Bc7RgbaUnormSrgb => Some((TF::Bc7RgbaUnorm, 16)),
        _ => None,
    }
}

const BCN_THUMB_WGSL: &str = r#"
struct Params {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> out_rgba: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let c = clamp(textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0), vec4<f32>(0.0), vec4<f32>(1.0));
    out_rgba[gid.y * params.width + gid.x] = pack4x8unorm(c);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BcnThumbParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
}

struct PendingBcnThumb {
    rel_path: String,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    block_bytes: u32,
    data: Vec<u8>,
}

fn decode_bcn_thumbnails_on_gpu(
    items: &[PendingBcnThumb],
) -> HashMap<String, RgbaImage> {
    let mut out = HashMap::new();
    if items.is_empty() {
        return out;
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        display: None,
        backend_options: Default::default(),
    });
    let Ok(adapter) = bevy_tasks::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    })) else {
        return out;
    };
    if !adapter
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        return out;
    }
    let Ok((device, queue)) = bevy_tasks::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("hlod_bcn_thumb_decoder"),
        required_features: wgpu::Features::TEXTURE_COMPRESSION_BC,
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    })) else {
        return out;
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("hlod_bcn_thumb_shader"),
        source: wgpu::ShaderSource::Wgsl(BCN_THUMB_WGSL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("hlod_bcn_thumb_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("hlod_bcn_thumb_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("hlod_bcn_thumb_pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let max_pixels = 256 * 256u64;
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hlod_bcn_out"),
        size: max_pixels * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hlod_bcn_read"),
        size: max_pixels * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let param_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hlod_bcn_params"),
        size: std::mem::size_of::<BcnThumbParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let total_bcn = items.len();
    let step = (total_bcn / 8).clamp(16, 128);
    let mut last_log = Instant::now();
    for (idx, item) in items.iter().enumerate() {
        let pixel_count = (item.width as usize) * (item.height as usize);
        if pixel_count == 0 || (pixel_count as u64) > max_pixels {
            continue;
        }
        let bw = item.width.div_ceil(4);
        let bh = item.height.div_ceil(4);
        let mip0_bytes = (bw * bh * item.block_bytes) as usize;
        if item.data.len() < mip0_bytes {
            continue;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hlod_bcn_src"),
            size: wgpu::Extent3d {
                width: item.width,
                height: item.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: item.format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &item.data[..mip0_bytes],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bw * item.block_bytes),
                rows_per_image: Some(bh),
            },
            wgpu::Extent3d {
                width: item.width,
                height: item.height,
                depth_or_array_layers: 1,
            },
        );
        let params = BcnThumbParams {
            width: item.width,
            height: item.height,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&param_buf, 0, bytemuck::bytes_of(&params));

        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let byte_len = (pixel_count * 4) as u64;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(item.width.div_ceil(8), item.height.div_ceil(8), 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, byte_len);
        queue.submit(Some(enc.finish()));

        let slice = read_buf.slice(0..byte_len);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
            continue;
        }
        if !matches!(rx.recv(), Ok(Ok(()))) {
            continue;
        }
        let rgba_bytes = {
            let Ok(mapped) = slice.get_mapped_range() else {
                read_buf.unmap();
                continue;
            };
            mapped.to_vec()
        };
        read_buf.unmap();
        if let Some(img) = RgbaImage::from_raw(item.width, item.height, rgba_bytes) {
            out.insert(item.rel_path.clone(), img);
        }
        let done = idx + 1;
        if done == total_bcn || (done % step == 0 && last_log.elapsed() >= Duration::from_secs(1)) {
            println!(
                "  [HLOD 2/4] GPU BCn 缩略图解码进度: {}/{} ({:.0}%)",
                done,
                total_bcn,
                (done as f64) * 100.0 / (total_bcn.max(1) as f64)
            );
            let _ = std::io::stdout().flush();
            last_log = Instant::now();
        }
    }
    out
}

/// 贴图颜色与金属性缩略图采样器：将 BaseColor 与 4 通道 ORM 贴图降至 `<= 64×64`
pub struct HlodTextureColorSampler {
    thumbs: HashMap<String, RgbaImage>,
    mr_metallic_avg: HashMap<String, f32>,
}

fn avg_image_blue_channel(img: &RgbaImage) -> f32 {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for px in img.pixels() {
        sum += (px.0[2] as f64) / 255.0;
        cnt += 1;
    }
    if cnt == 0 {
        0.0
    } else {
        (sum / cnt as f64) as f32
    }
}

fn decode_textures_rgba_internal(
    out_dir: &Path,
    rel_paths: &[String],
    max_size: u32,
) -> (HashMap<String, RgbaImage>, HashSet<String>, usize) {
    let cap = max_size.max(8);
    let unique: Vec<String> = rel_paths
        .iter()
        .map(|s| s.trim().replace('\\', "/"))
        .filter(|s| !s.is_empty())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    if unique.is_empty() {
        return (HashMap::new(), HashSet::new(), 0);
    }

    enum DecodedThumb {
        Ready(String, RgbaImage, bool),
        Bcn(PendingBcnThumb, bool),
        None,
    }

    let task_pool = AsyncComputeTaskPool::get_or_init(TaskPool::default);
    let decoded: Vec<DecodedThumb> = unique
        .par_splat_map(task_pool, Some(16), |_idx, chunk| {
            let mut res = Vec::with_capacity(chunk.len());
            for rel in chunk {
                let abs = out_dir.join(rel);
                if !abs.is_file() {
                    res.push(DecodedThumb::None);
                    continue;
                }
                let lower = rel.to_ascii_lowercase();
                if lower.ends_with(".ktx2") {
                    let Ok(raw) = std::fs::read(&abs) else {
                        res.push(DecodedThumb::None);
                        continue;
                    };
                    let trimmed = strip_ktx2_high_mips_bytes(&raw, cap)
                        .map(|(b, _)| b)
                        .unwrap_or(raw);
                    let Ok(img) =
                        ktx2_buffer_to_image(&trimmed, CompressedImageFormats::BC, false)
                    else {
                        res.push(DecodedThumb::None);
                        continue;
                    };
                    let desc = &img.texture_descriptor;
                    let w = desc.size.width.max(1);
                    let h = desc.size.height.max(1);
                    let Some(data) = img.data else {
                        res.push(DecodedThumb::None);
                        continue;
                    };
                    if matches!(
                        desc.format,
                        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb
                    ) {
                        let expected = (w as usize) * (h as usize) * 4;
                        if data.len() >= expected
                            && let Some(rgba) = RgbaImage::from_raw(w, h, data[..expected].to_vec())
                        {
                            let small = if w > cap || h > cap {
                                image::imageops::resize(
                                    &rgba,
                                    w.min(cap),
                                    h.min(cap),
                                    FilterType::Triangle,
                                )
                            } else {
                                rgba
                            };
                            res.push(DecodedThumb::Ready(rel.clone(), small, true));
                            continue;
                        }
                    } else if let Some((non_srgb_fmt, block_bytes)) =
                        to_non_srgb_bcn_format(desc.format)
                    {
                        let has_blue = !matches!(
                            non_srgb_fmt,
                            wgpu::TextureFormat::Bc4RUnorm | wgpu::TextureFormat::Bc5RgUnorm
                        );
                        res.push(DecodedThumb::Bcn(
                            PendingBcnThumb {
                                rel_path: rel.clone(),
                                width: w,
                                height: h,
                                format: non_srgb_fmt,
                                block_bytes,
                                data,
                            },
                            has_blue,
                        ));
                        continue;
                    }
                    res.push(DecodedThumb::None);
                } else if let Ok(dyn_img) = image::open(&abs) {
                    let (w, h) = dyn_img.dimensions();
                    let small = if w > cap || h > cap {
                        dyn_img.resize(cap, cap, FilterType::Triangle).to_rgba8()
                    } else {
                        dyn_img.to_rgba8()
                    };
                    res.push(DecodedThumb::Ready(rel.clone(), small, true));
                } else {
                    res.push(DecodedThumb::None);
                }
            }
            res
        })
        .into_iter()
        .flatten()
        .collect();

    let mut out_imgs = HashMap::new();
    let mut blue_keys = HashSet::new();
    let mut pending_bcn = Vec::new();
    let mut bcn_has_blue: HashMap<String, bool> = HashMap::new();
    for item in decoded {
        match item {
            DecodedThumb::Ready(k, img, has_blue) => {
                if has_blue {
                    blue_keys.insert(k.clone());
                }
                out_imgs.insert(k, img);
            }
            DecodedThumb::Bcn(b, has_blue) => {
                bcn_has_blue.insert(b.rel_path.clone(), has_blue);
                pending_bcn.push(b);
            }
            DecodedThumb::None => {}
        }
    }
    let bcn_total = pending_bcn.len();
    if bcn_total > 0 {
        let gpu_decoded = decode_bcn_thumbnails_on_gpu(&pending_bcn);
        for (k, img) in gpu_decoded {
            let (w, h) = img.dimensions();
            let resized = if w > cap || h > cap {
                image::imageops::resize(&img, w.min(cap), h.min(cap), FilterType::Triangle)
            } else {
                img
            };
            if bcn_has_blue.get(&k).copied().unwrap_or(false) {
                blue_keys.insert(k.clone());
            }
            out_imgs.insert(k, resized);
        }
    }
    (out_imgs, blue_keys, bcn_total)
}

/// 批量将磁盘 `.ktx2` / `.png` / `.jpg` 等贴图按最大边长 `max_size` 解码为 RGBA8（供 `--vlm-only` 清单快车道提取 Alpha 遮罩与材质色溢均值）。
pub fn decode_textures_rgba(
    out_dir: &Path,
    rel_paths: &[String],
    max_size: u32,
) -> HashMap<String, RgbaImage> {
    decode_textures_rgba_internal(out_dir, rel_paths, max_size).0
}

impl HlodTextureColorSampler {
    pub fn build_for_materials(out_dir: &Path, materials: &[SceneMaterial]) -> Self {
        let t0 = Instant::now();
        let mut albedo_paths: HashSet<String> = HashSet::new();
        let mut mr_paths: HashSet<String> = HashSet::new();
        for mat in materials {
            if let Some(ref rel) = mat.base_color_texture
                && !rel.trim().is_empty()
            {
                albedo_paths.insert(rel.replace('\\', "/"));
            }
            if let Some(ref rel) = mat.metallic_roughness_texture
                && !rel.trim().is_empty()
            {
                mr_paths.insert(rel.replace('\\', "/"));
            }
        }
        let mut unique_paths: HashSet<String> = albedo_paths.clone();
        unique_paths.extend(mr_paths.iter().cloned());
        if unique_paths.is_empty() {
            return Self {
                thumbs: HashMap::new(),
                mr_metallic_avg: HashMap::new(),
            };
        }

        println!(
            "  [HLOD 2/4] 正在预采样贴图与金属性缩略图 (唯一贴图={}, 其中 MR={})...",
            unique_paths.len(),
            mr_paths.len()
        );
        let _ = std::io::stdout().flush();

        let path_list: Vec<String> = unique_paths.into_iter().collect();
        let (all_imgs, blue_keys, bcn_total) =
            decode_textures_rgba_internal(out_dir, &path_list, 256);

        let mut thumbs = HashMap::new();
        let mut mr_metallic_avg = HashMap::new();
        for (k, img) in all_imgs {
            if blue_keys.contains(&k) && mr_paths.contains(&k) {
                mr_metallic_avg.insert(k.clone(), avg_image_blue_channel(&img));
            }
            if albedo_paths.contains(&k) {
                thumbs.insert(k, img);
            }
        }
        println!(
            "  [HLOD 2/4] 贴图缩略图预采样完成: Albedo {}/{} 张 | 4通道MR {} 张 (GPU BCn={} 张, 耗时 {:.2}s)",
            thumbs.len(),
            albedo_paths.len(),
            mr_metallic_avg.len(),
            bcn_total,
            t0.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
        Self {
            thumbs,
            mr_metallic_avg,
        }
    }

    pub fn is_material_metallic(&self, mat: &SceneMaterial) -> bool {
        let sampled = mat
            .metallic_roughness_texture
            .as_deref()
            .and_then(|p| self.mr_metallic_avg.get(&p.replace('\\', "/")))
            .map(|&b| mat.metallic * b);
        is_true_metallic_material(mat, sampled)
    }

    pub fn sample_linear_rgb(&self, mat: &SceneMaterial, uv: [f32; 2]) -> [f32; 3] {
        let mut lin = [mat.base_color[0], mat.base_color[1], mat.base_color[2]];
        if let Some(ref rel) = mat.base_color_texture
            && let Some(img) = self.thumbs.get(&rel.replace('\\', "/"))
        {
            let xform = apply_uv_transform(uv, mat.uv_transform.as_ref());
            let u = wrap_uv_coord(xform[0], mat.wrap_mode[0].as_str());
            let v = wrap_uv_coord(xform[1], mat.wrap_mode[1].as_str());
            let px = ((u * img.width() as f32).floor() as u32).min(img.width() - 1);
            let py = ((v * img.height() as f32).floor() as u32).min(img.height() - 1);
            let p = img.get_pixel(px, py).0;
            lin[0] *= srgb_u8_to_linear(p[0]);
            lin[1] *= srgb_u8_to_linear(p[1]);
            lin[2] *= srgb_u8_to_linear(p[2]);
        }
        lin
    }

    pub fn sample_srgb_u8(&self, mat: &SceneMaterial, uv: [f32; 2]) -> [u8; 4] {
        let lin = self.sample_linear_rgb(mat, uv);
        [
            linear_to_srgb_u8(lin[0]),
            linear_to_srgb_u8(lin[1]),
            linear_to_srgb_u8(lin[2]),
            255,
        ]
    }
}

#[derive(Default)]
struct HlodBucketGeometry {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[u8; 4]>,
    indices: Vec<u32>,
    tri_mat_ids: Vec<u32>,
}

impl HlodBucketGeometry {
    fn push_mesh(
        &mut self,
        world: &Mat4,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uvs: &[[f32; 2]],
        indices: &[u32],
        mat: &SceneMaterial,
        sampler: &HlodTextureColorSampler,
    ) {
        if positions.is_empty() || indices.len() < 3 {
            return;
        }
        let base_v = self.positions.len() as u32;
        let normal_mat = Mat3::from_mat4(*world).inverse().transpose();
        for i in 0..positions.len() {
            let wp = world.transform_point3(Vec3::from_array(positions[i]));
            let wn = (normal_mat * Vec3::from_array(normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0])))
                .normalize_or(Vec3::Y);
            let uv = uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            let col = sampler.sample_srgb_u8(mat, uv);
            self.positions.push(wp.to_array());
            self.normals.push(wn.to_array());
            self.uvs.push(uv);
            self.colors.push(col);
        }
        let inverted = world.determinant() < 0.0;
        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
                if inverted {
                    self.indices.push(base_v + i0 as u32);
                    self.indices.push(base_v + i2 as u32);
                    self.indices.push(base_v + i1 as u32);
                } else {
                    self.indices.push(base_v + i0 as u32);
                    self.indices.push(base_v + i1 as u32);
                    self.indices.push(base_v + i2 as u32);
                }
                self.tri_mat_ids.push(mat.id);
            }
        }
    }
}

#[derive(Hash, Eq, PartialEq)]
struct WeldKey {
    px: i32,
    py: i32,
    pz: i32,
    nx: i16,
    ny: i16,
    nz: i16,
}

struct WeldedAcc {
    pos_sum: [f64; 3],
    nrm_sum: [f32; 3],
    uv_sum: [f32; 2],
    col_lin_sum: [f32; 3],
    count: u32,
}

#[inline]
fn tri_area(positions: &[[f32; 3]], a: u32, b: u32, c: u32) -> f32 {
    let p0 = Vec3::from_array(positions[a as usize]);
    let p1 = Vec3::from_array(positions[b as usize]);
    let p2 = Vec3::from_array(positions[c as usize]);
    0.5 * (p1 - p0).cross(p2 - p0).length()
}

fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let gp = parent[parent[x as usize] as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

fn uf_union(parent: &mut [u32], a: u32, b: u32) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[rb as usize] = ra;
    }
}

struct HlodComponent {
    tris: Vec<[u32; 3]>,
    area: f32,
    diag: f32,
}

fn collect_connected_components(positions: &[[f32; 3]], indices: &[u32]) -> Vec<HlodComponent> {
    let mut parent: Vec<u32> = (0..positions.len() as u32).collect();
    for tri in indices.chunks_exact(3) {
        uf_union(&mut parent, tri[0], tri[1]);
        uf_union(&mut parent, tri[1], tri[2]);
    }

    struct Accum {
        tris: Vec<[u32; 3]>,
        area: f32,
        bmin: Vec3,
        bmax: Vec3,
    }
    let mut map: HashMap<u32, Accum> = HashMap::new();
    for tri in indices.chunks_exact(3) {
        let root = uf_find(&mut parent, tri[0]);
        let a = tri_area(positions, tri[0], tri[1], tri[2]);
        let p0 = Vec3::from_array(positions[tri[0] as usize]);
        let p1 = Vec3::from_array(positions[tri[1] as usize]);
        let p2 = Vec3::from_array(positions[tri[2] as usize]);
        let acc = map.entry(root).or_insert_with(|| Accum {
            tris: Vec::new(),
            area: 0.0,
            bmin: Vec3::splat(f32::INFINITY),
            bmax: Vec3::splat(f32::NEG_INFINITY),
        });
        acc.tris.push([tri[0], tri[1], tri[2]]);
        acc.area += a;
        acc.bmin = acc.bmin.min(p0).min(p1).min(p2);
        acc.bmax = acc.bmax.max(p0).max(p1).max(p2);
    }

    let mut comps: Vec<HlodComponent> = map
        .into_values()
        .map(|acc| HlodComponent {
            tris: acc.tris,
            area: acc.area,
            diag: (acc.bmax - acc.bmin).length(),
        })
        .collect();
    comps.sort_by(|a, b| b.area.total_cmp(&a.area));
    comps
}

fn prune_tiny_components(
    positions: &[[f32; 3]],
    indices: &[u32],
    min_diag: f32,
    min_area: f32,
    min_keep_area_ratio: f32,
) -> Vec<u32> {
    let comps = collect_connected_components(positions, indices);
    if comps.len() <= 1 {
        return indices.to_vec();
    }
    let total_area: f32 = comps.iter().map(|c| c.area).sum();
    if total_area <= 1e-6 {
        return indices.to_vec();
    }
    let min_keep_area = total_area * min_keep_area_ratio;
    let mut keep = vec![true; comps.len()];
    let mut kept_area = total_area;
    let mut kept_count = comps.len();

    for i in (0..comps.len()).rev() {
        if kept_count <= 1 {
            break;
        }
        let c = &comps[i];
        if c.diag < min_diag && c.area < min_area && (kept_area - c.area) >= min_keep_area {
            keep[i] = false;
            kept_area -= c.area;
            kept_count -= 1;
        }
    }

    let mut out = Vec::with_capacity(indices.len());
    for (k, c) in keep.into_iter().zip(comps.into_iter()) {
        if k {
            for t in c.tris {
                out.extend_from_slice(&t);
            }
        }
    }
    if out.len() < 3 {
        indices.to_vec()
    } else {
        out
    }
}

fn build_local_component_mesh(
    positions: &[[f32; 3]],
    tris: &[[u32; 3]],
    remap: &mut [u32],
) -> (Vec<[f32; 3]>, Vec<u32>, Vec<u32>) {
    let mut local_pos: Vec<[f32; 3]> = Vec::new();
    let mut local_to_global: Vec<u32> = Vec::new();
    let mut local_idx: Vec<u32> = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        for &gv in t {
            let gi = gv as usize;
            let lv = if remap[gi] != u32::MAX {
                remap[gi]
            } else {
                let id = local_pos.len() as u32;
                remap[gi] = id;
                local_pos.push(positions[gi]);
                local_to_global.push(gv);
                id
            };
            local_idx.push(lv);
        }
    }
    for &gv in &local_to_global {
        remap[gv as usize] = u32::MAX;
    }
    (local_pos, local_to_global, local_idx)
}

fn push_mapped_triangles(
    local_idx: &[u32],
    local_to_global: &[u32],
    out: &mut Vec<u32>,
) {
    for tri in local_idx.chunks_exact(3) {
        let a = local_to_global[tri[0] as usize];
        let b = local_to_global[tri[1] as usize];
        let c_idx = local_to_global[tri[2] as usize];
        if a != b && b != c_idx && c_idx != a {
            out.extend_from_slice(&[a, b, c_idx]);
        }
    }
}

fn compute_max_vertex_edge_lengths(positions: &[[f32; 3]], indices: &[u32]) -> Vec<f32> {
    let mut max_edge = vec![0.0f32; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a < positions.len() && b < positions.len() && c < positions.len() {
            let pa = Vec3::from_array(positions[a]);
            let pb = Vec3::from_array(positions[b]);
            let pc = Vec3::from_array(positions[c]);
            let e_ab = pa.distance(pb);
            let e_bc = pb.distance(pc);
            let e_ca = pc.distance(pa);
            let e_a = e_ab.max(e_ca);
            let e_b = e_ab.max(e_bc);
            let e_c = e_bc.max(e_ca);
            if e_a > max_edge[a] {
                max_edge[a] = e_a;
            }
            if e_b > max_edge[b] {
                max_edge[b] = e_b;
            }
            if e_c > max_edge[c] {
                max_edge[c] = e_c;
            }
        }
    }
    max_edge
}

fn filter_bridging_triangles(
    positions: &[[f32; 3]],
    orig_indices: &[u32],
    max_vert_edge: &[f32],
    indices: Vec<u32>,
) -> Vec<u32> {
    // 使用简化前网格在 1.0m 稀疏网格中的实际占用集，避免将简化后的合法大块墙/穹顶平面误判为跨洞巨三角
    let mut occ_cells: HashSet<[i32; 3]> = HashSet::with_capacity((orig_indices.len() / 6).max(64));
    let mut mark_pt = |p: Vec3| {
        occ_cells.insert([
            p.x.floor() as i32,
            p.y.floor() as i32,
            p.z.floor() as i32,
        ]);
    };
    for tri in orig_indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a < positions.len() && b < positions.len() && c < positions.len() {
            let pa = Vec3::from_array(positions[a]);
            let pb = Vec3::from_array(positions[b]);
            let pc = Vec3::from_array(positions[c]);
            mark_pt(pa);
            mark_pt(pb);
            mark_pt(pc);
            mark_pt((pa + pb + pc) * (1.0 / 3.0));
            if pa.distance_squared(pb) > 1.0 {
                mark_pt((pa + pb) * 0.5);
            }
            if pb.distance_squared(pc) > 1.0 {
                mark_pt((pb + pc) * 0.5);
            }
            if pc.distance_squared(pa) > 1.0 {
                mark_pt((pc + pa) * 0.5);
            }
        }
    }

    let is_near_original_surface = |p: Vec3| -> bool {
        let cx = p.x.floor() as i32;
        let cy = p.y.floor() as i32;
        let cz = p.z.floor() as i32;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if occ_cells.contains(&[cx + dx, cy + dy, cz + dz]) {
                        return true;
                    }
                }
            }
        }
        false
    };

    let filter_with = |mult: f32, floor_edge: f32| -> Vec<u32> {
        let mut out = Vec::with_capacity(indices.len());
        for tri in indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a < positions.len() && b < positions.len() && c < positions.len() {
                let pa = Vec3::from_array(positions[a]);
                let pb = Vec3::from_array(positions[b]);
                let pc = Vec3::from_array(positions[c]);
                let e_ab = pa.distance(pb);
                let e_bc = pb.distance(pc);
                let e_ca = pc.distance(pa);
                let (e_max, long_mid) = if e_ab >= e_bc && e_ab >= e_ca {
                    (e_ab, (pa + pb) * 0.5)
                } else if e_bc >= e_ca {
                    (e_bc, (pb + pc) * 0.5)
                } else {
                    (e_ca, (pc + pa) * 0.5)
                };
                let orig_max = max_vert_edge
                    .get(a)
                    .copied()
                    .unwrap_or(0.0)
                    .max(max_vert_edge.get(b).copied().unwrap_or(0.0))
                    .max(max_vert_edge.get(c).copied().unwrap_or(0.0));
                let allowed = (orig_max * mult).max(floor_edge);
                if e_max <= allowed {
                    out.extend_from_slice(tri);
                } else {
                    let centroid = (pa + pb + pc) * (1.0 / 3.0);
                    if is_near_original_surface(centroid) && is_near_original_surface(long_mid) {
                        out.extend_from_slice(tri);
                    }
                }
            }
        }
        out
    };

    let out = filter_with(3.5, 6.0);
    if out.len() * 2 >= indices.len() && out.len() >= 3 {
        return out;
    }
    let loose = filter_with(5.0, 8.5);
    if loose.len() >= 3 {
        loose
    } else if out.len() >= 3 {
        out
    } else {
        indices
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SimplifyStats {
    max_abs_err_m: f32,
    hit_hard_cap: bool,
    used_sloppy: bool,
    max_sloppy_rel: f32,
    max_sloppy_err_m: f32,
}

impl SimplifyStats {
    fn merge(&mut self, other: Self) {
        self.max_abs_err_m = self.max_abs_err_m.max(other.max_abs_err_m);
        self.hit_hard_cap |= other.hit_hard_cap;
        self.used_sloppy |= other.used_sloppy;
        self.max_sloppy_rel = self.max_sloppy_rel.max(other.max_sloppy_rel);
        self.max_sloppy_err_m = self.max_sloppy_err_m.max(other.max_sloppy_err_m);
    }
}

fn simplify_local_component_to_cap(
    local_pos: &[[f32; 3]],
    local_idx: &[u32],
    target_tris: usize,
    hard_cap_tris: usize,
) -> (Vec<u32>, bool, f32, f32) {
    let cur_tris = local_idx.len() / 3;
    if cur_tris <= hard_cap_tris || cur_tris < 4 {
        return (local_idx.to_vec(), false, 0.0, 0.0);
    }
    let (lmin, lmax) = compute_local_aabb(local_pos);
    let extents = Vec3::from_array(lmax) - Vec3::from_array(lmin);
    let comp_diag = extents.length().max(1.0);
    let comp_scale = extents.max_element().max(1.0);
    let pos_bytes: &[u8] = bytemuck::cast_slice(local_pos);
    let Ok(va) = VertexDataAdapter::new(pos_bytes, size_of::<[f32; 3]>(), 0) else {
        return (local_idx.to_vec(), false, 0.0, 0.0);
    };
    let mut chosen = local_idx.to_vec();
    let target_idx = target_tris.max(4) * 3;
    let s1 = simplify(
        local_idx,
        &va,
        target_idx,
        0.35,
        SimplifyOptions::LockBorder | SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
        None,
    );
    if s1.len() >= 3 && s1.len() < chosen.len() {
        chosen = s1;
    }
    if chosen.len() / 3 > hard_cap_tris {
        let s2 = simplify(
            local_idx,
            &va,
            target_idx,
            0.75,
            SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
            None,
        );
        if s2.len() >= 3 && s2.len() < chosen.len() {
            chosen = s2;
        }
    }
    let mut used_sloppy = false;
    let mut max_sloppy_rel = 0.0f32;
    let mut max_sloppy_err_m = 0.0f32;
    if chosen.len() / 3 > hard_cap_tris {
        let cap_idx = hard_cap_tris.max(4) * 3;
        let base_err = (0.45 / comp_diag).clamp(0.015, 0.08);
        for &err in &[
            base_err,
            0.05,
            0.10,
            0.18,
            0.30,
            0.50,
            0.80,
            1.0,
        ] {
            if chosen.len() / 3 <= hard_cap_tris {
                break;
            }
            let src = if chosen.len() > cap_idx { &chosen } else { local_idx };
            let mut sloppy_err = 0.0f32;
            let s_sloppy = simplify_sloppy(
                src,
                &va,
                target_idx.min(cap_idx),
                err,
                Some(&mut sloppy_err),
            );
            if s_sloppy.len() >= 3 && s_sloppy.len() < chosen.len() {
                chosen = s_sloppy;
                used_sloppy = true;
                if sloppy_err.is_finite() {
                    max_sloppy_rel = max_sloppy_rel.max(sloppy_err);
                    max_sloppy_err_m = max_sloppy_err_m.max(sloppy_err * comp_scale);
                }
            }
        }
    }
    (chosen, used_sloppy, max_sloppy_rel, max_sloppy_err_m)
}

#[allow(dead_code)]
fn enforce_hlod_hard_cap(
    positions: &[[f32; 3]],
    indices: Vec<u32>,
    hard_cap_tris: usize,
) -> Vec<u32> {
    enforce_hlod_hard_cap_with_stats(positions, indices, hard_cap_tris).0
}

fn enforce_hlod_hard_cap_with_stats(
    positions: &[[f32; 3]],
    indices: Vec<u32>,
    hard_cap_tris: usize,
) -> (Vec<u32>, bool, f32, f32) {
    if indices.len() / 3 <= hard_cap_tris {
        return (indices, false, 0.0, 0.0);
    }
    let comps = collect_connected_components(positions, &indices);
    if comps.is_empty() {
        return (indices, false, 0.0, 0.0);
    }
    let orig_area: f32 = comps.iter().map(|c| c.area).sum();
    let mut keep = vec![true; comps.len()];
    let mut total_tris: usize = comps.iter().map(|c| c.tris.len()).sum();
    let mut kept_area = orig_area;

    // Phase A: drop tiny decorative islands (<0.35m^2) from the tail while preserving >= 96% surface area
    for i in (1..comps.len()).rev() {
        if total_tris <= hard_cap_tris {
            break;
        }
        let c = &comps[i];
        if c.area < 0.35 && (kept_area - c.area) >= orig_area * 0.96 {
            keep[i] = false;
            kept_area -= c.area;
            total_tris = total_tris.saturating_sub(c.tris.len());
        }
    }

    if total_tris <= hard_cap_tris {
        let mut out_indices = Vec::with_capacity(total_tris * 3);
        for (k, c) in keep.into_iter().zip(comps.into_iter()) {
            if k {
                for t in c.tris {
                    out_indices.extend_from_slice(&t);
                }
            }
        }
        return (out_indices, false, 0.0, 0.0);
    }

    // Phase B: drop only micro decorative islands whose proportional budget < 4 tris while protecting architectural wall slabs
    let mut kept_count = keep.iter().filter(|&&k| k).count();
    for i in (1..comps.len()).rev() {
        if kept_count <= 1 {
            break;
        }
        if !keep[i] {
            continue;
        }
        let raw_share =
            (hard_cap_tris as f64) * (comps[i].area as f64 / kept_area.max(1e-6) as f64);
        if comps[i].area < 0.35
            && raw_share < 4.0
            && (kept_area - comps[i].area) >= orig_area * 0.94
        {
            keep[i] = false;
            kept_area -= comps[i].area;
            kept_count -= 1;
        }
    }

    let mut remap = vec![u32::MAX; positions.len()];
    let safe_area = kept_area.max(1e-6);
    let mut out_comps: Vec<(f32, Vec<u32>)> = Vec::new();
    let mut used_sloppy = false;
    let mut max_sloppy_rel = 0.0f32;
    let mut max_sloppy_err_m = 0.0f32;
    for (k, c) in keep.into_iter().zip(comps.into_iter()) {
        if !k {
            continue;
        }
        let comp_budget = ((hard_cap_tris as f64) * (c.area as f64 / safe_area as f64))
            .round()
            .max(6.0) as usize;
        let comp_cap = (comp_budget * 5 / 4).max(comp_budget + 8);
        let mut comp_out = Vec::with_capacity(comp_budget.min(c.tris.len()) * 3);
        if c.tris.len() <= comp_cap {
            for t in c.tris {
                comp_out.extend_from_slice(&t);
            }
            out_comps.push((c.area, comp_out));
            continue;
        }

        let (local_pos, local_to_global, local_idx) =
            build_local_component_mesh(positions, &c.tris, &mut remap);
        let (chosen, c_sloppy, c_rel, c_err_m) =
            simplify_local_component_to_cap(&local_pos, &local_idx, comp_budget, comp_cap);
        used_sloppy |= c_sloppy;
        max_sloppy_rel = max_sloppy_rel.max(c_rel);
        max_sloppy_err_m = max_sloppy_err_m.max(c_err_m);
        push_mapped_triangles(&chosen, &local_to_global, &mut comp_out);
        if comp_out.len() >= 3 {
            out_comps.push((c.area, comp_out));
        }
    }

    // Phase C: 仅淘汰不足主面积 0.5% 且小于 0.35m² 的微小碎片；实体墙板与露台按比例在内部简化，严禁丢面挖洞。
    let mut total_out_tris: usize = out_comps.iter().map(|(_, v)| v.len() / 3).sum();
    while total_out_tris > hard_cap_tris && out_comps.len() > 1 {
        let tail_area = out_comps.last().map(|(a, _)| *a).unwrap_or(0.0);
        if tail_area >= safe_area * 0.005 || tail_area >= 0.35 {
            break;
        }
        if let Some((_, popped)) = out_comps.pop() {
            total_out_tris = total_out_tris.saturating_sub(popped.len() / 3);
        }
    }
    if out_comps.len() > 1 && total_out_tris > hard_cap_tris {
        let rem_area: f64 = out_comps
            .iter()
            .map(|(a, _)| (*a).max(0.0) as f64)
            .sum::<f64>()
            .max(1e-6);
        for (area, comp_idx) in &mut out_comps {
            let cur_tris = comp_idx.len() / 3;
            let share = ((hard_cap_tris as f64) * ((*area).max(0.0) as f64 / rem_area))
                .floor()
                .max(4.0) as usize;
            if cur_tris > share && cur_tris >= 8 {
                let comp_tris: Vec<[u32; 3]> = comp_idx
                    .chunks_exact(3)
                    .map(|t| [t[0], t[1], t[2]])
                    .collect();
                let (local_pos, local_to_global, local_idx) =
                    build_local_component_mesh(positions, &comp_tris, &mut remap);
                let (chosen, c_sloppy, c_rel, c_err_m) =
                    simplify_local_component_to_cap(&local_pos, &local_idx, share, share);
                used_sloppy |= c_sloppy;
                max_sloppy_rel = max_sloppy_rel.max(c_rel);
                max_sloppy_err_m = max_sloppy_err_m.max(c_err_m);
                comp_idx.clear();
                push_mapped_triangles(&chosen, &local_to_global, comp_idx);
            }
        }
        total_out_tris = out_comps.iter().map(|(_, v)| v.len() / 3).sum();
    }
    if out_comps.len() == 1 && total_out_tris > hard_cap_tris {
        let single_tris: Vec<[u32; 3]> = out_comps[0]
            .1
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let (local_pos, local_to_global, local_idx) =
            build_local_component_mesh(positions, &single_tris, &mut remap);
        let (chosen, c_sloppy, c_rel, c_err_m) =
            simplify_local_component_to_cap(&local_pos, &local_idx, hard_cap_tris, hard_cap_tris);
        used_sloppy |= c_sloppy;
        max_sloppy_rel = max_sloppy_rel.max(c_rel);
        max_sloppy_err_m = max_sloppy_err_m.max(c_err_m);
        if chosen.len() >= 3 {
            out_comps[0].1.clear();
            push_mapped_triangles(&chosen, &local_to_global, &mut out_comps[0].1);
        }
        total_out_tris = out_comps[0].1.len() / 3;
    }

    let mut out_indices = Vec::with_capacity(total_out_tris * 3);
    for (_, comp_idx) in out_comps {
        out_indices.extend_from_slice(&comp_idx);
    }
    (out_indices, used_sloppy, max_sloppy_rel, max_sloppy_err_m)
}

struct HlodVoxelOccGrid {
    origin: Vec3,
    voxel: f32,
    nx: usize,
    ny: usize,
    nz: usize,
    occ: Vec<u8>,
    air_val: u8,
}

impl HlodVoxelOccGrid {
    #[inline]
    fn is_solid_world_local(&self, p: Vec3) -> bool {
        let inv = 1.0 / self.voxel;
        let x = ((p.x - self.origin.x) * inv).floor() as isize;
        let y = ((p.y - self.origin.y) * inv).floor() as isize;
        let z = ((p.z - self.origin.z) * inv).floor() as isize;
        if x < 0
            || y < 0
            || z < 0
            || (x as usize) >= self.nx
            || (y as usize) >= self.ny
            || (z as usize) >= self.nz
        {
            return false;
        }
        let idx = ((z as usize) * self.ny + (y as usize)) * self.nx + (x as usize);
        if self.air_val == 2 {
            self.occ[idx] != 2
        } else {
            self.occ[idx] == 1
        }
    }
}

fn build_hlod_voxel_occ_grid_for_ao(
    matte: &HlodBucketGeometry,
    metal: &HlodBucketGeometry,
    cluster_center: Vec3,
    requested_voxel: f32,
) -> Option<HlodVoxelOccGrid> {
    if matte.indices.len() < 3 && metal.indices.len() < 3 {
        return None;
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for p in matte.positions.iter().chain(metal.positions.iter()) {
        let lp = Vec3::from_array(*p) - cluster_center;
        bmin = bmin.min(lp);
        bmax = bmax.max(lp);
    }
    if !bmin.is_finite() || !bmax.is_finite() {
        return None;
    }
    let mut voxel = requested_voxel.clamp(0.15, 0.80);
    let compute_grid = |v: f32| -> (Vec3, usize, usize, usize) {
        let origin = bmin - Vec3::splat(v * 2.0);
        let span = (bmax - bmin).max(Vec3::splat(v)) + Vec3::splat(v * 4.0);
        let nx = (span.x / v).ceil().max(5.0) as usize + 1;
        let ny = (span.y / v).ceil().max(5.0) as usize + 1;
        let nz = (span.z / v).ceil().max(5.0) as usize + 1;
        (origin, nx, ny, nz)
    };
    let (mut origin, mut nx, mut ny, mut nz) = compute_grid(voxel);
    const MAX_AO_VOXELS: usize = 400_000;
    let total = nx.saturating_mul(ny).saturating_mul(nz);
    if total > MAX_AO_VOXELS {
        let scale = ((total as f32) / (MAX_AO_VOXELS as f32)).cbrt();
        voxel = (voxel * scale * 1.03).clamp(voxel, 1.5);
        (origin, nx, ny, nz) = compute_grid(voxel);
    }
    let mut occ = vec![0u8; nx * ny * nz];
    let inv = 1.0 / voxel;
    let mut mark = |p: Vec3| {
        let ix = (((p.x - origin.x) * inv).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let iy = (((p.y - origin.y) * inv).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let iz = (((p.z - origin.z) * inv).floor() as isize).clamp(0, (nz - 1) as isize) as usize;
        occ[(iz * ny + iy) * nx + ix] = 1;
    };
    for geom in [matte, metal] {
        for tri in geom.indices.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a >= geom.positions.len() || b >= geom.positions.len() || c >= geom.positions.len() {
                continue;
            }
            let p0 = Vec3::from_array(geom.positions[a]) - cluster_center;
            let p1 = Vec3::from_array(geom.positions[b]) - cluster_center;
            let p2 = Vec3::from_array(geom.positions[c]) - cluster_center;
            mark(p0);
            mark(p1);
            mark(p2);
            mark((p0 + p1 + p2) * (1.0 / 3.0));
        }
    }
    Some(HlodVoxelOccGrid {
        origin,
        voxel,
        nx,
        ny,
        nz,
        occ,
        air_val: 0,
    })
}

fn sample_voxel_hemisphere_ao(grid: &HlodVoxelOccGrid, local_p: Vec3, nrm: Vec3) -> f32 {
    let n = nrm.normalize_or(Vec3::Y);
    let up = if n.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let tangent = n.cross(up).normalize_or(Vec3::X);
    let bitangent = n.cross(tangent).normalize_or(Vec3::Z);

    // 8 条固定 Fibonacci 半球方向射线（cos_theta 范围 ~0.18..0.94）
    const DIRS: [(f32, f32); 8] = [
        (0.000, 0.9375),
        (2.39996, 0.8125),
        (4.79993, 0.6875),
        (7.19989, 0.5625),
        (9.59985, 0.4375),
        (11.9998, 0.3125),
        (14.3998, 0.2187),
        (16.7997, 0.6250),
    ];

    let step = grid.voxel.max(0.12);
    let start_offset = n * (step * 1.45);
    let max_dist = 1.6f32;
    let max_steps = (max_dist / step).ceil() as usize;
    let mut hits = 0u32;

    for &(phi, z_up) in &DIRS {
        let sin_th = (1.0 - z_up * z_up).max(0.0).sqrt();
        let (s, c) = phi.sin_cos();
        let dir = (tangent * (c * sin_th) + bitangent * (s * sin_th) + n * z_up).normalize_or(n);
        let origin = local_p + start_offset;
        let mut hit = false;
        for st in 1..=max_steps {
            let probe = origin + dir * (st as f32 * step);
            if grid.is_solid_world_local(probe) {
                hit = true;
                break;
            }
        }
        if hit {
            hits += 1;
        }
    }
    let vis = 1.0 - (hits as f32 / 8.0);
    0.62 + 0.38 * vis
}

/// 沿主太阳光方向采样 16m 体素占据遮挡，仅对向阳面施加柔和宏观自阴影（背光面保持 1.0，避免二次压黑环境 IBL）
fn sample_voxel_sun_shadow_factor(
    grid: &HlodVoxelOccGrid,
    local_p: Vec3,
    nrm: Vec3,
    sun_dir: Vec3,
) -> f32 {
    let n_dot_sun = nrm.normalize_or(Vec3::Y).dot(sun_dir);
    if n_dot_sun <= 0.05 {
        return 1.0;
    }
    let step = grid.voxel.max(0.12);
    let origin = local_p + nrm.normalize_or(Vec3::Y) * (step * 1.55) + sun_dir * (step * 0.75);
    let max_steps = (16.0 / step).ceil() as usize;
    for st in 1..=max_steps {
        let probe = origin + sun_dir * (st as f32 * step);
        if grid.is_solid_world_local(probe) {
            return 1.0 - 0.36 * n_dot_sun.clamp(0.0, 1.0);
        }
    }
    1.0
}

fn unwrap_and_bake_hlod_atlas(
    matte_opt: Option<&Mesh3dLodAsset>,
    metal_opt: Option<&Mesh3dLodAsset>,
    raw_matte: &HlodBucketGeometry,
    raw_metal: &HlodBucketGeometry,
    cluster_center: Vec3,
    materials: &[SceneMaterial],
    sampler: &HlodTextureColorSampler,
    ao_grid: Option<&HlodVoxelOccGrid>,
    sun_dir: Option<Vec3>,
    atlas_size: u32,
) -> Option<(Option<Mesh3dLodAsset>, Option<Mesh3dLodAsset>, RgbaImage, RgbaImage)> {
    if atlas_size < 64 || (matte_opt.is_none() && metal_opt.is_none()) {
        return None;
    }

    struct CombinedTri {
        is_metal: bool,
        p: [Vec3; 3],
        n: [Vec3; 3],
        fnrm: Vec3,
        fallback_col: [[u8; 4]; 3],
        axis: u8,
        depth_bin: i32,
    }

    let mut tris: Vec<CombinedTri> = Vec::new();
    let push_asset_tris = |opt: Option<&Mesh3dLodAsset>, is_metal: bool, dst: &mut Vec<CombinedTri>| {
        let Some(asset) = opt else {
            return;
        };
        let Some(idx) = asset.lod_indices.first() else {
            return;
        };
        let cols = asset.colors.as_deref();
        for tri in idx.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= asset.positions.len()
                || i1 >= asset.positions.len()
                || i2 >= asset.positions.len()
            {
                continue;
            }
            let p0 = Vec3::from_array(asset.positions[i0]);
            let p1 = Vec3::from_array(asset.positions[i1]);
            let p2 = Vec3::from_array(asset.positions[i2]);
            let fnrm = (p1 - p0).cross(p2 - p0);
            if fnrm.length_squared() < 1e-10 {
                continue;
            }
            let n_dir = fnrm.normalize_or(Vec3::Y);
            let ax = n_dir.x.abs();
            let ay = n_dir.y.abs();
            let az = n_dir.z.abs();
            let (axis, axis_coord) = if ax >= ay && ax >= az {
                let c = (p0.x + p1.x + p2.x) * (1.0 / 3.0);
                (if n_dir.x >= 0.0 { 0u8 } else { 1u8 }, c)
            } else if ay >= az {
                let c = (p0.y + p1.y + p2.y) * (1.0 / 3.0);
                (if n_dir.y >= 0.0 { 2u8 } else { 3u8 }, c)
            } else {
                let c = (p0.z + p1.z + p2.z) * (1.0 / 3.0);
                (if n_dir.z >= 0.0 { 4u8 } else { 5u8 }, c)
            };
            let depth_bin = (axis_coord / 7.5).floor() as i32;
            dst.push(CombinedTri {
                is_metal,
                p: [p0, p1, p2],
                n: [
                    Vec3::from_array(asset.normals[i0]).normalize_or(n_dir),
                    Vec3::from_array(asset.normals[i1]).normalize_or(n_dir),
                    Vec3::from_array(asset.normals[i2]).normalize_or(n_dir),
                ],
                fnrm,
                fallback_col: [
                    cols.and_then(|v| v.get(i0).copied()).unwrap_or([160, 152, 140, 255]),
                    cols.and_then(|v| v.get(i1).copied()).unwrap_or([160, 152, 140, 255]),
                    cols.and_then(|v| v.get(i2).copied()).unwrap_or([160, 152, 140, 255]),
                ],
                axis,
                depth_bin,
            });
        }
    };
    push_asset_tris(matte_opt, false, &mut tris);
    push_asset_tris(metal_opt, true, &mut tris);
    if tris.is_empty() {
        return None;
    }

    // 1. 按 (axis, depth_bin) + 空间共享顶点连接关系合并为不自交的投影 Chart，并做两轮邻接小碎块吸收合并
    #[inline]
    fn project_axis_uv(p: Vec3, axis: u8) -> [f32; 2] {
        match axis {
            0 | 1 => [p.z, p.y],
            2 | 3 => [p.x, p.z],
            _ => [p.x, p.y],
        }
    }

    let mut parent: Vec<u32> = (0..tris.len() as u32).collect();
    let mut edge_owner: HashMap<([i32; 3], [i32; 3], u8, i32), usize> =
        HashMap::with_capacity(tris.len() * 3);
    let mut all_edge_first: HashMap<([i32; 3], [i32; 3]), usize> =
        HashMap::with_capacity(tris.len() * 2);
    let mut shared_pairs: Vec<(usize, usize)> = Vec::with_capacity(tris.len() * 2);
    let qpt = |v: Vec3| -> [i32; 3] {
        [
            (v.x * 200.0).round() as i32,
            (v.y * 200.0).round() as i32,
            (v.z * 200.0).round() as i32,
        ]
    };
    for (ti, t) in tris.iter().enumerate() {
        let kp = [qpt(t.p[0]), qpt(t.p[1]), qpt(t.p[2])];
        for (e0, e1) in [(kp[0], kp[1]), (kp[1], kp[2]), (kp[2], kp[0])] {
            let edge_key = if e0 <= e1 { (e0, e1) } else { (e1, e0) };
            let full_key = (edge_key.0, edge_key.1, t.axis, t.depth_bin);
            if let Some(&prev_ti) = edge_owner.get(&full_key) {
                uf_union(&mut parent, prev_ti as u32, ti as u32);
            } else {
                edge_owner.insert(full_key, ti);
            }
            if let Some(&first_ti) = all_edge_first.get(&edge_key) {
                shared_pairs.push((first_ti, ti));
            } else {
                all_edge_first.insert(edge_key, ti);
            }
        }
    }

    for _merge_round in 0..2 {
        struct CompStat {
            tri_cnt: usize,
            bmin: Vec3,
            bmax: Vec3,
            n_sum: Vec3,
            area3d: f32,
        }
        let mut comp_stats: HashMap<u32, CompStat> = HashMap::new();
        for (ti, t) in tris.iter().enumerate() {
            let r = uf_find(&mut parent, ti as u32);
            let st = comp_stats.entry(r).or_insert_with(|| CompStat {
                tri_cnt: 0,
                bmin: Vec3::splat(f32::INFINITY),
                bmax: Vec3::splat(f32::NEG_INFINITY),
                n_sum: Vec3::ZERO,
                area3d: 0.0,
            });
            st.tri_cnt += 1;
            st.n_sum += t.fnrm;
            st.area3d += 0.5 * t.fnrm.length();
            for &p in &t.p {
                st.bmin = st.bmin.min(p);
                st.bmax = st.bmax.max(p);
            }
        }
        let comp_proj_area = |r: u32, st: &CompStat| -> (u8, f32) {
            let dn = if st.n_sum.length_squared() > 1e-10 {
                st.n_sum
            } else {
                tris[r as usize].fnrm
            };
            let ax = dn.x.abs();
            let ay = dn.y.abs();
            let az = dn.z.abs();
            let axis = if ax >= ay && ax >= az {
                if dn.x >= 0.0 { 0u8 } else { 1u8 }
            } else if ay >= az {
                if dn.y >= 0.0 { 2u8 } else { 3u8 }
            } else if dn.z >= 0.0 {
                4u8
            } else {
                5u8
            };
            let ext = (st.bmax - st.bmin).max(Vec3::ZERO);
            let proj_a = match axis {
                0 | 1 => ext.z * ext.y,
                2 | 3 => ext.x * ext.z,
                _ => ext.x * ext.y,
            };
            (axis, proj_a)
        };
        let mut best_target: HashMap<u32, ((u8, f32), u32)> = HashMap::new();
        for &(a, b) in &shared_pairs {
            let ra = uf_find(&mut parent, a as u32);
            let rb = uf_find(&mut parent, b as u32);
            if ra == rb {
                continue;
            }
            let (sta, stb) = (&comp_stats[&ra], &comp_stats[&rb]);
            let (ax_a, area_a) = comp_proj_area(ra, sta);
            let (ax_b, area_b) = comp_proj_area(rb, stb);
            let same_ax = ax_a == ax_b;
            let n_dot = sta
                .n_sum
                .normalize_or_zero()
                .dot(stb.n_sum.normalize_or_zero());
            if !same_ax && n_dot < 0.45 {
                continue;
            }
            let a_is_tiny = sta.tri_cnt <= 6 && area_a < 0.8;
            let b_is_tiny = stb.tri_cnt <= 6 && area_b < 0.8;
            if a_is_tiny && (stb.tri_cnt > sta.tri_cnt || stb.area3d > sta.area3d) {
                let score = (if same_ax { 1u8 } else { 0u8 }, stb.area3d);
                best_target
                    .entry(ra)
                    .and_modify(|e| {
                        if score.0 > e.0.0 || (score.0 == e.0.0 && score.1 > e.0.1) {
                            *e = (score, rb);
                        }
                    })
                    .or_insert((score, rb));
            } else if b_is_tiny && (sta.tri_cnt > stb.tri_cnt || sta.area3d > stb.area3d) {
                let score = (if same_ax { 1u8 } else { 0u8 }, sta.area3d);
                best_target
                    .entry(rb)
                    .and_modify(|e| {
                        if score.0 > e.0.0 || (score.0 == e.0.0 && score.1 > e.0.1) {
                            *e = (score, ra);
                        }
                    })
                    .or_insert((score, ra));
            }
        }
        if best_target.is_empty() {
            break;
        }
        for (tiny_r, (_, big_r)) in best_target {
            uf_union(&mut parent, tiny_r, big_r);
        }
    }

    struct Chart {
        tri_indices: Vec<usize>,
        axis: u8,
        umin: f32,
        vmin: f32,
        w_m: f32,
        h_m: f32,
    }
    let mut group_tris: HashMap<u32, (Vec3, Vec<usize>)> = HashMap::new();
    for (ti, t) in tris.iter().enumerate() {
        let root = uf_find(&mut parent, ti as u32);
        let entry = group_tris
            .entry(root)
            .or_insert_with(|| (Vec3::ZERO, Vec::new()));
        entry.0 += t.fnrm;
        entry.1.push(ti);
    }

    let mut charts: Vec<Chart> = group_tris
        .into_values()
        .map(|(n_sum, tri_indices)| {
            let dom_n = if n_sum.length_squared() > 1e-10 {
                n_sum
            } else {
                tris[tri_indices[0]].fnrm
            };
            let ax = dom_n.x.abs();
            let ay = dom_n.y.abs();
            let az = dom_n.z.abs();
            let axis = if ax >= ay && ax >= az {
                if dom_n.x >= 0.0 { 0u8 } else { 1u8 }
            } else if ay >= az {
                if dom_n.y >= 0.0 { 2u8 } else { 3u8 }
            } else if dom_n.z >= 0.0 {
                4u8
            } else {
                5u8
            };
            let mut umin = f32::INFINITY;
            let mut vmin = f32::INFINITY;
            let mut umax = f32::NEG_INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for &ti in &tri_indices {
                for &p in &tris[ti].p {
                    let uv = project_axis_uv(p, axis);
                    umin = umin.min(uv[0]);
                    vmin = vmin.min(uv[1]);
                    umax = umax.max(uv[0]);
                    vmax = vmax.max(uv[1]);
                }
            }
            Chart {
                tri_indices,
                axis,
                umin,
                vmin,
                w_m: (umax - umin).max(0.05),
                h_m: (vmax - vmin).max(0.05),
            }
        })
        .collect();

    // 按高度降序排序做 NFDH 货架打包
    charts.sort_by(|a, b| b.h_m.total_cmp(&a.h_m).then_with(|| b.w_m.total_cmp(&a.w_m)));

    let pad_px = 1u32;
    let atlas_f = atlas_size as f32;
    let pack_at_scale = |tpm: f32| -> Option<Vec<(u32, u32, u32, u32)>> {
        let mut placements = Vec::with_capacity(charts.len());
        let mut cur_x = pad_px;
        let mut cur_y = pad_px;
        let mut shelf_h = 0u32;
        for ch in &charts {
            let pw = ((ch.w_m * tpm).ceil() as u32).max(1);
            let ph = ((ch.h_m * tpm).ceil() as u32).max(1);
            if pw + pad_px * 2 > atlas_size || ph + pad_px * 2 > atlas_size {
                return None;
            }
            if cur_x + pw + pad_px > atlas_size {
                cur_x = pad_px;
                cur_y = cur_y.saturating_add(shelf_h + pad_px);
                shelf_h = 0;
            }
            if cur_y + ph + pad_px > atlas_size {
                return None;
            }
            placements.push((cur_x, cur_y, pw, ph));
            cur_x += pw + pad_px;
            shelf_h = shelf_h.max(ph);
        }
        Some(placements)
    };

    let mut total_chart_area = 0.0f32;
    for ch in &charts {
        total_chart_area += ch.w_m * ch.h_m;
    }
    let mut hi = (atlas_f / total_chart_area.max(1.0).sqrt()) * 2.5;
    let mut lo = 0.25f32;
    let mut best_tpm = 1.0f32;
    let mut best_pack = pack_at_scale(lo);
    if best_pack.is_none() {
        while lo > 0.02 && best_pack.is_none() {
            lo *= 0.5;
            best_pack = pack_at_scale(lo);
        }
    }
    if best_pack.is_none() {
        return None;
    }
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if let Some(p) = pack_at_scale(mid) {
            best_tpm = mid;
            best_pack = Some(p);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let placements = best_pack?;

    // 2. 构建 UV 展开后的 matte / metal 双网格（按 Chart 拆分顶点避免接缝拉伸）
    let mut out_matte_pos = Vec::new();
    let mut out_matte_nrm = Vec::new();
    let mut out_matte_uv = Vec::new();
    let mut out_matte_idx = Vec::new();
    let mut out_metal_pos = Vec::new();
    let mut out_metal_nrm = Vec::new();
    let mut out_metal_uv = Vec::new();
    let mut out_metal_idx = Vec::new();

    // 记录每个合并三角面的 2D 像素空间 UV 坐标供回投光栅化
    let mut tri_uvs: Vec<[[f32; 2]; 3]> = vec![[[0.0; 2]; 3]; tris.len()];
    for (ci, ch) in charts.iter().enumerate() {
        let (px0, py0, pw, ph) = placements[ci];
        let u_scale = (pw as f32) / ch.w_m.max(1e-4);
        let v_scale = (ph as f32) / ch.h_m.max(1e-4);
        let uniform_scale = u_scale.min(v_scale).min(best_tpm);
        let u_offset = px0 as f32 + 0.5;
        let v_offset = py0 as f32 + 0.5;

        let mut matte_vert_map: HashMap<(i32, i32, i32, i8, i8, i8), u32> = HashMap::new();
        let mut metal_vert_map: HashMap<(i32, i32, i32, i8, i8, i8), u32> = HashMap::new();
        for &ti in &ch.tri_indices {
            let t = &tris[ti];
            let mut uvs_this_tri = [[0.0f32; 2]; 3];
            let mut vids = [0u32; 3];
            for k in 0..3 {
                let pm = project_axis_uv(t.p[k], ch.axis);
                let px_u = (u_offset + (pm[0] - ch.umin) * uniform_scale).clamp(0.5, atlas_f - 0.5);
                let px_v = (v_offset + (pm[1] - ch.vmin) * uniform_scale).clamp(0.5, atlas_f - 0.5);
                let uv = [px_u / atlas_f, px_v / atlas_f];
                uvs_this_tri[k] = uv;

                // 同 Chart 内按量化位置 + 量化法线复用顶点（保留硬边拆分）
                let v_key = (
                    (t.p[k].x * 200.0).round() as i32,
                    (t.p[k].y * 200.0).round() as i32,
                    (t.p[k].z * 200.0).round() as i32,
                    (t.n[k].x * 16.0).round() as i8,
                    (t.n[k].y * 16.0).round() as i8,
                    (t.n[k].z * 16.0).round() as i8,
                );
                if t.is_metal {
                    vids[k] = *metal_vert_map.entry(v_key).or_insert_with(|| {
                        let id = out_metal_pos.len() as u32;
                        out_metal_pos.push(t.p[k].to_array());
                        out_metal_nrm.push(t.n[k].to_array());
                        out_metal_uv.push(uv);
                        id
                    });
                } else {
                    vids[k] = *matte_vert_map.entry(v_key).or_insert_with(|| {
                        let id = out_matte_pos.len() as u32;
                        out_matte_pos.push(t.p[k].to_array());
                        out_matte_nrm.push(t.n[k].to_array());
                        out_matte_uv.push(uv);
                        id
                    });
                }
            }
            tri_uvs[ti] = uvs_this_tri;
            if t.is_metal {
                out_metal_idx.extend_from_slice(&vids);
            } else {
                out_matte_idx.extend_from_slice(&vids);
            }
        }
    }

    // 3. 建立原始高模三角形 0.40m 空间哈希格，用于逐纹素回投高分 Albedo（按三角形面积择优保留主建筑表面）
    let mut orig_grid: HashMap<[i32; 3], Vec<(bool, usize, f32)>> =
        HashMap::with_capacity((raw_matte.tri_mat_ids.len() + raw_metal.tri_mat_ids.len()) / 2);
    let cell_sz = 0.40f32;
    let inv_cell = 1.0 / cell_sz;
    let mut index_bucket = |geom: &HlodBucketGeometry, is_metal: bool| {
        for (ti, tri) in geom.indices.chunks_exact(3).enumerate() {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= geom.positions.len()
                || i1 >= geom.positions.len()
                || i2 >= geom.positions.len()
            {
                continue;
            }
            let p0 = Vec3::from_array(geom.positions[i0]) - cluster_center;
            let p1 = Vec3::from_array(geom.positions[i1]) - cluster_center;
            let p2 = Vec3::from_array(geom.positions[i2]) - cluster_center;
            let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
            if !area.is_finite() || area < 1e-6 {
                continue;
            }
            let tmin = p0.min(p1).min(p2);
            let tmax = p0.max(p1).max(p2);
            let gx0 = (tmin.x * inv_cell).floor() as i32;
            let gy0 = (tmin.y * inv_cell).floor() as i32;
            let gz0 = (tmin.z * inv_cell).floor() as i32;
            let gx1 = ((tmax.x * inv_cell).floor() as i32).min(gx0 + 6);
            let gy1 = ((tmax.y * inv_cell).floor() as i32).min(gy0 + 6);
            let gz1 = ((tmax.z * inv_cell).floor() as i32).min(gz0 + 6);
            const MAX_CELL_TRIS: usize = 96;
            for gz in gz0..=gz1 {
                for gy in gy0..=gy1 {
                    for gx in gx0..=gx1 {
                        let list = orig_grid.entry([gx, gy, gz]).or_default();
                        if list.len() < MAX_CELL_TRIS {
                            list.push((is_metal, ti, area));
                        } else if let Some((min_i, &(_, _, min_area))) = list
                            .iter()
                            .enumerate()
                            .min_by(|a, b| a.1 .2.total_cmp(&b.1 .2))
                            && area > min_area
                        {
                            list[min_i] = (is_metal, ti, area);
                        }
                    }
                }
            }
        }
    };
    index_bucket(raw_matte, false);
    index_bucket(raw_metal, true);

    let sample_orig_surface_at = |lp: Vec3, ln: Vec3, fallback: [f32; 3]| -> ([f32; 3], Vec3) {
        let gx = (lp.x * inv_cell).floor() as i32;
        let gy = (lp.y * inv_cell).floor() as i32;
        let gz = (lp.z * inv_cell).floor() as i32;
        let mut best_score = f32::INFINITY;
        let mut best_hit: Option<(bool, usize, [f32; 3])> = None;
        let mut norm_acc = Vec3::ZERO;

        let eval_cell = |cx: i32,
                         cy: i32,
                         cz: i32,
                         best_score: &mut f32,
                         best_hit: &mut Option<(bool, usize, [f32; 3])>,
                         norm_acc: &mut Vec3| {
            let Some(list) = orig_grid.get(&[cx, cy, cz]) else {
                return;
            };
            for &(is_met, ti, _) in list {
                let geom = if is_met { raw_metal } else { raw_matte };
                let base = ti * 3;
                let (i0, i1, i2) = (
                    geom.indices[base] as usize,
                    geom.indices[base + 1] as usize,
                    geom.indices[base + 2] as usize,
                );
                let p0 = Vec3::from_array(geom.positions[i0]) - cluster_center;
                let p1 = Vec3::from_array(geom.positions[i1]) - cluster_center;
                let p2 = Vec3::from_array(geom.positions[i2]) - cluster_center;
                let (qp, bary) = closest_point_on_triangle(lp, p0, p1, p2);
                let d2 = lp.distance_squared(qp);
                let tn = (p1 - p0).cross(p2 - p0).normalize_or(ln);
                let n_dot = tn.dot(ln);
                let pen = if n_dot < 0.0 { 0.35 } else { (1.0 - n_dot) * 0.08 };
                let sc = d2 + pen;
                if sc < *best_score {
                    *best_score = sc;
                    *best_hit = Some((is_met, ti, bary));
                }
                if d2 < 0.36 && n_dot > 0.25 {
                    let n0 = geom.normals.get(i0).copied().unwrap_or(tn.to_array());
                    let n1 = geom.normals.get(i1).copied().unwrap_or(tn.to_array());
                    let n2 = geom.normals.get(i2).copied().unwrap_or(tn.to_array());
                    let hn = (Vec3::from_array(n0) * bary[0]
                        + Vec3::from_array(n1) * bary[1]
                        + Vec3::from_array(n2) * bary[2])
                        .normalize_or(tn);
                    if hn.dot(ln) > 0.25 {
                        let w = (-d2 * 14.0).exp() * n_dot;
                        *norm_acc += hn * w;
                    }
                }
            }
        };

        eval_cell(gx, gy, gz, &mut best_score, &mut best_hit, &mut norm_acc);
        if best_score > 0.12 {
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        eval_cell(
                            gx + dx,
                            gy + dy,
                            gz + dz,
                            &mut best_score,
                            &mut best_hit,
                            &mut norm_acc,
                        );
                    }
                }
            }
        }
        let hi_n = if norm_acc.length_squared() > 1e-8 {
            (ln * 0.50 + norm_acc.normalize() * 0.50).normalize_or(ln)
        } else {
            ln
        };
        if let Some((is_met, ti, bary)) = best_hit {
            let geom = if is_met { raw_metal } else { raw_matte };
            if let Some(&mat_id) = geom.tri_mat_ids.get(ti)
                && let Some(mat) = materials.get(mat_id as usize)
            {
                let base = ti * 3;
                let (i0, i1, i2) = (
                    geom.indices[base] as usize,
                    geom.indices[base + 1] as usize,
                    geom.indices[base + 2] as usize,
                );
                let uv0 = geom.uvs[i0];
                let uv1 = geom.uvs[i1];
                let uv2 = geom.uvs[i2];
                let uv = [
                    uv0[0] * bary[0] + uv1[0] * bary[1] + uv2[0] * bary[2],
                    uv0[1] * bary[0] + uv1[1] * bary[1] + uv2[1] * bary[2],
                ];
                let rgb = sampler.sample_linear_rgb(mat, uv);
                return (rgb, hi_n);
            }
        }
        (fallback, hi_n)
    };

    // 4. 在 atlas_size x atlas_size 图集上逐三角形光栅化 Albedo × AO，并同步回投 MikkTSpace 法线贴图
    let n_px = (atlas_size as usize) * (atlas_size as usize);
    let mut pixels = vec![[0u8; 4]; n_px];
    let mut normal_pixels = vec![[128u8, 128, 255, 255]; n_px];
    let mut filled = vec![false; n_px];

    for (ti, t) in tris.iter().enumerate() {
        let uvs = tri_uvs[ti];
        let ax = uvs[0][0] * atlas_f;
        let ay = uvs[0][1] * atlas_f;
        let bx = uvs[1][0] * atlas_f;
        let by = uvs[1][1] * atlas_f;
        let cx = uvs[2][0] * atlas_f;
        let cy = uvs[2][1] * atlas_f;
        let area2 = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if area2.abs() < 1e-6 {
            continue;
        }
        let inv_a2 = 1.0 / area2;
        let min_x = (ax.min(bx).min(cx) - 0.75).floor().max(0.0) as usize;
        let max_x = ((ax.max(bx).max(cx) + 0.75).ceil() as usize).min(atlas_size as usize - 1);
        let min_y = (ay.min(by).min(cy) - 0.75).floor().max(0.0) as usize;
        let max_y = ((ay.max(by).max(cy) + 0.75).ceil() as usize).min(atlas_size as usize - 1);

        let e1 = t.p[1] - t.p[0];
        let e2 = t.p[2] - t.p[0];
        let du1 = uvs[1][0] - uvs[0][0];
        let dv1 = uvs[1][1] - uvs[0][1];
        let du2 = uvs[2][0] - uvs[0][0];
        let dv2 = uvs[2][1] - uvs[0][1];
        let det = du1 * dv2 - du2 * dv1;
        let (tri_t_raw, tri_b_raw, has_tb) = if det.abs() > 1e-10 {
            let inv_d = 1.0 / det;
            (
                (e1 * dv2 - e2 * dv1) * inv_d,
                (e2 * du1 - e1 * du2) * inv_d,
                true,
            )
        } else {
            (Vec3::X, Vec3::Y, false)
        };

        let fcol0 = [
            srgb_u8_to_linear(t.fallback_col[0][0]),
            srgb_u8_to_linear(t.fallback_col[0][1]),
            srgb_u8_to_linear(t.fallback_col[0][2]),
        ];
        let fcol1 = [
            srgb_u8_to_linear(t.fallback_col[1][0]),
            srgb_u8_to_linear(t.fallback_col[1][1]),
            srgb_u8_to_linear(t.fallback_col[1][2]),
        ];
        let fcol2 = [
            srgb_u8_to_linear(t.fallback_col[2][0]),
            srgb_u8_to_linear(t.fallback_col[2][1]),
            srgb_u8_to_linear(t.fallback_col[2][2]),
        ];

        for py in min_y..=max_y {
            let qy = py as f32 + 0.5;
            for px in min_x..=max_x {
                let qx = px as f32 + 0.5;
                let w0 = ((bx - qx) * (cy - qy) - (cx - qx) * (by - qy)) * inv_a2;
                let w1 = ((cx - qx) * (ay - qy) - (ax - qx) * (cy - qy)) * inv_a2;
                let w2 = 1.0 - w0 - w1;
                if w0 < -0.18 || w1 < -0.18 || w2 < -0.18 {
                    continue;
                }
                let s = (w0.max(0.0) + w1.max(0.0) + w2.max(0.0)).max(1e-6);
                let bw0 = w0.max(0.0) / s;
                let bw1 = w1.max(0.0) / s;
                let bw2 = w2.max(0.0) / s;

                let lp = t.p[0] * bw0 + t.p[1] * bw1 + t.p[2] * bw2;
                let ln = (t.n[0] * bw0 + t.n[1] * bw1 + t.n[2] * bw2).normalize_or(Vec3::Y);
                let fallback = [
                    fcol0[0] * bw0 + fcol1[0] * bw1 + fcol2[0] * bw2,
                    fcol0[1] * bw0 + fcol1[1] * bw1 + fcol2[1] * bw2,
                    fcol0[2] * bw0 + fcol1[2] * bw1 + fcol2[2] * bw2,
                ];
                let (mut rgb, hi_n) = sample_orig_surface_at(lp, ln, fallback);
                let ao = ao_grid.map_or(1.0, |g| sample_voxel_hemisphere_ao(g, lp, ln));
                let sun_factor = match (ao_grid, sun_dir) {
                    (Some(g), Some(sd)) => sample_voxel_sun_shadow_factor(g, lp, ln, sd),
                    _ => 1.0,
                };
                let shade = ao * sun_factor;
                rgb[0] *= shade;
                rgb[1] *= shade;
                rgb[2] *= shade;

                let n_px_rgba = if has_tb {
                    let t_vec = (tri_t_raw - ln * ln.dot(tri_t_raw)).normalize_or_zero();
                    if t_vec.length_squared() > 0.25 {
                        let sign = if ln.cross(t_vec).dot(tri_b_raw) < 0.0 {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        let b_vec = (ln.cross(t_vec) * sign).normalize_or_zero();
                        let ts = Vec3::new(
                            hi_n.dot(t_vec),
                            hi_n.dot(b_vec),
                            hi_n.dot(ln).max(0.15),
                        )
                        .normalize_or(Vec3::Z);
                        [
                            ((ts.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                            ((ts.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                            ((ts.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                            255,
                        ]
                    } else {
                        [128, 128, 255, 255]
                    }
                } else {
                    [128, 128, 255, 255]
                };

                let idx = py * (atlas_size as usize) + px;
                let inside_strict = w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0;
                if !filled[idx] || inside_strict {
                    pixels[idx] = [
                        linear_to_srgb_u8(rgb[0]),
                        linear_to_srgb_u8(rgb[1]),
                        linear_to_srgb_u8(rgb[2]),
                        255,
                    ];
                    normal_pixels[idx] = n_px_rgba;
                    filled[idx] = true;
                }
            }
        }
    }

    // 5. 4 轮边缘扩张（Dilation），彻底消除 Chart 边缘 Mipmap 采样黑缝与法线边框接缝
    let w_us = atlas_size as usize;
    let mut next_pixels = pixels.clone();
    let mut next_normals = normal_pixels.clone();
    let mut next_filled = filled.clone();
    for _ in 0..4 {
        let mut changed = false;
        for py in 0..w_us {
            for px in 0..w_us {
                let idx = py * w_us + px;
                if filled[idx] {
                    continue;
                }
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                let mut nr = 0u32;
                let mut ng = 0u32;
                let mut nb = 0u32;
                let mut cnt = 0u32;
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nx = px as isize + dx;
                    let ny = py as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w_us && (ny as usize) < w_us {
                        let ni = (ny as usize) * w_us + (nx as usize);
                        if filled[ni] {
                            let c = pixels[ni];
                            r += c[0] as u32;
                            g += c[1] as u32;
                            b += c[2] as u32;
                            let nc = normal_pixels[ni];
                            nr += nc[0] as u32;
                            ng += nc[1] as u32;
                            nb += nc[2] as u32;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    next_pixels[idx] = [(r / cnt) as u8, (g / cnt) as u8, (b / cnt) as u8, 255];
                    next_normals[idx] = [(nr / cnt) as u8, (ng / cnt) as u8, (nb / cnt) as u8, 255];
                    next_filled[idx] = true;
                    changed = true;
                }
            }
        }
        pixels.copy_from_slice(&next_pixels);
        normal_pixels.copy_from_slice(&next_normals);
        filled.copy_from_slice(&next_filled);
        if !changed {
            break;
        }
    }

    // 5.5. 对已填充法线图集执行 1 轮 3x3 高斯空间平滑，滤除高模铁艺/雕花回投引发的椒盐黑点噪影
    let mut smoothed_normals = normal_pixels.clone();
    const K3X3: [(isize, isize, f32); 9] = [
        (-1, -1, 1.0),
        (0, -1, 2.0),
        (1, -1, 1.0),
        (-1, 0, 2.0),
        (0, 0, 4.0),
        (1, 0, 2.0),
        (-1, 1, 1.0),
        (0, 1, 2.0),
        (1, 1, 1.0),
    ];
    for py in 0..w_us {
        for px in 0..w_us {
            let idx = py * w_us + px;
            if !filled[idx] {
                continue;
            }
            let mut acc = Vec3::ZERO;
            let mut wsum = 0.0f32;
            for &(dx, dy, w) in &K3X3 {
                let nx = px as isize + dx;
                let ny = py as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w_us && (ny as usize) < w_us {
                    let ni = (ny as usize) * w_us + (nx as usize);
                    if filled[ni] {
                        let c = normal_pixels[ni];
                        let nv = Vec3::new(
                            c[0] as f32 * (2.0 / 255.0) - 1.0,
                            c[1] as f32 * (2.0 / 255.0) - 1.0,
                            c[2] as f32 * (2.0 / 255.0) - 1.0,
                        );
                        acc += nv * w;
                        wsum += w;
                    }
                }
            }
            if wsum > 0.0 {
                let n = Vec3::new(acc.x, acc.y, acc.z.max(0.20 * wsum)).normalize_or(Vec3::Z);
                smoothed_normals[idx] = [
                    ((n.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                    ((n.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                    ((n.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                    255,
                ];
            }
        }
    }
    normal_pixels = smoothed_normals;

    let mut img = RgbaImage::new(atlas_size, atlas_size);
    let mut normal_img_full = RgbaImage::new(atlas_size, atlas_size);
    for (i, &p) in pixels.iter().enumerate() {
        let px = (i % w_us) as u32;
        let py = (i / w_us) as u32;
        let out_p = if filled[i] { p } else { [150, 142, 128, 255] };
        let out_n = if filled[i] {
            normal_pixels[i]
        } else {
            [128, 128, 255, 255]
        };
        img.put_pixel(px, py, image::Rgba(out_p));
        normal_img_full.put_pixel(px, py, image::Rgba(out_n));
    }
    let normal_img = if atlas_size > 1024 {
        image::imageops::resize(&normal_img_full, 1024, 1024, FilterType::Triangle)
    } else {
        normal_img_full
    };

    let make_uv_asset = |pos: Vec<[f32; 3]>, nrm: Vec<[f32; 3]>, uv: Vec<[f32; 2]>, idx: Vec<u32>| {
        if idx.len() < 3 || pos.is_empty() {
            return None;
        }
        Some(Mesh3dLodAsset {
            positions: pos,
            normals: nrm,
            uvs: uv,
            colors: None,
            skip_tangents: false,
            lod_indices: vec![idx],
        })
    };

    Some((
        make_uv_asset(out_matte_pos, out_matte_nrm, out_matte_uv, out_matte_idx),
        make_uv_asset(out_metal_pos, out_metal_nrm, out_metal_uv, out_metal_idx),
        img,
        normal_img,
    ))
}

fn simplify_hlod_bucket_to_raw_asset(
    raw: &HlodBucketGeometry,
    cluster_center: Vec3,
    target_tris: usize,
) -> Option<(Mesh3dLodAsset, SimplifyStats)> {
    if raw.indices.len() < 3 || raw.positions.is_empty() {
        return None;
    }

    // 1. 保持严格 2cm 几何位置 + 法线焊接，防止薄拱门/线脚正背面误焊穿产生撕裂薄片
    let pos_weld_scale = 50.0f32;
    let nrm_weld_scale = 3.0f32;
    let mut key_to_id: HashMap<WeldKey, u32> = HashMap::with_capacity(raw.positions.len() / 2);
    let mut accs: Vec<WeldedAcc> = Vec::with_capacity(raw.positions.len() / 2);
    let mut vert_remap = vec![0u32; raw.positions.len()];

    for i in 0..raw.positions.len() {
        let p = [
            raw.positions[i][0] - cluster_center.x,
            raw.positions[i][1] - cluster_center.y,
            raw.positions[i][2] - cluster_center.z,
        ];
        let n = raw.normals[i];
        let c = raw.colors[i];
        let key = WeldKey {
            px: (p[0] * pos_weld_scale).round() as i32,
            py: (p[1] * pos_weld_scale).round() as i32,
            pz: (p[2] * pos_weld_scale).round() as i32,
            nx: (n[0] * nrm_weld_scale).round() as i16,
            ny: (n[1] * nrm_weld_scale).round() as i16,
            nz: (n[2] * nrm_weld_scale).round() as i16,
        };
        let vid = if let Some(&existing) = key_to_id.get(&key) {
            let a = &mut accs[existing as usize];
            a.pos_sum[0] += p[0] as f64;
            a.pos_sum[1] += p[1] as f64;
            a.pos_sum[2] += p[2] as f64;
            a.nrm_sum[0] += n[0];
            a.nrm_sum[1] += n[1];
            a.nrm_sum[2] += n[2];
            a.uv_sum[0] += raw.uvs[i][0];
            a.uv_sum[1] += raw.uvs[i][1];
            a.col_lin_sum[0] += srgb_u8_to_linear(c[0]);
            a.col_lin_sum[1] += srgb_u8_to_linear(c[1]);
            a.col_lin_sum[2] += srgb_u8_to_linear(c[2]);
            a.count += 1;
            existing
        } else {
            let id = accs.len() as u32;
            key_to_id.insert(key, id);
            accs.push(WeldedAcc {
                pos_sum: [p[0] as f64, p[1] as f64, p[2] as f64],
                nrm_sum: n,
                uv_sum: raw.uvs[i],
                col_lin_sum: [
                    srgb_u8_to_linear(c[0]),
                    srgb_u8_to_linear(c[1]),
                    srgb_u8_to_linear(c[2]),
                ],
                count: 1,
            });
            id
        };
        vert_remap[i] = vid;
    }

    let mut positions = Vec::with_capacity(accs.len());
    let mut normals = Vec::with_capacity(accs.len());
    let mut uvs = Vec::with_capacity(accs.len());
    let mut colors = Vec::with_capacity(accs.len());
    let mut attrs_f32 = Vec::with_capacity(accs.len() * 6);
    for a in accs {
        let inv = 1.0 / (a.count.max(1) as f64);
        let inv_f = inv as f32;
        positions.push([
            (a.pos_sum[0] * inv) as f32,
            (a.pos_sum[1] * inv) as f32,
            (a.pos_sum[2] * inv) as f32,
        ]);
        let n = Vec3::from_array(a.nrm_sum).normalize_or(Vec3::Y).to_array();
        normals.push(n);
        uvs.push([a.uv_sum[0] * inv_f, a.uv_sum[1] * inv_f]);
        let col = [
            linear_to_srgb_u8(a.col_lin_sum[0] * inv_f),
            linear_to_srgb_u8(a.col_lin_sum[1] * inv_f),
            linear_to_srgb_u8(a.col_lin_sum[2] * inv_f),
            255,
        ];
        colors.push(col);
        attrs_f32.extend_from_slice(&[
            n[0],
            n[1],
            n[2],
            col[0] as f32 / 255.0,
            col[1] as f32 / 255.0,
            col[2] as f32 / 255.0,
        ]);
    }

    let mut indices = Vec::with_capacity(raw.indices.len());
    for tri in raw.indices.chunks_exact(3) {
        let a = vert_remap[tri[0] as usize];
        let b = vert_remap[tri[1] as usize];
        let c = vert_remap[tri[2] as usize];
        if a != b && b != c && c != a && tri_area(&positions, a, b, c) >= 1e-5 {
            indices.push(a);
            indices.push(b);
            indices.push(c);
        }
    }
    if indices.len() < 3 {
        return None;
    }

    let orig_indices = indices.clone();
    let max_vert_edge = compute_max_vertex_edge_lengths(&positions, &orig_indices);

    // 2. 小连通碎件预剪枝 + ErrorAbsolute 有界拓扑保持递增简化 + 单连通分量硬上限兜底 + 空间占用跨洞巨三角过滤
    let clamped_target = target_tris.max(200);
    let hard_cap = (clamped_target * 3 / 2).max(clamped_target + 200);
    let mut stats = SimplifyStats::default();
    let mut indices = indices;
    if indices.len() / 3 > clamped_target * 2 {
        indices = prune_tiny_components(&positions, &indices, 0.24, 0.06, 0.96);
    }
    if indices.len() / 3 > clamped_target {
        let target_idx = clamped_target * 3;
        let pos_bytes: &[u8] = bytemuck::cast_slice(&positions);
        if let Ok(adapter) = VertexDataAdapter::new(pos_bytes, size_of::<[f32; 3]>(), 0) {
            let locks = vec![false; positions.len()];
            let weights_p1 = [0.35, 0.35, 0.35, 0.25, 0.25, 0.25];
            let mut e1 = 0.0f32;
            let s1 = simplify_with_attributes_and_locks(
                &indices,
                &adapter,
                &attrs_f32,
                &weights_p1,
                size_of::<[f32; 6]>(),
                &locks,
                target_idx,
                0.04,
                SimplifyOptions::LockBorder | SimplifyOptions::ErrorAbsolute,
                Some(&mut e1),
            );
            if s1.len() >= 3 && s1.len() < indices.len() {
                indices = s1;
                if e1.is_finite() {
                    stats.max_abs_err_m = stats.max_abs_err_m.max(e1);
                }
            }
            if indices.len() / 3 > hard_cap {
                let weights_p2 = [0.25, 0.25, 0.25, 0.15, 0.15, 0.15];
                let mut e2 = 0.0f32;
                let s2 = simplify_with_attributes_and_locks(
                    &indices,
                    &adapter,
                    &attrs_f32,
                    &weights_p2,
                    size_of::<[f32; 6]>(),
                    &locks,
                    target_idx,
                    0.09,
                    SimplifyOptions::LockBorder
                        | SimplifyOptions::Permissive
                        | SimplifyOptions::ErrorAbsolute,
                    Some(&mut e2),
                );
                if s2.len() >= 3 && s2.len() < indices.len() {
                    indices = s2;
                    if e2.is_finite() {
                        stats.max_abs_err_m = stats.max_abs_err_m.max(e2);
                    }
                }
            }
            if indices.len() / 3 > hard_cap {
                let mut e3 = 0.0f32;
                let s3 = simplify(
                    &indices,
                    &adapter,
                    target_idx,
                    0.16,
                    SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
                    Some(&mut e3),
                );
                if s3.len() >= 3 && s3.len() < indices.len() {
                    indices = s3;
                    if e3.is_finite() {
                        stats.max_abs_err_m = stats.max_abs_err_m.max(e3);
                    }
                }
            }
            if indices.len() / 3 > hard_cap {
                let mut e4 = 0.0f32;
                let s4 = simplify(
                    &indices,
                    &adapter,
                    target_idx,
                    0.25,
                    SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
                    Some(&mut e4),
                );
                if s4.len() >= 3 && s4.len() < indices.len() {
                    indices = s4;
                    if e4.is_finite() {
                        stats.max_abs_err_m = stats.max_abs_err_m.max(e4);
                    }
                }
            }
        }
    }
    if indices.len() / 3 > hard_cap {
        let (capped, used_sloppy, max_sloppy_rel, max_sloppy_err_m) =
            enforce_hlod_hard_cap_with_stats(&positions, indices, hard_cap);
        indices = capped;
        stats.hit_hard_cap = true;
        stats.used_sloppy |= used_sloppy;
        stats.max_sloppy_rel = stats.max_sloppy_rel.max(max_sloppy_rel);
        stats.max_sloppy_err_m = stats.max_sloppy_err_m.max(max_sloppy_err_m);
    }
    indices = filter_bridging_triangles(&positions, &orig_indices, &max_vert_edge, indices);

    // 3. 紧缩存活顶点
    let mut used = vec![u32::MAX; positions.len()];
    let mut out_pos = Vec::new();
    let mut out_nrm = Vec::new();
    let mut out_uv = Vec::new();
    let mut out_col = Vec::new();
    let mut out_idx = Vec::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        for &vi in tri {
            let oi = vi as usize;
            let ni = if used[oi] != u32::MAX {
                used[oi]
            } else {
                let assigned = out_pos.len() as u32;
                used[oi] = assigned;
                out_pos.push(positions[oi]);
                out_nrm.push(normals[oi]);
                out_uv.push(uvs[oi]);
                out_col.push(colors[oi]);
                assigned
            };
            out_idx.push(ni);
        }
    }
    if out_idx.len() < 3 {
        return None;
    }

    Some((
        Mesh3dLodAsset {
            positions: out_pos,
            normals: out_nrm,
            uvs: out_uv,
            colors: Some(out_col),
            skip_tangents: true,
            lod_indices: vec![out_idx],
        },
        stats,
    ))
}

#[allow(dead_code)]
fn weld_and_simplify_hlod_bucket(
    raw: HlodBucketGeometry,
    cluster_center: Vec3,
    target_tris: usize,
) -> Option<Mesh3dLodAsset> {
    simplify_hlod_bucket_to_raw_asset(&raw, cluster_center, target_tris).map(|(a, _)| a)
}

fn pre_decimate_hlod_shared_geometry(
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    asset_error: f32,
    cap_scale: f32,
) -> HlodSharedGeometry {
    let tri_count = indices.len() / 3;
    if tri_count < 360 || positions.is_empty() {
        return HlodSharedGeometry {
            positions,
            normals,
            uvs,
            indices,
        };
    }
    let (lmin, lmax) = compute_local_aabb(&positions);
    let diag = (Vec3::from_array(lmax) - Vec3::from_array(lmin)).length();
    let asset_max_tris: usize = if diag >= 18.0 {
        4500
    } else if diag >= 8.0 {
        2200
    } else if diag >= 3.0 {
        900
    } else {
        350
    };
    if tri_count <= asset_max_tris {
        return HlodSharedGeometry {
            positions,
            normals,
            uvs,
            indices,
        };
    }

    let pos_bytes: &[u8] = bytemuck::cast_slice(&positions);
    let Ok(va) = VertexDataAdapter::new(pos_bytes, size_of::<[f32; 3]>(), 0) else {
        return HlodSharedGeometry {
            positions,
            normals,
            uvs,
            indices,
        };
    };

    let err_base = asset_error.clamp(0.005, 0.25);
    let err1 = (diag * 0.004)
        .clamp(err_base * 0.5, err_base * 1.5)
        .max(0.01);
    let hard_asset_cap = ((asset_max_tris as f32) * cap_scale.clamp(0.5, 4.0))
        .round()
        .max(120.0) as usize;
    let cap_idx = hard_asset_cap * 3;
    let mut chosen = simplify(
        &indices,
        &va,
        12,
        err1,
        SimplifyOptions::LockBorder | SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
        None,
    );
    if chosen.len() < 12 || chosen.len() >= indices.len() {
        chosen = indices.clone();
    }
    if chosen.len() / 3 > hard_asset_cap {
        let err2 = (err1 * 2.0).min(0.12);
        let s2 = simplify(
            &indices,
            &va,
            cap_idx,
            err2,
            SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
            None,
        );
        if s2.len() >= 12 && s2.len() < chosen.len() {
            chosen = s2;
        }
    }
    if diag < 3.0 && chosen.len() / 3 > hard_asset_cap * 3 / 2 {
        let sloppy_err1 = (0.20 / diag.max(1.0)).clamp(0.01, 0.04);
        let s3 = simplify_sloppy(&indices, &va, cap_idx, sloppy_err1, None);
        if s3.len() >= 12 && s3.len() < chosen.len() {
            chosen = s3;
        }
        if chosen.len() / 3 > hard_asset_cap * 3 / 2 {
            let sloppy_err2 = (0.40 / diag.max(1.0)).clamp(0.02, 0.06);
            let s4 = simplify_sloppy(&chosen, &va, cap_idx, sloppy_err2, None);
            if s4.len() >= 12 && s4.len() < chosen.len() {
                chosen = s4;
            }
        }
    }

    let mut used = vec![u32::MAX; positions.len()];
    let mut out_pos = Vec::new();
    let mut out_nrm = Vec::new();
    let mut out_uv = Vec::new();
    let mut out_idx = Vec::with_capacity(chosen.len());
    for tri in chosen.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        if a == b || b == c || c == a {
            continue;
        }
        for &oi in &[a, b, c] {
            let ni = if used[oi] != u32::MAX {
                used[oi]
            } else {
                let assigned = out_pos.len() as u32;
                used[oi] = assigned;
                out_pos.push(positions[oi]);
                out_nrm.push(normals.get(oi).copied().unwrap_or([0.0, 1.0, 0.0]));
                out_uv.push(uvs.get(oi).copied().unwrap_or([0.0, 0.0]));
                assigned
            };
            out_idx.push(ni);
        }
    }
    if out_idx.len() < 3 {
        return HlodSharedGeometry {
            positions,
            normals,
            uvs,
            indices,
        };
    }
    HlodSharedGeometry {
        positions: out_pos,
        normals: out_nrm,
        uvs: out_uv,
        indices: out_idx,
    }
}

#[inline]
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }

    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a + ab * v + ac * w, [u, v, w])
}

#[derive(Default, Clone, Copy)]
struct VoxelAttrAcc {
    pos_sum: [f64; 3],
    matte_col_sum: [f32; 3],
    matte_w: f32,
    metal_col_sum: [f32; 3],
    metal_w: f32,
    nrm_sum: [f32; 3],
    total_w: f32,
    qef_ata: [f64; 6],
    qef_atb: [f64; 3],
}

fn compact_hlod_mesh3d_lod_asset(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    colors: &[[u8; 4]],
    indices: &[u32],
) -> Option<Mesh3dLodAsset> {
    if indices.len() < 3 || positions.is_empty() {
        return None;
    }
    let mut used = vec![u32::MAX; positions.len()];
    let mut out_pos = Vec::new();
    let mut out_nrm = Vec::new();
    let mut out_uv = Vec::new();
    let mut out_col = Vec::new();
    let mut out_idx = Vec::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        if i0 == i1 || i1 == i2 || i2 == i0 {
            continue;
        }
        for &oi in &[i0, i1, i2] {
            let ni = if used[oi] != u32::MAX {
                used[oi]
            } else {
                let assigned = out_pos.len() as u32;
                used[oi] = assigned;
                out_pos.push(positions[oi]);
                out_nrm.push(normals[oi]);
                out_uv.push([0.5, 0.5]);
                out_col.push(colors[oi]);
                assigned
            };
            out_idx.push(ni);
        }
    }
    if out_idx.len() < 3 {
        return None;
    }
    Some(Mesh3dLodAsset {
        positions: out_pos,
        normals: out_nrm,
        uvs: out_uv,
        colors: Some(out_col),
        skip_tangents: true,
        lod_indices: vec![out_idx],
    })
}

/// 统一双材质体素 Surface Nets 外壳重网格化：
/// 1. 消除 2000+ 雕花碎件与双面薄墙内部的过度绘制与自相交；
/// 2. 外部空气洪泛保留拱门/门洞/走廊通透轮廓，实心墙体与穹顶 100% 密封无孔洞；
/// 3. 携带 `metal_ratio` 通道做属性保持简化后再拆回 `matte` / `metal` 双桶 `.mesh3d_lod`。
fn remesh_hlod_cluster_surface_nets(
    matte: &HlodBucketGeometry,
    metal: &HlodBucketGeometry,
    cluster_center: Vec3,
    target_tris: usize,
    requested_voxel_size: f32,
) -> (Option<Mesh3dLodAsset>, Option<Mesh3dLodAsset>, Option<HlodVoxelOccGrid>) {
    let has_matte = !matte.positions.is_empty() && matte.indices.len() >= 3;
    let has_metal = !metal.positions.is_empty() && metal.indices.len() >= 3;
    if !has_matte && !has_metal {
        return (None, None, None);
    }

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for p in matte.positions.iter().chain(metal.positions.iter()) {
        let lp = Vec3::from_array(*p) - cluster_center;
        bmin = bmin.min(lp);
        bmax = bmax.max(lp);
    }
    if !bmin.is_finite() || !bmax.is_finite() {
        return (None, None, None);
    }

    let mut voxel = requested_voxel_size.clamp(0.07, 1.0);
    let pad = 2usize;
    let compute_grid = |v: f32| -> (Vec3, usize, usize, usize) {
        let origin = bmin - Vec3::splat(v * (pad as f32));
        let span = (bmax - bmin).max(Vec3::splat(v)) + Vec3::splat(v * (pad as f32 * 2.0));
        let nx = (span.x / v).ceil().max(5.0) as usize + 1;
        let ny = (span.y / v).ceil().max(5.0) as usize + 1;
        let nz = (span.z / v).ceil().max(5.0) as usize + 1;
        (origin, nx, ny, nz)
    };
    let (mut origin, mut nx, mut ny, mut nz) = compute_grid(voxel);
    const MAX_VOXELS: usize = 28_000_000;
    let raw_voxels = nx.saturating_mul(ny).saturating_mul(nz);
    if raw_voxels > MAX_VOXELS {
        let scale = ((raw_voxels as f32) / (MAX_VOXELS as f32)).cbrt();
        voxel = (voxel * scale * 1.03).clamp(voxel, 1.5);
        (origin, nx, ny, nz) = compute_grid(voxel);
    }
    let total_voxels = nx * ny * nz;
    if total_voxels < 27 {
        return (None, None, None);
    }

    let vidx = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };
    let mut occ: Vec<u8> = vec![0u8; total_voxels];
    let mut cell_attrs: HashMap<u32, VoxelAttrAcc> = HashMap::new();

    let inv_voxel = 1.0 / voxel;
    let r_sq = (voxel * 0.54) * (voxel * 0.54);
    let margin = voxel * 0.54;

    let mut voxelize_bucket = |geom: &HlodBucketGeometry, is_metal: bool| {
        for tri in geom.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= geom.positions.len()
                || i1 >= geom.positions.len()
                || i2 >= geom.positions.len()
            {
                continue;
            }
            let p0 = Vec3::from_array(geom.positions[i0]) - cluster_center;
            let p1 = Vec3::from_array(geom.positions[i1]) - cluster_center;
            let p2 = Vec3::from_array(geom.positions[i2]) - cluster_center;
            let area_v = (p1 - p0).cross(p2 - p0);
            let area = 0.5 * area_v.length();
            if !area.is_finite() || area < 1e-5 {
                continue;
            }
            let tri_n = area_v.normalize_or(Vec3::Y);
            let is_flat_slab = tri_n.y.abs() >= 0.80 && area >= 0.08;
            let y_margin = if is_flat_slab {
                margin.max(voxel * 0.85)
            } else {
                margin
            };
            let pad = Vec3::new(margin, y_margin, margin);
            let tmin = p0.min(p1).min(p2) - pad;
            let tmax = p0.max(p1).max(p2) + pad;
            let ix0 = (((tmin.x - origin.x) * inv_voxel).floor() as isize).clamp(1, (nx - 2) as isize) as usize;
            let iy0 = (((tmin.y - origin.y) * inv_voxel).floor() as isize).clamp(1, (ny - 2) as isize) as usize;
            let iz0 = (((tmin.z - origin.z) * inv_voxel).floor() as isize).clamp(1, (nz - 2) as isize) as usize;
            let ix1 = (((tmax.x - origin.x) * inv_voxel).floor() as isize).clamp(1, (nx - 2) as isize) as usize;
            let iy1 = (((tmax.y - origin.y) * inv_voxel).floor() as isize).clamp(1, (ny - 2) as isize) as usize;
            let iz1 = (((tmax.z - origin.z) * inv_voxel).floor() as isize).clamp(1, (nz - 2) as isize) as usize;

            let n0 = Vec3::from_array(geom.normals[i0]);
            let n1 = Vec3::from_array(geom.normals[i1]);
            let n2 = Vec3::from_array(geom.normals[i2]);
            let c0 = geom.colors[i0];
            let c1 = geom.colors[i1];
            let c2 = geom.colors[i2];
            let lc0 = [srgb_u8_to_linear(c0[0]), srgb_u8_to_linear(c0[1]), srgb_u8_to_linear(c0[2])];
            let lc1 = [srgb_u8_to_linear(c1[0]), srgb_u8_to_linear(c1[1]), srgb_u8_to_linear(c1[2])];
            let lc2 = [srgb_u8_to_linear(c2[0]), srgb_u8_to_linear(c2[1]), srgb_u8_to_linear(c2[2])];

            let w = area.clamp(0.01, 4.0);
            let single_cell = ix0 == ix1 && iy0 == iy1 && iz0 == iz1;
            for z in iz0..=iz1 {
                let cz = origin.z + (z as f32 + 0.5) * voxel;
                for y in iy0..=iy1 {
                    let cy = origin.y + (y as f32 + 0.5) * voxel;
                    for x in ix0..=ix1 {
                        let cx = origin.x + (x as f32 + 0.5) * voxel;
                        let vc = Vec3::new(cx, cy, cz);
                        let (q, bary) = if single_cell {
                            (((p0 + p1 + p2) * (1.0 / 3.0)), [1.0 / 3.0; 3])
                        } else {
                            let (qp, bc) = closest_point_on_triangle(vc, p0, p1, p2);
                            let diff = vc - qp;
                            let outside = if is_flat_slab {
                                let horiz_sq = diff.x * diff.x + diff.z * diff.z;
                                horiz_sq > r_sq || diff.y.abs() > y_margin
                            } else {
                                diff.length_squared() > r_sq
                            };
                            if outside {
                                continue;
                            }
                            (qp, bc)
                        };
                        let id = vidx(x, y, z);
                        occ[id] = 1;
                        let e = cell_attrs.entry(id as u32).or_default();
                        e.pos_sum[0] += (q.x as f64) * (w as f64);
                        e.pos_sum[1] += (q.y as f64) * (w as f64);
                        e.pos_sum[2] += (q.z as f64) * (w as f64);
                        let interp_n = (n0 * bary[0] + n1 * bary[1] + n2 * bary[2]).normalize_or(tri_n);
                        e.nrm_sum[0] += interp_n.x * w;
                        e.nrm_sum[1] += interp_n.y * w;
                        e.nrm_sum[2] += interp_n.z * w;
                        let wf = w as f64;
                        let (nx64, ny64, nz64) = (tri_n.x as f64, tri_n.y as f64, tri_n.z as f64);
                        let d_plane = nx64 * (q.x as f64) + ny64 * (q.y as f64) + nz64 * (q.z as f64);
                        e.qef_ata[0] += wf * nx64 * nx64;
                        e.qef_ata[1] += wf * nx64 * ny64;
                        e.qef_ata[2] += wf * nx64 * nz64;
                        e.qef_ata[3] += wf * ny64 * ny64;
                        e.qef_ata[4] += wf * ny64 * nz64;
                        e.qef_ata[5] += wf * nz64 * nz64;
                        e.qef_atb[0] += wf * d_plane * nx64;
                        e.qef_atb[1] += wf * d_plane * ny64;
                        e.qef_atb[2] += wf * d_plane * nz64;
                        let r = lc0[0] * bary[0] + lc1[0] * bary[1] + lc2[0] * bary[2];
                        let g = lc0[1] * bary[0] + lc1[1] * bary[1] + lc2[1] * bary[2];
                        let b = lc0[2] * bary[0] + lc1[2] * bary[1] + lc2[2] * bary[2];
                        if is_metal {
                            e.metal_col_sum[0] += r * w;
                            e.metal_col_sum[1] += g * w;
                            e.metal_col_sum[2] += b * w;
                            e.metal_w += w;
                        } else {
                            e.matte_col_sum[0] += r * w;
                            e.matte_col_sum[1] += g * w;
                            e.matte_col_sum[2] += b * w;
                            e.matte_w += w;
                        }
                        e.total_w += w;
                    }
                }
            }
        }
    };

    if has_matte {
        voxelize_bucket(matte, false);
    }
    if has_metal {
        voxelize_bucket(metal, true);
    }

    // 2. 清理完全孤立的漂浮噪点（6-邻域占用为 0）
    let mut isolated = Vec::new();
    for z in 1..(nz - 1) {
        for y in 1..(ny - 1) {
            for x in 1..(nx - 1) {
                let id = vidx(x, y, z);
                if occ[id] == 1 {
                    let nb = occ[id - 1]
                        + occ[id + 1]
                        + occ[id - nx]
                        + occ[id + nx]
                        + occ[id - nx * ny]
                        + occ[id + nx * ny];
                    if nb == 0 {
                        isolated.push(id);
                    }
                }
            }
        }
    }
    for id in isolated {
        occ[id] = 0;
        cell_attrs.remove(&(id as u32));
    }

    // 3. 从边界 (0,0,0) 起对空气体素做 3D 6-连通 BFS 洪泛填充：2 = 外部可见空气，0/1 = 实心或封闭内腔
    let mut queue = VecDeque::with_capacity(nx * ny * 2);
    occ[0] = 2;
    queue.push_back(0u32);
    let stride_z = nx * ny;
    while let Some(cur_u) = queue.pop_front() {
        let cur = cur_u as usize;
        let x = cur % nx;
        let yz = cur / nx;
        let y = yz % ny;
        let z = yz / ny;
        if x > 0 && occ[cur - 1] == 0 {
            occ[cur - 1] = 2;
            queue.push_back((cur - 1) as u32);
        }
        if x + 1 < nx && occ[cur + 1] == 0 {
            occ[cur + 1] = 2;
            queue.push_back((cur + 1) as u32);
        }
        if y > 0 && occ[cur - nx] == 0 {
            occ[cur - nx] = 2;
            queue.push_back((cur - nx) as u32);
        }
        if y + 1 < ny && occ[cur + nx] == 0 {
            occ[cur + nx] = 2;
            queue.push_back((cur + nx) as u32);
        }
        if z > 0 && occ[cur - stride_z] == 0 {
            occ[cur - stride_z] = 2;
            queue.push_back((cur - stride_z) as u32);
        }
        if z + 1 < nz && occ[cur + stride_z] == 0 {
            occ[cur + stride_z] = 2;
            queue.push_back((cur + stride_z) as u32);
        }
    }

    // 4. Dual Surface Nets 提取流形外壳网格
    let dx_n = nx - 1;
    let dy_n = ny - 1;
    let dz_n = nz - 1;
    let mut cell_vert = vec![u32::MAX; dx_n * dy_n * dz_n];
    let cidx = |x: usize, y: usize, z: usize| -> usize { (z * dy_n + y) * dx_n + x };

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut cell_bounds: Vec<(Vec3, Vec3)> = Vec::new();
    let mut sampled_normals: Vec<[f32; 3]> = Vec::new();
    let mut colors_lin: Vec<[f32; 3]> = Vec::new();
    let mut metal_ratios: Vec<f32> = Vec::new();

    for z in 0..dz_n {
        for y in 0..dy_n {
            for x in 0..dx_n {
                let mut mask = 0u8;
                for cz in 0..2 {
                    for cy in 0..2 {
                        for cx in 0..2 {
                            let solid = occ[vidx(x + cx, y + cy, z + cz)] != 2;
                            if solid {
                                mask |= 1 << (cz * 4 + cy * 2 + cx);
                            }
                        }
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }

                let mut pos_sum = [0.0f64; 3];
                let mut total_w = 0.0f32;
                let mut nrm_sum = [0.0f32; 3];
                let mut matte_col_sum = [0.0f32; 3];
                let mut matte_w = 0.0f32;
                let mut metal_col_sum = [0.0f32; 3];
                let mut metal_w = 0.0f32;
                let mut qef_ata = [0.0f64; 6];
                let mut qef_atb = [0.0f64; 3];

                for cz in 0..2 {
                    for cy in 0..2 {
                        for cx in 0..2 {
                            let id = vidx(x + cx, y + cy, z + cz) as u32;
                            if let Some(a) = cell_attrs.get(&id) {
                                pos_sum[0] += a.pos_sum[0];
                                pos_sum[1] += a.pos_sum[1];
                                pos_sum[2] += a.pos_sum[2];
                                total_w += a.total_w;
                                nrm_sum[0] += a.nrm_sum[0];
                                nrm_sum[1] += a.nrm_sum[1];
                                nrm_sum[2] += a.nrm_sum[2];
                                matte_col_sum[0] += a.matte_col_sum[0];
                                matte_col_sum[1] += a.matte_col_sum[1];
                                matte_col_sum[2] += a.matte_col_sum[2];
                                matte_w += a.matte_w;
                                metal_col_sum[0] += a.metal_col_sum[0];
                                metal_col_sum[1] += a.metal_col_sum[1];
                                metal_col_sum[2] += a.metal_col_sum[2];
                                metal_w += a.metal_w;
                                for k in 0..6 {
                                    qef_ata[k] += a.qef_ata[k];
                                }
                                for k in 0..3 {
                                    qef_atb[k] += a.qef_atb[k];
                                }
                            }
                        }
                    }
                }

                let cell_min = origin
                    + Vec3::new(
                        (x as f32 + 0.5) * voxel,
                        (y as f32 + 0.5) * voxel,
                        (z as f32 + 0.5) * voxel,
                    );
                let cell_max = cell_min + Vec3::splat(voxel);
                let eps = voxel * 0.10;
                let bound_min = cell_min + Vec3::splat(eps);
                let bound_max = cell_max - Vec3::splat(eps);
                let p = if total_w > 1e-6 {
                    let tw64 = total_w as f64;
                    let inv = 1.0 / tw64;
                    let mass_p = Vec3::new(
                        (pos_sum[0] * inv) as f32,
                        (pos_sum[1] * inv) as f32,
                        (pos_sum[2] * inv) as f32,
                    );
                    let (mx, my, mz) = (mass_p.x as f64, mass_p.y as f64, mass_p.z as f64);
                    let rhs = [
                        qef_atb[0] - (qef_ata[0] * mx + qef_ata[1] * my + qef_ata[2] * mz),
                        qef_atb[1] - (qef_ata[1] * mx + qef_ata[3] * my + qef_ata[4] * mz),
                        qef_atb[2] - (qef_ata[2] * mx + qef_ata[4] * my + qef_ata[5] * mz),
                    ];
                    let lambda = 0.04 * tw64;
                    let (m00, m01, m02) = (qef_ata[0] + lambda, qef_ata[1], qef_ata[2]);
                    let (m11, m12, m22) = (qef_ata[3] + lambda, qef_ata[4], qef_ata[5] + lambda);
                    let c00 = m11 * m22 - m12 * m12;
                    let c01 = m12 * m02 - m01 * m22;
                    let c02 = m01 * m12 - m11 * m02;
                    let c11 = m00 * m22 - m02 * m02;
                    let c12 = m02 * m01 - m00 * m12;
                    let c22 = m00 * m11 - m01 * m01;
                    let det = m00 * c00 + m01 * c01 + m02 * c02;
                    let solved_p = if det > 1e-18 * tw64 * tw64 * tw64 {
                        let inv_det = 1.0 / det;
                        let delta = Vec3::new(
                            ((c00 * rhs[0] + c01 * rhs[1] + c02 * rhs[2]) * inv_det) as f32,
                            ((c01 * rhs[0] + c11 * rhs[1] + c12 * rhs[2]) * inv_det) as f32,
                            ((c02 * rhs[0] + c12 * rhs[1] + c22 * rhs[2]) * inv_det) as f32,
                        );
                        if delta.is_finite() && delta.length_squared() <= (voxel * 1.5).powi(2) {
                            mass_p + delta
                        } else {
                            mass_p
                        }
                    } else {
                        mass_p
                    };
                    solved_p.clamp(bound_min, bound_max)
                } else {
                    (cell_min + cell_max) * 0.5
                };

                let mw = matte_w + metal_w;
                let metal_ratio = if mw > 1e-6 {
                    (metal_w / mw).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let col_lin = if metal_ratio >= 0.5 && metal_w > 1e-6 {
                    [
                        (metal_col_sum[0] / metal_w).clamp(0.0, 1.0),
                        (metal_col_sum[1] / metal_w).clamp(0.0, 1.0),
                        (metal_col_sum[2] / metal_w).clamp(0.0, 1.0),
                    ]
                } else if matte_w > 1e-6 {
                    [
                        (matte_col_sum[0] / matte_w).clamp(0.0, 1.0),
                        (matte_col_sum[1] / matte_w).clamp(0.0, 1.0),
                        (matte_col_sum[2] / matte_w).clamp(0.0, 1.0),
                    ]
                } else {
                    // 兜底查找 3x3x3 邻域最近占用体素颜色
                    let mut fallback = [0.45f32, 0.42, 0.38];
                    'outer: for dz_s in -1isize..=2 {
                        for dy_s in -1isize..=2 {
                            for dx_s in -1isize..=2 {
                                let sx = (x as isize + dx_s).clamp(0, (nx - 1) as isize) as usize;
                                let sy = (y as isize + dy_s).clamp(0, (ny - 1) as isize) as usize;
                                let sz = (z as isize + dz_s).clamp(0, (nz - 1) as isize) as usize;
                                if let Some(a) = cell_attrs.get(&(vidx(sx, sy, sz) as u32)) {
                                    if a.matte_w > 1e-6 {
                                        fallback = [
                                            (a.matte_col_sum[0] / a.matte_w).clamp(0.0, 1.0),
                                            (a.matte_col_sum[1] / a.matte_w).clamp(0.0, 1.0),
                                            (a.matte_col_sum[2] / a.matte_w).clamp(0.0, 1.0),
                                        ];
                                        break 'outer;
                                    } else if a.metal_w > 1e-6 {
                                        fallback = [
                                            (a.metal_col_sum[0] / a.metal_w).clamp(0.0, 1.0),
                                            (a.metal_col_sum[1] / a.metal_w).clamp(0.0, 1.0),
                                            (a.metal_col_sum[2] / a.metal_w).clamp(0.0, 1.0),
                                        ];
                                        break 'outer;
                                    }
                                }
                            }
                        }
                    }
                    fallback
                };

                let vid = positions.len() as u32;
                cell_vert[cidx(x, y, z)] = vid;
                positions.push(p.to_array());
                cell_bounds.push((bound_min, bound_max));
                sampled_normals.push(Vec3::from_array(nrm_sum).normalize_or(Vec3::Y).to_array());
                colors_lin.push(col_lin);
                metal_ratios.push(metal_ratio);
            }
        }
    }

    if positions.len() < 4 {
        return (None, None, None);
    }

    let mut raw_indices: Vec<u32> = Vec::with_capacity(positions.len() * 6);
    let mut emit_quad = |q0: u32, q1: u32, q2: u32, q3: u32, flip: bool| {
        if q0 == u32::MAX || q1 == u32::MAX || q2 == u32::MAX || q3 == u32::MAX {
            return;
        }
        let p0 = Vec3::from_array(positions[q0 as usize]);
        let p1 = Vec3::from_array(positions[q1 as usize]);
        let p2 = Vec3::from_array(positions[q2 as usize]);
        let p3 = Vec3::from_array(positions[q3 as usize]);
        let use_diag_02 = p0.distance_squared(p2) <= p1.distance_squared(p3);
        if flip {
            if use_diag_02 {
                raw_indices.extend_from_slice(&[q0, q2, q1, q0, q3, q2]);
            } else {
                raw_indices.extend_from_slice(&[q1, q3, q2, q1, q0, q3]);
            }
        } else if use_diag_02 {
            raw_indices.extend_from_slice(&[q0, q1, q2, q0, q2, q3]);
        } else {
            raw_indices.extend_from_slice(&[q1, q2, q3, q1, q3, q0]);
        }
    };

    // 轴向变号边发射（严格右手系 CCW 朝外法线）
    for z in 1..dz_n {
        for y in 1..dy_n {
            for x in 0..dx_n {
                let sa = occ[vidx(x, y, z)] != 2;
                let sb = occ[vidx(x + 1, y, z)] != 2;
                if sa != sb {
                    emit_quad(
                        cell_vert[cidx(x, y - 1, z - 1)],
                        cell_vert[cidx(x, y, z - 1)],
                        cell_vert[cidx(x, y, z)],
                        cell_vert[cidx(x, y - 1, z)],
                        !sa,
                    );
                }
            }
        }
    }
    for z in 1..dz_n {
        for y in 0..dy_n {
            for x in 1..dx_n {
                let sa = occ[vidx(x, y, z)] != 2;
                let sb = occ[vidx(x, y + 1, z)] != 2;
                if sa != sb {
                    emit_quad(
                        cell_vert[cidx(x - 1, y, z - 1)],
                        cell_vert[cidx(x - 1, y, z)],
                        cell_vert[cidx(x, y, z)],
                        cell_vert[cidx(x, y, z - 1)],
                        !sa,
                    );
                }
            }
        }
    }
    for z in 0..dz_n {
        for y in 1..dy_n {
            for x in 1..dx_n {
                let sa = occ[vidx(x, y, z)] != 2;
                let sb = occ[vidx(x, y, z + 1)] != 2;
                if sa != sb {
                    emit_quad(
                        cell_vert[cidx(x - 1, y - 1, z)],
                        cell_vert[cidx(x, y - 1, z)],
                        cell_vert[cidx(x, y, z)],
                        cell_vert[cidx(x - 1, y, z)],
                        !sa,
                    );
                }
            }
        }
    }

    if raw_indices.len() < 3 {
        return (None, None, None);
    }

    // 4.5. 法线感知双边平滑（仅当法线夹角 <= ~20° 才轻度平滑曲面，100% 保留 QEF 90° 硬折角）
    let mut pre_nrm_acc = vec![Vec3::ZERO; positions.len()];
    for tri in raw_indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let pa = Vec3::from_array(positions[a]);
        let pb = Vec3::from_array(positions[b]);
        let pc = Vec3::from_array(positions[c]);
        let fnrm = (pb - pa).cross(pc - pa);
        if fnrm.length_squared() > 1e-12 {
            pre_nrm_acc[a] += fnrm;
            pre_nrm_acc[b] += fnrm;
            pre_nrm_acc[c] += fnrm;
        }
    }
    let pre_nrm: Vec<Vec3> = pre_nrm_acc
        .iter()
        .map(|n| n.normalize_or(Vec3::Y))
        .collect();

    let mut nbr_sum = vec![Vec3::ZERO; positions.len()];
    let mut nbr_cnt = vec![0u32; positions.len()];
    for tri in raw_indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            if pre_nrm[u].dot(pre_nrm[v]) >= 0.94 {
                nbr_sum[u] += Vec3::from_array(positions[v]);
                nbr_cnt[u] += 1;
                nbr_sum[v] += Vec3::from_array(positions[u]);
                nbr_cnt[v] += 1;
            }
        }
    }
    for i in 0..positions.len() {
        if nbr_cnt[i] > 0 {
            let cur = Vec3::from_array(positions[i]);
            let avg = nbr_sum[i] / (nbr_cnt[i] as f32);
            let (bmin_c, bmax_c) = cell_bounds[i];
            positions[i] = (cur * 0.72 + avg * 0.28).clamp(bmin_c, bmax_c).to_array();
        }
    }

    // 5. 计算面积加权几何平滑法线并与采样法线轻度融合（过滤相反方向防暗斑）
    let mut geom_nrm_acc = vec![Vec3::ZERO; positions.len()];
    for tri in raw_indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let pa = Vec3::from_array(positions[a]);
        let pb = Vec3::from_array(positions[b]);
        let pc = Vec3::from_array(positions[c]);
        let fnrm = (pb - pa).cross(pc - pa);
        if fnrm.length_squared() > 1e-12 {
            geom_nrm_acc[a] += fnrm;
            geom_nrm_acc[b] += fnrm;
            geom_nrm_acc[c] += fnrm;
        }
    }
    let mut normals = Vec::with_capacity(positions.len());
    let mut colors = Vec::with_capacity(positions.len());
    let mut attrs_f32 = Vec::with_capacity(positions.len() * 7);
    for i in 0..positions.len() {
        let gn = geom_nrm_acc[i].normalize_or(Vec3::Y);
        let sn = Vec3::from_array(sampled_normals[i]).normalize_or(gn);
        let blended = if gn.dot(sn) > 0.1 {
            (gn * 0.70 + sn * 0.30).normalize_or(gn)
        } else {
            gn
        };
        let n_arr = blended.to_array();
        normals.push(n_arr);
        let cl = colors_lin[i];
        let col = [
            linear_to_srgb_u8(cl[0]),
            linear_to_srgb_u8(cl[1]),
            linear_to_srgb_u8(cl[2]),
            255,
        ];
        colors.push(col);
        attrs_f32.extend_from_slice(&[
            n_arr[0],
            n_arr[1],
            n_arr[2],
            col[0] as f32 / 255.0,
            col[1] as f32 / 255.0,
            col[2] as f32 / 255.0,
            metal_ratios[i],
        ]);
    }

    // 6. 统一预算下的非 Permissive 优先流形简化（先尽量不走 Permissive/sloppy 保持零冲突边与硬边清晰度）
    let clamped_target = target_tris.max(200);
    let hard_cap = (clamped_target * 5 / 4).max(clamped_target + 200);
    let mut indices = raw_indices;
    if indices.len() / 3 > clamped_target {
        let target_idx = clamped_target * 3;
        let pos_bytes: &[u8] = bytemuck::cast_slice(&positions);
        if let Ok(adapter) = VertexDataAdapter::new(pos_bytes, size_of::<[f32; 3]>(), 0) {
            let locks = vec![false; positions.len()];
            let weights_p1 = [0.35, 0.35, 0.35, 0.25, 0.25, 0.25, 0.70];
            let s1 = simplify_with_attributes_and_locks(
                &indices,
                &adapter,
                &attrs_f32,
                &weights_p1,
                size_of::<[f32; 7]>(),
                &locks,
                target_idx,
                voxel * 1.8,
                SimplifyOptions::ErrorAbsolute,
                None,
            );
            if s1.len() >= 3 && s1.len() < indices.len() {
                indices = s1;
            }
            if indices.len() / 3 > hard_cap {
                let weights_p2 = [0.25, 0.25, 0.25, 0.15, 0.15, 0.15, 0.50];
                let s2 = simplify_with_attributes_and_locks(
                    &indices,
                    &adapter,
                    &attrs_f32,
                    &weights_p2,
                    size_of::<[f32; 7]>(),
                    &locks,
                    target_idx,
                    voxel * 3.8,
                    SimplifyOptions::ErrorAbsolute,
                    None,
                );
                if s2.len() >= 3 && s2.len() < indices.len() {
                    indices = s2;
                }
            }
            if indices.len() / 3 > hard_cap {
                let s3 = simplify(
                    &indices,
                    &adapter,
                    target_idx,
                    voxel * 7.0,
                    SimplifyOptions::ErrorAbsolute,
                    None,
                );
                if s3.len() >= 3 && s3.len() < indices.len() {
                    indices = s3;
                }
            }
            if indices.len() / 3 > hard_cap {
                let s3p = simplify(
                    &indices,
                    &adapter,
                    target_idx,
                    voxel * 10.0,
                    SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
                    None,
                );
                if s3p.len() >= 3 && s3p.len() < indices.len() {
                    indices = s3p;
                }
            }
        }
    }

    // 6.5. 简化完成后基于最终拓扑重算面积加权平滑法线，消除残留的体素阶梯块状明暗
    let mut post_nrm_acc = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let pa = Vec3::from_array(positions[a]);
        let pb = Vec3::from_array(positions[b]);
        let pc = Vec3::from_array(positions[c]);
        let fnrm = (pb - pa).cross(pc - pa);
        if fnrm.length_squared() > 1e-12 {
            post_nrm_acc[a] += fnrm;
            post_nrm_acc[b] += fnrm;
            post_nrm_acc[c] += fnrm;
        }
    }
    for i in 0..positions.len() {
        if post_nrm_acc[i].length_squared() > 1e-12 {
            let gn = post_nrm_acc[i].normalize_or(Vec3::Y);
            let sn = Vec3::from_array(sampled_normals[i]).normalize_or(gn);
            let final_n = if gn.dot(sn) > 0.2 {
                (gn * 0.75 + sn * 0.25).normalize_or(gn)
            } else {
                gn
            };
            normals[i] = final_n.to_array();
        }
    }

    // 7. 按三角面金属度拆回 `matte` / `metal` 双桶输出
    let mut matte_idx = Vec::with_capacity(indices.len());
    let mut metal_idx = Vec::new();
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let avg_metal = (metal_ratios[a] + metal_ratios[b] + metal_ratios[c]) * (1.0 / 3.0);
        let is_metal_tri = has_metal && (!has_matte || avg_metal >= 0.5);
        if is_metal_tri {
            metal_idx.extend_from_slice(tri);
        } else {
            matte_idx.extend_from_slice(tri);
        }
    }

    let matte_asset = compact_hlod_mesh3d_lod_asset(&positions, &normals, &colors, &matte_idx);
    let metal_asset = compact_hlod_mesh3d_lod_asset(&positions, &normals, &colors, &metal_idx);
    let ao_grid = Some(HlodVoxelOccGrid {
        origin,
        voxel,
        nx,
        ny,
        nz,
        occ,
        air_val: 2,
    });
    (matte_asset, metal_asset, ao_grid)
}

fn ensure_shared_hlod_materials(materials: &mut Vec<SceneMaterial>) -> (u32, u32) {
    let mut matte_id = materials.iter().find(|m| m.name == "__hlod_matte").map(|m| m.id);
    let mut metal_id = materials.iter().find(|m| m.name == "__hlod_metal").map(|m| m.id);

    let next_id = |mats: &[SceneMaterial]| -> u32 {
        mats.iter().map(|m| m.id).max().map_or(0, |m| m + 1)
    };
    if let Some(id) = matte_id {
        if let Some(m) = materials.iter_mut().find(|m| m.id == id) {
            m.base_color = [1.0, 1.0, 1.0, 1.0];
            m.metallic = 0.0;
            m.roughness = 0.88;
            m.reflectance = 0.25;
            m.double_sided = true;
        }
    } else {
        let id = next_id(materials);
        materials.push(SceneMaterial {
            id,
            name: "__hlod_matte".to_string(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.88,
            emissive: [0.0, 0.0, 0.0],
            alpha_mode: "Opaque".to_string(),
            alpha_cutoff: 0.5,
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
            double_sided: true,
            wrap_mode: ["Repeat".to_string(), "Repeat".to_string()],
            unlit: false,
            ior: 1.5,
            reflectance: 0.25,
            flip_normal_map_y: false,
            uv_transform: None,
        });
        matte_id = Some(id);
    }
    if let Some(id) = metal_id {
        if let Some(m) = materials.iter_mut().find(|m| m.id == id) {
            m.base_color = [1.0, 1.0, 1.0, 1.0];
            m.metallic = 0.52;
            m.roughness = 0.68;
            m.reflectance = 0.45;
            m.double_sided = true;
        }
    } else {
        let id = next_id(materials);
        materials.push(SceneMaterial {
            id,
            name: "__hlod_metal".to_string(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.52,
            roughness: 0.68,
            emissive: [0.0, 0.0, 0.0],
            alpha_mode: "Opaque".to_string(),
            alpha_cutoff: 0.5,
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
            double_sided: true,
            wrap_mode: ["Repeat".to_string(), "Repeat".to_string()],
            unlit: false,
            ior: 1.5,
            reflectance: 0.55,
            flip_normal_map_y: false,
            uv_transform: None,
        });
        metal_id = Some(id);
    }
    (matte_id.unwrap(), metal_id.unwrap())
}

struct ChunkClusterAssignment {
    cluster_id: String,
    mode: String,
    switch_distance: f32,
    target_tris: usize,
}

fn assign_chunk_to_cluster(
    chunk_label: &str,
    chunk_center: Vec3,
    explicit_group: Option<&str>,
    explicit_dist: Option<f32>,
    explicit_tris: Option<usize>,
    sample_names: &[&str],
    overrides: &CompiledHlodOverrides,
    cfg: &HlodBakeConfig,
) -> ChunkClusterAssignment {
    for rule in &overrides.rules {
        let chunk_hit = rule
            .chunk_re
            .as_ref()
            .is_some_and(|re| re.is_match(chunk_label));
        let name_hit = rule
            .name_re
            .as_ref()
            .is_some_and(|re| sample_names.iter().any(|n| re.is_match(n)));
        let box_hit = match (rule.bounds_min, rule.bounds_max) {
            (Some(bmin), Some(bmax)) => {
                chunk_center.x >= bmin.x
                    && chunk_center.x <= bmax.x
                    && chunk_center.y >= bmin.y
                    && chunk_center.y <= bmax.y
                    && chunk_center.z >= bmin.z
                    && chunk_center.z <= bmax.z
            }
            _ => false,
        };
        if chunk_hit || name_hit || box_hit {
            return ChunkClusterAssignment {
                cluster_id: format!("grp_{}", rule.id),
                mode: "manual_group".to_string(),
                switch_distance: rule.switch_distance.unwrap_or(cfg.switch_distance),
                target_tris: rule.target_tris.unwrap_or(cfg.target_tris),
            };
        }
    }
    if let Some(grp) = explicit_group
        && !grp.trim().is_empty()
    {
        return ChunkClusterAssignment {
            cluster_id: format!("grp_{}", sanitize_filename(grp.trim())),
            mode: "manual_group".to_string(),
            switch_distance: explicit_dist.unwrap_or(cfg.switch_distance),
            target_tris: explicit_tris.unwrap_or(cfg.target_tris),
        };
    }
    let cell = cfg.cell_size.max(8.0);
    let gx = (chunk_center.x / cell).floor() as i32;
    let gz = (chunk_center.z / cell).floor() as i32;
    ChunkClusterAssignment {
        cluster_id: format!("grid_{}_{}", gx, gz),
        mode: "auto".to_string(),
        switch_distance: cfg.switch_distance,
        target_tris: cfg.target_tris,
    }
}

/// 烘焙一批内存几何输入（来自 glTF 或从磁盘 `.meshlet_mesh` 解包）与可选手工 `HLOD_PROXY` 代理，输出 `hlod/*.mesh3d_lod` 与 `SceneHlodCluster` 列表。
pub fn bake_hlod_clusters_from_inputs(
    out_dir: &Path,
    stem: &str,
    materials: &mut Vec<SceneMaterial>,
    inputs: &[HlodInputMesh],
    manual_proxies: &[ManualHlodProxyInput],
    cfg: &HlodBakeConfig,
    sampler: &HlodTextureColorSampler,
) -> Result<Vec<SceneHlodCluster>, Box<dyn std::error::Error>> {
    if inputs.is_empty() && manual_proxies.is_empty() {
        return Ok(Vec::new());
    }
    let t_start = Instant::now();
    let hlod_dir = out_dir.join("hlod");
    std::fs::create_dir_all(&hlod_dir)?;
    let overrides = CompiledHlodOverrides::load(cfg.groups_json.as_deref())?;

    let allowed_tiers: HashSet<HlodTierKind> = cfg
        .tiers
        .iter()
        .filter_map(|t| HlodTierKind::from_filter_str(t))
        .collect();
    // 清理旧的 __hlod_atlas_* 材质，保持多次 --hlod-only 重烘时材质数组下标即 ID 不漂移
    while materials
        .last()
        .is_some_and(|m| m.name.starts_with("__hlod_atlas_"))
    {
        materials.pop();
    }
    let (matte_mat_id, metal_mat_id) = ensure_shared_hlod_materials(materials);

    // 先聚合手工 Proxy 按组名建索引
    let mut proxy_by_group: BTreeMap<String, Vec<&ManualHlodProxyInput>> = BTreeMap::new();
    for p in manual_proxies {
        let gid = sanitize_filename(p.group.trim());
        proxy_by_group.entry(gid).or_default().push(p);
    }

    // 1. 先按 chunk_label 计算每个子块的合并 AABB 与互斥属性，保证每个 SceneChunk 严格只归属于唯一一个 HLOD 集群
    struct ChunkInfo<'a> {
        aabb_min: Vec3,
        aabb_max: Vec3,
        explicit_group: Option<&'a str>,
        explicit_dist: Option<f32>,
        explicit_tris: Option<usize>,
        items: Vec<&'a HlodInputMesh>,
        names: Vec<&'a str>,
    }
    let mut chunk_map: BTreeMap<String, ChunkInfo<'_>> = BTreeMap::new();
    for item in inputs {
        let Some(tk) = HlodTierKind::from_filter_str(&item.tier_short_label) else {
            continue;
        };
        if !allowed_tiers.is_empty() && !allowed_tiers.contains(&tk) {
            continue;
        }
        if overrides
            .exclude_chunk_res
            .iter()
            .any(|re| re.is_match(&item.chunk_label))
            || overrides
                .exclude_name_res
                .iter()
                .any(|re| re.is_match(&item.instance_name))
        {
            continue;
        }
        let wmin = Vec3::from_array(item.world_aabb_min);
        let wmax = Vec3::from_array(item.world_aabb_max);
        let entry = chunk_map
            .entry(item.chunk_label.clone())
            .or_insert_with(|| ChunkInfo {
                aabb_min: Vec3::splat(f32::INFINITY),
                aabb_max: Vec3::splat(f32::NEG_INFINITY),
                explicit_group: None,
                explicit_dist: None,
                explicit_tris: None,
                items: Vec::new(),
                names: Vec::new(),
            });
        entry.aabb_min = entry.aabb_min.min(wmin);
        entry.aabb_max = entry.aabb_max.max(wmax);
        if entry.explicit_group.is_none() {
            entry.explicit_group = item.hlod_group.as_deref();
        }
        if entry.explicit_dist.is_none() {
            entry.explicit_dist = item.hlod_dist;
        }
        if entry.explicit_tris.is_none() {
            entry.explicit_tris = item.hlod_target_tris;
        }
        entry.names.push(item.instance_name.as_str());
        entry.items.push(item);
    }

    struct ClusterWork<'a> {
        id: String,
        mode: String,
        switch_distance: f32,
        target_tris: usize,
        aabb_min: Vec3,
        aabb_max: Vec3,
        child_chunks: Vec<String>,
        items: Vec<&'a HlodInputMesh>,
    }

    let mut cluster_map: BTreeMap<String, ClusterWork<'_>> = BTreeMap::new();
    for (chunk_label, info) in chunk_map {
        let center = (info.aabb_min + info.aabb_max) * 0.5;
        let assign = assign_chunk_to_cluster(
            &chunk_label,
            center,
            info.explicit_group,
            info.explicit_dist,
            info.explicit_tris,
            &info.names,
            &overrides,
            cfg,
        );
        let c = cluster_map
            .entry(assign.cluster_id.clone())
            .or_insert_with(|| ClusterWork {
                id: assign.cluster_id,
                mode: assign.mode,
                switch_distance: assign.switch_distance,
                target_tris: assign.target_tris,
                aabb_min: Vec3::splat(f32::INFINITY),
                aabb_max: Vec3::splat(f32::NEG_INFINITY),
                child_chunks: Vec::new(),
                items: Vec::new(),
            });
        c.aabb_min = c.aabb_min.min(info.aabb_min);
        c.aabb_max = c.aabb_max.max(info.aabb_max);
        c.child_chunks.push(chunk_label);
        c.items.extend(info.items);
    }

    // 2. 分流：命中 `HLOD_PROXY` 的组直接复用手工代理，其余组并发双桶合并并简化落盘
    let mut final_clusters: Vec<SceneHlodCluster> = Vec::new();
    let mut auto_works: Vec<ClusterWork<'_>> = Vec::new();
    for (_cid, work) in cluster_map {
        let raw_gid = work.id.strip_prefix("grp_").unwrap_or(&work.id);
        if let Some(proxies) = proxy_by_group.remove(raw_gid) {
            let mut parts = Vec::with_capacity(proxies.len());
            let mut pmin = work.aabb_min;
            let mut pmax = work.aabb_max;
            let mut switch_d = work.switch_distance;
            for pr in proxies {
                if let Some(sd) = pr.switch_distance {
                    switch_d = sd;
                }
                let tf = Mat4::from_scale_rotation_translation(
                    Vec3::from_array(pr.scale),
                    Quat::from_array(pr.rotation),
                    Vec3::from_array(pr.translation),
                );
                let (wmin, wmax) = transform_local_aabb(pr.aabb_min, pr.aabb_max, &tf);
                pmin = pmin.min(Vec3::from_array(wmin));
                pmax = pmax.max(Vec3::from_array(wmax));
                parts.push(SceneHlodPart {
                    mesh: pr.mesh.clone(),
                    material_id: pr.material_id,
                    translation: pr.translation,
                    rotation: pr.rotation,
                    scale: pr.scale,
                });
            }
            final_clusters.push(SceneHlodCluster {
                id: format!("hlod_{}", work.id),
                mode: "manual_proxy".to_string(),
                aabb_min: pmin.to_array(),
                aabb_max: pmax.to_array(),
                switch_distance: switch_d,
                parts,
                child_chunks: work.child_chunks,
            });
        } else {
            auto_works.push(work);
        }
    }

    // 若场景存在未匹配到现有 static child_chunks 的独立手工 proxy（如仅用于远景补充地标）
    for (gid, proxies) in proxy_by_group {
        let mut pmin = Vec3::splat(f32::INFINITY);
        let mut pmax = Vec3::splat(f32::NEG_INFINITY);
        let mut switch_d = cfg.switch_distance;
        let mut parts = Vec::with_capacity(proxies.len());
        for pr in proxies {
            if let Some(sd) = pr.switch_distance {
                switch_d = sd;
            }
            let tf = Mat4::from_scale_rotation_translation(
                Vec3::from_array(pr.scale),
                Quat::from_array(pr.rotation),
                Vec3::from_array(pr.translation),
            );
            let (wmin, wmax) = transform_local_aabb(pr.aabb_min, pr.aabb_max, &tf);
            pmin = pmin.min(Vec3::from_array(wmin));
            pmax = pmax.max(Vec3::from_array(wmax));
            parts.push(SceneHlodPart {
                mesh: pr.mesh.clone(),
                material_id: pr.material_id,
                translation: pr.translation,
                rotation: pr.rotation,
                scale: pr.scale,
            });
        }
        final_clusters.push(SceneHlodCluster {
            id: format!("hlod_grp_{gid}"),
            mode: "manual_proxy".to_string(),
            aabb_min: pmin.to_array(),
            aabb_max: pmax.to_array(),
            switch_distance: switch_d,
            parts,
            child_chunks: Vec::new(),
        });
    }

    let safe_stem = sanitize_filename(stem);
    let hlod_dir = out_dir.join("hlod");
    if hlod_dir.is_dir() {
        let stale_prefix = format!("{safe_stem}_hlod_grid_");
        if let Ok(entries) = std::fs::read_dir(&hlod_dir) {
            for entry in entries.flatten() {
                if let Some(fname) = entry.file_name().to_str() {
                    if fname.starts_with(&stale_prefix)
                        && (fname.ends_with(".mesh3d_lod")
                            || fname.ends_with("_albedo.png")
                            || fname.ends_with("_normal.png")
                            || fname.ends_with("_albedo.ktx2")
                            || fname.ends_with("_normal.ktx2"))
                    {
                        let _ = std::fs::remove_file(entry.path());
                    }
                }
            }
        }
    }

    let total_works = auto_works.len();
    let completed_works = AtomicUsize::new(0);
    let total_out_tris = AtomicUsize::new(0);
    let total_out_bytes = AtomicU64::new(0);
    if total_works > 0 {
        if cfg.target_tris > 15_000 {
            println!(
                "  [WARN] --hlod-target-tris={} 过高，64 集群场景下总面数可能超过 100 万，建议设为 4000~8000（如 6000）",
                cfg.target_tris
            );
        }
        println!(
            "  [HLOD 3/4] 正在并行合并与高保真简化 {} 个 HLOD 集群 (cell={:.0}m, switch={:.0}m, target={} tris)...",
            total_works, cfg.cell_size, cfg.switch_distance, cfg.target_tris
        );
        let _ = std::io::stdout().flush();
    }
    let sun_dir = cfg
        .sun_dir_to_light
        .map(|d| Vec3::from_array(d).normalize_or(Vec3::Y));
    let task_pool = AsyncComputeTaskPool::get_or_init(TaskPool::default);
    struct BakedAutoCluster {
        work_id: String,
        cluster: SceneHlodCluster,
        atlas_rel_path: Option<String>,
        normal_rel_path: Option<String>,
        has_matte_part: bool,
        has_metal_part: bool,
    }
    let mat_ro: &[SceneMaterial] = materials.as_slice();
    let baked_auto: Result<Vec<Option<BakedAutoCluster>>, String> = auto_works
        .par_splat_map(task_pool, Some(1), |_idx, works| {
            let mut batch_out = Vec::with_capacity(works.len());
            for work in works {
                let cluster_center = (work.aabb_min + work.aabb_max) * 0.5;
                let mut matte = HlodBucketGeometry::default();
                let mut metal = HlodBucketGeometry::default();
                for item in &work.items {
                    let Some(mat) = mat_ro.get(item.material_id as usize) else {
                        continue;
                    };
                    if is_hlod_ignored_placeholder(&item.instance_name, "", &mat.name) {
                        continue;
                    }
                    if sampler.is_material_metallic(mat) {
                        metal.push_mesh(
                            &item.world,
                            &item.geom.positions,
                            &item.geom.normals,
                            &item.geom.uvs,
                            &item.geom.indices,
                            mat,
                            sampler,
                        );
                    } else {
                        matte.push_mesh(
                            &item.world,
                            &item.geom.positions,
                            &item.geom.normals,
                            &item.geom.uvs,
                            &item.geom.indices,
                            mat,
                            sampler,
                        );
                    }
                }

                let matte_tris = matte.indices.len() / 3;
                let metal_tris = metal.indices.len() / 3;
                let total_raw_tris = matte_tris + metal_tris;
                if total_raw_tris == 0 {
                    let done = completed_works.fetch_add(1, Ordering::Relaxed) + 1;
                    println!("  [HLOD 3/4] ({done}/{total_works}) {} 跳过(空几何)", work.id);
                    let _ = std::io::stdout().flush();
                    batch_out.push(None);
                    continue;
                }

                let ext = (work.aabb_max - work.aabb_min).max(Vec3::splat(0.5));
                let box_surf = 2.0 * (ext.x * ext.y + ext.y * ext.z + ext.z * ext.x);
                let eff_cluster_target = if work.mode == "auto" {
                    // 基准 16x16x16 建筑集群表面积约 1280~1536 m^2；大型穹顶/亭廊获最高 ~2.25x，平坦地面带保底 ~0.65x 防掉入 sloppy 挖洞
                    let area_scale = (box_surf / 1280.0).sqrt().clamp(0.65, 2.25);
                    ((work.target_tris as f32) * area_scale).round().max(400.0) as usize
                } else {
                    work.target_tris.max(400)
                };

                let run_simplify = || -> (Option<Mesh3dLodAsset>, Option<Mesh3dLodAsset>, SimplifyStats) {
                    let (matte_target, metal_target) = if matte_tris > 0 && metal_tris > 0 {
                        let total_target = eff_cluster_target.max(400);
                        let min_matte = (total_target * 75 / 100).max(200);
                        let max_matte = total_target.saturating_sub(200).max(min_matte);
                        let raw_mt = ((total_target as f64) * (matte_tris as f64)
                            / (total_raw_tris as f64))
                            .round() as usize;
                        let mt = raw_mt.clamp(min_matte, max_matte);
                        let me = total_target.saturating_sub(mt).max(200);
                        (mt, me)
                    } else if matte_tris > 0 {
                        (eff_cluster_target.max(200), 0)
                    } else {
                        (0, eff_cluster_target.max(200))
                    };
                    let mut stats = SimplifyStats::default();
                    let s_matte = if matte_target > 0 && matte.indices.len() >= 3 {
                        simplify_hlod_bucket_to_raw_asset(&matte, cluster_center, matte_target)
                            .map(|(a, st)| {
                                stats.merge(st);
                                a
                            })
                    } else {
                        None
                    };
                    let s_metal = if metal_target > 0 && metal.indices.len() >= 3 {
                        simplify_hlod_bucket_to_raw_asset(&metal, cluster_center, metal_target)
                            .map(|(a, st)| {
                                stats.merge(st);
                                a
                            })
                    } else {
                        None
                    };
                    (s_matte, s_metal, stats)
                };

                let mut mode_tag = "Simplify";
                let mut simp_stats = SimplifyStats::default();
                let mut remesh_voxel = 0.0f32;
                let mut opt_matte: Option<Mesh3dLodAsset> = None;
                let mut opt_metal: Option<Mesh3dLodAsset> = None;
                let mut ao_grid: Option<HlodVoxelOccGrid> = None;

                match cfg.mode {
                    HlodSimplifyMode::Remesh => {
                        let (rm, rme, grid) = remesh_hlod_cluster_surface_nets(
                            &matte,
                            &metal,
                            cluster_center,
                            eff_cluster_target,
                            cfg.voxel_size,
                        );
                        if rm.is_some() || rme.is_some() {
                            mode_tag = "Remesh";
                            remesh_voxel = grid.as_ref().map_or(0.0, |g| g.voxel);
                            opt_matte = rm;
                            opt_metal = rme;
                            ao_grid = grid;
                        } else {
                            let (sm, sme, st) = run_simplify();
                            simp_stats = st;
                            opt_matte = sm;
                            opt_metal = sme;
                        }
                    }
                    HlodSimplifyMode::Simplify => {
                        let (sm, sme, st) = run_simplify();
                        simp_stats = st;
                        opt_matte = sm;
                        opt_metal = sme;
                    }
                    HlodSimplifyMode::Auto => {
                        let (sm, sme, st) = run_simplify();
                        simp_stats = st;
                        let simp_tris = sm
                            .as_ref()
                            .and_then(|a| a.lod_indices.first())
                            .map_or(0, |v| v.len() / 3)
                            + sme
                                .as_ref()
                                .and_then(|a| a.lod_indices.first())
                                .map_or(0, |v| v.len() / 3);
                        let needs_remesh = (sm.is_none() && sme.is_none())
                            || (total_raw_tris > 2000 && simp_tris < 120)
                            || st.max_abs_err_m > 0.30
                            || (st.used_sloppy
                                && (st.max_sloppy_err_m > 0.25 || st.max_sloppy_rel >= 0.02));
                        if needs_remesh {
                            let (rm, rme, grid) = remesh_hlod_cluster_surface_nets(
                                &matte,
                                &metal,
                                cluster_center,
                                eff_cluster_target,
                                cfg.voxel_size,
                            );
                            if rm.is_some() || rme.is_some() {
                                mode_tag = "Remesh(fallback)";
                                remesh_voxel = grid.as_ref().map_or(0.0, |g| g.voxel);
                                opt_matte = rm;
                                opt_metal = rme;
                                ao_grid = grid;
                            } else {
                                opt_matte = sm;
                                opt_metal = sme;
                            }
                        } else {
                            opt_matte = sm;
                            opt_metal = sme;
                        }
                    }
                }

                let cluster_atlas_size = if cfg.atlas_size >= 1024 && box_surf >= 2600.0 {
                    2048
                } else if cfg.atlas_size >= 512 && box_surf >= 1800.0 {
                    (cfg.atlas_size * 2).min(1024)
                } else {
                    cfg.atlas_size
                };
                let mut atlas_rel_path: Option<String> = None;
                let mut normal_rel_path: Option<String> = None;
                if cluster_atlas_size >= 64 && (opt_matte.is_some() || opt_metal.is_some()) {
                    if ao_grid.is_none() {
                        ao_grid = build_hlod_voxel_occ_grid_for_ao(
                            &matte,
                            &metal,
                            cluster_center,
                            cfg.voxel_size.max(0.20),
                        );
                    }
                    if let Some((uv_matte, uv_metal, atlas_img, normal_img)) = unwrap_and_bake_hlod_atlas(
                        opt_matte.as_ref(),
                        opt_metal.as_ref(),
                        &matte,
                        &metal,
                        cluster_center,
                        mat_ro,
                        sampler,
                        ao_grid.as_ref(),
                        sun_dir,
                        cluster_atlas_size,
                    ) {
                        let rel_atlas = format!(
                            "hlod/{}_hlod_{}_albedo.ktx2",
                            safe_stem,
                            sanitize_filename(&work.id),
                        );
                        let abs_atlas = out_dir.join(&rel_atlas);
                        let albedo_ktx2 = crate::ktx2_writer::create_ktx2_2d_bc1_srgb(
                            atlas_img.width(),
                            atlas_img.height(),
                            atlas_img.as_raw(),
                        );
                        if std::fs::write(&abs_atlas, &albedo_ktx2).is_ok() {
                            total_out_bytes
                                .fetch_add(albedo_ktx2.len() as u64, Ordering::Relaxed);
                            opt_matte = uv_matte;
                            opt_metal = uv_metal;
                            atlas_rel_path = Some(rel_atlas);

                            let rel_normal = format!(
                                "hlod/{}_hlod_{}_normal.ktx2",
                                safe_stem,
                                sanitize_filename(&work.id),
                            );
                            let abs_normal = out_dir.join(&rel_normal);
                            let normal_ktx2 = crate::ktx2_writer::create_ktx2_2d_bc5_unorm(
                                normal_img.width(),
                                normal_img.height(),
                                normal_img.as_raw(),
                            );
                            if std::fs::write(&abs_normal, &normal_ktx2).is_ok() {
                                total_out_bytes
                                    .fetch_add(normal_ktx2.len() as u64, Ordering::Relaxed);
                                normal_rel_path = Some(rel_normal);
                            }
                        }
                    }
                }

                let mut parts = Vec::new();
                let mut out_matte_tris = 0usize;
                let mut out_metal_tris = 0usize;
                let mut has_matte_part = false;
                let mut has_metal_part = false;
                for (suffix, opt_asset, mat_id) in [
                    ("matte", opt_matte, matte_mat_id),
                    ("metal", opt_metal, metal_mat_id),
                ] {
                    let Some(lod_asset) = opt_asset else {
                        continue;
                    };
                    let part_tris = lod_asset.lod_indices.first().map_or(0, |v| v.len() / 3);
                    if suffix == "matte" {
                        out_matte_tris = part_tris;
                        has_matte_part = true;
                    } else {
                        out_metal_tris = part_tris;
                        has_metal_part = true;
                    }
                    let rel_mesh = format!(
                        "hlod/{}_hlod_{}_{}.mesh3d_lod",
                        safe_stem,
                        sanitize_filename(&work.id),
                        suffix
                    );
                    let abs_mesh = out_dir.join(&rel_mesh);
                    if let Err(e) = save_mesh3d_lod_asset(&lod_asset, &abs_mesh) {
                        return Err(format!("写入 HLOD 资产 {} 失败: {e}", abs_mesh.display()));
                    }
                    let file_bytes = std::fs::metadata(&abs_mesh).map(|m| m.len()).unwrap_or(0);
                    total_out_bytes.fetch_add(file_bytes, Ordering::Relaxed);
                    parts.push(SceneHlodPart {
                        mesh: rel_mesh,
                        material_id: mat_id,
                        translation: cluster_center.to_array(),
                        rotation: [0.0, 0.0, 0.0, 1.0],
                        scale: [1.0, 1.0, 1.0],
                    });
                }

                let out_cluster_tris = out_matte_tris + out_metal_tris;
                total_out_tris.fetch_add(out_cluster_tris, Ordering::Relaxed);
                let logged_atlas_size = if atlas_rel_path.is_some() {
                    cluster_atlas_size
                } else {
                    0
                };
                let vox_label = if remesh_voxel > 0.0 {
                    format!("{remesh_voxel:.3}m")
                } else {
                    "-".to_string()
                };
                let done = completed_works.fetch_add(1, Ordering::Relaxed) + 1;
                println!(
                    "  [HLOD 3/4] ({done}/{total_works}) {} [{}{}]: {} -> {} tris (matte={}, metal={}) | err={:.3}m | sloppy={}({:.2}/{:.2}m) | vox={} | atlas={}",
                    work.id,
                    mode_tag,
                    if atlas_rel_path.is_some() { "+Tex" } else { "" },
                    total_raw_tris,
                    out_cluster_tris,
                    out_matte_tris,
                    out_metal_tris,
                    simp_stats.max_abs_err_m,
                    simp_stats.used_sloppy,
                    simp_stats.max_sloppy_rel,
                    simp_stats.max_sloppy_err_m,
                    vox_label,
                    logged_atlas_size
                );
                let _ = std::io::stdout().flush();
                if parts.is_empty() {
                    batch_out.push(None);
                } else {
                    batch_out.push(Some(BakedAutoCluster {
                        work_id: sanitize_filename(&work.id),
                        cluster: SceneHlodCluster {
                            id: format!("hlod_{}", work.id),
                            mode: work.mode.clone(),
                            aabb_min: work.aabb_min.to_array(),
                            aabb_max: work.aabb_max.to_array(),
                            switch_distance: work.switch_distance,
                            parts,
                            child_chunks: work.child_chunks.clone(),
                        },
                        atlas_rel_path,
                        normal_rel_path,
                        has_matte_part,
                        has_metal_part,
                    }));
                }
            }
            Ok(batch_out)
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map(|batches| batches.into_iter().flatten().collect());

    for opt in baked_auto? {
        if let Some(mut baked) = opt {
            if let Some(atlas_rel) = baked.atlas_rel_path {
                let normal_rel = baked.normal_rel_path;
                let mut part_idx = 0usize;
                if baked.has_matte_part {
                    let id = materials.len() as u32;
                    materials.push(SceneMaterial {
                        id,
                        name: format!("__hlod_atlas_{}_matte", baked.work_id),
                        base_color: [1.0, 1.0, 1.0, 1.0],
                        metallic: 0.0,
                        roughness: 0.88,
                        emissive: [0.0, 0.0, 0.0],
                        alpha_mode: "Opaque".to_string(),
                        alpha_cutoff: 0.5,
                        base_color_texture: Some(atlas_rel.clone()),
                        normal_texture: normal_rel.clone(),
                        metallic_roughness_texture: None,
                        occlusion_texture: None,
                        emissive_texture: None,
                        double_sided: true,
                        wrap_mode: ["ClampToEdge".to_string(), "ClampToEdge".to_string()],
                        unlit: false,
                        ior: 1.5,
                        reflectance: 0.25,
                        flip_normal_map_y: false,
                        uv_transform: None,
                    });
                    if let Some(p) = baked.cluster.parts.get_mut(part_idx) {
                        p.material_id = id;
                    }
                    part_idx += 1;
                }
                if baked.has_metal_part {
                    let id = materials.len() as u32;
                    materials.push(SceneMaterial {
                        id,
                        name: format!("__hlod_atlas_{}_metal", baked.work_id),
                        base_color: [1.0, 1.0, 1.0, 1.0],
                        metallic: 0.52,
                        roughness: 0.68,
                        emissive: [0.0, 0.0, 0.0],
                        alpha_mode: "Opaque".to_string(),
                        alpha_cutoff: 0.5,
                        base_color_texture: Some(atlas_rel),
                        normal_texture: normal_rel,
                        metallic_roughness_texture: None,
                        occlusion_texture: None,
                        emissive_texture: None,
                        double_sided: true,
                        wrap_mode: ["ClampToEdge".to_string(), "ClampToEdge".to_string()],
                        unlit: false,
                        ior: 1.5,
                        reflectance: 0.55,
                        flip_normal_map_y: false,
                        uv_transform: None,
                    });
                    if let Some(p) = baked.cluster.parts.get_mut(part_idx) {
                        p.material_id = id;
                    }
                }
            }
            final_clusters.push(baked.cluster);
        }
    }
    final_clusters.sort_by(|a, b| a.id.cmp(&b.id));

    println!(
        "  [HLOD 3/4] 区块合并烘焙完成: 共 {} 个集群, 总三角面 {}, 总大小 {:.1} MB (cell={:.0}m, switch={:.0}m, 耗时 {:.2}s)",
        final_clusters.len(),
        total_out_tris.load(Ordering::Relaxed),
        total_out_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0),
        cfg.cell_size,
        cfg.switch_distance,
        t_start.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();
    Ok(final_clusters)
}

/// `--hlod-only -i <existing.meshlet_scene.json> -o <out_dir>` 分钟级零重烘入口
pub fn bake_hlod_from_manifest(
    manifest_path: &Path,
    out_dir: &Path,
    cfg: &HlodBakeConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    bake_hlod_from_manifest_with_manual(manifest_path, out_dir, cfg, &[])
}

/// 从已落盘 `.meshlet_scene.json` 与可选内存手工 `HLOD_PROXY` 列表流式解包烘焙 HLOD（避免全量 `--scene` 遍历期间深拷贝数万实例爆内存）
pub fn bake_hlod_from_manifest_with_manual(
    manifest_path: &Path,
    out_dir: &Path,
    cfg: &HlodBakeConfig,
    manual_proxies: &[ManualHlodProxyInput],
) -> Result<(), Box<dyn std::error::Error>> {
    let t_total = Instant::now();
    println!(
        "\n[HLOD-Only] 读取现有清单: {}",
        manifest_path.display()
    );
    let raw_bytes = std::fs::read(manifest_path)?;
    let mut manifest: MeshletSceneManifest = serde_json::from_slice(&raw_bytes)
        .map_err(|e| format!("解析清单 JSON 失败: {e}"))?;

    let stem = manifest_path
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_suffix(".meshlet_scene.json"))
        .or_else(|| manifest_path.file_stem().and_then(|s| s.to_str()))
        .unwrap_or("scene")
        .to_string();

    let allowed_tiers: HashSet<HlodTierKind> = cfg
        .tiers
        .iter()
        .filter_map(|t| HlodTierKind::from_filter_str(t))
        .collect();

    // 1. 筛选需要参与 HLOD 的实例与唯一 `.meshlet_mesh` 文件列表（优先 proxy_mesh，极大加速读取）
    struct SelectedInst<'a> {
        inst: &'a SceneMeshletInstance,
        tier_label: &'static str,
        rel_mesh: String,
        world: Mat4,
        wmin: [f32; 3],
        wmax: [f32; 3],
    }

    let mut selected = Vec::new();
    let mut unique_mesh_paths: HashSet<String> = HashSet::new();
    for inst in &manifest.meshlet_instances {
        if inst.dynamic {
            continue;
        }
        let tf = Mat4::from_scale_rotation_translation(
            Vec3::from_array(inst.scale),
            Quat::from_array(inst.rotation),
            Vec3::from_array(inst.translation),
        );
        let (wmin, wmax) = transform_local_aabb(inst.aabb_min, inst.aabb_max, &tf);
        let ext = (Vec3::from_array(wmax) - Vec3::from_array(wmin)).max(Vec3::ZERO);
        let world_diag = ext.length();
        let mat_name = manifest
            .materials
            .get(inst.material_id as usize)
            .map(|m| m.name.as_str())
            .unwrap_or("");
        if is_hlod_ignored_placeholder(&inst.name, &inst.mesh, mat_name) {
            continue;
        }
        let tier = classify_hlod_stream_tier(
            inst.stream_tier.as_deref(),
            false,
            false,
            &inst.name,
            &inst.mesh,
            mat_name,
            world_diag,
        );
        if !allowed_tiers.is_empty() && !allowed_tiers.contains(&tier) {
            continue;
        }
        let chosen_rel = inst
            .proxy_mesh
            .as_deref()
            .filter(|p| !p.is_empty() && out_dir.join(p).is_file())
            .unwrap_or(inst.mesh.as_str())
            .replace('\\', "/");
        if (chosen_rel.contains("_foliage") || inst.mesh.contains("_foliage"))
            && !allowed_tiers.contains(&HlodTierKind::FoliageFar)
            && !allowed_tiers.contains(&HlodTierKind::FoliageNear)
            && !is_arch_canopy_exact(&inst.name, mat_name)
        {
            continue;
        }
        if !out_dir.join(&chosen_rel).is_file() {
            continue;
        }
        unique_mesh_paths.insert(chosen_rel.clone());
        selected.push(SelectedInst {
            inst,
            tier_label: tier.short_label(),
            rel_mesh: chosen_rel,
            world: tf,
            wmin,
            wmax,
        });
    }

    println!(
        "  [HLOD 1/4] 命中目标实例 {} 个，正在并行解包 {} 个唯一 Meshlet 资产...",
        selected.len(),
        unique_mesh_paths.len()
    );
    let _ = std::io::stdout().flush();

    // 2. 并行解包 `.meshlet_mesh` LOD0 几何并执行唯一资产预减面
    let mesh_list: Vec<String> = unique_mesh_paths.into_iter().collect();
    let total_unpack = mesh_list.len();
    let unpack_step = (total_unpack / 10).clamp(16, 128);
    let unpacked_count = AtomicUsize::new(0);
    let pre_raw_tris = AtomicU64::new(0);
    let pre_out_tris = AtomicU64::new(0);
    let total_disk_bytes: u64 = mesh_list
        .iter()
        .filter_map(|rel| std::fs::metadata(out_dir.join(rel)).ok().map(|m| m.len()))
        .sum();
    let total_disk_mb = total_disk_bytes as f64 / (1024.0 * 1024.0);
    let eff_cap_scale = if total_disk_mb > 2400.0 {
        cfg.asset_cap_scale.min(1.0)
    } else if total_disk_mb > 1800.0 {
        cfg.asset_cap_scale.min(1.5)
    } else {
        cfg.asset_cap_scale
    };
    let task_pool = AsyncComputeTaskPool::get_or_init(TaskPool::default);
    let unpacked_pairs: Vec<(String, Arc<HlodSharedGeometry>)> = mesh_list
        .par_splat_map(task_pool, Some(16), |_idx, chunk| {
            let mut out = Vec::with_capacity(chunk.len());
            for rel in chunk {
                let abs = out_dir.join(rel);
                if let Ok(file) = std::fs::File::open(&abs) {
                    let mut reader = BufReader::new(file);
                    if let Ok(ml) = MeshletMesh::load_from_reader(&mut reader) {
                        let (positions, normals, uvs, indices) = ml.extract_lod0_geometry();
                        if !indices.is_empty() {
                            pre_raw_tris.fetch_add((indices.len() / 3) as u64, Ordering::Relaxed);
                            let decimated = pre_decimate_hlod_shared_geometry(
                                positions,
                                normals,
                                uvs,
                                indices,
                                cfg.asset_error,
                                eff_cap_scale,
                            );
                            pre_out_tris
                                .fetch_add((decimated.indices.len() / 3) as u64, Ordering::Relaxed);
                            out.push((rel.clone(), Arc::new(decimated)));
                        }
                    }
                }
                let done = unpacked_count.fetch_add(1, Ordering::Relaxed) + 1;
                if done == total_unpack || done % unpack_step == 0 {
                    println!(
                        "  [HLOD 1/4] Meshlet LOD0 解包进度: {done}/{total_unpack} ({:.0}%)",
                        (done as f64) * 100.0 / (total_unpack.max(1) as f64)
                    );
                    let _ = std::io::stdout().flush();
                }
            }
            out
        })
        .into_iter()
        .flatten()
        .collect();
    println!(
        "  [HLOD 1/4] 唯一资产预减面完成: {} -> {} tris (src={total_disk_mb:.1}MB, err={:.3}m, cap_scale={eff_cap_scale:.2})",
        pre_raw_tris.load(Ordering::Relaxed),
        pre_out_tris.load(Ordering::Relaxed),
        cfg.asset_error
    );
    let _ = std::io::stdout().flush();
    let geom_cache: HashMap<String, Arc<HlodSharedGeometry>> = unpacked_pairs.into_iter().collect();

    // 3. 构建贴图采样器并转换为统一 `HlodInputMesh`（所有实例按 Arc 零拷贝共享几何）
    let sampler = HlodTextureColorSampler::build_for_materials(out_dir, &manifest.materials);
    let mut inputs = Vec::with_capacity(selected.len());
    for s in selected {
        let Some(geom) = geom_cache.get(&s.rel_mesh) else {
            continue;
        };
        inputs.push(HlodInputMesh {
            chunk_label: format!("{}::{}", s.inst.chunk, s.tier_label),
            tier_short_label: s.tier_label.to_string(),
            instance_name: s.inst.name.clone(),
            hlod_group: s.inst.hlod_group.clone(),
            hlod_dist: None,
            hlod_target_tris: None,
            material_id: s.inst.material_id,
            world: s.world,
            geom: Arc::clone(geom),
            world_aabb_min: s.wmin,
            world_aabb_max: s.wmax,
        });
    }

    let mut eff_cfg = cfg.clone();
    if eff_cfg.sun_dir_to_light.is_none() {
        if let Some(dir_light) = manifest.lights.iter().find(|l| l.kind == "Directional") {
            let q = Quat::from_array(dir_light.rotation);
            let rot = if q.length_squared() > 1e-6 {
                q.normalize()
            } else {
                Quat::IDENTITY
            };
            let d = (rot * Vec3::Z).normalize_or(Vec3::Y);
            eff_cfg.sun_dir_to_light = Some(d.to_array());
        }
    }

    let clusters = bake_hlod_clusters_from_inputs(
        out_dir,
        &stem,
        &mut manifest.materials,
        &inputs,
        manual_proxies,
        &eff_cfg,
        &sampler,
    )?;

    manifest.version = manifest.version.max(3);
    manifest.hlod_clusters = clusters;

    let out_manifest_path = out_dir.join(
        manifest_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("scene.meshlet_scene.json"),
    );
    println!("  [HLOD 4/4] 正在写回场景清单: {}", out_manifest_path.display());
    let _ = std::io::stdout().flush();
    std::fs::write(&out_manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    println!(
        "\n=======================================================\nHLOD-Only 增量烘焙完成！(总耗时 {:.2}s)\n  更新清单: {}\n  HLOD 集群数: {}\n=======================================================",
        t_total.elapsed().as_secs_f64(),
        out_manifest_path.display(),
        manifest.hlod_clusters.len()
    );
    Ok(())
}

/// 计算局部网格的世界 AABB（供手工 `HLOD_PROXY` 使用）
#[allow(dead_code)]
pub fn compute_hlod_local_bounds(positions: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    compute_local_aabb(positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_mat(id: u32, name: &str, color: [f32; 4], metallic: f32) -> SceneMaterial {
        SceneMaterial {
            id,
            name: name.to_string(),
            base_color: color,
            metallic,
            roughness: 0.5,
            emissive: [0.0; 3],
            alpha_mode: "Opaque".to_string(),
            alpha_cutoff: 0.5,
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
            double_sided: true,
            wrap_mode: ["Repeat".into(), "Repeat".into()],
            unlit: false,
            ior: 1.5,
            reflectance: 0.5,
            flip_normal_map_y: false,
            uv_transform: None,
        }
    }

    #[test]
    fn dual_bucket_hlod_bake_writes_v2_and_disjoint_children_and_manual_proxy_override() {
        let tmp = std::env::temp_dir().join("makemeshlet_hlod_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mut materials = vec![
            make_mat(0, "Stone", [0.8, 0.7, 0.5, 1.0], 0.0),
            make_mat(1, "Gold", [1.0, 0.85, 0.2, 1.0], 0.9),
        ];

        let quad_pos = [
            [-5.0, 0.0, -5.0],
            [5.0, 0.0, -5.0],
            [5.0, 0.0, 5.0],
            [-5.0, 0.0, 5.0],
        ];
        let quad_nrm = [[0.0, 1.0, 0.0]; 4];
        let quad_uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let quad_idx = [0, 1, 2, 0, 2, 3];

        let shared_quad = Arc::new(HlodSharedGeometry {
            positions: quad_pos.to_vec(),
            normals: quad_nrm.to_vec(),
            uvs: quad_uv.to_vec(),
            indices: quad_idx.to_vec(),
        });
        let inputs = vec![
            HlodInputMesh {
                chunk_label: "main_g0_0_0::Landmark".into(),
                tier_short_label: "Landmark".into(),
                instance_name: "AutoFloor".into(),
                hlod_group: None,
                hlod_dist: None,
                hlod_target_tris: None,
                material_id: 0,
                world: Mat4::from_translation(Vec3::new(5.0, 0.0, 5.0)),
                geom: Arc::clone(&shared_quad),
                world_aabb_min: [0.0, 0.0, 0.0],
                world_aabb_max: [10.0, 2.0, 10.0],
            },
            HlodInputMesh {
                chunk_label: "main_g0_0_0::Arch".into(),
                tier_short_label: "Arch".into(),
                instance_name: "AutoGoldTrim".into(),
                hlod_group: None,
                hlod_dist: None,
                hlod_target_tris: None,
                material_id: 1,
                world: Mat4::from_translation(Vec3::new(6.0, 4.0, 5.0)),
                geom: Arc::clone(&shared_quad),
                world_aabb_min: [1.0, 3.0, 0.0],
                world_aabb_max: [11.0, 5.0, 10.0],
            },
            HlodInputMesh {
                chunk_label: "hg_pavilion::Landmark".into(),
                tier_short_label: "Landmark".into(),
                instance_name: "PavilionWall".into(),
                hlod_group: Some("pavilion".into()),
                hlod_dist: Some(55.0),
                hlod_target_tris: None,
                material_id: 0,
                world: Mat4::from_translation(Vec3::new(50.0, 0.0, 50.0)),
                geom: Arc::clone(&shared_quad),
                world_aabb_min: [45.0, 0.0, 45.0],
                world_aabb_max: [55.0, 8.0, 55.0],
            },
        ];

        let manual_proxies = vec![ManualHlodProxyInput {
            group: "pavilion".into(),
            mesh: "hlod/custom_pavilion.mesh3d_lod".into(),
            material_id: 0,
            translation: [50.0, 0.0, 50.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
            aabb_min: [-5.0, 0.0, -5.0],
            aabb_max: [5.0, 8.0, 5.0],
            switch_distance: Some(60.0),
        }];

        let cfg = HlodBakeConfig {
            enabled: true,
            hlod_only: true,
            cell_size: 36.0,
            switch_distance: 45.0,
            target_tris: 2000,
            tiers: vec!["Landmark".into(), "Architecture".into()],
            groups_json: None,
            mode: HlodSimplifyMode::Auto,
            voxel_size: 0.15,
            atlas_size: 256,
            asset_error: 0.03,
            asset_cap_scale: 2.0,
            sun_dir_to_light: None,
        };
        let sampler = HlodTextureColorSampler {
            thumbs: HashMap::new(),
            mr_metallic_avg: HashMap::new(),
        };
        let clusters = bake_hlod_clusters_from_inputs(
            &tmp,
            "unit",
            &mut materials,
            &inputs,
            &manual_proxies,
            &cfg,
            &sampler,
        )
        .unwrap();

        assert_eq!(clusters.len(), 2);
        let auto_c = clusters.iter().find(|c| c.mode == "auto").unwrap();
        assert_eq!(auto_c.parts.len(), 2, "Should split matte and metal buckets");
        assert!(tmp.join(&auto_c.parts[0].mesh).is_file());
        assert!(tmp.join(&auto_c.parts[1].mesh).is_file());
        for p in &auto_c.parts {
            let mat = materials
                .get(p.material_id as usize)
                .expect("HLOD atlas material id must index into materials");
            let tex_rel = mat
                .base_color_texture
                .as_deref()
                .expect("HLOD part material should carry baked albedo atlas texture");
            assert!(tmp.join(tex_rel).is_file(), "atlas texture missing on disk: {tex_rel}");
        }

        // 验证 glTF 2.0 `metallic = 1.0` + 石材贴图不再误判为高反光金属桶
        let mut stone_mr_mat = make_mat(2, "MI_Courtyard_Limestone_Wall", [1.0, 1.0, 1.0, 1.0], 1.0);
        stone_mr_mat.metallic_roughness_texture = Some("textures/stone_mr.ktx2".into());
        assert!(!sampler.is_material_metallic(&stone_mr_mat));
        let mut gold_mr_mat = make_mat(3, "MI_Courtyard_Gold_Trim", [1.0, 1.0, 1.0, 1.0], 1.0);
        gold_mr_mat.metallic_roughness_texture = Some("textures/gold_mr.ktx2".into());
        assert!(sampler.is_material_metallic(&gold_mr_mat));

        let proxy_c = clusters
            .iter()
            .find(|c| c.mode == "manual_proxy")
            .unwrap();
        assert_eq!(proxy_c.switch_distance, 60.0);
        assert_eq!(proxy_c.parts[0].mesh, "hlod/custom_pavilion.mesh3d_lod");

        // Verify strict child_chunk exclusivity
        let mut seen = HashSet::new();
        for c in &clusters {
            for ch in &c.child_chunks {
                assert!(seen.insert(ch.clone()), "Duplicate child_chunk {ch}");
            }
        }
        assert_eq!(seen.len(), 3);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn hlod_bucket_enforces_hard_triangle_cap_on_disconnected_islands() {
        let mut geom = HlodBucketGeometry::default();
        let unit_tris = [
            [0u32, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ];
        // 300 个离散小方盒（共 3,600 面），叠加变化法线和噪声顶点色
        for idx in 0..300u32 {
            let x0 = (idx % 20) as f32 * 0.8;
            let z0 = (idx / 20) as f32 * 0.8;
            let sz = if idx < 10 { 2.5 } else { 0.18 };
            let base = geom.positions.len() as u32;
            let corners = [
                [x0, 0.0, z0],
                [x0 + sz, 0.0, z0],
                [x0 + sz, sz, z0],
                [x0, sz, z0],
                [x0, 0.0, z0 + sz],
                [x0 + sz, 0.0, z0 + sz],
                [x0 + sz, sz, z0 + sz],
                [x0, sz, z0 + sz],
            ];
            for (ci, p) in corners.iter().enumerate() {
                geom.positions.push(*p);
                let n = Vec3::new(((ci & 1) as f32) - 0.5, 1.0, ((ci & 2) as f32) - 0.5)
                    .normalize()
                    .to_array();
                geom.normals.push(n);
                geom.uvs.push([0.5, 0.5]);
                geom.colors.push([
                    ((idx * 37 + ci as u32 * 53) & 255) as u8,
                    ((idx * 71 + ci as u32 * 19) & 255) as u8,
                    ((idx * 13 + ci as u32 * 89) & 255) as u8,
                    255,
                ]);
            }
            for t in unit_tris {
                geom.indices
                    .extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
            }
        }
        let lod = weld_and_simplify_hlod_bucket(geom, Vec3::ZERO, 600).unwrap();
        let out_tris = lod.lod_indices.first().map_or(0, |v| v.len() / 3);
        assert!(
            out_tris > 0 && out_tris <= 800,
            "expected hard-capped HLOD tri count in (0..=800], got {out_tris}"
        );
    }

    #[test]
    fn hlod_hard_cap_never_punches_holes_in_large_shell() {
        let mut geom = HlodBucketGeometry::default();
        let lat_segs = 16usize;
        let lon_segs = 24usize;
        let radius = 5.0f32;
        let mut grid = vec![vec![0u32; lon_segs + 1]; lat_segs + 1];
        for lat in 0..=lat_segs {
            let theta = (lat as f32 / lat_segs as f32) * (std::f32::consts::PI * 0.5);
            let y = radius * theta.cos();
            let r = radius * theta.sin();
            for lon in 0..=lon_segs {
                let phi = (lon as f32 / lon_segs as f32) * std::f32::consts::TAU;
                let p = [r * phi.cos(), y, r * phi.sin()];
                let n = Vec3::from_array(p).normalize_or(Vec3::Y).to_array();
                let id = geom.positions.len() as u32;
                geom.positions.push(p);
                geom.normals.push(n);
                geom.uvs.push([lon as f32 / lon_segs as f32, lat as f32 / lat_segs as f32]);
                geom.colors.push([180, 170, 155, 255]);
                grid[lat][lon] = id;
            }
        }
        for lat in 0..lat_segs {
            for lon in 0..lon_segs {
                let a = grid[lat][lon];
                let b = grid[lat + 1][lon];
                let c = grid[lat + 1][lon + 1];
                let d = grid[lat][lon + 1];
                geom.indices.extend_from_slice(&[a, b, c]);
                if lat > 0 {
                    geom.indices.extend_from_slice(&[a, c, d]);
                }
            }
        }
        // Append 200 tiny disconnected cubes (2400 tris) to force enforce_hlod_hard_cap
        let unit_tris = [
            [0u32, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ];
        for idx in 0..200u32 {
            let x0 = (idx % 20) as f32 * 0.4 - 4.0;
            let z0 = (idx / 20) as f32 * 0.4 - 2.0;
            let sz = 0.15f32;
            let base = geom.positions.len() as u32;
            for (ci, off) in [
                [0.0, 0.0, 0.0],
                [sz, 0.0, 0.0],
                [sz, sz, 0.0],
                [0.0, sz, 0.0],
                [0.0, 0.0, sz],
                [sz, 0.0, sz],
                [sz, sz, sz],
                [0.0, sz, sz],
            ]
            .iter()
            .enumerate()
            {
                geom.positions.push([x0 + off[0], off[1], z0 + off[2]]);
                geom.normals.push([0.0, 1.0, 0.0]);
                geom.uvs.push([0.5, 0.5]);
                geom.colors.push([((idx * 31 + ci as u32 * 17) & 255) as u8, 120, 100, 255]);
            }
            for t in unit_tris {
                geom.indices
                    .extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
            }
        }

        let lod = weld_and_simplify_hlod_bucket(geom, Vec3::ZERO, 600).unwrap();
        let idx = &lod.lod_indices[0];
        let out_tris = idx.len() / 3;
        assert!(out_tris > 0 && out_tris <= 800, "got {out_tris} tris");

        let mut total_area = 0.0f32;
        let mut max_y = 0.0f32;
        for tri in idx.chunks_exact(3) {
            total_area += tri_area(&lod.positions, tri[0], tri[1], tri[2]);
            for &vi in tri {
                max_y = max_y.max(lod.positions[vi as usize][1]);
            }
        }
        let hemisphere_area = 2.0 * std::f32::consts::PI * radius * radius;
        assert!(
            total_area >= hemisphere_area * 0.75,
            "dome shell area collapsed from ~{hemisphere_area:.1} to {total_area:.1}"
        );
        assert!(max_y >= 4.4, "dome crown truncated, max_y={max_y:.2}");
    }

    #[test]
    fn hlod_archway_never_creates_giant_spanning_bridging_triangles() {
        let mut geom = HlodBucketGeometry::default();
        let mut add_box_grid = |x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32, nx_div: usize, ny_div: usize, nz_div: usize| {
            let mut add_quad_grid = |origin: Vec3, du: Vec3, dv: Vec3, nu: usize, nv: usize, nrm: [f32; 3]| {
                let base = geom.positions.len() as u32;
                for iv in 0..=nv {
                    for iu in 0..=nu {
                        let p = origin + du * (iu as f32 / nu as f32) + dv * (iv as f32 / nv as f32);
                        geom.positions.push(p.to_array());
                        geom.normals.push(nrm);
                        geom.uvs.push([0.5, 0.5]);
                        geom.colors.push([210, 195, 170, 255]);
                    }
                }
                let stride = (nu + 1) as u32;
                for iv in 0..nv as u32 {
                    for iu in 0..nu as u32 {
                        let a = base + iv * stride + iu;
                        let b = a + 1;
                        let c = a + stride + 1;
                        let d = a + stride;
                        geom.indices.extend_from_slice(&[a, b, c, a, c, d]);
                    }
                }
            };
            let dx = Vec3::new(x1 - x0, 0.0, 0.0);
            let dy = Vec3::new(0.0, y1 - y0, 0.0);
            let dz = Vec3::new(0.0, 0.0, z1 - z0);
            add_quad_grid(Vec3::new(x0, y0, z1), dx, dy, nx_div, ny_div, [0.0, 0.0, 1.0]);
            add_quad_grid(Vec3::new(x1, y0, z0), -dx, dy, nx_div, ny_div, [0.0, 0.0, -1.0]);
            add_quad_grid(Vec3::new(x0, y0, z0), dz, dy, nz_div, ny_div, [-1.0, 0.0, 0.0]);
            add_quad_grid(Vec3::new(x1, y0, z1), -dz, dy, nz_div, ny_div, [1.0, 0.0, 0.0]);
        };

        // 20m wide x 12m tall open archway (~10m wide open center span x in [-5, 5])
        add_box_grid(-10.0, -5.0, 0.0, 7.0, -1.5, 1.5, 8, 12, 5);
        add_box_grid(5.0, 10.0, 0.0, 7.0, -1.5, 1.5, 8, 12, 5);

        // Semicircular arch ring from theta = 0..PI, y_center = 7.0, inner R = 5.0, outer R = 7.5
        let segs = 48usize;
        let rad_rings = 5usize;
        let z_segs = 5usize;
        for (z_face, nrm_z, flip) in [(1.5f32, 1.0f32, false), (-1.5f32, -1.0f32, true)] {
            let base = geom.positions.len() as u32;
            for ir in 0..=rad_rings {
                let r = 5.0 + 2.5 * (ir as f32 / rad_rings as f32);
                for iseg in 0..=segs {
                    let th = std::f32::consts::PI * (iseg as f32 / segs as f32);
                    let p = [r * th.cos(), 7.0 + r * th.sin(), z_face];
                    geom.positions.push(p);
                    geom.normals.push([0.0, 0.0, nrm_z]);
                    geom.uvs.push([0.5, 0.5]);
                    geom.colors.push([210, 195, 170, 255]);
                }
            }
            let stride = (segs + 1) as u32;
            for ir in 0..rad_rings as u32 {
                for iseg in 0..segs as u32 {
                    let a = base + ir * stride + iseg;
                    let b = a + 1;
                    let c = a + stride + 1;
                    let d = a + stride;
                    if flip {
                        geom.indices.extend_from_slice(&[a, c, b, a, d, c]);
                    } else {
                        geom.indices.extend_from_slice(&[a, b, c, a, c, d]);
                    }
                }
            }
        }
        // Inner soffit & outer extrados along z
        for (r, inward) in [(5.0f32, true), (7.5f32, false)] {
            let base = geom.positions.len() as u32;
            for iz in 0..=z_segs {
                let z = -1.5 + 3.0 * (iz as f32 / z_segs as f32);
                for iseg in 0..=segs {
                    let th = std::f32::consts::PI * (iseg as f32 / segs as f32);
                    let (nx, ny) = if inward { (-th.cos(), -th.sin()) } else { (th.cos(), th.sin()) };
                    geom.positions.push([r * th.cos(), 7.0 + r * th.sin(), z]);
                    geom.normals.push([nx, ny, 0.0]);
                    geom.uvs.push([0.5, 0.5]);
                    geom.colors.push([210, 195, 170, 255]);
                }
            }
            let stride = (segs + 1) as u32;
            for iz in 0..z_segs as u32 {
                for iseg in 0..segs as u32 {
                    let a = base + iz * stride + iseg;
                    let b = a + 1;
                    let c = a + stride + 1;
                    let d = a + stride;
                    if inward {
                        geom.indices.extend_from_slice(&[a, c, b, a, d, c]);
                    } else {
                        geom.indices.extend_from_slice(&[a, b, c, a, c, d]);
                    }
                }
            }
        }

        assert!(geom.indices.len() / 3 >= 2000);
        let lod = weld_and_simplify_hlod_bucket(geom, Vec3::ZERO, 400).unwrap();
        let idx = &lod.lod_indices[0];
        let out_tris = idx.len() / 3;
        assert!(out_tris > 0 && out_tris <= 600, "got {out_tris} tris");

        let mut max_edge = 0.0f32;
        let mut max_y = 0.0f32;
        for tri in idx.chunks_exact(3) {
            let pa = Vec3::from_array(lod.positions[tri[0] as usize]);
            let pb = Vec3::from_array(lod.positions[tri[1] as usize]);
            let pc = Vec3::from_array(lod.positions[tri[2] as usize]);
            max_edge = max_edge
                .max(pa.distance(pb))
                .max(pb.distance(pc))
                .max(pc.distance(pa));
            max_y = max_y.max(pa.y).max(pb.y).max(pc.y);
        }
        assert!(
            max_edge <= 4.5,
            "archway HLOD generated giant spanning triangle edge of {max_edge:.2}m"
        );
        assert!(max_y >= 11.0, "archway crown dropped to max_y={max_y:.2}");
    }

    #[test]
    fn hlod_hard_cap_preserves_secondary_walls_alongside_giant_dome() {
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut push_grid = |origin: Vec3, du: Vec3, dv: Vec3, nu: usize, nv: usize| {
            let base = positions.len() as u32;
            for iv in 0..=nv {
                for iu in 0..=nu {
                    let p = origin + du * (iu as f32 / nu as f32) + dv * (iv as f32 / nv as f32);
                    positions.push(p.to_array());
                }
            }
            let stride = (nu + 1) as u32;
            for iv in 0..nv as u32 {
                for iu in 0..nu as u32 {
                    let a = base + iv * stride + iu;
                    let b = a + 1;
                    let c = a + stride + 1;
                    let d = a + stride;
                    indices.extend_from_slice(&[a, b, c, a, c, d]);
                }
            }
        };

        // 主壳体：顶部大屋顶/穹顶 (~60% 面积, 600 tris, y=12)
        push_grid(
            Vec3::new(-10.0, 12.0, -7.5),
            Vec3::new(20.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 15.0),
            20,
            15,
        );
        // 次要大壳体 1：左墙 (~20% 面积, 200 tris, x=-16, y=0..10)
        push_grid(
            Vec3::new(-16.0, 0.0, -5.0),
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(0.0, 0.0, 10.0),
            10,
            10,
        );
        // 次要大壳体 2：右墙 (~20% 面积, 200 tris, x=+16, y=0..10)
        push_grid(
            Vec3::new(16.0, 0.0, -5.0),
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(0.0, 0.0, 10.0),
            10,
            10,
        );
        // 20 个零碎微岛 (y=-2, 面积 < 0.5%)
        for i in 0..20usize {
            let ox = -9.0 + i as f32 * 0.9;
            push_grid(
                Vec3::new(ox, -2.0, 0.0),
                Vec3::new(0.15, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.15),
                2,
                2,
            );
        }

        let hard_cap = 120usize;
        let out = enforce_hlod_hard_cap(&positions, indices, hard_cap);
        let out_tris = out.len() / 3;
        assert!(out_tris > 0 && out_tris <= hard_cap, "got {out_tris} > {hard_cap}");

        let (mut has_dome, mut has_left_wall, mut has_right_wall) = (false, false, false);
        for tri in out.chunks_exact(3) {
            let cy = (positions[tri[0] as usize][1]
                + positions[tri[1] as usize][1]
                + positions[tri[2] as usize][1])
                / 3.0;
            let cx = (positions[tri[0] as usize][0]
                + positions[tri[1] as usize][0]
                + positions[tri[2] as usize][0])
                / 3.0;
            if cy > 11.5 {
                has_dome = true;
            } else if cx < -15.0 && cy >= 0.0 {
                has_left_wall = true;
            } else if cx > 15.0 && cy >= 0.0 {
                has_right_wall = true;
            }
        }
        assert!(has_dome && has_left_wall && has_right_wall,
            "all primary shells must survive hard cap: dome={has_dome}, left={has_left_wall}, right={has_right_wall}");
    }

    #[test]
    fn hlod_ignored_placeholder_preserves_real_arch_with_placeholder_material() {
        assert!(!is_hlod_ignored_placeholder(
            "SM_Courtyard_2thFloor_A1_1__i0",
            "meshes/floor.meshlet_mesh",
            "Placeholder_a0593caaf096b"
        ));
        assert!(!is_hlod_ignored_placeholder(
            "static_main_g3_1_0_mat_1362_b0",
            "meshes/trim.meshlet_mesh",
            "MI_GoldPlaceholder_A1_SM"
        ));
        assert!(is_hlod_ignored_placeholder(
            "SM_LightBlocker_01",
            "meshes/wall.meshlet_mesh",
            "Stone"
        ));
        assert!(is_hlod_ignored_placeholder(
            "Placeholder_Helper_Box",
            "meshes/box.meshlet_mesh",
            "Default"
        ));
    }

    #[test]
    fn hlod_simplify_never_punches_holes_under_extreme_reduction() {
        let mut geom = HlodBucketGeometry::default();
        let lat_segs = 48usize;
        let lon_segs = 96usize;
        let radius = 8.0f32;
        let mut grid = vec![vec![0u32; lon_segs + 1]; lat_segs + 1];
        for lat in 0..=lat_segs {
            let theta = (lat as f32 / lat_segs as f32) * (std::f32::consts::PI * 0.5);
            let y = radius * theta.cos();
            let r = radius * theta.sin();
            for lon in 0..=lon_segs {
                let phi = (lon as f32 / lon_segs as f32) * std::f32::consts::TAU;
                let p = [r * phi.cos(), y, r * phi.sin()];
                let n = Vec3::from_array(p).normalize_or(Vec3::Y).to_array();
                let id = geom.positions.len() as u32;
                geom.positions.push(p);
                geom.normals.push(n);
                geom.uvs.push([lon as f32 / lon_segs as f32, lat as f32 / lat_segs as f32]);
                geom.colors.push([180, 175, 160, 255]);
                grid[lat][lon] = id;
            }
        }
        for lat in 0..lat_segs {
            for lon in 0..lon_segs {
                let a = grid[lat][lon];
                let b = grid[lat + 1][lon];
                let c = grid[lat + 1][lon + 1];
                let d = grid[lat][lon + 1];
                geom.indices.extend_from_slice(&[a, b, c]);
                if lat > 0 {
                    geom.indices.extend_from_slice(&[a, c, d]);
                }
            }
        }
        let unit_tris = [
            [0u32, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ];
        for idx in 0..300u32 {
            let x0 = (idx % 20) as f32 * 0.5 - 5.0;
            let z0 = (idx / 20) as f32 * 0.5 - 3.5;
            let sz = 0.12f32;
            let base = geom.positions.len() as u32;
            for off in [
                [0.0, 0.0, 0.0],
                [sz, 0.0, 0.0],
                [sz, sz, 0.0],
                [0.0, sz, 0.0],
                [0.0, 0.0, sz],
                [sz, 0.0, sz],
                [sz, sz, sz],
                [0.0, sz, sz],
            ] {
                geom.positions.push([x0 + off[0], off[1], z0 + off[2]]);
                geom.normals.push([0.0, 1.0, 0.0]);
                geom.uvs.push([0.5, 0.5]);
                geom.colors.push([150, 140, 120, 255]);
            }
            for t in unit_tris {
                geom.indices
                    .extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
            }
        }

        let lod = weld_and_simplify_hlod_bucket(geom, Vec3::ZERO, 500).unwrap();
        let idx = &lod.lod_indices[0];
        let out_tris = idx.len() / 3;
        assert!(out_tris > 0 && out_tris <= 650, "got {out_tris} tris");

        let mut total_area = 0.0f32;
        let mut max_y = 0.0f32;
        for tri in idx.chunks_exact(3) {
            total_area += tri_area(&lod.positions, tri[0], tri[1], tri[2]);
            for &vi in tri {
                max_y = max_y.max(lod.positions[vi as usize][1]);
            }
        }
        let hemisphere_area = 2.0 * std::f32::consts::PI * radius * radius;
        assert!(
            total_area >= hemisphere_area * 0.75,
            "extreme reduction punched holes: area={total_area:.1} < 75% of {hemisphere_area:.1}"
        );
        assert!(max_y >= 7.2, "dome crown dropped: max_y={max_y:.2}");
    }

    #[test]
    fn hlod_remesh_produces_watertight_dual_material_shell_with_open_archway() {
        let mut matte = HlodBucketGeometry::default();
        let mut metal = HlodBucketGeometry::default();
        let push_box = |dst: &mut HlodBucketGeometry,
                        mn: [f32; 3],
                        mx: [f32; 3],
                        col: [u8; 4]| {
            let base = dst.positions.len() as u32;
            let corners = [
                [mn[0], mn[1], mn[2]],
                [mx[0], mn[1], mn[2]],
                [mx[0], mx[1], mn[2]],
                [mn[0], mx[1], mn[2]],
                [mn[0], mn[1], mx[2]],
                [mx[0], mn[1], mx[2]],
                [mx[0], mx[1], mx[2]],
                [mn[0], mx[1], mx[2]],
            ];
            for c in corners {
                dst.positions.push(c);
                dst.normals.push([0.0, 1.0, 0.0]);
                dst.uvs.push([0.5, 0.5]);
                dst.colors.push(col);
            }
            for t in [
                [0u32, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ] {
                dst.indices
                    .extend_from_slice(&[base + t[0], base + t[1], base + t[2]]);
            }
        };

        // 石材拱门：左右立柱 + 顶部过梁（中间 [-2.5..2.5] x [0..6] 为开放门洞）
        push_box(&mut matte, [-5.0, 0.0, -1.5], [-2.5, 7.0, 1.5], [210, 195, 170, 255]);
        push_box(&mut matte, [2.5, 0.0, -1.5], [5.0, 7.0, 1.5], [210, 195, 170, 255]);
        push_box(&mut matte, [-5.0, 6.0, -1.5], [5.0, 8.0, 1.5], [210, 195, 170, 255]);
        // 200 个附着雕花小块
        for i in 0..200 {
            let x = -4.5 + ((i % 10) as f32) * 0.15;
            let y = 0.5 + ((i / 10) as f32) * 0.30;
            push_box(
                &mut matte,
                [x, y, 1.4],
                [x + 0.12, y + 0.12, 1.6],
                [180, 165, 140, 255],
            );
        }
        // 顶部铜穹顶体块
        push_box(&mut metal, [-3.0, 8.0, -2.0], [3.0, 11.0, 2.0], [90, 145, 125, 255]);

        let (opt_matte, opt_metal, _ao_grid) =
            remesh_hlod_cluster_surface_nets(&matte, &metal, Vec3::ZERO, 1200, 0.25);
        let res_matte = opt_matte.expect("remesh should emit matte shell");
        let res_metal = opt_metal.expect("remesh should emit metal roof");
        let matte_tris = res_matte.lod_indices[0].len() / 3;
        let metal_tris = res_metal.lod_indices[0].len() / 3;
        assert!(
            matte_tris + metal_tris <= 1500,
            "remesh tris exceeded cap: {}",
            matte_tris + metal_tris
        );

        let max_metal_y = res_metal
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(max_metal_y >= 10.2, "metal dome height lost: {max_metal_y:.2}");

        // 拱门中心洞口 [-1.8..1.8] x [1.0..5.0] x [-0.8..0.8] 不得被堵死
        for tri in res_matte.lod_indices[0].chunks_exact(3) {
            let p0 = Vec3::from_array(res_matte.positions[tri[0] as usize]);
            let p1 = Vec3::from_array(res_matte.positions[tri[1] as usize]);
            let p2 = Vec3::from_array(res_matte.positions[tri[2] as usize]);
            let c = (p0 + p1 + p2) * (1.0 / 3.0);
            assert!(
                !(c.x.abs() < 1.8 && c.y > 1.0 && c.y < 5.0 && c.z.abs() < 0.8),
                "archway opening filled at centroid {:?}",
                c
            );
        }

        // 流形绕序一致性与法线朝向一致性校验（不得出现同向共享边冲突或大量翻转法线）
        let assert_consistent_winding = |label: &str, asset: &Mesh3dLodAsset| {
            let idx = &asset.lod_indices[0];
            let tris = idx.len() / 3;
            let mut dir_edges: HashSet<(u32, u32)> = HashSet::with_capacity(idx.len());
            let mut same_dir_clashes = 0usize;
            let mut flipped_vn = 0usize;
            for tri in idx.chunks_exact(3) {
                let (a, b, c) = (tri[0], tri[1], tri[2]);
                for &(u, v) in &[(a, b), (b, c), (c, a)] {
                    if !dir_edges.insert((u, v)) {
                        same_dir_clashes += 1;
                    }
                }
                let pa = Vec3::from_array(asset.positions[a as usize]);
                let pb = Vec3::from_array(asset.positions[b as usize]);
                let pc = Vec3::from_array(asset.positions[c as usize]);
                let fnrm = (pb - pa).cross(pc - pa);
                let vn = Vec3::from_array(asset.normals[a as usize])
                    + Vec3::from_array(asset.normals[b as usize])
                    + Vec3::from_array(asset.normals[c as usize]);
                if fnrm.length_squared() > 1e-12 && fnrm.dot(vn) < 0.0 {
                    flipped_vn += 1;
                }
            }
            assert_eq!(
                same_dir_clashes, 0,
                "{label}: found {same_dir_clashes} same-direction winding clashes"
            );
            assert!(
                flipped_vn * 20 <= tris.max(1),
                "{label}: too many flipped normals {flipped_vn}/{tris}"
            );
        };
        assert_consistent_winding("matte", &res_matte);
        assert_consistent_winding("metal", &res_metal);
    }

    #[test]
    fn hlod_atlas_uv_and_ao_bake_produces_non_uniform_textured_png() {
        let mut matte = HlodBucketGeometry::default();
        let mut metal = HlodBucketGeometry::default();
        let mat_stone = make_mat(0, "StoneArch", [0.85, 0.78, 0.68, 1.0], 0.0);
        let mat_copper = make_mat(1, "CopperRoof", [0.35, 0.65, 0.55, 1.0], 0.85);
        let materials = vec![mat_stone.clone(), mat_copper.clone()];
        let sampler = HlodTextureColorSampler {
            thumbs: HashMap::new(),
            mr_metallic_avg: HashMap::new(),
        };

        let push_box_with_mat = |dst: &mut HlodBucketGeometry,
                                 mn: [f32; 3],
                                 mx: [f32; 3],
                                 mat: &SceneMaterial| {
            let pos = vec![
                [mn[0], mn[1], mn[2]],
                [mx[0], mn[1], mn[2]],
                [mx[0], mx[1], mn[2]],
                [mn[0], mx[1], mn[2]],
                [mn[0], mn[1], mx[2]],
                [mx[0], mn[1], mx[2]],
                [mx[0], mx[1], mx[2]],
                [mn[0], mx[1], mx[2]],
            ];
            let nrm = vec![[0.0, 1.0, 0.0]; 8];
            let uv = vec![[0.5, 0.5]; 8];
            let idx = vec![
                0, 2, 1, 0, 3, 2,
                4, 5, 6, 4, 6, 7,
                0, 1, 5, 0, 5, 4,
                1, 2, 6, 1, 6, 5,
                2, 3, 7, 2, 7, 6,
                3, 0, 4, 3, 4, 7,
            ];
            dst.push_mesh(&Mat4::IDENTITY, &pos, &nrm, &uv, &idx, mat, &sampler);
        };

        // L 形墙体带深凹角 + 挑檐遮挡（产生清晰明暗 AO 对比）+ 铜顶
        push_box_with_mat(&mut matte, [-4.0, 0.0, -4.0], [4.0, 0.5, 4.0], &mat_stone);
        push_box_with_mat(&mut matte, [-4.0, 0.0, -4.0], [-2.0, 6.0, 4.0], &mat_stone);
        push_box_with_mat(&mut matte, [-2.0, 0.0, -4.0], [4.0, 6.0, -2.0], &mat_stone);
        push_box_with_mat(&mut matte, [-2.0, 5.2, -2.0], [4.0, 6.0, 2.0], &mat_stone);
        push_box_with_mat(&mut metal, [-4.0, 6.0, -4.0], [4.0, 8.0, 0.0], &mat_copper);

        let (rm_matte, rm_metal, ao_grid) =
            remesh_hlod_cluster_surface_nets(&matte, &metal, Vec3::ZERO, 1200, 0.25);
        let (uv_matte, uv_metal, atlas_img, normal_img) = unwrap_and_bake_hlod_atlas(
            rm_matte.as_ref(),
            rm_metal.as_ref(),
            &matte,
            &metal,
            Vec3::ZERO,
            &materials,
            &sampler,
            ao_grid.as_ref(),
            Some(Vec3::new(0.4, 0.85, 0.3).normalize()),
            256,
        )
        .expect("atlas bake should succeed");

        let m = uv_matte.expect("matte asset present");
        let me = uv_metal.expect("metal asset present");
        assert!(m.colors.is_none() && me.colors.is_none(), "textured HLOD should omit vertex colors");
        assert!(!m.skip_tangents && !me.skip_tangents, "normal-mapped HLOD needs tangents");
        for uv in m.uvs.iter().chain(me.uvs.iter()) {
            assert!(
                uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0,
                "UV out of [0,1]: {uv:?}"
            );
        }

        let (mut min_lum, mut max_lum) = (255u32, 0u32);
        for p in atlas_img.pixels() {
            let lum = (p[0] as u32 + p[1] as u32 + p[2] as u32) / 3;
            min_lum = min_lum.min(lum);
            max_lum = max_lum.max(lum);
        }
        assert!(
            max_lum >= min_lum + 30,
            "baked atlas lacks AO / material contrast: min={min_lum}, max={max_lum}"
        );
        let avg_nz = normal_img.pixels().map(|p| p[2] as u64).sum::<u64>() as f64
            / (normal_img.width() as f64 * normal_img.height() as f64);
        assert!(
            avg_nz > 180.0,
            "baked HLOD tangent-space normal atlas should point outward (Z > 180), got {avg_nz:.1}"
        );

        // 验证 QEF 直角精度：独立正方体 remesh 后顶面外角高度严格贴合原始 8.0m（偏差 < 0.25m）
        let mut cube = HlodBucketGeometry::default();
        push_box_with_mat(&mut cube, [-2.0, 0.0, -2.0], [2.0, 8.0, 2.0], &mat_stone);
        let empty = HlodBucketGeometry::default();
        let (qef_cube, _, _qef_grid_opt) =
            remesh_hlod_cluster_surface_nets(&cube, &empty, Vec3::ZERO, 800, 0.25);
        let qef_asset = qef_cube.expect("qef cube remesh");
        let max_y = qef_asset
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (max_y - 8.0).abs() <= 0.25,
            "QEF vertex placement should preserve sharp cube roof corner at y=8.0, got {max_y:.3}"
        );

        // 验证宏观太阳自阴影：屋檐下方受光地面出现柔和阴影 (<0.9)，背光面保持 1.0 不二次压黑
        let g = ao_grid.expect("ao grid");
        let sun = Vec3::new(0.0, 1.0, 0.0);
        let shaded_floor =
            sample_voxel_sun_shadow_factor(&g, Vec3::new(1.0, 0.5, 0.0), Vec3::Y, sun);
        let unlit_back =
            sample_voxel_sun_shadow_factor(&g, Vec3::new(-4.0, 3.0, 0.0), Vec3::NEG_X, sun);
        assert!(
            shaded_floor < 0.90,
            "sun-facing floor under overhang should receive macro shadow (<0.9), got {shaded_floor:.3}"
        );
        assert!(
            (unlit_back - 1.0).abs() < 1e-4,
            "back-facing surface must stay 1.0 to avoid double-darkening, got {unlit_back:.3}"
        );
    }
}
