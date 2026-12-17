//! 场景级离线烘焙模块：
//! 1. 递归遍历 glTF 场景树，继承并解析 Blender 插件写入节点 `extras` 中的 Bevy 角标：
//!    - `MESHLET_STATIC`: 按 (chunk, material_id) 合并静态高模并构建 `.meshlet_mesh`
//!    - `MESHLET_DYN`:    保留局部坐标与独立节点，去重构建 `.meshlet_mesh`
//!    - `MESH3D_LOD`:     使用 `meshopt` 生成多级 LOD 并保存为 `.mesh3d_lod`
//!    - `MESH3D_TRANS`:   半透明件（玻璃/酒瓶），保存为 `.mesh3d_lod` 并附带剔除距离
//!    - `GAME_SPAWN`:     仅记录 Gameplay 标记点坐标与分组，不导出渲染网格
//!    - `GAME_COLLIDER`:  跳过渲染网格导出
//! 2. 自动兜底规则：若材质为 `Mask` / `Blend`（非 `Opaque`），即使未打标也会自动分流至 `Mesh3d` 分支。
//! 3. 提取 PBR 材质（含 `alpha_mode` / `alpha_cutoff`）、贴图与 `KHR_lights_punctual` 灯光，
//!    输出统一的 `<stem>.meshlet_scene.json` 清单。

use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use bevy_asset::saver::{AssetSaver, SavedAsset};
use bevy_asset::{AssetPath, RenderAssetUsages};
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use bevy_mesh::{Indices, Mesh, PrimitiveTopology};
use bevy_pbr::experimental::meshlet::{MeshletMesh, MeshletMeshBuildOptions, MeshletMeshSaver};
use bevy_tasks::{AsyncComputeTaskPool, ParallelSlice, ParallelSliceMut, TaskPool};
use meshopt::{simplify, simplify_sloppy, simplify_with_attributes_and_locks, SimplifyOptions, VertexDataAdapter};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::ao_baker::{bake_vertex_ao, AoBakeConfig, AoBvh, AoOccluderCollector};
use crate::gltf_stream::{ImageSourceRef, MeshViewCache, StreamingGltf};
use crate::hlod_baker::{
    bake_hlod_clusters_from_inputs, bake_hlod_from_manifest_with_manual,
    classify_hlod_stream_tier, decode_textures_rgba, is_hlod_ignored_placeholder,
    HlodBakeConfig, HlodInputMesh, HlodSharedGeometry, HlodTextureColorSampler, HlodTierKind,
    ManualHlodProxyInput, SceneHlodCluster,
};
use crate::lod_mesh::{
    build_mesh3d_lod_asset, build_mesh3d_lod_asset_with_options, compact_mesh3d_to_lod0,
    infer_lod_ratios_from_filename, load_mesh3d_lod0_geometry, load_mesh3d_lod_asset,
    parse_lod_distances, parse_lod_ratios, save_mesh3d_lod_asset, Mesh3dLodBuildOptions,
};
use crate::probe_baker::ProbeBakeConfig;
use crate::texture_export::SemanticTextureExporter;
use crate::vlm_baker::{
    bake_and_save_vlm_with_probes, build_alpha_mask_from_gltf_image,
    estimate_gltf_image_avg_linear_rgb, VlmAlphaMask, VlmBakeConfig, VlmMaterialInfo,
    VlmSceneCollector,
};

/// 内存异步写入适配器，实现 futures_io::AsyncWrite（供 Bevy AssetSaver 使用）
pub struct MemoryWriter(pub Vec<u8>);

impl futures_io::AsyncWrite for MemoryWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        self.0.extend_from_slice(buf);
        Poll::Ready(Ok(buf.len()))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_close(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

/// 多 Zone 光照分区条目（Scope A 分区热切换）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneLightingZone {
    pub id: String,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub vlm_file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irradiance_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irradiance_bounds_min: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irradiance_bounds_max: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irradiance_resolution: Option<[u32; 3]>,
}

/// 导出给渲染器的完整场景清单（`.meshlet_scene.json`）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshletSceneManifest {
    pub version: u32,
    pub source_file: String,
    pub materials: Vec<SceneMaterial>,
    pub meshlet_instances: Vec<SceneMeshletInstance>,
    pub mesh3d_instances: Vec<SceneMesh3dInstance>,
    pub lights: Vec<SceneLight>,
    pub gameplay_markers: Vec<SceneGameplayMarker>,
    pub skipped_non_opaque: Vec<SkippedPrimitiveInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_hdri: Option<SceneWorldHdri>,
    /// 离线烘焙的静态表面虚拟光照贴图文件（相对输出目录，如 `<stem>.vlm.bin`）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vlm_file: Option<String>,
    /// 一体化烘焙的 3D Irradiance Volume 探针 KTX2（相对输出目录，如 `<stem>.irradiance.ktx2`）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irradiance_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irradiance_bounds_min: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irradiance_bounds_max: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub irradiance_resolution: Option<[u32; 3]>,
    /// 多 Zone 分区光照描述（非空时覆盖单区烘焙与运行时热切换）
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lighting_zones: Vec<SceneLightingZone>,
    /// 区块合并 HLOD 远景集群（自动网格分格 + Blender 手工分组/Proxy 代理）
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hlod_clusters: Vec<SceneHlodCluster>,
}

fn default_hdri_strength() -> f32 {
    1.0
}

fn default_hdri_projection() -> String {
    "equirectangular".to_string()
}

/// 从 Blender World 提取的 HDRI 环境贴图配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneWorldHdri {
    pub image: String,
    #[serde(default = "default_hdri_strength")]
    pub strength: f32,
    #[serde(default)]
    pub yaw_degrees: f32,
    #[serde(default = "default_hdri_projection")]
    pub projection: String,
}

fn default_wrap_pair() -> [String; 2] {
    ["Repeat".to_string(), "Repeat".to_string()]
}

fn default_ior() -> f32 {
    1.5
}

fn default_reflectance() -> f32 {
    0.5
}

fn is_default_ior(v: &f32) -> bool {
    (*v - 1.5).abs() < 1e-4
}

fn is_default_reflectance(v: &f32) -> bool {
    (*v - 0.5).abs() < 1e-4
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// glTF `KHR_texture_transform` 导出的 2D UV 仿射变换参数
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SceneUvTransform {
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
}

/// PBR 材质描述（Meshlet 与 Mesh3d 实例共用此材质表）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneMaterial {
    pub id: u32,
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub alpha_mode: String,
    pub alpha_cutoff: f32,
    pub base_color_texture: Option<String>,
    pub normal_texture: Option<String>,
    pub metallic_roughness_texture: Option<String>,
    pub occlusion_texture: Option<String>,
    pub emissive_texture: Option<String>,
    pub double_sided: bool,
    /// 贴图 UV 寻址模式 [wrap_u, wrap_v]（"Repeat" / "MirroredRepeat" / "ClampToEdge"）
    #[serde(default = "default_wrap_pair")]
    pub wrap_mode: [String; 2],
    #[serde(default, skip_serializing_if = "is_false")]
    pub unlit: bool,
    #[serde(default = "default_ior", skip_serializing_if = "is_default_ior")]
    pub ior: f32,
    #[serde(default = "default_reflectance", skip_serializing_if = "is_default_reflectance")]
    pub reflectance: f32,
    #[serde(default, skip_serializing_if = "is_false")]
    pub flip_normal_map_y: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uv_transform: Option<SceneUvTransform>,
}

fn default_true() -> bool {
    true
}

/// Meshlet 实例描述
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneMeshletInstance {
    pub name: String,
    pub chunk: String,
    pub mesh: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proxy_mesh: Option<String>,
    pub material_id: u32,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub dynamic: bool,
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cull_dist: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hlod_group: Option<String>,
}

/// 标准 `Mesh3d` 多级 LOD 实例描述（植物/玻璃/半透明/剔除件）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneMesh3dInstance {
    pub name: String,
    pub chunk: String,
    pub tag: String,
    pub mesh: String,
    pub material_id: u32,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    /// 各级 LOD 切换/剔除距离上限（米），例如 [18.0, 45.0, 120.0]
    pub lod_distances: Vec<f32>,
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cull_dist: Option<f32>,
}

/// 从 glTF `KHR_lights_punctual` 提取的灯光描述
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneLight {
    pub name: String,
    pub kind: String,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: Option<f32>,
    pub inner_cone_angle: Option<f32>,
    pub outer_cone_angle: Option<f32>,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
}

/// Gameplay 标记点（如出生点、刷怪点）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneGameplayMarker {
    pub name: String,
    pub tag: String,
    pub spawn_group: String,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

/// 记录因拓扑异常等原因跳过的图元信息
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedPrimitiveInfo {
    pub node_name: String,
    pub mesh_name: String,
    pub alpha_mode: String,
    pub triangle_count: usize,
}

/// 从 glTF 节点 `extras` JSON 解析出的 Blender 角标（支持父节点向下继承）
#[derive(Debug, Clone)]
struct InheritedNodeTags {
    bevy_tag: String,
    chunk: String,
    lod_ratios: Option<String>,
    lod_dists: Option<String>,
    spawn_group: String,
    cast_shadows: bool,
    vlm_shadow: Option<bool>,
    vlm_occluder_only: bool,
    meshlet_foliage: bool,
    stream_tier: Option<String>,
    cull_dist: Option<f32>,
    hlod_group: Option<String>,
    hlod_dist: Option<f32>,
    hlod_tris: Option<usize>,
    hlod_exclude: bool,
}

impl Default for InheritedNodeTags {
    fn default() -> Self {
        Self {
            bevy_tag: "MESHLET_STATIC".to_string(),
            chunk: "main".to_string(),
            lod_ratios: None,
            lod_dists: None,
            spawn_group: "default".to_string(),
            cast_shadows: true,
            vlm_shadow: None,
            vlm_occluder_only: false,
            meshlet_foliage: false,
            stream_tier: None,
            cull_dist: None,
            hlod_group: None,
            hlod_dist: None,
            hlod_tris: None,
            hlod_exclude: false,
        }
    }
}

fn normalize_stream_tier(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "auto" => None,
        "landmark" => Some("Landmark".to_string()),
        "architecture" | "arch" => Some("Architecture".to_string()),
        "prop" => Some("Prop".to_string()),
        "small" => Some("Small".to_string()),
        "foliage" | "foliage_near" => Some("Foliage".to_string()),
        "foliage_far" => Some("Foliage_Far".to_string()),
        _ => Some(trimmed.to_string()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum StaticBatchVlmMode {
    Normal,
    OccluderOnly,
    Excluded,
}

/// 材质去重哈希键
#[derive(Hash, Eq, PartialEq, Clone)]
struct MaterialKey {
    base_color_bits: [u32; 4],
    metallic_bits: u32,
    roughness_bits: u32,
    emissive_bits: [u32; 3],
    alpha_mode: u8,
    alpha_cutoff_bits: u32,
    base_color_tex: Option<usize>,
    normal_tex: Option<usize>,
    mr_tex: Option<usize>,
    occlusion_tex: Option<usize>,
    emissive_tex: Option<usize>,
    double_sided: bool,
    wrap_mode_codes: [u8; 2],
    unlit: bool,
    ior_bits: u32,
    reflectance_bits: u32,
    uv_transform_bits: Option<[u32; 5]>,
    transmissive_blend: bool,
}

/// 静态合并几何体缓冲（按 `(chunk, material_id)` 聚合）
struct StaticBatch {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    tri_count: usize,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    cull_dist: Option<f32>,
    hlod_group: Option<String>,
    hlod_dist: Option<f32>,
    hlod_tris: Option<usize>,
    hlod_exclude: bool,
}

impl Default for StaticBatch {
    fn default() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
            tri_count: 0,
            aabb_min: [f32::INFINITY; 3],
            aabb_max: [f32::NEG_INFINITY; 3],
            cull_dist: None,
            hlod_group: None,
            hlod_dist: None,
            hlod_tris: None,
            hlod_exclude: false,
        }
    }
}

pub struct SceneExportOptions<'a> {
    pub input: &'a Path,
    pub out_dir: &'a Path,
    pub input_stem: &'a str,
    pub quantization: u8,
    pub merge_by_material: bool,
    pub dynamic_prefixes: &'a [String],
    pub export_textures: bool,
    pub max_texture_size: u32,
    pub max_normal_size: u32,
    pub max_orm_size: u32,
    /// 是否将分离的 Occlusion 与 MetallicRoughness 自动打包为单张标准 ORM 贴图
    pub pack_orm: bool,
    /// 空间自动分块网格尺寸（米，0 表示不启用空间切分）
    pub grid_size: f32,
    /// 单个静态 Meshlet 批次最大三角形数（0 表示不限）
    pub max_batch_tris: usize,
    /// 同一图元出现 >= N 次时自动走局部实例化复用（0 表示禁用）
    pub auto_instance_min: usize,
    /// 静态逐顶点 AO 烘焙参数
    pub ao: AoBakeConfig,
    /// 全局静态逐顶点 AO 代理三角面上限（0 表示不限）
    pub ao_max_tris: usize,
    /// 静态表面虚拟光照贴图（VLM）离线烘焙参数
    pub vlm: VlmBakeConfig,
    /// 允许显式 MESH3D_LOD 保留 glTF AlphaMode::Blend（默认自动转为 Mask）
    pub lod_keep_blend: bool,
    /// 仅离线烘焙静态表面虚拟光照贴图 (.vlm.bin)，跳过贴图导出、逐顶点 AO 与 Meshlet/LOD 网格构建
    pub vlm_only: bool,
    /// 全局启用植被/离散叶片 Meshlet 构建模式（也可由节点 extras bevy_foliage=true 逐物体触发）
    pub foliage_meshlet: bool,
    /// 3D Irradiance 探针烘焙参数
    pub probes: ProbeBakeConfig,
    /// 可选世界空间 AABB 裁剪盒
    pub crop_aabb: Option<([f32; 3], [f32; 3])>,
    pub filter_node_regexes: &'a [Regex],
    pub skip_node_regexes: &'a [Regex],
    pub skip_mesh_regexes: &'a [Regex],
    pub presimplify_ratio: Option<f32>,
    pub presimplify_rules: &'a [(Regex, f32)],
    /// 近景高精度加成规则 (REGEX, 单图元三角数上限, 绝对误差上限(米))：命中的图元使用更大的面数预算与更紧的简化误差
    pub detail_boost_rules: &'a [(Regex, usize, f32)],
    pub max_prim_tris: usize,
    pub proxy_max_tris: usize,
    pub rebuild_proxies: bool,
    pub proxy_boost_rules: &'a [(Regex, usize)],
    pub proxy_boost_only: bool,
    pub zone_filter: &'a [String],
    pub resume: bool,
    pub zone_size: f32,
    pub zone_overlap: f32,
    pub vlm_max_tris: usize,
    pub hdri_override: Option<&'a Path>,
    pub hdri_strength: f32,
    pub hdri_yaw: f32,
    pub sun_dir: Option<[f32; 3]>,
    pub sun_color: Option<[f32; 3]>,
    pub sun_illuminance: Option<f32>,
    pub foliage_lod_dists: Option<&'a [f32]>,
    pub hlod: HlodBakeConfig,
}

#[derive(Clone)]
struct VlmUniqueGeometry {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Option<Vec<[f32; 2]>>,
    indices: Vec<u32>,
}

#[derive(Clone)]
struct VlmPlacement {
    geom: Arc<VlmUniqueGeometry>,
    world: Option<Mat4>,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    mat_info: VlmMaterialInfo,
    uv_tf: Option<SceneUvTransform>,
    alpha_mask_id: u32,
    alpha_cutoff: f32,
    occluder_only: bool,
    transmission_pass_prob: f32,
}

enum PendingAssetJob {
    Meshlet {
        abs_path: PathBuf,
        build_detail: bool,
        proxy_target: Option<(PathBuf, usize)>,
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        indices: Vec<u32>,
        quant: u8,
        foliage_mode: bool,
        bake_ao: bool,
        ao_cfg: AoBakeConfig,
        precomputed_ao: Option<Vec<f32>>,
        debug_name: String,
    },
    Mesh3d {
        abs_path: PathBuf,
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        indices: Vec<u32>,
        ratios: Vec<f32>,
        debug_name: String,
    },
}

#[derive(Clone)]
struct CachedPrimGeom {
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

struct PendingStaticMergeJob {
    node_name: String,
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    active_worlds: Vec<Mat4>,
    is_foliage: bool,
    can_use_fast_sloppy: bool,
    rule_ratio: Option<f32>,
    effective_max_prim: Option<usize>,
    simplify_profile: SimplifyProfile,
    chunk_tag: String,
    stream_tier: Option<String>,
    mat_id: u32,
    cast_shadows: bool,
    batch_vlm_mode: StaticBatchVlmMode,
    cull_dist: Option<f32>,
    hlod_group: Option<String>,
    hlod_dist: Option<f32>,
    hlod_tris: Option<usize>,
    hlod_exclude: bool,
}

struct ProcessedStaticMerge {
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    local_center: Vec3,
    removed_deg: usize,
    did_simplify: bool,
    warn_msg: Option<String>,
    active_worlds: Vec<Mat4>,
    is_foliage: bool,
    chunk_tag: String,
    stream_tier: Option<String>,
    mat_id: u32,
    cast_shadows: bool,
    batch_vlm_mode: StaticBatchVlmMode,
    cull_dist: Option<f32>,
    hlod_group: Option<String>,
    hlod_dist: Option<f32>,
    hlod_tris: Option<usize>,
    hlod_exclude: bool,
}

type StaticBatchGroupKey = (String, Option<String>, u32, bool, StaticBatchVlmMode, bool);
type StaticBatchKey = (String, Option<String>, u32, bool, StaticBatchVlmMode, bool, usize);

struct SceneContext<'a> {
    gltf: &'a StreamingGltf,
    mesh_cache: MeshViewCache,
    prim_geom_cache: HashMap<(usize, usize, bool, u32), Arc<CachedPrimGeom>>,
    prim_geom_cache_tris: usize,
    tex_exporter: SemanticTextureExporter<'a>,
    image_avg_cache: HashMap<usize, Option<[f32; 3]>>,
    options: &'a SceneExportOptions<'a>,
    prim_usage_counts: HashMap<(usize, usize), usize>,
    material_map: HashMap<MaterialKey, u32>,
    materials: Vec<SceneMaterial>,
    vlm_materials: Vec<VlmMaterialInfo>,
    alpha_mask_cache: HashMap<(usize, u8, u8), Option<u32>>,
    vlm_alpha_masks: Vec<VlmAlphaMask>,
    vlm_unique_geoms: HashMap<(usize, usize, bool), Arc<VlmUniqueGeometry>>,
    vlm_placements: Vec<VlmPlacement>,
    pending_jobs: Vec<PendingAssetJob>,
    pending_static_merges: Vec<PendingStaticMergeJob>,
    pending_static_merge_tris: usize,
    /// 当前活跃静态批次序号：Key = (chunk_id, material_id, cast_shadows, vlm_mode, foliage_mode)
    active_batch_seq: HashMap<StaticBatchGroupKey, usize>,
    /// 静态 Meshlet 合并池：Key = (chunk_id, material_id, cast_shadows, vlm_mode, foliage_mode, batch_seq)
    static_batches: HashMap<StaticBatchKey, StaticBatch>,
    /// 独立/动态 Meshlet 资产去重缓存：Key = (mesh_index, prim_index, foliage_mode), Value = (detail_rel, proxy_rel, aabb_min, aabb_max)
    dynamic_assets_cache: HashMap<(usize, usize, bool), (String, Option<String>, [f32; 3], [f32; 3])>,
    dynamic_instances: Vec<SceneMeshletInstance>,
    /// 标准 Mesh3d LOD 资产去重缓存：Key = (mesh_index, prim_index, ratios_signature)，Value = (rel_path, aabb_min, aabb_max, local_center)
    mesh3d_assets_cache: HashMap<(usize, usize, String), (String, [f32; 3], [f32; 3], [f32; 3])>,
    mesh3d_instances: Vec<SceneMesh3dInstance>,
    hlod_inputs: Vec<HlodInputMesh>,
    manual_hlod_proxies: Vec<ManualHlodProxyInput>,
    hlod_allowed_tiers: std::collections::HashSet<HlodTierKind>,
    lights: Vec<SceneLight>,
    gameplay_markers: Vec<SceneGameplayMarker>,
    skipped_non_opaque: Vec<SkippedPrimitiveInfo>,
    total_nodes_visited: usize,
    total_primitives_merged: usize,
    auto_instanced_count: usize,
    collider_skipped_count: usize,
    degenerate_tris_removed: usize,
    degenerate_prims_skipped: usize,
    crop_skipped_prims: usize,
    resumed_assets_skipped: usize,
    presimplified_prims: usize,
    vlm_alpha_mask_prims: usize,
    vlm_opaque_occluder_prims: usize,
    vlm_excluded_foliage_prims: usize,
    foliage_meshlet_assets: usize,
    last_progress_log: Instant,
}

#[inline]
fn already_exists_non_empty(path: &Path, resume: bool) -> bool {
    resume
        && path
            .metadata()
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false)
}

fn compact_indexed_mesh(
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
) -> (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>, Vec<[f32; 2]>, Vec<u32>) {
    let mut remap = vec![u32::MAX; positions.len()];
    let mut new_pos = Vec::new();
    let mut new_norm = normals.as_ref().map(|_| Vec::new());
    let mut new_uv = Vec::new();
    let mut new_idx = Vec::with_capacity(indices.len());

    for &old_i in &indices {
        let oi = old_i as usize;
        let ni = if remap[oi] != u32::MAX {
            remap[oi]
        } else {
            let assigned = new_pos.len() as u32;
            remap[oi] = assigned;
            new_pos.push(positions[oi]);
            if let (Some(src_n), Some(dst_n)) = (&normals, &mut new_norm) {
                dst_n.push(src_n[oi]);
            }
            new_uv.push(uvs[oi]);
            assigned
        };
        new_idx.push(ni);
    }

    (new_pos, new_norm, new_uv, new_idx)
}

/// 修复简化后可能残留的跨硬边错位法线：若三角形角点法线与真实几何面法线夹角 > ~69.5° (`dot < 0.35`)，
/// 分裂该角点并对齐至三角形几何面法线，从数学上杜绝地板放射黑纹与穹顶黑白锯齿块。
fn repair_corrupted_normals(
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    uvs: &mut Vec<[f32; 2]>,
    indices: &mut [u32],
) {
    if normals.len() != positions.len() || uvs.len() != positions.len() {
        return;
    }
    for tri in indices.chunks_exact_mut(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let cross = (p1 - p0).cross(p2 - p0);
        if cross.length_squared() <= 1e-16 {
            continue;
        }
        let gn = cross.normalize();
        for slot in tri.iter_mut() {
            let idx = *slot as usize;
            let vn = Vec3::from_array(normals[idx]).normalize_or(gn);
            if vn.dot(gn) < 0.35 {
                let new_idx = positions.len() as u32;
                positions.push(positions[idx]);
                normals.push(gn.to_array());
                uvs.push(uvs[idx]);
                *slot = new_idx;
            }
        }
    }
}

/// 预简化误差档位
#[derive(Clone, Copy, Debug, PartialEq)]
enum SimplifyProfile {
    /// 默认细节层：Pass1 `0.010*unit_scale`、Pass2 `0.024*unit_scale`(Permissive)
    Standard,
    /// 近景高精加成：绝对误差上限(米)，且不启用 Permissive，避免细铁艺/雕刻被合并削薄
    Tight(f32),
    /// 远景代理层：显著放宽误差上限，使面数能真正降到目标，而不是被细节层的误差上限卡住
    Proxy,
}

fn presimplify_geometry(
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    target_tris: usize,
    allow_sloppy_fallback: bool,
    profile: SimplifyProfile,
) -> (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>, Vec<[f32; 2]>, Vec<u32>, bool) {
    let cur_tris = indices.len() / 3;
    if target_tris >= cur_tris || cur_tris < 16 || positions.is_empty() {
        return (positions, normals, uvs, indices, false);
    }

    let pos_bytes: &[u8] = bytemuck::cast_slice(&positions);
    let Ok(vertex_adapter) = VertexDataAdapter::new(pos_bytes, std::mem::size_of::<[f32; 3]>(), 0)
    else {
        return (positions, normals, uvs, indices, false);
    };

    let resolved_normals = ensure_local_normals(&positions, normals.as_deref(), &indices);
    let mut attrs: Vec<[f32; 5]> = Vec::with_capacity(positions.len());
    let mut p_min = [f32::INFINITY; 3];
    let mut p_max = [f32::NEG_INFINITY; 3];
    let mut uv_min = [f32::INFINITY; 2];
    let mut uv_max = [f32::NEG_INFINITY; 2];
    for i in 0..positions.len() {
        let p = positions[i];
        for c in 0..3 {
            p_min[c] = p_min[c].min(p[c]);
            p_max[c] = p_max[c].max(p[c]);
        }
        let n = resolved_normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
        let uv = uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        if uv[0].is_finite() && uv[1].is_finite() {
            uv_min[0] = uv_min[0].min(uv[0]);
            uv_min[1] = uv_min[1].min(uv[1]);
            uv_max[0] = uv_max[0].max(uv[0]);
            uv_max[1] = uv_max[1].max(uv[1]);
        }
        attrs.push([n[0], n[1], n[2], uv[0], uv[1]]);
    }
    let attr_floats: &[f32] = bytemuck::cast_slice(&attrs);
    let attr_stride = std::mem::size_of::<[f32; 5]>();
    let locks = vec![false; positions.len()];

    let dx = (p_max[0] - p_min[0]).max(0.0);
    let dy = (p_max[1] - p_min[1]).max(0.0);
    let dz = (p_max[2] - p_min[2]).max(0.0);
    let diag = (dx * dx + dy * dy + dz * dz).sqrt();
    let unit_scale = if diag.is_finite() && diag > 1e-4 {
        (diag / 8.0).clamp(0.25, 4.0)
    } else {
        1.0
    };
    let uv_span_u = (uv_max[0] - uv_min[0]).max(0.0);
    let uv_span_v = (uv_max[1] - uv_min[1]).max(0.0);
    let uv_span = if uv_span_u.is_finite() && uv_span_v.is_finite() {
        uv_span_u.max(uv_span_v).max(1.0)
    } else {
        1.0
    };

    let target_indices = (target_tris.max(8) * 3).min(indices.len());
    let (pass1_error, pass2_error, allow_pass2) = match profile {
        SimplifyProfile::Standard => (0.010 * unit_scale, 0.024 * unit_scale, true),
        SimplifyProfile::Tight(abs_err) => {
            let e = abs_err.clamp(0.0005, 0.010 * unit_scale.max(0.25));
            (e, e, false)
        }
        SimplifyProfile::Proxy => (0.060 * unit_scale, 0.160 * unit_scale, true),
    };
    if allow_sloppy_fallback {
        // 植物/草地/藤蔓由大量离散 3D 叶片组成，严禁使用会跨叶焊接产生锯齿折纸的 simplify_sloppy！
        // 先做一轮严格保边界、不跨岛的拓扑简化，仍超标时改用连通分量空间抽稀（保留每片叶子的完整几何轮廓）。
        let s = simplify_with_attributes_and_locks(
            &indices,
            &vertex_adapter,
            attr_floats,
            &[0.6, 0.6, 0.6, 1.0, 1.0],
            attr_stride,
            &locks,
            target_indices,
            0.03 * unit_scale,
            SimplifyOptions::LockBorder | SimplifyOptions::ErrorAbsolute,
            None,
        );
        let did_topo = s.len() >= 12 && s.len() < indices.len();
        let chosen_indices = if did_topo { s } else { indices };
        let (cp, cn, cu, ci) =
            compact_indexed_mesh(positions, Some(resolved_normals), uvs, chosen_indices);
        let cur_after_topo = ci.len() / 3;
        if cur_after_topo > target_tris.saturating_mul(11) / 10 {
            let (dp, dn, du, di, did_decimate) =
                decimate_foliage_components(cp, cn, cu, ci, target_tris);
            let dn_vec = dn.unwrap_or_else(|| ensure_local_normals(&dp, None, &di));
            return (dp, Some(dn_vec), du, di, did_topo || did_decimate);
        }
        let cn_vec = cn.unwrap_or_else(|| ensure_local_normals(&cp, None, &ci));
        return (cp, Some(cn_vec), cu, ci, did_topo);
    }

    let simplified = if profile == SimplifyProfile::Proxy {
        // 按几何包围盒对角线与 UV 跨度自适应归一化 UV 权重：
        // 既防止 [-8, 10] 平铺/UDIM UV 锁死减面，又始终保持 uv_w > 0 以激活 meshopt 内部的 Kind_Seam UV 接缝保护，严禁跨 UV 岛拉丝或 sloppy 破洞。
        let uv_norm = (diag.max(0.5) / uv_span).clamp(0.03, 1.0);
        let uv_w1 = (0.50 * uv_norm).max(0.04);
        let uv_w2 = (0.28 * uv_norm).max(0.025);
        let err1 = (0.045 * unit_scale).clamp(0.015, 0.08);
        let err2 = (0.12 * unit_scale).clamp(0.04, 0.14);
        let mut s = simplify_with_attributes_and_locks(
            &indices,
            &vertex_adapter,
            attr_floats,
            &[0.40, 0.40, 0.40, uv_w1, uv_w1],
            attr_stride,
            &locks,
            target_indices,
            err1,
            SimplifyOptions::LockBorder | SimplifyOptions::ErrorAbsolute,
            None,
        );
        if s.len() < 12 || s.len() > target_indices.saturating_mul(13) / 10 {
            let s2 = simplify_with_attributes_and_locks(
                &indices,
                &vertex_adapter,
                attr_floats,
                &[0.22, 0.22, 0.22, uv_w2, uv_w2],
                attr_stride,
                &locks,
                target_indices,
                err2,
                SimplifyOptions::LockBorder
                    | SimplifyOptions::Permissive
                    | SimplifyOptions::ErrorAbsolute,
                None,
            );
            if s2.len() >= 12 && (s.len() < 12 || s2.len() < s.len()) {
                s = s2;
            }
        }
        // Stage 3: 先在保留 >= 88% 主体表面积的前提下剥离零碎高密雕花/栏杆微岛，
        // 若仍超出目标 1.8x 再做一次有界开放边（仍保 UV 接缝）简化，避免 25-45cm 墙体撕裂与 3-14.6MB 代理膨胀
        if s.len() < 12 || s.len() > target_indices.saturating_mul(9) / 5 {
            if s.len() >= 12 {
                let pruned = prune_proxy_micro_components(
                    &positions,
                    &s,
                    (target_tris * 3 / 2).max(12),
                    0.88,
                );
                if pruned.len() >= 12 && pruned.len() < s.len() {
                    s = pruned;
                }
            }
            if s.len() < 12 || s.len() > target_indices.saturating_mul(2) {
                let err3 = (0.16 * unit_scale).clamp(0.05, 0.18);
                let src3: &[u32] = if s.len() >= 12 { &s } else { &indices };
                let s3 = simplify_with_attributes_and_locks(
                    src3,
                    &vertex_adapter,
                    attr_floats,
                    &[0.16, 0.16, 0.16, uv_w2, uv_w2],
                    attr_stride,
                    &locks,
                    target_indices,
                    err3,
                    SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
                    None,
                );
                if s3.len() >= 12 && (s.len() < 12 || s3.len() < s.len()) {
                    s = s3;
                }
            }
        }
        // Stage 4: Proxy 硬三角面上限（最高 18K），防止极端雕花/喷泉栅格产生 >3MB 伴随代理挤爆 Base 820MB
        let hard_proxy_tris = target_tris
            .saturating_mul(5)
            .div_ceil(2)
            .max(target_tris + 1_500)
            .min(18_000);
        if s.len() >= 12 && s.len() / 3 > hard_proxy_tris {
            let err4 = (0.28 * unit_scale).clamp(0.10, 0.30);
            let s4 = simplify_with_attributes_and_locks(
                &s,
                &vertex_adapter,
                attr_floats,
                &[0.12, 0.12, 0.12, uv_w2, uv_w2],
                attr_stride,
                &locks,
                hard_proxy_tris * 3,
                err4,
                SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
                None,
            );
            if s4.len() >= 12 && s4.len() < s.len() {
                s = s4;
            }
            if s.len() / 3 > hard_proxy_tris {
                // 若大量平铺 UV 接缝锁死属性简化（导致 2~5MB 肥胖静态合批 Proxy），解除 UV 锁做一次无穿孔拓扑简化
                let s4_geom = simplify(
                    &s,
                    &vertex_adapter,
                    hard_proxy_tris * 3,
                    err4,
                    SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
                    None,
                );
                if s4_geom.len() >= 12 && s4_geom.len() < s.len() {
                    s = s4_geom;
                }
            }
            if s.len() / 3 > hard_proxy_tris {
                let pruned_hard =
                    prune_proxy_micro_components(&positions, &s, hard_proxy_tris, 0.85);
                if pruned_hard.len() >= 12 && pruned_hard.len() < s.len() {
                    s = pruned_hard;
                }
            }
        }
        s
    } else {
        // Pass 1: 严格禁止 Permissive（严防跨硬边倒角吞并法线），LockBorder + ErrorAbsolute (10 mm * unit_scale)
        // 注意：不可叠加 SimplifyOptions::Regularize，否则 meshopt 的 0.1 球形点权重会给完全平坦地砖附加 0.30*edge_len 误差导致 >3.5cm 网格拒绝简化。
        let mut s = simplify_with_attributes_and_locks(
            &indices,
            &vertex_adapter,
            attr_floats,
            &[0.8, 0.8, 0.8, 1.2, 1.2],
            attr_stride,
            &locks,
            target_indices,
            pass1_error,
            SimplifyOptions::LockBorder | SimplifyOptions::ErrorAbsolute,
            None,
        );
        // Pass 2: 仅当仍明显高于目标面数时允许 Permissive 跨多片小接缝，并维持强法线权重与 ErrorAbsolute (24 mm * unit_scale)
        if allow_pass2 && (s.len() < 12 || s.len() > target_indices.saturating_mul(4) / 3) {
            let s2 = simplify_with_attributes_and_locks(
                &indices,
                &vertex_adapter,
                attr_floats,
                &[0.9, 0.9, 0.9, 1.0, 1.0],
                attr_stride,
                &locks,
                target_indices,
                pass2_error,
                SimplifyOptions::LockBorder
                    | SimplifyOptions::Permissive
                    | SimplifyOptions::ErrorAbsolute,
                None,
            );
            if s2.len() >= 12 && (s.len() < 12 || s2.len() < s.len()) {
                s = s2;
            }
        }
        s
    };

    if simplified.len() < 3 || simplified.len() >= indices.len() {
        return (positions, Some(resolved_normals), uvs, indices, false);
    }
    let (mut cp, cn, mut cu, mut ci) =
        compact_indexed_mesh(positions, Some(resolved_normals), uvs, simplified);
    let mut cn_vec = cn.unwrap_or_else(|| ensure_local_normals(&cp, None, &ci));
    repair_corrupted_normals(&mut cp, &mut cn_vec, &mut cu, &mut ci);
    (cp, Some(cn_vec), cu, ci, true)
}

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
fn morton_3d_10bit(x: u32, y: u32, z: u32) -> u32 {
    (spread_bits_10(x) << 2) | (spread_bits_10(y) << 1) | spread_bits_10(z)
}

fn dsu_find(parent: &mut [u32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        let gp = parent[parent[x] as usize];
        parent[x] = gp;
        x = parent[x] as usize;
    }
    x
}

fn dsu_union(parent: &mut [u32], a: usize, b: usize) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra as u32;
        } else {
            parent[ra] = rb as u32;
        }
    }
}

/// 按连通岛表面积降序剥离装饰性零碎微岛（如高密栅栏倒刺、铆钉、浮雕碎块），
/// 严格保证主墙体/主结构壳体完整留存且留存总面积 >= `min_keep_area_ratio`。
fn prune_proxy_micro_components(
    positions: &[[f32; 3]],
    indices: &[u32],
    target_tris: usize,
    min_keep_area_ratio: f32,
) -> Vec<u32> {
    let vert_count = positions.len();
    let tri_count = indices.len() / 3;
    if tri_count <= target_tris || tri_count <= 4 || vert_count == 0 {
        return indices.to_vec();
    }

    let mut parent: Vec<u32> = (0..vert_count as u32).collect();
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < vert_count && i1 < vert_count && i2 < vert_count {
            dsu_union(&mut parent, i0, i1);
            dsu_union(&mut parent, i0, i2);
        }
    }

    let mut spatial_anchor: HashMap<[i64; 3], usize> = HashMap::with_capacity(vert_count);
    for (vi, p) in positions.iter().enumerate() {
        let key = [
            (p[0] * 10_000.0).round() as i64,
            (p[1] * 10_000.0).round() as i64,
            (p[2] * 10_000.0).round() as i64,
        ];
        if let Some(&first_vi) = spatial_anchor.get(&key) {
            dsu_union(&mut parent, first_vi, vi);
        } else {
            spatial_anchor.insert(key, vi);
        }
    }

    struct ProxyComp {
        tris: Vec<[u32; 3]>,
        area: f64,
    }
    let mut comp_map: HashMap<usize, ProxyComp> = HashMap::new();
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
            continue;
        }
        let root = dsu_find(&mut parent, i0);
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let area = 0.5 * (p1 - p0).cross(p2 - p0).length() as f64;
        let entry = comp_map.entry(root).or_insert_with(|| ProxyComp {
            tris: Vec::new(),
            area: 0.0,
        });
        entry.tris.push([tri[0], tri[1], tri[2]]);
        if area.is_finite() {
            entry.area += area;
        }
    }

    if comp_map.len() <= 1 {
        return indices.to_vec();
    }

    let mut comps: Vec<ProxyComp> = comp_map.into_values().collect();
    let orig_area: f64 = comps.iter().map(|c| c.area).sum();
    if orig_area <= 1e-9 {
        return indices.to_vec();
    }

    // 主壳体按面积降序排前，零碎高密装饰小岛排尾
    comps.sort_by(|a, b| {
        b.area
            .total_cmp(&a.area)
            .then_with(|| b.tris.len().cmp(&a.tris.len()))
    });

    // 仅允许剥离物理面积 <= 0.04 m^2（约 20cm x 20cm）的真正微碎饰件，且严守总面积保留下限，
    // 严禁对模块化石砖/拱顶藻井批量删块导致“瑞士奶酪”孔洞。
    const MAX_PRUNABLE_ISLAND_AREA_M2: f64 = 0.04;
    let min_keep_area = orig_area * (min_keep_area_ratio as f64);
    let mut total_tris: usize = comps.iter().map(|c| c.tris.len()).sum();
    let mut kept_area = orig_area;
    while comps.len() > 1 && total_tris > target_tris {
        let Some(tail) = comps.last() else {
            break;
        };
        if tail.area <= MAX_PRUNABLE_ISLAND_AREA_M2 && (kept_area - tail.area) >= min_keep_area {
            if let Some(dropped) = comps.pop() {
                total_tris = total_tris.saturating_sub(dropped.tris.len());
                kept_area -= dropped.area;
            }
        } else {
            break;
        }
    }

    let mut out = Vec::with_capacity(total_tris * 3);
    for c in comps {
        for t in c.tris {
            out.extend_from_slice(&t);
        }
    }
    if out.len() < 3 {
        indices.to_vec()
    } else {
        out
    }
}

/// 面向离散 3D 植物叶片（草地/花墙/藤蔓）的空间均匀连通分量抽稀算法：
/// 将拓扑连通（含硬边/UV拆分同位顶点）的单个叶片视作不可分割的原子岛，
/// 按质心 3D Morton Z-order 排序后确定性均匀抽取目标面数，并对留存叶片做微幅体积补偿放大，
/// 从数学上杜绝 `simplify_sloppy` 跨叶焊接造成的“尖刺折纸”畸变。
fn decimate_foliage_components(
    mut positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    target_tris: usize,
) -> (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>, Vec<[f32; 2]>, Vec<u32>, bool) {
    let vert_count = positions.len();
    let tri_count = indices.len() / 3;
    if target_tris >= tri_count || tri_count < 16 || vert_count == 0 {
        return (positions, normals, uvs, indices, false);
    }

    let mut parent: Vec<u32> = (0..vert_count as u32).collect();
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < vert_count && i1 < vert_count && i2 < vert_count {
            dsu_union(&mut parent, i0, i1);
            dsu_union(&mut parent, i0, i2);
        }
    }

    // 按量化空间坐标合并硬边/UV接缝拆分的同叶顶点（仅分组，绝不改变几何坐标或焊接跨叶间隙）
    let mut spatial_anchor: HashMap<[i64; 3], usize> = HashMap::with_capacity(vert_count);
    for (vi, p) in positions.iter().enumerate() {
        let key = [
            (p[0] * 10_000.0).round() as i64,
            (p[1] * 10_000.0).round() as i64,
            (p[2] * 10_000.0).round() as i64,
        ];
        if let Some(&first_vi) = spatial_anchor.get(&key) {
            dsu_union(&mut parent, first_vi, vi);
        } else {
            spatial_anchor.insert(key, vi);
        }
    }

    struct LeafComp {
        tris: Vec<[u32; 3]>,
        centroid: Vec3,
    }
    let mut comp_map: HashMap<usize, (Vec<[u32; 3]>, Vec3)> = HashMap::new();
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
            continue;
        }
        let root = dsu_find(&mut parent, i0);
        let c_sum = Vec3::from_array(positions[i0])
            + Vec3::from_array(positions[i1])
            + Vec3::from_array(positions[i2]);
        let entry = comp_map.entry(root).or_insert_with(|| (Vec::new(), Vec3::ZERO));
        entry.0.push([tri[0], tri[1], tri[2]]);
        entry.1 += c_sum;
    }

    if comp_map.len() < 4 {
        return (positions, normals, uvs, indices, false);
    }

    let mut comps: Vec<LeafComp> = Vec::with_capacity(comp_map.len());
    let mut c_min = Vec3::splat(f32::INFINITY);
    let mut c_max = Vec3::splat(f32::NEG_INFINITY);
    for (_, (tris, pos_sum)) in comp_map {
        let denom = (tris.len() * 3).max(1) as f32;
        let centroid = pos_sum / denom;
        c_min = c_min.min(centroid);
        c_max = c_max.max(centroid);
        comps.push(LeafComp { tris, centroid });
    }

    let span = (c_max - c_min).max(Vec3::splat(1e-4));
    let mut order: Vec<(u32, usize)> = comps
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let norm = ((c.centroid - c_min) / span).clamp(Vec3::ZERO, Vec3::ONE) * 1023.0;
            let code = morton_3d_10bit(norm.x as u32, norm.y as u32, norm.z as u32);
            (code, idx)
        })
        .collect();
    order.sort_by(|a, b| {
        a.0.cmp(&b.0).then_with(|| {
            let ca = comps[a.1].centroid;
            let cb = comps[b.1].centroid;
            ca.x.total_cmp(&cb.x)
                .then_with(|| ca.z.total_cmp(&cb.z))
                .then_with(|| ca.y.total_cmp(&cb.y))
        })
    });

    let keep_ratio = (target_tris as f64 / tri_count as f64).clamp(0.02, 1.0);
    let leaf_scale = (1.0f32 / (keep_ratio as f32)).powf(0.45).clamp(1.0, 2.25);
    let mut acc = 0.5f64;
    let mut kept_indices_flag = vec![false; comps.len()];
    let mut kept_any = false;
    for &(_, comp_idx) in &order {
        acc += keep_ratio;
        if acc >= 1.0 {
            acc -= 1.0;
            kept_indices_flag[comp_idx] = true;
            kept_any = true;
        }
    }
    if !kept_any && let Some(&(_, first_idx)) = order.first() {
        kept_indices_flag[first_idx] = true;
    }

    let mut scaled_verts = vec![false; vert_count];
    let mut new_indices = Vec::with_capacity(target_tris.saturating_mul(3));
    for (comp_idx, comp) in comps.iter().enumerate() {
        if !kept_indices_flag[comp_idx] {
            continue;
        }
        let centroid = comp.centroid;
        let scale_this_comp = leaf_scale > 1.001 && comp.tris.len() < 120;
        for tri in &comp.tris {
            for &vi_u32 in tri {
                let vi = vi_u32 as usize;
                if scale_this_comp && !scaled_verts[vi] {
                    scaled_verts[vi] = true;
                    let p = Vec3::from_array(positions[vi]);
                    positions[vi] = (centroid + (p - centroid) * leaf_scale).to_array();
                }
                new_indices.push(vi_u32);
            }
        }
    }

    if new_indices.len() < 3 || new_indices.len() >= indices.len() {
        return (positions, normals, uvs, indices, false);
    }

    let (cp, cn, cu, ci) = compact_indexed_mesh(positions, normals, uvs, new_indices);
    (cp, cn, cu, ci, true)
}

/// 按批次世界尺寸与原始三角数自适应分配伴随代理面数：小件降载、大建筑/墙柱批次保持足够轮廓与 UV 结构避免近景破片。
pub(crate) fn compute_adaptive_proxy_tris(
    base_proxy_tris: usize,
    orig_tris: usize,
    world_diag: f32,
    is_merged_batch: bool,
) -> usize {
    if base_proxy_tris == 0 || orig_tris <= base_proxy_tris {
        return base_proxy_tris;
    }
    if !is_merged_batch && world_diag < 2.5 {
        return (base_proxy_tris / 2).max(1_200);
    }
    if !is_merged_batch && world_diag < 6.0 {
        return (base_proxy_tris * 3 / 4).max(2_000);
    }
    let size_mult = (world_diag / 8.0).clamp(0.85, 1.60);
    let density_mult = if orig_tris > 60_000 { 1.15 } else { 1.0 };
    let scaled = ((base_proxy_tris as f32) * size_mult * density_mult).round() as usize;
    let hard_cap = (base_proxy_tris.saturating_mul(2))
        .min(9_000)
        .max(base_proxy_tris);
    let min_cap = (base_proxy_tris * 3 / 4).max(1_500);
    scaled.clamp(min_cap, hard_cap)
}

/// 在通用伴随代理面数基础上，为大型乔木/灌木树冠植被以及高密浮雕建筑件（如拱券/柱身）提供保底面数，
/// 避免远看树冠成碎点或中景镂空浮雕拱券被压成 4%~6% 筛子。
pub(crate) fn compute_adaptive_proxy_tris_for_kind(
    base_proxy_tris: usize,
    orig_tris: usize,
    world_diag: f32,
    is_merged_batch: bool,
    is_foliage: bool,
) -> usize {
    let base = compute_adaptive_proxy_tris(base_proxy_tris, orig_tris, world_diag, is_merged_batch);
    if base == 0 || orig_tris <= base {
        return base;
    }
    if is_foliage {
        if world_diag >= 3.5 {
            let floor = (base_proxy_tris.saturating_mul(3) / 2).clamp(6_500, 9_500);
            base.max(floor).min(orig_tris)
        } else if world_diag >= 1.8 {
            let floor = base_proxy_tris.clamp(4_000, 7_000);
            base.max(floor).min(orig_tris)
        } else {
            base
        }
    } else if orig_tris >= 40_000 {
        let min_ratio_tris = ((orig_tris as f32) * 0.12).round() as usize;
        let dense_floor = min_ratio_tris.clamp(6_000, 11_000).min(orig_tris);
        base.max(dense_floor)
    } else {
        base
    }
}

/// 判断 `Opaque + double_sided` 图元是否确实为植物/树叶（排除建筑 Placeholder、楼板、穹顶、门柱等被误标为植被）。
pub(crate) fn is_true_foliage_candidate(
    node_name: &str,
    mesh_name: &str,
    mat_name: &str,
) -> bool {
    let n_low = node_name.to_ascii_lowercase();
    let m_low = mesh_name.to_ascii_lowercase();
    let mat_low = mat_name.to_ascii_lowercase();
    const STRONG_NON_FOLIAGE: &[&str] =
        &["placeholder", "ornament", "kite_frame", "awning", "tarp"];
    if STRONG_NON_FOLIAGE
        .iter()
        .any(|kw| n_low.contains(kw) || m_low.contains(kw) || mat_low.contains(kw))
    {
        return false;
    }
    const FOLIAGE_KWS: &[&str] = &[
        "leaf",
        "leaves",
        "foliage",
        "ivy",
        "tree",
        "bush",
        "plant",
        "fern",
        "grass",
        "flower",
        "vine",
        "branch",
        "hedge",
        "shrub",
        "cypress",
        "weed",
        "moss",
        "clover",
        "petal",
        "palm",
        "strelitzia",
        "howea",
        "bark",
        "trunk",
        "frond",
        "reed",
        "bamboo",
    ];
    // 材质显式为植物/叶片（如攀墙常青藤 MI_Ivy_Leaves）时优先识别为植被
    if FOLIAGE_KWS.iter().any(|kw| mat_low.contains(kw)) {
        return true;
    }
    const ARCH_EXCLUDES: &[&str] = &[
        "floor",
        "wall",
        "ceiling",
        "dome",
        "column",
        "pillar",
        "arch",
        "door",
        "gate",
        "window",
        "stairs",
        "stair",
        "roof",
        "plinth",
        "throne",
        "statue",
        "fountain",
        "pavement",
        "sewer",
        "part0_",
    ];
    if ARCH_EXCLUDES
        .iter()
        .any(|kw| n_low.contains(kw) || m_low.contains(kw) || mat_low.contains(kw))
    {
        return false;
    }
    FOLIAGE_KWS
        .iter()
        .any(|kw| n_low.contains(kw) || m_low.contains(kw))
}

/// 仅供 `--vlm-only` 快速几何降采样使用：优先保拓扑 `simplify`（4cm 绝对误差），仅极度密集且卡死时使用有界 `simplify_sloppy`（8cm）
fn simplify_proxy_sloppy(
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    target_tris: usize,
) -> (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>, Vec<[f32; 2]>, Vec<u32>, bool) {
    let cur_tris = indices.len() / 3;
    if target_tris >= cur_tris || cur_tris < 12 || positions.is_empty() {
        return (positions, normals, uvs, indices, false);
    }
    let pos_bytes: &[u8] = bytemuck::cast_slice(&positions);
    let Ok(vertex_adapter) = VertexDataAdapter::new(pos_bytes, std::mem::size_of::<[f32; 3]>(), 0)
    else {
        return (positions, normals, uvs, indices, false);
    };
    let target_indices = (target_tris.max(4) * 3).min(indices.len());
    let mut simplified = simplify(
        &indices,
        &vertex_adapter,
        target_indices,
        0.04,
        SimplifyOptions::LockBorder | SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
        None,
    );
    if simplified.len() < 12 || simplified.len() > target_indices.saturating_mul(2) {
        let sloppy = simplify_sloppy(&indices, &vertex_adapter, target_indices, 0.08, None);
        if sloppy.len() >= 12 && (simplified.len() < 12 || sloppy.len() < simplified.len()) {
            simplified = sloppy;
        }
    }
    if simplified.len() < 3 || simplified.len() >= indices.len() {
        return (positions, normals, uvs, indices, false);
    }
    let (cp, cn, cu, ci) = compact_indexed_mesh(positions, normals, uvs, simplified);
    (cp, cn, cu, ci, true)
}

pub(crate) fn transform_local_aabb(local_min: [f32; 3], local_max: [f32; 3], world: &Mat4) -> ([f32; 3], [f32; 3]) {
    let mut wmin = [f32::INFINITY; 3];
    let mut wmax = [f32::NEG_INFINITY; 3];
    for ix in 0..2 {
        let x = if ix == 0 { local_min[0] } else { local_max[0] };
        for iy in 0..2 {
            let y = if iy == 0 { local_min[1] } else { local_max[1] };
            for iz in 0..2 {
                let z = if iz == 0 { local_min[2] } else { local_max[2] };
                let p = world.transform_point3(Vec3::new(x, y, z));
                wmin[0] = wmin[0].min(p.x);
                wmin[1] = wmin[1].min(p.y);
                wmin[2] = wmin[2].min(p.z);
                wmax[0] = wmax[0].max(p.x);
                wmax[1] = wmax[1].max(p.y);
                wmax[2] = wmax[2].max(p.z);
            }
        }
    }
    (wmin, wmax)
}

#[inline]
fn aabb_overlaps_3d(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> bool {
    a_max[0] >= b_min[0]
        && a_min[0] <= b_max[0]
        && a_max[1] >= b_min[1]
        && a_min[1] <= b_max[1]
        && a_max[2] >= b_min[2]
        && a_min[2] <= b_max[2]
}

#[inline]
fn aabb_overlaps_xz(a_min: [f32; 3], a_max: [f32; 3], xz: [f32; 4]) -> bool {
    a_max[0] >= xz[0] && a_min[0] <= xz[1] && a_max[2] >= xz[2] && a_min[2] <= xz[3]
}

fn build_and_save_single_meshlet(
    positions: &[ [f32; 3] ],
    normals: &[ [f32; 3] ],
    uvs: &[ [f32; 2] ],
    indices: &[u32],
    quant: u8,
    foliage_mode: bool,
    vertex_ao: Option<&[f32]>,
    abs_path: &Path,
    debug_name: &str,
) -> Result<(), String> {
    let mut bevy_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    bevy_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions.to_vec());
    bevy_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals.to_vec());
    bevy_mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs.to_vec());
    bevy_mesh.insert_indices(Indices::U32(indices.to_vec()));

    let meshlet_mesh = MeshletMesh::from_mesh_with_options(
        &bevy_mesh,
        quant,
        vertex_ao,
        MeshletMeshBuildOptions { foliage_mode },
    )
    .map_err(|e| format!("{debug_name} 构建 Meshlet 失败: {e:?}"))?;
    save_meshlet_mesh(&meshlet_mesh, abs_path)
        .map_err(|e| format!("写入 {} 失败: {e}", abs_path.display()))
}

fn flush_pending_jobs(jobs: &mut Vec<PendingAssetJob>) -> Result<(), Box<dyn std::error::Error>> {
    if jobs.is_empty() {
        return Ok(());
    }
    let t_wave = Instant::now();
    let count = jobs.len();
    let batch = std::mem::take(jobs);
    let pool = AsyncComputeTaskPool::get();
    let results: Vec<Result<(), String>> = batch
        .par_chunk_map(pool, 1, |_, chunk| {
            for job in chunk {
                match job {
                    PendingAssetJob::Meshlet {
                        abs_path,
                        build_detail,
                        proxy_target,
                        positions,
                        normals,
                        uvs,
                        indices,
                        quant,
                        foliage_mode,
                        bake_ao,
                        ao_cfg,
                        precomputed_ao,
                        debug_name,
                    } => {
                        if *build_detail {
                            let local_ao_owned;
                            let ao_slice = if let Some(ao) = precomputed_ao.as_deref() {
                                Some(ao)
                            } else if *bake_ao {
                                let local_bvh = AoBvh::from_indexed_mesh(positions, indices);
                                local_ao_owned = bake_vertex_ao(&local_bvh, positions, normals, *ao_cfg);
                                Some(local_ao_owned.as_slice())
                            } else {
                                None
                            };
                            build_and_save_single_meshlet(
                                positions,
                                normals,
                                uvs,
                                indices,
                                *quant,
                                *foliage_mode,
                                ao_slice,
                                abs_path,
                                debug_name,
                            )?;
                        }
                        if let Some((proxy_path, proxy_tris)) = proxy_target {
                            // 仅植被允许 sloppy 兜底；建筑几何伴生代理亦严守保拓扑与 LockBorder，避免结构破洞
                            let (pp, pn_opt, pu, pi, _) = presimplify_geometry(
                                positions.clone(),
                                Some(normals.clone()),
                                uvs.clone(),
                                indices.clone(),
                                *proxy_tris,
                                *foliage_mode,
                                SimplifyProfile::Proxy,
                            );
                            let pn = ensure_local_normals(&pp, pn_opt.as_deref(), &pi);
                            build_and_save_single_meshlet(
                                &pp,
                                &pn,
                                &pu,
                                &pi,
                                *quant,
                                *foliage_mode,
                                None,
                                proxy_path,
                                &format!("{debug_name}_proxy"),
                            )?;
                        }
                    }
                    PendingAssetJob::Mesh3d {
                        abs_path,
                        positions,
                        normals,
                        uvs,
                        indices,
                        ratios,
                        debug_name,
                    } => {
                        let lod_asset = build_mesh3d_lod_asset(
                            positions.clone(),
                            normals.clone(),
                            uvs.clone(),
                            indices,
                            ratios,
                        )
                        .map_err(|e| format!("Mesh3d LOD 构建失败 ({debug_name}): {e}"))?;
                        save_mesh3d_lod_asset(&lod_asset, abs_path)
                            .map_err(|e| format!("写入 {} 失败: {e}", abs_path.display()))?;
                    }
                }
            }
            Ok(())
        })
        .into_iter()
        .collect();

    for r in results {
        r.map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    }
    println!("  [Meshlet-Pool] 已并行构建并落盘 {} 个唯一资产 ({:.2}s)", count, t_wave.elapsed().as_secs_f64());
    Ok(())
}

fn process_static_merge_job(job: &mut PendingStaticMergeJob) -> ProcessedStaticMerge {
    let raw_positions = std::mem::take(&mut job.positions);
    let raw_normals = job.normals.take();
    let raw_uvs = std::mem::take(&mut job.uvs);
    let raw_indices = std::mem::take(&mut job.indices);
    let active_worlds = std::mem::take(&mut job.active_worlds);
    let orig_tris = raw_indices.len() / 3;
    let ref_world = active_worlds.first().copied().unwrap_or(Mat4::IDENTITY);
    let (mut positions, mut normals, mut uvs, mut indices, removed_deg) =
        sanitize_primitive_geometry(
            raw_positions,
            raw_normals,
            raw_uvs,
            raw_indices,
            &ref_world,
            job.is_foliage,
        );
    let kept_tris = indices.len() / 3;
    let warn_msg = if orig_tris > 0 && (kept_tris == 0 || removed_deg * 2 >= orig_tris) {
        let linear = Mat3::from_mat4(ref_world);
        let max_scale = linear
            .x_axis
            .length()
            .max(linear.y_axis.length())
            .max(linear.z_axis.length());
        Some(format!(
            "  [警告] 节点 '{}' 原有 {} 个三角面，清洗后剩 {} 面 (world_scale={:.4})",
            job.node_name, orig_tris, kept_tris, max_scale
        ))
    } else {
        None
    };

    let mut did_simplify = false;
    if indices.len() >= 3 {
        let cur_tris = indices.len() / 3;
        let mut target_tris = job
            .rule_ratio
            .map(|r| ((cur_tris as f32 * r).round() as usize).max(16))
            .unwrap_or(cur_tris);
        if let Some(eff_max) = job.effective_max_prim
            && target_tris > eff_max
        {
            target_tris = eff_max;
        }
        if target_tris < cur_tris {
            let (sp, sn, su, si, did) = if job.can_use_fast_sloppy {
                simplify_proxy_sloppy(positions, normals, uvs, indices, target_tris)
            } else {
                presimplify_geometry(
                    positions,
                    normals,
                    uvs,
                    indices,
                    target_tris,
                    job.is_foliage,
                    job.simplify_profile,
                )
            };
            positions = sp;
            normals = sn;
            uvs = su;
            indices = si;
            did_simplify = did;
        }
    }

    let (local_min, local_max) = if !positions.is_empty() && indices.len() >= 3 {
        compute_local_aabb(&positions)
    } else {
        ([0.0; 3], [0.0; 3])
    };
    let local_center = (Vec3::from_array(local_min) + Vec3::from_array(local_max)) * 0.5;

    ProcessedStaticMerge {
        positions,
        normals,
        uvs,
        indices,
        local_center,
        removed_deg,
        did_simplify,
        warn_msg,
        active_worlds,
        is_foliage: job.is_foliage,
        chunk_tag: std::mem::take(&mut job.chunk_tag),
        stream_tier: job.stream_tier.take(),
        mat_id: job.mat_id,
        cast_shadows: job.cast_shadows,
        batch_vlm_mode: job.batch_vlm_mode,
        cull_dist: job.cull_dist,
        hlod_group: job.hlod_group.take(),
        hlod_dist: job.hlod_dist,
        hlod_tris: job.hlod_tris,
        hlod_exclude: job.hlod_exclude,
    }
}

fn flush_pending_static_merges(ctx: &mut SceneContext<'_>) {
    if ctx.pending_static_merges.is_empty() {
        return;
    }
    let mut jobs = std::mem::take(&mut ctx.pending_static_merges);
    ctx.pending_static_merge_tris = 0;
    let pool = AsyncComputeTaskPool::get();
    let results: Vec<ProcessedStaticMerge> = jobs
        .par_chunk_map_mut(pool, 1, |_, chunk| {
            chunk
                .iter_mut()
                .map(process_static_merge_job)
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();

    for res in results {
        ctx.degenerate_tris_removed += res.removed_deg;
        if let Some(msg) = res.warn_msg {
            println!("{msg}");
        }
        if res.did_simplify {
            ctx.presimplified_prims += 1;
        }
        if res.indices.len() < 3 {
            ctx.degenerate_prims_skipped += 1;
            continue;
        }
        let prim_tris = res.indices.len() / 3;
        for inst_world in &res.active_worlds {
            let world_center = inst_world.transform_point3(res.local_center);
            let base_chunk =
                compute_chunk_id(world_center, &res.chunk_tag, ctx.options.grid_size);
            let effective_chunk =
                apply_hlod_chunk_namespace(base_chunk, res.hlod_group.as_deref());
            let group_key = (
                effective_chunk.clone(),
                res.stream_tier.clone(),
                res.mat_id,
                res.cast_shadows,
                res.batch_vlm_mode,
                res.is_foliage,
            );
            let seq_entry = ctx.active_batch_seq.entry(group_key).or_insert(0);
            if ctx.options.max_batch_tris > 0 {
                let cur_key = (
                    effective_chunk.clone(),
                    res.stream_tier.clone(),
                    res.mat_id,
                    res.cast_shadows,
                    res.batch_vlm_mode,
                    res.is_foliage,
                    *seq_entry,
                );
                if let Some(existing) = ctx.static_batches.get(&cur_key) {
                    let existing_tris = existing.indices.len() / 3;
                    if existing_tris > 0
                        && existing_tris + prim_tris > ctx.options.max_batch_tris
                    {
                        *seq_entry += 1;
                    }
                }
            }
            let batch_key = (
                effective_chunk,
                res.stream_tier.clone(),
                res.mat_id,
                res.cast_shadows,
                res.batch_vlm_mode,
                res.is_foliage,
                *seq_entry,
            );
            let batch_entry = ctx.static_batches.entry(batch_key).or_default();
            if let Some(cd) = res.cull_dist {
                batch_entry.cull_dist =
                    Some(batch_entry.cull_dist.map_or(cd, |prev| prev.max(cd)));
            }
            if batch_entry.hlod_group.is_none() {
                batch_entry.hlod_group = res.hlod_group.clone();
            }
            if let Some(hd) = res.hlod_dist {
                batch_entry.hlod_dist = Some(batch_entry.hlod_dist.map_or(hd, |p| p.max(hd)));
            }
            if let Some(ht) = res.hlod_tris {
                batch_entry.hlod_tris = Some(batch_entry.hlod_tris.map_or(ht, |p| p.max(ht)));
            }
            if res.hlod_exclude {
                batch_entry.hlod_exclude = true;
            }
            append_to_static_batch(
                batch_entry,
                *inst_world,
                &res.positions,
                res.normals.as_deref(),
                &res.uvs,
                &res.indices,
            );
            ctx.total_primitives_merged += 1;
        }
    }
}

pub fn run_scene_export(
    gltf: &StreamingGltf,
    options: &SceneExportOptions<'_>,
) -> Result<(), Box<dyn std::error::Error>> {
    let document = &gltf.document;
    let skip_regular_assets = options.vlm_only || options.hlod.hlod_only;
    std::fs::create_dir_all(options.out_dir)?;
    if !skip_regular_assets {
        let meshes_dir = options.out_dir.join("meshes");
        std::fs::create_dir_all(&meshes_dir)?;
    }
    if options.hlod.enabled {
        let hlod_dir = options.out_dir.join("hlod");
        std::fs::create_dir_all(&hlod_dir)?;
    }

    // 1. 准备语义感知贴图导出器（支持外部 .ktx2 / .dds 零重压缩直通 + KTX2 Mip 裁顶）
    let img_count = document.images().count();
    let export_textures_active = options.export_textures && !skip_regular_assets && img_count > 0;
    let tex_exporter = SemanticTextureExporter::with_streaming(
        gltf,
        options.out_dir,
        options.input_stem,
        options.max_texture_size,
        options.pack_orm,
        export_textures_active,
        options.resume,
    )
    .with_role_limits(options.max_normal_size, options.max_orm_size);
    if export_textures_active {
        let fmt_limit = |v: u32| -> String {
            if v == 0 {
                "unlimited".to_string()
            } else {
                v.to_string()
            }
        };
        println!(
            "\n[2/5] 已启用流式语义贴图导出 (源贴图={}, albedo_max={}, normal_max={}, orm_max={}, pack_orm={}, resume={})...",
            img_count,
            fmt_limit(options.max_texture_size),
            fmt_limit(options.max_normal_size),
            fmt_limit(options.max_orm_size),
            options.pack_orm,
            options.resume
        );
        let _ = std::io::stdout().flush();
    }

    // 1.5 预扫描图元引用次数，供 --auto-instance-min 自动实例化复用检测（含 EXT_mesh_gpu_instancing）
    let mut prim_usage_counts: HashMap<(usize, usize), usize> = HashMap::new();
    if options.auto_instance_min > 0 {
        let default_tags = InheritedNodeTags::default();
        if let Some(default_scene) = document.default_scene() {
            for node in default_scene.nodes() {
                count_node_prims(
                    gltf,
                    &node,
                    Mat4::IDENTITY,
                    &default_tags,
                    options,
                    &mut prim_usage_counts,
                );
            }
        } else if let Some(first_scene) = document.scenes().next() {
            for node in first_scene.nodes() {
                count_node_prims(
                    gltf,
                    &node,
                    Mat4::IDENTITY,
                    &default_tags,
                    options,
                    &mut prim_usage_counts,
                );
            }
        }
    }

    let hlod_allowed_tiers: std::collections::HashSet<HlodTierKind> = options
        .hlod
        .tiers
        .iter()
        .filter_map(|t| HlodTierKind::from_filter_str(t))
        .collect();

    let mut ctx = SceneContext {
        gltf,
        mesh_cache: MeshViewCache::default(),
        prim_geom_cache: HashMap::new(),
        prim_geom_cache_tris: 0,
        tex_exporter,
        image_avg_cache: HashMap::new(),
        options,
        prim_usage_counts,
        material_map: HashMap::new(),
        materials: Vec::new(),
        vlm_materials: Vec::new(),
        alpha_mask_cache: HashMap::new(),
        vlm_alpha_masks: Vec::new(),
        vlm_unique_geoms: HashMap::new(),
        vlm_placements: Vec::new(),
        pending_jobs: Vec::new(),
        pending_static_merges: Vec::new(),
        pending_static_merge_tris: 0,
        active_batch_seq: HashMap::new(),
        static_batches: HashMap::new(),
        dynamic_assets_cache: HashMap::new(),
        dynamic_instances: Vec::new(),
        mesh3d_assets_cache: HashMap::new(),
        mesh3d_instances: Vec::new(),
        hlod_inputs: Vec::new(),
        manual_hlod_proxies: Vec::new(),
        hlod_allowed_tiers,
        lights: Vec::new(),
        gameplay_markers: Vec::new(),
        skipped_non_opaque: Vec::new(),
        total_nodes_visited: 0,
        total_primitives_merged: 0,
        auto_instanced_count: 0,
        collider_skipped_count: 0,
        degenerate_tris_removed: 0,
        degenerate_prims_skipped: 0,
        crop_skipped_prims: 0,
        resumed_assets_skipped: 0,
        presimplified_prims: 0,
        vlm_alpha_mask_prims: 0,
        vlm_opaque_occluder_prims: 0,
        vlm_excluded_foliage_prims: 0,
        foliage_meshlet_assets: 0,
        last_progress_log: Instant::now(),
    };

    // 2. 遍历场景树：零 IO 裁剪、EXT_mesh_gpu_instancing 展开、预简化、分流与提取灯光
    println!(
        "\n[3/5] 正在流式遍历场景节点树 (grid_size={}, max_batch_tris={}, auto_instance_min={}, max_prim_tris={})...",
        options.grid_size, options.max_batch_tris, options.auto_instance_min, options.max_prim_tris
    );
    let _ = std::io::stdout().flush();
    let default_tags = InheritedNodeTags::default();
    let root_filter_matched = options.filter_node_regexes.is_empty();
    if let Some(default_scene) = document.default_scene() {
        for node in default_scene.nodes() {
            visit_node(
                &node,
                Mat4::IDENTITY,
                false,
                root_filter_matched,
                &default_tags,
                &mut ctx,
            )?;
        }
    } else if let Some(first_scene) = document.scenes().next() {
        for node in first_scene.nodes() {
            visit_node(
                &node,
                Mat4::IDENTITY,
                false,
                root_filter_matched,
                &default_tags,
                &mut ctx,
            )?;
        }
    }
    flush_pending_static_merges(&mut ctx);
    flush_pending_jobs(&mut ctx.pending_jobs)?;
    ctx.mesh_cache.clear();
    ctx.prim_geom_cache.clear();
    ctx.prim_geom_cache.shrink_to_fit();
    ctx.vlm_unique_geoms.clear();
    ctx.vlm_unique_geoms.shrink_to_fit();
    let _ = std::io::stdout().flush();

    apply_cli_sun_override(&mut ctx.lights, options);

    println!(
        "      节点: {} | 材质: {} | 合并静态图元: {} | 独立/实例化Meshlet: {} (自动实例化 {}) | Mesh3d_LOD: {} | 灯光: {} | Gameplay: {} | 跳过碰撞: {} | AABB裁剪图元: {} | 预简化图元: {} | Resume跳过: {} | 清洗退化面: {} (跳过空图元: {})",
        ctx.total_nodes_visited,
        ctx.materials.len(),
        ctx.total_primitives_merged,
        ctx.dynamic_instances.len(),
        ctx.auto_instanced_count,
        ctx.mesh3d_instances.len(),
        ctx.lights.len(),
        ctx.gameplay_markers.len(),
        ctx.collider_skipped_count,
        ctx.crop_skipped_prims,
        ctx.presimplified_prims,
        ctx.resumed_assets_skipped,
        ctx.degenerate_tris_removed,
        ctx.degenerate_prims_skipped
    );
    if export_textures_active {
        println!(
            "      语义贴图导出: 写出 {} 张 (降采样 {} 张, 打包 ORM {} 组, 直通 KTX2/DDS {} 张, Mip 裁顶 {} 张)",
            ctx.tex_exporter.exported_count,
            ctx.tex_exporter.resized_count,
            ctx.tex_exporter.orm_packed_count,
            ctx.tex_exporter.passthrough_count,
            ctx.tex_exporter.mip_stripped_count,
        );
    }
    if options.vlm.enabled
        && (ctx.vlm_alpha_mask_prims > 0
            || ctx.vlm_opaque_occluder_prims > 0
            || ctx.vlm_excluded_foliage_prims > 0)
    {
        println!(
            "      VLM 阴影分流: AlphaMask {} | Opaque 只投影不铺砖 {} | 动态跳过图元 {}",
            ctx.vlm_alpha_mask_prims,
            ctx.vlm_opaque_occluder_prims,
            ctx.vlm_excluded_foliage_prims
        );
    }

    // 3. 构建全局静态遮蔽 BVH（并收集静态批次到 VLM 摆放池）
    let mut final_meshlet_instances = Vec::new();
    let mut sorted_keys: Vec<StaticBatchKey> = ctx.static_batches.keys().cloned().collect();
    sorted_keys.sort();

    let static_batch_rel_path = |key: &StaticBatchKey| -> String {
        let (chunk, stream_tier, mat_id, cast_shadows, vlm_mode, foliage_mode, batch_seq) = key;
        let safe_chunk = sanitize_filename(chunk);
        let tier_tag = match stream_tier.as_deref() {
            Some(t) => format!("_tier_{}", sanitize_filename(&t.to_ascii_lowercase())),
            None => String::new(),
        };
        let shadow_tag = if *cast_shadows { "" } else { "_noshadow" };
        let vlm_tag = match vlm_mode {
            StaticBatchVlmMode::Normal => "",
            StaticBatchVlmMode::OccluderOnly => "_occ",
            StaticBatchVlmMode::Excluded => "_novlm",
        };
        let foliage_tag = if *foliage_mode { "_foliage" } else { "" };
        format!(
            "meshes/{}_chunk_{}{}_mat_{}{}{}{}_b{}.meshlet_mesh",
            options.input_stem,
            safe_chunk,
            tier_tag,
            mat_id,
            shadow_tag,
            vlm_tag,
            foliage_tag,
            batch_seq
        )
    };
    let proxy_path_for = |rel_path: &str| -> String {
        format!(
            "{}_proxy.meshlet_mesh",
            rel_path.strip_suffix(".meshlet_mesh").unwrap_or(rel_path)
        )
    };

    // 全量 --scene 导出时不提前把数万实例化网格与静态批次塞进 hlod_inputs（防止 16GB OOM），
    // 改由 [5/5] 写出清单后经 bake_hlod_from_manifest_with_manual 流式解包执行；仅 --hlod-only 直接读内存批次
    if options.hlod.enabled && options.hlod.hlod_only {
        for key in &sorted_keys {
            let (chunk, stream_tier, mat_id, cast_shadows, vlm_mode, foliage_mode, batch_seq) =
                key;
            if *foliage_mode {
                continue;
            }
            let Some(batch) = ctx.static_batches.get_mut(key) else {
                continue;
            };
            if batch.tri_count == 0 || batch.hlod_exclude {
                continue;
            }
            let safe_chunk = sanitize_filename(chunk);
            let shadow_tag = if *cast_shadows { "" } else { "_noshadow" };
            let vlm_tag = match vlm_mode {
                StaticBatchVlmMode::Normal => "",
                StaticBatchVlmMode::OccluderOnly => "_occ",
                StaticBatchVlmMode::Excluded => "_novlm",
            };
            let inst_name = format!(
                "static_{}_mat_{}{}{}_b{}",
                safe_chunk, mat_id, shadow_tag, vlm_tag, batch_seq
            );
            let rel_mesh_path = static_batch_rel_path(key);
            let mat_name = ctx
                .materials
                .get(*mat_id as usize)
                .map(|m| m.name.as_str())
                .unwrap_or("");
            let world_diag = (Vec3::from_array(batch.aabb_max) - Vec3::from_array(batch.aabb_min))
                .max(Vec3::ZERO)
                .length();
            let tier_kind = classify_hlod_stream_tier(
                stream_tier.as_deref(),
                false,
                false,
                &inst_name,
                &rel_mesh_path,
                mat_name,
                world_diag,
            );
            if !ctx.hlod_allowed_tiers.is_empty() && !ctx.hlod_allowed_tiers.contains(&tier_kind) {
                continue;
            }
            let tier_short = tier_kind.short_label().to_string();
            let chunk_label = format!("{}::{}", chunk, tier_short);
            let geom = Arc::new(HlodSharedGeometry {
                positions: std::mem::take(&mut batch.positions),
                normals: std::mem::take(&mut batch.normals),
                uvs: std::mem::take(&mut batch.uvs),
                indices: std::mem::take(&mut batch.indices),
            });
            ctx.hlod_inputs.push(HlodInputMesh {
                chunk_label,
                tier_short_label: tier_short,
                instance_name: inst_name,
                hlod_group: batch.hlod_group.clone(),
                hlod_dist: batch.hlod_dist,
                hlod_target_tris: batch.hlod_tris,
                material_id: *mat_id,
                world: Mat4::IDENTITY,
                geom,
                world_aabb_min: batch.aabb_min,
                world_aabb_max: batch.aabb_max,
            });
        }
    }

    let needs_any_static_ao = !options.vlm_only
        && !options.hlod.hlod_only
        && options.ao.is_active()
        && sorted_keys
            .iter()
            .any(|k| !already_exists_non_empty(&options.out_dir.join(static_batch_rel_path(k)), options.resume));

    if !options.hlod.hlod_only && (options.vlm_only || needs_any_static_ao) && (options.vlm.enabled || options.ao.is_active()) {
        for key in &sorted_keys {
            if key.4 == StaticBatchVlmMode::Excluded && !options.ao.is_active() {
                continue;
            }
            let rel_path = static_batch_rel_path(key);
            if let Some(batch) = ctx.static_batches.get_mut(key) {
                let needs_proxy = options.proxy_max_tris > 0
                    && batch.tri_count > options.proxy_max_tris.saturating_mul(3) / 2;
                let proxy_rel = needs_proxy.then(|| proxy_path_for(&rel_path));
                let skip_meshlet_build = options.vlm_only
                    || (already_exists_non_empty(&options.out_dir.join(&rel_path), options.resume)
                        && proxy_rel.as_deref().is_none_or(|p| {
                            already_exists_non_empty(&options.out_dir.join(p), options.resume)
                        }));
                let mat_info = ctx
                    .vlm_materials
                    .get(key.2 as usize)
                    .copied()
                    .unwrap_or(VlmMaterialInfo {
                        diffuse_albedo: [0.5, 0.5, 0.5],
                        emissive: [0.0, 0.0, 0.0],
                        double_sided: false,
                    });
                let geom = if skip_meshlet_build {
                    batch.uvs.clear();
                    batch.uvs.shrink_to_fit();
                    Arc::new(VlmUniqueGeometry {
                        positions: std::mem::take(&mut batch.positions),
                        normals: std::mem::take(&mut batch.normals),
                        uvs: None,
                        indices: std::mem::take(&mut batch.indices),
                    })
                } else {
                    Arc::new(VlmUniqueGeometry {
                        positions: batch.positions.clone(),
                        normals: batch.normals.clone(),
                        uvs: None,
                        indices: batch.indices.clone(),
                    })
                };
                ctx.vlm_placements.push(VlmPlacement {
                    geom,
                    world: None,
                    aabb_min: batch.aabb_min,
                    aabb_max: batch.aabb_max,
                    mat_info,
                    uv_tf: None,
                    alpha_mask_id: u32::MAX,
                    alpha_cutoff: 0.5,
                    occluder_only: key.4 == StaticBatchVlmMode::OccluderOnly,
                    transmission_pass_prob: 0.0,
                });
            }
        }
    }

    if !options.vlm_only && !options.hlod.hlod_only {
        let global_ao_bvh: Option<AoBvh> = if needs_any_static_ao {
            let t_bvh = Instant::now();
            let mut ao_placements: Vec<VlmPlacement> = ctx
                .vlm_placements
                .iter()
                .filter(|p| p.alpha_mask_id == u32::MAX && p.transmission_pass_prob <= 0.0)
                .cloned()
                .collect();
            let mut ao_proxy_cache = HashMap::new();
            apply_proxy_decimation_sloppy(&mut ao_placements, options.ao_max_tris, "AO-Proxy", &mut ao_proxy_cache);
            let mut collector = AoOccluderCollector::default();
            for p in &ao_placements {
                collector.push_indexed_mesh(&p.geom.positions, &p.geom.indices, p.world.as_ref());
            }
            drop(ao_placements);
            let tri_total = collector.triangle_count();
            let bvh = collector.build();
            println!(
                "\n[4/5] 已构建全局静态 AO BVH（{} 个代理遮蔽三角面，耗时 {:.2}s），正在并行烘焙静态批次并构建 MeshletMesh...",
                tri_total,
                t_bvh.elapsed().as_secs_f64()
            );
            Some(bvh)
        } else {
            if options.ao.is_active() && !sorted_keys.is_empty() {
                println!("\n[4/5] 所有静态批次已在 --resume 下命中缓存，跳过全局 AO BVH 构建 (0 MB)。");
            } else {
                println!(
                    "\n[4/5] 正在多线程并行构建并导出 MeshletMesh 静态分块资产 ({} 个批次{})...",
                    sorted_keys.len(),
                    if options.proxy_max_tris > 0 {
                        format!(", companion proxy <= {} tris", options.proxy_max_tris)
                    } else {
                        String::new()
                    }
                );
            }
            None
        };
        let _ = std::io::stdout().flush();

        let mut static_jobs: Vec<PendingAssetJob> = Vec::new();
        for key in &sorted_keys {
            let mut batch = ctx.static_batches.remove(key).unwrap();
            let (chunk, stream_tier, mat_id, cast_shadows, vlm_mode, foliage_mode, batch_seq) =
                key;
            let tri_count = batch.tri_count;
            if tri_count == 0 {
                continue;
            }
            if *foliage_mode {
                ctx.foliage_meshlet_assets += 1;
            }

            let safe_chunk = sanitize_filename(chunk);
            let shadow_tag = if *cast_shadows { "" } else { "_noshadow" };
            let vlm_tag = match vlm_mode {
                StaticBatchVlmMode::Normal => "",
                StaticBatchVlmMode::OccluderOnly => "_occ",
                StaticBatchVlmMode::Excluded => "_novlm",
            };
            let foliage_tag = if *foliage_mode { "_foliage" } else { "" };
            let rel_mesh_path = static_batch_rel_path(key);
            let abs_mesh_path = options.out_dir.join(&rel_mesh_path);
            let batch_diag = (Vec3::from_array(batch.aabb_max) - Vec3::from_array(batch.aabb_min))
                .max(Vec3::ZERO)
                .length();
            let eff_proxy_tris = compute_adaptive_proxy_tris_for_kind(
                options.proxy_max_tris,
                tri_count,
                batch_diag,
                true,
                *foliage_mode,
            );
            let needs_proxy =
                eff_proxy_tris > 0 && tri_count > eff_proxy_tris.saturating_mul(3) / 2;
            let rel_proxy_path = needs_proxy.then(|| proxy_path_for(&rel_mesh_path));
            let build_detail = !already_exists_non_empty(&abs_mesh_path, options.resume);
            let proxy_resume = options.resume && !options.rebuild_proxies;
            let build_proxy = rel_proxy_path
                .as_deref()
                .filter(|p| !already_exists_non_empty(&options.out_dir.join(p), proxy_resume))
                .map(|p| (options.out_dir.join(p), eff_proxy_tris));

            let batch_center =
                (Vec3::from_array(batch.aabb_min) + Vec3::from_array(batch.aabb_max)) * 0.5;
            let local_aabb_min = [
                batch.aabb_min[0] - batch_center.x,
                batch.aabb_min[1] - batch_center.y,
                batch.aabb_min[2] - batch_center.z,
            ];
            let local_aabb_max = [
                batch.aabb_max[0] - batch_center.x,
                batch.aabb_max[1] - batch_center.y,
                batch.aabb_max[2] - batch_center.z,
            ];

            if options.vlm.enabled
                && !needs_any_static_ao
                && key.4 != StaticBatchVlmMode::Excluded
            {
                let mat_info = ctx
                    .vlm_materials
                    .get(*mat_id as usize)
                    .copied()
                    .unwrap_or(VlmMaterialInfo {
                        diffuse_albedo: [0.5, 0.5, 0.5],
                        emissive: [0.0, 0.0, 0.0],
                        double_sided: false,
                    });
                let geom = if !build_detail && build_proxy.is_none() {
                    batch.uvs.clear();
                    batch.uvs.shrink_to_fit();
                    Arc::new(VlmUniqueGeometry {
                        positions: std::mem::take(&mut batch.positions),
                        normals: std::mem::take(&mut batch.normals),
                        uvs: None,
                        indices: std::mem::take(&mut batch.indices),
                    })
                } else {
                    Arc::new(VlmUniqueGeometry {
                        positions: batch.positions.clone(),
                        normals: batch.normals.clone(),
                        uvs: None,
                        indices: batch.indices.clone(),
                    })
                };
                ctx.vlm_placements.push(VlmPlacement {
                    geom,
                    world: None,
                    aabb_min: batch.aabb_min,
                    aabb_max: batch.aabb_max,
                    mat_info,
                    uv_tf: None,
                    alpha_mask_id: u32::MAX,
                    alpha_cutoff: 0.5,
                    occluder_only: key.4 == StaticBatchVlmMode::OccluderOnly,
                    transmission_pass_prob: 0.0,
                });
            }

            if build_detail || build_proxy.is_some() {
                let vertex_ao = if build_detail {
                    global_ao_bvh
                        .as_ref()
                        .map(|bvh| bake_vertex_ao(bvh, &batch.positions, &batch.normals, options.ao))
                } else {
                    None
                };

                for p in &mut batch.positions {
                    p[0] -= batch_center.x;
                    p[1] -= batch_center.y;
                    p[2] -= batch_center.z;
                }

                let quant = if *foliage_mode {
                    options.quantization.max(5)
                } else {
                    options.quantization
                };
                static_jobs.push(PendingAssetJob::Meshlet {
                    abs_path: abs_mesh_path,
                    build_detail,
                    proxy_target: build_proxy,
                    positions: batch.positions,
                    normals: batch.normals,
                    uvs: batch.uvs,
                    indices: batch.indices,
                    quant,
                    foliage_mode: *foliage_mode,
                    bake_ao: false,
                    ao_cfg: options.ao,
                    precomputed_ao: vertex_ao,
                    debug_name: format!("static_{}_mat_{}_b{}", safe_chunk, mat_id, batch_seq),
                });
                if static_jobs.len() >= 16 {
                    flush_pending_jobs(&mut static_jobs)?;
                }
            } else {
                ctx.resumed_assets_skipped += 1;
            }

            final_meshlet_instances.push(SceneMeshletInstance {
                name: format!(
                    "static_{}_mat_{}{}{}{}_b{}",
                    safe_chunk, mat_id, shadow_tag, vlm_tag, foliage_tag, batch_seq
                ),
                chunk: chunk.clone(),
                mesh: rel_mesh_path,
                proxy_mesh: rel_proxy_path,
                material_id: *mat_id,
                translation: batch_center.to_array(),
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                aabb_min: local_aabb_min,
                aabb_max: local_aabb_max,
                dynamic: false,
                cast_shadows: *cast_shadows,
                stream_tier: stream_tier.clone(),
                cull_dist: batch.cull_dist,
                hlod_group: batch.hlod_group.clone(),
            });
        }
        flush_pending_jobs(&mut static_jobs)?;
        ctx.static_batches.clear();
        ctx.static_batches.shrink_to_fit();

        if ctx.foliage_meshlet_assets > 0 {
            println!(
                "      植被 Meshlet 构建模式 (foliage_mode): 共 {} 个树叶/双面植物 Meshlet 资产",
                ctx.foliage_meshlet_assets
            );
        }

        final_meshlet_instances.extend(ctx.dynamic_instances);
    } else if options.hlod.hlod_only {
        ctx.static_batches.clear();
        println!("\n[4/5] 仅烘焙 HLOD 模式 (--hlod-only)，已跳过 MeshletMesh/LOD 与 VLM/AO 构建。");
    } else {
        ctx.static_batches.clear();
        println!("\n[4/5] 仅烘焙 VLM 模式 (--vlm-only)，已跳过 MeshletMesh/LOD 与顶点 AO 构建。");
    }

    // 4. 提取场景 World HDRI 配置（CLI --hdri 优先，其次 glTF scene.extras / 旁路 JSON）并打包
    let world_hdri = if !options.hlod.hlod_only {
        extract_and_bundle_world_hdri(document, options)
    } else {
        None
    };

    // 4.5 离线烘焙静态表面 VLM + 一体化 3D Irradiance 探针（支持单区与多 Zone 分区热切换 + 粗糙代理减面）
    ctx.vlm_unique_geoms.clear();
    let mut lighting_out = if !options.hlod.hlod_only && options.vlm.enabled && !ctx.vlm_placements.is_empty() {
        bake_vlm_and_probes_for_scene(
            &mut ctx.vlm_placements,
            &ctx.vlm_alpha_masks,
            &ctx.lights,
            world_hdri.as_ref(),
            options,
        )
    } else {
        SceneLightingBakeResult::default()
    };
    drop(ctx.vlm_placements);
    drop(ctx.vlm_alpha_masks);

    if options.vlm_only {
        let manifest_path = options
            .out_dir
            .join(format!("{}.meshlet_scene.json", options.input_stem));
        if manifest_path.is_file()
            && let Ok(existing_bytes) = std::fs::read(&manifest_path)
            && let Ok(mut existing_manifest) =
                serde_json::from_slice::<MeshletSceneManifest>(&existing_bytes)
        {
            existing_manifest.version = 3;
            existing_manifest.vlm_file = lighting_out.vlm_file.clone();
            existing_manifest.irradiance_file = lighting_out.irradiance_file.clone();
            existing_manifest.irradiance_bounds_min = lighting_out.irradiance_bounds_min;
            existing_manifest.irradiance_bounds_max = lighting_out.irradiance_bounds_max;
            existing_manifest.irradiance_resolution = lighting_out.irradiance_resolution;
            if !options.zone_filter.is_empty() && !lighting_out.lighting_zones.is_empty() {
                let mut zone_map: HashMap<String, SceneLightingZone> = existing_manifest
                    .lighting_zones
                    .into_iter()
                    .filter(|z| options.out_dir.join(&z.vlm_file).is_file())
                    .map(|z| (z.id.clone(), z))
                    .collect();
                for z in &lighting_out.lighting_zones {
                    zone_map.insert(z.id.clone(), z.clone());
                }
                let mut merged_zones: Vec<SceneLightingZone> = zone_map.into_values().collect();
                merged_zones.sort_by(|a, b| a.id.cmp(&b.id));
                existing_manifest.lighting_zones = merged_zones;
            } else {
                existing_manifest.lighting_zones = lighting_out.lighting_zones.clone();
            }
            if world_hdri.is_some() {
                existing_manifest.world_hdri = world_hdri.clone();
            }
            if options.sun_dir.is_some() {
                existing_manifest.lights = ctx.lights.clone();
            }
            let json_str = serde_json::to_string_pretty(&existing_manifest)?;
            std::fs::write(&manifest_path, json_str)?;
            println!(
                "\n[5/5] 已无损更新现有场景清单 (v3) 光照与探针字段: {}",
                manifest_path.display()
            );
        } else {
            println!(
                "\n[5/5] 输出目录未找到现有清单 {}，已仅生成 .vlm.bin / .irradiance.ktx2。",
                manifest_path.display()
            );
        }

        println!("\n=======================================================");
        println!("VLM + 探针独立烘焙完成！(--vlm-only)");
        if let Some(hdri) = &world_hdri {
            println!(
                "  World HDRI: {} (strength={:.2}, yaw={:.1}°)",
                hdri.image, hdri.strength, hdri.yaw_degrees
            );
        }
        if let Some(vlm) = &lighting_out.vlm_file {
            println!("  Virtual Lightmap: {}", options.out_dir.join(vlm).display());
        }
        if let Some(irr) = &lighting_out.irradiance_file {
            println!("  Irradiance Volume: {}", options.out_dir.join(irr).display());
        }
        if !lighting_out.lighting_zones.is_empty() {
            println!("  光照分区 (Zones): {} 个", lighting_out.lighting_zones.len());
        }
        println!("=======================================================");

        return Ok(());
    }

    // 4.8 区块合并 HLOD 离线简化与烘焙（仅 --hlod-only 直接吃内存输入；普通 --scene 等 [5/5] 写出清单且释放内存后再流式运行）
    let mut hlod_clusters = if options.hlod.enabled && options.hlod.hlod_only {
        let mut eff_hlod = options.hlod.clone();
        if eff_hlod.sun_dir_to_light.is_none()
            && let Some(dir_light) = ctx.lights.iter().find(|l| l.kind == "Directional")
        {
            let q = Quat::from_array(dir_light.rotation);
            let rot = if q.length_squared() > 1e-6 {
                q.normalize()
            } else {
                Quat::IDENTITY
            };
            eff_hlod.sun_dir_to_light = Some((rot * Vec3::Z).normalize_or(Vec3::Y).to_array());
        }
        let sampler = HlodTextureColorSampler::build_for_materials(options.out_dir, &ctx.materials);
        let clusters = bake_hlod_clusters_from_inputs(
            options.out_dir,
            options.input_stem,
            &mut ctx.materials,
            &ctx.hlod_inputs,
            &ctx.manual_hlod_proxies,
            &eff_hlod,
            &sampler,
        )?;
        ctx.hlod_inputs.clear();
        ctx.hlod_inputs.shrink_to_fit();
        clusters
    } else {
        Vec::new()
    };

    if options.hlod.hlod_only {
        let manifest_path = options
            .out_dir
            .join(format!("{}.meshlet_scene.json", options.input_stem));
        if manifest_path.is_file()
            && let Ok(existing_bytes) = std::fs::read(&manifest_path)
            && let Ok(mut existing_manifest) =
                serde_json::from_slice::<MeshletSceneManifest>(&existing_bytes)
        {
            existing_manifest.materials = ctx.materials;
            existing_manifest.hlod_clusters = hlod_clusters;
            let json_str = serde_json::to_string_pretty(&existing_manifest)?;
            std::fs::write(&manifest_path, json_str)?;
            println!(
                "\n[5/5] 已无损更新现有场景清单 (v3) HLOD 集群 ({} 个): {}",
                existing_manifest.hlod_clusters.len(),
                manifest_path.display()
            );
        } else {
            println!(
                "\n[5/5] 输出目录未找到现有清单 {}，已仅生成 hlod/*.mesh3d_lod 资产 ({} 个集群)。",
                manifest_path.display(),
                hlod_clusters.len()
            );
        }
        return Ok(());
    }

    // 5. 写入场景清单 JSON (v3)
    println!("\n[5/5] 正在生成场景清单 (.meshlet_scene.json v3)...");
    let manifest_path = options
        .out_dir
        .join(format!("{}.meshlet_scene.json", options.input_stem));
    if (!options.vlm.enabled || !options.hlod.enabled)
        && manifest_path.is_file()
        && let Ok(existing_bytes) = std::fs::read(&manifest_path)
        && let Ok(existing_manifest) =
            serde_json::from_slice::<MeshletSceneManifest>(&existing_bytes)
    {
        if !options.vlm.enabled {
            if let Some(ref rel_vlm) = existing_manifest.vlm_file
                && options.out_dir.join(rel_vlm).is_file()
            {
                lighting_out.vlm_file = Some(rel_vlm.clone());
            }
            if let Some(ref rel_irr) = existing_manifest.irradiance_file
                && options.out_dir.join(rel_irr).is_file()
            {
                lighting_out.irradiance_file = Some(rel_irr.clone());
                lighting_out.irradiance_bounds_min = existing_manifest.irradiance_bounds_min;
                lighting_out.irradiance_bounds_max = existing_manifest.irradiance_bounds_max;
                lighting_out.irradiance_resolution = existing_manifest.irradiance_resolution;
            }
            let valid_zones: Vec<SceneLightingZone> = existing_manifest
                .lighting_zones
                .into_iter()
                .filter(|z| options.out_dir.join(&z.vlm_file).is_file())
                .collect();
            if !valid_zones.is_empty() {
                lighting_out.lighting_zones = valid_zones;
            }
            if lighting_out.vlm_file.is_some()
                || lighting_out.irradiance_file.is_some()
                || !lighting_out.lighting_zones.is_empty()
            {
                println!(
                    "  [--no-vlm] 已保留磁盘现有 VLM / 3D Irradiance / LightingZones 引用 (vlm={:?}, irr={:?}, zones={})",
                    lighting_out.vlm_file,
                    lighting_out.irradiance_file,
                    lighting_out.lighting_zones.len()
                );
            }
        }
        if !options.hlod.enabled && !existing_manifest.hlod_clusters.is_empty() {
            let valid_clusters: Vec<SceneHlodCluster> = existing_manifest
                .hlod_clusters
                .into_iter()
                .filter(|c| c.parts.iter().all(|p| options.out_dir.join(&p.mesh).is_file()))
                .collect();
            if !valid_clusters.is_empty() {
                println!("  已保留磁盘现有 HLOD 集群引用 ({} 个)", valid_clusters.len());
                hlod_clusters = valid_clusters;
            }
        }
    }

    let manifest = MeshletSceneManifest {
        version: 3,
        source_file: options
            .input
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown.glb")
            .to_string(),
        materials: ctx.materials,
        meshlet_instances: final_meshlet_instances,
        mesh3d_instances: ctx.mesh3d_instances,
        lights: ctx.lights,
        gameplay_markers: ctx.gameplay_markers,
        skipped_non_opaque: ctx.skipped_non_opaque,
        world_hdri,
        vlm_file: lighting_out.vlm_file,
        irradiance_file: lighting_out.irradiance_file,
        irradiance_bounds_min: lighting_out.irradiance_bounds_min,
        irradiance_bounds_max: lighting_out.irradiance_bounds_max,
        irradiance_resolution: lighting_out.irradiance_resolution,
        lighting_zones: lighting_out.lighting_zones,
        hlod_clusters,
    };

    let json_str = serde_json::to_string_pretty(&manifest)?;
    std::fs::write(&manifest_path, json_str)?;

    let inst_total = manifest.meshlet_instances.len();
    let m3d_total = manifest.mesh3d_instances.len();
    let mat_total = manifest.materials.len();
    let light_total = manifest.lights.len();
    let gm_total = manifest.gameplay_markers.len();
    let hlod_total = manifest.hlod_clusters.len();
    let world_hdri_log = manifest.world_hdri.clone();
    let vlm_log = manifest.vlm_file.clone();
    let irr_log = manifest.irradiance_file.clone();
    let zones_total = manifest.lighting_zones.len();
    let manual_hlod_proxies = ctx.manual_hlod_proxies;
    drop(manifest);

    println!("\n=======================================================");
    println!("场景导出完成！(Manifest v3)");
    println!("  清单文件: {}", manifest_path.display());
    println!("  Meshlet 实例总数: {}", inst_total);
    println!("  Mesh3d LOD 实例总数: {}", m3d_total);
    println!("  去重材质总数: {}", mat_total);
    println!("  提取灯光总数: {}", light_total);
    println!("  Gameplay 标记点数: {}", gm_total);
    if hlod_total > 0 {
        println!("  HLOD 远景集群: {} 个", hlod_total);
    }
    if let Some(hdri) = &world_hdri_log {
        println!(
            "  World HDRI: {} (strength={:.2}, yaw={:.1}°)",
            hdri.image, hdri.strength, hdri.yaw_degrees
        );
    }
    if let Some(vlm) = &vlm_log {
        println!("  Virtual Lightmap: {}", vlm);
    }
    if let Some(irr) = &irr_log {
        println!("  Irradiance Volume: {}", irr);
    }
    if zones_total > 0 {
        println!("  多 Zone 光照分区: {} 个", zones_total);
    }
    println!("=======================================================");

    if options.hlod.enabled && !options.hlod.hlod_only {
        bake_hlod_from_manifest_with_manual(
            &manifest_path,
            options.out_dir,
            &options.hlod,
            &manual_hlod_proxies,
        )?;
    }

    Ok(())
}

/// 判定不可见的挡光体：节点名或网格名含 `LightBlocker`（如 `SM_ThroneRoom_LightBlocker_A1_1`），
/// 这类几何只用于阻挡 VLM 光线，不应出现在最终渲染中。
fn is_hidden_light_blocker(mesh_name: &str, node_name: &str) -> bool {
    mesh_name.to_ascii_lowercase().contains("lightblocker")
        || node_name.to_ascii_lowercase().contains("lightblocker")
}

/// 从节点 `extras` JSON 解析 Bevy 自定义角标，并继承父级未显式覆盖的字段
fn resolve_node_tags(node: &gltf::Node, parent: &InheritedNodeTags) -> InheritedNodeTags {
    let mut out = parent.clone();
    let Some(extras) = node.extras() else {
        return out;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(extras.get()) else {
        return out;
    };

    if let Some(tag) = val.get("bevy_tag").and_then(|v| v.as_str()) {
        out.bevy_tag = tag.to_string();
    }
    if let Some(chunk) = val.get("bevy_chunk").and_then(|v| v.as_str())
        && !chunk.trim().is_empty()
    {
        out.chunk = chunk.trim().to_string();
    }
    if let Some(ratios) = val.get("bevy_lod_ratios").and_then(|v| v.as_str()) {
        out.lod_ratios = Some(ratios.to_string());
    }
    if let Some(dists) = val.get("bevy_lod_dists").and_then(|v| v.as_str()) {
        out.lod_dists = Some(dists.to_string());
    }
    if let Some(group) = val.get("bevy_spawn_group").and_then(|v| v.as_str()) {
        out.spawn_group = group.to_string();
    }
    if let Some(cast_shadow) = val.get("bevy_cast_shadow").and_then(|v| v.as_bool()) {
        out.cast_shadows = cast_shadow;
    }
    if let Some(vlm_shadow) = val.get("bevy_vlm_shadow").and_then(|v| v.as_bool()) {
        out.vlm_shadow = Some(vlm_shadow);
    }
    if let Some(occ_only) = val.get("bevy_vlm_occluder_only").and_then(|v| v.as_bool()) {
        out.vlm_occluder_only = occ_only;
    }
    if let Some(foliage) = val
        .get("bevy_foliage")
        .or_else(|| val.get("bevy_meshlet_foliage"))
        .and_then(|v| v.as_bool())
    {
        out.meshlet_foliage = foliage;
    }
    if let Some(tier) = val.get("bevy_stream_tier").and_then(|v| v.as_str()) {
        out.stream_tier = normalize_stream_tier(tier);
    }
    if let Some(cd) = val.get("bevy_cull_dist").and_then(|v| v.as_f64()) {
        let v = cd as f32;
        out.cull_dist = (v > 0.0 && v.is_finite()).then_some(v);
    }
    if let Some(hg) = val.get("bevy_hlod_group").and_then(|v| v.as_str()) {
        let trimmed = hg.trim();
        out.hlod_group = (!trimmed.is_empty()).then(|| trimmed.to_string());
    }
    if let Some(hd) = val.get("bevy_hlod_dist").and_then(|v| v.as_f64()) {
        let v = hd as f32;
        out.hlod_dist = (v > 0.0 && v.is_finite()).then_some(v);
    }
    if let Some(ht) = val.get("bevy_hlod_tris").and_then(|v| v.as_u64())
        && ht > 0
    {
        out.hlod_tris = Some(ht as usize);
    }
    if let Some(ex) = val.get("bevy_hlod_exclude").and_then(|v| v.as_bool()) {
        out.hlod_exclude = ex;
    }
    out
}

fn gltf_wrap_to_vlm_code(mode: gltf::texture::WrappingMode) -> u8 {
    match mode {
        gltf::texture::WrappingMode::Repeat => 0,
        gltf::texture::WrappingMode::ClampToEdge => 1,
        gltf::texture::WrappingMode::MirroredRepeat => 2,
    }
}

/// 预扫描统计每个 `(mesh_index, prim_index)` 在场景中（非镜像且可渲染节点）的引用次数，用于自动实例化检测
fn count_node_prims(
    gltf: &StreamingGltf,
    node: &gltf::Node,
    parent_world: Mat4,
    parent_tags: &InheritedNodeTags,
    options: &SceneExportOptions<'_>,
    counts: &mut HashMap<(usize, usize), usize>,
) {
    let node_name = node.name().unwrap_or("unnamed_node");
    if options.skip_node_regexes.iter().any(|re| re.is_match(node_name)) {
        return;
    }
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_world * local;
    let tags = resolve_node_tags(node, parent_tags);

    if tags.bevy_tag != "GAME_COLLIDER"
        && tags.bevy_tag != "GAME_SPAWN"
        && tags.bevy_tag != "HLOD_PROXY"
        && let Some(mesh) = node.mesh()
    {
        let inst_count = match gltf.read_node_gpu_instances(node) {
            Ok(Some(mats)) => mats.iter().filter(|m| (world * **m).determinant() > 1e-12).count(),
            _ => usize::from(world.determinant() > 1e-12),
        };
        if inst_count > 0 {
            for (prim_idx, prim) in mesh.primitives().enumerate() {
                if prim.mode() == gltf::mesh::Mode::Triangles {
                    *counts.entry((mesh.index(), prim_idx)).or_insert(0) += inst_count;
                }
            }
        }
    }

    for child in node.children() {
        count_node_prims(gltf, &child, world, &tags, options, counts);
    }
}

/// 清洗单个图元中的退化几何：
/// 1. 过滤越界、重复索引、含 NaN/Inf 顶点与零面积退化三角形（防止 Meshlet BVH/球合并异常）
/// 2. 紧缩重映射顶点数组，丢弃未被引用的游离顶点
fn sanitize_primitive_geometry(
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    world: &Mat4,
    is_foliage: bool,
) -> (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>, Vec<[f32; 2]>, Vec<u32>, usize) {
    let linear = Mat3::from_mat4(*world);
    let max_scale = linear
        .x_axis
        .length()
        .max(linear.y_axis.length())
        .max(linear.z_axis.length())
        .max(1e-6);
    let base_area_sq_eps = if is_foliage { 1e-20 } else { 1e-18 };
    let area_sq_eps = base_area_sq_eps / (max_scale * max_scale * max_scale * max_scale).max(1e-12);

    let mut clean_indices_raw = Vec::with_capacity(indices.len());
    let mut removed = 0usize;
    let vlen = positions.len();

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vlen || i1 >= vlen || i2 >= vlen || i0 == i1 || i1 == i2 || i0 == i2 {
            removed += 1;
            continue;
        }
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            removed += 1;
            continue;
        }
        if (p1 - p0).cross(p2 - p0).length_squared() <= area_sq_eps {
            removed += 1;
            continue;
        }
        clean_indices_raw.push(tri[0]);
        clean_indices_raw.push(tri[1]);
        clean_indices_raw.push(tri[2]);
    }

    if clean_indices_raw.is_empty() {
        return (Vec::new(), None, Vec::new(), Vec::new(), removed);
    }

    // 重映射仅保留被有效三角形引用的顶点
    let mut remap = vec![u32::MAX; vlen];
    let mut new_positions = Vec::new();
    let mut new_normals = normals.as_ref().map(|_| Vec::new());
    let mut new_uvs = Vec::new();
    let mut new_indices = Vec::with_capacity(clean_indices_raw.len());

    for &old_idx in &clean_indices_raw {
        let oi = old_idx as usize;
        let ni = if remap[oi] != u32::MAX {
            remap[oi]
        } else {
            let assigned = new_positions.len() as u32;
            remap[oi] = assigned;
            new_positions.push(positions[oi]);
            if let (Some(src_n), Some(dst_n)) = (&normals, &mut new_normals) {
                let n = Vec3::from_array(src_n[oi]);
                let clean_n = if n.is_finite() && n.length_squared() > 1e-12 {
                    n.normalize().to_array()
                } else {
                    [0.0, 1.0, 0.0]
                };
                dst_n.push(clean_n);
            }
            let uv = uvs[oi];
            new_uvs.push(if uv[0].is_finite() && uv[1].is_finite() {
                uv
            } else {
                [0.0, 0.0]
            });
            assigned
        };
        new_indices.push(ni);
    }

    (new_positions, new_normals, new_uvs, new_indices, removed)
}

pub(crate) fn sanitize_filename(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[inline]
fn apply_hlod_chunk_namespace(base_chunk: String, hlod_group: Option<&str>) -> String {
    match hlod_group.map(str::trim).filter(|s| !s.is_empty()) {
        Some(grp) => format!("hg_{}_{}", sanitize_filename(grp), base_chunk),
        None => base_chunk,
    }
}

fn visit_node(
    node: &gltf::Node,
    parent_world: Mat4,
    parent_is_dynamic_prefix: bool,
    ancestor_filter_matched: bool,
    parent_tags: &InheritedNodeTags,
    ctx: &mut SceneContext<'_>,
) -> Result<(), Box<dyn std::error::Error>> {
    let node_name = node.name().unwrap_or("unnamed_node");
    if ctx
        .options
        .skip_node_regexes
        .iter()
        .any(|re| re.is_match(node_name))
    {
        return Ok(());
    }

    ctx.total_nodes_visited += 1;
    if ctx.total_nodes_visited % 250 == 0 || ctx.last_progress_log.elapsed().as_secs() >= 10 {
        println!(
            "  [3/5 进度] 已遍历 {} 节点 | 静态批次: {} | 独立/实例化: {} | Mesh3d: {} | 唯一VLM代理: {} | 预简化: {} | Resume跳过: {}",
            ctx.total_nodes_visited,
            ctx.static_batches.len(),
            ctx.dynamic_instances.len(),
            ctx.mesh3d_instances.len(),
            ctx.vlm_unique_geoms.len(),
            ctx.presimplified_prims,
            ctx.resumed_assets_skipped,
        );
        let _ = std::io::stdout().flush();
        ctx.last_progress_log = Instant::now();
    }
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_world * local;
    let tags = resolve_node_tags(node, parent_tags);

    let filter_matched = ancestor_filter_matched
        || ctx
            .options
            .filter_node_regexes
            .iter()
            .any(|re| re.is_match(node_name));

    let is_dynamic_by_prefix = parent_is_dynamic_prefix
        || ctx
            .options
            .dynamic_prefixes
            .iter()
            .any(|p| node_name.starts_with(p));

    // 若节点被标记为 Gameplay 标记点，记录其世界位姿后直接跳过网格构建
    if filter_matched && tags.bevy_tag == "GAME_SPAWN" {
        let (scale, rotation, translation) = world.to_scale_rotation_translation();
        ctx.gameplay_markers.push(SceneGameplayMarker {
            name: node_name.to_string(),
            tag: tags.bevy_tag.clone(),
            spawn_group: tags.spawn_group.clone(),
            translation: translation.to_array(),
            rotation: rotation.to_array(),
            scale: scale.to_array(),
        });
    }

    // 1. 提取 KHR_lights_punctual 灯光
    if filter_matched && let Some(light) = node.light() {
        let (_scale, rotation, translation) = world.to_scale_rotation_translation();
        let (kind, inner, outer) = match light.kind() {
            gltf::khr_lights_punctual::Kind::Directional => ("Directional".to_string(), None, None),
            gltf::khr_lights_punctual::Kind::Point => ("Point".to_string(), None, None),
            gltf::khr_lights_punctual::Kind::Spot {
                inner_cone_angle,
                outer_cone_angle,
            } => (
                "Spot".to_string(),
                Some(inner_cone_angle),
                Some(outer_cone_angle),
            ),
        };
        ctx.lights.push(SceneLight {
            name: light.name().unwrap_or(node_name).to_string(),
            kind,
            color: light.color(),
            intensity: light.intensity(),
            range: light.range(),
            inner_cone_angle: inner,
            outer_cone_angle: outer,
            translation: translation.to_array(),
            rotation: rotation.normalize().to_array(),
        });
    }

    // 2. 处理节点上的网格图元（支持 EXT_mesh_gpu_instancing + 零 IO AABB 裁剪）
    if filter_matched && tags.bevy_tag == "GAME_COLLIDER" {
        if node.mesh().is_some() {
            ctx.collider_skipped_count += 1;
        }
    } else if filter_matched
        && tags.bevy_tag != "GAME_SPAWN"
        && let Some(mesh) = node.mesh()
    {
        let mesh_name = mesh.name().unwrap_or("mesh");
        let gpu_instances = ctx.gltf.read_node_gpu_instances(node)?;
        let is_gpu_instanced = gpu_instances.as_ref().map(|v| v.len() > 1).unwrap_or(false);
        let world_transforms: Vec<Mat4> = match gpu_instances {
            Some(locals) => locals.into_iter().map(|m| world * m).collect(),
            None => vec![world],
        };

        ctx.mesh_cache.clear();
        for (prim_idx, primitive) in mesh.primitives().enumerate() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }

            let gltf_mat = primitive.material();
            let mat_name = gltf_mat.name().unwrap_or("unnamed");
            if ctx
                .options
                .skip_mesh_regexes
                .iter()
                .any(|re| re.is_match(mesh_name) || re.is_match(mat_name) || re.is_match(node_name))
            {
                ctx.crop_skipped_prims += 1;
                continue;
            }

            // 零 IO 检查 accessor 包围盒与 --crop-aabb 重叠性
            let active_worlds: Vec<Mat4> = if let Some((cmin, cmax)) = ctx.options.crop_aabb {
                if let Some((lmin, lmax)) = StreamingGltf::primitive_accessor_aabb(&primitive) {
                    world_transforms
                        .iter()
                        .copied()
                        .filter(|w| {
                            let (wmin, wmax) = transform_local_aabb(lmin, lmax, w);
                            aabb_overlaps_3d(wmin, wmax, cmin, cmax)
                        })
                        .collect()
                } else {
                    world_transforms.clone()
                }
            } else {
                world_transforms.clone()
            };
            if active_worlds.is_empty() {
                ctx.crop_skipped_prims += 1;
                continue;
            }

            let alpha_mode = gltf_mat.alpha_mode();
            let transmission = StreamingGltf::material_transmission_factor(&gltf_mat);
            let is_transmissive = transmission > 0.01;
            let force_lod_alpha_mask = tags.bevy_tag == "MESH3D_LOD"
                && alpha_mode == gltf::material::AlphaMode::Blend
                && !is_transmissive
                && !ctx.options.lod_keep_blend;
            if force_lod_alpha_mask {
                println!(
                    "  [优化] MESH3D_LOD 节点 '{}' 使用的 AlphaBlend 材质 '{}' 已自动转为 AlphaMode::Mask",
                    node_name, mat_name
                );
            }
            let mat_id = register_or_get_material(
                &gltf_mat,
                force_lod_alpha_mask,
                if is_transmissive { Some(transmission) } else { None },
                ctx,
            );

            let is_foliage = tags.meshlet_foliage
                || ctx.options.foliage_meshlet
                || (alpha_mode == gltf::material::AlphaMode::Opaque
                    && !is_transmissive
                    && gltf_mat.double_sided()
                    && is_true_foliage_candidate(node_name, mesh_name, mat_name));

            let is_hlod_proxy = tags.bevy_tag == "HLOD_PROXY";
            let prim_usage = ctx
                .prim_usage_counts
                .get(&(mesh.index(), prim_idx))
                .copied()
                .unwrap_or(1);
            let route_to_mesh3d = !is_hlod_proxy
                && (tags.bevy_tag == "MESH3D_LOD"
                    || tags.bevy_tag == "MESH3D_TRANS"
                    || alpha_mode != gltf::material::AlphaMode::Opaque
                    || is_transmissive);
            let auto_instanced = !is_hlod_proxy
                && (is_gpu_instanced
                    || (ctx.options.auto_instance_min > 0
                        && prim_usage >= ctx.options.auto_instance_min
                        && active_worlds.iter().all(|w| w.determinant() > 1e-12)));
            let is_dynamic_instance = is_dynamic_by_prefix
                || tags.bevy_tag == "MESHLET_DYN"
                || tags.bevy_tag == "MESH3D_DYN"
                || node.skin().is_some();
            let will_merge_static = !is_hlod_proxy
                && !route_to_mesh3d
                && ctx.options.merge_by_material
                && !is_dynamic_by_prefix
                && tags.bevy_tag != "MESHLET_DYN"
                && !auto_instanced;

            let rule_ratio = ctx
                .options
                .presimplify_rules
                .iter()
                .find(|(re, _)| {
                    re.is_match(mesh_name) || re.is_match(node_name) || re.is_match(mat_name)
                })
                .map(|(_, r)| *r)
                .or(ctx.options.presimplify_ratio);
            let ratio_key = (rule_ratio.unwrap_or(1.0) * 1000.0).round() as u32;
            let geom_cache_key = (mesh.index(), prim_idx, is_foliage, ratio_key);

            let hlod_candidate_non_merged = ctx.options.hlod.enabled
                && ctx.options.hlod.hlod_only
                && !is_hlod_proxy
                && !route_to_mesh3d
                && !will_merge_static
                && !is_dynamic_instance
                && !is_foliage
                && !tags.hlod_exclude;

            let need_vlm_or_ao_this_prim =
                !ctx.options.hlod.hlod_only
                    && !is_hlod_proxy
                    && (ctx.options.vlm.enabled || (ctx.options.ao.is_active() && !ctx.options.vlm_only))
                    && !is_dynamic_instance
                    && tags.vlm_shadow != Some(false)
                    && !is_transmissive;

            // 快路径：重复实例化 Meshlet 资产 & VLM 代理已缓存时，彻底跳过读取/解压/清洗/减面
            if !is_hlod_proxy
                && !route_to_mesh3d
                && !will_merge_static
                && !ctx.options.vlm_only
                && !ctx.options.hlod.hlod_only
                && let Some((rel_mesh_path, rel_proxy_path, aabb_min, aabb_max)) =
                    ctx.dynamic_assets_cache.get(&(mesh.index(), prim_idx, is_foliage)).cloned()
                && (!need_vlm_or_ao_this_prim
                    || ctx.vlm_unique_geoms.contains_key(&(mesh.index(), prim_idx, false)))
                && (!hlod_candidate_non_merged || ctx.prim_geom_cache.contains_key(&geom_cache_key))
            {
                if auto_instanced {
                    ctx.auto_instanced_count += active_worlds.len();
                }
                let local_center = (Vec3::from_array(aabb_min) + Vec3::from_array(aabb_max)) * 0.5;
                if need_vlm_or_ao_this_prim
                    && let Some(geom) = ctx.vlm_unique_geoms.get(&(mesh.index(), prim_idx, false)).cloned()
                {
                    let mat_info = ctx.vlm_materials.get(mat_id as usize).copied().unwrap_or(VlmMaterialInfo {
                        diffuse_albedo: [0.5, 0.5, 0.5],
                        emissive: [0.0, 0.0, 0.0],
                        double_sided: false,
                    });
                    for inst_world in &active_worlds {
                        let (wmin, wmax) = transform_local_aabb(aabb_min, aabb_max, inst_world);
                        ctx.vlm_placements.push(VlmPlacement {
                            geom: geom.clone(),
                            world: Some(*inst_world),
                            aabb_min: wmin,
                            aabb_max: wmax,
                            mat_info,
                            uv_tf: None,
                            alpha_mask_id: u32::MAX,
                            alpha_cutoff: 0.5,
                            occluder_only: tags.vlm_occluder_only,
                            transmission_pass_prob: 0.0,
                        });
                    }
                    if tags.vlm_occluder_only && ctx.options.vlm.enabled {
                        ctx.vlm_opaque_occluder_prims += active_worlds.len();
                    }
                }
                let cached_hlod_geom = if hlod_candidate_non_merged
                    && let Some(cg) = ctx.prim_geom_cache.get(&geom_cache_key)
                {
                    let local_n =
                        ensure_local_normals(&cg.positions, cg.normals.as_deref(), &cg.indices);
                    Some(Arc::new(HlodSharedGeometry {
                        positions: cg.positions.clone(),
                        normals: local_n,
                        uvs: cg.uvs.clone(),
                        indices: cg.indices.clone(),
                    }))
                } else {
                    None
                };
                for (inst_idx, inst_world) in active_worlds.iter().enumerate() {
                    let world_center = inst_world.transform_point3(local_center);
                    let base_chunk = compute_chunk_id(world_center, &tags.chunk, ctx.options.grid_size);
                    let effective_chunk =
                        apply_hlod_chunk_namespace(base_chunk, tags.hlod_group.as_deref());
                    let (scale, rotation, translation) = inst_world.to_scale_rotation_translation();
                    let inst_name = if active_worlds.len() > 1 {
                        format!("{node_name}__i{inst_idx}")
                    } else {
                        node_name.to_string()
                    };
                    if let Some(ref shared_geom) = cached_hlod_geom {
                        let (wmin, wmax) = transform_local_aabb(aabb_min, aabb_max, inst_world);
                        let world_diag = (Vec3::from_array(wmax) - Vec3::from_array(wmin))
                            .max(Vec3::ZERO)
                            .length();
                        let tier_kind = classify_hlod_stream_tier(
                            tags.stream_tier.as_deref(),
                            false,
                            false,
                            &inst_name,
                            &rel_mesh_path,
                            mat_name,
                            world_diag,
                        );
                        if ctx.hlod_allowed_tiers.is_empty()
                            || ctx.hlod_allowed_tiers.contains(&tier_kind)
                        {
                            let tier_short = tier_kind.short_label().to_string();
                            let chunk_label = format!("{}::{}", effective_chunk, tier_short);
                            ctx.hlod_inputs.push(HlodInputMesh {
                                chunk_label,
                                tier_short_label: tier_short,
                                instance_name: inst_name.clone(),
                                hlod_group: tags.hlod_group.clone(),
                                hlod_dist: tags.hlod_dist,
                                hlod_target_tris: tags.hlod_tris,
                                material_id: mat_id,
                                world: *inst_world,
                                geom: Arc::clone(shared_geom),
                                world_aabb_min: wmin,
                                world_aabb_max: wmax,
                            });
                        }
                    }
                    ctx.dynamic_instances.push(SceneMeshletInstance {
                        name: inst_name,
                        chunk: effective_chunk,
                        mesh: rel_mesh_path.clone(),
                        proxy_mesh: rel_proxy_path.clone(),
                        material_id: mat_id,
                        translation: translation.to_array(),
                        rotation: rotation.to_array(),
                        scale: scale.to_array(),
                        aabb_min,
                        aabb_max,
                        dynamic: is_dynamic_instance,
                        cast_shadows: tags.cast_shadows,
                        stream_tier: tags.stream_tier.clone(),
                        cull_dist: tags.cull_dist,
                        hlod_group: tags.hlod_group.clone(),
                    });
                }
                continue;
            }

            // `--resume` 零解压/零简化早退（独立 Meshlet）：磁盘已存在完好高模（且所需代理亦已就绪）时，直接用 glTF accessor AABB 发射实例
            if ctx.options.resume
                && !ctx.options.rebuild_proxies
                && !ctx.options.vlm_only
                && !ctx.options.hlod.hlod_only
                && !is_hlod_proxy
                && !route_to_mesh3d
                && !will_merge_static
                && !need_vlm_or_ao_this_prim
                && !hlod_candidate_non_merged
                && !is_hidden_light_blocker(mesh_name, node_name)
                && let Some((aabb_min, aabb_max)) = StreamingGltf::primitive_accessor_aabb(&primitive)
            {
                let foliage_tag = if is_foliage { "_foliage" } else { "" };
                let rel_mesh_path = format!(
                    "meshes/{}_mesh_{}_prim_{}{}.meshlet_mesh",
                    ctx.options.input_stem,
                    mesh.index(),
                    prim_idx,
                    foliage_tag
                );
                if already_exists_non_empty(&ctx.options.out_dir.join(&rel_mesh_path), true) {
                    let accessor_tris = primitive
                        .indices()
                        .map(|acc| acc.count() / 3)
                        .unwrap_or_else(|| {
                            primitive
                                .get(&gltf::Semantic::Positions)
                                .map(|acc| acc.count() / 3)
                                .unwrap_or(0)
                        });
                    let (ref_wmin, ref_wmax) =
                        transform_local_aabb(aabb_min, aabb_max, &active_worlds[0]);
                    let ref_diag = (Vec3::from_array(ref_wmax) - Vec3::from_array(ref_wmin))
                        .max(Vec3::ZERO)
                        .length();
                    let eff_proxy_tris = compute_adaptive_proxy_tris_for_kind(
                        ctx.options.proxy_max_tris,
                        accessor_tris,
                        ref_diag,
                        false,
                        is_foliage,
                    );
                    let proxy_rel_candidate = format!(
                        "meshes/{}_mesh_{}_prim_{}{}_proxy.meshlet_mesh",
                        ctx.options.input_stem,
                        mesh.index(),
                        prim_idx,
                        foliage_tag
                    );
                    let proxy_exists =
                        already_exists_non_empty(&ctx.options.out_dir.join(&proxy_rel_candidate), true);
                    let needs_proxy = eff_proxy_tris > 0
                        && accessor_tris > eff_proxy_tris.saturating_mul(3) / 2;
                    if !needs_proxy || proxy_exists {
                        let rel_proxy_path = proxy_exists.then_some(proxy_rel_candidate);
                        let key = (mesh.index(), prim_idx, is_foliage);
                        if !ctx.dynamic_assets_cache.contains_key(&key) {
                            ctx.resumed_assets_skipped += 1;
                            if is_foliage {
                                ctx.foliage_meshlet_assets += 1;
                            }
                            ctx.dynamic_assets_cache.insert(
                                key,
                                (
                                    rel_mesh_path.clone(),
                                    rel_proxy_path.clone(),
                                    aabb_min,
                                    aabb_max,
                                ),
                            );
                        }
                        if auto_instanced {
                            ctx.auto_instanced_count += active_worlds.len();
                        }
                        let local_center =
                            (Vec3::from_array(aabb_min) + Vec3::from_array(aabb_max)) * 0.5;
                        for (inst_idx, inst_world) in active_worlds.iter().enumerate() {
                            let world_center = inst_world.transform_point3(local_center);
                            let base_chunk = compute_chunk_id(
                                world_center,
                                &tags.chunk,
                                ctx.options.grid_size,
                            );
                            let effective_chunk =
                                apply_hlod_chunk_namespace(base_chunk, tags.hlod_group.as_deref());
                            let (scale, rotation, translation) =
                                inst_world.to_scale_rotation_translation();
                            let inst_name = if active_worlds.len() > 1 {
                                format!("{node_name}__i{inst_idx}")
                            } else {
                                node_name.to_string()
                            };
                            ctx.dynamic_instances.push(SceneMeshletInstance {
                                name: inst_name,
                                chunk: effective_chunk,
                                mesh: rel_mesh_path.clone(),
                                proxy_mesh: rel_proxy_path.clone(),
                                material_id: mat_id,
                                translation: translation.to_array(),
                                rotation: rotation.to_array(),
                                scale: scale.to_array(),
                                aabb_min,
                                aabb_max,
                                dynamic: is_dynamic_instance,
                                cast_shadows: tags.cast_shadows,
                                stream_tier: tags.stream_tier.clone(),
                                cull_dist: tags.cull_dist,
                                hlod_group: tags.hlod_group.clone(),
                            });
                        }
                        continue;
                    }
                }
            }

            // `--resume` 零解压/零抽稀早退（Mesh3d LOD）：磁盘 `.mesh3d_lod` 已存在时直接发射实例
            if ctx.options.resume
                && !ctx.options.vlm_only
                && !ctx.options.hlod.hlod_only
                && route_to_mesh3d
                && !is_hlod_proxy
                && !need_vlm_or_ao_this_prim
                && !is_hidden_light_blocker(mesh_name, node_name)
                && let Some((local_min, local_max)) = StreamingGltf::primitive_accessor_aabb(&primitive)
            {
                let effective_tag = if tags.bevy_tag == "MESH3D_TRANS"
                    || is_transmissive
                    || (tags.bevy_tag != "MESH3D_LOD"
                        && alpha_mode == gltf::material::AlphaMode::Blend)
                {
                    "MESH3D_TRANS"
                } else {
                    "MESH3D_LOD"
                };
                let default_ratios: &[f32] = if effective_tag == "MESH3D_TRANS" {
                    &[1.0]
                } else {
                    &[1.0, 0.4, 0.15]
                };
                let default_dists: &[f32] = if effective_tag == "MESH3D_TRANS" {
                    &[18.0, 30.0]
                } else if let Some(custom_foliage) = ctx.options.foliage_lod_dists {
                    custom_foliage
                } else {
                    &[18.0, 45.0, 120.0]
                };
                let ratios = parse_lod_ratios(tags.lod_ratios.as_deref(), default_ratios);
                let lod_distances = parse_lod_distances(tags.lod_dists.as_deref(), default_dists);
                let ratios_sig = ratios
                    .iter()
                    .map(|r| format!("{:.3}", r))
                    .collect::<Vec<_>>()
                    .join("_");
                let cache_key = (mesh.index(), prim_idx, ratios_sig.clone());
                let rel_path = format!(
                    "meshes/{}_m3d_{}_{}_{}.mesh3d_lod",
                    ctx.options.input_stem,
                    mesh.index(),
                    prim_idx,
                    ratios_sig
                );
                let cache_hit_or_disk = ctx.mesh3d_assets_cache.contains_key(&cache_key)
                    || already_exists_non_empty(&ctx.options.out_dir.join(&rel_path), true);
                if cache_hit_or_disk {
                    let (rel_mesh_path, aabb_min, aabb_max, recentered) =
                        if let Some(cached) = ctx.mesh3d_assets_cache.get(&cache_key) {
                            cached.clone()
                        } else {
                            let center =
                                (Vec3::from_array(local_min) + Vec3::from_array(local_max)) * 0.5;
                            let aabb_min = [
                                local_min[0] - center.x,
                                local_min[1] - center.y,
                                local_min[2] - center.z,
                            ];
                            let aabb_max = [
                                local_max[0] - center.x,
                                local_max[1] - center.y,
                                local_max[2] - center.z,
                            ];
                            ctx.resumed_assets_skipped += 1;
                            let entry = (rel_path, aabb_min, aabb_max, center.to_array());
                            ctx.mesh3d_assets_cache.insert(cache_key, entry.clone());
                            entry
                        };
                    let local_center =
                        (Vec3::from_array(local_min) + Vec3::from_array(local_max)) * 0.5;
                    let center_vec = Vec3::from_array(recentered);
                    for (inst_idx, inst_world) in active_worlds.iter().enumerate() {
                        let world_center = inst_world.transform_point3(local_center);
                        let effective_chunk =
                            compute_chunk_id(world_center, &tags.chunk, ctx.options.grid_size);
                        let (scale, rotation, mut translation) =
                            inst_world.to_scale_rotation_translation();
                        if center_vec.length_squared() > 1e-6 {
                            translation += rotation * (scale * center_vec);
                        }
                        let inst_name = if active_worlds.len() > 1 {
                            format!("{node_name}__i{inst_idx}")
                        } else {
                            node_name.to_string()
                        };
                        ctx.mesh3d_instances.push(SceneMesh3dInstance {
                            name: inst_name,
                            chunk: effective_chunk,
                            tag: effective_tag.to_string(),
                            mesh: rel_mesh_path.clone(),
                            material_id: mat_id,
                            translation: translation.to_array(),
                            rotation: rotation.to_array(),
                            scale: scale.to_array(),
                            aabb_min,
                            aabb_max,
                            lod_distances: lod_distances.clone(),
                            cast_shadows: tags.cast_shadows,
                            stream_tier: tags.stream_tier.clone(),
                            cull_dist: tags.cull_dist,
                        });
                    }
                    continue;
                }
            }

            // 合并静态图元并行分波路径：仅在主线程读取原始数据，将最耗时的清洗退化面 + presimplify_geometry 分波并行到所有核心
            if will_merge_static
                && !is_hlod_proxy
                && !route_to_mesh3d
                && !is_hidden_light_blocker(mesh_name, node_name)
                && !ctx.prim_geom_cache.contains_key(&geom_cache_key)
            {
                let Some(raw) = ctx
                    .gltf
                    .read_primitive_geometry(&primitive, &mut ctx.mesh_cache)
                    .map_err(|e| format!("读取图元 {mesh_name}#{prim_idx} 失败: {e}"))?
                else {
                    continue;
                };
                if raw.indices.len() < 3 {
                    continue;
                }
                let raw_tris = raw.indices.len() / 3;
                let is_large_architectural_surface = mesh_name.contains("Floor_A")
                    || mesh_name.contains("Platform_A")
                    || mesh_name.contains("CupolaInterior")
                    || mat_name.contains("Floor_MarbleDarkGrey")
                    || mat_name.contains("CupolaInterior");
                let detail_boost = ctx
                    .options
                    .detail_boost_rules
                    .iter()
                    .find(|(re, _, _)| {
                        re.is_match(mesh_name) || re.is_match(node_name) || re.is_match(mat_name)
                    })
                    .map(|(_, max_tris, err_m)| (*max_tris, *err_m));
                let simplify_profile = match detail_boost {
                    Some((_, err_m)) => SimplifyProfile::Tight(err_m),
                    None => SimplifyProfile::Standard,
                };
                let effective_max_prim = if ctx.options.max_prim_tris > 0 || detail_boost.is_some() {
                    Some(if let Some((boost_tris, _)) = detail_boost {
                        boost_tris.max(ctx.options.max_prim_tris)
                    } else if is_large_architectural_surface {
                        ctx.options.max_prim_tris.max(45_000)
                    } else {
                        ctx.options.max_prim_tris
                    })
                } else {
                    None
                };
                let batch_vlm_mode = if tags.vlm_shadow == Some(false) {
                    ctx.vlm_excluded_foliage_prims += active_worlds.len();
                    StaticBatchVlmMode::Excluded
                } else if tags.vlm_occluder_only {
                    ctx.vlm_opaque_occluder_prims += active_worlds.len();
                    StaticBatchVlmMode::OccluderOnly
                } else {
                    StaticBatchVlmMode::Normal
                };
                ctx.pending_static_merge_tris += raw_tris;
                ctx.pending_static_merges.push(PendingStaticMergeJob {
                    node_name: node_name.to_string(),
                    positions: raw.positions,
                    normals: raw.normals,
                    uvs: raw.uvs,
                    indices: raw.indices,
                    active_worlds,
                    is_foliage,
                    can_use_fast_sloppy: ctx.options.vlm_only || ctx.options.hlod.hlod_only,
                    rule_ratio,
                    effective_max_prim,
                    simplify_profile,
                    chunk_tag: tags.chunk.clone(),
                    stream_tier: tags.stream_tier.clone(),
                    mat_id,
                    cast_shadows: tags.cast_shadows,
                    batch_vlm_mode,
                    cull_dist: tags.cull_dist,
                    hlod_group: tags.hlod_group.clone(),
                    hlod_dist: tags.hlod_dist,
                    hlod_tris: tags.hlod_tris,
                    hlod_exclude: tags.hlod_exclude,
                });
                if ctx.pending_static_merges.len() >= 32
                    || ctx.pending_static_merge_tris >= 2_500_000
                {
                    flush_pending_static_merges(ctx);
                }
                continue;
            }

            let can_use_fast_sloppy = if ctx.options.vlm_only || ctx.options.hlod.hlod_only {
                true
            } else if ctx.options.resume
                && !ctx.options.rebuild_proxies
                && !is_hlod_proxy
                && !will_merge_static
                && !route_to_mesh3d
            {
                let foliage_tag = if is_foliage { "_foliage" } else { "" };
                let rel_path = format!(
                    "meshes/{}_mesh_{}_prim_{}{}.meshlet_mesh",
                    ctx.options.input_stem,
                    mesh.index(),
                    prim_idx,
                    foliage_tag
                );
                let proxy_path = format!(
                    "meshes/{}_mesh_{}_prim_{}{}_proxy.meshlet_mesh",
                    ctx.options.input_stem,
                    mesh.index(),
                    prim_idx,
                    foliage_tag
                );
                already_exists_non_empty(&ctx.options.out_dir.join(&rel_path), true)
                    && (ctx.options.proxy_max_tris == 0
                        || already_exists_non_empty(&ctx.options.out_dir.join(&proxy_path), true))
            } else {
                false
            };

            let (positions, normals, uvs, indices) =
                if let Some(cached) = ctx.prim_geom_cache.get(&geom_cache_key).cloned() {
                    (
                        cached.positions.clone(),
                        cached.normals.clone(),
                        cached.uvs.clone(),
                        cached.indices.clone(),
                    )
                } else {
                    let Some(raw) = ctx
                        .gltf
                        .read_primitive_geometry(&primitive, &mut ctx.mesh_cache)
                        .map_err(|e| format!("读取图元 {mesh_name}#{prim_idx} 失败: {e}"))?
                    else {
                        continue;
                    };
                    if raw.indices.len() < 3 {
                        continue;
                    }

                    // 清洗退化零面积三角形、非法索引及 NaN
                    let orig_tris = raw.indices.len() / 3;
                    let ref_world = active_worlds[0];
                    let (mut positions, mut normals, mut uvs, mut indices, removed_deg) =
                        sanitize_primitive_geometry(
                            raw.positions,
                            raw.normals,
                            raw.uvs,
                            raw.indices,
                            &ref_world,
                            is_foliage,
                        );
                    ctx.degenerate_tris_removed += removed_deg;
                    let kept_tris = indices.len() / 3;
                    if orig_tris > 0 && (kept_tris == 0 || removed_deg * 2 >= orig_tris) {
                        let linear = Mat3::from_mat4(ref_world);
                        let max_scale = linear
                            .x_axis
                            .length()
                            .max(linear.y_axis.length())
                            .max(linear.z_axis.length());
                        println!(
                            "  [警告] 节点 '{}' 原有 {} 个三角面，清洗后剩 {} 面 (world_scale={:.4})",
                            node_name, orig_tris, kept_tris, max_scale
                        );
                    }
                    if indices.len() < 3 {
                        ctx.degenerate_prims_skipped += 1;
                        continue;
                    }

                    // 按 --presimplify-rule / --presimplify-ratio / --max-prim-tris 预简化
                    let cur_tris = indices.len() / 3;
                    let mut target_tris = rule_ratio
                        .map(|r| ((cur_tris as f32 * r).round() as usize).max(16))
                        .unwrap_or(cur_tris);
                    let is_large_architectural_surface = mesh_name.contains("Floor_A")
                        || mesh_name.contains("Platform_A")
                        || mesh_name.contains("CupolaInterior")
                        || mat_name.contains("Floor_MarbleDarkGrey")
                        || mat_name.contains("CupolaInterior");
                    let detail_boost = ctx
                        .options
                        .detail_boost_rules
                        .iter()
                        .find(|(re, _, _)| {
                            re.is_match(mesh_name) || re.is_match(node_name) || re.is_match(mat_name)
                        })
                        .map(|(_, max_tris, err_m)| (*max_tris, *err_m));
                    let simplify_profile = match detail_boost {
                        Some((_, err_m)) => SimplifyProfile::Tight(err_m),
                        None => SimplifyProfile::Standard,
                    };
                    if ctx.options.max_prim_tris > 0 || detail_boost.is_some() {
                        let effective_max_prim = if let Some((boost_tris, _)) = detail_boost {
                            boost_tris.max(ctx.options.max_prim_tris)
                        } else if is_large_architectural_surface {
                            ctx.options.max_prim_tris.max(45_000)
                        } else {
                            ctx.options.max_prim_tris
                        };
                        if target_tris > effective_max_prim {
                            target_tris = effective_max_prim;
                        }
                    }
                    if target_tris < cur_tris {
                        let (sp, sn, su, si, did_simplify) = if can_use_fast_sloppy {
                            simplify_proxy_sloppy(positions, normals, uvs, indices, target_tris)
                        } else {
                            presimplify_geometry(
                                positions,
                                normals,
                                uvs,
                                indices,
                                target_tris,
                                is_foliage,
                                simplify_profile,
                            )
                        };
                        positions = sp;
                        normals = sn;
                        uvs = su;
                        indices = si;
                        if did_simplify {
                            ctx.presimplified_prims += 1;
                        }
                    }
                    if indices.len() < 3 {
                        ctx.degenerate_prims_skipped += 1;
                        continue;
                    }

                    let prim_tris = indices.len() / 3;
                    const PRIM_CACHE_MAX_TRIS: usize = 24_000_000;
                    if prim_usage > 1 && ctx.prim_geom_cache_tris + prim_tris <= PRIM_CACHE_MAX_TRIS {
                        ctx.prim_geom_cache_tris += prim_tris;
                        ctx.prim_geom_cache.insert(
                            geom_cache_key,
                            Arc::new(CachedPrimGeom {
                                positions: positions.clone(),
                                normals: normals.clone(),
                                uvs: uvs.clone(),
                                indices: indices.clone(),
                            }),
                        );
                    }
                    (positions, normals, uvs, indices)
                };

            // 二次基于精细/简化后局部包围盒的精确实例筛选（防止仅 accessor 粗盒重叠但实例实际在外的误留）
            let (local_min, local_max) = compute_local_aabb(&positions);
            let local_center = (Vec3::from_array(local_min) + Vec3::from_array(local_max)) * 0.5;

            // 不可见挡光体（SM_*LightBlocker*）：仅作为 VLM 遮挡几何参与光照烘焙，绝不导出可渲染 Meshlet，
            // 否则其 ~2.4 m² 的灰色双面大三角会出现在门洞后方并随 LOD 切换闪烁。
            if is_hlod_proxy {
                if ctx.options.hlod.enabled {
                    let group_name = tags
                        .hlod_group
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(node_name)
                        .to_string();
                    let safe_grp = sanitize_filename(&group_name);
                    let rel_path = format!(
                        "hlod/{}_proxy_{}_{}_{}.mesh3d_lod",
                        ctx.options.input_stem,
                        safe_grp,
                        mesh.index(),
                        prim_idx
                    );
                    let abs_path = ctx.options.out_dir.join(&rel_path);
                    let center = local_center;
                    let aabb_min = [
                        local_min[0] - center.x,
                        local_min[1] - center.y,
                        local_min[2] - center.z,
                    ];
                    let aabb_max = [
                        local_max[0] - center.x,
                        local_max[1] - center.y,
                        local_max[2] - center.z,
                    ];
                    if !already_exists_non_empty(&abs_path, ctx.options.resume) {
                        let mut centered_positions = positions;
                        if center.length_squared() > 1e-6 {
                            for p in &mut centered_positions {
                                p[0] -= center.x;
                                p[1] -= center.y;
                                p[2] -= center.z;
                            }
                        }
                        let local_normals =
                            ensure_local_normals(&centered_positions, normals.as_deref(), &indices);
                        ctx.pending_jobs.push(PendingAssetJob::Mesh3d {
                            abs_path,
                            positions: centered_positions,
                            normals: local_normals,
                            uvs,
                            indices,
                            ratios: vec![1.0],
                            debug_name: format!("hlod_proxy_{group_name}#{prim_idx}"),
                        });
                        if ctx.pending_jobs.len() >= 16 {
                            flush_pending_jobs(&mut ctx.pending_jobs)?;
                        }
                    } else {
                        ctx.resumed_assets_skipped += 1;
                    }
                    for inst_world in &active_worlds {
                        let (scale, rotation, mut translation) =
                            inst_world.to_scale_rotation_translation();
                        if center.length_squared() > 1e-6 {
                            translation += rotation * (scale * center);
                        }
                        ctx.manual_hlod_proxies.push(ManualHlodProxyInput {
                            group: group_name.clone(),
                            mesh: rel_path.clone(),
                            material_id: mat_id,
                            translation: translation.to_array(),
                            rotation: rotation.to_array(),
                            scale: scale.to_array(),
                            aabb_min,
                            aabb_max,
                            switch_distance: tags.hlod_dist,
                        });
                    }
                }
                continue;
            }

            if is_hidden_light_blocker(mesh_name, node_name) {
                if !ctx.options.hlod.hlod_only && ctx.options.vlm.enabled && !is_transmissive {
                    let local_n = ensure_local_normals(&positions, normals.as_deref(), &indices);
                    let mat_info = ctx
                        .vlm_materials
                        .get(mat_id as usize)
                        .copied()
                        .unwrap_or(VlmMaterialInfo {
                            diffuse_albedo: [0.5, 0.5, 0.5],
                            emissive: [0.0, 0.0, 0.0],
                            double_sided: true,
                        });
                    let geom = get_or_insert_vlm_geom(
                        &mut ctx.vlm_unique_geoms,
                        (mesh.index(), prim_idx, false),
                        &positions,
                        &local_n,
                        None,
                        &indices,
                    );
                    for inst_world in &active_worlds {
                        let (wmin, wmax) = transform_local_aabb(local_min, local_max, inst_world);
                        ctx.vlm_placements.push(VlmPlacement {
                            geom: geom.clone(),
                            world: Some(*inst_world),
                            aabb_min: wmin,
                            aabb_max: wmax,
                            mat_info,
                            uv_tf: None,
                            alpha_mask_id: u32::MAX,
                            alpha_cutoff: 0.5,
                            occluder_only: true,
                            transmission_pass_prob: 0.0,
                        });
                    }
                    ctx.vlm_opaque_occluder_prims += active_worlds.len();
                }
                println!(
                    "  [LightBlocker] '{}' / '{}' 仅作 VLM 遮挡体，已跳过 Meshlet 导出",
                    node_name, mesh_name
                );
                continue;
            }

            if route_to_mesh3d {
                let effective_tag = if tags.bevy_tag == "MESH3D_TRANS"
                    || is_transmissive
                    || (tags.bevy_tag != "MESH3D_LOD"
                        && alpha_mode == gltf::material::AlphaMode::Blend)
                {
                    "MESH3D_TRANS"
                } else {
                    "MESH3D_LOD"
                };

                let default_ratios: &[f32] = if effective_tag == "MESH3D_TRANS" {
                    &[1.0]
                } else {
                    &[1.0, 0.4, 0.15]
                };
                let default_dists: &[f32] = if effective_tag == "MESH3D_TRANS" {
                    &[18.0, 30.0]
                } else if let Some(custom_foliage) = ctx.options.foliage_lod_dists {
                    custom_foliage
                } else {
                    &[18.0, 45.0, 120.0]
                };

                let ratios = parse_lod_ratios(tags.lod_ratios.as_deref(), default_ratios);
                let lod_distances = parse_lod_distances(tags.lod_dists.as_deref(), default_dists);
                let ratios_sig = ratios
                    .iter()
                    .map(|r| format!("{:.3}", r))
                    .collect::<Vec<_>>()
                    .join("_");

                let is_vlm_translucent = ctx.options.vlm.enabled
                    && ctx.options.vlm.translucent_transmission
                    && !is_dynamic_by_prefix
                    && tags.bevy_tag != "MESHLET_DYN"
                    && tags.bevy_tag != "MESH3D_DYN"
                    && node.skin().is_none()
                    && tags.vlm_shadow != Some(false)
                    && (is_transmissive
                        || tags.bevy_tag == "MESH3D_TRANS"
                        || (alpha_mode == gltf::material::AlphaMode::Blend && !force_lod_alpha_mask));

                let vlm_excluded = is_dynamic_by_prefix
                    || tags.bevy_tag == "MESHLET_DYN"
                    || tags.bevy_tag == "MESH3D_DYN"
                    || tags.vlm_shadow == Some(false)
                    || (is_transmissive && !is_vlm_translucent)
                    || node.skin().is_some();

                let effective_is_mask =
                    alpha_mode == gltf::material::AlphaMode::Mask || force_lod_alpha_mask;

                if !ctx.options.hlod.hlod_only
                    && (ctx.options.vlm.enabled || (ctx.options.ao.is_active() && !ctx.options.vlm_only))
                {
                    if vlm_excluded {
                        if ctx.options.vlm.enabled {
                            ctx.vlm_excluded_foliage_prims += active_worlds.len();
                        }
                    } else if alpha_mode == gltf::material::AlphaMode::Opaque && !is_vlm_translucent {
                        let local_n = ensure_local_normals(&positions, normals.as_deref(), &indices);
                        let mat_info = ctx
                            .vlm_materials
                            .get(mat_id as usize)
                            .copied()
                            .unwrap_or(VlmMaterialInfo {
                                diffuse_albedo: [0.5, 0.5, 0.5],
                                emissive: [0.0, 0.0, 0.0],
                                double_sided: false,
                            });
                        let geom = get_or_insert_vlm_geom(
                            &mut ctx.vlm_unique_geoms,
                            (mesh.index(), prim_idx, false),
                            &positions,
                            &local_n,
                            None,
                            &indices,
                        );
                        for inst_world in &active_worlds {
                            let (wmin, wmax) = transform_local_aabb(local_min, local_max, inst_world);
                            ctx.vlm_placements.push(VlmPlacement {
                                geom: geom.clone(),
                                world: Some(*inst_world),
                                aabb_min: wmin,
                                aabb_max: wmax,
                                mat_info,
                                uv_tf: None,
                                alpha_mask_id: u32::MAX,
                                alpha_cutoff: 0.5,
                                occluder_only: tags.vlm_occluder_only,
                                transmission_pass_prob: 0.0,
                            });
                        }
                        if tags.vlm_occluder_only {
                            ctx.vlm_opaque_occluder_prims += active_worlds.len();
                        }
                    } else if is_vlm_translucent || (ctx.options.vlm.alpha_mask_shadows && effective_is_mask) {
                        let base_alpha = gltf_mat.pbr_metallic_roughness().base_color_factor()[3];
                        let raw_cutoff = gltf_mat.alpha_cutoff().unwrap_or(0.5);
                        let pass_prob = if is_vlm_translucent {
                            if is_transmissive {
                                transmission.clamp(0.15, 0.95)
                            } else {
                                (1.0 - base_alpha).clamp(0.2, 0.92)
                            }
                        } else {
                            0.0
                        };
                        if is_vlm_translucent || (base_alpha > 1e-4 && raw_cutoff <= base_alpha) {
                            let base_info = gltf_mat.pbr_metallic_roughness().base_color_texture();
                            let mask_id_opt = if ctx.options.vlm.alpha_mask_shadows {
                                if let Some(ref info) = base_info {
                                    let img_idx = info.texture().source().index();
                                    let sampler = info.texture().sampler();
                                    let wrap_u = gltf_wrap_to_vlm_code(sampler.wrap_s());
                                    let wrap_v = gltf_wrap_to_vlm_code(sampler.wrap_t());
                                    *ctx.alpha_mask_cache
                                        .entry((img_idx, wrap_u, wrap_v))
                                        .or_insert_with(|| {
                                            if let Some(ImageSourceRef::Legacy { image_index }) =
                                                ctx.gltf.classify_image(img_idx)
                                            {
                                                ctx.gltf.decode_legacy_image(image_index).ok().and_then(
                                                    |img| {
                                                        build_alpha_mask_from_gltf_image(
                                                            &img,
                                                            ctx.options.vlm.alpha_mask_max_size,
                                                            wrap_u,
                                                            wrap_v,
                                                        )
                                                        .map(|m| {
                                                            let id = ctx.vlm_alpha_masks.len() as u32;
                                                            ctx.vlm_alpha_masks.push(m);
                                                            id
                                                        })
                                                    },
                                                )
                                            } else {
                                                None
                                            }
                                        })
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            let uv_tf = base_info
                                .as_ref()
                                .and_then(|t| t.texture_transform().and_then(extract_uv_transform));
                            let local_n =
                                ensure_local_normals(&positions, normals.as_deref(), &indices);
                            let mat_info = ctx
                                .vlm_materials
                                .get(mat_id as usize)
                                .copied()
                                .unwrap_or(VlmMaterialInfo {
                                    diffuse_albedo: [0.5, 0.5, 0.5],
                                    emissive: [0.0, 0.0, 0.0],
                                    double_sided: true,
                                });
                            let eff_cutoff = if is_vlm_translucent {
                                0.5
                            } else {
                                (raw_cutoff / base_alpha).clamp(0.0, 1.001)
                            };
                            let geom = get_or_insert_vlm_geom(
                                &mut ctx.vlm_unique_geoms,
                                (mesh.index(), prim_idx, mask_id_opt.is_some()),
                                &positions,
                                &local_n,
                                mask_id_opt.is_some().then_some(uvs.as_slice()),
                                &indices,
                            );
                            for inst_world in &active_worlds {
                                let (wmin, wmax) =
                                    transform_local_aabb(local_min, local_max, inst_world);
                                ctx.vlm_placements.push(VlmPlacement {
                                    geom: geom.clone(),
                                    world: Some(*inst_world),
                                    aabb_min: wmin,
                                    aabb_max: wmax,
                                    mat_info,
                                    uv_tf,
                                    alpha_mask_id: mask_id_opt.unwrap_or(u32::MAX),
                                    alpha_cutoff: eff_cutoff,
                                    occluder_only: true,
                                    transmission_pass_prob: pass_prob,
                                });
                            }
                            if !is_vlm_translucent {
                                ctx.vlm_alpha_mask_prims += active_worlds.len();
                            }
                        }
                    }
                }

                if ctx.options.vlm_only || ctx.options.hlod.hlod_only {
                    continue;
                }

                let cache_key = (mesh.index(), prim_idx, ratios_sig.clone());
                let (rel_mesh_path, aabb_min, aabb_max, recentered) =
                    if let Some(cached) = ctx.mesh3d_assets_cache.get(&cache_key) {
                        cached.clone()
                    } else {
                        let center = local_center;
                        let aabb_min = [
                            local_min[0] - center.x,
                            local_min[1] - center.y,
                            local_min[2] - center.z,
                        ];
                        let aabb_max = [
                            local_max[0] - center.x,
                            local_max[1] - center.y,
                            local_max[2] - center.z,
                        ];
                        let rel_path = format!(
                            "meshes/{}_m3d_{}_{}_{}.mesh3d_lod",
                            ctx.options.input_stem,
                            mesh.index(),
                            prim_idx,
                            ratios_sig
                        );
                        let abs_path = ctx.options.out_dir.join(&rel_path);
                        if !already_exists_non_empty(&abs_path, ctx.options.resume) {
                            let mut centered_positions = positions;
                            if center.length_squared() > 1e-6 {
                                for p in &mut centered_positions {
                                    p[0] -= center.x;
                                    p[1] -= center.y;
                                    p[2] -= center.z;
                                }
                            }
                            let local_normals =
                                ensure_local_normals(&centered_positions, normals.as_deref(), &indices);
                            ctx.pending_jobs.push(PendingAssetJob::Mesh3d {
                                abs_path,
                                positions: centered_positions,
                                normals: local_normals,
                                uvs,
                                indices,
                                ratios: ratios.clone(),
                                debug_name: format!("{mesh_name}#{prim_idx}"),
                            });
                            if ctx.pending_jobs.len() >= 16 {
                                flush_pending_jobs(&mut ctx.pending_jobs)?;
                            }
                        } else {
                            ctx.resumed_assets_skipped += 1;
                        }
                        let entry = (rel_path, aabb_min, aabb_max, center.to_array());
                        ctx.mesh3d_assets_cache.insert(cache_key, entry.clone());
                        entry
                    };

                let center_vec = Vec3::from_array(recentered);
                for (inst_idx, inst_world) in active_worlds.iter().enumerate() {
                    let world_center = inst_world.transform_point3(local_center);
                    let effective_chunk = compute_chunk_id(world_center, &tags.chunk, ctx.options.grid_size);
                    let (scale, rotation, mut translation) = inst_world.to_scale_rotation_translation();
                    if center_vec.length_squared() > 1e-6 {
                        translation += rotation * (scale * center_vec);
                    }
                    let inst_name = if active_worlds.len() > 1 {
                        format!("{node_name}__i{inst_idx}")
                    } else {
                        node_name.to_string()
                    };
                    ctx.mesh3d_instances.push(SceneMesh3dInstance {
                        name: inst_name,
                        chunk: effective_chunk,
                        tag: effective_tag.to_string(),
                        mesh: rel_mesh_path.clone(),
                        material_id: mat_id,
                        translation: translation.to_array(),
                        rotation: rotation.to_array(),
                        scale: scale.to_array(),
                        aabb_min,
                        aabb_max,
                        lod_distances: lod_distances.clone(),
                        cast_shadows: tags.cast_shadows,
                        stream_tier: tags.stream_tier.clone(),
                        cull_dist: tags.cull_dist,
                    });
                }
            } else if will_merge_static {
                    let prim_tris = indices.len() / 3;
                    let batch_vlm_mode = if tags.vlm_shadow == Some(false) {
                        ctx.vlm_excluded_foliage_prims += active_worlds.len();
                        StaticBatchVlmMode::Excluded
                    } else if tags.vlm_occluder_only {
                        ctx.vlm_opaque_occluder_prims += active_worlds.len();
                        StaticBatchVlmMode::OccluderOnly
                    } else {
                        StaticBatchVlmMode::Normal
                    };
                    for inst_world in &active_worlds {
                        let world_center = inst_world.transform_point3(local_center);
                        let base_chunk =
                            compute_chunk_id(world_center, &tags.chunk, ctx.options.grid_size);
                        let effective_chunk =
                            apply_hlod_chunk_namespace(base_chunk, tags.hlod_group.as_deref());
                        let group_key = (
                            effective_chunk.clone(),
                            tags.stream_tier.clone(),
                            mat_id,
                            tags.cast_shadows,
                            batch_vlm_mode,
                            is_foliage,
                        );
                        let seq_entry = ctx.active_batch_seq.entry(group_key).or_insert(0);
                        if ctx.options.max_batch_tris > 0 {
                            let cur_key = (
                                effective_chunk.clone(),
                                tags.stream_tier.clone(),
                                mat_id,
                                tags.cast_shadows,
                                batch_vlm_mode,
                                is_foliage,
                                *seq_entry,
                            );
                            if let Some(existing) = ctx.static_batches.get(&cur_key) {
                                let existing_tris = existing.indices.len() / 3;
                                if existing_tris > 0
                                    && existing_tris + prim_tris > ctx.options.max_batch_tris
                                {
                                    *seq_entry += 1;
                                }
                            }
                        }
                        let batch_key = (
                            effective_chunk,
                            tags.stream_tier.clone(),
                            mat_id,
                            tags.cast_shadows,
                            batch_vlm_mode,
                            is_foliage,
                            *seq_entry,
                        );
                        let batch_entry = ctx.static_batches.entry(batch_key).or_default();
                        if let Some(cd) = tags.cull_dist {
                            batch_entry.cull_dist =
                                Some(batch_entry.cull_dist.map_or(cd, |prev| prev.max(cd)));
                        }
                        if batch_entry.hlod_group.is_none() {
                            batch_entry.hlod_group = tags.hlod_group.clone();
                        }
                        if let Some(hd) = tags.hlod_dist {
                            batch_entry.hlod_dist = Some(batch_entry.hlod_dist.map_or(hd, |p| p.max(hd)));
                        }
                        if let Some(ht) = tags.hlod_tris {
                            batch_entry.hlod_tris = Some(batch_entry.hlod_tris.map_or(ht, |p| p.max(ht)));
                        }
                        if tags.hlod_exclude {
                            batch_entry.hlod_exclude = true;
                        }
                        append_to_static_batch(
                            batch_entry,
                            *inst_world,
                            &positions,
                            normals.as_deref(),
                            &uvs,
                            &indices,
                        );
                        ctx.total_primitives_merged += 1;
                    }
                } else {
                    // 独立/动态/自动实例化 / EXT_mesh_gpu_instancing Meshlet 节点
                    if auto_instanced {
                        ctx.auto_instanced_count += active_worlds.len();
                    }
                    let is_dynamic_instance = is_dynamic_by_prefix
                        || tags.bevy_tag == "MESHLET_DYN"
                        || tags.bevy_tag == "MESH3D_DYN"
                        || node.skin().is_some();

                    if !is_dynamic_instance && !ctx.options.hlod.hlod_only {
                        if ctx.options.vlm.enabled || (ctx.options.ao.is_active() && !ctx.options.vlm_only) {
                            if tags.vlm_shadow == Some(false) {
                                if ctx.options.vlm.enabled {
                                    ctx.vlm_excluded_foliage_prims += active_worlds.len();
                                }
                            } else {
                                let local_n =
                                    ensure_local_normals(&positions, normals.as_deref(), &indices);
                                let mat_info = ctx
                                    .vlm_materials
                                    .get(mat_id as usize)
                                    .copied()
                                    .unwrap_or(VlmMaterialInfo {
                                        diffuse_albedo: [0.5, 0.5, 0.5],
                                        emissive: [0.0, 0.0, 0.0],
                                        double_sided: false,
                                    });
                                let geom = get_or_insert_vlm_geom(
                                    &mut ctx.vlm_unique_geoms,
                                    (mesh.index(), prim_idx, false),
                                    &positions,
                                    &local_n,
                                    None,
                                    &indices,
                                );
                                for inst_world in &active_worlds {
                                    let (wmin, wmax) =
                                        transform_local_aabb(local_min, local_max, inst_world);
                                    ctx.vlm_placements.push(VlmPlacement {
                                        geom: geom.clone(),
                                        world: Some(*inst_world),
                                        aabb_min: wmin,
                                        aabb_max: wmax,
                                        mat_info,
                                        uv_tf: None,
                                        alpha_mask_id: u32::MAX,
                                        alpha_cutoff: 0.5,
                                        occluder_only: tags.vlm_occluder_only,
                                        transmission_pass_prob: 0.0,
                                    });
                                }
                                if tags.vlm_occluder_only {
                                    ctx.vlm_opaque_occluder_prims += active_worlds.len();
                                }
                            }
                        }
                    } else if ctx.options.vlm.enabled && tags.vlm_shadow == Some(false) {
                        ctx.vlm_excluded_foliage_prims += active_worlds.len();
                    }

                    if ctx.options.vlm_only {
                        continue;
                    }

                    let key = (mesh.index(), prim_idx, is_foliage);
                    let foliage_tag = if is_foliage { "_foliage" } else { "" };
                    let hlod_src_geom = if hlod_candidate_non_merged {
                        let local_normals =
                            ensure_local_normals(&positions, normals.as_deref(), &indices);
                        Some(Arc::new(HlodSharedGeometry {
                            positions: positions.clone(),
                            normals: local_normals,
                            uvs: uvs.clone(),
                            indices: indices.clone(),
                        }))
                    } else {
                        None
                    };
                    let (rel_mesh_path, rel_proxy_path, aabb_min, aabb_max) =
                        if ctx.options.hlod.hlod_only {
                            (
                                format!(
                                    "meshes/{}_mesh_{}_prim_{}{}.meshlet_mesh",
                                    ctx.options.input_stem,
                                    mesh.index(),
                                    prim_idx,
                                    foliage_tag
                                ),
                                None,
                                local_min,
                                local_max,
                            )
                        } else if let Some(cached) = ctx.dynamic_assets_cache.get(&key) {
                            cached.clone()
                        } else {
                            if is_foliage {
                                ctx.foliage_meshlet_assets += 1;
                            }
                            let rel_path = format!(
                                "meshes/{}_mesh_{}_prim_{}{}.meshlet_mesh",
                                ctx.options.input_stem,
                                mesh.index(),
                                prim_idx,
                                foliage_tag
                            );
                            let abs_path = ctx.options.out_dir.join(&rel_path);
                            let prim_tris_count = indices.len() / 3;
                            let (ref_wmin, ref_wmax) =
                                transform_local_aabb(local_min, local_max, &active_worlds[0]);
                            let ref_diag =
                                (Vec3::from_array(ref_wmax) - Vec3::from_array(ref_wmin))
                                    .max(Vec3::ZERO)
                                    .length();
                            let eff_proxy_tris = compute_adaptive_proxy_tris_for_kind(
                                ctx.options.proxy_max_tris,
                                prim_tris_count,
                                ref_diag,
                                false,
                                is_foliage,
                            );
                            let needs_proxy = eff_proxy_tris > 0
                                && prim_tris_count > eff_proxy_tris.saturating_mul(3) / 2;
                            let proxy_rel_opt = needs_proxy.then(|| {
                                format!(
                                    "meshes/{}_mesh_{}_prim_{}{}_proxy.meshlet_mesh",
                                    ctx.options.input_stem,
                                    mesh.index(),
                                    prim_idx,
                                    foliage_tag
                                )
                            });
                            let build_detail = !already_exists_non_empty(&abs_path, ctx.options.resume);
                            let proxy_resume = ctx.options.resume && !ctx.options.rebuild_proxies;
                            let build_proxy = proxy_rel_opt
                                .as_deref()
                                .filter(|p| {
                                    !already_exists_non_empty(&ctx.options.out_dir.join(p), proxy_resume)
                                })
                                .map(|p| (ctx.options.out_dir.join(p), eff_proxy_tris));
                            if build_detail || build_proxy.is_some() {
                                let local_normals =
                                    ensure_local_normals(&positions, normals.as_deref(), &indices);
                                let quant = if is_foliage {
                                    ctx.options.quantization.max(5)
                                } else {
                                    ctx.options.quantization
                                };
                                ctx.pending_jobs.push(PendingAssetJob::Meshlet {
                                    abs_path,
                                    build_detail,
                                    proxy_target: build_proxy,
                                    positions,
                                    normals: local_normals,
                                    uvs,
                                    indices,
                                    quant,
                                    foliage_mode: is_foliage,
                                    bake_ao: ctx.options.ao.is_active(),
                                    ao_cfg: ctx.options.ao,
                                    precomputed_ao: None,
                                    debug_name: format!("{mesh_name}_{prim_idx}"),
                                });
                                if ctx.pending_jobs.len() >= 16 {
                                    flush_pending_jobs(&mut ctx.pending_jobs)?;
                                }
                            } else {
                                ctx.resumed_assets_skipped += 1;
                            }
                            let entry = (rel_path, proxy_rel_opt, local_min, local_max);
                            ctx.dynamic_assets_cache.insert(key, entry.clone());
                            entry
                        };

                    for (inst_idx, inst_world) in active_worlds.iter().enumerate() {
                        let world_center = inst_world.transform_point3(local_center);
                        let base_chunk =
                            compute_chunk_id(world_center, &tags.chunk, ctx.options.grid_size);
                        let effective_chunk =
                            apply_hlod_chunk_namespace(base_chunk, tags.hlod_group.as_deref());
                        let (scale, rotation, translation) =
                            inst_world.to_scale_rotation_translation();
                        let inst_name = if active_worlds.len() > 1 {
                            format!("{node_name}__i{inst_idx}")
                        } else {
                            node_name.to_string()
                        };
                        if let Some(ref shared_geom) = hlod_src_geom {
                            let (wmin, wmax) =
                                transform_local_aabb(aabb_min, aabb_max, inst_world);
                            let world_diag = (Vec3::from_array(wmax) - Vec3::from_array(wmin))
                                .max(Vec3::ZERO)
                                .length();
                            let tier_kind = classify_hlod_stream_tier(
                                tags.stream_tier.as_deref(),
                                false,
                                false,
                                &inst_name,
                                &rel_mesh_path,
                                mat_name,
                                world_diag,
                            );
                            if ctx.hlod_allowed_tiers.is_empty()
                                || ctx.hlod_allowed_tiers.contains(&tier_kind)
                            {
                                let tier_short = tier_kind.short_label().to_string();
                                let chunk_label = format!("{}::{}", effective_chunk, tier_short);
                                ctx.hlod_inputs.push(HlodInputMesh {
                                    chunk_label,
                                    tier_short_label: tier_short,
                                    instance_name: inst_name.clone(),
                                    hlod_group: tags.hlod_group.clone(),
                                    hlod_dist: tags.hlod_dist,
                                    hlod_target_tris: tags.hlod_tris,
                                    material_id: mat_id,
                                    world: *inst_world,
                                    geom: Arc::clone(shared_geom),
                                    world_aabb_min: wmin,
                                    world_aabb_max: wmax,
                                });
                            }
                        }
                        if !ctx.options.hlod.hlod_only {
                            ctx.dynamic_instances.push(SceneMeshletInstance {
                                name: inst_name,
                                chunk: effective_chunk,
                                mesh: rel_mesh_path.clone(),
                                proxy_mesh: rel_proxy_path.clone(),
                                material_id: mat_id,
                                translation: translation.to_array(),
                                rotation: rotation.to_array(),
                                scale: scale.to_array(),
                                aabb_min,
                                aabb_max,
                                dynamic: is_dynamic_instance,
                                cast_shadows: tags.cast_shadows,
                                stream_tier: tags.stream_tier.clone(),
                                cull_dist: tags.cull_dist,
                                hlod_group: tags.hlod_group.clone(),
                            });
                        }
                    }
                }
            }
    }

    for child in node.children() {
        visit_node(
            &child,
            world,
            is_dynamic_by_prefix,
            filter_matched,
            &tags,
            ctx,
        )?;
    }

    Ok(())
}

#[inline]
fn compute_chunk_id(world_center: Vec3, tag_chunk: &str, grid_size: f32) -> String {
    if grid_size > 0.0 && tag_chunk == "main" {
        let gx = (world_center.x / grid_size).floor() as i32;
        let gy = (world_center.y / grid_size).floor() as i32;
        let gz = (world_center.z / grid_size).floor() as i32;
        format!("{}_g{}_{}_{}", tag_chunk, gx, gy, gz)
    } else {
        tag_chunk.to_string()
    }
}

fn get_or_insert_vlm_geom(
    map: &mut HashMap<(usize, usize, bool), Arc<VlmUniqueGeometry>>,
    key: (usize, usize, bool),
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    indices: &[u32],
) -> Arc<VlmUniqueGeometry> {
    if let Some(existing) = map.get(&key) {
        return existing.clone();
    }
    let geom = Arc::new(VlmUniqueGeometry {
        positions: positions.to_vec(),
        normals: normals.to_vec(),
        uvs: uvs.map(|u| u.to_vec()),
        indices: indices.to_vec(),
    });
    map.insert(key, geom.clone());
    geom
}

fn get_image_avg_color(
    gltf: &StreamingGltf,
    cache: &mut HashMap<usize, Option<[f32; 3]>>,
    img_idx: usize,
) -> Option<[f32; 3]> {
    if let Some(&cached) = cache.get(&img_idx) {
        return cached;
    }
    let avg = match gltf.classify_image(img_idx)? {
        ImageSourceRef::ExternalCompressed { .. } => Some([0.42, 0.42, 0.42]),
        ImageSourceRef::Legacy { image_index } => gltf
            .decode_legacy_image(image_index)
            .ok()
            .map(|img| estimate_gltf_image_avg_linear_rgb(&img)),
    };
    cache.insert(img_idx, avg);
    avg
}

pub(crate) fn compute_local_aabb(positions: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let (mut aabb_min, mut aabb_max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in positions {
        for i in 0..3 {
            aabb_min[i] = aabb_min[i].min(p[i]);
            aabb_max[i] = aabb_max[i].max(p[i]);
        }
    }
    (aabb_min, aabb_max)
}

fn ensure_local_normals(
    positions: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    indices: &[u32],
) -> Vec<[f32; 3]> {
    if let Some(n) = normals {
        return n.to_vec();
    }
    let mut temp = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    temp.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions.to_vec());
    temp.insert_indices(Indices::U32(indices.to_vec()));
    temp.compute_smooth_normals();
    temp.attribute(Mesh::ATTRIBUTE_NORMAL)
        .and_then(|a| a.as_float3())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()])
}

fn append_to_static_batch(
    batch: &mut StaticBatch,
    world: Mat4,
    positions: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    uvs: &[[f32; 2]],
    indices: &[u32],
) {
    let base_vertex = batch.positions.len() as u32;
    let det = world.determinant();
    let flip_winding = det < 0.0;

    // 计算世界空间位置并更新包围盒
    for &p in positions {
        let wp = world.transform_point3(Vec3::from_array(p)).to_array();
        for i in 0..3 {
            batch.aabb_min[i] = batch.aabb_min[i].min(wp[i]);
            batch.aabb_max[i] = batch.aabb_max[i].max(wp[i]);
        }
        batch.positions.push(wp);
    }

    // 计算世界空间法线；若缺失则先在局部生成平滑法线
    let local_normals = ensure_local_normals(positions, normals, indices);
    let linear_mat3 = Mat3::from_mat4(world);
    let normal_mat = if linear_mat3.determinant().abs() > 1e-12 {
        linear_mat3.inverse().transpose()
    } else {
        Mat3::IDENTITY
    };
    for n in local_normals {
        let wn = (normal_mat * Vec3::from_array(n)).normalize_or(Vec3::Y);
        batch.normals.push(wn.to_array());
    }

    batch.uvs.extend_from_slice(uvs);
    batch.tri_count += indices.len() / 3;

    // 若存在负缩放镜像，翻转三角形绕序
    for tri in indices.chunks_exact(3) {
        if flip_winding {
            batch.indices.push(base_vertex + tri[0]);
            batch.indices.push(base_vertex + tri[2]);
            batch.indices.push(base_vertex + tri[1]);
        } else {
            batch.indices.push(base_vertex + tri[0]);
            batch.indices.push(base_vertex + tri[1]);
            batch.indices.push(base_vertex + tri[2]);
        }
    }
}

fn gltf_wrap_to_code_and_str(mode: gltf::texture::WrappingMode) -> (u8, String) {
    match mode {
        gltf::texture::WrappingMode::ClampToEdge => (0, "ClampToEdge".to_string()),
        gltf::texture::WrappingMode::MirroredRepeat => (1, "MirroredRepeat".to_string()),
        gltf::texture::WrappingMode::Repeat => (2, "Repeat".to_string()),
    }
}

fn extract_uv_transform(transform: gltf::texture::TextureTransform<'_>) -> Option<SceneUvTransform> {
    let offset = transform.offset();
    let scale = transform.scale();
    let rotation = transform.rotation();
    let is_identity = offset[0].abs() < 1e-6
        && offset[1].abs() < 1e-6
        && (scale[0] - 1.0).abs() < 1e-6
        && (scale[1] - 1.0).abs() < 1e-6
        && rotation.abs() < 1e-6;
    if is_identity {
        None
    } else {
        Some(SceneUvTransform {
            offset,
            scale,
            rotation,
        })
    }
}

fn register_or_get_material(
    gltf_mat: &gltf::Material,
    force_alpha_mask: bool,
    transmission_override: Option<f32>,
    ctx: &mut SceneContext<'_>,
) -> u32 {
    let pbr = gltf_mat.pbr_metallic_roughness();
    let mut base_color = pbr.base_color_factor();
    let metallic = pbr.metallic_factor();
    let roughness = pbr.roughness_factor();
    let emissive_strength = gltf_mat.emissive_strength().unwrap_or(1.0);
    let raw_emissive = gltf_mat.emissive_factor();
    let emissive = [
        raw_emissive[0] * emissive_strength,
        raw_emissive[1] * emissive_strength,
        raw_emissive[2] * emissive_strength,
    ];
    let unlit = gltf_mat.unlit();
    let ior = gltf_mat.ior().unwrap_or(1.5);
    let reflectance = gltf_mat
        .specular()
        .map(|s| 0.5 * s.specular_factor())
        .unwrap_or(0.5);

    let transmissive_blend = transmission_override.is_some();
    let (alpha_mode_code, alpha_mode_str) = if let Some(trans) = transmission_override {
        if base_color[3] >= 0.99 {
            base_color[3] = (1.0 - trans * 0.65).clamp(0.20, 0.85);
        }
        (2u8, "Blend".to_string())
    } else {
        match gltf_mat.alpha_mode() {
            gltf::material::AlphaMode::Opaque => (0u8, "Opaque".to_string()),
            gltf::material::AlphaMode::Mask => (1u8, "Mask".to_string()),
            gltf::material::AlphaMode::Blend => {
                if force_alpha_mask {
                    (1u8, "Mask".to_string())
                } else {
                    (2u8, "Blend".to_string())
                }
            }
        }
    };
    let alpha_cutoff = gltf_mat.alpha_cutoff().unwrap_or(0.5);

    let base_color_info = pbr.base_color_texture();
    let normal_info = gltf_mat.normal_texture();
    let mr_info = pbr.metallic_roughness_texture();
    let occlusion_info = gltf_mat.occlusion_texture();
    let emissive_info = gltf_mat.emissive_texture();

    let uv_transform = base_color_info
        .as_ref()
        .and_then(|t| t.texture_transform().and_then(extract_uv_transform))
        .or_else(|| {
            mr_info
                .as_ref()
                .and_then(|t| t.texture_transform().and_then(extract_uv_transform))
        })
        .or_else(|| {
            emissive_info
                .as_ref()
                .and_then(|t| t.texture_transform().and_then(extract_uv_transform))
        });

    let primary_sampler = base_color_info
        .as_ref()
        .map(|t| t.texture().sampler())
        .or_else(|| normal_info.as_ref().map(|t| t.texture().sampler()))
        .or_else(|| mr_info.as_ref().map(|t| t.texture().sampler()))
        .or_else(|| occlusion_info.as_ref().map(|t| t.texture().sampler()))
        .or_else(|| emissive_info.as_ref().map(|t| t.texture().sampler()));

    let (wrap_u_code, wrap_u_str) = primary_sampler
        .as_ref()
        .map(|s| gltf_wrap_to_code_and_str(s.wrap_s()))
        .unwrap_or_else(|| (2, "Repeat".to_string()));
    let (wrap_v_code, wrap_v_str) = primary_sampler
        .as_ref()
        .map(|s| gltf_wrap_to_code_and_str(s.wrap_t()))
        .unwrap_or_else(|| (2, "Repeat".to_string()));

    let base_color_tex = base_color_info.map(|t| t.texture().source().index());
    let normal_tex = normal_info.map(|t| t.texture().source().index());
    let mr_tex = mr_info.map(|t| t.texture().source().index());
    let occlusion_tex = occlusion_info.map(|t| t.texture().source().index());
    let emissive_tex = emissive_info.map(|t| t.texture().source().index());
    let double_sided = gltf_mat.double_sided();

    let uv_transform_bits = uv_transform.map(|t| {
        [
            t.offset[0].to_bits(),
            t.offset[1].to_bits(),
            t.scale[0].to_bits(),
            t.scale[1].to_bits(),
            t.rotation.to_bits(),
        ]
    });

    let key = MaterialKey {
        base_color_bits: base_color.map(f32::to_bits),
        metallic_bits: metallic.to_bits(),
        roughness_bits: roughness.to_bits(),
        emissive_bits: emissive.map(f32::to_bits),
        alpha_mode: alpha_mode_code,
        alpha_cutoff_bits: alpha_cutoff.to_bits(),
        base_color_tex,
        normal_tex,
        mr_tex,
        occlusion_tex,
        emissive_tex,
        double_sided,
        wrap_mode_codes: [wrap_u_code, wrap_v_code],
        unlit,
        ior_bits: ior.to_bits(),
        reflectance_bits: reflectance.to_bits(),
        uv_transform_bits,
        transmissive_blend,
    };

    if let Some(&id) = ctx.material_map.get(&key) {
        return id;
    }

    let id = ctx.materials.len() as u32;
    let base_color_texture = ctx.tex_exporter.export_srgb(base_color_tex);
    let normal_texture = ctx.tex_exporter.export_normal(normal_tex);
    let (occlusion_texture, metallic_roughness_texture) =
        ctx.tex_exporter.export_orm_pair(occlusion_tex, mr_tex);
    let emissive_texture = ctx.tex_exporter.export_srgb(emissive_tex);

    let scene_mat = SceneMaterial {
        id,
        name: gltf_mat
            .name()
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("material_{}", id)),
        base_color,
        metallic,
        roughness,
        emissive,
        alpha_mode: alpha_mode_str,
        alpha_cutoff,
        base_color_texture,
        normal_texture,
        metallic_roughness_texture,
        occlusion_texture,
        emissive_texture,
        double_sided,
        wrap_mode: [wrap_u_str, wrap_v_str],
        unlit,
        ior,
        reflectance,
        flip_normal_map_y: false,
        uv_transform,
    };
    let tex_avg = if ctx.options.vlm.enabled {
        base_color_tex.and_then(|i| get_image_avg_color(ctx.gltf, &mut ctx.image_avg_cache, i))
    } else {
        None
    };
    ctx.vlm_materials
        .push(VlmMaterialInfo::from_scene_material(&scene_mat, tex_avg));
    ctx.materials.push(scene_mat);
    ctx.material_map.insert(key, id);
    id
}

fn save_meshlet_mesh(
    meshlet_mesh: &MeshletMesh,
    out_file_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let saver = MeshletMeshSaver;
    let mut memory_writer = MemoryWriter(Vec::new());
    let saved_asset = SavedAsset::from_asset(meshlet_mesh);
    bevy_tasks::block_on(saver.save(
        &mut memory_writer,
        saved_asset,
        &(),
        AssetPath::default(),
    ))?;
    std::fs::write(out_file_path, &memory_writer.0)?;
    Ok(())
}

fn parse_world_hdri_from_scene_extras(scene: &gltf::Scene) -> Option<SceneWorldHdri> {
    let extras = scene.extras().as_ref()?;
    let val: serde_json::Value = serde_json::from_str(extras.get()).ok()?;
    let hdri_val = val.get("bevy_world_hdri")?;
    if let Some(raw_json) = hdri_val.as_str() {
        serde_json::from_str::<SceneWorldHdri>(raw_json).ok()
    } else {
        serde_json::from_value::<SceneWorldHdri>(hdri_val.clone()).ok()
    }
}

fn bundle_hdri_cfg(
    mut cfg: SceneWorldHdri,
    input_dir: Option<&Path>,
    out_dir: &Path,
    resume: bool,
) -> SceneWorldHdri {
    let src_path = PathBuf::from(&cfg.image);
    let resolved_src = if src_path.is_file() {
        Some(src_path)
    } else if let Some(parent) = input_dir {
        let rel = parent.join(&cfg.image);
        rel.is_file().then_some(rel)
    } else {
        None
    };

    if let Some(src) = resolved_src
        && let Some(file_name) = src.file_name().and_then(|n| n.to_str())
    {
        let env_dir = out_dir.join("environment");
        if std::fs::create_dir_all(&env_dir).is_ok() {
            let safe_stem = src
                .file_stem()
                .and_then(|n| n.to_str())
                .map(sanitize_filename)
                .unwrap_or_else(|| "hdri".to_string());
            let safe_name = match src.extension().and_then(|e| e.to_str()) {
                Some(ext) if !ext.is_empty() => format!("{safe_stem}.{}", sanitize_filename(ext)),
                _ => sanitize_filename(file_name),
            };
            let dst = env_dir.join(&safe_name);
            let rel = format!("environment/{safe_name}");
            if already_exists_non_empty(&dst, resume) || std::fs::copy(&src, &dst).is_ok() {
                cfg.image = rel;
                println!("  -> 已打包 World HDRI: {} (strength={:.2}, yaw={:.1}°)", cfg.image, cfg.strength, cfg.yaw_degrees);
                return cfg;
            }
        }
    }

    println!("  -> 记录 World HDRI 路径: {}", cfg.image);
    cfg
}

fn extract_and_bundle_world_hdri(
    document: &gltf::Document,
    options: &SceneExportOptions,
) -> Option<SceneWorldHdri> {
    let mut cfg = if let Some(hdri_path) = options.hdri_override {
        Some(SceneWorldHdri {
            image: hdri_path.to_string_lossy().into_owned(),
            strength: options.hdri_strength,
            yaw_degrees: options.hdri_yaw,
            projection: "equirectangular".to_string(),
        })
    } else {
        document
            .default_scene()
            .and_then(|s| parse_world_hdri_from_scene_extras(&s))
            .or_else(|| {
                document
                    .scenes()
                    .find_map(|s| parse_world_hdri_from_scene_extras(&s))
            })
    };

    if cfg.is_none() {
        let sidecar = options
            .input
            .with_file_name(format!("{}.bevy_hdri.json", options.input_stem));
        if sidecar.is_file()
            && let Ok(bytes) = std::fs::read(&sidecar)
        {
            cfg = serde_json::from_slice::<SceneWorldHdri>(&bytes).ok();
        }
    }

    let cfg = cfg?;
    Some(bundle_hdri_cfg(
        cfg,
        options.input.parent(),
        options.out_dir,
        options.resume,
    ))
}

fn apply_cli_sun_override(lights: &mut Vec<SceneLight>, options: &SceneExportOptions<'_>) {
    if options.sun_dir.is_none() && options.sun_color.is_none() && options.sun_illuminance.is_none()
    {
        return;
    }

    let dir_to_sun = options
        .sun_dir
        .map(Vec3::from_array)
        .filter(|v| v.length_squared() > 1e-6)
        .map(|v| v.normalize());
    let color = options.sun_color;
    let illuminance = options.sun_illuminance;

    if let Some(existing) = lights.iter_mut().find(|l| l.kind == "Directional") {
        if let Some(d) = dir_to_sun {
            existing.rotation = Quat::from_rotation_arc(Vec3::Z, d).normalize().to_array();
        }
        if let Some(c) = color {
            existing.color = c;
        }
        if let Some(lux) = illuminance {
            existing.intensity = lux;
        }
        return;
    }

    let d = dir_to_sun.unwrap_or_else(|| Vec3::new(0.6, 0.7, 0.36).normalize());
    let rot = Quat::from_rotation_arc(Vec3::Z, d).normalize().to_array();
    lights.insert(
        0,
        SceneLight {
            name: "cli_sun".to_string(),
            kind: "Directional".to_string(),
            color: color.unwrap_or([1.0, 0.96, 0.9]),
            intensity: illuminance.unwrap_or(22000.0),
            range: None,
            inner_cone_angle: None,
            outer_cone_angle: None,
            translation: [0.0, 20.0, 0.0],
            rotation: rot,
        },
    );
}

#[derive(Default)]
struct SceneLightingBakeResult {
    vlm_file: Option<String>,
    irradiance_file: Option<String>,
    irradiance_bounds_min: Option<[f32; 3]>,
    irradiance_bounds_max: Option<[f32; 3]>,
    irradiance_resolution: Option<[u32; 3]>,
    lighting_zones: Vec<SceneLightingZone>,
}

/// 仅供离线 VLM/AO 射线代理使用的 4 级递进保遮挡简化（先保拓扑法线 -> 放宽权重 -> 解锁高密镂空边界 -> 离散抽叶/有界体素聚类），
/// 确保高模镂空/植被不会卡死回退 CPU，且绝不影响渲染 `.meshlet_mesh` 资产。
fn presimplify_vlm_proxy_geometry(
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    target_tris: usize,
) -> (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>, Vec<[f32; 2]>, Vec<u32>, bool) {
    let cur_tris = indices.len() / 3;
    if target_tris >= cur_tris || cur_tris < 16 || positions.is_empty() {
        return (positions, normals, uvs, indices, false);
    }
    let pos_bytes: &[u8] = bytemuck::cast_slice(&positions);
    let Ok(vertex_adapter) = VertexDataAdapter::new(pos_bytes, std::mem::size_of::<[f32; 3]>(), 0)
    else {
        return (positions, normals, uvs, indices, false);
    };

    let resolved_normals = ensure_local_normals(&positions, normals.as_deref(), &indices);
    let norm_floats: &[f32] = bytemuck::cast_slice(&resolved_normals);
    let attr_stride = std::mem::size_of::<[f32; 3]>();
    let locks = vec![false; positions.len()];

    let mut p_min = [f32::INFINITY; 3];
    let mut p_max = [f32::NEG_INFINITY; 3];
    for &p in &positions {
        for c in 0..3 {
            p_min[c] = p_min[c].min(p[c]);
            p_max[c] = p_max[c].max(p[c]);
        }
    }
    let diag = ((p_max[0] - p_min[0]).powi(2)
        + (p_max[1] - p_min[1]).powi(2)
        + (p_max[2] - p_min[2]).powi(2))
    .sqrt();
    let unit_scale = if diag.is_finite() && diag > 1e-4 {
        (diag / 8.0).clamp(0.25, 4.0)
    } else {
        1.0
    };

    let target_indices = (target_tris.max(8) * 3).min(indices.len());
    // Stage 1: 保平面/硬边
    let mut simplified = simplify_with_attributes_and_locks(
        &indices,
        &vertex_adapter,
        norm_floats,
        &[0.5, 0.5, 0.5],
        attr_stride,
        &locks,
        target_indices,
        0.025 * unit_scale,
        SimplifyOptions::LockBorder | SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
        None,
    );
    // Stage 2: 放宽法线权重与误差上限
    if simplified.len() < 12 || simplified.len() > (target_indices * 13) / 10 {
        let s2 = simplify_with_attributes_and_locks(
            &indices,
            &vertex_adapter,
            norm_floats,
            &[0.2, 0.2, 0.2],
            attr_stride,
            &locks,
            target_indices,
            0.10 * unit_scale,
            SimplifyOptions::LockBorder
                | SimplifyOptions::Permissive
                | SimplifyOptions::ErrorAbsolute,
            None,
        );
        if s2.len() >= 12 && (simplified.len() < 12 || s2.len() < simplified.len()) {
            simplified = s2;
        }
    }
    // Stage 3: 解锁内部高密镂空/开放边界，突破 LockBorder 卡死
    if simplified.len() < 12 || simplified.len() > (target_indices * 3) / 2 {
        let s3 = simplify(
            &indices,
            &vertex_adapter,
            target_indices,
            0.25 * unit_scale,
            SimplifyOptions::Permissive | SimplifyOptions::ErrorAbsolute,
            None,
        );
        if s3.len() >= 12 && (simplified.len() < 12 || s3.len() < simplified.len()) {
            simplified = s3;
        }
    }

    let did_13 = simplified.len() >= 3 && simplified.len() < indices.len();
    let (mut cp, mut cn_vec, mut cu, mut ci) = if did_13 {
        let (p, n_opt, u, i) =
            compact_indexed_mesh(positions, Some(resolved_normals), uvs, simplified);
        let n = n_opt.unwrap_or_else(|| ensure_local_normals(&p, None, &i));
        (p, n, u, i)
    } else {
        (positions, resolved_normals, uvs, indices)
    };
    let mut did_any = did_13;

    // Stage 4: 若面数仍严重超标，优先用连通分量抽叶；若是单一巨型镂空雕塑则走有界 sloppy 聚类兜底
    if (ci.len() / 3) > target_tris.saturating_mul(7) / 4 {
        let (dp, dn, du, di, did_decimate) =
            decimate_foliage_components(cp, Some(cn_vec), cu, ci, target_tris);
        cn_vec = dn.unwrap_or_else(|| ensure_local_normals(&dp, None, &di));
        cp = dp;
        cu = du;
        ci = di;
        if did_decimate {
            did_any = true;
        } else if (ci.len() / 3) > target_tris.saturating_mul(2) {
            let cp_bytes: &[u8] = bytemuck::cast_slice(&cp);
            if let Ok(va4) = VertexDataAdapter::new(cp_bytes, std::mem::size_of::<[f32; 3]>(), 0) {
                let target_idx4 = (target_tris.max(8) * 3).min(ci.len());
                let sloppy = simplify_sloppy(&ci, &va4, target_idx4, 0.15, None);
                if sloppy.len() >= 12 && sloppy.len() < ci.len() {
                    let (sp, sn_opt, su, si) =
                        compact_indexed_mesh(cp, Some(cn_vec), cu, sloppy);
                    cn_vec = sn_opt.unwrap_or_else(|| ensure_local_normals(&sp, None, &si));
                    cp = sp;
                    cu = su;
                    ci = si;
                    did_any = true;
                }
            }
        }
    }

    if !did_any {
        return (cp, Some(cn_vec), cu, ci, false);
    }
    repair_corrupted_normals(&mut cp, &mut cn_vec, &mut cu, &mut ci);
    (cp, Some(cn_vec), cu, ci, true)
}

fn apply_proxy_decimation_sloppy(
    placements: &mut Vec<VlmPlacement>,
    max_tris: usize,
    label: &str,
    vlm_proxy_cache: &mut HashMap<(usize, usize), Arc<VlmUniqueGeometry>>,
) {
    if max_tris == 0 || placements.is_empty() {
        return;
    }

    let raw_total: usize = placements.iter().map(|p| p.geom.indices.len() / 3).sum();
    if raw_total <= max_tris {
        return;
    }

    // 1. 过滤极微小的非自发光碎屑件（世界包围盒对角线 < 0.12m），避免大量微小物耗光面数预算
    let before_count = placements.len();
    placements.retain(|p| {
        let dx = p.aabb_max[0] - p.aabb_min[0];
        let dy = p.aabb_max[1] - p.aabb_min[1];
        let dz = p.aabb_max[2] - p.aabb_min[2];
        let diag_sq = dx * dx + dy * dy + dz * dz;
        let is_emissive = p.mat_info.emissive.iter().any(|&v| v > 0.05);
        diag_sq >= 0.12 * 0.12 || is_emissive
    });
    let dropped_debris = before_count.saturating_sub(placements.len());
    if placements.is_empty() {
        return;
    }

    let mut cur_total: usize = placements.iter().map(|p| p.geom.indices.len() / 3).sum();
    if cur_total <= max_tris {
        println!(
            "\n[{label}] 过滤 {dropped_debris} 个微型碎屑件后总面数已降至 {:.2}M <= 上限 {:.2}M",
            cur_total as f64 / 1e6,
            max_tris as f64 / 1e6
        );
        return;
    }

    println!(
        "\n[{label}] 静态代理三角面总量 ({:.2}M, 已过滤微型碎屑 {dropped_debris} 个) 超出上限 ({:.2}M)，正在并行执行 4 级保遮挡代理简化...",
        cur_total as f64 / 1e6,
        max_tris as f64 / 1e6,
    );
    let _ = std::io::stdout().flush();

    let pool = AsyncComputeTaskPool::get();
    for pass in 0..3 {
        if pass == 2 && cur_total <= max_tris.saturating_mul(115) / 100 {
            break;
        }
        let pass_factor = match pass {
            0 => 0.92,
            1 => 0.85,
            _ => 0.75,
        };
        let scale = (max_tris as f64 * pass_factor) / cur_total as f64;
        let mut unique_geoms: Vec<(usize, usize, Arc<VlmUniqueGeometry>)> = Vec::new();
        let mut seen_ptrs: HashMap<usize, usize> = HashMap::new();
        let mut map_ptrs: HashMap<usize, Arc<VlmUniqueGeometry>> = HashMap::new();
        let mut cache_hits = 0usize;

        for p in placements.iter() {
            let ptr = Arc::as_ptr(&p.geom) as usize;
            if let std::collections::hash_map::Entry::Vacant(e) = seen_ptrs.entry(ptr) {
                e.insert(1);
                let orig_tris = p.geom.indices.len() / 3;
                if orig_tris <= 24 {
                    map_ptrs.insert(ptr, p.geom.clone());
                    continue;
                }
                let target_tris = ((orig_tris as f64 * scale).floor() as usize).max(12);
                let bucket = (target_tris / 16).max(1) * 16;
                if let Some(cached) = vlm_proxy_cache.get(&(ptr, bucket)) {
                    map_ptrs.insert(ptr, cached.clone());
                    cache_hits += 1;
                } else {
                    unique_geoms.push((ptr, bucket, p.geom.clone()));
                }
            }
        }

        let simplified_vec: Vec<(usize, usize, Arc<VlmUniqueGeometry>)> = unique_geoms
            .par_chunk_map(pool, 1, |_, chunk| {
                chunk
                    .iter()
                    .map(|(ptr, bucket, geom)| {
                        let target_tris = *bucket;
                        let dummy_uvs = geom
                            .uvs
                            .clone()
                            .unwrap_or_else(|| vec![[0.0, 0.0]; geom.positions.len()]);
                        let has_uvs = geom.uvs.is_some();
                        let (sp, sn, su, si, did) = presimplify_vlm_proxy_geometry(
                            geom.positions.clone(),
                            Some(geom.normals.clone()),
                            dummy_uvs,
                            geom.indices.clone(),
                            target_tris,
                        );
                        let rep = if did {
                            let fixed_normals = ensure_local_normals(&sp, sn.as_deref(), &si);
                            Arc::new(VlmUniqueGeometry {
                                positions: sp,
                                normals: fixed_normals,
                                uvs: has_uvs.then_some(su),
                                indices: si,
                            })
                        } else {
                            geom.clone()
                        };
                        (*ptr, *bucket, rep)
                    })
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect();

        for (ptr, bucket, rep) in simplified_vec {
            vlm_proxy_cache.insert((ptr, bucket), rep.clone());
            map_ptrs.insert(ptr, rep);
        }

        let mut new_total = 0usize;
        for p in placements.iter_mut() {
            let ptr = Arc::as_ptr(&p.geom) as usize;
            if let Some(rep) = map_ptrs.get(&ptr) {
                p.geom = rep.clone();
            }
            new_total += p.geom.indices.len() / 3;
        }
        cur_total = new_total;
        println!(
            "  -> [{label}] Pass {} 结果: {:.2}M 三角面 ({} 份唯一代理, 缓存命中 {})",
            pass + 1,
            cur_total as f64 / 1e6,
            map_ptrs.len(),
            cache_hits,
        );
        let _ = std::io::stdout().flush();
        if cur_total <= max_tris {
            break;
        }
    }
}

#[cfg(test)]
mod scene_qem_tests {
    use super::{presimplify_geometry, SimplifyProfile};

    #[test]
    fn presimplify_preserves_tiled_uv_seams_and_step_riser_normals() {
        // 4x2 grid of disconnected UV tiles (simulating marble floor tiles) + vertical 90-deg stair riser
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        for ix in 0..4 {
            for iz in 0..2 {
                let x0 = ix as f32 * 0.5;
                let x1 = (ix + 1) as f32 * 0.5;
                let z0 = iz as f32 * 0.5;
                let z1 = (iz + 1) as f32 * 0.5;
                let base = positions.len() as u32;
                positions.extend_from_slice(&[
                    [x0, 0.0, z0],
                    [x1, 0.0, z0],
                    [x1, 0.0, z1],
                    [x0, 0.0, z1],
                ]);
                normals.extend_from_slice(&[[0.0, 1.0, 0.0]; 4]);
                uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        // Vertical riser sharing X/Z edge at z=1.0
        let rbase = positions.len() as u32;
        positions.extend_from_slice(&[
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [2.0, 0.5, 1.0],
            [0.0, 0.5, 1.0],
        ]);
        normals.extend_from_slice(&[[0.0, 0.0, 1.0]; 4]);
        uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        indices.extend_from_slice(&[
            rbase,
            rbase + 1,
            rbase + 2,
            rbase,
            rbase + 2,
            rbase + 3,
        ]);

        let orig_tris = indices.len() / 3;
        let (_sp, _sn, su, si, _did) =
            presimplify_geometry(positions, Some(normals), uvs, indices, 4, false, SimplifyProfile::Standard);
        assert!(si.len() / 3 >= orig_tris - 2);
        assert!(!su.is_empty());
    }

    #[test]
    fn presimplify_eliminates_bevel_normal_contamination_and_slivers() {
        use bevy_math::Vec3;
        // Construct a flat horizontal marble slab (8x8 subdivisions -> 128 flat tris)
        // bordered by narrow 1.5cm 90-deg vertical bevel skirts sharing boundary positions with hard normals.
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        let n = 8usize;
        let size = 1.0f32;
        for iz in 0..=n {
            for ix in 0..=n {
                let x = ix as f32 / n as f32 * size;
                let z = iz as f32 / n as f32 * size;
                positions.push([x, 0.0, z]);
                normals.push([0.0, 1.0, 0.0]);
                uvs.push([x, z]);
            }
        }
        let stride = n + 1;
        for iz in 0..n {
            for ix in 0..n {
                let i0 = (iz * stride + ix) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + stride as u32 + 1;
                let i3 = i0 + stride as u32;
                indices.extend_from_slice(&[i0, i2, i1, i0, i3, i2]);
            }
        }
        // Attach 1.5cm vertical bevel strip along z=0 sharing boundary X coordinates with -Z normals
        for ix in 0..n {
            let x0 = ix as f32 / n as f32 * size;
            let x1 = (ix + 1) as f32 / n as f32 * size;
            let b = positions.len() as u32;
            positions.extend_from_slice(&[
                [x0, 0.0, 0.0],
                [x1, 0.0, 0.0],
                [x1, -0.015, 0.0],
                [x0, -0.015, 0.0],
            ]);
            normals.extend_from_slice(&[[0.0, 0.0, -1.0]; 4]);
            uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 0.05], [0.0, 0.05]]);
            indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }

        let orig_tris = indices.len() / 3;
        let (sp, sn_opt, _su, si, did) =
            presimplify_geometry(positions, Some(normals), uvs, indices, 32, false, SimplifyProfile::Standard);
        assert!(did && si.len() / 3 < orig_tris);
        let sn = sn_opt.expect("normals should be preserved");
        for tri in si.chunks_exact(3) {
            let p0 = Vec3::from_array(sp[tri[0] as usize]);
            let p1 = Vec3::from_array(sp[tri[1] as usize]);
            let p2 = Vec3::from_array(sp[tri[2] as usize]);
            let c = (p1 - p0).cross(p2 - p0);
            if c.length_squared() <= 1e-12 {
                continue;
            }
            let gn = c.normalize();
            for &vid in tri {
                let vn = Vec3::from_array(sn[vid as usize]).normalize();
                assert!(
                    vn.dot(gn) >= 0.35,
                    "Post-QEM normal diverged from geometric normal: dot={}",
                    vn.dot(gn)
                );
            }
        }
    }
}

fn push_zone_placement(
    collector: &mut VlmSceneCollector,
    p: &VlmPlacement,
    core_xz: Option<[f32; 4]>,
    expanded_xz: Option<[f32; 4]>,
) {
    let push_slice = |col: &mut VlmSceneCollector, idxs: &[u32], occluder_only: bool| {
        col.push_indexed_mesh_with_transmission(
            &p.geom.positions,
            &p.geom.normals,
            p.geom.uvs.as_deref(),
            idxs,
            p.world.as_ref(),
            p.mat_info,
            p.uv_tf,
            p.alpha_mask_id,
            p.alpha_cutoff,
            occluder_only,
            p.transmission_pass_prob,
        );
    };

    let (Some(core), Some(expanded)) = (core_xz, expanded_xz) else {
        push_slice(collector, &p.geom.indices, p.occluder_only);
        return;
    };

    let tile_xz = [
        core[0] - (core[0] - expanded[0]).max(0.0) * 0.70,
        core[1] + (expanded[1] - core[1]).max(0.0) * 0.70,
        core[2] - (core[2] - expanded[2]).max(0.0) * 0.70,
        core[3] + (expanded[3] - core[3]).max(0.0) * 0.70,
    ];

    // 若整个实例完全落在扩展铺砖区 tile_xz 内，零拷贝快速推入
    if p.aabb_min[0] >= tile_xz[0]
        && p.aabb_max[0] <= tile_xz[1]
        && p.aabb_min[2] >= tile_xz[2]
        && p.aabb_max[2] <= tile_xz[3]
    {
        push_slice(collector, &p.geom.indices, p.occluder_only);
        return;
    }

    // 对跨扩展铺砖边界的大型网格/地面逐三角形划分 tile_xz (铺砖) vs 外壳 margin_occluder
    let mut core_indices = Vec::new();
    let mut margin_indices = Vec::new();
    let world = p.world.unwrap_or(Mat4::IDENTITY);
    for tri in p.geom.indices.chunks_exact(3) {
        let p0 = world.transform_point3(Vec3::from_array(p.geom.positions[tri[0] as usize]));
        let p1 = world.transform_point3(Vec3::from_array(p.geom.positions[tri[1] as usize]));
        let p2 = world.transform_point3(Vec3::from_array(p.geom.positions[tri[2] as usize]));
        let tmin_x = p0.x.min(p1.x).min(p2.x);
        let tmax_x = p0.x.max(p1.x).max(p2.x);
        let tmin_z = p0.z.min(p1.z).min(p2.z);
        let tmax_z = p0.z.max(p1.z).max(p2.z);
        if tmax_x < expanded[0] || tmin_x > expanded[1] || tmax_z < expanded[2] || tmin_z > expanded[3] {
            continue;
        }
        let cx = (p0.x + p1.x + p2.x) * (1.0 / 3.0);
        let cz = (p0.z + p1.z + p2.z) * (1.0 / 3.0);
        if cx >= tile_xz[0] && cx <= tile_xz[1] && cz >= tile_xz[2] && cz <= tile_xz[3] {
            core_indices.extend_from_slice(tri);
        } else {
            margin_indices.extend_from_slice(tri);
        }
    }

    if !core_indices.is_empty() {
        push_slice(collector, &core_indices, p.occluder_only);
    }
    if !margin_indices.is_empty() {
        push_slice(collector, &margin_indices, true);
    }
}

fn filter_lights_for_xz(lights: &[SceneLight], expanded_xz: [f32; 4]) -> Vec<SceneLight> {
    lights
        .iter()
        .filter(|l| {
            if l.kind == "Directional" {
                return true;
            }
            let r = l.range.unwrap_or(10.0).max(2.0);
            let px = l.translation[0];
            let pz = l.translation[2];
            px + r >= expanded_xz[0]
                && px - r <= expanded_xz[1]
                && pz + r >= expanded_xz[2]
                && pz - r <= expanded_xz[3]
        })
        .cloned()
        .collect()
}

fn bake_vlm_and_probes_for_scene(
    placements: &mut Vec<VlmPlacement>,
    alpha_masks: &[VlmAlphaMask],
    lights: &[SceneLight],
    world_hdri: Option<&SceneWorldHdri>,
    options: &SceneExportOptions<'_>,
) -> SceneLightingBakeResult {
    if options.zone_size <= 0.0 {
        // 单区模式若开启 --crop-aabb，优先丢弃完全落在外扩展区之外的实例，并在推送时按三角形级裁剪核心区 vs 外缘遮挡壳
        let crop_xz_pair = options.crop_aabb.map(|(cmin, cmax)| {
            let overlap = options.zone_overlap.max(4.0);
            let core_xz = [cmin[0], cmax[0], cmin[2], cmax[2]];
            let expanded_xz = [
                cmin[0] - overlap,
                cmax[0] + overlap,
                cmin[2] - overlap,
                cmax[2] + overlap,
            ];
            (core_xz, expanded_xz)
        });
        if let Some((_, expanded_xz)) = crop_xz_pair {
            placements.retain(|p| aabb_overlaps_xz(p.aabb_min, p.aabb_max, expanded_xz));
        }

        // 单区模式直接按 vlm_max_tris 约束（若启用 GPU 烘焙则额外确保 <= 11.8M 以适配 DX12 双 StorageBuffer 硬上限）
        let single_zone_cap = if options.vlm_max_tris > 0 {
            if options.vlm.use_gpu {
                options.vlm_max_tris.min(11_800_000)
            } else {
                options.vlm_max_tris
            }
        } else if options.vlm.use_gpu {
            11_800_000
        } else {
            0
        };
        if single_zone_cap > 0 {
            let mut single_zone_proxy_cache = HashMap::new();
            apply_proxy_decimation_sloppy(
                placements,
                single_zone_cap,
                "VLM-SingleZone-Cap",
                &mut single_zone_proxy_cache,
            );
        }

        println!("\n[4.5/5] 正在离线烘焙静态表面 VLM 与 3D Irradiance Volume 探针...");
        let _ = std::io::stdout().flush();
        let rel_vlm = format!("{}.vlm.bin", options.input_stem);
        let abs_vlm = options.out_dir.join(&rel_vlm);
        let rel_probe = format!("{}.irradiance.ktx2", options.input_stem);
        let abs_probe = options.out_dir.join(&rel_probe);

        let mut collector = VlmSceneCollector::default();
        for m in alpha_masks {
            collector.add_alpha_mask(m.clone());
        }
        let (core_opt, exp_opt) = match crop_xz_pair {
            Some((c, e)) => (Some(c), Some(e)),
            None => (None, None),
        };
        for p in placements.iter() {
            push_zone_placement(&mut collector, p, core_opt, exp_opt);
        }
        if collector.triangle_count() == 0 {
            return SceneLightingBakeResult::default();
        }
        let filtered_lights;
        let active_lights = if let Some((_, expanded_xz)) = crop_xz_pair {
            filtered_lights = filter_lights_for_xz(lights, expanded_xz);
            filtered_lights.as_slice()
        } else {
            lights
        };
        let mut probe_cfg = options.probes;
        if let Some((core_xz, _)) = crop_xz_pair {
            let probe_pad = (options.zone_overlap.max(4.0) * 0.5).clamp(2.0, 5.0);
            probe_cfg.custom_xz_bounds = Some([
                core_xz[0] - probe_pad,
                core_xz[1] + probe_pad,
                core_xz[2] - probe_pad,
                core_xz[3] + probe_pad,
            ]);
        }
        let probe_arg = probe_cfg.enabled.then_some(probe_cfg);
        let probe_path_arg = probe_cfg.enabled.then_some(abs_probe.as_path());
        match bake_and_save_vlm_with_probes(
            collector,
            active_lights,
            world_hdri,
            options.out_dir,
            &abs_vlm,
            options.vlm,
            probe_arg,
            probe_path_arg,
        ) {
            Ok(report) => {
                let irr_file = report.probe_bounds_min.map(|_| rel_probe);
                return SceneLightingBakeResult {
                    vlm_file: Some(rel_vlm),
                    irradiance_file: irr_file,
                    irradiance_bounds_min: report.probe_bounds_min,
                    irradiance_bounds_max: report.probe_bounds_max,
                    irradiance_resolution: report.probe_resolution,
                    lighting_zones: Vec::new(),
                };
            }
            Err(err) => {
                eprintln!("  [警告] VLM + 探针烘焙失败: {err}");
                return SceneLightingBakeResult::default();
            }
        }
    }

    // 多 Zone 分区烘焙（Scope A 分区热切换）：取消易打穿几何的全局 pre-cap，改为逐分区收集 expanded_xz 后独立按 vlm_max_tris 控制精度
    let mut vlm_proxy_cache: HashMap<(usize, usize), Arc<VlmUniqueGeometry>> = HashMap::new();

    // 多 Zone 分区烘焙（Scope A 分区热切换）
    let mut overall_min_x = f32::INFINITY;
    let mut overall_max_x = f32::NEG_INFINITY;
    let mut overall_min_z = f32::INFINITY;
    let mut overall_max_z = f32::NEG_INFINITY;
    let mut overall_min_y = f32::INFINITY;
    let mut overall_max_y = f32::NEG_INFINITY;
    for p in placements.iter().filter(|p| !p.occluder_only) {
        overall_min_x = overall_min_x.min(p.aabb_min[0]);
        overall_max_x = overall_max_x.max(p.aabb_max[0]);
        overall_min_y = overall_min_y.min(p.aabb_min[1]);
        overall_max_y = overall_max_y.max(p.aabb_max[1]);
        overall_min_z = overall_min_z.min(p.aabb_min[2]);
        overall_max_z = overall_max_z.max(p.aabb_max[2]);
    }
    if let Some((cmin, cmax)) = options.crop_aabb {
        overall_min_x = overall_min_x.max(cmin[0]);
        overall_max_x = overall_max_x.min(cmax[0]);
        overall_min_z = overall_min_z.max(cmin[2]);
        overall_max_z = overall_max_z.min(cmax[2]);
    }
    if !overall_min_x.is_finite() || overall_max_x <= overall_min_x || overall_max_z <= overall_min_z
    {
        return SceneLightingBakeResult::default();
    }

    let zs = options.zone_size.max(4.0);
    let overlap = options.zone_overlap.max(0.0);
    let min_gx = (overall_min_x / zs).floor() as i32;
    let max_gx = (overall_max_x / zs).floor() as i32;
    let min_gz = (overall_min_z / zs).floor() as i32;
    let max_gz = (overall_max_z / zs).floor() as i32;

    let zones_dir = options.out_dir.join("zones");
    let _ = std::fs::create_dir_all(&zones_dir);

    println!(
        "\n[4.5/5] 正在执行多 Zone 光照分区烘焙 (zone_size={:.1}m, overlap={:.1}m, grid=[{}..{}]x[{}..{}])...",
        zs, overlap, min_gx, max_gx, min_gz, max_gz
    );

    let mut lighting_zones = Vec::new();
    for gx in min_gx..=max_gx {
        for gz in min_gz..=max_gz {
            let core_min_x = gx as f32 * zs;
            let core_max_x = core_min_x + zs;
            let core_min_z = gz as f32 * zs;
            let core_max_z = core_min_z + zs;
            let core_xz = [core_min_x, core_max_x, core_min_z, core_max_z];
            let expanded_xz = [
                core_min_x - overlap,
                core_max_x + overlap,
                core_min_z - overlap,
                core_max_z + overlap,
            ];

            let has_core_surface = placements
                .iter()
                .any(|p| !p.occluder_only && aabb_overlaps_xz(p.aabb_min, p.aabb_max, core_xz));
            if !has_core_surface {
                continue;
            }

            let zone_id = format!("{}_zone_{}_{}", options.input_stem, gx, gz);
            let rel_vlm = format!("zones/{zone_id}.vlm.bin");
            let abs_vlm = options.out_dir.join(&rel_vlm);
            let rel_probe = format!("zones/{zone_id}.irradiance.ktx2");
            let abs_probe = options.out_dir.join(&rel_probe);
            let sidecar_path = zones_dir.join(format!("{zone_id}.zone.json"));

            let matches_filter = options.zone_filter.is_empty()
                || options
                    .zone_filter
                    .iter()
                    .any(|f| zone_id.contains(f.as_str()));
            if !matches_filter {
                if already_exists_non_empty(&abs_vlm, true)
                    && sidecar_path.is_file()
                    && let Ok(bytes) = std::fs::read(&sidecar_path)
                    && let Ok(cached_zone) = serde_json::from_slice::<SceneLightingZone>(&bytes)
                {
                    lighting_zones.push(cached_zone);
                }
                continue;
            }

            if options.resume
                && options.zone_filter.is_empty()
                && already_exists_non_empty(&abs_vlm, true)
                && sidecar_path.is_file()
                && let Ok(bytes) = std::fs::read(&sidecar_path)
                && let Ok(cached_zone) = serde_json::from_slice::<SceneLightingZone>(&bytes)
            {
                println!("  -> [Resume] 复用已烘焙分区: {zone_id}");
                let _ = std::io::stdout().flush();
                lighting_zones.push(cached_zone);
                continue;
            }

            let mut zone_placements: Vec<VlmPlacement> = placements
                .iter()
                .filter(|p| aabb_overlaps_xz(p.aabb_min, p.aabb_max, expanded_xz))
                .cloned()
                .collect();
            apply_proxy_decimation_sloppy(
                &mut zone_placements,
                options.vlm_max_tris,
                &zone_id,
                &mut vlm_proxy_cache,
            );

            let mut collector = VlmSceneCollector::default();
            for m in alpha_masks {
                collector.add_alpha_mask(m.clone());
            }
            for p in &zone_placements {
                push_zone_placement(&mut collector, p, Some(core_xz), Some(expanded_xz));
            }
            drop(zone_placements);
            if collector.triangle_count() == 0 {
                continue;
            }

            let zone_lights = filter_lights_for_xz(lights, expanded_xz);
            let mut probe_cfg = options.probes;
            let probe_pad_xz = (overlap * 0.5).clamp(2.0, 4.0);
            probe_cfg.custom_xz_bounds = Some([
                core_min_x - probe_pad_xz,
                core_max_x + probe_pad_xz,
                core_min_z - probe_pad_xz,
                core_max_z + probe_pad_xz,
            ]);

            println!(
                "\n  [Zone] 烘焙分区 {zone_id} (XZ=[{core_min_x:.1}..{core_max_x:.1}]x[{core_min_z:.1}..{core_max_z:.1}], tris={})",
                collector.triangle_count()
            );
            let _ = std::io::stdout().flush();
            let probe_arg = probe_cfg.enabled.then_some(probe_cfg);
            let probe_path_arg = probe_cfg.enabled.then_some(abs_probe.as_path());
            match bake_and_save_vlm_with_probes(
                collector,
                &zone_lights,
                world_hdri,
                options.out_dir,
                &abs_vlm,
                options.vlm,
                probe_arg,
                probe_path_arg,
            ) {
                Ok(report) => {
                    let irr_file = report.probe_bounds_min.map(|_| rel_probe);
                    let zone_entry = SceneLightingZone {
                        id: zone_id,
                        bounds_min: [core_min_x, overall_min_y, core_min_z],
                        bounds_max: [core_max_x, overall_max_y, core_max_z],
                        vlm_file: rel_vlm,
                        irradiance_file: irr_file,
                        irradiance_bounds_min: report.probe_bounds_min,
                        irradiance_bounds_max: report.probe_bounds_max,
                        irradiance_resolution: report.probe_resolution,
                    };
                    if let Ok(json) = serde_json::to_string_pretty(&zone_entry) {
                        let _ = std::fs::write(&sidecar_path, json);
                    }
                    lighting_zones.push(zone_entry);
                    let _ = std::io::stdout().flush();
                }
                Err(err) => {
                    eprintln!("  [警告] 分区 {zone_id} 烘焙失败: {err}");
                }
            }
        }
    }

    let first = lighting_zones.first().cloned();
    SceneLightingBakeResult {
        vlm_file: first.as_ref().map(|z| z.vlm_file.clone()),
        irradiance_file: first.as_ref().and_then(|z| z.irradiance_file.clone()),
        irradiance_bounds_min: first.as_ref().and_then(|z| z.irradiance_bounds_min),
        irradiance_bounds_max: first.as_ref().and_then(|z| z.irradiance_bounds_max),
        irradiance_resolution: first.as_ref().and_then(|z| z.irradiance_resolution),
        lighting_zones,
    }
}

/// `--rebuild-proxies -i <existing.meshlet_scene.json> -o <out_dir>` 零 glTF 遍历快车道：
/// 直接从已落盘 `.meshlet_mesh` 分波次并行解包 LOD0 几何，重算 `*_proxy.meshlet_mesh` 并写回清单。
pub fn rebuild_proxies_from_manifest(
    manifest_path: &Path,
    options: &SceneExportOptions<'_>,
) -> Result<(), Box<dyn std::error::Error>> {
    AsyncComputeTaskPool::get_or_init(TaskPool::default);
    let t_start = Instant::now();
    println!("\n[Proxy-Rebuild] 读取现有清单（跳过 glTF 遍历）: {}", manifest_path.display());
    let raw_bytes = std::fs::read(manifest_path)?;
    let mut manifest: MeshletSceneManifest = serde_json::from_slice(&raw_bytes)
        .map_err(|e| format!("解析清单 JSON 失败: {e}"))?;

    struct UniqueMeshMeta {
        max_world_diag: f32,
        is_merged_batch: bool,
        foliage_mode: bool,
        boost_tris: Option<usize>,
    }
    let mut unique_map: HashMap<String, UniqueMeshMeta> = HashMap::new();
    for inst in &manifest.meshlet_instances {
        let tf = Mat4::from_scale_rotation_translation(
            Vec3::from_array(inst.scale),
            Quat::from_array(inst.rotation),
            Vec3::from_array(inst.translation),
        );
        let (wmin, wmax) = transform_local_aabb(inst.aabb_min, inst.aabb_max, &tf);
        let world_diag = (Vec3::from_array(wmax) - Vec3::from_array(wmin))
            .max(Vec3::ZERO)
            .length();
        let rel = inst.mesh.replace('\\', "/");
        let is_merged = inst.name.starts_with("static_");
        let is_fol = rel.contains("_foliage");
        let matched_boost = options
            .proxy_boost_rules
            .iter()
            .filter(|(re, _)| re.is_match(&inst.name) || re.is_match(&rel))
            .map(|(_, t)| *t)
            .max();
        let entry = unique_map.entry(rel).or_insert(UniqueMeshMeta {
            max_world_diag: world_diag,
            is_merged_batch: is_merged,
            foliage_mode: is_fol,
            boost_tris: matched_boost,
        });
        entry.max_world_diag = entry.max_world_diag.max(world_diag);
        entry.is_merged_batch |= is_merged;
        entry.foliage_mode |= is_fol;
        if let Some(bt) = matched_boost {
            entry.boost_tris = Some(entry.boost_tris.map_or(bt, |cur| cur.max(bt)));
        }
    }

    let mut work_list: Vec<(String, f32, bool, bool, Option<usize>)> = unique_map
        .into_iter()
        .filter(|(_, m)| !options.proxy_boost_only || m.boost_tris.is_some())
        .map(|(rel, m)| {
            (
                rel,
                m.max_world_diag,
                m.is_merged_batch,
                m.foliage_mode,
                m.boost_tris,
            )
        })
        .collect();
    work_list.sort_by(|a, b| a.0.cmp(&b.0));

    let total = work_list.len();
    println!(
        "[Proxy-Rebuild{}] 共 {} 个唯一高模 Meshlet 待评估（proxy_max_tris={}），按 32 个/波流式并行重烘...",
        if options.proxy_boost_only { " [boost-only]" } else { "" },
        total,
        options.proxy_max_tris
    );
    let _ = std::io::stdout().flush();

    let proxy_resume = options.resume && !options.rebuild_proxies;
    let pool = AsyncComputeTaskPool::get();
    let mut proxy_results: HashMap<String, Option<String>> = HashMap::with_capacity(total);
    let mut built_count = 0usize;
    let mut done_count = 0usize;

    for wave in work_list.chunks(32) {
        let wave_res: Vec<Result<(String, Option<String>, bool), String>> = wave
            .par_chunk_map(pool, 1, |_, chunk| {
                chunk
                    .iter()
                    .map(|(rel_mesh, max_diag, is_merged, foliage_mode, boost_tris)| {
                        let abs_mesh = options.out_dir.join(rel_mesh);
                        if !abs_mesh.is_file() {
                            return Ok((rel_mesh.clone(), None, false));
                        }
                        let file = std::fs::File::open(&abs_mesh)
                            .map_err(|e| format!("打开 {} 失败: {e}", abs_mesh.display()))?;
                        let mut reader = BufReader::new(file);
                        let ml = MeshletMesh::load_from_reader(&mut reader)
                            .map_err(|e| format!("解析 {} 失败: {e}", abs_mesh.display()))?;
                        let (positions, normals, uvs, indices) = ml.extract_lod0_geometry();
                        drop(ml);
                        let tri_count = indices.len() / 3;
                        let mut eff_proxy_tris = compute_adaptive_proxy_tris_for_kind(
                            options.proxy_max_tris,
                            tri_count,
                            *max_diag,
                            *is_merged,
                            *foliage_mode,
                        );
                        if let Some(bt) = *boost_tris {
                            eff_proxy_tris = eff_proxy_tris.max(bt);
                        }
                        let needs_proxy = eff_proxy_tris > 0
                            && tri_count > eff_proxy_tris.saturating_mul(3) / 2;
                        if !needs_proxy {
                            return Ok((rel_mesh.clone(), None, false));
                        }
                        let rel_proxy = format!(
                            "{}_proxy.meshlet_mesh",
                            rel_mesh.strip_suffix(".meshlet_mesh").unwrap_or(rel_mesh)
                        );
                        let abs_proxy = options.out_dir.join(&rel_proxy);
                        if already_exists_non_empty(&abs_proxy, proxy_resume) {
                            return Ok((rel_mesh.clone(), Some(rel_proxy), false));
                        }
                        let (pp, pn_opt, pu, pi, _) = presimplify_geometry(
                            positions,
                            Some(normals),
                            uvs,
                            indices,
                            eff_proxy_tris,
                            *foliage_mode,
                            SimplifyProfile::Proxy,
                        );
                        let pn = ensure_local_normals(&pp, pn_opt.as_deref(), &pi);
                        let quant = if *foliage_mode {
                            options.quantization.max(5)
                        } else {
                            options.quantization
                        };
                        build_and_save_single_meshlet(
                            &pp,
                            &pn,
                            &pu,
                            &pi,
                            quant,
                            *foliage_mode,
                            None,
                            &abs_proxy,
                            &rel_proxy,
                        )?;
                        Ok((rel_mesh.clone(), Some(rel_proxy), true))
                    })
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect();

        for item in wave_res {
            let (rel, proxy_opt, did_build) =
                item.map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            if did_build {
                built_count += 1;
            }
            done_count += 1;
            proxy_results.insert(rel, proxy_opt);
        }
        println!(
            "  [Proxy-Rebuild] 进度: {}/{} ({:.0}%, 已重生成 {}, 耗时 {:.1}s)",
            done_count,
            total,
            (done_count as f64) * 100.0 / (total.max(1) as f64),
            built_count,
            t_start.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
    }

    for inst in &mut manifest.meshlet_instances {
        let rel = inst.mesh.replace('\\', "/");
        if let Some(new_proxy) = proxy_results.get(&rel) {
            inst.proxy_mesh = new_proxy.clone();
        }
    }
    let out_manifest_path = options.out_dir.join(
        manifest_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("scene.meshlet_scene.json"),
    );
    std::fs::write(&out_manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    println!(
        "\n=======================================================\n[Proxy-Rebuild] 完成！重生成 {} 个 Proxy（总耗时 {:.1}s）\n  更新清单: {}\n=======================================================",
        built_count,
        t_start.elapsed().as_secs_f64(),
        out_manifest_path.display()
    );
    Ok(())
}

/// 按资产语义分类计算 `--rebuild-mesh3d-lods` 的离散植被 LOD 比例与叶片面积补偿配置：
/// - `GrassEdge` 等高频地面草边条：重面资产激进压低 LOD1/LOD2 上限，释放运行期 `Mesh3d` 面数预算；
/// - 常规 `AlphaMask` 灌木/乔木植被：适度提高 LOD1/LOD2 保留比并启用叶片面积补偿，防止远近端成浮空碎叶；
/// - 玻璃/非植被摆件：保持原比例并关闭叶片补偿。
fn resolve_rebuild_lod_profile(
    base_ratios: &[f32],
    lod0_tris: usize,
    is_grass_edge: bool,
    is_foliage_mask: bool,
) -> (Vec<f32>, Mesh3dLodBuildOptions) {
    let mut ratios = base_ratios.to_vec();
    if is_grass_edge {
        let opts = Mesh3dLodBuildOptions {
            leaf_area_compensation: true,
            max_leaf_scale: 1.25,
        };
        if lod0_tris > 12_000 {
            if ratios.len() >= 3 {
                let l2_cap = (10_000.0 / lod0_tris as f32).clamp(0.015, 0.05);
                let l1_cap = (24_000.0 / lod0_tris as f32).clamp(l2_cap, 0.12);
                ratios[1] = ratios[1].min(l1_cap);
                ratios[2] = ratios[2].min(l2_cap);
            } else if ratios.len() == 2 {
                let l1_cap = (18_000.0 / lod0_tris as f32).clamp(0.02, 0.12);
                ratios[1] = ratios[1].min(l1_cap);
            }
        }
        return (ratios, opts);
    }
    if is_foliage_mask {
        let opts = Mesh3dLodBuildOptions {
            leaf_area_compensation: true,
            max_leaf_scale: 1.75,
        };
        if lod0_tris >= 2_000 {
            if ratios.len() >= 3 && ratios[1] <= 0.45 && ratios[2] <= 0.20 {
                ratios[1] = 0.55;
                ratios[2] = 0.28;
            } else if ratios.len() == 2 && ratios[1] <= 0.45 {
                ratios[1] = 0.55;
            }
        }
        return (ratios, opts);
    }
    (
        ratios,
        Mesh3dLodBuildOptions {
            leaf_area_compensation: false,
            max_leaf_scale: 1.0,
        },
    )
}

/// `--rebuild-mesh3d-lods -i <existing.meshlet_scene.json> -o <out_dir>` 零 glTF 遍历快车道：
/// 从现有 `.mesh3d_lod` 提取 LOD0 并按改进的离散叶片抽稀与面积补偿算法并行重建 LOD1/LOD2 写回磁盘。
pub fn rebuild_mesh3d_lods_from_manifest(
    manifest_path: &Path,
    out_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    AsyncComputeTaskPool::get_or_init(TaskPool::default);
    let t_start = Instant::now();
    println!(
        "\n[Mesh3d-LOD-Rebuild] 读取现有清单（跳过 glTF 遍历）: {}",
        manifest_path.display()
    );
    let raw_bytes = std::fs::read(manifest_path)?;
    let manifest: MeshletSceneManifest = serde_json::from_slice(&raw_bytes)
        .map_err(|e| format!("解析清单 JSON 失败: {e}"))?;

    let mat_by_id: HashMap<u32, &SceneMaterial> =
        manifest.materials.iter().map(|m| (m.id, m)).collect();
    let mut meta_map: HashMap<String, (bool, bool)> = HashMap::new();
    const FOLIAGE_KEYWORDS: [&str; 15] = [
        "leaf", "leaves", "bush", "tree", "foliage", "hedge", "plant", "flower", "fern", "vine",
        "ivy", "howea", "dypsis", "dryopteris", "shrub",
    ];
    for inst in &manifest.mesh3d_instances {
        let rel = inst.mesh.replace('\\', "/");
        if rel.is_empty() {
            continue;
        }
        let mat = mat_by_id.get(&inst.material_id).copied();
        let inst_lower = inst.name.to_ascii_lowercase();
        let mat_lower = mat.map(|m| m.name.to_ascii_lowercase()).unwrap_or_default();
        let is_grass_edge = inst_lower.contains("grassedge")
            || inst_lower.contains("grass_edge")
            || mat_lower.contains("grassedge")
            || mat_lower.contains("grass_edge");
        let is_foliage_mask = mat.is_some_and(|m| m.alpha_mode.eq_ignore_ascii_case("Mask"))
            || FOLIAGE_KEYWORDS
                .iter()
                .any(|kw| inst_lower.contains(kw) || mat_lower.contains(kw));
        let entry = meta_map.entry(rel).or_insert((false, false));
        entry.0 |= is_grass_edge;
        entry.1 |= is_foliage_mask;
    }
    let mut work_list: Vec<(String, bool, bool)> = meta_map
        .into_iter()
        .map(|(rel, (g, f))| (rel, g, f))
        .collect();
    work_list.sort_by(|a, b| a.0.cmp(&b.0));
    let total = work_list.len();
    println!(
        "[Mesh3d-LOD-Rebuild] 共 {} 个唯一 .mesh3d_lod 资产，按 32 个/波并行重建多级 LOD...",
        total
    );
    let _ = std::io::stdout().flush();

    let pool = AsyncComputeTaskPool::get();
    let mut rebuilt_count = 0usize;
    let mut grass_edge_count = 0usize;
    let mut foliage_boost_count = 0usize;
    let mut done_count = 0usize;
    let mut total_old_lod0 = 0u64;
    let mut total_old_finest_coarse = 0u64;
    let mut total_new_finest_coarse = 0u64;
    let mut reductions: Vec<(usize, String, Vec<usize>, Vec<usize>)> = Vec::new();

    for wave in work_list.chunks(32) {
        let wave_res: Vec<Result<(String, Vec<usize>, Vec<usize>, bool, bool, bool), String>> = wave
            .par_chunk_map(pool, 1, |_, chunk| {
                chunk
                    .iter()
                    .map(|(rel_mesh, is_grass_edge, is_foliage_mask)| {
                        let abs_path = out_dir.join(rel_mesh);
                        if !abs_path.is_file() {
                            return Ok((rel_mesh.clone(), Vec::new(), Vec::new(), false, false, false));
                        }
                        let asset = load_mesh3d_lod_asset(&abs_path)?;
                        let old_tris: Vec<usize> =
                            asset.lod_indices.iter().map(|v| v.len() / 3).collect();
                        if asset.lod_indices.len() <= 1 || asset.lod_indices[0].len() < 3 {
                            return Ok((
                                rel_mesh.clone(),
                                old_tris.clone(),
                                old_tris,
                                false,
                                false,
                                false,
                            ));
                        }
                        let base_ratios =
                            infer_lod_ratios_from_filename(&abs_path, asset.lod_indices.len());
                        let asset = compact_mesh3d_to_lod0(asset);
                        let lod0_tris = asset.lod_indices[0].len() / 3;
                        let (ratios, build_opts) = resolve_rebuild_lod_profile(
                            &base_ratios,
                            lod0_tris,
                            *is_grass_edge,
                            *is_foliage_mask,
                        );
                        let mut rebuilt = build_mesh3d_lod_asset_with_options(
                            asset.positions,
                            asset.normals,
                            asset.uvs,
                            asset.colors,
                            &asset.lod_indices[0],
                            &ratios,
                            build_opts,
                        )?;
                        rebuilt.skip_tangents = asset.skip_tangents;
                        let new_tris: Vec<usize> =
                            rebuilt.lod_indices.iter().map(|v| v.len() / 3).collect();
                        save_mesh3d_lod_asset(&rebuilt, &abs_path)
                            .map_err(|e| format!("写入 {} 失败: {e}", abs_path.display()))?;
                        Ok((
                            rel_mesh.clone(),
                            old_tris,
                            new_tris,
                            true,
                            *is_grass_edge,
                            !is_grass_edge && *is_foliage_mask,
                        ))
                    })
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect();

        for item in wave_res {
            let (rel, old_t, new_t, did_rebuild, did_grass, did_foliage) =
                item.map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            done_count += 1;
            if did_rebuild {
                rebuilt_count += 1;
                if did_grass {
                    grass_edge_count += 1;
                } else if did_foliage {
                    foliage_boost_count += 1;
                }
                let old_l0 = old_t.first().copied().unwrap_or(0);
                let old_last = old_t.last().copied().unwrap_or(old_l0);
                let new_last = new_t.last().copied().unwrap_or(old_l0);
                total_old_lod0 += old_l0 as u64;
                total_old_finest_coarse += old_last as u64;
                total_new_finest_coarse += new_last as u64;
                let saved = old_last.saturating_sub(new_last);
                if saved > 0 {
                    reductions.push((saved, rel, old_t, new_t));
                }
            }
        }
        println!(
            "  [Mesh3d-LOD-Rebuild] 进度: {}/{} ({:.0}%, 已重建 {}, 耗时 {:.1}s)",
            done_count,
            total,
            (done_count as f64) * 100.0 / (total.max(1) as f64),
            rebuilt_count,
            t_start.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
    }

    reductions.sort_by(|a, b| b.0.cmp(&a.0));
    println!(
        "\n=======================================================\n[Mesh3d-LOD-Rebuild] 完成！重建 {} 个多级 .mesh3d_lod（总耗时 {:.1}s）\n  草边条降面: {} | 植被补偿提密: {} | 汇总最粗 LOD 面数: {} -> {} tris (LOD0 合计: {} tris)\n=======================================================",
        rebuilt_count,
        t_start.elapsed().as_secs_f64(),
        grass_edge_count,
        foliage_boost_count,
        total_old_finest_coarse,
        total_new_finest_coarse,
        total_old_lod0
    );
    for (saved, rel, old_t, new_t) in reductions.into_iter().take(5) {
        println!(
            "  Top 减面 -{saved}: {rel} | {:?} -> {:?}",
            old_t, new_t
        );
    }
    let _ = std::io::stdout().flush();
    Ok(())
}

fn avg_rgba_linear_rgb(img: &image::RgbaImage) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let mut cnt = 0usize;
    for p in img.pixels() {
        for c in 0..3 {
            let s = p.0[c] as f32 / 255.0;
            let lin = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
            sum[c] += lin as f64;
        }
        cnt += 1;
    }
    if cnt == 0 {
        [1.0, 1.0, 1.0]
    } else {
        [
            (sum[0] / cnt as f64) as f32,
            (sum[1] / cnt as f64) as f32,
            (sum[2] / cnt as f64) as f32,
        ]
    }
}

fn build_alpha_mask_from_rgba(
    img: &image::RgbaImage,
    wrap_u: u8,
    wrap_v: u8,
) -> VlmAlphaMask {
    let (w, h) = img.dimensions();
    let pixels = img.pixels().map(|p| p.0[3]).collect();
    VlmAlphaMask {
        width: w,
        height: h,
        wrap_u,
        wrap_v,
        pixels,
    }
}

fn wrap_str_to_vlm_code(mode: &str) -> u8 {
    match mode {
        "ClampToEdge" => 1,
        "MirroredRepeat" => 2,
        _ => 0,
    }
}

/// `--vlm-only -i <existing.meshlet_scene.json> -o <out_dir>` 零 glTF 遍历快车道：
/// 直接从已落盘 `.meshlet_mesh` + `.mesh3d_lod` 与磁盘贴图流式解包静态阴影投射体，完全跳过 glTF 解压与预简化！
pub fn bake_vlm_from_manifest(
    manifest_path: &Path,
    options: &SceneExportOptions<'_>,
) -> Result<(), Box<dyn std::error::Error>> {
    AsyncComputeTaskPool::get_or_init(TaskPool::default);
    let t_start = Instant::now();
    println!(
        "\n[VLM-From-Manifest] 读取现有清单（跳过 glTF 节点遍历与预简化）: {}",
        manifest_path.display()
    );
    let raw_bytes = std::fs::read(manifest_path)?;
    let mut manifest: MeshletSceneManifest = serde_json::from_slice(&raw_bytes)
        .map_err(|e| format!("解析清单 JSON 失败: {e}"))?;

    apply_cli_sun_override(&mut manifest.lights, options);
    let world_hdri = if let Some(hdri_path) = options.hdri_override {
        Some(bundle_hdri_cfg(
            SceneWorldHdri {
                image: hdri_path.to_string_lossy().into_owned(),
                strength: options.hdri_strength,
                yaw_degrees: options.hdri_yaw,
                projection: "equirectangular".to_string(),
            },
            manifest_path.parent(),
            options.out_dir,
            options.resume,
        ))
    } else {
        manifest.world_hdri.clone()
    };

    // 1. 预解码 BaseColor 贴图用于材质色溢均值 & 植被 AlphaMask 阴影遮罩
    let mut albedo_paths: Vec<String> = Vec::new();
    let mut mask_tex_paths: Vec<String> = Vec::new();
    for mat in &manifest.materials {
        if let Some(ref rel) = mat.base_color_texture
            && !rel.trim().is_empty()
        {
            let norm = rel.replace('\\', "/");
            if options.vlm.alpha_mask_shadows
                && (mat.alpha_mode == "Mask" || mat.alpha_mode == "Blend")
            {
                mask_tex_paths.push(norm.clone());
            }
            albedo_paths.push(norm);
        }
    }
    let mask_imgs = decode_textures_rgba(
        options.out_dir,
        &mask_tex_paths,
        options.vlm.alpha_mask_max_size,
    );
    let remaining_albedo: Vec<String> = albedo_paths
        .into_iter()
        .filter(|p| !mask_imgs.contains_key(p))
        .collect();
    let albedo_thumbs = decode_textures_rgba(options.out_dir, &remaining_albedo, 64);

    let vlm_materials: Vec<VlmMaterialInfo> = manifest
        .materials
        .iter()
        .map(|mat| {
            let avg = mat.base_color_texture.as_deref().and_then(|rel| {
                let k = rel.replace('\\', "/");
                mask_imgs
                    .get(&k)
                    .or_else(|| albedo_thumbs.get(&k))
                    .map(avg_rgba_linear_rgb)
            });
            VlmMaterialInfo::from_scene_material(mat, avg)
        })
        .collect();
    drop(albedo_thumbs);

    let mut alpha_masks: Vec<VlmAlphaMask> = Vec::new();
    let mut mat_alpha_mask_ids: Vec<Option<u32>> = vec![None; manifest.materials.len()];
    if options.vlm.alpha_mask_shadows {
        let mut mask_cache: HashMap<(String, u8, u8), u32> = HashMap::new();
        for (mi, mat) in manifest.materials.iter().enumerate() {
            if mat.alpha_mode != "Mask" && mat.alpha_mode != "Blend" {
                continue;
            }
            if let Some(ref rel) = mat.base_color_texture {
                let k = rel.replace('\\', "/");
                if let Some(img) = mask_imgs.get(&k) {
                    let wu = wrap_str_to_vlm_code(&mat.wrap_mode[0]);
                    let wv = wrap_str_to_vlm_code(&mat.wrap_mode[1]);
                    let id = *mask_cache.entry((k, wu, wv)).or_insert_with(|| {
                        let new_id = alpha_masks.len() as u32;
                        alpha_masks.push(build_alpha_mask_from_rgba(img, wu, wv));
                        new_id
                    });
                    mat_alpha_mask_ids[mi] = Some(id);
                }
            }
        }
    }
    drop(mask_imgs);

    // 2. 并行解包所有参与 VLM 的唯一静态 `.meshlet_mesh`（丢弃 UVs 节省内存）与 shadow `.mesh3d_lod`
    let mut unique_meshlets: HashSet<String> = HashSet::new();
    let mut selected_meshlets: Vec<(&SceneMeshletInstance, String)> = Vec::new();
    for inst in &manifest.meshlet_instances {
        if inst.dynamic {
            continue;
        }
        let rel = inst.mesh.replace('\\', "/");
        if inst.name.contains("_novlm") || rel.contains("_novlm") {
            continue;
        }
        let mat_name = manifest
            .materials
            .get(inst.material_id as usize)
            .map(|m| m.name.as_str())
            .unwrap_or("");
        if is_hlod_ignored_placeholder(&inst.name, &rel, mat_name) {
            continue;
        }
        if !options.out_dir.join(&rel).is_file() {
            continue;
        }
        unique_meshlets.insert(rel.clone());
        selected_meshlets.push((inst, rel));
    }

    let mut unique_m3d_needs_uv: HashMap<String, bool> = HashMap::new();
    let mut selected_m3ds: Vec<(&SceneMesh3dInstance, String, u32, f32, f32)> = Vec::new();
    for inst in &manifest.mesh3d_instances {
        if inst.tag.contains("DYN") || !inst.cast_shadows {
            continue;
        }
        let rel = inst.mesh.replace('\\', "/");
        if !options.out_dir.join(&rel).is_file() {
            continue;
        }
        let Some(mat) = manifest.materials.get(inst.material_id as usize) else {
            continue;
        };
        let is_trans = inst.tag == "MESH3D_TRANS" || mat.alpha_mode == "Blend";
        let base_alpha = mat.base_color[3].clamp(0.0, 1.0);
        let raw_cutoff = if mat.alpha_mode == "Mask" {
            mat.alpha_cutoff.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pass_prob = if is_trans {
            (1.0 - base_alpha * 0.72).clamp(0.18, 0.88)
        } else {
            0.0
        };
        if !is_trans && (base_alpha <= 1e-4 || raw_cutoff > base_alpha) {
            continue;
        }
        let mask_id = mat_alpha_mask_ids
            .get(inst.material_id as usize)
            .copied()
            .flatten()
            .unwrap_or(u32::MAX);
        let eff_cutoff = if is_trans {
            0.5
        } else {
            (raw_cutoff / base_alpha).clamp(0.0, 1.001)
        };
        let entry = unique_m3d_needs_uv.entry(rel.clone()).or_insert(false);
        *entry |= mask_id != u32::MAX;
        selected_m3ds.push((inst, rel, mask_id, eff_cutoff, pass_prob));
    }

    let pool = AsyncComputeTaskPool::get();
    let meshlet_list: Vec<String> = unique_meshlets.into_iter().collect();
    println!(
        "  [VLM-From-Manifest] 正在并行解包 {} 个唯一 Meshlet 与 {} 个唯一 Mesh3d LOD0 资产...",
        meshlet_list.len(),
        unique_m3d_needs_uv.len()
    );
    let _ = std::io::stdout().flush();

    let unpacked_meshlets: HashMap<String, Arc<VlmUniqueGeometry>> = meshlet_list
        .par_chunk_map(pool, 16, |_, chunk| {
            let mut out = Vec::with_capacity(chunk.len());
            for rel in chunk {
                let abs = options.out_dir.join(rel);
                if let Ok(file) = std::fs::File::open(&abs) {
                    let mut reader = BufReader::new(file);
                    if let Ok(ml) = MeshletMesh::load_from_reader(&mut reader) {
                        let (positions, normals, _, indices) = ml.extract_lod0_geometry();
                        if !indices.is_empty() {
                            out.push((
                                rel.clone(),
                                Arc::new(VlmUniqueGeometry {
                                    positions,
                                    normals,
                                    uvs: None,
                                    indices,
                                }),
                            ));
                        }
                    }
                }
            }
            out
        })
        .into_iter()
        .flatten()
        .collect();

    let m3d_list: Vec<(String, bool)> = unique_m3d_needs_uv.into_iter().collect();
    let unpacked_m3ds: HashMap<String, Arc<VlmUniqueGeometry>> = m3d_list
        .par_chunk_map(pool, 16, |_, chunk| {
            let mut out = Vec::with_capacity(chunk.len());
            for (rel, need_uv) in chunk {
                let abs = options.out_dir.join(rel);
                if let Ok((positions, normals, uvs, indices)) = load_mesh3d_lod0_geometry(&abs)
                    && !indices.is_empty()
                {
                    out.push((
                        rel.clone(),
                        Arc::new(VlmUniqueGeometry {
                            positions,
                            normals,
                            uvs: need_uv.then_some(uvs),
                            indices,
                        }),
                    ));
                }
            }
            out
        })
        .into_iter()
        .flatten()
        .collect();

    let mut placements = Vec::with_capacity(selected_meshlets.len() + selected_m3ds.len());
    for (inst, rel) in selected_meshlets {
        let Some(geom) = unpacked_meshlets.get(&rel) else {
            continue;
        };
        let tf = Mat4::from_scale_rotation_translation(
            Vec3::from_array(inst.scale),
            Quat::from_array(inst.rotation),
            Vec3::from_array(inst.translation),
        );
        let (wmin, wmax) = transform_local_aabb(inst.aabb_min, inst.aabb_max, &tf);
        let mat_info = vlm_materials.get(inst.material_id as usize).copied().unwrap_or(
            VlmMaterialInfo {
                diffuse_albedo: [0.5, 0.5, 0.5],
                emissive: [0.0, 0.0, 0.0],
                double_sided: false,
            },
        );
        placements.push(VlmPlacement {
            geom: Arc::clone(geom),
            world: Some(tf),
            aabb_min: wmin,
            aabb_max: wmax,
            mat_info,
            uv_tf: None,
            alpha_mask_id: u32::MAX,
            alpha_cutoff: 0.5,
            occluder_only: inst.name.contains("_occ") || rel.contains("_occ"),
            transmission_pass_prob: 0.0,
        });
    }
    drop(unpacked_meshlets);

    for (inst, rel, mask_id, eff_cutoff, pass_prob) in selected_m3ds {
        let Some(geom) = unpacked_m3ds.get(&rel) else {
            continue;
        };
        let tf = Mat4::from_scale_rotation_translation(
            Vec3::from_array(inst.scale),
            Quat::from_array(inst.rotation),
            Vec3::from_array(inst.translation),
        );
        let (wmin, wmax) = transform_local_aabb(inst.aabb_min, inst.aabb_max, &tf);
        let mat_opt = manifest.materials.get(inst.material_id as usize);
        let uv_tf = mat_opt.and_then(|m| m.uv_transform);
        let mat_info = vlm_materials.get(inst.material_id as usize).copied().unwrap_or(
            VlmMaterialInfo {
                diffuse_albedo: [0.5, 0.5, 0.5],
                emissive: [0.0, 0.0, 0.0],
                double_sided: true,
            },
        );
        placements.push(VlmPlacement {
            geom: Arc::clone(geom),
            world: Some(tf),
            aabb_min: wmin,
            aabb_max: wmax,
            mat_info,
            uv_tf,
            alpha_mask_id: mask_id,
            alpha_cutoff: eff_cutoff,
            occluder_only: true,
            transmission_pass_prob: pass_prob,
        });
    }
    drop(unpacked_m3ds);

    println!(
        "  [VLM-From-Manifest] 解包完成: {} 个摆放实例 (含 {} 个 AlphaMask)，进入 VLM 烘焙 (耗时 {:.1}s)...",
        placements.len(),
        alpha_masks.len(),
        t_start.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let lighting_out = bake_vlm_and_probes_for_scene(
        &mut placements,
        &alpha_masks,
        &manifest.lights,
        world_hdri.as_ref(),
        options,
    );
    drop(placements);
    drop(alpha_masks);

    manifest.version = manifest.version.max(3);
    manifest.world_hdri = world_hdri;
    manifest.vlm_file = lighting_out.vlm_file;
    manifest.irradiance_file = lighting_out.irradiance_file;
    manifest.irradiance_bounds_min = lighting_out.irradiance_bounds_min;
    manifest.irradiance_bounds_max = lighting_out.irradiance_bounds_max;
    manifest.irradiance_resolution = lighting_out.irradiance_resolution;
    if !lighting_out.lighting_zones.is_empty() {
        manifest.lighting_zones = lighting_out.lighting_zones;
    }

    let out_manifest_path = options.out_dir.join(
        manifest_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("scene.meshlet_scene.json"),
    );
    std::fs::write(&out_manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    println!(
        "\n=======================================================\n[VLM-From-Manifest] 完成！（总耗时 {:.1}s）\n  更新清单: {}\n  多 Zone 分区数: {}\n=======================================================",
        t_start.elapsed().as_secs_f64(),
        out_manifest_path.display(),
        manifest.lighting_zones.len()
    );
    Ok(())
}

#[cfg(test)]
mod light_blocker_tests {
    use super::is_hidden_light_blocker;

    #[test]
    fn detects_light_blocker_by_mesh_or_node_name() {
        assert!(is_hidden_light_blocker("SM_ThroneRoom_LightBlocker_A1_1_7358ae87d522f70e", "x"));
        assert!(is_hidden_light_blocker("mesh", "SM_ThroneRoom_LightBlocker_A1_1"));
        assert!(!is_hidden_light_blocker("SM_ThroneRoom_WallArchGrate_A1_1", "SM_ThroneRoom_WallArchGrate_A1_1"));
    }
}

#[cfg(test)]
mod proxy_profile_tests {
    use super::{presimplify_geometry, SimplifyProfile};

    /// 带高频起伏 + 大范围平铺 UV 的球面（模拟雕花铁艺/装饰），验证 Proxy 档位能真正降到目标面数附近
    fn bumpy_tiled_sphere(n: usize) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        for i in 0..=n {
            for j in 0..=n {
                let u = i as f32 / n as f32;
                let v = j as f32 / n as f32;
                let theta = u * std::f32::consts::PI;
                let phi = v * std::f32::consts::TAU;
                let bump = 1.0 + 0.04 * (theta * 23.0).sin() * (phi * 19.0).cos();
                let (st, ct) = theta.sin_cos();
                let (sp, cp) = phi.sin_cos();
                positions.push([bump * st * cp, bump * ct, bump * st * sp]);
                normals.push([st * cp, ct, st * sp]);
                uvs.push([u * 12.0 - 4.0, v * 12.0 - 4.0]);
            }
        }
        let mut indices = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let a = (i * (n + 1) + j) as u32;
                let b = a + 1;
                let c = a + (n + 1) as u32;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        (positions, normals, uvs, indices)
    }

    #[test]
    fn proxy_profile_reaches_target_on_bumpy_tiled_uv_surface() {
        let (p, n, uv, idx) = bumpy_tiled_sphere(64);
        let orig = idx.len() / 3;
        let target = 200usize;
        let (_, _, _, si, did) =
            presimplify_geometry(p, Some(n), uv, idx, target, false, SimplifyProfile::Proxy);
        let got = si.len() / 3;
        assert!(did && got < orig / 4, "proxy should shrink a lot: {orig} -> {got}");
        assert!(got <= target * 3, "proxy tris {got} should be near target {target}");
    }

    #[test]
    fn proxy_profile_preserves_uv_islands_without_cross_seam_stretching() {
        // 构造共享 3D 接缝 x=0.5 的左右两个不同 UV 岛网格（左岛 U∈[0,0.4], 右岛 U∈[2.0,2.8]，合计 6400 面），
        // 验证 Proxy 简化后总面数显著下降且绝不出现跨 UV 岛拉丝三角形。
        let nx = 40usize;
        let ny = 40usize;
        let mut pos = Vec::new();
        let mut norm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();

        for strip in 0..2usize {
            let base = pos.len() as u32;
            let x0 = strip as f32 * 0.5;
            for iy in 0..=ny {
                let fy = iy as f32 / ny as f32;
                for ix in 0..=nx {
                    let fx = ix as f32 / nx as f32;
                    let x = x0 + fx * 0.5;
                    let y = fy;
                    let z = 0.03 * (x * 12.0).sin() * (y * 12.0).cos();
                    pos.push([x, y, z]);
                    norm.push([0.0, 0.0, 1.0]);
                    let u = if strip == 0 {
                        fx * 0.4
                    } else {
                        2.0 + fx * 0.8
                    };
                    uv.push([u, fy]);
                }
            }
            let stride = (nx + 1) as u32;
            for iy in 0..ny as u32 {
                for ix in 0..nx as u32 {
                    let a = base + iy * stride + ix;
                    let b = a + 1;
                    let c = a + stride;
                    let d = c + 1;
                    idx.extend_from_slice(&[a, b, c, b, d, c]);
                }
            }
        }

        let (_sp, _sn, su, si, did) =
            presimplify_geometry(pos, Some(norm), uv, idx, 400, false, SimplifyProfile::Proxy);
        let got_tris = si.len() / 3;
        assert!(did && got_tris < 1200, "got_tris={got_tris}");
        for tri in si.chunks_exact(3) {
            let us = [
                su[tri[0] as usize][0],
                su[tri[1] as usize][0],
                su[tri[2] as usize][0],
            ];
            let has_left = us.iter().any(|&u| u < 0.6);
            let has_right = us.iter().any(|&u| u > 1.8);
            assert!(
                !(has_left && has_right),
                "detected cross-UV-seam stretching triangle: {:?}",
                us
            );
        }
    }

    #[test]
    fn is_true_foliage_candidate_rejects_placeholder_and_architecture() {
        assert!(!super::is_true_foliage_candidate(
            "SM_Courtyard_2thFloor_A1_1",
            "SM_Courtyard_2thFloor_A1_1",
            "Placeholder_a0593caaf096b1bd"
        ));
        assert!(!super::is_true_foliage_candidate(
            "SM_ThroneRoom_MainGate_TreeOrnament_A1_1",
            "mesh_door_ornament",
            "MI_Gold"
        ));
        assert!(!super::is_true_foliage_candidate(
            "Awning_01",
            "mesh_254_prim_0",
            "M_Tarp_Awning_A1"
        ));
        assert!(super::is_true_foliage_candidate(
            "SM_Bush_A03",
            "SM_Bush_A03",
            "MI_Foliage_Bush"
        ));
        assert!(super::is_true_foliage_candidate(
            "SM_LeafPile",
            "SM_LeafPile",
            "MI_LeafPile"
        ));
        assert!(super::is_true_foliage_candidate(
            "Mesh_001",
            "IvyWall",
            "MI_Ivy_Leaves"
        ));
    }

    #[test]
    fn adaptive_proxy_tris_scales_up_large_batches_and_down_small_props() {
        let small = super::compute_adaptive_proxy_tris(5000, 12_000, 1.8, false);
        assert_eq!(small, 2500);
        let large_batch = super::compute_adaptive_proxy_tris(5000, 120_000, 18.0, true);
        assert!(
            (6_500..=9_000).contains(&large_batch),
            "large architectural batch should receive 6.5k..9k tight proxy budget, got {large_batch}"
        );
    }

    #[test]
    fn adaptive_proxy_tris_for_kind_protects_foliage_and_dense_ornate_arches() {
        let canopy = super::compute_adaptive_proxy_tris_for_kind(5000, 60_000, 5.0, false, true);
        assert_eq!(canopy, 7_500);

        let ornate_arch =
            super::compute_adaptive_proxy_tris_for_kind(5000, 90_000, 3.2, false, false);
        assert_eq!(ornate_arch, 10_800);

        let huge_pillar =
            super::compute_adaptive_proxy_tris_for_kind(5000, 150_000, 5.0, false, false);
        assert_eq!(huge_pillar, 11_000);

        let low_poly_prop =
            super::compute_adaptive_proxy_tris_for_kind(5000, 12_000, 1.8, false, false);
        assert_eq!(low_poly_prop, 2_500);
    }

    #[test]
    fn proxy_hard_cap_prunes_micro_islands_without_destroying_main_shell() {
        let mut pos = Vec::new();
        let mut norm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();

        // 1 个 10m x 10m 完整大墙面 (2 tris, 面积 = 100 m^2)
        pos.extend_from_slice(&[
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
        ]);
        norm.extend_from_slice(&[[0.0, 0.0, 1.0]; 4]);
        uv.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        idx.extend_from_slice(&[0, 1, 2, 0, 2, 3]);

        // 6000 个 2cm x 2cm 独立装饰微片 (12,000 tris, 总面积仅 2.4 m^2)
        for i in 0..6000u32 {
            let ox = (i % 100) as f32 * 0.09 + 0.1;
            let oy = (i / 100) as f32 * 0.15 + 0.1;
            let base = pos.len() as u32;
            pos.extend_from_slice(&[
                [ox, oy, 0.05],
                [ox + 0.02, oy, 0.05],
                [ox + 0.02, oy + 0.02, 0.05],
                [ox, oy + 0.02, 0.05],
            ]);
            norm.extend_from_slice(&[[0.0, 0.0, 1.0]; 4]);
            uv.extend_from_slice(&[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]]);
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        let (sp, _, _, si, did) =
            presimplify_geometry(pos, Some(norm), uv, idx, 1_500, false, SimplifyProfile::Proxy);
        let out_tris = si.len() / 3;
        assert!(did && out_tris <= 4_000, "expected micro-islands pruned <= 4000 tris, got {out_tris}");

        let mut kept_area = 0.0f32;
        for tri in si.chunks_exact(3) {
            let p0 = super::Vec3::from_array(sp[tri[0] as usize]);
            let p1 = super::Vec3::from_array(sp[tri[1] as usize]);
            let p2 = super::Vec3::from_array(sp[tri[2] as usize]);
            kept_area += 0.5 * (p1 - p0).cross(p2 - p0).length();
        }
        assert!(
            kept_area >= 99.0,
            "100 m^2 main architectural shell must stay intact, kept_area={kept_area:.2}"
        );
    }

    #[test]
    fn foliage_component_decimation_preserves_leaves_without_origami_spikes() {
        // 构造 200 片均匀分布在 [-1, 1]^2 的独立 2-三角形小草叶（共 400 面，边长 ~0.05m）
        let mut pos = Vec::new();
        let mut norm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();
        let s = 0.05f32;
        for row in 0..10 {
            for col in 0..20 {
                let cx = -0.95 + col as f32 * 0.10;
                let cz = -0.90 + row as f32 * 0.20;
                let base = pos.len() as u32;
                pos.extend_from_slice(&[
                    [cx - s * 0.5, 0.0, cz],
                    [cx + s * 0.5, 0.0, cz],
                    [cx + s * 0.5, s, cz + s * 0.5],
                    [cx - s * 0.5, s, cz + s * 0.5],
                ]);
                for _ in 0..4 {
                    norm.push([0.0, 1.0, 0.0]);
                    uv.push([0.0, 0.0]);
                }
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }

        let (dp, _, _, di, did) = super::decimate_foliage_components(pos, Some(norm), uv, idx, 100);
        assert!(did);
        let got_tris = di.len() / 3;
        assert!((70..=120).contains(&got_tris), "got_tris={got_tris}");

        let mut quadrants = [false; 4];
        for tri in di.chunks_exact(3) {
            let p0 = super::Vec3::from_array(dp[tri[0] as usize]);
            let p1 = super::Vec3::from_array(dp[tri[1] as usize]);
            let p2 = super::Vec3::from_array(dp[tri[2] as usize]);
            let max_edge = p0.distance(p1).max(p1.distance(p2)).max(p2.distance(p0));
            assert!(max_edge < 0.15, "unexpected cross-leaf spike edge={max_edge}");
            let q = ((p0.x >= 0.0) as usize) + 2 * ((p0.z >= 0.0) as usize);
            quadrants[q] = true;
        }
        assert!(quadrants.iter().all(|&v| v), "all 4 quadrants should keep foliage");

        // 单连通整体网格不会被强行拆毁
        let (sp, sn, suv, sidx) = bumpy_tiled_sphere(12);
        let orig_sphere = sidx.len();
        let (_, _, _, s_out, s_did) = super::decimate_foliage_components(sp, Some(sn), suv, sidx, 40);
        assert!(!s_did);
        assert_eq!(s_out.len(), orig_sphere);
    }

    #[test]
    fn vlm_proxy_breaks_border_lock_and_hits_cache() {
        use std::collections::HashMap;
        use std::sync::Arc;
        use bevy_math::Mat4;
        use crate::scene::VlmUniqueGeometry;
        use crate::vlm_baker::VlmMaterialInfo;

        bevy_tasks::AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::default);

        // 构造由 120 根离散且高细分的镂空细柱组成的网格，模拟常规 LockBorder + QEM 容易卡死的铁艺窗花
        let mut pos = Vec::new();
        let mut norm = Vec::new();
        let mut idx = Vec::new();
        for c in 0..120 {
            let ox = (c % 12) as f32 * 0.25;
            let oz = (c / 12) as f32 * 0.25;
            let base = pos.len() as u32;
            for r in 0..=8 {
                let y = r as f32 * 0.1;
                pos.push([ox, y, oz]);
                pos.push([ox + 0.04, y, oz]);
                norm.push([0.0, 0.0, 1.0]);
                norm.push([0.0, 0.0, 1.0]);
            }
            for r in 0..8u32 {
                let a = base + r * 2;
                idx.extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
            }
        }
        let geom = Arc::new(VlmUniqueGeometry {
            positions: pos,
            normals: norm,
            uvs: None,
            indices: idx,
        });
        let orig_tris = geom.indices.len() / 3; // 1920 tris
        let mut cache = HashMap::new();
        let make_placement = || crate::scene::VlmPlacement {
            geom: geom.clone(),
            world: Some(Mat4::IDENTITY),
            aabb_min: [0.0, 0.0, 0.0],
            aabb_max: [3.0, 1.0, 3.0],
            mat_info: VlmMaterialInfo {
                diffuse_albedo: [0.5; 3],
                emissive: [0.0; 3],
                double_sided: false,
            },
            uv_tf: None,
            alpha_mask_id: u32::MAX,
            alpha_cutoff: 0.5,
            occluder_only: false,
            transmission_pass_prob: 0.0,
        };

        let mut p1 = vec![make_placement()];
        super::apply_proxy_decimation_sloppy(&mut p1, 350, "test_z1", &mut cache);
        let out_tris = p1[0].geom.indices.len() / 3;
        assert!(
            out_tris <= 420 && out_tris < orig_tris / 2,
            "VLM proxy should shrink below 420 (got {out_tris} from {orig_tris})"
        );
        assert!(!cache.is_empty());

        let mut p2 = vec![make_placement()];
        super::apply_proxy_decimation_sloppy(&mut p2, 350, "test_z2", &mut cache);
        assert_eq!(p2[0].geom.indices.len() / 3, out_tris);
    }

    #[test]
    fn stream_tier_normalize_and_manifest_serde_roundtrip() {
        assert_eq!(super::normalize_stream_tier("Auto"), None);
        assert_eq!(super::normalize_stream_tier(""), None);
        assert_eq!(
            super::normalize_stream_tier("landmark").as_deref(),
            Some("Landmark")
        );
        assert_eq!(
            super::normalize_stream_tier("arch").as_deref(),
            Some("Architecture")
        );
        assert_eq!(
            super::normalize_stream_tier("foliage").as_deref(),
            Some("Foliage")
        );

        let inst_plain = super::SceneMeshletInstance {
            name: "wall".into(),
            chunk: "main".into(),
            mesh: "meshes/wall.meshlet_mesh".into(),
            proxy_mesh: None,
            material_id: 0,
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
            aabb_min: [-1.0; 3],
            aabb_max: [1.0; 3],
            dynamic: false,
            cast_shadows: true,
            stream_tier: None,
            cull_dist: None,
            hlod_group: None,
        };
        let s_plain = serde_json::to_string(&inst_plain).unwrap();
        assert!(!s_plain.contains("stream_tier"));
        assert!(!s_plain.contains("cull_dist"));

        let mut inst_tagged = inst_plain;
        inst_tagged.stream_tier = Some("Landmark".into());
        inst_tagged.cull_dist = Some(180.0);
        let s_tagged = serde_json::to_string(&inst_tagged).unwrap();
        assert!(s_tagged.contains("\"stream_tier\":\"Landmark\""));
        assert!(s_tagged.contains("\"cull_dist\":180.0"));
    }

    #[test]
    fn parallel_static_merge_preserves_batch_geometry_and_counts() {
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();
        // 20x20 细分平面（800 正常面）+ 2 个退化零面积三角形
        let nx = 20usize;
        for iy in 0..=nx {
            for ix in 0..=nx {
                pos.push([ix as f32 * 0.25, 0.0, iy as f32 * 0.25]);
                nrm.push([0.0, 1.0, 0.0]);
                uv.push([ix as f32 * 0.1, iy as f32 * 0.1]);
            }
        }
        let stride = (nx + 1) as u32;
        for iy in 0..nx as u32 {
            for ix in 0..nx as u32 {
                let a = iy * stride + ix;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                idx.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
        idx.extend_from_slice(&[0, 0, 1, 2, 2, 3]);

        let mut job = super::PendingStaticMergeJob {
            node_name: "StaticFloor".into(),
            positions: pos,
            normals: Some(nrm),
            uvs: uv,
            indices: idx,
            active_worlds: vec![bevy_math::Mat4::IDENTITY],
            is_foliage: false,
            can_use_fast_sloppy: false,
            rule_ratio: Some(0.35),
            effective_max_prim: Some(320),
            simplify_profile: super::SimplifyProfile::Standard,
            chunk_tag: "main".into(),
            stream_tier: Some("Architecture".into()),
            mat_id: 0,
            cast_shadows: true,
            batch_vlm_mode: super::StaticBatchVlmMode::Normal,
            cull_dist: None,
            hlod_group: None,
            hlod_dist: None,
            hlod_tris: None,
            hlod_exclude: false,
        };
        let res = super::process_static_merge_job(&mut job);

        assert_eq!(res.removed_deg, 2);
        assert!(res.did_simplify);
        let out_tris = res.indices.len() / 3;
        assert!(out_tris > 0 && out_tris <= 320, "got out_tris={out_tris}");
        assert!((res.local_center.x - 2.5).abs() < 0.05);
        assert!((res.local_center.z - 2.5).abs() < 0.05);
    }

    #[test]
    fn proxy_never_deletes_modular_arch_blocks_into_swiss_cheese() {
        // 构造 2,500 块独立的 0.5m x 0.5m 模块化拱顶石板 (5,000 tris, 总面积 625 m^2；单块 0.25 m^2 占比 0.04% < 0.05%)
        let mut pos = Vec::new();
        let mut norm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();
        for iy in 0..50u32 {
            for ix in 0..50u32 {
                let x0 = ix as f32 * 0.55;
                let z0 = iy as f32 * 0.55;
                let base = pos.len() as u32;
                pos.extend_from_slice(&[
                    [x0, 0.0, z0],
                    [x0 + 0.5, 0.0, z0],
                    [x0 + 0.5, 0.0, z0 + 0.5],
                    [x0, 0.0, z0 + 0.5],
                ]);
                norm.extend_from_slice(&[[0.0, 1.0, 0.0]; 4]);
                uv.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        // 1. 直接验证 prune_proxy_micro_components 严守面积阈值与保留下限，绝不触发 < 0.05% 旁路批量删块
        let pruned_idx = super::prune_proxy_micro_components(&pos, &idx, 1_500, 0.85);
        assert_eq!(
            pruned_idx.len(),
            idx.len(),
            "0.25 m^2 modular ceiling tiles must not be pruned into swiss cheese"
        );

        // 2. 构造 2,500 块 0.8m x 0.25m x 0.8m 3D 拱顶藻井盒体，走完整 SimplifyProfile::Proxy 流程验证面积保底
        let mut pos3 = Vec::new();
        let mut norm3 = Vec::new();
        let mut uv3 = Vec::new();
        let mut idx3 = Vec::new();
        for iy in 0..50u32 {
            for ix in 0..50u32 {
                let x0 = ix as f32 * 0.85;
                let z0 = iy as f32 * 0.85;
                let b = pos3.len() as u32;
                pos3.extend_from_slice(&[
                    [x0, 0.0, z0],
                    [x0 + 0.8, 0.0, z0],
                    [x0 + 0.8, 0.25, z0],
                    [x0, 0.25, z0],
                    [x0, 0.0, z0 + 0.8],
                    [x0 + 0.8, 0.0, z0 + 0.8],
                    [x0 + 0.8, 0.25, z0 + 0.8],
                    [x0, 0.25, z0 + 0.8],
                ]);
                for _ in 0..8 {
                    norm3.push([0.0, 1.0, 0.0]);
                    uv3.push([0.0, 0.0]);
                }
                idx3.extend_from_slice(&[
                    b, b + 2, b + 1, b, b + 3, b + 2,
                    b + 4, b + 5, b + 6, b + 4, b + 6, b + 7,
                    b + 3, b + 7, b + 6, b + 3, b + 6, b + 2,
                ]);
            }
        }
        let orig_area3: f32 = idx3
            .chunks_exact(3)
            .map(|t| {
                let p0 = super::Vec3::from_array(pos3[t[0] as usize]);
                let p1 = super::Vec3::from_array(pos3[t[1] as usize]);
                let p2 = super::Vec3::from_array(pos3[t[2] as usize]);
                0.5 * (p1 - p0).cross(p2 - p0).length()
            })
            .sum();
        let (sp, _, _, si, _) =
            presimplify_geometry(pos3, Some(norm3), uv3, idx3, 5_000, false, SimplifyProfile::Proxy);
        let kept_area3: f32 = si
            .chunks_exact(3)
            .map(|t| {
                let p0 = super::Vec3::from_array(sp[t[0] as usize]);
                let p1 = super::Vec3::from_array(sp[t[1] as usize]);
                let p2 = super::Vec3::from_array(sp[t[2] as usize]);
                0.5 * (p1 - p0).cross(p2 - p0).length()
            })
            .sum();
        assert!(
            kept_area3 >= orig_area3 * 0.84,
            "modular 3D arch coffers must retain >=84% surface area: orig={orig_area3:.1}, kept={kept_area3:.1}"
        );
    }

    #[test]
    fn resolve_rebuild_lod_profile_splits_grass_edge_and_foliage_bushes() {
        let base = [1.0f32, 0.4, 0.15];
        let (grass_r, grass_opts) = super::resolve_rebuild_lod_profile(&base, 424_333, true, true);
        let est_l2 = (424_333.0 * grass_r[2]).round() as usize;
        assert!(
            (9_800..=10_200).contains(&est_l2),
            "GrassEdge m3d_878_0 LOD2 target should be ~10k tris, got {est_l2}"
        );
        assert!(grass_opts.leaf_area_compensation);

        let (bush_r, bush_opts) = super::resolve_rebuild_lod_profile(&base, 83_418, false, true);
        assert_eq!(bush_r, vec![1.0, 0.55, 0.28]);
        assert!(bush_opts.leaf_area_compensation);
        assert!((bush_opts.max_leaf_scale - 1.75).abs() < 1e-4);

        let (glass_r, glass_opts) = super::resolve_rebuild_lod_profile(&base, 1_000, false, false);
        assert_eq!(glass_r, base);
        assert!(!glass_opts.leaf_area_compensation);
    }
}
