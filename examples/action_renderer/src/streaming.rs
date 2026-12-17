//! Chunk 区块级资源流送与 `Mesh3d` 自动 LOD 挂载调度模块
//!
//! 职责：
//! 1. 按 Blender 中设置的 `bevy_chunk`（如 `exterior_main`、`interior_wine`）组织场景单元 `SceneChunk`；
//! 2. 根据相机到区块包围盒（AABB）的距离，异步加载或滞后卸载整个区块的 `.meshlet_mesh` 与 `.mesh3d_lod` 资产；
//! 3. 当 `.mesh3d_lod` 异步加载就绪后，自动为每个 LOD 级别生成 `Mesh3d` 实体并挂载 `VisibilityRange` 组件实现距离切换与远距剔除。

use std::collections::{HashMap, HashSet, VecDeque};

use bevy::{
    camera::visibility::VisibilityRange,
    ecs::system::SystemParam,
    light::NotShadowCaster,
    pbr::experimental::meshlet::{MeshletMesh, MeshletMesh3d},
    prelude::*,
};

use crate::{
    lod_loader::Mesh3dLodAsset,
    scene_loader::{ChunkMaterialPool, PendingSceneMipmaps},
    vlm::VlmStatus,
};

/// 资产流送语义层级（支持 Blender `bevy_stream_tier` 显式打标，未打标资产按包围盒尺寸与植被特征自动归类）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StreamTier {
    /// 宏观地标/穹顶/城墙（>= 10m）：超远常驻、严禁被 Base 预算淘汰
    Landmark,
    /// 主建筑结构/立柱/墙段/楼板（4~10m）：远距可见、超出近距自动切换省贴图材质
    Architecture,
    /// 中型道具/栏杆/掩体（1.5~4m）：中距加载
    Prop,
    /// 小件装饰/碎石（< 1.5m）：短距加载、内存紧张时最先淘汰
    Small,
    /// 大型乔木/藤蔓植被（diag >= 3m）：较短距加载并触发网格淘汰
    FoliageFar,
    /// 草丛/花草/半透明件（diag < 3m 或 MESH3D_TRANS）：极短距加载并硬剔除
    FoliageNear,
}

impl StreamTier {
    /// 预算淘汰优先级（数值越大越先淘汰；`0` 表示永不淘汰）
    pub fn eviction_priority(self) -> u8 {
        match self {
            StreamTier::Small => 5,
            StreamTier::FoliageNear => 4,
            StreamTier::FoliageFar => 3,
            StreamTier::Prop => 2,
            StreamTier::Architecture => 1,
            StreamTier::Landmark => 0,
        }
    }

    pub fn can_budget_evict(self) -> bool {
        self != StreamTier::Landmark
    }

    pub fn supports_far_material(self) -> bool {
        matches!(self, StreamTier::Landmark | StreamTier::Architecture)
    }

    pub fn is_foliage(self) -> bool {
        matches!(self, StreamTier::FoliageFar | StreamTier::FoliageNear)
    }

    pub fn short_label(self) -> &'static str {
        match self {
            StreamTier::Landmark => "Landmark",
            StreamTier::Architecture => "Arch",
            StreamTier::Prop => "Prop",
            StreamTier::Small => "Small",
            StreamTier::FoliageFar => "FolFar",
            StreamTier::FoliageNear => "FolNear",
        }
    }

    pub fn detail_distance_scale(self) -> f32 {
        match self {
            StreamTier::Small => 0.65,
            StreamTier::FoliageNear => 0.85,
            StreamTier::FoliageFar => 1.15,
            StreamTier::Prop => 0.85,
            StreamTier::Architecture => 1.15,
            StreamTier::Landmark => 1.55,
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

fn is_architectural_canopy(name: &str, material_name: &str) -> bool {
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

/// 根据显式标签或包围盒尺寸/植被属性推导 `StreamTier`
pub fn classify_stream_tier(
    explicit_tag: Option<&str>,
    is_mesh3d: bool,
    is_transparent: bool,
    name: &str,
    mesh_path: &str,
    material_name: &str,
    world_diag: f32,
) -> StreamTier {
    if let Some(raw) = explicit_tag {
        match raw.trim().to_ascii_lowercase().as_str() {
            "landmark" => return StreamTier::Landmark,
            "architecture" | "arch" => return StreamTier::Architecture,
            "prop" => return StreamTier::Prop,
            "small" => return StreamTier::Small,
            "foliage" | "foliage_near" => {
                return if is_transparent || world_diag < 3.0 {
                    StreamTier::FoliageNear
                } else {
                    StreamTier::FoliageFar
                };
            }
            "foliage_far" => return StreamTier::FoliageFar,
            _ => {}
        }
    }

    let is_fol_mat = has_foliage_material_keyword(material_name);
    let is_canopy_arch = !is_fol_mat && is_architectural_canopy(name, material_name);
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
            StreamTier::FoliageNear
        } else {
            StreamTier::FoliageFar
        };
    }

    if world_diag >= 10.0 {
        StreamTier::Landmark
    } else if world_diag >= 4.0
        || (world_diag >= 1.2 && is_canopy_arch && !has_clutter_keyword(name))
    {
        StreamTier::Architecture
    } else if world_diag >= 1.5 {
        StreamTier::Prop
    } else {
        StreamTier::Small
    }
}

/// 远景建筑（> far_material_distance）省贴图材质模式
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FarMaterialMode {
    /// 仅保留 BaseColor 与 Emissive 贴图，跳过 Normal / ORM / Occlusion（省 ~67% 贴图显存）
    #[default]
    AlbedoOnly,
    /// 不加载任何贴图，仅使用材质基础色调与粗糙度（最省内存）
    ColorOnly,
    /// 禁用远景简版替换，远近一律使用完整 PBR 贴图
    Full,
}

impl FarMaterialMode {
    pub fn from_cli_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "color-only" | "color" => FarMaterialMode::ColorOnly,
            "full" | "off" | "none" => FarMaterialMode::Full,
            _ => FarMaterialMode::AlbedoOnly,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            FarMaterialMode::AlbedoOnly => "albedo-only",
            FarMaterialMode::ColorOnly => "color-only",
            FarMaterialMode::Full => "full",
        }
    }
}

/// 流送调度配置
#[derive(Resource, Clone)]
pub struct StreamingConfig {
    /// 是否启用按距离动态加载与显存回收（开启 --no-streaming 时设为 false，全部常驻）
    pub enabled: bool,
    /// 进入该距离（米）时开始异步加载区块（未分级或自定义兜底）
    pub load_distance: f32,
    /// 离开超过该距离（米）并持续超过滞后时间后卸载区块并释放句柄
    pub unload_distance: f32,
    /// `Mesh3d_LOD` 植被/半透明独立开始加载距离上限（米；`<= 0` 时不额外收紧）
    pub mesh3d_load_distance: f32,
    /// `Mesh3d_LOD` 植被/半透明独立卸载距离（米；`<= 0` 时沿用层级计算）
    pub mesh3d_unload_distance: f32,
    /// 地标级（>= 10m）建筑加载/卸载距离（米；`<= 0` 表示全图永久常驻）
    pub landmark_load_distance: f32,
    pub landmark_unload_distance: f32,
    /// 主建筑（4~10m）加载/卸载距离（米）
    pub arch_load_distance: f32,
    pub arch_unload_distance: f32,
    /// 中型道具（1.5~4m）加载/卸载距离（米）
    pub prop_load_distance: f32,
    pub prop_unload_distance: f32,
    /// 近景小件（< 1.5m）加载/卸载距离（米）
    pub small_load_distance: f32,
    pub small_unload_distance: f32,
    /// 矮草/灌木/半透明件激进加载与硬消失距离（米）
    pub foliage_near_distance: f32,
    /// 高大乔木/大型藤蔓加载与硬消失距离（米）
    pub foliage_far_distance: f32,
    /// 常驻 `Mesh3d` 实例总数上限（超限时优先卸载最远植被，0 表示不限制）
    pub max_mesh3d_resident: usize,
    /// 常驻 `Mesh3d` 植被估算三角面总上限（超限时优先卸载最远非超近景 `Mesh3d` 区块，0 表示不限制）
    pub max_mesh3d_tris: usize,
    /// 远景建筑切换省贴图材质的距离阈值（米，走近 <= 该值自动切回完整 PBR）
    pub far_material_distance: f32,
    /// 超远距建筑（> color_material_distance）进一步退化为零贴图 ColorOnly 材质（米）
    pub color_material_distance: f32,
    /// 远景建筑省贴图模式
    pub far_material_mode: FarMaterialMode,
    /// 卸载滞后防抖时间（秒），防止相机在边界来回移动导致频繁加载/卸载
    pub unload_delay_secs: f32,
    /// 区块加载时每帧最多生成的 Meshlet 实体数量（0 表示不限制；分帧生成可避免 GPU PersistentBuffer 暴涨触发 TDR）
    pub max_spawns_per_frame: usize,
    /// 区块加载时每帧最多发起加载/展开的 Mesh3d_LOD 项数量（0 表示不限制，默认 32 以平滑大面积植被加载）
    pub max_mesh3d_spawns_per_frame: usize,
    /// 常驻 Meshlet 资产磁盘总字节上限（0 表示不限制；防止超大型场景突破 DX12 2GiB 单缓冲上限）
    pub meshlet_budget_bytes: u64,
    /// `Base + Detail` 硬性总盘字节上限（通常按 `--gpu-reserve-mb` 的 90% 推导，0 表示不联动限制）
    pub total_meshlet_budget_bytes: u64,
    /// 双层流送 Layer 1 高精细节升格距离（米，含前向速度预测）
    pub detail_distance: f32,
    /// 双层流送 Layer 1 回落 Layer 0 代理的距离（米）
    pub detail_unload_distance: f32,
    /// 双层流送 Layer 1 高精资产常驻预算（字节；0 表示不限制）
    pub detail_budget_bytes: u64,
    /// 每帧最多发起的 Layer 1 异步升格数量
    pub max_detail_upgrades_per_frame: usize,
    /// 是否启用 4s 细节收敛 SLA（停下 >=0.25s 时突刺 12..=24/帧升级并加速淘汰身后细节）；
    /// 关闭后取消 4s 突刺/计时上限，按 `max_detail_upgrades_per_frame` 匀速持续加载（游戏内 `[U]` 切换）
    pub detail_sla_burst: bool,
    /// 运行期非透明 `Mesh3d` LOD 切换距离缩放因子（0.2..=2.0）
    pub mesh3d_lod_scale: f32,
    /// 是否保留 VLM 已覆盖静态 Meshlet 的低清实时太阳阴影投射（默认关闭以防室内门洞漏光与锯齿阴影）
    pub static_rt_shadows: bool,
}

impl StreamingConfig {
    /// 返回指定流送层级的 `(load_distance, unload_distance)` 滞后区间
    pub fn tier_distances(&self, tier: StreamTier, custom_load: Option<f32>) -> (f32, f32) {
        if let Some(d) = custom_load
            && d > 0.0
        {
            return (d, d + (d * 0.25).clamp(6.0, 20.0));
        }
        match tier {
            StreamTier::Landmark => {
                if self.landmark_load_distance <= 0.0 {
                    (f32::INFINITY, f32::INFINITY)
                } else {
                    (
                        self.landmark_load_distance,
                        self.landmark_unload_distance
                            .max(self.landmark_load_distance + 15.0),
                    )
                }
            }
            StreamTier::Architecture => (
                self.arch_load_distance,
                self.arch_unload_distance.max(self.arch_load_distance + 12.0),
            ),
            StreamTier::Prop => (
                self.prop_load_distance,
                self.prop_unload_distance.max(self.prop_load_distance + 8.0),
            ),
            StreamTier::Small => (
                self.small_load_distance,
                self.small_unload_distance.max(self.small_load_distance + 6.0),
            ),
            StreamTier::FoliageNear => {
                let d = if self.mesh3d_load_distance > 0.0 {
                    self.foliage_near_distance.min(self.mesh3d_load_distance)
                } else {
                    self.foliage_near_distance
                };
                let un = if self.mesh3d_unload_distance > 0.0 {
                    self.mesh3d_unload_distance.max(d + 8.0).min(d + 14.0)
                } else {
                    d + 10.0
                };
                (d, un)
            }
            StreamTier::FoliageFar => {
                let d = if self.mesh3d_load_distance > 0.0 {
                    self.foliage_far_distance.min(self.mesh3d_load_distance)
                } else {
                    self.foliage_far_distance
                };
                let un = if self.mesh3d_unload_distance > 0.0 {
                    self.mesh3d_unload_distance.max(d + 8.0).min(d + 12.0)
                } else {
                    d + 10.0
                };
                (d, un)
            }
        }
    }
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            load_distance: 45.0,
            unload_distance: 65.0,
            mesh3d_load_distance: 0.0,
            mesh3d_unload_distance: 0.0,
            landmark_load_distance: 180.0,
            landmark_unload_distance: 220.0,
            arch_load_distance: 90.0,
            arch_unload_distance: 115.0,
            prop_load_distance: 38.0,
            prop_unload_distance: 50.0,
            small_load_distance: 20.0,
            small_unload_distance: 28.0,
            foliage_near_distance: 18.0,
            foliage_far_distance: 28.0,
            max_mesh3d_resident: 2500,
            max_mesh3d_tris: 0,
            far_material_distance: 45.0,
            color_material_distance: 75.0,
            far_material_mode: FarMaterialMode::AlbedoOnly,
            unload_delay_secs: 5.0,
            max_spawns_per_frame: 8,
            max_mesh3d_spawns_per_frame: 32,
            meshlet_budget_bytes: 1200 * 1024 * 1024,
            total_meshlet_budget_bytes: 0,
            detail_distance: 18.0,
            detail_unload_distance: 28.0,
            detail_budget_bytes: 450 * 1024 * 1024,
            max_detail_upgrades_per_frame: 2,
            detail_sla_burst: true,
            mesh3d_lod_scale: 1.0,
            static_rt_shadows: false,
        }
    }
}

/// 近 60 秒 Mesh3d 植被流送事件滚动遥测（供 HUD 验收是否发生高频卸载/重载抖动）
#[derive(Default, Clone, Debug)]
pub struct Mesh3dStreamTelemetry {
    loads: VecDeque<f64>,
    unloads: VecDeque<f64>,
    evicts: VecDeque<f64>,
    downgrades: VecDeque<f64>,
}

impl Mesh3dStreamTelemetry {
    fn push(q: &mut VecDeque<f64>, now: f64) {
        q.push_back(now);
        while q.front().is_some_and(|&t| now - t > 60.0) {
            q.pop_front();
        }
    }

    pub fn record_load(&mut self, now: f64) {
        Self::push(&mut self.loads, now);
    }

    pub fn record_unload(&mut self, now: f64) {
        Self::push(&mut self.unloads, now);
    }

    pub fn record_evict(&mut self, now: f64) {
        Self::push(&mut self.evicts, now);
    }

    pub fn record_downgrade(&mut self, now: f64) {
        Self::push(&mut self.downgrades, now);
    }

    pub fn prune(&mut self, now: f64) {
        for q in [
            &mut self.loads,
            &mut self.unloads,
            &mut self.evicts,
            &mut self.downgrades,
        ] {
            while q.front().is_some_and(|&t| now - t > 60.0) {
                q.pop_front();
            }
        }
    }

    pub fn counts(&self, now: f64) -> (usize, usize, usize, usize) {
        let count_recent =
            |q: &VecDeque<f64>| q.iter().filter(|&&t| now - t <= 60.0).count();
        (
            count_recent(&self.loads),
            count_recent(&self.unloads),
            count_recent(&self.evicts),
            count_recent(&self.downgrades),
        )
    }
}

/// 跨区块去重的 Meshlet 常驻预算追踪器（按唯一 `.meshlet_mesh` 文件大小计数）
#[derive(Resource, Default)]
pub struct MeshletBudgetTracker {
    pub resident_bytes: u64,
    pub budget_bytes: u64,
    pub resident_mesh3d_tris: usize,
    pub active_mesh3d_tris: usize,
    pub max_mesh3d_tris: usize,
    pub m3d_telemetry: Mesh3dStreamTelemetry,
    asset_refs: HashMap<String, (usize, u64)>,
}

/// 双层流送 Layer 1 近景高精细节预算追踪器
#[derive(Resource, Default)]
pub struct DetailBudgetTracker {
    pub resident_bytes: u64,
    pub budget_bytes: u64,
    pub budget_enabled: bool,
    pub active_detail_entities: usize,
    pub total_tier_entities: usize,
    asset_refs: HashMap<String, (usize, u64)>,
}

impl DetailBudgetTracker {
    fn retain_asset(&mut self, asset_path: &str, file_size_bytes: u64) {
        if let Some((cnt, _)) = self.asset_refs.get_mut(asset_path) {
            *cnt += 1;
        } else {
            self.asset_refs
                .insert(asset_path.to_string(), (1, file_size_bytes));
            self.resident_bytes = self.resident_bytes.saturating_add(file_size_bytes);
        }
    }

    fn release_asset(&mut self, asset_path: &str) {
        if let Some((cnt, sz)) = self.asset_refs.get_mut(asset_path) {
            if *cnt > 1 {
                *cnt -= 1;
            } else {
                let freed = *sz;
                self.asset_refs.remove(asset_path);
                self.resident_bytes = self.resident_bytes.saturating_sub(freed);
            }
        }
    }

    fn would_exceed(&self, asset_path: &str, file_size_bytes: u64) -> bool {
        if !self.budget_enabled || self.asset_refs.contains_key(asset_path) {
            return false;
        }
        self.resident_bytes.saturating_add(file_size_bytes) > self.budget_bytes
    }
}

/// 解耦计算 `Base` 与 `Detail` 的有效内存/磁盘上限，防止远处 `Base` 挤占近景 `Detail` 专属保护池。
fn compute_effective_meshlet_budgets(
    base_cfg_bytes: u64,
    detail_cfg_bytes: u64,
    total_cap_bytes: u64,
    base_resident_bytes: u64,
) -> (u64, u64, bool) {
    if total_cap_bytes == 0 {
        return (base_cfg_bytes, detail_cfg_bytes, detail_cfg_bytes > 0);
    }

    let detail_reserve = if detail_cfg_bytes > 0 {
        detail_cfg_bytes.min(total_cap_bytes * 45 / 100)
    } else {
        0
    };
    let max_base_allowed = total_cap_bytes.saturating_sub(detail_reserve);
    let effective_base_cap = if base_cfg_bytes > 0 {
        base_cfg_bytes.min(max_base_allowed)
    } else {
        max_base_allowed
    };

    let total_room = total_cap_bytes.saturating_sub(base_resident_bytes);
    let effective_detail_cap = if detail_cfg_bytes > 0 {
        detail_cfg_bytes.min(total_room)
    } else {
        total_room
    };

    (effective_base_cap, effective_detail_cap, true)
}

/// 相机线速度与角速度跟踪状态（供前瞻预取与视角加速感知 AutoLOD 使用）
#[derive(Resource, Default)]
pub struct CameraMotionState {
    prev_pos: Option<Vec3>,
    prev_fwd: Option<Vec3>,
    pub velocity: Vec3,
    pub speed_mps: f32,
    pub angular_vel_dps: f32,
    pub stationary_secs: f32,
}

/// 室内外 Room / Portal 可视区定义：人在封闭室内时隐藏门洞视野之外的外部区块并释放其高精缓存
#[derive(Clone, Debug)]
pub struct OcclusionRoom {
    pub name: String,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub portals: Vec<(Vec3, Vec3)>,
}

#[derive(Resource, Clone)]
pub struct RoomOcclusionConfig {
    pub enabled: bool,
    pub rooms: Vec<OcclusionRoom>,
    pub active_room: Option<String>,
    pub occluded_chunk_count: usize,
}

impl Default for RoomOcclusionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            rooms: Vec::new(),
            active_room: None,
            occluded_chunk_count: 0,
        }
    }
}

/// 挂载在具备伴随代理的双层 Meshlet 实体上，用于零闪烁原子升格/降级替换
#[derive(Component)]
pub struct MeshletDetailTier {
    pub proxy_handle: Handle<MeshletMesh>,
    pub detail_path: String,
    pub detail_size_bytes: u64,
    pub detail_handle: Option<Handle<MeshletMesh>>,
    pub is_detail_active: bool,
    pub world_center: Vec3,
    pub world_aabb_min: Vec3,
    pub world_aabb_max: Vec3,
    pub importance_score: f32,
    pub tier: StreamTier,
    pub last_state_change: f32,
    pub chunk_entity: Entity,
    pub zone_occluded: bool,
}

impl MeshletBudgetTracker {
    fn retain_asset(&mut self, asset_path: &str, file_size_bytes: u64) {
        if let Some((cnt, _)) = self.asset_refs.get_mut(asset_path) {
            *cnt += 1;
        } else {
            self.asset_refs
                .insert(asset_path.to_string(), (1, file_size_bytes));
            self.resident_bytes = self.resident_bytes.saturating_add(file_size_bytes);
        }
    }

    fn release_asset(&mut self, asset_path: &str) {
        if let Some((cnt, sz)) = self.asset_refs.get_mut(asset_path) {
            if *cnt > 1 {
                *cnt -= 1;
            } else {
                let freed = *sz;
                self.asset_refs.remove(asset_path);
                self.resident_bytes = self.resident_bytes.saturating_sub(freed);
            }
        }
    }

    fn would_exceed(&self, asset_path: &str, file_size_bytes: u64) -> bool {
        if self.budget_bytes == 0 || self.asset_refs.contains_key(asset_path) {
            return false;
        }
        self.resident_bytes.saturating_add(file_size_bytes) > self.budget_bytes
    }
}

/// 区块内的 Meshlet 渲染项
pub struct ChunkMeshletItem {
    pub asset_path: String,
    pub proxy_asset_path: Option<String>,
    pub proxy_file_size_bytes: u64,
    pub material_id: u32,
    pub material: Option<Handle<StandardMaterial>>,
    pub transform: Transform,
    pub cast_shadows: bool,
    pub dynamic: bool,
    pub file_size_bytes: u64,
    pub world_center: Vec3,
    pub world_aabb_min: Vec3,
    pub world_aabb_max: Vec3,
    pub importance_score: f32,
}

/// 挂载在已展开的 Mesh3d LOD 实体上的三角面数量元数据（供 HUD 统计，不访问已提取到 RenderWorld 的 Mesh 缓冲）
#[derive(Component, Debug, Clone, Copy)]
pub struct Mesh3dLodTris(pub usize);

/// 已生成的单级 Mesh3d_LOD 实体记录（支持逐株降 LOD 与逐株驱逐）
#[derive(Clone)]
pub struct SpawnedMesh3dEntity {
    pub item_idx: u32,
    pub lod_idx: u8,
    pub tri_count: usize,
    pub entity: Entity,
    pub vis_range: VisibilityRange,
}

/// 区块内的标准 Mesh3d 多级 LOD 渲染项
pub struct ChunkMesh3dItem {
    pub name: String,
    pub asset_path: String,
    pub material_id: u32,
    pub material: Option<Handle<StandardMaterial>>,
    pub transform: Transform,
    pub lod_distances: Vec<f32>,
    /// 单体自定义最远剔除距离覆写（来自 Blender `bevy_cull_dist`）
    pub cull_dist: Option<f32>,
    /// 半透明件（`MESH3D_TRANS`）禁用 Dither Crossfade，使用硬切换/硬剔除
    pub is_transparent: bool,
    /// 是否向实时光阴影贴图投射阴影（植物/半透明默认关闭以提升集显帧率）
    pub cast_shadows: bool,
    pub lod_asset: Option<Handle<Mesh3dLodAsset>>,
    pub lods_spawned: bool,
    /// 单株预算淘汰时间冷却（秒），仅随时间衰减，不被位移清零
    pub evicted_cooldown: f32,
}

/// 挂载在每个区块实体上的流送状态组件
#[derive(Component)]
pub struct SceneChunk {
    pub chunk_name: String,
    pub tier: StreamTier,
    /// 可选来自 `bevy_cull_dist` 的自定义加载半径覆写
    pub custom_load_distance: Option<f32>,
    pub material_level: FarMaterialMode,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub meshlets: Vec<ChunkMeshletItem>,
    pub mesh3ds: Vec<ChunkMesh3dItem>,
    pub meshlet_handles: HashMap<String, Handle<MeshletMesh>>,
    pub mesh3d_handles: HashMap<String, Handle<Mesh3dLodAsset>>,
    pub active_material_ids: HashSet<u32>,
    pub acquired_materials: HashMap<u32, Handle<StandardMaterial>>,
    pub mesh3d_active_material_ids: HashSet<u32>,
    pub mesh3d_acquired_materials: HashMap<u32, Handle<StandardMaterial>>,
    pub spawned_entities: Vec<Entity>,
    pub spawned_entity_mats: Vec<(Entity, u32)>,
    pub spawned_mesh3d_entities: Vec<SpawnedMesh3dEntity>,
    pub loaded: bool,
    pub mesh3d_loaded: bool,
    /// 分帧生成 Meshlet 实体的当前游标
    pub pending_meshlet_cursor: usize,
    /// 分帧发起 Mesh3d_LOD 资产异步加载的当前游标
    pub pending_mesh3d_load_cursor: usize,
    pub out_of_range_timer: f32,
    pub mesh3d_out_of_range_timer: f32,
    pub budget_evict_cooldown: f32,
    pub evicted_cam_pos: Option<Vec3>,
    pub consecutive_budget_evicts: u8,
    pub mesh3d_evict_cooldown: f32,
    pub consecutive_mesh3d_evicts: u8,
    pub mesh3d_stable_secs: f32,
    pub estimated_mesh3d_tris: usize,
    pub visibility_occluded: bool,
    pub hlod_cluster: Option<Entity>,
    pub hlod_switch_distance: Option<f32>,
    pub hlod_hidden: bool,
    pub hlod_preload_requested: bool,
}

#[derive(Resource, Debug, Clone)]
pub struct HlodConfig {
    pub enabled: bool,
    pub distance_scale: f32,
}

impl Default for HlodConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            distance_scale: 1.0,
        }
    }
}

#[derive(Resource, Default, Debug, Clone)]
pub struct HlodStatus {
    pub total_clusters: usize,
    pub active_hlod_clusters: usize,
    pub active_hlod_tris: usize,
    pub total_hlod_parts_loaded: usize,
    pub total_hlod_parts: usize,
}

#[derive(Resource, Default, Debug, Clone)]
pub struct StreamProgressStatus {
    pub area_label: String,
    pub base_ready_chunks: usize,
    pub base_total_chunks: usize,
    pub base_spawned_meshlets: usize,
    pub base_total_meshlets: usize,
    pub base_blocked_chunks: usize,
    pub m3d_blocked: bool,
    pub missing_hlod_chunks: Vec<String>,
    pub detail_near_active: usize,
    pub detail_near_eligible: usize,
    pub debug_diag_log: bool,
    pub last_diag_log_secs: f64,
}

#[derive(Component)]
pub struct HlodMeshTag;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HlodState {
    ShowingHlod,
    PreloadingChildren,
    ShowingChildren,
    HiddenByRoom,
}

pub struct HlodPartRuntime {
    pub mesh_handle: Handle<Mesh3dLodAsset>,
    pub material_id: u32,
    pub base_translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub spawned_entity: Option<Entity>,
    pub tri_count: usize,
}

#[derive(Component)]
pub struct HlodCluster {
    pub id: String,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub switch_distance: f32,
    pub state: HlodState,
    pub parts: Vec<HlodPartRuntime>,
    pub child_chunks: Vec<Entity>,
}

pub struct StreamingPlugin;

impl Plugin for StreamingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<StreamingConfig>()
            .init_resource::<HlodConfig>()
            .init_resource::<HlodStatus>()
            .init_resource::<StreamProgressStatus>()
            .init_resource::<RoomOcclusionConfig>()
            .init_resource::<MeshletBudgetTracker>()
            .init_resource::<DetailBudgetTracker>()
            .init_resource::<CameraMotionState>()
            .add_systems(
                Update,
                (
                    update_hlod_clusters,
                    update_chunk_streaming,
                    update_camera_motion_and_detail_streaming,
                    spawn_ready_mesh3d_lods,
                    spawn_ready_hlod_meshes,
                )
                    .chain(),
            );
    }
}

/// 按集群建筑高度错峰调整 HLOD 切换距离，打散进中庭时所有集群同距离扎堆载入：
/// - 高大主立面/穹顶 (`height >= 16m`) 提前至 `1.35x` 远景静默切为 Meshlet Proxy；
/// - 中等廊柱 (`8m..16m`) `1.12x`；
/// - 扁平地面/花坛 (`< 8m`) `0.85x`。
#[inline]
pub fn hlod_cluster_height_scale(aabb_min: Vec3, aabb_max: Vec3) -> f32 {
    let height = (aabb_max.y - aabb_min.y).max(0.0);
    if height >= 16.0 {
        1.35
    } else if height >= 8.0 {
        1.12
    } else {
        0.85
    }
}

/// 按相机前向夹角与 360° 18m 近身保护环计算 HLOD 集群的有效切换与预取半径：
/// - `dist <= 18m` 全向 360° 保持完整 `switch_dist`，转身扫视绝不把身边柱廊踢回 HLOD；
/// - 仅 `dist > 18m` 的侧/后方温和收敛至最低 `70%`，缓慢释放远景 Base 池。
pub fn compute_hlod_view_distances(
    dist: f32,
    base_switch_dist: f32,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
    streaming_enabled: bool,
) -> (f32, f32) {
    let sw = base_switch_dist.max(4.0);
    let lead = (sw * 0.35).clamp(6.0, 10.0);
    if !streaming_enabled || dist <= 18.0 {
        return (sw, sw + lead);
    }
    let center = (aabb_min + aabb_max) * 0.5;
    let dir = (center - cam_pos).normalize_or_zero();
    let dot = cam_fwd.dot(dir);
    if dot >= 0.05 {
        return (sw, sw + lead);
    }
    let dist_t = ((dist - 18.0) / 10.0).clamp(0.0, 1.0);
    let behind_t = ((0.05 - dot) / 1.05).clamp(0.0, 1.0);
    let shrink = 0.30 * behind_t * dist_t;
    let eff_sw = (sw * (1.0 - shrink)).max(18.0f32.min(sw));
    let eff_preload = eff_sw + (lead - (lead - 4.0).max(0.0) * behind_t * dist_t);
    (eff_sw, eff_preload)
}

/// 纯函数：HLOD 远景代理与精细子块之间的滞后 + 原子切换状态机（含贴脸防死锁机制）
#[allow(clippy::too_many_arguments)]
pub fn evaluate_hlod_transition(
    current: HlodState,
    dist_to_aabb: f32,
    switch_dist: f32,
    all_children_ready: bool,
    near_override_ready: bool,
    all_children_unloaded: bool,
    any_child_evicted_or_unloaded: bool,
    room_occluded: bool,
) -> HlodState {
    if room_occluded {
        return HlodState::HiddenByRoom;
    }
    let sw = switch_dist.max(4.0);
    let preload_dist = sw + 10.0;
    let fallback_dist = sw + 6.0;
    let can_switch_children = (dist_to_aabb <= sw && all_children_ready) || near_override_ready;
    match current {
        HlodState::ShowingHlod | HlodState::HiddenByRoom => {
            if can_switch_children {
                HlodState::ShowingChildren
            } else if dist_to_aabb <= preload_dist {
                HlodState::PreloadingChildren
            } else {
                HlodState::ShowingHlod
            }
        }
        HlodState::PreloadingChildren => {
            if can_switch_children {
                HlodState::ShowingChildren
            } else if dist_to_aabb > preload_dist + 6.0 {
                HlodState::ShowingHlod
            } else {
                HlodState::PreloadingChildren
            }
        }
        HlodState::ShowingChildren => {
            if dist_to_aabb >= fallback_dist
                || all_children_unloaded
                || (!near_override_ready && any_child_evicted_or_unloaded)
            {
                HlodState::ShowingHlod
            } else {
                HlodState::ShowingChildren
            }
        }
    }
}

/// 为未切出的 HLOD 集群按视锥加权距离排序并限流并发预取槽位：
/// - `dist <= 8.0m` 的贴脸集群无条件放行；
/// - 其余候选最多放行 `max_concurrent`（默认 2）个最近集群，集中 Base 预算逐个 100% 凑齐，杜绝多集群各载一半互相死锁。
pub fn select_hlod_preload_batch<T: Copy>(
    candidates: &[(T, f32, f32)],
    max_concurrent: usize,
) -> Vec<T> {
    let mut sorted = candidates.to_vec();
    sorted.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.1.total_cmp(&b.1)));
    let mut out = Vec::new();
    let mut non_closeup_used = 0usize;
    for (id, dist, _view_dist) in sorted {
        if dist <= 8.0 {
            out.push(id);
        } else if non_closeup_used < max_concurrent {
            out.push(id);
            non_closeup_used += 1;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn update_hlod_clusters(
    mut commands: Commands,
    camera_query: Query<&GlobalTransform, With<Camera3d>>,
    hlod_config: Res<HlodConfig>,
    streaming_config: Res<StreamingConfig>,
    mut hlod_status: ResMut<HlodStatus>,
    mut progress: ResMut<StreamProgressStatus>,
    room_occlusion: Res<RoomOcclusionConfig>,
    budget: Res<MeshletBudgetTracker>,
    motion: Res<CameraMotionState>,
    asset_server: Res<AssetServer>,
    meshlet_assets: Res<Assets<MeshletMesh>>,
    mut chunks: Query<&mut SceneChunk>,
    mut clusters: Query<(Entity, &mut HlodCluster)>,
) {
    let cam_pos = camera_query
        .iter()
        .next()
        .map(|t| t.translation())
        .unwrap_or(Vec3::ZERO);
    let cam_fwd = camera_query
        .iter()
        .next()
        .map(|t| t.forward().as_vec3())
        .unwrap_or(Vec3::NEG_Z);

    let active_room = if room_occlusion.enabled && streaming_config.enabled {
        room_occlusion
            .rooms
            .iter()
            .find(|r| {
                cam_pos.x >= r.bounds_min.x
                    && cam_pos.x <= r.bounds_max.x
                    && cam_pos.y >= r.bounds_min.y
                    && cam_pos.y <= r.bounds_max.y
                    && cam_pos.z >= r.bounds_min.z
                    && cam_pos.z <= r.bounds_max.z
            })
            .cloned()
    } else {
        None
    };

    let is_aabb_occluded = |aabb_min: Vec3, aabb_max: Vec3| -> bool {
        if let Some(ref room) = active_room {
            evaluate_room_occlusion(cam_pos, cam_fwd, room, aabb_min, aabb_max)
        } else if room_occlusion.enabled && streaming_config.enabled {
            room_occlusion.rooms.iter().any(|room| {
                evaluate_outdoor_room_occlusion(cam_pos, cam_fwd, room, aabb_min, aabb_max)
            })
        } else {
            false
        }
    };

    let dist_scale = hlod_config.distance_scale.clamp(0.3, 3.0);
    let mut total_clusters = 0usize;
    let mut active_clusters = 0usize;
    let mut active_tris = 0usize;
    let mut parts_loaded = 0usize;
    let mut parts_total = 0usize;

    // 阶段 1：统计所有未切出且进入预取半径（含速度前瞻）的集群，限流并发预取槽位
    let lookahead_pos = cam_pos + motion.velocity.clamp_length_max(12.0) * 2.0;
    let mut preload_candidates: Vec<(Entity, f32, f32)> = Vec::new();
    if hlod_config.enabled {
        for (cluster_ent, cluster) in clusters.iter() {
            let room_occluded = is_aabb_occluded(cluster.aabb_min, cluster.aabb_max);
            if room_occluded || cluster.state == HlodState::ShowingChildren {
                continue;
            }
            let dist = if streaming_config.enabled {
                distance_to_aabb_planar(cam_pos, cluster.aabb_min, cluster.aabb_max, 0.30)
            } else {
                0.0
            };
            let preload_dist_ref = if streaming_config.enabled {
                dist.min(distance_to_aabb_planar(
                    lookahead_pos,
                    cluster.aabb_min,
                    cluster.aabb_max,
                    0.30,
                ))
            } else {
                0.0
            };
            let height_scale = hlod_cluster_height_scale(cluster.aabb_min, cluster.aabb_max);
            let eff_switch_dist = (cluster.switch_distance * dist_scale * height_scale).max(4.0);
            let (_, view_preload_dist) = compute_hlod_view_distances(
                dist,
                eff_switch_dist,
                cam_pos,
                cam_fwd,
                cluster.aabb_min,
                cluster.aabb_max,
                streaming_config.enabled,
            );
            if preload_dist_ref <= view_preload_dist || !streaming_config.enabled {
                let view_dist = chunk_view_distance(
                    preload_dist_ref,
                    cam_pos,
                    cam_fwd,
                    cluster.aabb_min,
                    cluster.aabb_max,
                    streaming_config.enabled,
                    20.0,
                );
                let height = (cluster.aabb_max.y - cluster.aabb_min.y).max(0.0);
                let hero_bias = if height >= 12.0 {
                    -10.0
                } else if height >= 6.0 {
                    -4.0
                } else {
                    0.0
                };
                preload_candidates.push((cluster_ent, preload_dist_ref, view_dist + hero_bias));
            }
        }
    }
    let has_budget_headroom = budget.budget_bytes == 0
        || budget.resident_bytes.saturating_mul(100) < budget.budget_bytes.saturating_mul(88);
    let max_concurrent_preloads = if has_budget_headroom { 3 } else { 2 };
    let granted_preloads: HashSet<Entity> =
        select_hlod_preload_batch(&preload_candidates, max_concurrent_preloads)
            .into_iter()
            .collect();

    // 阶段 2：基于获批预取槽位同步子块预取标记、状态迁移与原子可见性切换
    let mut best_progress: Option<(f32, String, usize, usize, Vec<String>)> = None;
    for (cluster_ent, mut cluster) in &mut clusters {
        total_clusters += 1;
        parts_total += cluster.parts.len();
        parts_loaded += cluster
            .parts
            .iter()
            .filter(|p| p.spawned_entity.is_some())
            .count();

        if !hlod_config.enabled {
            for p in &cluster.parts {
                if let Some(ent) = p.spawned_entity {
                    commands.entity(ent).insert(Visibility::Hidden);
                }
            }
            for &ch_ent in &cluster.child_chunks {
                if let Ok(mut ch) = chunks.get_mut(ch_ent) {
                    ch.hlod_preload_requested = false;
                    if ch.hlod_hidden {
                        ch.hlod_hidden = false;
                        let vis = if ch.visibility_occluded {
                            Visibility::Hidden
                        } else {
                            Visibility::Inherited
                        };
                        for &e in ch
                            .spawned_entities
                            .iter()
                            .chain(ch.spawned_mesh3d_entities.iter().map(|s| &s.entity))
                        {
                            commands.entity(e).insert(vis);
                        }
                    }
                }
            }
            continue;
        }

        let room_occluded = is_aabb_occluded(cluster.aabb_min, cluster.aabb_max);
        let dist = if streaming_config.enabled {
            distance_to_aabb_planar(cam_pos, cluster.aabb_min, cluster.aabb_max, 0.30)
        } else {
            0.0
        };
        let height_scale = hlod_cluster_height_scale(cluster.aabb_min, cluster.aabb_max);
        let eff_switch_dist = (cluster.switch_distance * dist_scale * height_scale).max(4.0);
        let (view_switch_dist, _view_preload_dist) = compute_hlod_view_distances(
            dist,
            eff_switch_dist,
            cam_pos,
            cam_fwd,
            cluster.aabb_min,
            cluster.aabb_max,
            streaming_config.enabled,
        );
        let keep_active = cluster.state == HlodState::ShowingChildren
            && !room_occluded
            && (dist < view_switch_dist + 6.0 || !streaming_config.enabled);
        let preload_requested = keep_active || granted_preloads.contains(&cluster_ent);

        let mut total_count = 0usize;
        let mut raw_core_total = 0usize;
        let mut core_total = 0usize;
        let mut core_ready = 0usize;
        let mut core_loaded = 0usize;
        let mut landmark_total = 0usize;
        let mut landmark_ready = 0usize;
        let mut total_ready = 0usize;
        let mut total_loaded = 0usize;
        let mut missing_core: Vec<String> = Vec::new();
        let mut missing_any: Vec<String> = Vec::new();
        for &ch_ent in &cluster.child_chunks {
            let Ok(mut ch) = chunks.get_mut(ch_ent) else {
                continue;
            };
            let is_landmark = ch.tier == StreamTier::Landmark;
            let is_core = matches!(ch.tier, StreamTier::Landmark | StreamTier::Architecture);
            if is_core {
                raw_core_total += 1;
            }
            let child_occluded = room_occluded || is_aabb_occluded(ch.aabb_min, ch.aabb_max);
            if child_occluded {
                ch.hlod_preload_requested = false;
                continue;
            }
            ch.hlod_preload_requested = preload_requested;
            total_count += 1;
            if is_landmark {
                landmark_total += 1;
            }
            if is_core {
                core_total += 1;
            }
            if ch.loaded {
                total_loaded += 1;
                if is_core {
                    core_loaded += 1;
                }
            }
            let uploaded = if ch.loaded && ch.pending_meshlet_cursor >= ch.meshlets.len() {
                ch.meshlets.iter().all(|m| {
                    let active_path = m.proxy_asset_path.as_ref().unwrap_or(&m.asset_path);
                    ch.meshlet_handles.get(active_path).is_some_and(|h| {
                        asset_server.is_loaded_with_dependencies(h.id())
                            && !meshlet_assets.contains(h.id())
                    })
                })
            } else {
                false
            };
            if uploaded {
                total_ready += 1;
                if is_landmark {
                    landmark_ready += 1;
                }
                if is_core {
                    core_ready += 1;
                }
            } else {
                if is_core && missing_core.len() < 4 {
                    missing_core.push(ch.chunk_name.clone());
                }
                if missing_any.len() < 4 {
                    missing_any.push(ch.chunk_name.clone());
                }
            }
        }
        let (prog_ready, prog_total, prog_missing) = if core_total > 0 {
            (core_ready, core_total, missing_core)
        } else if raw_core_total > 0 {
            (0, 0, Vec::new())
        } else {
            (total_ready, total_count, missing_any)
        };
        if !room_occluded
            && prog_total > 0
            && ((preload_requested && dist <= view_switch_dist + 20.0) || dist <= 12.0)
        {
            let score = if prog_ready < prog_total {
                dist
            } else {
                dist + 100.0
            };
            if best_progress
                .as_ref()
                .is_none_or(|(best_s, ..)| score < *best_s)
            {
                best_progress = Some((
                    score,
                    cluster.id.clone(),
                    prog_ready,
                    prog_total,
                    prog_missing,
                ));
            }
        }
        let (all_ready, all_unloaded, any_unloaded, near_override_ready) = if core_total > 0 {
            (
                core_ready == core_total,
                core_loaded == 0,
                core_loaded < core_total,
                core_total >= 4
                    && dist <= 5.0
                    && landmark_ready == landmark_total
                    && core_ready > 0
                    && core_ready + 1 >= core_total,
            )
        } else if raw_core_total > 0 {
            (false, true, true, false)
        } else {
            (
                total_count > 0 && total_ready == total_count,
                total_count == 0 || total_loaded == 0,
                total_count == 0 || total_loaded < total_count,
                total_count >= 6
                    && dist <= 5.0
                    && total_ready > 0
                    && total_ready + 1 >= total_count,
            )
        };

        let mut new_state = evaluate_hlod_transition(
            cluster.state,
            dist,
            view_switch_dist,
            all_ready,
            near_override_ready,
            all_unloaded,
            any_unloaded,
            room_occluded,
        );
        if !preload_requested && new_state == HlodState::PreloadingChildren {
            new_state = HlodState::ShowingHlod;
        }
        if new_state != cluster.state {
            cluster.state = new_state;
        }

        let (hlod_vis, children_hlod_hidden) = match cluster.state {
            HlodState::ShowingHlod | HlodState::PreloadingChildren => (Visibility::Inherited, true),
            HlodState::ShowingChildren => (Visibility::Hidden, false),
            HlodState::HiddenByRoom => (Visibility::Hidden, true),
        };

        if hlod_vis == Visibility::Inherited {
            active_clusters += 1;
            active_tris += cluster.parts.iter().map(|p| p.tri_count).sum::<usize>();
        }

        for p in &cluster.parts {
            if let Some(ent) = p.spawned_entity {
                commands.entity(ent).insert(hlod_vis);
            }
        }

        for &ch_ent in &cluster.child_chunks {
            if let Ok(mut ch) = chunks.get_mut(ch_ent)
                && ch.hlod_hidden != children_hlod_hidden
            {
                ch.hlod_hidden = children_hlod_hidden;
                let vis = if ch.visibility_occluded || ch.hlod_hidden {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                };
                for &e in ch
                    .spawned_entities
                    .iter()
                    .chain(ch.spawned_mesh3d_entities.iter().map(|s| &s.entity))
                {
                    commands.entity(e).insert(vis);
                }
            }
        }
    }

    hlod_status.total_clusters = total_clusters;
    hlod_status.active_hlod_clusters = active_clusters;
    hlod_status.active_hlod_tris = active_tris;
    hlod_status.total_hlod_parts_loaded = parts_loaded;
    hlod_status.total_hlod_parts = parts_total;
    if let Some((_, label, ready, total, missing)) = best_progress {
        progress.area_label = label;
        progress.base_ready_chunks = ready;
        progress.base_total_chunks = total;
        progress.missing_hlod_chunks = missing;
    } else {
        progress.area_label.clear();
        progress.base_ready_chunks = 0;
        progress.base_total_chunks = 0;
        progress.missing_hlod_chunks.clear();
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_ready_hlod_meshes(
    mut commands: Commands,
    hlod_config: Res<HlodConfig>,
    vlm_status: Res<VlmStatus>,
    asset_server: Res<AssetServer>,
    lod_assets: Res<Assets<Mesh3dLodAsset>>,
    mut material_pool: ResMut<ChunkMaterialPool>,
    mut standard_materials: ResMut<Assets<StandardMaterial>>,
    mut pending_mips: ResMut<PendingSceneMipmaps>,
    mut clusters: Query<&mut HlodCluster>,
) {
    if !hlod_config.enabled || vlm_status.uploading {
        return;
    }
    let mut spawns_remaining = 8usize;
    for mut cluster in &mut clusters {
        if spawns_remaining == 0 {
            break;
        }
        let cluster_id = cluster.id.clone();
        let initial_vis = match cluster.state {
            HlodState::ShowingHlod | HlodState::PreloadingChildren => Visibility::Inherited,
            HlodState::ShowingChildren | HlodState::HiddenByRoom => Visibility::Hidden,
        };
        for (p_idx, part) in cluster.parts.iter_mut().enumerate() {
            if spawns_remaining == 0 {
                break;
            }
            if part.spawned_entity.is_some() {
                continue;
            }
            let Some(asset) = lod_assets.get(&part.mesh_handle) else {
                continue;
            };
            let Some(lod0_mesh) = asset.lod_meshes.first() else {
                continue;
            };
            let mat_handle = material_pool.acquire_hlod(
                part.material_id,
                &asset_server,
                &mut standard_materials,
                &mut pending_mips,
            );
            let mut tf = Transform {
                translation: part.base_translation,
                rotation: part.rotation,
                scale: part.scale,
            };
            if asset.pivot_offset.length_squared() > 1e-6 {
                tf.translation += tf.rotation * (tf.scale * asset.pivot_offset);
            }
            let tri_count = asset.lod_tri_counts.first().copied().unwrap_or(0);
            let ent = commands
                .spawn((
                    Name::new(format!("HLOD:{}_p{}", cluster_id, p_idx)),
                    HlodMeshTag,
                    Mesh3d(lod0_mesh.clone()),
                    Mesh3dLodTris(tri_count),
                    MeshMaterial3d(mat_handle),
                    tf,
                    initial_vis,
                    NotShadowCaster,
                ))
                .id();
            part.spawned_entity = Some(ent);
            part.tri_count = tri_count;
            spawns_remaining -= 1;
        }
    }
}

#[inline]
pub fn chunk_overlaps_room(room: &OcclusionRoom, chunk_min: Vec3, chunk_max: Vec3) -> bool {
    let rmin = room.bounds_min - Vec3::splat(4.5);
    let rmax = room.bounds_max + Vec3::splat(4.5);
    chunk_max.x >= rmin.x
        && chunk_min.x <= rmax.x
        && chunk_max.y >= rmin.y
        && chunk_min.y <= rmax.y
        && chunk_max.z >= rmin.z
        && chunk_min.z <= rmax.z
}

/// 判定人在封闭室内 `room` 时，位于 `(chunk_min, chunk_max)` 的区块是否被完全遮挡不可见
pub fn evaluate_room_occlusion(
    cam_pos: Vec3,
    cam_fwd: Vec3,
    room: &OcclusionRoom,
    chunk_min: Vec3,
    chunk_max: Vec3,
) -> bool {
    if chunk_overlaps_room(room, chunk_min, chunk_max) {
        return false;
    }

    let chunk_center = (chunk_min + chunk_max) * 0.5;
    let delta_chunk = chunk_center - cam_pos;
    let d_c = delta_chunk.length().max(0.5);
    let dir_to_chunk = delta_chunk.normalize_or_zero();
    let chunk_radius = ((chunk_max - chunk_min) * 0.5).max(Vec3::ZERO).length();

    for &(pmin, pmax) in &room.portals {
        let portal_center = (pmin + pmax) * 0.5;
        let portal_dist = distance_to_aabb_planar(cam_pos, pmin, pmax, 1.0);
        let delta_portal = portal_center - cam_pos;
        let dir_to_portal = delta_portal.normalize_or_zero();

        // 相机正贴在/穿过门洞内部时，按相机前向放行门外半球区块
        if portal_dist < 0.5 {
            if cam_fwd.dot(dir_to_chunk) > -0.10 {
                return false;
            }
            continue;
        }
        if portal_dist < 1.5
            && cam_fwd.dot(dir_to_portal) > -0.15
            && dir_to_chunk.dot(dir_to_portal) > 0.15
        {
            return false;
        }

        // 仍在室内时：必须面朝门洞，且“相机 -> 区块中心”射线在门洞平面附近穿行或贴近门洞包络
        if cam_fwd.dot(dir_to_portal) <= 0.15 {
            continue;
        }
        let t_portal = delta_portal.dot(dir_to_chunk);
        if t_portal <= 0.0 || d_c < t_portal * 0.6 {
            continue;
        }
        let p_ray = cam_pos + dir_to_chunk * t_portal;
        let ray_dist_to_portal = distance_to_aabb_planar(p_ray, pmin, pmax, 1.0);
        let projected_chunk_radius = (chunk_radius / d_c) * t_portal;
        if ray_dist_to_portal <= projected_chunk_radius + 1.5 {
            return false;
        }
    }
    true
}

#[inline]
fn ray_intersects_aabb(origin: Vec3, dir: Vec3, bmin: Vec3, bmax: Vec3) -> Option<(f32, f32)> {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let mn = bmin[axis];
        let mx = bmax[axis];
        if d.abs() < 1e-6 {
            if o < mn || o > mx {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (mn - o) * inv;
            let mut t1 = (mx - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some((tmin, tmax))
}

/// 相机在室外时，把封闭室内（如 `ThroneRoom`）作为反向遮挡体：
/// 1) 隐藏完全位于室内的内部区块与 HLOD（靠近门洞且朝门看时放行）；
/// 2) 隐藏 8 个包围盒角点全部被内缩建筑核心完全遮挡的后方区块/HLOD（顶部留 5m 余量防误杀高塔尖顶）。
pub fn evaluate_outdoor_room_occlusion(
    cam_pos: Vec3,
    cam_fwd: Vec3,
    room: &OcclusionRoom,
    target_min: Vec3,
    target_max: Vec3,
) -> bool {
    let cam_in_room = cam_pos.x >= room.bounds_min.x - 0.5
        && cam_pos.x <= room.bounds_max.x + 0.5
        && cam_pos.y >= room.bounds_min.y - 0.5
        && cam_pos.y <= room.bounds_max.y + 0.5
        && cam_pos.z >= room.bounds_min.z - 0.5
        && cam_pos.z <= room.bounds_max.z + 0.5;
    if cam_in_room {
        return false;
    }

    for &(pmin, pmax) in &room.portals {
        if distance_to_aabb_planar(cam_pos, pmin, pmax, 1.0) <= 10.0 {
            return false;
        }
    }

    // 情况 A：目标完全位于封闭室内核心区域内（如 ThroneRoom 内部大厅与后殿；
    // 顶部高度封顶在室内大厅净空，避免误将上方外部穹顶与屋顶 HLOD 当作室内隐藏）
    let inner_min = room.bounds_min + Vec3::new(3.5, 1.5, 3.5);
    let inner_ceiling_y = (room.bounds_min.y + 24.0).min(room.bounds_max.y - 12.0);
    let inner_max = Vec3::new(
        room.bounds_max.x - 3.5,
        inner_ceiling_y,
        room.bounds_max.z - 3.5,
    );
    if inner_min.cmplt(inner_max).all()
        && target_min.cmpge(inner_min).all()
        && target_max.cmple(inner_max).all()
    {
        let looking_into_nearby_portal = room.portals.iter().any(|&(pmin, pmax)| {
            let pd = distance_to_aabb_planar(cam_pos, pmin, pmax, 1.0);
            if pd > 16.0 {
                return false;
            }
            let p_dir = ((pmin + pmax) * 0.5 - cam_pos).normalize_or_zero();
            cam_fwd.dot(p_dir) > 0.15
        });
        if !looking_into_nearby_portal {
            return true;
        }
    }

    // 情况 B：目标 AABB 8 个角点均被内缩后的建筑不透明体完全挡住
    let occ_min = room.bounds_min + Vec3::new(2.5, 0.5, 2.5);
    let occ_max = room.bounds_max - Vec3::new(2.5, 5.0, 2.5);
    if occ_min.cmplt(occ_max).all() {
        let mut all_blocked = true;
        for sx in [target_min.x, target_max.x] {
            for sy in [target_min.y, target_max.y] {
                for sz in [target_min.z, target_max.z] {
                    let corner = Vec3::new(sx, sy, sz);
                    let delta = corner - cam_pos;
                    let dist_c = delta.length();
                    if dist_c <= 1.0 {
                        all_blocked = false;
                        break;
                    }
                    let dir = delta / dist_c;
                    let blocked = ray_intersects_aabb(cam_pos, dir, occ_min, occ_max)
                        .is_some_and(|(t_enter, t_exit)| t_enter > 0.0 && t_exit < dist_c - 0.5);
                    if !blocked {
                        all_blocked = false;
                        break;
                    }
                }
                if !all_blocked {
                    break;
                }
            }
            if !all_blocked {
                break;
            }
        }
        if all_blocked {
            return true;
        }
    }

    false
}

fn distance_to_aabb_planar(
    point: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
    y_weight: f32,
) -> f32 {
    let clamped = point.clamp(aabb_min, aabb_max);
    let delta = point - clamped;
    Vec3::new(delta.x, delta.y * y_weight, delta.z).length()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialFetchMode {
    Full,
    Far(FarMaterialMode),
}

#[allow(clippy::too_many_arguments)]
fn acquire_chunk_material(
    acquired: &mut HashMap<u32, Handle<StandardMaterial>>,
    active_ids: &mut HashSet<u32>,
    mat_id: u32,
    preset_material: Option<&Handle<StandardMaterial>>,
    fetch_mode: MaterialFetchMode,
    material_pool: &mut ChunkMaterialPool,
    asset_server: &AssetServer,
    standard_materials: &mut Assets<StandardMaterial>,
    pending_mips: &mut PendingSceneMipmaps,
) -> Handle<StandardMaterial> {
    if let Some(h) = preset_material {
        return h.clone();
    }
    if let Some(h) = acquired.get(&mat_id) {
        return h.clone();
    }
    let h = match fetch_mode {
        MaterialFetchMode::Full | MaterialFetchMode::Far(FarMaterialMode::Full) => {
            material_pool.acquire(mat_id, asset_server, standard_materials, pending_mips)
        }
        MaterialFetchMode::Far(far_mode) => material_pool.acquire_far(
            mat_id,
            far_mode,
            asset_server,
            standard_materials,
            pending_mips,
        ),
    };
    acquired.insert(mat_id, h.clone());
    active_ids.insert(mat_id);
    h
}

fn resolve_chunk_material_level(
    tier: StreamTier,
    dist: f32,
    config: &StreamingConfig,
    current: FarMaterialMode,
    is_initial_activate: bool,
) -> FarMaterialMode {
    if !config.enabled
        || !tier.supports_far_material()
        || config.far_material_mode == FarMaterialMode::Full
    {
        return FarMaterialMode::Full;
    }
    let far_d = config.far_material_distance;
    let col_d = config.color_material_distance.max(far_d + 15.0);

    if config.far_material_mode == FarMaterialMode::ColorOnly {
        if is_initial_activate {
            return if dist > far_d {
                FarMaterialMode::ColorOnly
            } else {
                FarMaterialMode::Full
            };
        }
        return match current {
            FarMaterialMode::Full => {
                if dist >= far_d + 10.0 {
                    FarMaterialMode::ColorOnly
                } else {
                    FarMaterialMode::Full
                }
            }
            _ => {
                if dist <= far_d {
                    FarMaterialMode::Full
                } else {
                    FarMaterialMode::ColorOnly
                }
            }
        };
    }

    if is_initial_activate {
        if dist > col_d {
            FarMaterialMode::ColorOnly
        } else if dist > far_d {
            FarMaterialMode::AlbedoOnly
        } else {
            FarMaterialMode::Full
        }
    } else {
        match current {
            FarMaterialMode::Full => {
                if dist >= col_d + 10.0 {
                    FarMaterialMode::ColorOnly
                } else if dist >= far_d + 10.0 {
                    FarMaterialMode::AlbedoOnly
                } else {
                    FarMaterialMode::Full
                }
            }
            FarMaterialMode::AlbedoOnly => {
                if dist <= far_d {
                    FarMaterialMode::Full
                } else if dist >= col_d + 10.0 {
                    FarMaterialMode::ColorOnly
                } else {
                    FarMaterialMode::AlbedoOnly
                }
            }
            FarMaterialMode::ColorOnly => {
                if dist <= far_d {
                    FarMaterialMode::Full
                } else if dist <= col_d {
                    FarMaterialMode::AlbedoOnly
                } else {
                    FarMaterialMode::ColorOnly
                }
            }
        }
    }
}

#[inline]
fn chunk_view_distance(
    dist: f32,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
    streaming_enabled: bool,
    behind_penalty_max: f32,
) -> f32 {
    if dist > 1.0 && streaming_enabled {
        let center = (aabb_min + aabb_max) * 0.5;
        let dir = (center - cam_pos).normalize_or_zero();
        let dot = cam_fwd.dot(dir);
        if dot < 0.0 {
            return dist + (-dot) * behind_penalty_max;
        }
    }
    dist
}

#[inline]
fn chunk_stream_priority(
    tier: StreamTier,
    view_dist: f32,
    occluded: bool,
    exterior_while_indoors: bool,
) -> f32 {
    if tier == StreamTier::Landmark {
        -1000.0
            + view_dist
            + if occluded { 80.0 } else { 0.0 }
            + if exterior_while_indoors { 65.0 } else { 0.0 }
    } else {
        chunk_eviction_score(tier, view_dist, occluded, exterior_while_indoors)
    }
}

#[inline]
fn chunk_eviction_score(
    tier: StreamTier,
    dist: f32,
    occluded: bool,
    exterior_while_indoors: bool,
) -> f32 {
    let tier_offset = match tier {
        StreamTier::Landmark => f32::NEG_INFINITY,
        StreamTier::Architecture => 0.0,
        StreamTier::Prop => {
            // 近距 <= 10m 道具享有保护（score <= 16），可在 Base 池满载时置换 > 25m 已由 HLOD 接管的远景 Arch
            let t = ((dist - 10.0) / 12.0).clamp(0.0, 1.0);
            6.0 + t * 32.0
        }
        StreamTier::FoliageFar => 64.0,
        StreamTier::Small => {
            // 近距 <= 7.0m 填缝小件享有保护，12.5m 以上回归标准 72.0 偏移，避免远距碎件抢占建筑与 Prop 预算
            let t = ((dist - 7.0) / 5.5).clamp(0.0, 1.0);
            14.0 + t * 58.0
        }
        StreamTier::FoliageNear => 78.0,
    };
    tier_offset
        + dist
        + if occluded { 80.0 } else { 0.0 }
        + if exterior_while_indoors { 65.0 } else { 0.0 }
}

/// Pass A 预算准入闸门：当预算池已饱和且不存在评分比自身高 > 6.0 的可淘汰块时，拒绝唤醒冷却块以消除 4.5s 闪烁死循环
#[inline]
pub fn can_admit_chunk_under_budget(
    budget_enabled: bool,
    resident_bytes: u64,
    budget_bytes: u64,
    needs_new_bytes: bool,
    needed_bytes_hint: u64,
    cur_score: f32,
    max_evictable_score: Option<f32>,
) -> bool {
    if !budget_enabled || budget_bytes == 0 || !needs_new_bytes {
        return true;
    }
    let headroom = budget_bytes.saturating_sub(resident_bytes);
    let min_headroom = needed_bytes_hint.max((4 * 1024 * 1024u64).min(budget_bytes / 4).max(1));
    if headroom >= min_headroom {
        return true;
    }
    max_evictable_score.is_some_and(|max_s| max_s > cur_score + 6.0)
}

fn chunk_new_budget_requirement(
    chunk: &SceneChunk,
    budget: &MeshletBudgetTracker,
) -> (bool, u64) {
    let mut needs_new = false;
    let mut min_new_bytes = u64::MAX;
    for item in &chunk.meshlets {
        let (base_path, base_size) = if let Some(ref p) = item.proxy_asset_path {
            (p.as_str(), item.proxy_file_size_bytes)
        } else {
            (item.asset_path.as_str(), item.file_size_bytes)
        };
        if !chunk.meshlet_handles.contains_key(base_path)
            && !budget.asset_refs.contains_key(base_path)
            && base_size > 0
        {
            needs_new = true;
            min_new_bytes = min_new_bytes.min(base_size);
        }
    }
    if needs_new {
        (true, min_new_bytes)
    } else {
        (false, 0)
    }
}

fn reclaimable_bytes_for_handles<'a>(
    handles: impl Iterator<Item = &'a str>,
    budget: &MeshletBudgetTracker,
) -> u64 {
    let mut reclaimable = 0u64;
    for path in handles {
        if let Some(&(cnt, sz)) = budget.asset_refs.get(path)
            && cnt <= 1
        {
            reclaimable = reclaimable.saturating_add(sz);
        }
    }
    reclaimable
}

fn chunk_reclaimable_bytes(chunk: &SceneChunk, budget: &MeshletBudgetTracker) -> u64 {
    reclaimable_bytes_for_handles(chunk.meshlet_handles.keys().map(String::as_str), budget)
}

#[inline]
fn chunk_eviction_score_with_hlod(
    tier: StreamTier,
    dist: f32,
    occluded: bool,
    exterior_while_indoors: bool,
    hlod_covered_idle: bool,
) -> f32 {
    if hlod_covered_idle {
        return 200.0 + dist;
    }
    chunk_eviction_score(tier, dist, occluded, exterior_while_indoors)
}

/// 生成单调严格全序的可淘汰 Chunk 实体列表（高分优先淘汰，且仅当 `cand_score > cur_score + 6.0`），
/// 数学上彻底消除跨级互踢死循环。`Landmark` 永不淘汰。
fn eligible_eviction_order<T: Copy>(
    loaded_items: &[(T, StreamTier, f32, bool, bool)],
    cur_tier: StreamTier,
    cur_dist: f32,
    cur_occluded: bool,
    cur_exterior_while_indoors: bool,
) -> Vec<T> {
    let wrapped: Vec<(T, StreamTier, f32, bool, bool, bool)> = loaded_items
        .iter()
        .map(|&(id, t, d, occ, ext)| (id, t, d, occ, ext, false))
        .collect();
    eligible_eviction_order_with_hlod(
        &wrapped,
        cur_tier,
        cur_dist,
        cur_occluded,
        cur_exterior_while_indoors,
    )
}

fn eligible_eviction_order_with_hlod<T: Copy>(
    loaded_items: &[(T, StreamTier, f32, bool, bool, bool)],
    cur_tier: StreamTier,
    cur_dist: f32,
    cur_occluded: bool,
    cur_exterior_while_indoors: bool,
) -> Vec<T> {
    let cur_score =
        chunk_eviction_score(cur_tier, cur_dist, cur_occluded, cur_exterior_while_indoors);
    let mut cands: Vec<(f32, u8, f32, T)> = loaded_items
        .iter()
        .filter_map(
            |&(id, cand_tier, cand_dist, cand_occ, cand_ext, cand_hlod_covered_idle)| {
                if !cand_hlod_covered_idle && !cand_tier.can_budget_evict() {
                    return None;
                }
                let cand_score = chunk_eviction_score_with_hlod(
                    cand_tier,
                    cand_dist,
                    cand_occ,
                    cand_ext,
                    cand_hlod_covered_idle,
                );
                if cand_score > cur_score + 6.0 {
                    Some((cand_score, cand_tier.eviction_priority(), cand_dist, id))
                } else {
                    None
                }
            },
        )
        .collect();
    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.total_cmp(&a.2))
    });
    cands.into_iter().map(|(_, _, _, id)| id).collect()
}

/// 过滤只持有共享不可释放资产（如同时被未淘汰 `Landmark`/`Arch` 引用的资产）的候选项，
/// 避免 0 字节回收的无效驱逐引发 `Prop <-> Small` 抖动死循环。
pub fn filter_effective_eviction_candidates<T: Copy>(
    ordered_candidates: &[(T, &[&str])],
    asset_refs: &HashMap<&str, (usize, u64)>,
) -> Vec<T> {
    let mut cand_counts: HashMap<&str, usize> = HashMap::new();
    for &(_, paths) in ordered_candidates {
        for &path in paths {
            *cand_counts.entry(path).or_insert(0) += 1;
        }
    }
    ordered_candidates
        .iter()
        .filter_map(|&(id, paths)| {
            let can_release = paths.iter().any(|&path| {
                asset_refs.get(path).is_some_and(|&(ref_cnt, sz)| {
                    sz > 0
                        && ref_cnt > 0
                        && cand_counts.get(path).copied().unwrap_or(0) >= ref_cnt
                })
            });
            can_release.then_some(id)
        })
        .collect()
}

fn unload_chunk_mesh3ds(
    chunk: &mut SceneChunk,
    commands: &mut Commands,
    material_pool: &mut ChunkMaterialPool,
) {
    for entry in chunk.spawned_mesh3d_entities.drain(..) {
        commands.entity(entry.entity).despawn();
    }
    chunk.mesh3d_handles.clear();
    chunk.mesh3d_acquired_materials.clear();
    for mat_id in chunk.mesh3d_active_material_ids.drain() {
        material_pool.release(mat_id);
    }
    for item in &mut chunk.mesh3ds {
        item.material = None;
        item.lod_asset = None;
        item.lods_spawned = false;
        item.evicted_cooldown = 0.0;
    }
    chunk.mesh3d_loaded = false;
    chunk.pending_mesh3d_load_cursor = 0;
    chunk.mesh3d_out_of_range_timer = 0.0;
    chunk.estimated_mesh3d_tris = 0;
    chunk.mesh3d_stable_secs = 0.0;
}

fn unload_chunk_meshlets_only(
    chunk: &mut SceneChunk,
    commands: &mut Commands,
    material_pool: &mut ChunkMaterialPool,
    budget: &mut MeshletBudgetTracker,
    detail_tiers: &Query<&MeshletDetailTier>,
    detail_budget: &mut DetailBudgetTracker,
) {
    for entity in chunk.spawned_entities.drain(..) {
        if let Ok(tier) = detail_tiers.get(entity)
            && tier.detail_handle.is_some()
        {
            detail_budget.release_asset(&tier.detail_path);
        }
        commands.entity(entity).despawn();
    }
    chunk.spawned_entity_mats.clear();
    for asset_path in chunk.meshlet_handles.keys() {
        budget.release_asset(asset_path);
    }
    chunk.meshlet_handles.clear();
    chunk.acquired_materials.clear();
    for mat_id in chunk.active_material_ids.drain() {
        material_pool.release_far(mat_id, chunk.material_level);
    }
    chunk.material_level = FarMaterialMode::Full;
    chunk.loaded = false;
    chunk.pending_meshlet_cursor = 0;
    chunk.out_of_range_timer = 0.0;
}

#[allow(dead_code)]
fn unload_chunk(
    chunk: &mut SceneChunk,
    commands: &mut Commands,
    material_pool: &mut ChunkMaterialPool,
    budget: &mut MeshletBudgetTracker,
    detail_tiers: &Query<&MeshletDetailTier>,
    detail_budget: &mut DetailBudgetTracker,
) {
    unload_chunk_mesh3ds(chunk, commands, material_pool);
    unload_chunk_meshlets_only(
        chunk,
        commands,
        material_pool,
        budget,
        detail_tiers,
        detail_budget,
    );
}

#[derive(SystemParam)]
struct ChunkStreamingAssets<'w> {
    asset_server: Res<'w, AssetServer>,
    meshlet_assets: Res<'w, Assets<MeshletMesh>>,
    lod_assets: Res<'w, Assets<Mesh3dLodAsset>>,
    material_pool: ResMut<'w, ChunkMaterialPool>,
    standard_materials: ResMut<'w, Assets<StandardMaterial>>,
    pending_mips: ResMut<'w, PendingSceneMipmaps>,
}

/// 阶段 1：按相机与区块 AABB 的距离从近到远排序驱动 Chunk 加载、Room/Portal 遮挡裁剪、单调预算淘汰与滞后卸载
#[allow(clippy::too_many_arguments)]
fn update_chunk_streaming(
    mut commands: Commands,
    time: Res<Time>,
    config: Res<StreamingConfig>,
    hlod_config: Res<HlodConfig>,
    mut room_occlusion: ResMut<RoomOcclusionConfig>,
    mut assets: ChunkStreamingAssets,
    vlm_status: Res<VlmStatus>,
    mut budget: ResMut<MeshletBudgetTracker>,
    mut progress: ResMut<StreamProgressStatus>,
    detail_tiers: Query<&MeshletDetailTier>,
    mut detail_budget: ResMut<DetailBudgetTracker>,
    camera_query: Query<&GlobalTransform, With<Camera3d>>,
    mut chunks: Query<(Entity, &mut SceneChunk)>,
    mut inflight_loads: Local<Vec<(AssetId<MeshletMesh>, u64, f32)>>,
    mut prev_suppress_static_rt_shadows: Local<bool>,
) {
    let Some(cam_tf) = camera_query.iter().next() else {
        return;
    };
    let cam_pos = cam_tf.translation();
    let cam_fwd = cam_tf.forward().as_vec3();
    let dt = time.delta_secs();
    let now = time.elapsed_secs();
    let now_f64 = time.elapsed_secs_f64();
    budget.m3d_telemetry.prune(now_f64);
    budget.max_mesh3d_tris = config.max_mesh3d_tris;
    let suppress_static_rt_shadows = !config.static_rt_shadows
        && vlm_status.enabled
        && vlm_status.loaded
        && vlm_status.shadow_used_tiles > 0;
    if suppress_static_rt_shadows != *prev_suppress_static_rt_shadows {
        *prev_suppress_static_rt_shadows = suppress_static_rt_shadows;
        for (_, chunk) in chunks.iter() {
            for (&ent, item) in chunk.spawned_entities.iter().zip(chunk.meshlets.iter()) {
                if !item.dynamic && item.cast_shadows {
                    if suppress_static_rt_shadows {
                        commands.entity(ent).insert(NotShadowCaster);
                    } else {
                        commands.entity(ent).remove::<NotShadowCaster>();
                    }
                }
            }
        }
    }
    let effective_base_cap = if !config.enabled {
        0
    } else {
        compute_effective_meshlet_budgets(
            config.meshlet_budget_bytes,
            config.detail_budget_bytes,
            config.total_meshlet_budget_bytes,
            budget.resident_bytes,
        )
        .0
    };
    budget.budget_bytes = effective_base_cap;

    let active_room = if room_occlusion.enabled && config.enabled {
        room_occlusion
            .rooms
            .iter()
            .find(|r| {
                cam_pos.x >= r.bounds_min.x
                    && cam_pos.x <= r.bounds_max.x
                    && cam_pos.y >= r.bounds_min.y
                    && cam_pos.y <= r.bounds_max.y
                    && cam_pos.z >= r.bounds_min.z
                    && cam_pos.z <= r.bounds_max.z
            })
            .cloned()
    } else {
        None
    };
    room_occlusion.active_room = active_room.as_ref().map(|r| r.name.clone());

    const INFLIGHT_TIMEOUT_SECS: f32 = 15.0;
    inflight_loads.retain(|(id, _, started_at)| {
        if now - *started_at > INFLIGHT_TIMEOUT_SECS {
            return false;
        }
        let still_loading = assets.asset_server.is_managed(*id)
            && !assets.asset_server.is_loaded_with_dependencies(*id)
            && !matches!(
                assets.asset_server.get_load_state(*id),
                Some(bevy::asset::LoadState::Failed(_))
            );
        still_loading || assets.meshlet_assets.contains(*id)
    });
    let mut inflight_bytes: u64 = inflight_loads.iter().map(|(_, sz, _)| *sz).sum();

    // 结合 Room/Portal 遮挡状态、距相机距离、视锥朝向与流送层级优先级排序
    let mut occluded_count = 0usize;
    let mut sorted_chunks: Vec<(Entity, f32, f32, f32, StreamTier, bool, bool)> = chunks
        .iter_mut()
        .map(|(entity, mut chunk)| {
            let overlaps_active_room = active_room
                .as_ref()
                .is_some_and(|room| chunk_overlaps_room(room, chunk.aabb_min, chunk.aabb_max));
            let new_occluded = if let Some(ref room) = active_room {
                evaluate_room_occlusion(cam_pos, cam_fwd, room, chunk.aabb_min, chunk.aabb_max)
            } else if room_occlusion.enabled && config.enabled {
                room_occlusion.rooms.iter().any(|room| {
                    evaluate_outdoor_room_occlusion(
                        cam_pos,
                        cam_fwd,
                        room,
                        chunk.aabb_min,
                        chunk.aabb_max,
                    )
                })
            } else {
                false
            };
            let exterior_while_indoors = active_room.is_some() && !overlaps_active_room;
            if new_occluded != chunk.visibility_occluded {
                chunk.visibility_occluded = new_occluded;
                let vis = if new_occluded || chunk.hlod_hidden {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                };
                for &ent in chunk
                    .spawned_entities
                    .iter()
                    .chain(chunk.spawned_mesh3d_entities.iter().map(|s| &s.entity))
                {
                    commands.entity(ent).insert(vis);
                }
            }
            if new_occluded {
                occluded_count += 1;
            }

            let dist = if config.enabled {
                distance_to_aabb_planar(cam_pos, chunk.aabb_min, chunk.aabb_max, 0.30)
            } else {
                0.0
            };
            let behind_penalty = if overlaps_active_room { 10.0 } else { 24.0 };
            let view_dist = chunk_view_distance(
                dist,
                cam_pos,
                cam_fwd,
                chunk.aabb_min,
                chunk.aabb_max,
                config.enabled,
                behind_penalty,
            );
            let mut priority = if hlod_config.enabled
                && chunk.hlod_cluster.is_some()
                && chunk.tier == StreamTier::Landmark
            {
                -160.0
                    + view_dist
                    + if new_occluded { 80.0 } else { 0.0 }
                    + if exterior_while_indoors { 65.0 } else { 0.0 }
            } else {
                chunk_stream_priority(
                    chunk.tier,
                    view_dist,
                    new_occluded,
                    exterior_while_indoors,
                )
            };
            if hlod_config.enabled && chunk.hlod_preload_requested && !new_occluded {
                priority -= 120.0;
            }
            (
                entity,
                dist,
                view_dist,
                priority,
                chunk.tier,
                new_occluded,
                exterior_while_indoors,
            )
        })
        .collect();
    room_occlusion.occluded_chunk_count = occluded_count;
    sorted_chunks.sort_by(|a, b| a.3.total_cmp(&b.3));

    // 预计算当前可被预算淘汰区块的最高评分，供 Pass A 准入闸门判断能否合法腾出真正可释放字节的空间
    let mut max_reclaimable_score: Option<f32> = None;
    for &(e, _d, vd, _, t, occ, ext_in) in &sorted_chunks {
        if let Ok((_, c)) = chunks.get(e)
            && c.loaded
            && !c.meshlet_handles.is_empty()
        {
            let hlod_covered_idle = hlod_config.enabled
                && c.hlod_cluster.is_some()
                && c.hlod_hidden
                && !c.hlod_preload_requested;
            if !hlod_covered_idle && !t.can_budget_evict() {
                continue;
            }
            if chunk_reclaimable_bytes(c, &budget) > 0 {
                let sc = chunk_eviction_score_with_hlod(t, vd, occ, ext_in, hlod_covered_idle);
                max_reclaimable_score = Some(max_reclaimable_score.map_or(sc, |m| m.max(sc)));
            }
        }
    }
    let max_evictable_score = max_reclaimable_score;

    // Pass A：按层级执行激活（含淘汰冷却与预算准入闸门）、远景双态材质热切换与滞后卸载
    let prev_m3d_tris = budget.active_mesh3d_tris;
    let mut total_m3d_resident = 0usize;
    let mut total_m3d_tris = 0usize;
    let mut total_m3d_active_tris = 0usize;
    let mut any_m3d_blocked = false;
    let mut near_spawned_ml = 0usize;
    let mut near_total_ml = 0usize;
    let mut near_blocked_ch = 0usize;
    let mut fallback_area_dist = f32::INFINITY;
    let mut fallback_area_name = String::new();
    let mut pass_a_admitted_bytes = 0u64;
    let pool_below_90 = budget.budget_bytes == 0
        || budget.resident_bytes.saturating_mul(100) < budget.budget_bytes.saturating_mul(90);
    for &(entity, dist, view_dist, _, tier, chunk_occluded, ext_while_indoors) in &sorted_chunks {
        let Ok((_, mut chunk)) = chunks.get_mut(entity) else {
            continue;
        };
        if chunk.budget_evict_cooldown > 0.0 {
            chunk.budget_evict_cooldown = (chunk.budget_evict_cooldown - dt).max(0.0);
            let moved_away = chunk
                .evicted_cam_pos
                .is_some_and(|p| p.distance(cam_pos) >= 4.0);
            if moved_away || chunk.budget_evict_cooldown <= 0.0 {
                chunk.budget_evict_cooldown = 0.0;
                chunk.evicted_cam_pos = None;
                if moved_away || pool_below_90 {
                    chunk.consecutive_budget_evicts = 0;
                }
            }
        } else if pool_below_90 && chunk.consecutive_budget_evicts > 0 {
            chunk.consecutive_budget_evicts = 0;
        }
        if chunk.mesh3d_evict_cooldown > 0.0 {
            chunk.mesh3d_evict_cooldown = (chunk.mesh3d_evict_cooldown - dt).max(0.0);
        }
        for item in &mut chunk.mesh3ds {
            if item.evicted_cooldown > 0.0 {
                item.evicted_cooldown = (item.evicted_cooldown - dt).max(0.0);
            }
        }
        if chunk.consecutive_mesh3d_evicts > 0 {
            if chunk.mesh3d_loaded {
                chunk.mesh3d_stable_secs += dt;
            }
            let m3d_below_80 = config.max_mesh3d_tris > 0
                && prev_m3d_tris <= config.max_mesh3d_tris.saturating_mul(80) / 100;
            if chunk.mesh3d_stable_secs >= 10.0 || m3d_below_80 {
                chunk.consecutive_mesh3d_evicts = 0;
                chunk.mesh3d_stable_secs = 0.0;
            }
        }
        let (tier_load_dist, tier_unload_dist) =
            config.tier_distances(tier, chunk.custom_load_distance);
        let is_hlod_managed = hlod_config.enabled && chunk.hlod_cluster.is_some();
        let should_load_meshlet = if is_hlod_managed {
            chunk.hlod_preload_requested || !config.enabled
        } else {
            dist <= tier_load_dist || !config.enabled
        };
        let should_unload_meshlet = config.enabled
            && if is_hlod_managed {
                !chunk.hlod_preload_requested
            } else {
                dist >= tier_unload_dist
            };
        let pool_near_full = budget.budget_bytes > 0
            && budget.resident_bytes.saturating_mul(100) >= budget.budget_bytes.saturating_mul(90);
        let unload_debounce = if is_hlod_managed && chunk.hlod_hidden && !chunk.hlod_preload_requested {
            if dist <= 20.0 {
                2.5
            } else if pool_near_full {
                0.0
            } else {
                0.8
            }
        } else if tier.is_foliage() || tier == StreamTier::Small || is_hlod_managed {
            config.unload_delay_secs.min(1.5)
        } else {
            config.unload_delay_secs
        };

        if !chunk.loaded
            && !chunk_occluded
            && chunk.budget_evict_cooldown <= 0.0
            && should_load_meshlet
        {
            let (needs_new_bytes, min_new_bytes) = chunk_new_budget_requirement(&chunk, &budget);
            let cur_score =
                chunk_eviction_score(tier, view_dist, chunk_occluded, ext_while_indoors);
            let admitted = chunk.meshlets.is_empty()
                || can_admit_chunk_under_budget(
                    config.enabled,
                    budget.resident_bytes.saturating_add(pass_a_admitted_bytes),
                    budget.budget_bytes,
                    needs_new_bytes,
                    min_new_bytes,
                    cur_score,
                    max_evictable_score,
                );
            if !admitted {
                chunk.budget_evict_cooldown = if chunk.hlod_preload_requested || dist <= 12.0 {
                    0.25
                } else {
                    2.0
                };
                chunk.evicted_cam_pos = Some(cam_pos);
            } else {
                if needs_new_bytes {
                    pass_a_admitted_bytes = pass_a_admitted_bytes.saturating_add(min_new_bytes);
                }
                chunk.out_of_range_timer = 0.0;
                chunk.loaded = true;
                chunk.pending_meshlet_cursor = 0;
                chunk.material_level =
                    resolve_chunk_material_level(tier, dist, &config, FarMaterialMode::Full, true);
                info!(
                    "激活区块 '{}' [{}] (dist={:.1}m, mat={}): {} Meshlet, {} Mesh3d",
                    chunk.chunk_name,
                    tier.short_label(),
                    dist,
                    chunk.material_level.label(),
                    chunk.meshlets.len(),
                    chunk.mesh3ds.len(),
                );
            }
        } else if chunk.loaded && tier.supports_far_material() {
            let new_level =
                resolve_chunk_material_level(tier, dist, &config, chunk.material_level, false);
            if new_level != chunk.material_level {
                let old_level = chunk.material_level;
                let active_ids: Vec<u32> = chunk.active_material_ids.iter().copied().collect();
                for mat_id in active_ids {
                    let new_h = if new_level == FarMaterialMode::Full {
                        assets.material_pool.acquire(
                            mat_id,
                            &assets.asset_server,
                            &mut assets.standard_materials,
                            &mut assets.pending_mips,
                        )
                    } else {
                        assets.material_pool.acquire_far(
                            mat_id,
                            new_level,
                            &assets.asset_server,
                            &mut assets.standard_materials,
                            &mut assets.pending_mips,
                        )
                    };
                    assets.material_pool.release_far(mat_id, old_level);
                    chunk.acquired_materials.insert(mat_id, new_h);
                }
                for &(ent, mat_id) in &chunk.spawned_entity_mats {
                    if let Some(h) = chunk.acquired_materials.get(&mat_id) {
                        commands.entity(ent).insert(MeshMaterial3d(h.clone()));
                    }
                }
                chunk.material_level = new_level;
            }
        }

        let m3d_load_cap = config.max_mesh3d_tris.saturating_mul(95) / 100;
        let m3d_over_110 = config.max_mesh3d_tris.saturating_mul(110) / 100;
        let m3d_budget_blocked = config.max_mesh3d_tris > 0
            && (prev_m3d_tris >= m3d_over_110 || (prev_m3d_tris >= m3d_load_cap && dist > 4.0));
        if !chunk.mesh3d_loaded
            && !chunk_occluded
            && m3d_budget_blocked
            && !chunk.mesh3ds.is_empty()
            && dist <= tier_load_dist
        {
            any_m3d_blocked = true;
        }
        if !chunk.mesh3d_loaded
            && !chunk_occluded
            && !m3d_budget_blocked
            && chunk.mesh3d_evict_cooldown <= 0.0
            && !chunk.mesh3ds.is_empty()
            && (dist <= tier_load_dist || !config.enabled)
        {
            chunk.mesh3d_out_of_range_timer = 0.0;
            chunk.mesh3d_loaded = true;
            chunk.pending_mesh3d_load_cursor = 0;
            chunk.estimated_mesh3d_tris = 0;
            chunk.mesh3d_stable_secs = 0.0;
            chunk.mesh3d_handles.clear();
            for item in &mut chunk.mesh3ds {
                item.lod_asset = None;
                item.lods_spawned = false;
                item.evicted_cooldown = 0.0;
            }
            budget.m3d_telemetry.record_load(now_f64);
        }

        let mesh3d_unload_debounce = if tier.is_foliage() {
            config.unload_delay_secs.clamp(2.5, 4.0).max(3.0)
        } else {
            config.unload_delay_secs.max(3.0)
        };
        if chunk.mesh3d_loaded && config.enabled && dist >= tier_unload_dist {
            chunk.mesh3d_out_of_range_timer += dt;
            if chunk.mesh3d_out_of_range_timer >= mesh3d_unload_debounce {
                unload_chunk_mesh3ds(&mut chunk, &mut commands, &mut assets.material_pool);
                budget.m3d_telemetry.record_unload(now_f64);
            }
        } else {
            chunk.mesh3d_out_of_range_timer = 0.0;
        }

        if chunk.loaded && should_unload_meshlet {
            chunk.out_of_range_timer += dt;
            if chunk.out_of_range_timer >= unload_debounce {
                let chunk_name = chunk.chunk_name.clone();
                unload_chunk_meshlets_only(
                    &mut chunk,
                    &mut commands,
                    &mut assets.material_pool,
                    &mut budget,
                    &detail_tiers,
                    &mut detail_budget,
                );
                info!(
                    "已卸载远距区块 '{}' 并释放资源与材质引用 (active_mats={}, far_mats={}, budget={:.0}MB)",
                    chunk_name,
                    assets.material_pool.active_material_count(),
                    assets.material_pool.active_far_material_count(),
                    budget.resident_bytes as f64 / (1024.0 * 1024.0),
                );
            }
        } else {
            chunk.out_of_range_timer = 0.0;
            if !pool_near_full && chunk.loaded && chunk.consecutive_budget_evicts > 0 {
                chunk.consecutive_budget_evicts = 0;
            }
        }

        if !chunk_occluded && (dist <= 24.0 || chunk.hlod_preload_requested) {
            if chunk.loaded {
                near_spawned_ml = near_spawned_ml.saturating_add(chunk.pending_meshlet_cursor);
                near_total_ml = near_total_ml.saturating_add(chunk.meshlets.len());
            } else if should_load_meshlet && chunk.budget_evict_cooldown > 0.0 {
                near_blocked_ch += 1;
            }
            if dist < fallback_area_dist {
                fallback_area_dist = dist;
                fallback_area_name = chunk.chunk_name.clone();
            }
        }

        if chunk.mesh3d_loaded && !chunk.mesh3ds.is_empty() {
            let cnt = chunk.mesh3ds.iter().filter(|i| i.lods_spawned).count();
            let est_tris = chunk.estimated_mesh3d_tris;
            total_m3d_resident += cnt;
            total_m3d_tris += est_tris;
            if !chunk_occluded && !chunk.hlod_hidden {
                let mut per_item_tris: HashMap<u32, (u8, usize)> = HashMap::new();
                for s in &chunk.spawned_mesh3d_entities {
                    per_item_tris
                        .entry(s.item_idx)
                        .and_modify(|e| {
                            if s.lod_idx < e.0 {
                                *e = (s.lod_idx, s.tri_count);
                            }
                        })
                        .or_insert((s.lod_idx, s.tri_count));
                }
                for (item_idx, (_lod, tris)) in per_item_tris {
                    if let Some(item) = chunk.mesh3ds.get(item_idx as usize) {
                        let item_dist = cam_pos.distance(item.transform.translation);
                        let hard_cull = item.cull_dist.unwrap_or_else(|| {
                            if tier.is_foliage() {
                                tier_load_dist
                            } else {
                                f32::INFINITY
                            }
                        });
                        if item_dist <= hard_cull + 2.0 {
                            total_m3d_active_tris += tris;
                        }
                    }
                }
            }
        }
    }

    // Mesh3d 常驻数量与活跃植被总面数两阶段逐株淘汰：
    // Stage 1 优先剥离活跃范围内远距/重资产最细 LOD 并自动推广更粗 LOD（零消失，跳过无效极小降级）；
    // Stage 2 仅在仍超标时逐株卸载（保留近景 10m 全向与 16m 视锥内植被），并保留句柄缓存与时间退避冷却。
    let m3d_evict_high = config.max_mesh3d_tris.saturating_mul(115) / 100;
    let m3d_evict_low = config.max_mesh3d_tris.saturating_mul(90) / 100;
    let m3d_extreme_cap = config.max_mesh3d_tris.saturating_mul(250) / 100;
    let m3d_mem_high = config.max_mesh3d_tris.saturating_mul(240) / 100;
    let m3d_mem_low = config.max_mesh3d_tris.saturating_mul(200) / 100;
    let exceeds_m3d_cnt = config.max_mesh3d_resident > 0 && total_m3d_resident > config.max_mesh3d_resident;
    let exceeds_m3d_active = config.max_mesh3d_tris > 0 && total_m3d_active_tris > m3d_evict_high;
    let exceeds_m3d_mem = config.max_mesh3d_tris > 0 && total_m3d_tris > m3d_mem_high;
    if config.enabled && (exceeds_m3d_cnt || exceeds_m3d_active || exceeds_m3d_mem) {
        struct M3dEvictCandidate {
            chunk_ent: Entity,
            item_idx: u32,
            finest_tris: usize,
            item_dist: f32,
            eff_dist: f32,
            in_frustum: bool,
            is_active: bool,
        }

        let mut candidates: Vec<M3dEvictCandidate> = Vec::new();
        for (chunk_ent, chunk) in chunks.iter() {
            if !chunk.mesh3d_loaded || chunk.spawned_mesh3d_entities.is_empty() {
                continue;
            }
            let (tier_load_d, _) = config.tier_distances(chunk.tier, chunk.custom_load_distance);
            let mut per_item: HashMap<u32, (u8, usize)> = HashMap::new();
            for s in &chunk.spawned_mesh3d_entities {
                per_item
                    .entry(s.item_idx)
                    .and_modify(|e| {
                        if s.lod_idx < e.0 {
                            *e = (s.lod_idx, s.tri_count);
                        }
                    })
                    .or_insert((s.lod_idx, s.tri_count));
            }
            for (item_idx, (_finest_lod, finest_tris)) in per_item {
                let Some(item) = chunk.mesh3ds.get(item_idx as usize) else {
                    continue;
                };
                let item_pos = item.transform.translation;
                let item_dist = cam_pos.distance(item_pos);
                let dir = (item_pos - cam_pos).normalize_or_zero();
                let dot = cam_fwd.dot(dir);
                let is_behind = dot < 0.0;
                let in_frustum = dot >= 0.5;
                let eff_dist = item_dist + if is_behind { 12.0 } else { 0.0 };
                let hard_cull = item.cull_dist.unwrap_or_else(|| {
                    if chunk.tier.is_foliage() {
                        tier_load_d
                    } else {
                        f32::INFINITY
                    }
                });
                let is_active =
                    !chunk.visibility_occluded && !chunk.hlod_hidden && item_dist <= hard_cull + 2.0;
                candidates.push(M3dEvictCandidate {
                    chunk_ent,
                    item_idx,
                    finest_tris,
                    item_dist,
                    eff_dist,
                    in_frustum,
                    is_active,
                });
            }
        }
        candidates.sort_by(|a, b| b.eff_dist.total_cmp(&a.eff_dist));

        // Stage 1：逐株剥离最细 LOD
        for cand in &candidates {
            if config.max_mesh3d_tris == 0 || total_m3d_active_tris <= m3d_evict_low {
                break;
            }
            if !cand.is_active {
                continue;
            }
            let extreme = total_m3d_active_tris > m3d_extreme_cap;
            if !extreme && cand.item_dist <= 5.0 && cand.finest_tris < 40_000 {
                continue;
            }
            let Ok((_, mut far_chunk)) = chunks.get_mut(cand.chunk_ent) else {
                continue;
            };
            let finest_pos = far_chunk
                .spawned_mesh3d_entities
                .iter()
                .enumerate()
                .filter(|(_, s)| s.item_idx == cand.item_idx)
                .min_by_key(|(_, s)| s.lod_idx)
                .map(|(p, _)| p);
            let Some(f_pos) = finest_pos else {
                continue;
            };
            let actual_finest_lod = far_chunk.spawned_mesh3d_entities[f_pos].lod_idx;
            let actual_finest_tris = far_chunk.spawned_mesh3d_entities[f_pos].tri_count;
            let actual_finest_ent = far_chunk.spawned_mesh3d_entities[f_pos].entity;
            let next_lod = actual_finest_lod.saturating_add(1);

            let coarser_pos = far_chunk
                .spawned_mesh3d_entities
                .iter()
                .position(|s| s.item_idx == cand.item_idx && s.lod_idx == next_lod);

            if let Some(c_pos) = coarser_pos {
                let coarser_tris = far_chunk.spawned_mesh3d_entities[c_pos].tri_count;
                let saving = actual_finest_tris.saturating_sub(coarser_tris);
                if saving < 100 {
                    continue;
                }
                let coarser_ent = far_chunk.spawned_mesh3d_entities[c_pos].entity;
                far_chunk.spawned_mesh3d_entities[c_pos]
                    .vis_range
                    .start_margin = 0.0..0.0;
                let new_vr = far_chunk.spawned_mesh3d_entities[c_pos].vis_range.clone();
                commands.entity(coarser_ent).insert(new_vr);
                far_chunk.spawned_mesh3d_entities.swap_remove(f_pos);
                commands.entity(actual_finest_ent).despawn();

                far_chunk.estimated_mesh3d_tris =
                    far_chunk.estimated_mesh3d_tris.saturating_sub(saving);
                total_m3d_tris = total_m3d_tris.saturating_sub(saving);
                total_m3d_active_tris = total_m3d_active_tris.saturating_sub(saving);
                budget.m3d_telemetry.record_downgrade(now_f64);
            } else {
                let chunk_tier = far_chunk.tier;
                let initial_vis = if far_chunk.visibility_occluded || far_chunk.hlod_hidden {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                };
                let idx = cand.item_idx as usize;
                let next_lod_usize = next_lod as usize;
                let maybe_spec = far_chunk.mesh3ds.get(idx).and_then(|it| {
                    let asset = it.lod_asset.as_ref().and_then(|h| assets.lod_assets.get(h))?;
                    let mesh_handle = asset.lod_meshes.get(next_lod_usize)?.clone();
                    let next_tris = asset
                        .lod_tri_counts
                        .get(next_lod_usize)
                        .copied()
                        .unwrap_or(0);
                    if actual_finest_tris.saturating_sub(next_tris) < 100 {
                        return None;
                    }
                    let mut tf = it.transform;
                    if asset.pivot_offset.length_squared() > 1e-6 {
                        tf.translation += tf.rotation * (tf.scale * asset.pivot_offset);
                    }
                    let hard_cull_dist = it.cull_dist.or_else(|| {
                        if chunk_tier.is_foliage() {
                            Some(config.tier_distances(chunk_tier, None).0)
                        } else {
                            None
                        }
                    });
                    Some((
                        it.name.clone(),
                        it.material_id,
                        it.material.clone(),
                        tf,
                        it.lod_distances.clone(),
                        it.is_transparent,
                        it.cast_shadows,
                        hard_cull_dist,
                        asset.lod_meshes.len(),
                        mesh_handle,
                        next_tris,
                    ))
                });
                if let Some((
                    item_name,
                    mat_id,
                    preset_mat,
                    tf,
                    lod_distances,
                    is_transparent,
                    cast_shadows,
                    hard_cull_dist,
                    lod_count,
                    mesh_handle,
                    next_tris,
                )) = maybe_spec
                {
                    let chunk_ref = &mut *far_chunk;
                    let mat_handle = acquire_chunk_material(
                        &mut chunk_ref.mesh3d_acquired_materials,
                        &mut chunk_ref.mesh3d_active_material_ids,
                        mat_id,
                        preset_mat.as_ref(),
                        MaterialFetchMode::Full,
                        &mut assets.material_pool,
                        &assets.asset_server,
                        &mut assets.standard_materials,
                        &mut assets.pending_mips,
                    );
                    if let Some(new_entry) = spawn_single_mesh3d_lod_entity(
                        &mut commands,
                        &Mesh3dLodSpawnSpec {
                            item_idx: cand.item_idx,
                            lod_idx: next_lod_usize,
                            lod_count,
                            name: &item_name,
                            mesh_handle,
                            tri_count: next_tris,
                            mat_handle,
                            transform: tf,
                            lod_distances: &lod_distances,
                            is_transparent,
                            cast_shadows,
                            lod_scale: config.mesh3d_lod_scale,
                            hard_cull_dist,
                            force_zero_start: true,
                            initial_vis,
                        },
                    ) {
                        let new_tris = new_entry.tri_count;
                        chunk_ref.spawned_mesh3d_entities.swap_remove(f_pos);
                        commands.entity(actual_finest_ent).despawn();
                        chunk_ref.spawned_mesh3d_entities.push(new_entry);

                        let saving = actual_finest_tris.saturating_sub(new_tris);
                        chunk_ref.estimated_mesh3d_tris =
                            chunk_ref.estimated_mesh3d_tris.saturating_sub(saving);
                        total_m3d_tris = total_m3d_tris.saturating_sub(saving);
                        total_m3d_active_tris = total_m3d_active_tris.saturating_sub(saving);
                        budget.m3d_telemetry.record_downgrade(now_f64);
                    }
                }
            }
        }

        // Stage 2：若降 LOD 后仍超出预算或实体数上限，优先清理死区不可见植被再逐株淘汰远距可见植被（保留区块句柄）
        candidates.sort_by(|a, b| {
            a.is_active
                .cmp(&b.is_active)
                .then_with(|| b.eff_dist.total_cmp(&a.eff_dist))
        });
        const MAX_M3D_EVICTS_PER_FRAME: usize = 24;
        let mut stage2_evicts = 0usize;
        let mut evicted_chunks_this_frame: HashSet<Entity> = HashSet::new();
        for cand in &candidates {
            let still_cnt =
                config.max_mesh3d_resident > 0 && total_m3d_resident > config.max_mesh3d_resident;
            let still_active_tris =
                config.max_mesh3d_tris > 0 && total_m3d_active_tris > m3d_evict_low;
            let still_mem_tris =
                config.max_mesh3d_tris > 0 && total_m3d_tris > m3d_mem_low;
            if !still_cnt && !still_active_tris && !still_mem_tris {
                break;
            }
            let extreme = config.max_mesh3d_tris > 0 && total_m3d_active_tris > m3d_extreme_cap;
            if !extreme && stage2_evicts >= MAX_M3D_EVICTS_PER_FRAME {
                break;
            }
            if still_active_tris && !still_cnt && !still_mem_tris && !cand.is_active {
                continue;
            }
            if !extreme
                && cand.is_active
                && (cand.item_dist <= 10.0 || (cand.item_dist <= 16.0 && cand.in_frustum))
            {
                continue;
            }
            let Ok((_, mut far_chunk)) = chunks.get_mut(cand.chunk_ent) else {
                continue;
            };
            let finest_tris_opt = far_chunk
                .spawned_mesh3d_entities
                .iter()
                .filter(|s| s.item_idx == cand.item_idx)
                .min_by_key(|s| s.lod_idx)
                .map(|s| s.tri_count);
            let Some(cur_finest_tris) = finest_tris_opt else {
                continue;
            };

            let mut idx = 0;
            while idx < far_chunk.spawned_mesh3d_entities.len() {
                if far_chunk.spawned_mesh3d_entities[idx].item_idx == cand.item_idx {
                    let removed = far_chunk.spawned_mesh3d_entities.swap_remove(idx);
                    commands.entity(removed.entity).despawn();
                } else {
                    idx += 1;
                }
            }

            far_chunk.estimated_mesh3d_tris =
                far_chunk.estimated_mesh3d_tris.saturating_sub(cur_finest_tris);
            total_m3d_tris = total_m3d_tris.saturating_sub(cur_finest_tris);
            if cand.is_active {
                total_m3d_active_tris = total_m3d_active_tris.saturating_sub(cur_finest_tris);
            }
            total_m3d_resident = total_m3d_resident.saturating_sub(1);

            let backoff = if !cand.is_active {
                4.0
            } else {
                match far_chunk.consecutive_mesh3d_evicts {
                    0 => 6.0,
                    1 => 12.0,
                    _ => 20.0,
                }
            };
            if let Some(item) = far_chunk.mesh3ds.get_mut(cand.item_idx as usize) {
                item.lods_spawned = false;
                item.evicted_cooldown = backoff;
            }
            far_chunk.mesh3d_stable_secs = 0.0;
            if cand.is_active && evicted_chunks_this_frame.insert(cand.chunk_ent) {
                far_chunk.consecutive_mesh3d_evicts =
                    far_chunk.consecutive_mesh3d_evicts.saturating_add(1);
            }
            stage2_evicts += 1;
            budget.m3d_telemetry.record_evict(now_f64);
        }
    }
    budget.resident_mesh3d_tris = total_m3d_tris;
    budget.active_mesh3d_tris = total_m3d_active_tris;

    if progress.area_label.is_empty() && !fallback_area_name.is_empty() {
        progress.area_label = fallback_area_name;
    }
    progress.base_spawned_meshlets = near_spawned_ml;
    progress.base_total_meshlets = near_total_ml;
    progress.base_blocked_chunks = near_blocked_ch;
    progress.m3d_blocked = any_m3d_blocked
        || (config.max_mesh3d_tris > 0
            && total_m3d_active_tris >= config.max_mesh3d_tris.saturating_mul(95) / 100);

    if progress.debug_diag_log && now_f64 - progress.last_diag_log_secs >= 2.0 {
        progress.last_diag_log_secs = now_f64;
        let mut top_m3d: Vec<(usize, String, f32, u8, String)> = Vec::new();
        for (_ce, ch) in chunks.iter() {
            if !ch.mesh3d_loaded || ch.spawned_mesh3d_entities.is_empty() {
                continue;
            }
            let mut per_item: HashMap<u32, (u8, usize)> = HashMap::new();
            for s in &ch.spawned_mesh3d_entities {
                per_item
                    .entry(s.item_idx)
                    .and_modify(|e| {
                        if s.lod_idx < e.0 {
                            *e = (s.lod_idx, s.tri_count);
                        }
                    })
                    .or_insert((s.lod_idx, s.tri_count));
            }
            for (item_idx, (finest_lod, finest_tris)) in per_item {
                let Some(it) = ch.mesh3ds.get(item_idx as usize) else {
                    continue;
                };
                let d = cam_pos.distance(it.transform.translation);
                let lods_str = it
                    .lod_asset
                    .as_ref()
                    .and_then(|h| assets.lod_assets.get(h))
                    .map(|a| {
                        a.lod_tri_counts
                            .iter()
                            .map(|t| {
                                if *t >= 1000 {
                                    format!("{:.0}K", *t as f64 / 1000.0)
                                } else {
                                    format!("{t}")
                                }
                            })
                            .collect::<Vec<_>>()
                            .join("/")
                    })
                    .unwrap_or_else(|| "?".to_string());
                top_m3d.push((finest_tris, it.name.clone(), d, finest_lod, lods_str));
            }
        }
        top_m3d.sort_by(|a, b| b.0.cmp(&a.0));
        top_m3d.truncate(3);
        let top_summary = if top_m3d.is_empty() {
            "none".to_string()
        } else {
            top_m3d
                .into_iter()
                .map(|(tris, name, d, lod, lods)| {
                    format!("{name}@L{lod}({d:.1}m,{tris}t,all={lods})")
                })
                .collect::<Vec<_>>()
                .join("; ")
        };
        let (ml, mu, me, md) = budget.m3d_telemetry.counts(now_f64);
        let missing_str = if progress.missing_hlod_chunks.is_empty() {
            "none".to_string()
        } else {
            progress.missing_hlod_chunks.join(",")
        };
        info!(
            "[Diag] Base={:.0}/{:.0}MB Detail={:.0}/{:.0}MB ({}/{}) M3D_act={}/{} (res={}) M3D/m=L{}U{}E{}D{} blk={} | Area={} {}/{}ch ml={}/{} blk_ch={} miss=[{}] | TopM3D=[{}]",
            budget.resident_bytes as f64 / (1024.0 * 1024.0),
            budget.budget_bytes as f64 / (1024.0 * 1024.0),
            detail_budget.resident_bytes as f64 / (1024.0 * 1024.0),
            detail_budget.budget_bytes as f64 / (1024.0 * 1024.0),
            progress.detail_near_active,
            progress.detail_near_eligible,
            total_m3d_active_tris,
            config.max_mesh3d_tris,
            total_m3d_tris,
            ml,
            mu,
            me,
            md,
            progress.m3d_blocked,
            progress.area_label,
            progress.base_ready_chunks,
            progress.base_total_chunks,
            progress.base_spawned_meshlets,
            progress.base_total_meshlets,
            progress.base_blocked_chunks,
            missing_str,
            top_summary,
        );
    }

    // Pass B：VLM 正在上传 Atlas 的关键帧暂停 Meshlet 生成，防止同帧并发上传触发 TDR
    // 将“<=512KB 轻量代理快车道”“普通新增唯一资产”与“已缓存句柄复用生成”拆开限流
    let (mut new_asset_spawns_remaining, mut proxy_spawns_remaining, mut cached_spawns_remaining) =
        if vlm_status.uploading {
            (0usize, 0usize, 0usize)
        } else if config.max_spawns_per_frame == 0 {
            (usize::MAX, usize::MAX, usize::MAX)
        } else {
            (
                config.max_spawns_per_frame,
                (config.max_spawns_per_frame * 6).clamp(48, 96),
                (config.max_spawns_per_frame * 8).max(64),
            )
        };
    let mut mesh3d_loads_remaining = if vlm_status.uploading {
        0
    } else if config.max_spawns_per_frame == 0 || config.max_mesh3d_spawns_per_frame == 0 {
        usize::MAX
    } else {
        config.max_mesh3d_spawns_per_frame
    };

    // Pass C：按层级+距离优先级分帧生成 Meshlet 与发起 Mesh3d LOD 加载，执行单调保护淘汰与在途字节上限
    const LIGHTWEIGHT_PROXY_MAX_BYTES: u64 = 512 * 1024;
    const MAX_SPAWN_BYTES_PER_FRAME: u64 = 24 * 1024 * 1024;
    const MAX_INFLIGHT_DISK_BYTES: u64 = 64 * 1024 * 1024;
    let mut spawned_new_this_frame = false;
    let mut bytes_spawned_this_frame = 0u64;
    for &(entity, cur_dist, cur_view_dist, _, cur_tier, cur_occluded, cur_ext_in) in &sorted_chunks {
        if cur_occluded {
            continue;
        }
        if new_asset_spawns_remaining > 0
            || proxy_spawns_remaining > 0
            || cached_spawns_remaining > 0
        {
            loop {
                let next_req = {
                    let Ok((_, chunk_ro)) = chunks.get(entity) else {
                        break;
                    };
                    if !chunk_ro.loaded || chunk_ro.pending_meshlet_cursor >= chunk_ro.meshlets.len()
                    {
                        None
                    } else {
                        let item = &chunk_ro.meshlets[chunk_ro.pending_meshlet_cursor];
                        let (base_path, base_size) = if let Some(ref p) = item.proxy_asset_path {
                            (p, item.proxy_file_size_bytes)
                        } else {
                            (&item.asset_path, item.file_size_bytes)
                        };
                        let is_new_unique = !budget.asset_refs.contains_key(base_path);
                        let needs_load = !chunk_ro.meshlet_handles.contains_key(base_path)
                            && budget.would_exceed(base_path, base_size);
                        Some((base_path.clone(), base_size, needs_load, is_new_unique))
                    }
                };
                let Some((req_path, req_size, needs_budget_evict, is_new_unique)) = next_req else {
                    break;
                };

                if is_new_unique {
                    let is_fast_proxy = req_size <= LIGHTWEIGHT_PROXY_MAX_BYTES;
                    if is_fast_proxy {
                        if proxy_spawns_remaining == 0 {
                            break;
                        }
                    } else if new_asset_spawns_remaining == 0 {
                        break;
                    }
                    if spawned_new_this_frame && bytes_spawned_this_frame >= MAX_SPAWN_BYTES_PER_FRAME
                    {
                        new_asset_spawns_remaining = 0;
                        proxy_spawns_remaining = 0;
                        break;
                    }
                    if inflight_bytes > 0 && inflight_bytes >= MAX_INFLIGHT_DISK_BYTES {
                        new_asset_spawns_remaining = 0;
                        proxy_spawns_remaining = 0;
                        break;
                    }
                } else if cached_spawns_remaining == 0 {
                    break;
                }

                if needs_budget_evict {
                    let reclaimable_list: Vec<(Entity, StreamTier, f32, bool, bool, bool)> = sorted_chunks
                        .iter()
                        .filter(|&&(e, _, _, _, _, _, _)| e != entity)
                        .filter_map(|&(e, _d, vd, _, t, occ, ext_in)| {
                            chunks.get(e).ok().and_then(|(_, c)| {
                                let hlod_covered_idle = hlod_config.enabled
                                    && c.hlod_cluster.is_some()
                                    && c.hlod_hidden
                                    && !c.hlod_preload_requested;
                                (c.loaded
                                    && !c.meshlet_handles.is_empty()
                                    && chunk_reclaimable_bytes(c, &budget) > 0)
                                    .then_some((e, t, vd, occ, ext_in, hlod_covered_idle))
                            })
                        })
                        .collect();
                    let mut evict_order = eligible_eviction_order_with_hlod(
                        &reclaimable_list,
                        cur_tier,
                        cur_view_dist,
                        cur_occluded,
                        cur_ext_in,
                    );
                    if evict_order.is_empty() {
                        let fallback_list: Vec<(Entity, StreamTier, f32, bool, bool, bool)> = sorted_chunks
                            .iter()
                            .filter(|&&(e, _, _, _, _, _, _)| e != entity)
                            .filter_map(|&(e, _d, vd, _, t, occ, ext_in)| {
                                chunks.get(e).ok().and_then(|(_, c)| {
                                    let hlod_covered_idle = hlod_config.enabled
                                        && c.hlod_cluster.is_some()
                                        && c.hlod_hidden
                                        && !c.hlod_preload_requested;
                                    (c.loaded && !c.meshlet_handles.is_empty())
                                        .then_some((e, t, vd, occ, ext_in, hlod_covered_idle))
                                })
                            })
                            .collect();
                        let raw_fallback = eligible_eviction_order_with_hlod(
                            &fallback_list,
                            cur_tier,
                            cur_view_dist,
                            cur_occluded,
                            cur_ext_in,
                        );
                        if !raw_fallback.is_empty() {
                            let cand_keys: Vec<(Entity, Vec<&str>)> = raw_fallback
                                .iter()
                                .filter_map(|&fe| {
                                    chunks.get(fe).ok().map(|(_, c)| {
                                        (
                                            fe,
                                            c.meshlet_handles
                                                .keys()
                                                .map(String::as_str)
                                                .collect::<Vec<_>>(),
                                        )
                                    })
                                })
                                .collect();
                            let cand_slices: Vec<(Entity, &[&str])> = cand_keys
                                .iter()
                                .map(|(fe, keys)| (*fe, keys.as_slice()))
                                .collect();
                            let asset_refs_borrowed: HashMap<&str, (usize, u64)> = budget
                                .asset_refs
                                .iter()
                                .map(|(k, &v)| (k.as_str(), v))
                                .collect();
                            evict_order = filter_effective_eviction_candidates(
                                &cand_slices,
                                &asset_refs_borrowed,
                            );
                        }
                    }
                    for far_entity in evict_order {
                        if let Ok((_, mut far_chunk)) = chunks.get_mut(far_entity)
                            && far_chunk.loaded
                            && !far_chunk.meshlet_handles.is_empty()
                        {
                            let far_name = far_chunk.chunk_name.clone();
                            let far_tier = far_chunk.tier;
                            unload_chunk_meshlets_only(
                                &mut far_chunk,
                                &mut commands,
                                &mut assets.material_pool,
                                &mut budget,
                                &detail_tiers,
                                &mut detail_budget,
                            );
                            far_chunk.consecutive_budget_evicts =
                                far_chunk.consecutive_budget_evicts.saturating_add(1);
                            far_chunk.budget_evict_cooldown =
                                match far_chunk.consecutive_budget_evicts {
                                    0..=1 => 4.5,
                                    2 => 10.0,
                                    _ => 20.0,
                                };
                            far_chunk.evicted_cam_pos = Some(cam_pos);
                            info!(
                                "因 Meshlet 预算上限淘汰 '{}' [{}] 为 [{}] 腾出空间 (resident={:.0}MB)",
                                far_name,
                                far_tier.short_label(),
                                cur_tier.short_label(),
                                budget.resident_bytes as f64 / (1024.0 * 1024.0),
                            );
                            if !budget.would_exceed(&req_path, req_size) {
                                break;
                            }
                        }
                    }
                    if budget.would_exceed(&req_path, req_size) {
                        // 无法腾出空间：若尚无已生成实体，退回未加载状态并施加指数退避冷却，避免 Pass A/C 空转
                        if let Ok((_, mut blocked_chunk)) = chunks.get_mut(entity)
                            && blocked_chunk.spawned_entities.is_empty()
                            && blocked_chunk.meshlet_handles.is_empty()
                        {
                            let short_cd = blocked_chunk.hlod_preload_requested || cur_dist <= 12.0;
                            blocked_chunk.loaded = false;
                            blocked_chunk.pending_meshlet_cursor = 0;
                            blocked_chunk.budget_evict_cooldown = if short_cd {
                                0.25
                            } else {
                                blocked_chunk.consecutive_budget_evicts =
                                    blocked_chunk.consecutive_budget_evicts.saturating_add(1);
                                match blocked_chunk.consecutive_budget_evicts {
                                    0..=1 => 3.5,
                                    2 => 8.0,
                                    _ => 16.0,
                                }
                            };
                            blocked_chunk.evicted_cam_pos = Some(cam_pos);
                        }
                        break;
                    }
                }

                let Ok((_, mut chunk)) = chunks.get_mut(entity) else {
                    break;
                };
                let cursor = chunk.pending_meshlet_cursor;
                let chunk_ref = &mut *chunk;
                let asset_path = chunk_ref.meshlets[cursor].asset_path.clone();
                let proxy_path_opt = chunk_ref.meshlets[cursor].proxy_asset_path.clone();
                let proxy_size = chunk_ref.meshlets[cursor].proxy_file_size_bytes;
                let mat_id = chunk_ref.meshlets[cursor].material_id;
                let preset_mat = chunk_ref.meshlets[cursor].material.clone();
                let item_tf = chunk_ref.meshlets[cursor].transform;
                let cast_shadows = chunk_ref.meshlets[cursor].cast_shadows;
                let item_dynamic = chunk_ref.meshlets[cursor].dynamic;
                let file_size_bytes = chunk_ref.meshlets[cursor].file_size_bytes;
                let world_center = chunk_ref.meshlets[cursor].world_center;
                let world_aabb_min = chunk_ref.meshlets[cursor].world_aabb_min;
                let world_aabb_max = chunk_ref.meshlets[cursor].world_aabb_max;
                let importance_score = chunk_ref.meshlets[cursor].importance_score;

                let (base_path, base_size) = if let Some(ref p) = proxy_path_opt {
                    (p.clone(), proxy_size)
                } else {
                    (asset_path.clone(), file_size_bytes)
                };

                let (handle, is_new_asset) =
                    if let Some(h) = chunk_ref.meshlet_handles.get(&base_path) {
                        (h.clone(), false)
                    } else {
                        let truly_new = !budget.asset_refs.contains_key(&base_path);
                        budget.retain_asset(&base_path, base_size);
                        let h = assets.asset_server.load(&base_path);
                        chunk_ref.meshlet_handles.insert(base_path, h.clone());
                        if truly_new {
                            inflight_loads.push((h.id(), base_size, now));
                            inflight_bytes = inflight_bytes.saturating_add(base_size);
                        }
                        (h, truly_new)
                    };
                let fetch_mode = match chunk_ref.material_level {
                    FarMaterialMode::Full => MaterialFetchMode::Full,
                    other => MaterialFetchMode::Far(other),
                };
                let mat_handle = acquire_chunk_material(
                    &mut chunk_ref.acquired_materials,
                    &mut chunk_ref.active_material_ids,
                    mat_id,
                    preset_mat.as_ref(),
                    fetch_mode,
                    &mut assets.material_pool,
                    &assets.asset_server,
                    &mut assets.standard_materials,
                    &mut assets.pending_mips,
                );

                let initial_vis = if chunk_ref.visibility_occluded || chunk_ref.hlod_hidden {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                };
                let mut entity_cmds = commands.spawn((
                    MeshletMesh3d(handle.clone()),
                    MeshMaterial3d(mat_handle),
                    item_tf,
                    initial_vis,
                ));
                if proxy_path_opt.is_some() {
                    entity_cmds.insert(MeshletDetailTier {
                        proxy_handle: handle,
                        detail_path: asset_path,
                        detail_size_bytes: file_size_bytes,
                        detail_handle: None,
                        is_detail_active: false,
                        world_center,
                        world_aabb_min,
                        world_aabb_max,
                        importance_score,
                        tier: cur_tier,
                        last_state_change: 0.0,
                        chunk_entity: entity,
                        zone_occluded: false,
                    });
                }
                if !cast_shadows || (suppress_static_rt_shadows && !item_dynamic) {
                    entity_cmds.insert(NotShadowCaster);
                }
                let ent_id = entity_cmds.id();
                chunk_ref.spawned_entities.push(ent_id);
                if preset_mat.is_none() && chunk_ref.tier.supports_far_material() {
                    chunk_ref.spawned_entity_mats.push((ent_id, mat_id));
                }
                chunk_ref.pending_meshlet_cursor = cursor + 1;
                if is_new_asset {
                    if base_size <= LIGHTWEIGHT_PROXY_MAX_BYTES {
                        proxy_spawns_remaining = proxy_spawns_remaining.saturating_sub(1);
                    } else {
                        new_asset_spawns_remaining = new_asset_spawns_remaining.saturating_sub(1);
                    }
                    spawned_new_this_frame = true;
                    bytes_spawned_this_frame = bytes_spawned_this_frame.saturating_add(base_size);
                } else {
                    cached_spawns_remaining = cached_spawns_remaining.saturating_sub(1);
                }

                if chunk_ref.pending_meshlet_cursor == chunk_ref.meshlets.len() {
                    info!(
                        "区块 '{}' 全部 {} 个 Meshlet 实体已分帧生成完毕 (resident={:.0}MB, mats={})",
                        chunk_ref.chunk_name,
                        chunk_ref.meshlets.len(),
                        budget.resident_bytes as f64 / (1024.0 * 1024.0),
                        assets.material_pool.active_material_count(),
                    );
                }
            }
        }

        if mesh3d_loads_remaining > 0 {
            let Ok((_, mut chunk)) = chunks.get_mut(entity) else {
                continue;
            };
            if chunk.mesh3d_loaded && chunk.pending_mesh3d_load_cursor < chunk.mesh3ds.len() {
                let start = chunk.pending_mesh3d_load_cursor;
                let batch_count = (chunk.mesh3ds.len() - start).min(mesh3d_loads_remaining);
                let end = start + batch_count;

                let chunk_ref = &mut *chunk;
                for m_idx in start..end {
                    let asset_path = chunk_ref.mesh3ds[m_idx].asset_path.clone();
                    let handle = chunk_ref
                        .mesh3d_handles
                        .entry(asset_path.clone())
                        .or_insert_with(|| assets.asset_server.load(&asset_path))
                        .clone();
                    chunk_ref.mesh3ds[m_idx].lod_asset = Some(handle);
                    chunk_ref.mesh3ds[m_idx].lods_spawned = false;
                }

                chunk_ref.pending_mesh3d_load_cursor = end;
                mesh3d_loads_remaining -= batch_count;
            }
        }
    }
}

/// 计算带视锥朝向与大结构壳体保护的 Detail 等效距离，返回 `(effective_dist, is_behind)`：
/// 相机背后小件附加大幅距离惩罚，大穹顶/主墙壳体（`is_major_arch`）降低背后惩罚避免低头看地面时瞬间退化。
fn compute_detail_view_distance(
    raw_dist: f32,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    world_center: Vec3,
    is_major_arch: bool,
) -> (f32, bool) {
    let dir = (world_center - cam_pos).normalize_or_zero();
    let dot = cam_fwd.dot(dir);
    // 贴脸 AABB 快车道：距离网格表面 <= 2.5m 时直接视作贴脸前景，防止屏幕边缘高柱因 world_center 偏离视野中心被误杀
    if raw_dist <= 2.5 {
        return (raw_dist * 0.25, false);
    }
    if raw_dist <= 4.5 && dot >= -0.15 {
        return (raw_dist * 0.35, false);
    }
    let is_behind = raw_dist > 2.0 && dot < 0.0;
    if raw_dist <= 6.0 && dot >= 0.30 {
        return (raw_dist * 0.38, false);
    }
    if raw_dist <= 12.0 && dot >= 0.45 {
        return (raw_dist * 0.65, false);
    }
    let behind_pen = if is_behind {
        if raw_dist <= 10.0 {
            (-dot) * if is_major_arch { 4.0 } else { 8.0 }
        } else {
            let major_scale = if dot < -0.15 { 28.0 } else { 12.0 };
            let normal_scale = if dot < -0.15 { 55.0 } else { 40.0 };
            (-dot) * if is_major_arch { major_scale } else { normal_scale }
        }
    } else {
        0.0
    };
    let side_pen = if raw_dist > 3.5 && dot >= 0.0 && dot < 0.45 {
        (0.45 - dot) * if is_major_arch { 6.0 } else { 16.0 }
    } else {
        0.0
    };
    (raw_dist + behind_pen + side_pen, is_behind)
}

/// 统一 `Detail` 升格/淘汰优先级评分（分值越低越优先升格、越受保护；分值越高越先被淘汰）。
#[inline]
fn detail_priority_score(
    eff_dist: f32,
    importance_score: f32,
    tier: StreamTier,
    occluded: bool,
    detail_size_bytes: u64,
) -> f32 {
    let area_factor = 1.0 + importance_score.clamp(0.0, 900.0).sqrt() * 0.08;
    let tier_mult = match tier {
        StreamTier::Landmark => 0.55,
        StreamTier::Architecture => 0.78,
        StreamTier::FoliageFar => 0.85,
        StreamTier::Prop => 1.0,
        StreamTier::FoliageNear => 1.05,
        StreamTier::Small => 1.25,
    };
    let size_mb = detail_size_bytes as f32 / (1024.0 * 1024.0);
    let excess_mb = (size_mb - 3.0).max(0.0);
    // 贴脸正视（eff_dist <= 1.5m）或主体建筑壳体（Landmark/Arch）大幅放宽大件惩罚，
    // 避免 12MB 主拱顶/石柱在 4~15m 内被 0.5~1MB 繁琐小雕花挤出 Detail 预算。
    let dist_t = ((eff_dist - 1.5) / 2.0).clamp(0.0, 1.0);
    let closeup_penalty = 1.0 + excess_mb.sqrt() * 0.12;
    let mid_penalty = if matches!(tier, StreamTier::Landmark | StreamTier::Architecture) {
        1.0 + excess_mb.sqrt() * 0.22
    } else {
        1.0 + excess_mb * 0.20
    };
    let size_penalty = closeup_penalty + (mid_penalty - closeup_penalty) * dist_t;
    (eff_dist * tier_mult * size_penalty) / area_factor + if occluded { 60.0 } else { 0.0 }
}

/// 运动自适应 Detail 升格预算：移动期间保 8 m/s 流畅流送，停下 >0.25s 后突刺升格，确保 <=4s 切至高细节。
#[inline]
pub fn compute_motion_adaptive_detail_upgrades(
    base_max: usize,
    speed_mps: f32,
    stationary_secs: f32,
) -> usize {
    if base_max == 0 {
        return 0;
    }
    if stationary_secs >= 0.25 {
        base_max.saturating_mul(3).clamp(12, 24)
    } else if speed_mps >= 2.0 {
        base_max.min(3)
    } else {
        base_max
    }
}

/// 阶段 1.5：相机线速度/角速度跟踪、速度前瞻预取以及 Layer 0 代理 <-> Layer 1 高精 Meshlet 原子热替换
#[allow(clippy::too_many_arguments)]
fn update_camera_motion_and_detail_streaming(
    time: Res<Time>,
    config: Res<StreamingConfig>,
    asset_server: Res<AssetServer>,
    vlm_status: Res<VlmStatus>,
    base_budget: Res<MeshletBudgetTracker>,
    mut motion: ResMut<CameraMotionState>,
    mut detail_budget: ResMut<DetailBudgetTracker>,
    mut progress: ResMut<StreamProgressStatus>,
    camera_query: Query<&GlobalTransform, With<Camera3d>>,
    chunks_ro: Query<&SceneChunk>,
    mut tier_query: Query<(Entity, &mut MeshletMesh3d, &mut MeshletDetailTier)>,
) {
    let Some(cam_tf) = camera_query.iter().next() else {
        return;
    };
    let cam_pos = cam_tf.translation();
    let cam_fwd = cam_tf.forward().as_vec3();
    let dt = time.delta_secs().max(1e-4);
    let elapsed = time.elapsed_secs();

    // 1. 指数平滑更新相机线速度与角速度（过滤瞬间传送造成的异常跳变），并累计静止时长
    if let (Some(pp), Some(pf)) = (motion.prev_pos, motion.prev_fwd) {
        let delta_pos = cam_pos - pp;
        let inst_vel = if delta_pos.length() < 8.0 {
            delta_pos / dt
        } else {
            Vec3::ZERO
        };
        let inst_ang = pf.angle_between(cam_fwd).to_degrees() / dt;
        let alpha = (dt * 12.0).clamp(0.05, 1.0);
        motion.velocity = motion.velocity.lerp(inst_vel, alpha);
        motion.speed_mps = motion.velocity.length();
        motion.angular_vel_dps += (inst_ang - motion.angular_vel_dps) * alpha;
    }
    if motion.speed_mps < 0.8 && motion.angular_vel_dps < 25.0 {
        motion.stationary_secs = if config.detail_sla_burst {
            (motion.stationary_secs + dt).min(60.0)
        } else {
            motion.stationary_secs + dt
        };
    } else {
        motion.stationary_secs = 0.0;
    }
    motion.prev_pos = Some(cam_pos);
    motion.prev_fwd = Some(cam_fwd);

    // 2. 速度前瞻焦点：8 m/s 移动时提前向运动前方预测热点区域
    let focus = cam_pos + motion.velocity.clamp_length_max(20.0) * 1.1 + cam_fwd * 5.0;
    let (_, effective_detail_cap, detail_budget_enabled) = compute_effective_meshlet_budgets(
        config.meshlet_budget_bytes,
        config.detail_budget_bytes,
        config.total_meshlet_budget_bytes,
        base_budget.resident_bytes,
    );
    detail_budget.budget_bytes = effective_detail_cap;
    detail_budget.budget_enabled = detail_budget_enabled;

    let mut total_tiers = 0usize;
    let mut active_details = 0usize;
    let mut near_detail_eligible = 0usize;
    let mut near_detail_active = 0usize;
    // (entity, priority_score, is_behind, is_major_arch, is_occluded, last_state_change)
    let mut active_candidates: Vec<(Entity, f32, bool, bool, bool, f32)> = Vec::new();
    // (entity, raw_dist, is_in_frustum_closeup, is_behind, priority_score, detail_path, detail_size_bytes)
    let mut upgrade_candidates: Vec<(Entity, f32, bool, bool, f32, String, u64)> = Vec::new();

    for (entity, mut m3d, mut tier) in &mut tier_query {
        total_tiers += 1;

        let zone_occluded = chunks_ro
            .get(tier.chunk_entity)
            .map(|c| c.visibility_occluded || c.hlod_hidden)
            .unwrap_or(false);
        tier.zone_occluded = zone_occluded;
        let is_major_arch = tier.importance_score >= 80.0
            && matches!(tier.tier, StreamTier::Landmark | StreamTier::Architecture);

        if !tier.is_detail_active
            && !zone_occluded
            && let Some(ref h) = tier.detail_handle
            && asset_server.is_loaded_with_dependencies(h.id())
        {
            m3d.0 = h.clone();
            tier.is_detail_active = true;
            tier.last_state_change = elapsed;
        }

        // 同时考量相机当前位置与前瞻焦点，使用平面加权 AABB 距离确保高空穹顶在室内近距同样迅速升格
        let d = distance_to_aabb_planar(cam_pos, tier.world_aabb_min, tier.world_aabb_max, 0.45)
            .min(distance_to_aabb_planar(
                focus,
                tier.world_aabb_min,
                tier.world_aabb_max,
                0.45,
            ));
        let (eff_dist, is_behind) = compute_detail_view_distance(
            d,
            cam_pos,
            cam_fwd,
            tier.world_center,
            is_major_arch,
        );

        let center_dir = (tier.world_center - cam_pos).normalize_or_zero();
        let forward_dot = cam_fwd.dot(center_dir);
        let forward_arch_boost =
            if matches!(tier.tier, StreamTier::Landmark | StreamTier::Architecture)
                && forward_dot >= 0.65
            {
                1.35
            } else {
                1.0
            };
        let scale = tier.tier.detail_distance_scale() * forward_arch_boost;
        let eff_detail_dist = (config.detail_distance * scale).max(4.0);
        let eff_detail_unload = (config.detail_unload_distance * scale).max(eff_detail_dist + 4.0);
        let unload_hold = if is_major_arch { 6.0 } else { 2.5 };
        if !zone_occluded && d <= eff_detail_dist && !is_behind {
            near_detail_eligible += 1;
            if tier.is_detail_active {
                near_detail_active += 1;
            }
        }

        if tier.detail_handle.is_some() {
            if config.enabled
                && ((zone_occluded && (elapsed - tier.last_state_change) >= 0.35)
                    || (d > eff_detail_unload && (elapsed - tier.last_state_change) >= unload_hold))
            {
                m3d.0 = tier.proxy_handle.clone();
                tier.detail_handle = None;
                tier.is_detail_active = false;
                tier.last_state_change = elapsed;
                detail_budget.release_asset(&tier.detail_path);
            } else {
                if tier.is_detail_active {
                    active_details += 1;
                }
                let prio = detail_priority_score(
                    eff_dist,
                    tier.importance_score,
                    tier.tier,
                    zone_occluded,
                    tier.detail_size_bytes,
                );
                active_candidates.push((
                    entity,
                    prio,
                    is_behind,
                    is_major_arch,
                    zone_occluded,
                    tier.last_state_change,
                ));
            }
        } else if !zone_occluded && (!config.enabled || d <= eff_detail_dist) {
            let prio = detail_priority_score(
                eff_dist,
                tier.importance_score,
                tier.tier,
                false,
                tier.detail_size_bytes,
            );
            upgrade_candidates.push((
                entity,
                d,
                d <= 8.0 && !is_behind,
                is_behind,
                prio,
                tier.detail_path.clone(),
                tier.detail_size_bytes,
            ));
        }
    }

    // 3. 高速甩头暂缓新升格；开启 4s SLA 时停下 >=0.25s 突刺优先升级，关闭后按固定速率持续加载
    let adaptive_upgrades = if config.detail_sla_burst {
        compute_motion_adaptive_detail_upgrades(
            config.max_detail_upgrades_per_frame,
            motion.speed_mps,
            motion.stationary_secs,
        )
    } else {
        config.max_detail_upgrades_per_frame
    };
    if !vlm_status.uploading
        && motion.angular_vel_dps <= 160.0
        && adaptive_upgrades > 0
        && !upgrade_candidates.is_empty()
    {
        upgrade_candidates.sort_by(|a, b| a.3.cmp(&b.3).then_with(|| a.4.total_cmp(&b.4)));
        active_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut upgrades_left = adaptive_upgrades;
        for (entity, cur_raw_dist, cur_in_frustum_closeup, _cur_behind, cur_priority, req_path, req_size) in upgrade_candidates {
            if upgrades_left == 0 {
                break;
            }
            if detail_budget.would_exceed(&req_path, req_size) {
                let mut scan_idx = 0usize;
                while scan_idx < active_candidates.len() {
                    let (
                        far_entity,
                        far_priority,
                        far_behind,
                        far_major_arch,
                        far_occluded,
                        far_changed,
                    ) = active_candidates[scan_idx];
                    let blocked = if cur_in_frustum_closeup {
                        far_priority <= cur_priority * 1.05 + 0.05
                    } else {
                        far_priority <= cur_priority * 1.18 + 0.6
                    };
                    if blocked {
                        break;
                    }
                    let min_hold = if far_occluded {
                        0.25
                    } else if far_behind {
                        if config.detail_sla_burst && motion.stationary_secs >= 0.25 {
                            if far_major_arch { 1.0 } else { 0.5 }
                        } else if far_major_arch {
                            3.0
                        } else {
                            2.0
                        }
                    } else if cur_in_frustum_closeup {
                        if far_major_arch { 2.5 } else { 0.8 }
                    } else if far_major_arch {
                        6.0
                    } else {
                        1.5
                    };
                    if (elapsed - far_changed) < min_hold {
                        scan_idx += 1;
                        continue;
                    }
                    active_candidates.remove(scan_idx);
                    if let Ok((_, mut far_m3d, mut far_tier)) = tier_query.get_mut(far_entity)
                        && far_tier.detail_handle.is_some()
                    {
                        far_m3d.0 = far_tier.proxy_handle.clone();
                        far_tier.detail_handle = None;
                        if far_tier.is_detail_active {
                            active_details = active_details.saturating_sub(1);
                        }
                        far_tier.is_detail_active = false;
                        far_tier.last_state_change = elapsed;
                        detail_budget.release_asset(&far_tier.detail_path);
                        if !detail_budget.would_exceed(&req_path, req_size) {
                            break;
                        }
                    }
                }
                if detail_budget.would_exceed(&req_path, req_size) {
                    continue;
                }
            }

            if let Ok((_, _, mut tier)) = tier_query.get_mut(entity)
                && tier.detail_handle.is_none()
            {
                detail_budget.retain_asset(&req_path, req_size);
                tier.detail_handle = Some(asset_server.load(&req_path));
                tier.last_state_change = elapsed;
                upgrades_left -= 1;
            }
        }
    }

    detail_budget.active_detail_entities = active_details;
    detail_budget.total_tier_entities = total_tiers;
    progress.detail_near_active = near_detail_active;
    progress.detail_near_eligible = near_detail_eligible;
}

/// 根据 `max_mesh3d_tris` 预算压力、距相机距离与单资产 LOD 面数决定起始 LOD 级；
/// 对重面半透明/AlphaMask 植被同样按距离与压力平滑降级 LOD，并对超重单资产强制限级防止瞬间打爆预算。
fn select_mesh3d_start_lod(
    max_mesh3d_tris: usize,
    resident_mesh3d_tris: usize,
    lod_tri_counts: &[usize],
    is_transparent: bool,
    dist: f32,
) -> usize {
    if max_mesh3d_tris == 0 || lod_tri_counts.len() < 3 {
        return 0;
    }
    let lod0 = lod_tri_counts[0];
    let lod1 = lod_tri_counts[1];
    if lod0 >= 120_000 {
        if dist <= 4.0 && lod1 <= 60_000 && resident_mesh3d_tris < max_mesh3d_tris * 55 / 100 {
            return 1;
        }
        return 2;
    }
    if lod0 >= 40_000 || lod1 >= 15_000 {
        if dist <= 8.5 && lod1 <= 60_000 && resident_mesh3d_tris < max_mesh3d_tris * 85 / 100 {
            return 1;
        }
        return 2;
    }
    let high_pressure = resident_mesh3d_tris >= max_mesh3d_tris * 50 / 100;
    let critical_pressure = resident_mesh3d_tris >= max_mesh3d_tris * 80 / 100;
    if is_transparent {
        if lod0 < 1_500 {
            0
        } else if (critical_pressure || dist > 11.0) && lod1 >= 1_800 {
            2
        } else if lod0 >= 6_000 || ((high_pressure || dist > 6.5) && lod0 >= 2_000) {
            1
        } else {
            0
        }
    } else if (critical_pressure || dist > 12.0) && lod1 >= 2_500 {
        2
    } else if lod0 >= 3_000 || (high_pressure && lod0 >= 1_200) {
        1
    } else {
        0
    }
}

struct Mesh3dLodSpawnSpec<'a> {
    item_idx: u32,
    lod_idx: usize,
    lod_count: usize,
    name: &'a str,
    mesh_handle: Handle<Mesh>,
    tri_count: usize,
    mat_handle: Handle<StandardMaterial>,
    transform: Transform,
    lod_distances: &'a [f32],
    is_transparent: bool,
    cast_shadows: bool,
    lod_scale: f32,
    hard_cull_dist: Option<f32>,
    force_zero_start: bool,
    initial_vis: Visibility,
}

fn spawn_single_mesh3d_lod_entity(
    commands: &mut Commands,
    spec: &Mesh3dLodSpawnSpec<'_>,
) -> Option<SpawnedMesh3dEntity> {
    let vis_range = build_visibility_range_inner(
        spec.lod_idx,
        spec.lod_count,
        spec.lod_distances,
        spec.is_transparent,
        spec.lod_scale,
        spec.hard_cull_dist,
        spec.force_zero_start,
    )?;
    let mut entity_cmds = commands.spawn((
        Name::new(format!("{}_LOD{}", spec.name, spec.lod_idx)),
        Mesh3d(spec.mesh_handle.clone()),
        Mesh3dLodTris(spec.tri_count),
        MeshMaterial3d(spec.mat_handle.clone()),
        spec.transform,
        spec.initial_vis,
        vis_range.clone(),
    ));
    if !spec.cast_shadows {
        entity_cmds.insert(NotShadowCaster);
    }
    Some(SpawnedMesh3dEntity {
        item_idx: spec.item_idx,
        lod_idx: spec.lod_idx as u8,
        tri_count: spec.tri_count,
        entity: entity_cmds.id(),
        vis_range,
    })
}

/// 阶段 2：当 `.mesh3d_lod` 异步加载完成后，按距相机由近到远惰性获取材质并生成各级 LOD 实体
#[allow(clippy::too_many_arguments)]
fn spawn_ready_mesh3d_lods(
    mut commands: Commands,
    config: Res<StreamingConfig>,
    vlm_status: Res<VlmStatus>,
    budget: Res<MeshletBudgetTracker>,
    asset_server: Res<AssetServer>,
    lod_assets: Res<Assets<Mesh3dLodAsset>>,
    mut material_pool: ResMut<ChunkMaterialPool>,
    mut standard_materials: ResMut<Assets<StandardMaterial>>,
    mut pending_mips: ResMut<PendingSceneMipmaps>,
    camera_query: Query<&GlobalTransform, With<Camera3d>>,
    mut chunks: Query<(Entity, &mut SceneChunk)>,
) {
    if vlm_status.uploading {
        return;
    }
    let cam_pos = camera_query
        .iter()
        .next()
        .map(|t| t.translation())
        .unwrap_or(Vec3::ZERO);
    let mut est_active_m3d_tris = budget.active_mesh3d_tris;
    let mut spawns_remaining =
        if config.max_spawns_per_frame == 0 || config.max_mesh3d_spawns_per_frame == 0 {
            usize::MAX
        } else {
            config.max_mesh3d_spawns_per_frame
        };

    let mut ordered_chunks: Vec<(Entity, f32)> = chunks
        .iter()
        .filter_map(|(ent, c)| {
            (c.mesh3d_loaded && !c.mesh3ds.is_empty()).then_some((
                ent,
                distance_to_aabb_planar(cam_pos, c.aabb_min, c.aabb_max, 0.5),
            ))
        })
        .collect();
    ordered_chunks.sort_by(|a, b| a.1.total_cmp(&b.1));

    let load_cap_95 = config.max_mesh3d_tris.saturating_mul(95) / 100;
    let load_cap_110 = config.max_mesh3d_tris.saturating_mul(110) / 100;

    for &(chunk_ent, _chunk_dist) in &ordered_chunks {
        if spawns_remaining == 0 {
            break;
        }
        if config.max_mesh3d_tris > 0 && est_active_m3d_tris >= load_cap_110 {
            break;
        }
        let Ok((_, mut chunk)) = chunks.get_mut(chunk_ent) else {
            continue;
        };

        let mut eligible_items: Vec<(usize, f32)> = chunk
            .mesh3ds
            .iter()
            .enumerate()
            .filter_map(|(m_idx, item)| {
                if item.lods_spawned || item.evicted_cooldown > 0.0 {
                    return None;
                }
                let h = item.lod_asset.as_ref()?;
                if !lod_assets.contains(h) {
                    return None;
                }
                Some((m_idx, cam_pos.distance(item.transform.translation)))
            })
            .collect();
        if eligible_items.is_empty() {
            continue;
        }
        eligible_items.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut newly_spawned = Vec::new();
        let chunk_ref = &mut *chunk;
        let chunk_tier = chunk_ref.tier;
        let initial_vis = if chunk_ref.visibility_occluded || chunk_ref.hlod_hidden {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
        for (m_idx, item_dist) in eligible_items {
            if spawns_remaining == 0 {
                break;
            }
            let Some(ref handle) = chunk_ref.mesh3ds[m_idx].lod_asset else {
                continue;
            };
            let Some(asset) = lod_assets.get(handle) else {
                continue;
            };

            let hard_cull_dist = chunk_ref.mesh3ds[m_idx].cull_dist.or_else(|| {
                if chunk_tier.is_foliage() {
                    Some(config.tier_distances(chunk_tier, None).0)
                } else {
                    None
                }
            });
            let cull_limit = hard_cull_dist.unwrap_or(f32::INFINITY);
            let is_active_range =
                !chunk_ref.visibility_occluded && !chunk_ref.hlod_hidden && item_dist <= cull_limit + 2.0;
            if !is_active_range && item_dist > cull_limit + 4.0 {
                continue;
            }

            let is_transparent = chunk_ref.mesh3ds[m_idx].is_transparent;
            let start_lod_idx = select_mesh3d_start_lod(
                config.max_mesh3d_tris,
                est_active_m3d_tris,
                &asset.lod_tri_counts,
                is_transparent,
                item_dist,
            );
            let candidate_tris = asset.lod_tri_counts.get(start_lod_idx).copied().unwrap_or(0);
            if config.max_mesh3d_tris > 0 && is_active_range {
                let eff_cap = if item_dist <= 4.0 {
                    load_cap_110
                } else {
                    load_cap_95
                };
                let allow_sole_nearest = est_active_m3d_tris == 0 && item_dist <= 6.0;
                if !allow_sole_nearest
                    && est_active_m3d_tris.saturating_add(candidate_tris) > eff_cap
                {
                    continue;
                }
            }

            let mat_id = chunk_ref.mesh3ds[m_idx].material_id;
            let preset_mat = chunk_ref.mesh3ds[m_idx].material.clone();
            let mat_handle = acquire_chunk_material(
                &mut chunk_ref.mesh3d_acquired_materials,
                &mut chunk_ref.mesh3d_active_material_ids,
                mat_id,
                preset_mat.as_ref(),
                MaterialFetchMode::Full,
                &mut material_pool,
                &asset_server,
                &mut standard_materials,
                &mut pending_mips,
            );

            let item = &mut chunk_ref.mesh3ds[m_idx];
            let mut tf = item.transform;
            if asset.pivot_offset.length_squared() > 1e-6 {
                tf.translation += tf.rotation * (tf.scale * asset.pivot_offset);
            }

            let lod_count = asset.lod_meshes.len();
            let mut item_finest_tris: Option<usize> = None;
            for (lod_idx, mesh_handle) in asset.lod_meshes.iter().enumerate() {
                if lod_idx < start_lod_idx {
                    continue;
                }
                let tri_count = asset.lod_tri_counts.get(lod_idx).copied().unwrap_or(0);
                let Some(entry) = spawn_single_mesh3d_lod_entity(
                    &mut commands,
                    &Mesh3dLodSpawnSpec {
                        item_idx: m_idx as u32,
                        lod_idx,
                        lod_count,
                        name: &item.name,
                        mesh_handle: mesh_handle.clone(),
                        tri_count,
                        mat_handle: mat_handle.clone(),
                        transform: tf,
                        lod_distances: &item.lod_distances,
                        is_transparent: item.is_transparent,
                        cast_shadows: item.cast_shadows,
                        lod_scale: config.mesh3d_lod_scale,
                        hard_cull_dist,
                        force_zero_start: start_lod_idx > 0 && lod_idx == start_lod_idx,
                        initial_vis,
                    },
                ) else {
                    continue;
                };
                if item_finest_tris.is_none() {
                    item_finest_tris = Some(entry.tri_count);
                }
                newly_spawned.push(entry);
            }
            if let Some(finest_tris) = item_finest_tris {
                chunk_ref.estimated_mesh3d_tris =
                    chunk_ref.estimated_mesh3d_tris.saturating_add(finest_tris);
                if is_active_range {
                    est_active_m3d_tris = est_active_m3d_tris.saturating_add(finest_tris);
                }
            }
            item.lods_spawned = true;
            spawns_remaining -= 1;
        }

        chunk_ref.spawned_mesh3d_entities.extend(newly_spawned);
    }

    // 阶段 2.5：当玩家走近且 Mesh3d 活跃面数低于 85% 预算上限时，将近距灌木/乔木从 LOD2 平滑升回 LOD1（每帧最多 4 株）
    let upgrade_cap_85 = config.max_mesh3d_tris.saturating_mul(85) / 100;
    let mut upgrades_remaining = 4usize;
    for &(chunk_ent, chunk_dist) in &ordered_chunks {
        if upgrades_remaining == 0 || chunk_dist > 10.0 {
            break;
        }
        if config.max_mesh3d_tris > 0 && est_active_m3d_tris >= upgrade_cap_85 {
            break;
        }
        let Ok((_, mut chunk)) = chunks.get_mut(chunk_ent) else {
            continue;
        };
        if !chunk.mesh3d_loaded
            || chunk.visibility_occluded
            || chunk.hlod_hidden
            || chunk.spawned_mesh3d_entities.is_empty()
        {
            continue;
        }
        let mut per_item: HashMap<u32, (u8, usize)> = HashMap::new();
        for s in &chunk.spawned_mesh3d_entities {
            per_item
                .entry(s.item_idx)
                .and_modify(|e| {
                    if s.lod_idx < e.0 {
                        *e = (s.lod_idx, s.tri_count);
                    }
                })
                .or_insert((s.lod_idx, s.tri_count));
        }
        let mut upgrade_candidates: Vec<(u32, u8, usize, f32)> = per_item
            .into_iter()
            .filter_map(|(item_idx, (finest_lod, finest_tris))| {
                if finest_lod < 2 {
                    return None;
                }
                let item = chunk.mesh3ds.get(item_idx as usize)?;
                if !item.lods_spawned || item.evicted_cooldown > 0.0 {
                    return None;
                }
                let item_dist = cam_pos.distance(item.transform.translation);
                (item_dist <= 8.0).then_some((item_idx, finest_lod, finest_tris, item_dist))
            })
            .collect();
        if upgrade_candidates.is_empty() {
            continue;
        }
        upgrade_candidates.sort_by(|a, b| a.3.total_cmp(&b.3));

        let chunk_ref = &mut *chunk;
        let chunk_tier = chunk_ref.tier;
        for (item_idx, cur_lod, cur_tris, item_dist) in upgrade_candidates {
            if upgrades_remaining == 0 {
                break;
            }
            if config.max_mesh3d_tris > 0 && est_active_m3d_tris >= upgrade_cap_85 {
                break;
            }
            let target_lod = (cur_lod - 1) as usize;
            let Some(item_ro) = chunk_ref.mesh3ds.get(item_idx as usize) else {
                continue;
            };
            let hard_cull_dist = item_ro.cull_dist.or_else(|| {
                if chunk_tier.is_foliage() {
                    Some(config.tier_distances(chunk_tier, None).0)
                } else {
                    None
                }
            });
            if hard_cull_dist.is_some_and(|c| item_dist > c + 2.0) {
                continue;
            }
            let Some(ref handle) = item_ro.lod_asset else {
                continue;
            };
            let Some(asset) = lod_assets.get(handle) else {
                continue;
            };
            let Some(mesh_handle) = asset.lod_meshes.get(target_lod).cloned() else {
                continue;
            };
            let target_tris = asset.lod_tri_counts.get(target_lod).copied().unwrap_or(0);
            if target_tris == 0 || target_tris > 60_000 || target_tris <= cur_tris.saturating_add(50)
            {
                continue;
            }
            let desired_lod = select_mesh3d_start_lod(
                config.max_mesh3d_tris,
                est_active_m3d_tris,
                &asset.lod_tri_counts,
                item_ro.is_transparent,
                item_dist,
            );
            if target_lod < desired_lod {
                continue;
            }
            let delta_tris = target_tris.saturating_sub(cur_tris);
            if config.max_mesh3d_tris > 0
                && est_active_m3d_tris.saturating_add(delta_tris) > upgrade_cap_85
            {
                continue;
            }

            let mat_id = item_ro.material_id;
            let preset_mat = item_ro.material.clone();
            let item_name = item_ro.name.clone();
            let lod_distances = item_ro.lod_distances.clone();
            let is_transparent = item_ro.is_transparent;
            let cast_shadows = item_ro.cast_shadows;
            let mut tf = item_ro.transform;
            if asset.pivot_offset.length_squared() > 1e-6 {
                tf.translation += tf.rotation * (tf.scale * asset.pivot_offset);
            }
            let lod_count = asset.lod_meshes.len();

            let mat_handle = acquire_chunk_material(
                &mut chunk_ref.mesh3d_acquired_materials,
                &mut chunk_ref.mesh3d_active_material_ids,
                mat_id,
                preset_mat.as_ref(),
                MaterialFetchMode::Full,
                &mut material_pool,
                &asset_server,
                &mut standard_materials,
                &mut pending_mips,
            );
            let Some(new_entry) = spawn_single_mesh3d_lod_entity(
                &mut commands,
                &Mesh3dLodSpawnSpec {
                    item_idx,
                    lod_idx: target_lod,
                    lod_count,
                    name: &item_name,
                    mesh_handle,
                    tri_count: target_tris,
                    mat_handle,
                    transform: tf,
                    lod_distances: &lod_distances,
                    is_transparent,
                    cast_shadows,
                    lod_scale: config.mesh3d_lod_scale,
                    hard_cull_dist,
                    force_zero_start: target_lod > 0,
                    initial_vis: Visibility::Inherited,
                },
            ) else {
                continue;
            };

            if let Some(old_pos) = chunk_ref
                .spawned_mesh3d_entities
                .iter()
                .position(|s| s.item_idx == item_idx && s.lod_idx == cur_lod)
            {
                if let Some(updated_vr) = build_visibility_range_inner(
                    cur_lod as usize,
                    lod_count,
                    &lod_distances,
                    is_transparent,
                    config.mesh3d_lod_scale,
                    hard_cull_dist,
                    false,
                ) {
                    let old_ent = chunk_ref.spawned_mesh3d_entities[old_pos].entity;
                    chunk_ref.spawned_mesh3d_entities[old_pos].vis_range = updated_vr.clone();
                    commands.entity(old_ent).insert(updated_vr);
                } else {
                    let removed = chunk_ref.spawned_mesh3d_entities.swap_remove(old_pos);
                    commands.entity(removed.entity).despawn();
                }
            }

            let net_gain = new_entry.tri_count.saturating_sub(cur_tris);
            let net_loss = cur_tris.saturating_sub(new_entry.tri_count);
            chunk_ref.estimated_mesh3d_tris = chunk_ref
                .estimated_mesh3d_tris
                .saturating_add(net_gain)
                .saturating_sub(net_loss);
            est_active_m3d_tris = est_active_m3d_tris
                .saturating_add(net_gain)
                .saturating_sub(net_loss);
            chunk_ref.spawned_mesh3d_entities.push(new_entry);
            upgrades_remaining -= 1;
        }
    }
}

/// 根据给定的距离数组为第 `lod_idx` 级网格构造 Bevy `VisibilityRange`；
/// 若受 `hard_cull_dist` 硬上限截断导致该 LOD 级完全不可见，则返回 `None` 跳过实体生成。
fn build_visibility_range(
    lod_idx: usize,
    lod_count: usize,
    lod_distances: &[f32],
    is_transparent: bool,
    lod_scale: f32,
    hard_cull_dist: Option<f32>,
) -> Option<VisibilityRange> {
    build_visibility_range_inner(
        lod_idx,
        lod_count,
        lod_distances,
        is_transparent,
        lod_scale,
        hard_cull_dist,
        false,
    )
}

fn build_visibility_range_inner(
    lod_idx: usize,
    lod_count: usize,
    lod_distances: &[f32],
    is_transparent: bool,
    lod_scale: f32,
    hard_cull_dist: Option<f32>,
    force_zero_start: bool,
) -> Option<VisibilityRange> {
    let effective_scale = if is_transparent {
        1.0
    } else {
        lod_scale.clamp(0.2, 2.0)
    };
    let cap = hard_cull_dist.filter(|d| *d > 0.0).map(|d| d.max(1.0));
    // 辅助函数：读取第 idx 级距离上限；若配置数量少于 LOD 级数则按 2.5 倍递推
    let dist_at = |idx: usize| -> f32 {
        let base_d = if let Some(&d) = lod_distances.get(idx) {
            d.max(0.5)
        } else {
            let last = lod_distances.last().copied().unwrap_or(20.0);
            let extra = (idx + 1 - lod_distances.len()) as i32;
            last * 2.5f32.powi(extra)
        };
        (base_d * effective_scale).max(0.5)
    };

    // 半透明件或单级 LOD 使用无 Dither 的硬切换/剔除，避免透明物体出现 Dither 噪点
    if is_transparent || lod_count <= 1 {
        let start = if lod_idx == 0 || force_zero_start {
            0.0
        } else {
            dist_at(lod_idx - 1)
        };
        let raw_end = dist_at(lod_idx).max(start);
        if let Some(c) = cap {
            if start >= c {
                return None;
            }
            let end = raw_end.min(c);
            return Some(VisibilityRange {
                start_margin: start..start,
                end_margin: end..end,
                use_aabb: true,
            });
        }
        return Some(VisibilityRange {
            start_margin: start..start,
            end_margin: raw_end..raw_end,
            use_aabb: true,
        });
    }

    // 多级不透明/AlphaMask 物体使用平滑 Crossfade 过渡带（要求相邻 LOD 边缘区间严格对齐）
    let mut start_margin = if lod_idx == 0 || force_zero_start {
        0.0..0.0
    } else {
        let prev_d = dist_at(lod_idx - 1);
        let half_w = (prev_d * 0.08).clamp(0.5, 2.0);
        (prev_d - half_w).max(0.0)..(prev_d + half_w)
    };

    let raw_cur_d = dist_at(lod_idx);
    if let Some(c) = cap {
        if start_margin.start >= c {
            return None;
        }
        start_margin.end = start_margin.end.min(c);
        let cur_d = raw_cur_d.min(c);
        let half_w_end = if cur_d >= c - 0.01 {
            0.0
        } else {
            (cur_d * 0.08).clamp(0.5, 2.0)
        };
        let end_start = (cur_d - half_w_end).max(start_margin.end).min(c);
        let end_end = (cur_d + half_w_end).max(end_start).min(c);
        return Some(VisibilityRange {
            start_margin,
            end_margin: end_start..end_end,
            use_aabb: true,
        });
    }

    let half_w_end = (raw_cur_d * 0.08).clamp(0.5, 2.0);
    let end_start = (raw_cur_d - half_w_end).max(start_margin.end);
    let end_end = (raw_cur_d + half_w_end).max(end_start);

    Some(VisibilityRange {
        start_margin,
        end_margin: end_start..end_end,
        use_aabb: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_decoupling_protects_detail_pool_from_base() {
        const MB: u64 = 1024 * 1024;
        // 2000MB reserve * 0.58 = 1160MB disk cap; 45% detail reserve = 522MB -> Base keeps >= 638MB
        let (base_cap, detail_cap, enabled) =
            compute_effective_meshlet_budgets(700 * MB, 460 * MB, 1160 * MB, 700 * MB);
        assert_eq!(base_cap, 700 * MB);
        assert_eq!(detail_cap, 460 * MB);
        assert!(enabled);

        // base_cfg + detail_cfg > total_cap 时，Detail 最多预留 45%，Base 至少保有 55% 避免远景主建筑消失
        let (base_cap2, detail_cap2, enabled2) =
            compute_effective_meshlet_budgets(1000 * MB, 900 * MB, 1000 * MB, 550 * MB);
        assert_eq!(base_cap2, 550 * MB);
        assert_eq!(detail_cap2, 450 * MB);
        assert!(enabled2);

        // 当 base_resident >= total_cap 时，effective_detail == 0 且 budget_enabled == true（阻止越界）
        let (_, detail_cap3, enabled3) =
            compute_effective_meshlet_budgets(700 * MB, 460 * MB, 1160 * MB, 1160 * MB);
        assert_eq!(detail_cap3, 0);
        assert!(enabled3);

        let tracker = DetailBudgetTracker {
            budget_bytes: detail_cap3,
            budget_enabled: enabled3,
            ..Default::default()
        };
        assert!(tracker.would_exceed("detail_a.meshlet_mesh", 1024));
    }

    #[test]
    fn visibility_range_scales_opaque_and_enforces_hard_cull() {
        let dists = [10.0, 25.0, 50.0];
        let scaled_opaque = build_visibility_range(0, 3, &dists, false, 0.6, None).unwrap();
        let unscaled_opaque = build_visibility_range(0, 3, &dists, false, 1.0, None).unwrap();
        assert!(scaled_opaque.end_margin.end < unscaled_opaque.end_margin.end);

        let scaled_trans = build_visibility_range(0, 1, &[24.0], true, 0.6, Some(16.0)).unwrap();
        assert_eq!(scaled_trans.end_margin.end, 16.0);

        // 超出 hard_cull_dist 的高 LOD 层级应被直接跳过，不生成冗余实体
        assert!(build_visibility_range(2, 3, &dists, false, 1.0, Some(18.0)).is_none());
        let clamped_lod1 = build_visibility_range(1, 3, &dists, false, 1.0, Some(18.0)).unwrap();
        assert_eq!(clamped_lod1.end_margin.end, 18.0);
    }

    #[test]
    fn classify_stream_tier_respects_explicit_tag_and_size_fallback() {
        assert_eq!(
            classify_stream_tier(
                Some("Landmark"),
                false,
                false,
                "Rock_Small",
                "a.meshlet_mesh",
                "",
                0.8
            ),
            StreamTier::Landmark
        );
        assert_eq!(
            classify_stream_tier(
                None,
                false,
                false,
                "Wall_Main",
                "chunk_0.meshlet_mesh",
                "",
                12.0
            ),
            StreamTier::Landmark
        );
        assert_eq!(
            classify_stream_tier(
                None,
                false,
                false,
                "Pillar_A",
                "chunk_0.meshlet_mesh",
                "",
                5.5
            ),
            StreamTier::Architecture
        );
        assert_eq!(
            classify_stream_tier(
                None,
                false,
                false,
                "Rail_B",
                "chunk_0.meshlet_mesh",
                "",
                2.2
            ),
            StreamTier::Prop
        );
        assert_eq!(
            classify_stream_tier(
                None,
                false,
                false,
                "Pebble",
                "chunk_0.meshlet_mesh",
                "",
                0.9
            ),
            StreamTier::Small
        );
        assert_eq!(
            classify_stream_tier(
                None,
                false,
                false,
                "Vine_01",
                "vine_foliage.meshlet_mesh",
                "MI_Vine",
                5.0
            ),
            StreamTier::FoliageFar
        );
        assert_eq!(
            classify_stream_tier(
                None,
                true,
                true,
                "GlassWindow",
                "glass.mesh3d_lod",
                "",
                8.0
            ),
            StreamTier::FoliageNear
        );
    }

    #[test]
    fn awning_foliage_meshlet_promoted_to_landmark() {
        assert_eq!(
            classify_stream_tier(
                None,
                false,
                false,
                "SM_Awning_Span",
                "meshes/zorah_textured_public.v1_mesh_254_prim_0_foliage.meshlet_mesh",
                "M_Tarp_Awning_A1",
                15.2
            ),
            StreamTier::Landmark
        );
    }

    #[test]
    fn placeholder_double_sided_foliage_meshlet_rescued_to_architecture() {
        assert_eq!(
            classify_stream_tier(
                None,
                false,
                false,
                "SM_Courtyard_2thFloor_A1_1__i0",
                "meshes/zorah_mesh_363_prim_0_foliage.meshlet_mesh",
                "Placeholder_a059",
                7.6
            ),
            StreamTier::Architecture
        );
    }

    #[test]
    fn eviction_order_protects_landmark_and_evicts_small_before_arch() {
        let items = [
            (1u32, StreamTier::Landmark, 120.0, false, false),
            (2u32, StreamTier::Architecture, 70.0, false, false),
            (3u32, StreamTier::Prop, 25.0, false, false),
            (4u32, StreamTier::Small, 15.0, false, false),
            (5u32, StreamTier::FoliageNear, 12.0, false, false),
        ];
        let order = eligible_eviction_order(&items, StreamTier::Architecture, 65.0, false, false);
        assert!(!order.contains(&1));
        assert_eq!(order, vec![5, 4]);
    }

    #[test]
    fn monotonic_eviction_order_has_no_ping_pong_cycle() {
        let items_for_prop = [
            (1u32, StreamTier::Landmark, 120.0, false, false),
            (2u32, StreamTier::Architecture, 65.0, false, false),
            (3u32, StreamTier::Architecture, 15.0, false, false),
        ];
        // 近景 5m Prop(score=43) 可以淘汰 65m Arch(score=65 > 49)
        let order_prop =
            eligible_eviction_order(&items_for_prop, StreamTier::Prop, 5.0, false, false);
        assert_eq!(order_prop, vec![2]);

        // 反之 65m Arch(score=65) 绝不能反手淘汰 5m Prop(score=43) -> 数学上杜绝互踢死循环
        let items_for_arch = [(10u32, StreamTier::Prop, 5.0, false, false)];
        let order_arch =
            eligible_eviction_order(&items_for_arch, StreamTier::Architecture, 65.0, false, false);
        assert!(order_arch.is_empty());
    }

    #[test]
    fn three_stage_far_material_hysteresis_transitions() {
        let cfg = StreamingConfig::default(); // far=45, color=75, +10m hysteresis
        assert_eq!(
            resolve_chunk_material_level(StreamTier::Prop, 100.0, &cfg, FarMaterialMode::Full, true),
            FarMaterialMode::Full
        );
        // 首次激活直接按距离落入三段之一
        assert_eq!(
            resolve_chunk_material_level(StreamTier::Architecture, 30.0, &cfg, FarMaterialMode::Full, true),
            FarMaterialMode::Full
        );
        assert_eq!(
            resolve_chunk_material_level(StreamTier::Architecture, 60.0, &cfg, FarMaterialMode::Full, true),
            FarMaterialMode::AlbedoOnly
        );
        assert_eq!(
            resolve_chunk_material_level(StreamTier::Landmark, 90.0, &cfg, FarMaterialMode::Full, true),
            FarMaterialMode::ColorOnly
        );
        // 滞后防抖切换
        assert_eq!(
            resolve_chunk_material_level(StreamTier::Architecture, 50.0, &cfg, FarMaterialMode::Full, false),
            FarMaterialMode::Full
        );
        assert_eq!(
            resolve_chunk_material_level(StreamTier::Architecture, 56.0, &cfg, FarMaterialMode::Full, false),
            FarMaterialMode::AlbedoOnly
        );
        assert_eq!(
            resolve_chunk_material_level(StreamTier::Architecture, 86.0, &cfg, FarMaterialMode::AlbedoOnly, false),
            FarMaterialMode::ColorOnly
        );
        assert_eq!(
            resolve_chunk_material_level(StreamTier::Architecture, 74.0, &cfg, FarMaterialMode::ColorOnly, false),
            FarMaterialMode::AlbedoOnly
        );
        assert_eq!(
            resolve_chunk_material_level(StreamTier::Architecture, 44.0, &cfg, FarMaterialMode::AlbedoOnly, false),
            FarMaterialMode::Full
        );
    }

    #[test]
    fn planar_distance_includes_high_overhead_dome() {
        let cam = Vec3::new(-36.0, 5.0, 0.0);
        let dome_min = Vec3::new(-38.0, 22.0, -2.0);
        let dome_max = Vec3::new(-34.0, 25.0, 2.0);
        let eff = distance_to_aabb_planar(cam, dome_min, dome_max, 0.30);
        assert!(eff < 6.0, "17m overhead dome should have weighted dist < 6m, got {eff}");
    }

    #[test]
    fn detail_view_priority_evicts_behind_camera_for_closeup() {
        let cam_pos = Vec3::ZERO;
        let cam_fwd = Vec3::NEG_Z;
        let (front_eff, front_behind) =
            compute_detail_view_distance(1.5, cam_pos, cam_fwd, Vec3::new(0.0, 0.0, -2.0), false);
        let (back_eff, back_behind) =
            compute_detail_view_distance(8.0, cam_pos, cam_fwd, Vec3::new(0.0, 0.0, 8.0), false);
        assert!(!front_behind);
        assert!(back_behind);
        assert!(front_eff < 1.0);
        assert!(back_eff > 30.0);
        assert!(back_eff > front_eff + 3.0);
    }

    #[test]
    fn detail_priority_favors_large_overhead_dome_over_small_floor_trim() {
        let dome_prio =
            detail_priority_score(12.0, 1200.0, StreamTier::Landmark, false, 2 * 1024 * 1024);
        let trim_prio =
            detail_priority_score(4.0, 1.2, StreamTier::Small, false, 512 * 1024);
        assert!(
            trim_prio > dome_prio * 1.18 + 0.6,
            "60m overhead dome ({dome_prio:.2}) should outrank small floor trim ({trim_prio:.2})"
        );
    }

    #[test]
    fn detail_closeup_in_frustum_beats_behind_camera_major_arch() {
        let cam_pos = Vec3::ZERO;
        let cam_fwd = Vec3::NEG_Z;
        let (front_eff, front_behind) = compute_detail_view_distance(
            2.5,
            cam_pos,
            cam_fwd,
            Vec3::new(0.0, 0.0, -3.0),
            false,
        );
        let (back_eff, back_behind) = compute_detail_view_distance(
            8.0,
            cam_pos,
            cam_fwd,
            Vec3::new(0.0, 0.0, 10.0),
            true,
        );
        assert!(!front_behind);
        assert!(back_behind);
        let front_prio = detail_priority_score(
            front_eff,
            4.0,
            StreamTier::Architecture,
            false,
            1024 * 1024,
        );
        let back_prio = detail_priority_score(
            back_eff,
            2500.0,
            StreamTier::Landmark,
            false,
            2 * 1024 * 1024,
        );
        assert!(
            back_prio > front_prio * 1.05 + 0.05,
            "front closeup ({front_prio:.2}) must evict behind-camera landmark ({back_prio:.2})"
        );
    }

    #[test]
    fn room_occlusion_hides_courtyard_when_deep_in_throne_room_but_keeps_portal_view() {
        let room = OcclusionRoom {
            name: "ThroneRoom".to_string(),
            bounds_min: Vec3::new(-62.0, -2.0, -24.0),
            bounds_max: Vec3::new(-18.5, 45.0, 24.0),
            portals: vec![(Vec3::new(-19.5, 0.0, -7.0), Vec3::new(-14.0, 12.0, 7.0))],
        };
        let deep_cam = Vec3::new(-38.0, 5.0, 0.0);
        // 在大殿内部回头看/看向西侧宝座，外部中庭 (+40, 2, 0) 应被遮挡隐藏
        assert!(evaluate_room_occlusion(
            deep_cam,
            Vec3::NEG_X,
            &room,
            Vec3::new(30.0, 0.0, -8.0),
            Vec3::new(45.0, 12.0, 8.0)
        ));
        // 大殿本身内部或紧邻外墙 (+/- 4.5m) 永不被隐藏
        assert!(!evaluate_room_occlusion(
            deep_cam,
            Vec3::NEG_X,
            &room,
            Vec3::new(-45.0, 0.0, -10.0),
            Vec3::new(-30.0, 30.0, 10.0)
        ));
        // 走到东侧正门附近且面向中庭方向 (+X)，门外视野区不得误剔
        let door_cam = Vec3::new(-22.0, 3.0, 0.0);
        assert!(!evaluate_room_occlusion(
            door_cam,
            Vec3::X,
            &room,
            Vec3::new(10.0, 0.0, -6.0),
            Vec3::new(20.0, 10.0, 6.0)
        ));
    }

    #[test]
    fn stream_priority_matches_eviction_order_no_same_frame_self_evict() {
        let cam_pos = Vec3::ZERO;
        let cam_fwd = Vec3::NEG_Z;
        // 正前方 25m Arch vs 身后 12m Arch
        let front_vd = chunk_view_distance(
            25.0,
            cam_pos,
            cam_fwd,
            Vec3::new(-2.0, -2.0, -27.0),
            Vec3::new(2.0, 2.0, -23.0),
            true,
            24.0,
        );
        let back_vd = chunk_view_distance(
            12.0,
            cam_pos,
            cam_fwd,
            Vec3::new(-2.0, -2.0, 10.0),
            Vec3::new(2.0, 2.0, 14.0),
            true,
            24.0,
        );
        assert!((front_vd - 25.0).abs() < 1e-4);
        assert!((back_vd - 36.0).abs() < 1e-4);

        let front_prio = chunk_stream_priority(StreamTier::Architecture, front_vd, false, false);
        let back_prio = chunk_stream_priority(StreamTier::Architecture, back_vd, false, false);
        // 正前方 Arch 排在身后 Arch 之前先激活/生成
        assert!(front_prio < back_prio);

        // 同帧轮到身后 Arch 时，绝不能反手淘汰已加载的正前方 Arch
        let loaded = [(1u32, StreamTier::Architecture, front_vd, false, false)];
        let evict = eligible_eviction_order(&loaded, StreamTier::Architecture, back_vd, false, false);
        assert!(evict.is_empty());
    }

    #[test]
    fn massive_low_budget_math_preserves_820mb_base_and_450mb_detail() {
        let mib = 1024 * 1024u64;
        let total_cap = (2200 * 58 / 100) * mib; // 1276 MiB
        let (eff_base, eff_detail, _) =
            compute_effective_meshlet_budgets(820 * mib, 450 * mib, total_cap, 0);
        assert_eq!(eff_base, 820 * mib);
        assert_eq!(eff_detail, 450 * mib);
    }

    #[test]
    fn budget_admission_gate_blocks_idle_cooldown_thrashing() {
        let mib = 1024 * 1024u64;
        // Base 820/820MB 满载，且已载入最低优块评分仅 70，当前候选评分 72 -> 无合法可踢对象，禁止激活
        assert!(!can_admit_chunk_under_budget(
            true,
            820 * mib,
            820 * mib,
            true,
            2 * mib,
            72.0,
            Some(70.0),
        ));
        // 若存在评分 95 的可踢远景块 (95 > 72 + 6)，允许准入
        assert!(can_admit_chunk_under_budget(
            true,
            820 * mib,
            820 * mib,
            true,
            2 * mib,
            72.0,
            Some(95.0),
        ));
        // 无需新增资产字节（纯共享句柄复用）永远允许激活
        assert!(can_admit_chunk_under_budget(
            true,
            820 * mib,
            820 * mib,
            false,
            0,
            72.0,
            None,
        ));
    }

    #[test]
    fn indoor_props_protected_from_exterior_arch_eviction() {
        // 室内 9m Prop(view=9+10=19, ext=false) -> score = 38 + 19 = 57
        // 室内 9m Small(view=9+10=19, ext=false) -> score = 72 + 19 = 91
        // 室外 60m Arch(ext=true) -> score = 0 + 60 + 65 = 125
        let indoor_loaded = [
            (1u32, StreamTier::Prop, 19.0, false, false),
            (2u32, StreamTier::Small, 19.0, false, false),
        ];
        // 室外可见 60m Arch 绝不能淘汰室内 9m Prop/Small
        let evict_for_ext_arch = eligible_eviction_order(
            &indoor_loaded,
            StreamTier::Architecture,
            60.0,
            false,
            true,
        );
        assert!(
            evict_for_ext_arch.is_empty(),
            "exterior 60m Arch must not evict indoor 9m Prop/Small, got {evict_for_ext_arch:?}"
        );
    }

    #[test]
    fn portal_occlusion_culls_side_exterior_even_near_doorway() {
        let room = OcclusionRoom {
            name: "ThroneRoom".to_string(),
            bounds_min: Vec3::new(-62.0, -2.0, -24.0),
            bounds_max: Vec3::new(-18.5, 45.0, 24.0),
            portals: vec![(Vec3::new(-19.5, 0.0, -7.0), Vec3::new(-14.0, 12.0, 7.0))],
        };
        // 站在距门洞 4m 处面向门口，门外两侧斜后方墙外区块 (-10, 0, 35) 应保持被遮挡
        let near_door = Vec3::new(-23.5, 3.0, 0.0);
        assert!(evaluate_room_occlusion(
            near_door,
            Vec3::X,
            &room,
            Vec3::new(-12.0, 0.0, 32.0),
            Vec3::new(-4.0, 10.0, 40.0),
        ));
        // 正对门洞的中庭区块则正常放行
        assert!(!evaluate_room_occlusion(
            near_door,
            Vec3::X,
            &room,
            Vec3::new(15.0, 0.0, -6.0),
            Vec3::new(25.0, 10.0, 6.0),
        ));
    }

    #[test]
    fn hlod_transition_atomic_switch_and_eviction_fallback() {
        let sw = 36.0;
        assert_eq!(
            evaluate_hlod_transition(HlodState::ShowingHlod, 80.0, sw, false, false, true, true, false),
            HlodState::ShowingHlod
        );
        assert_eq!(
            evaluate_hlod_transition(HlodState::ShowingHlod, 39.0, sw, false, false, false, true, false),
            HlodState::PreloadingChildren
        );
        assert_eq!(
            evaluate_hlod_transition(HlodState::PreloadingChildren, 28.0, sw, false, false, false, true, false),
            HlodState::PreloadingChildren
        );
        assert_eq!(
            evaluate_hlod_transition(HlodState::PreloadingChildren, 28.0, sw, true, false, false, false, false),
            HlodState::ShowingChildren
        );
        assert_eq!(
            evaluate_hlod_transition(HlodState::ShowingChildren, 40.0, sw, true, false, false, false, false),
            HlodState::ShowingChildren
        );
        // 贴脸防死锁：相机极近且部分核心子块已就绪，即使边缘 1 块未齐也必须让出实体可见性
        assert_eq!(
            evaluate_hlod_transition(HlodState::PreloadingChildren, 6.0, sw, false, true, false, true, false),
            HlodState::ShowingChildren
        );
        assert_eq!(
            evaluate_hlod_transition(HlodState::ShowingChildren, 6.0, sw, false, true, false, true, false),
            HlodState::ShowingChildren
        );
        // 远距子块淘汰或拉远 >= switch + 6m -> 回退 ShowingHlod
        assert_eq!(
            evaluate_hlod_transition(HlodState::ShowingChildren, 32.0, sw, false, false, false, true, false),
            HlodState::ShowingHlod
        );
        assert_eq!(
            evaluate_hlod_transition(HlodState::ShowingChildren, 43.0, sw, true, false, false, false, false),
            HlodState::ShowingHlod
        );
        assert_eq!(
            evaluate_hlod_transition(HlodState::ShowingHlod, 80.0, sw, false, false, true, true, true),
            HlodState::HiddenByRoom
        );
    }

    #[test]
    fn close_range_props_and_smalls_beat_far_hlod_covered_arch() {
        let loaded = [(1u32, StreamTier::Architecture, 30.0, false, false)];
        let evict_for_near_prop =
            eligible_eviction_order(&loaded, StreamTier::Prop, 6.0, false, false);
        assert_eq!(evict_for_near_prop, vec![1u32]);
        let evict_for_near_small =
            eligible_eviction_order(&loaded, StreamTier::Small, 6.0, false, false);
        assert_eq!(evict_for_near_small, vec![1u32]);

        let near_arch = chunk_stream_priority(StreamTier::Architecture, 6.0, false, false);
        let near_prop = chunk_stream_priority(StreamTier::Prop, 6.0, false, false);
        let near_small = chunk_stream_priority(StreamTier::Small, 6.0, false, false);
        assert!(near_arch < near_prop && near_prop < near_small);
    }

    #[test]
    fn detail_priority_favors_compact_walls_over_bloated_ornate_grates() {
        let wall_prio =
            detail_priority_score(4.0, 40.0, StreamTier::Architecture, false, 650 * 1024);
        let grate_prio = detail_priority_score(
            4.0,
            40.0,
            StreamTier::Architecture,
            false,
            14 * 1024 * 1024,
        );
        assert!(
            grate_prio > wall_prio * 1.18 + 0.6,
            "0.65MiB wall ({wall_prio:.2}) should outrank 14MiB ornate grate ({grate_prio:.2})"
        );
    }

    #[test]
    fn reclaimable_bytes_ignores_shared_handles_and_counts_unique_handles() {
        const MIB: u64 = 1024 * 1024;
        let mut budget = MeshletBudgetTracker::default();
        budget.retain_asset("unique_a.meshlet_mesh", 4 * MIB);
        budget.retain_asset("shared_b.meshlet_mesh", 8 * MIB);
        budget.retain_asset("shared_b.meshlet_mesh", 8 * MIB);

        let handles_shared_only = ["shared_b.meshlet_mesh"];
        assert_eq!(
            reclaimable_bytes_for_handles(handles_shared_only.into_iter(), &budget),
            0
        );

        let handles_mixed = ["unique_a.meshlet_mesh", "shared_b.meshlet_mesh"];
        assert_eq!(
            reclaimable_bytes_for_handles(handles_mixed.into_iter(), &budget),
            4 * MIB
        );
    }

    #[test]
    fn detail_closeup_heavy_wall_in_frustum_beats_peripheral_prop() {
        let cam_pos = Vec3::ZERO;
        let cam_fwd = Vec3::NEG_Z;
        let (wall_eff, wall_behind) = compute_detail_view_distance(
            3.0,
            cam_pos,
            cam_fwd,
            Vec3::new(0.0, 2.0, -3.5),
            false,
        );
        let (stair_eff, stair_behind) = compute_detail_view_distance(
            2.5,
            cam_pos,
            cam_fwd,
            Vec3::new(0.0, 0.5, -2.5),
            false,
        );
        let (periph_eff, _) = compute_detail_view_distance(
            8.0,
            cam_pos,
            cam_fwd,
            Vec3::new(8.0, 0.0, -2.0),
            false,
        );
        let (back_eff, back_behind) = compute_detail_view_distance(
            8.0,
            cam_pos,
            cam_fwd,
            Vec3::new(0.0, 2.0, 8.0),
            true,
        );
        assert!(!wall_behind && !stair_behind && back_behind);

        let wall_prio = detail_priority_score(
            wall_eff,
            24.0,
            StreamTier::Architecture,
            false,
            (12.7 * 1024.0 * 1024.0) as u64,
        );
        let stair_prio = detail_priority_score(
            stair_eff,
            30.0,
            StreamTier::Architecture,
            false,
            (40.5 * 1024.0 * 1024.0) as u64,
        );
        let periph_prio = detail_priority_score(
            periph_eff,
            4.0,
            StreamTier::Prop,
            false,
            800 * 1024,
        );
        let back_prio = detail_priority_score(
            back_eff,
            100.0,
            StreamTier::Landmark,
            false,
            2 * 1024 * 1024,
        );

        assert!(
            periph_prio > wall_prio * 1.05 + 0.05 && back_prio > wall_prio * 1.05 + 0.05,
            "12.7MiB front wall ({wall_prio:.2}) must outrank peripheral prop ({periph_prio:.2}) and behind arch ({back_prio:.2})"
        );
        assert!(
            periph_prio > stair_prio * 1.05 + 0.05 && back_prio > stair_prio * 1.05 + 0.05,
            "40.5MiB front stair ({stair_prio:.2}) must outrank peripheral prop ({periph_prio:.2}) and behind arch ({back_prio:.2})"
        );
    }

    #[test]
    fn mesh3d_start_lod_skips_heavy_lod0_under_budget() {
        let heavy_counts = [12_000, 4_200, 1_100];
        assert_eq!(select_mesh3d_start_lod(450_000, 0, &heavy_counts, false, 3.0), 1);
        assert_eq!(select_mesh3d_start_lod(450_000, 400_000, &heavy_counts, false, 3.0), 2);
        // 超高面透明灌木平稳降到 LOD1/LOD2，避免整片卸载闪烁；轻量化透明花丛保持 LOD0
        assert_eq!(select_mesh3d_start_lod(450_000, 0, &heavy_counts, true, 3.0), 1);
        assert_eq!(select_mesh3d_start_lod(450_000, 400_000, &heavy_counts, true, 3.0), 2);

        let light_counts = [1_000, 400, 150];
        assert_eq!(select_mesh3d_start_lod(450_000, 400_000, &light_counts, true, 3.0), 0);
        assert_eq!(select_mesh3d_start_lod(450_000, 400_000, &light_counts, false, 3.0), 0);

        let monster_counts = [200_000, 80_000, 30_000];
        assert_eq!(select_mesh3d_start_lod(680_000, 0, &monster_counts, false, 1.0), 2);
        let heavy_bush_counts = [50_000, 20_000, 7_500];
        assert_eq!(select_mesh3d_start_lod(680_000, 0, &heavy_bush_counts, false, 2.0), 1);
        assert_eq!(select_mesh3d_start_lod(680_000, 0, &heavy_bush_counts, false, 6.0), 1);
        assert_eq!(select_mesh3d_start_lod(680_000, 0, &heavy_bush_counts, false, 10.0), 2);
        assert_eq!(select_mesh3d_start_lod(680_000, 600_000, &heavy_bush_counts, false, 6.0), 2);
    }

    #[test]
    fn transparent_visibility_range_respects_force_zero_start() {
        let vr = build_visibility_range_inner(1, 2, &[18.0, 30.0], true, 0.55, Some(14.0), true)
            .expect("promoted transparent LOD1 must stay visible near camera");
        assert_eq!(vr.start_margin, 0.0..0.0);
        assert_eq!(vr.end_margin, 14.0..14.0);
    }

    #[test]
    fn stationary_detail_burst_rate_and_motion_throttle() {
        assert_eq!(compute_motion_adaptive_detail_upgrades(4, 8.0, 0.0), 3);
        assert_eq!(compute_motion_adaptive_detail_upgrades(4, 1.0, 0.0), 4);
        assert_eq!(compute_motion_adaptive_detail_upgrades(4, 0.1, 0.5), 12);
        assert_eq!(compute_motion_adaptive_detail_upgrades(0, 0.0, 1.0), 0);
    }

    #[test]
    fn hlod_covered_idle_landmark_can_be_evicted_for_approaching_arch() {
        // 1: 远景已被 HLOD 接管隐藏的 Landmark（hlod_covered_idle = true）应允许被淘汰腾空间
        // 2: 未被 HLOD 覆盖的可见 Landmark（hlod_covered_idle = false）仍受永久保护
        let items = [
            (1u32, StreamTier::Landmark, 70.0, false, false, true),
            (2u32, StreamTier::Landmark, 45.0, false, false, false),
        ];
        let order = eligible_eviction_order_with_hlod(
            &items,
            StreamTier::Architecture,
            25.0,
            false,
            false,
        );
        assert_eq!(order, vec![1u32]);
    }

    #[test]
    fn hlod_view_distances_shrink_behind_camera_and_keep_forward_full() {
        let cam_pos = Vec3::ZERO;
        let cam_fwd = Vec3::NEG_Z;
        let (fwd_sw, fwd_pre) = compute_hlod_view_distances(
            24.0,
            30.0,
            cam_pos,
            cam_fwd,
            Vec3::new(-4.0, -4.0, -28.0),
            Vec3::new(4.0, 4.0, -20.0),
            true,
        );
        assert!((fwd_sw - 30.0).abs() < 1e-4);
        assert!((fwd_pre - 40.0).abs() < 1e-4);

        // 360° 18m 近身保护环：14m 处即便在相机背后也保持完整切换距离
        let (near_back_sw, near_back_pre) = compute_hlod_view_distances(
            14.0,
            30.0,
            cam_pos,
            cam_fwd,
            Vec3::new(-4.0, -4.0, 10.0),
            Vec3::new(4.0, 4.0, 18.0),
            true,
        );
        assert!((near_back_sw - 30.0).abs() < 1e-4);
        assert!((near_back_pre - 40.0).abs() < 1e-4);

        // 30m 背后远景温和收敛至 < 24m
        let (far_back_sw, far_back_pre) = compute_hlod_view_distances(
            30.0,
            30.0,
            cam_pos,
            cam_fwd,
            Vec3::new(-4.0, -4.0, 26.0),
            Vec3::new(4.0, 4.0, 34.0),
            true,
        );
        assert!(far_back_sw < 24.0 && far_back_sw >= 18.0, "got {far_back_sw}");
        assert!(far_back_pre < 30.0, "got {far_back_pre}");
    }

    #[test]
    fn hlod_preload_cap_focuses_budget_on_closest_two_clusters() {
        let cands = [
            (1u32, 22.0, 38.0),
            (2u32, 16.0, 16.0),
            (3u32, 6.0, 6.0),
            (4u32, 19.0, 19.0),
            (5u32, 24.0, 24.0),
        ];
        let selected = select_hlod_preload_batch(&cands, 2);
        // 贴脸 6m (#3) 无条件放行，外加视锥最近的两个中远距集群 (#2, #4)
        assert_eq!(selected, vec![3u32, 2u32, 4u32]);
    }

    #[test]
    fn detail_surface_closeup_pillar_at_screen_edge_beats_midground_ornament() {
        let cam_pos = Vec3::ZERO;
        let cam_fwd = Vec3::NEG_Z;
        // 右侧边缘大石柱：表面距相机 1.5m，但整柱中心位于侧上方 (dot ~ 0.1)
        let pillar_center = Vec3::new(3.5, 4.0, -0.55);
        let (pillar_eff, pillar_behind) =
            compute_detail_view_distance(1.5, cam_pos, cam_fwd, pillar_center, true);
        assert!(!pillar_behind);
        let pillar_prio = detail_priority_score(
            pillar_eff,
            60.0,
            StreamTier::Architecture,
            false,
            12 * 1024 * 1024,
        );

        // 中景 7m 正前方 0.8MB 小雕花装饰
        let (ornament_eff, _) = compute_detail_view_distance(
            7.0,
            cam_pos,
            cam_fwd,
            Vec3::new(0.0, 0.0, -7.0),
            false,
        );
        let ornament_prio = detail_priority_score(
            ornament_eff,
            12.0,
            StreamTier::Prop,
            false,
            800 * 1024,
        );
        assert!(
            pillar_prio < ornament_prio,
            "1.5m screen-edge 12MB pillar ({pillar_prio:.3}) must outrank 7m 0.8MB ornament ({ornament_prio:.3})"
        );
    }

    #[test]
    fn outdoor_room_occlusion_hides_interior_and_behind_targets_keeps_facade() {
        let room = OcclusionRoom {
            name: "ThroneRoom".to_string(),
            bounds_min: Vec3::new(-62.0, -2.0, -24.0),
            bounds_max: Vec3::new(-18.5, 45.0, 24.0),
            portals: vec![(Vec3::new(-19.5, 0.0, -7.0), Vec3::new(-14.0, 12.0, 7.0))],
        };
        // 人站在中庭看花园，背对 ThroneRoom
        let cam_pos = Vec3::new(10.0, 3.0, 0.0);
        let cam_fwd = Vec3::X;
        assert!(evaluate_outdoor_room_occlusion(
            cam_pos,
            cam_fwd,
            &room,
            Vec3::new(-50.0, 2.0, -10.0),
            Vec3::new(-30.0, 20.0, 10.0),
        ));
        // 门面外墙不位于 inner 内缩盒内，必须保持可见
        assert!(!evaluate_outdoor_room_occlusion(
            cam_pos,
            cam_fwd,
            &room,
            Vec3::new(-20.0, 0.0, -15.0),
            Vec3::new(-17.0, 25.0, 15.0),
        ));
        // 相机从 ThroneRoom 外背对中庭看向 -X 时，完全落在 ThroneRoom 后方的远处山坡被遮挡，高尖顶留余量放行
        assert!(evaluate_outdoor_room_occlusion(
            Vec3::new(20.0, 6.0, 0.0),
            Vec3::NEG_X,
            &room,
            Vec3::new(-90.0, 2.0, -8.0),
            Vec3::new(-75.0, 20.0, 8.0),
        ));
        assert!(!evaluate_outdoor_room_occlusion(
            Vec3::new(20.0, 6.0, 0.0),
            Vec3::NEG_X,
            &room,
            Vec3::new(-90.0, 2.0, -8.0),
            Vec3::new(-75.0, 55.0, 8.0),
        ));
    }

    #[test]
    fn foliage_far_detail_scale_and_priority_upgrade_garden_trees() {
        assert!(StreamTier::FoliageFar.detail_distance_scale() > 1.0);
        let tree_prio = detail_priority_score(
            12.0,
            24.0,
            StreamTier::FoliageFar,
            false,
            2 * 1024 * 1024,
        );
        let clutter_prio = detail_priority_score(
            12.0,
            24.0,
            StreamTier::Small,
            false,
            2 * 1024 * 1024,
        );
        assert!(
            tree_prio < clutter_prio,
            "Garden trees/hedges ({tree_prio:.3}) must outrank Small clutter ({clutter_prio:.3})"
        );
    }

    #[test]
    fn outdoor_room_occlusion_preserves_exterior_dome_above_interior_ceiling() {
        let room = OcclusionRoom {
            name: "ThroneRoom".to_string(),
            bounds_min: Vec3::new(-62.0, -2.0, -24.0),
            bounds_max: Vec3::new(-18.5, 45.0, 24.0),
            portals: vec![(Vec3::new(-19.5, 0.0, -7.0), Vec3::new(-14.0, 12.0, 7.0))],
        };
        let cam_pos = Vec3::new(15.0, 4.0, 0.0);
        let cam_fwd = Vec3::NEG_X;
        // 右半穹顶 hlod_grid_-3_-1（顶部 39.0m）必须保持可见，不得被室内核心盒裁掉
        assert!(!evaluate_outdoor_room_occlusion(
            cam_pos,
            cam_fwd,
            &room,
            Vec3::new(-49.9, 1.1, -13.3),
            Vec3::new(-26.9, 39.0, 8.1),
        ));
    }

    #[test]
    fn fallback_eviction_skips_chunks_sharing_only_protected_assets() {
        let mut asset_refs: HashMap<&str, (usize, u64)> = HashMap::new();
        asset_refs.insert("shared_with_landmark.meshlet_mesh", (2, 1_500_000));
        asset_refs.insert("shared_pair_only.meshlet_mesh", (2, 1_000_000));

        // 候选 1 仅持有与 Landmark 共享的资产（ref_cnt=2，但候选集内仅 1 个引用 -> 0 回收），必须过滤掉；
        // 候选 2 与 3 共同持有 shared_pair_only（cand_count=2 >= ref_cnt=2），允许联合释放。
        let candidates: [(u32, &[&str]); 3] = [
            (1, &["shared_with_landmark.meshlet_mesh"]),
            (2, &["shared_pair_only.meshlet_mesh"]),
            (3, &["shared_pair_only.meshlet_mesh"]),
        ];
        let filtered = filter_effective_eviction_candidates(&candidates, &asset_refs);
        assert_eq!(filtered, vec![2, 3]);
    }

    #[test]
    fn hlod_height_scale_staggers_tall_facades_ahead_of_flat_floors() {
        let throne_facade =
            hlod_cluster_height_scale(Vec3::new(-37.9, -0.2, -12.0), Vec3::new(-8.7, 25.0, 15.8));
        let mid_colonnade =
            hlod_cluster_height_scale(Vec3::new(0.0, 0.0, 0.0), Vec3::new(16.0, 10.0, 16.0));
        let flat_floor =
            hlod_cluster_height_scale(Vec3::new(-22.7, -0.9, -17.4), Vec3::new(1.0, 3.1, 5.1));
        assert!((throne_facade - 1.35).abs() < 1e-4);
        assert!((mid_colonnade - 1.12).abs() < 1e-4);
        assert!((flat_floor - 0.85).abs() < 1e-4);
    }
}
