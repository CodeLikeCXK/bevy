//! Chunk 区块级资源流送与 `Mesh3d` 自动 LOD 挂载调度模块
//!
//! 职责：
//! 1. 按 Blender 中设置的 `bevy_chunk`（如 `exterior_main`、`interior_wine`）组织场景单元 `SceneChunk`；
//! 2. 根据相机到区块包围盒（AABB）的距离，异步加载或滞后卸载整个区块的 `.meshlet_mesh` 与 `.mesh3d_lod` 资产；
//! 3. 当 `.mesh3d_lod` 异步加载就绪后，自动为每个 LOD 级别生成 `Mesh3d` 实体并挂载 `VisibilityRange` 组件实现距离切换与远距剔除。

use std::collections::{HashMap, HashSet};

use bevy::{
    camera::visibility::VisibilityRange,
    light::NotShadowCaster,
    pbr::experimental::meshlet::{MeshletMesh, MeshletMesh3d},
    prelude::*,
};

use crate::{
    lod_loader::Mesh3dLodAsset,
    scene_loader::{ChunkMaterialPool, PendingSceneMipmaps},
    vlm::VlmStatus,
};

/// 流送调度配置
#[derive(Resource, Clone)]
pub struct StreamingConfig {
    /// 是否启用按距离动态加载与显存回收（开启 --no-streaming 时设为 false，全部常驻）
    pub enabled: bool,
    /// 进入该距离（米）时开始异步加载区块
    pub load_distance: f32,
    /// 离开超过该距离（米）并持续超过滞后时间后卸载区块并释放句柄
    pub unload_distance: f32,
    /// `Mesh3d_LOD` 植被/半透明独立开始加载距离（米；`<= 0` 时沿用 `load_distance`）
    pub mesh3d_load_distance: f32,
    /// `Mesh3d_LOD` 植被/半透明独立卸载距离（米；`<= 0` 时沿用 `unload_distance`）
    pub mesh3d_unload_distance: f32,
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
    /// 运行期非透明 `Mesh3d` LOD 切换距离缩放因子（0.2..=2.0）
    pub mesh3d_lod_scale: f32,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            load_distance: 45.0,
            unload_distance: 65.0,
            mesh3d_load_distance: 0.0,
            mesh3d_unload_distance: 0.0,
            unload_delay_secs: 5.0,
            max_spawns_per_frame: 8,
            max_mesh3d_spawns_per_frame: 32,
            meshlet_budget_bytes: 1200 * 1024 * 1024,
            total_meshlet_budget_bytes: 0,
            detail_distance: 18.0,
            detail_unload_distance: 28.0,
            detail_budget_bytes: 450 * 1024 * 1024,
            max_detail_upgrades_per_frame: 2,
            mesh3d_lod_scale: 1.0,
        }
    }
}

/// 跨区块去重的 Meshlet 常驻预算追踪器（按唯一 `.meshlet_mesh` 文件大小计数）
#[derive(Resource, Default)]
pub struct MeshletBudgetTracker {
    pub resident_bytes: u64,
    pub budget_bytes: u64,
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
        detail_cfg_bytes.min(total_cap_bytes * 60 / 100)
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
    pub last_state_change: f32,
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
    pub file_size_bytes: u64,
    pub world_center: Vec3,
    pub world_aabb_min: Vec3,
    pub world_aabb_max: Vec3,
    pub importance_score: f32,
}

/// 挂载在已展开的 Mesh3d LOD 实体上的三角面数量元数据（供 HUD 统计，不访问已提取到 RenderWorld 的 Mesh 缓冲）
#[derive(Component, Debug, Clone, Copy)]
pub struct Mesh3dLodTris(pub usize);

/// 区块内的标准 Mesh3d 多级 LOD 渲染项
pub struct ChunkMesh3dItem {
    pub name: String,
    pub asset_path: String,
    pub material_id: u32,
    pub material: Option<Handle<StandardMaterial>>,
    pub transform: Transform,
    pub lod_distances: Vec<f32>,
    /// 半透明件（`MESH3D_TRANS`）禁用 Dither Crossfade，使用硬切换/硬剔除
    pub is_transparent: bool,
    /// 是否向实时光阴影贴图投射阴影（植物/半透明默认关闭以提升集显帧率）
    pub cast_shadows: bool,
    pub lod_asset: Option<Handle<Mesh3dLodAsset>>,
    pub lods_spawned: bool,
}

/// 挂载在每个区块实体上的流送状态组件
#[derive(Component)]
pub struct SceneChunk {
    pub chunk_name: String,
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
    pub spawned_mesh3d_entities: Vec<Entity>,
    pub loaded: bool,
    pub mesh3d_loaded: bool,
    /// 分帧生成 Meshlet 实体的当前游标
    pub pending_meshlet_cursor: usize,
    /// 分帧发起 Mesh3d_LOD 资产异步加载的当前游标
    pub pending_mesh3d_load_cursor: usize,
    pub out_of_range_timer: f32,
    pub mesh3d_out_of_range_timer: f32,
}

pub struct StreamingPlugin;

impl Plugin for StreamingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<StreamingConfig>()
            .init_resource::<MeshletBudgetTracker>()
            .init_resource::<DetailBudgetTracker>()
            .init_resource::<CameraMotionState>()
            .add_systems(
                Update,
                (
                    update_chunk_streaming,
                    update_camera_motion_and_detail_streaming,
                    spawn_ready_mesh3d_lods,
                )
                    .chain(),
            );
    }
}

fn distance_to_aabb(point: Vec3, aabb_min: Vec3, aabb_max: Vec3) -> f32 {
    let clamped = point.clamp(aabb_min, aabb_max);
    point.distance(clamped)
}

#[allow(clippy::too_many_arguments)]
fn acquire_chunk_material(
    acquired: &mut HashMap<u32, Handle<StandardMaterial>>,
    active_ids: &mut HashSet<u32>,
    mat_id: u32,
    preset_material: Option<&Handle<StandardMaterial>>,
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
    let h = material_pool.acquire(mat_id, asset_server, standard_materials, pending_mips);
    acquired.insert(mat_id, h.clone());
    active_ids.insert(mat_id);
    h
}

fn unload_chunk_mesh3ds(
    chunk: &mut SceneChunk,
    commands: &mut Commands,
    material_pool: &mut ChunkMaterialPool,
) {
    for entity in chunk.spawned_mesh3d_entities.drain(..) {
        commands.entity(entity).despawn();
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
    }
    chunk.mesh3d_loaded = false;
    chunk.pending_mesh3d_load_cursor = 0;
    chunk.mesh3d_out_of_range_timer = 0.0;
}

fn unload_chunk(
    chunk: &mut SceneChunk,
    commands: &mut Commands,
    material_pool: &mut ChunkMaterialPool,
    budget: &mut MeshletBudgetTracker,
    detail_tiers: &Query<&MeshletDetailTier>,
    detail_budget: &mut DetailBudgetTracker,
) {
    unload_chunk_mesh3ds(chunk, commands, material_pool);
    for entity in chunk.spawned_entities.drain(..) {
        if let Ok(tier) = detail_tiers.get(entity)
            && tier.detail_handle.is_some()
        {
            detail_budget.release_asset(&tier.detail_path);
        }
        commands.entity(entity).despawn();
    }
    for asset_path in chunk.meshlet_handles.keys() {
        budget.release_asset(asset_path);
    }
    chunk.meshlet_handles.clear();
    chunk.acquired_materials.clear();
    for mat_id in chunk.active_material_ids.drain() {
        material_pool.release(mat_id);
    }
    chunk.loaded = false;
    chunk.pending_meshlet_cursor = 0;
    chunk.out_of_range_timer = 0.0;
}

/// 阶段 1：按相机与区块 AABB 的距离从近到远排序驱动 Chunk 加载、惰性材质获取、Meshlet 预算淘汰与滞后卸载
#[allow(clippy::too_many_arguments)]
fn update_chunk_streaming(
    mut commands: Commands,
    time: Res<Time>,
    config: Res<StreamingConfig>,
    asset_server: Res<AssetServer>,
    meshlet_assets: Res<Assets<MeshletMesh>>,
    mut material_pool: ResMut<ChunkMaterialPool>,
    mut standard_materials: ResMut<Assets<StandardMaterial>>,
    mut pending_mips: ResMut<PendingSceneMipmaps>,
    vlm_status: Res<VlmStatus>,
    mut budget: ResMut<MeshletBudgetTracker>,
    detail_tiers: Query<&MeshletDetailTier>,
    mut detail_budget: ResMut<DetailBudgetTracker>,
    camera_query: Query<&GlobalTransform, With<Camera3d>>,
    mut chunks: Query<(Entity, &mut SceneChunk)>,
    mut inflight_loads: Local<Vec<(AssetId<MeshletMesh>, u64, f32)>>,
) {
    let Some(cam_tf) = camera_query.iter().next() else {
        return;
    };
    let cam_pos = cam_tf.translation();
    let cam_fwd = cam_tf.forward().as_vec3();
    let dt = time.delta_secs();
    let now = time.elapsed_secs();
    let (effective_base_cap, _, _) = compute_effective_meshlet_budgets(
        config.meshlet_budget_bytes,
        config.detail_budget_bytes,
        config.total_meshlet_budget_bytes,
        budget.resident_bytes,
    );
    budget.budget_bytes = effective_base_cap;

    const INFLIGHT_TIMEOUT_SECS: f32 = 15.0;
    inflight_loads.retain(|(id, _, started_at)| {
        if now - *started_at > INFLIGHT_TIMEOUT_SECS {
            return false;
        }
        let still_loading = asset_server.is_managed(*id)
            && !asset_server.is_loaded_with_dependencies(*id)
            && !matches!(
                asset_server.get_load_state(*id),
                Some(bevy::asset::LoadState::Failed(_))
            );
        still_loading || meshlet_assets.contains(*id)
    });
    let mut inflight_bytes: u64 = inflight_loads.iter().map(|(_, sz, _)| *sz).sum();

    // 结合距相机距离与视锥前向加权排序（(Entity, raw_dist, priority)）：镜头前方区块更优先流送
    let mut sorted_chunks: Vec<(Entity, f32, f32)> = chunks
        .iter()
        .map(|(entity, chunk)| {
            let dist = if config.enabled {
                distance_to_aabb(cam_pos, chunk.aabb_min, chunk.aabb_max)
            } else {
                0.0
            };
            let priority = if dist > 1.0 && config.enabled {
                let center = (chunk.aabb_min + chunk.aabb_max) * 0.5;
                let dir = (center - cam_pos).normalize_or_zero();
                let dot = cam_fwd.dot(dir);
                dist + if dot < 0.0 { (-dot) * 12.0 } else { 0.0 }
            } else {
                dist
            };
            (entity, dist, priority)
        })
        .collect();
    sorted_chunks.sort_by(|a, b| a.2.total_cmp(&b.2));

    // Pass A：状态更新（距离激活与滞后卸载；Meshlet 主干与 Mesh3d 植被各自使用独立半径，激活时不预先加载材质与贴图）
    let m3d_load_dist = if config.mesh3d_load_distance > 0.0 {
        config.mesh3d_load_distance
    } else {
        config.load_distance
    };
    let m3d_unload_dist = if config.mesh3d_unload_distance > 0.0 {
        config.mesh3d_unload_distance.max(m3d_load_dist + 4.0)
    } else {
        config.unload_distance.max(m3d_load_dist + 4.0)
    };
    for &(entity, dist, _) in &sorted_chunks {
        let Ok((_, mut chunk)) = chunks.get_mut(entity) else {
            continue;
        };
        if !chunk.loaded && (dist <= config.load_distance || !config.enabled) {
            chunk.out_of_range_timer = 0.0;
            chunk.loaded = true;
            chunk.pending_meshlet_cursor = 0;
            info!(
                "激活区块 '{}' (dist={:.1}m): {} 个 Meshlet, {} 个 Mesh3d_LOD (惰性材质加载)",
                chunk.chunk_name,
                dist,
                chunk.meshlets.len(),
                chunk.mesh3ds.len(),
            );
        }

        if chunk.loaded
            && !chunk.mesh3d_loaded
            && !chunk.mesh3ds.is_empty()
            && (dist <= m3d_load_dist || !config.enabled)
        {
            chunk.mesh3d_out_of_range_timer = 0.0;
            chunk.mesh3d_loaded = true;
            chunk.pending_mesh3d_load_cursor = 0;
            chunk.mesh3d_handles.clear();
            for item in &mut chunk.mesh3ds {
                item.lod_asset = None;
                item.lods_spawned = false;
            }
        }

        if chunk.mesh3d_loaded && config.enabled && dist >= m3d_unload_dist {
            chunk.mesh3d_out_of_range_timer += dt;
            if chunk.mesh3d_out_of_range_timer >= config.unload_delay_secs.min(3.0) {
                unload_chunk_mesh3ds(&mut chunk, &mut commands, &mut material_pool);
            }
        } else {
            chunk.mesh3d_out_of_range_timer = 0.0;
        }

        if chunk.loaded && config.enabled && dist >= config.unload_distance {
            chunk.out_of_range_timer += dt;
            if chunk.out_of_range_timer >= config.unload_delay_secs {
                let chunk_name = chunk.chunk_name.clone();
                unload_chunk(
                    &mut chunk,
                    &mut commands,
                    &mut material_pool,
                    &mut budget,
                    &detail_tiers,
                    &mut detail_budget,
                );
                info!(
                    "已卸载远距区块 '{}' 并释放资源与材质引用 (active_mats={}, budget={:.0}MB)",
                    chunk_name,
                    material_pool.active_material_count(),
                    budget.resident_bytes as f64 / (1024.0 * 1024.0),
                );
            }
        } else {
            chunk.out_of_range_timer = 0.0;
        }
    }

    // Pass B：VLM 正在上传 Atlas 的关键帧暂停 Meshlet 生成，防止同帧并发上传触发 TDR
    let mut spawns_remaining = if vlm_status.uploading {
        0
    } else if config.max_spawns_per_frame == 0 {
        usize::MAX
    } else {
        config.max_spawns_per_frame
    };
    let mut mesh3d_loads_remaining = if vlm_status.uploading {
        0
    } else if config.max_spawns_per_frame == 0 || config.max_mesh3d_spawns_per_frame == 0 {
        usize::MAX
    } else {
        config.max_mesh3d_spawns_per_frame
    };

    // Pass C：按最近距离+前方优先分帧生成 Meshlet 与发起 Mesh3d LOD 加载，并严格执行 Meshlet 预算与单帧/在途字节上限
    const MAX_SPAWN_BYTES_PER_FRAME: u64 = 8 * 1024 * 1024;
    const MAX_INFLIGHT_DISK_BYTES: u64 = 32 * 1024 * 1024;
    let mut spawned_any_this_frame = false;
    let mut bytes_spawned_this_frame = 0u64;
    let mut meshlet_budget_blocked = false;
    for idx in 0..sorted_chunks.len() {
        let (entity, cur_dist, _) = sorted_chunks[idx];

        if !meshlet_budget_blocked && spawns_remaining > 0 {
            loop {
                if spawns_remaining == 0 {
                    break;
                }
                if spawned_any_this_frame && bytes_spawned_this_frame >= MAX_SPAWN_BYTES_PER_FRAME {
                    spawns_remaining = 0;
                    break;
                }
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

                if is_new_unique && inflight_bytes > 0 && inflight_bytes >= MAX_INFLIGHT_DISK_BYTES
                {
                    spawns_remaining = 0;
                    break;
                }

                if needs_budget_evict {
                    for &(far_entity, far_dist, _) in sorted_chunks[(idx + 1)..].iter().rev() {
                        if far_dist <= cur_dist + 4.0 {
                            continue;
                        }
                        if let Ok((_, mut far_chunk)) = chunks.get_mut(far_entity)
                            && far_chunk.loaded
                            && !far_chunk.meshlet_handles.is_empty()
                        {
                            let far_name = far_chunk.chunk_name.clone();
                            unload_chunk(
                                &mut far_chunk,
                                &mut commands,
                                &mut material_pool,
                                &mut budget,
                                &detail_tiers,
                                &mut detail_budget,
                            );
                            info!(
                                "因 Meshlet 预算上限淘汰远区 '{}' (far={:.1}m > cur={:.1}m, resident={:.0}MB)",
                                far_name,
                                far_dist,
                                cur_dist,
                                budget.resident_bytes as f64 / (1024.0 * 1024.0),
                            );
                            if !budget.would_exceed(&req_path, req_size) {
                                break;
                            }
                        }
                    }
                    if budget.would_exceed(&req_path, req_size) {
                        meshlet_budget_blocked = true;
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
                        let h = asset_server.load(&base_path);
                        chunk_ref.meshlet_handles.insert(base_path, h.clone());
                        if truly_new {
                            inflight_loads.push((h.id(), base_size, now));
                            inflight_bytes = inflight_bytes.saturating_add(base_size);
                        }
                        (h, truly_new)
                    };
                let mat_handle = acquire_chunk_material(
                    &mut chunk_ref.acquired_materials,
                    &mut chunk_ref.active_material_ids,
                    mat_id,
                    preset_mat.as_ref(),
                    &mut material_pool,
                    &asset_server,
                    &mut standard_materials,
                    &mut pending_mips,
                );

                let mut entity_cmds = commands.spawn((
                    MeshletMesh3d(handle.clone()),
                    MeshMaterial3d(mat_handle),
                    item_tf,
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
                        last_state_change: 0.0,
                    });
                }
                if !cast_shadows {
                    entity_cmds.insert(NotShadowCaster);
                }
                chunk_ref.spawned_entities.push(entity_cmds.id());
                chunk_ref.pending_meshlet_cursor = cursor + 1;
                spawns_remaining -= 1;
                spawned_any_this_frame = true;
                if is_new_asset {
                    bytes_spawned_this_frame = bytes_spawned_this_frame.saturating_add(base_size);
                }

                if chunk_ref.pending_meshlet_cursor == chunk_ref.meshlets.len() {
                    info!(
                        "区块 '{}' 全部 {} 个 Meshlet 实体已分帧生成完毕 (resident={:.0}MB, mats={})",
                        chunk_ref.chunk_name,
                        chunk_ref.meshlets.len(),
                        budget.resident_bytes as f64 / (1024.0 * 1024.0),
                        material_pool.active_material_count(),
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
                        .or_insert_with(|| asset_server.load(&asset_path))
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

/// 计算带视锥朝向加权的 Detail 等效距离，返回 `(effective_dist, is_behind)`：
/// 相机背后与侧方物体附加大幅距离惩罚，眼前贴脸物体给予高度保护与升格优先级。
fn compute_detail_view_distance(
    raw_dist: f32,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    world_center: Vec3,
) -> (f32, bool) {
    let dir = (world_center - cam_pos).normalize_or_zero();
    let dot = cam_fwd.dot(dir);
    let is_behind = raw_dist > 2.0 && dot < 0.0;
    if raw_dist <= 5.5 && dot >= 0.25 {
        return (raw_dist * 0.45, false);
    }
    let behind_pen = if is_behind { (-dot) * 28.0 } else { 0.0 };
    let side_pen = if raw_dist > 3.5 && dot >= 0.0 && dot < 0.45 {
        (0.45 - dot) * 14.0
    } else {
        0.0
    };
    (raw_dist + behind_pen + side_pen, is_behind)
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
    camera_query: Query<&GlobalTransform, With<Camera3d>>,
    mut tier_query: Query<(Entity, &mut MeshletMesh3d, &mut MeshletDetailTier)>,
) {
    let Some(cam_tf) = camera_query.iter().next() else {
        return;
    };
    let cam_pos = cam_tf.translation();
    let cam_fwd = cam_tf.forward().as_vec3();
    let dt = time.delta_secs().max(1e-4);
    let elapsed = time.elapsed_secs();

    // 1. 指数平滑更新相机线速度与角速度（过滤瞬间传送造成的异常跳变）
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
    motion.prev_pos = Some(cam_pos);
    motion.prev_fwd = Some(cam_fwd);

    // 2. 速度前瞻焦点：冲刺穿厅 2-3s 时提前 ~1.1s 向运动前方预测热点区域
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
    // (entity, eff_dist, is_behind, last_state_change)
    let mut active_candidates: Vec<(Entity, f32, bool, f32)> = Vec::new();
    // (entity, raw_dist, eff_dist, priority, detail_path, detail_size_bytes)
    let mut upgrade_candidates: Vec<(Entity, f32, f32, f32, String, u64)> = Vec::new();

    for (entity, mut m3d, mut tier) in &mut tier_query {
        total_tiers += 1;

        if !tier.is_detail_active
            && let Some(ref h) = tier.detail_handle
            && asset_server.is_loaded_with_dependencies(h.id())
        {
            m3d.0 = h.clone();
            tier.is_detail_active = true;
            tier.last_state_change = elapsed;
        }

        // 同时考量相机当前位置与前瞻焦点，使用 AABB 表面最近距离确保大尺寸墙体/门板贴脸时不被误判为远距
        let d = distance_to_aabb(cam_pos, tier.world_aabb_min, tier.world_aabb_max).min(
            distance_to_aabb(focus, tier.world_aabb_min, tier.world_aabb_max),
        );
        let (eff_dist, is_behind) =
            compute_detail_view_distance(d, cam_pos, cam_fwd, tier.world_center);

        if tier.detail_handle.is_some() {
            if config.enabled
                && d > config.detail_unload_distance
                && (elapsed - tier.last_state_change) >= 2.5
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
                active_candidates.push((entity, eff_dist, is_behind, tier.last_state_change));
            }
        } else if !config.enabled || d <= config.detail_distance {
            let priority = eff_dist / (1.0 + tier.importance_score.sqrt() * 0.10);
            upgrade_candidates.push((
                entity,
                d,
                eff_dist,
                priority,
                tier.detail_path.clone(),
                tier.detail_size_bytes,
            ));
        }
    }

    // 3. 高速甩头暂缓新升格（先保帧率），镜头稳住后按视线优先升格，并允许淘汰背后/视锥外高精细节让位给贴脸前景
    if !vlm_status.uploading
        && motion.angular_vel_dps <= 160.0
        && config.max_detail_upgrades_per_frame > 0
        && !upgrade_candidates.is_empty()
    {
        upgrade_candidates.sort_by(|a, b| a.3.total_cmp(&b.3));
        active_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut upgrades_left = config.max_detail_upgrades_per_frame;
        for (entity, cur_raw_dist, cur_eff_dist, _, req_path, req_size) in upgrade_candidates {
            if upgrades_left == 0 {
                break;
            }
            if detail_budget.would_exceed(&req_path, req_size) {
                let mut scan_idx = 0usize;
                while scan_idx < active_candidates.len() {
                    let (far_entity, far_eff_dist, far_behind, far_changed) =
                        active_candidates[scan_idx];
                    if far_eff_dist <= cur_eff_dist + 3.0 {
                        break;
                    }
                    let min_hold = if cur_raw_dist <= 5.5 && far_behind {
                        0.5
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
}

/// 阶段 2：当 `.mesh3d_lod` 异步加载完成后，惰性获取材质并生成各级 LOD 实体挂载 `VisibilityRange`
#[allow(clippy::too_many_arguments)]
fn spawn_ready_mesh3d_lods(
    mut commands: Commands,
    config: Res<StreamingConfig>,
    vlm_status: Res<VlmStatus>,
    asset_server: Res<AssetServer>,
    lod_assets: Res<Assets<Mesh3dLodAsset>>,
    mut material_pool: ResMut<ChunkMaterialPool>,
    mut standard_materials: ResMut<Assets<StandardMaterial>>,
    mut pending_mips: ResMut<PendingSceneMipmaps>,
    mut chunks: Query<&mut SceneChunk>,
) {
    if vlm_status.uploading {
        return;
    }
    let mut spawns_remaining =
        if config.max_spawns_per_frame == 0 || config.max_mesh3d_spawns_per_frame == 0 {
            usize::MAX
        } else {
            config.max_mesh3d_spawns_per_frame
        };

    for mut chunk in &mut chunks {
        if !chunk.mesh3d_loaded || spawns_remaining == 0 {
            continue;
        }

        let mut newly_spawned = Vec::new();
        let chunk_ref = &mut *chunk;
        for m_idx in 0..chunk_ref.mesh3ds.len() {
            if spawns_remaining == 0 {
                break;
            }
            if chunk_ref.mesh3ds[m_idx].lods_spawned {
                continue;
            }
            let Some(ref handle) = chunk_ref.mesh3ds[m_idx].lod_asset else {
                continue;
            };
            let Some(asset) = lod_assets.get(handle) else {
                continue;
            };

            let mat_id = chunk_ref.mesh3ds[m_idx].material_id;
            let preset_mat = chunk_ref.mesh3ds[m_idx].material.clone();
            let mat_handle = acquire_chunk_material(
                &mut chunk_ref.mesh3d_acquired_materials,
                &mut chunk_ref.mesh3d_active_material_ids,
                mat_id,
                preset_mat.as_ref(),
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
            for (lod_idx, mesh_handle) in asset.lod_meshes.iter().enumerate() {
                let vis_range = build_visibility_range(
                    lod_idx,
                    lod_count,
                    &item.lod_distances,
                    item.is_transparent,
                    config.mesh3d_lod_scale,
                );

                let tri_count = asset.lod_tri_counts.get(lod_idx).copied().unwrap_or(0);
                let mut entity_cmds = commands.spawn((
                    Name::new(format!("{}_LOD{}", item.name, lod_idx)),
                    Mesh3d(mesh_handle.clone()),
                    Mesh3dLodTris(tri_count),
                    MeshMaterial3d(mat_handle.clone()),
                    tf,
                    vis_range,
                ));
                if !item.cast_shadows {
                    entity_cmds.insert(NotShadowCaster);
                }
                newly_spawned.push(entity_cmds.id());
            }
            item.lods_spawned = true;
            spawns_remaining -= 1;
        }

        chunk_ref.spawned_mesh3d_entities.extend(newly_spawned);
    }
}

/// 根据给定的距离数组为第 `lod_idx` 级网格构造 Bevy `VisibilityRange`
fn build_visibility_range(
    lod_idx: usize,
    lod_count: usize,
    lod_distances: &[f32],
    is_transparent: bool,
    lod_scale: f32,
) -> VisibilityRange {
    let effective_scale = if is_transparent {
        1.0
    } else {
        lod_scale.clamp(0.2, 2.0)
    };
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
        let start = if lod_idx == 0 { 0.0 } else { dist_at(lod_idx - 1) };
        let end = dist_at(lod_idx).max(start);
        return VisibilityRange {
            start_margin: start..start,
            end_margin: end..end,
            use_aabb: false,
        };
    }

    // 多级不透明/AlphaMask 物体使用平滑 Crossfade 过渡带（要求相邻 LOD 边缘区间严格对齐）
    let start_margin = if lod_idx == 0 {
        0.0..0.0
    } else {
        let prev_d = dist_at(lod_idx - 1);
        let half_w = (prev_d * 0.08).clamp(0.5, 2.0);
        (prev_d - half_w).max(0.0)..(prev_d + half_w)
    };

    let cur_d = dist_at(lod_idx);
    let half_w_end = (cur_d * 0.08).clamp(0.5, 2.0);
    let end_start = (cur_d - half_w_end).max(start_margin.end);
    let end_end = (cur_d + half_w_end).max(end_start);

    VisibilityRange {
        start_margin,
        end_margin: end_start..end_end,
        use_aabb: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_decoupling_protects_detail_pool_from_base() {
        const MB: u64 = 1024 * 1024;
        // FullZorah: total=1980MB, base=1050MB, detail=850MB
        let (base_cap, detail_cap, enabled) =
            compute_effective_meshlet_budgets(1050 * MB, 850 * MB, 1980 * MB, 1050 * MB);
        assert_eq!(base_cap, 1050 * MB);
        assert_eq!(detail_cap, 850 * MB);
        assert!(enabled);

        // base_cfg + detail_cfg > total_cap 时，Base 自动让渡给 Detail 保护池
        let (base_cap2, detail_cap2, enabled2) =
            compute_effective_meshlet_budgets(1400 * MB, 850 * MB, 1980 * MB, 1130 * MB);
        assert_eq!(base_cap2, 1130 * MB);
        assert_eq!(detail_cap2, 850 * MB);
        assert!(enabled2);

        // 当 base_resident >= total_cap 时，effective_detail == 0 且 budget_enabled == true（阻止越界）
        let (_, detail_cap3, enabled3) =
            compute_effective_meshlet_budgets(1050 * MB, 850 * MB, 1980 * MB, 1980 * MB);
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
    fn visibility_range_scales_opaque_but_not_transparent() {
        let dists = [10.0, 25.0, 50.0];
        let scaled_opaque = build_visibility_range(0, 3, &dists, false, 0.6);
        let unscaled_opaque = build_visibility_range(0, 3, &dists, false, 1.0);
        assert!(scaled_opaque.end_margin.end < unscaled_opaque.end_margin.end);

        let scaled_trans = build_visibility_range(0, 3, &dists, true, 0.6);
        assert_eq!(scaled_trans.end_margin.end, 10.0);
    }

    #[test]
    fn detail_view_priority_evicts_behind_camera_for_closeup() {
        let cam_pos = Vec3::ZERO;
        let cam_fwd = Vec3::NEG_Z;
        let (front_eff, front_behind) =
            compute_detail_view_distance(1.5, cam_pos, cam_fwd, Vec3::new(0.0, 0.0, -2.0));
        let (back_eff, back_behind) =
            compute_detail_view_distance(8.0, cam_pos, cam_fwd, Vec3::new(0.0, 0.0, 8.0));
        assert!(!front_behind);
        assert!(back_behind);
        assert!(front_eff < 1.0);
        assert!(back_eff > 30.0);
        assert!(back_eff > front_eff + 3.0);
    }
}
