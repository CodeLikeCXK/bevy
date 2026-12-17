use crate::meshlet::asset::{BvhNode, MeshletAabb, MeshletCullData};

use super::{
    asset::Meshlet,
    persistent_buffer::{PersistentGpuBuffer, PersistentGpuBufferable},
    MeshletMesh,
};
use alloc::sync::Arc;
use bevy_asset::{AssetId, Assets};
use bevy_ecs::{
    resource::Resource,
    system::{Commands, Res, ResMut},
};
use bevy_math::Vec2;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    render_resource::{
        BindingResource, Buffer, BufferAddress, BufferDescriptor, BufferUsages,
        CommandEncoderDescriptor,
    },
    renderer::{RenderAdapterInfo, RenderDevice, RenderQueue},
};
use core::ops::Range;
use core::sync::atomic::{AtomicU32, Ordering};
use tracing::warn;

/// Outcome of requesting GPU buffer allocation/upload for a [`MeshletMesh`] asset.
pub enum MeshletUploadResult {
    Ready(u32, MeshletAabb, u32),
    Deferred,
    Missing,
    Overflowed,
}

/// Manages uploading [`MeshletMesh`] asset data to the GPU.
#[derive(Resource)]
pub struct MeshletMeshManager {
    pub vertex_positions: PersistentGpuBuffer<Arc<[u32]>>,
    pub vertex_normals: PersistentGpuBuffer<Arc<[u32]>>,
    /// Per-vertex packed 2x16-bit normalized UVs relative to each meshlet's `[min_uv, scale]` in `uv_bounds_buffer`.
    pub vertex_uvs: PersistentGpuBuffer<Arc<[u32]>>,
    pub uv_bounds_buffer: Buffer,
    uv_bounds_write_queue: Vec<(Vec<[f32; 4]>, u64)>,
    pub indices: PersistentGpuBuffer<Arc<[u8]>>,
    pub bvh_nodes: PersistentGpuBuffer<Arc<[BvhNode]>>,
    pub meshlets: PersistentGpuBuffer<Arc<[Meshlet]>>,
    pub meshlet_cull_data: PersistentGpuBuffer<Arc<[MeshletCullData]>>,
    meshlet_mesh_slices:
        HashMap<AssetId<MeshletMesh>, ([Range<BufferAddress>; 7], MeshletAabb, u32)>,
    overflowed_assets: HashSet<AssetId<MeshletMesh>>,
}

/// 启动时一次性预留的 GPU 几何缓冲总量（MiB，0 表示不预留、按需逐步扩容）。
static GPU_RESERVE_MB: AtomicU32 = AtomicU32::new(0);

/// 设置 Meshlet 持久 GPU 缓冲的启动预留总量（MiB）。需在渲染世界初始化前调用。
/// 预留可避免运行期逐步扩容时新旧缓冲同时驻留导致的显存峰值（Out of Memory）与单帧卡顿。
pub fn set_meshlet_gpu_reserve_mb(mb: u32) {
    GPU_RESERVE_MB.store(mb, Ordering::Relaxed);
}

pub fn init_meshlet_mesh_manager(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    adapter_info: Option<Res<RenderAdapterInfo>>,
) {
    // 集成显卡（如 Windows ARM64 Adreno DX12）单块 CommittedResource 超过 1 GiB 易触发驱动级 OOM，
    // 在设备初始化阶段收紧单缓冲上限使其可控退避而非崩溃。
    let max_cap = adapter_info
        .as_deref()
        .filter(|info| info.device_type == wgpu_types::DeviceType::IntegratedGpu)
        .map(|_| 1024 * 1024 * 1024u64);
    let uv_bounds_buffer = render_device.create_buffer(&BufferDescriptor {
        label: Some("meshlet_uv_bounds"),
        size: 0,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut manager = MeshletMeshManager {
        vertex_positions: PersistentGpuBuffer::new_with_max_size(
            "meshlet_vertex_positions",
            &render_device,
            max_cap,
        ),
        vertex_normals: PersistentGpuBuffer::new_with_max_size(
            "meshlet_vertex_normals",
            &render_device,
            max_cap,
        ),
        vertex_uvs: PersistentGpuBuffer::new_with_max_size(
            "meshlet_vertex_uvs",
            &render_device,
            max_cap,
        ),
        uv_bounds_buffer,
        uv_bounds_write_queue: Vec::new(),
        indices: PersistentGpuBuffer::new_with_max_size(
            "meshlet_indices",
            &render_device,
            max_cap,
        ),
        bvh_nodes: PersistentGpuBuffer::new_with_max_size(
            "meshlet_bvh_nodes",
            &render_device,
            max_cap,
        ),
        meshlets: PersistentGpuBuffer::new_with_max_size("meshlets", &render_device, max_cap),
        meshlet_cull_data: PersistentGpuBuffer::new_with_max_size(
            "meshlet_cull_data",
            &render_device,
            max_cap,
        ),
        meshlet_mesh_slices: HashMap::default(),
        overflowed_assets: HashSet::default(),
    };

    let reserve_mb = GPU_RESERVE_MB.load(Ordering::Relaxed) as u64;
    if reserve_mb > 0 {
        // 按 4B 压缩 UV 后的实际各缓冲占比拆分总预留量（为 vertex_uvs 预留 22% 防止 352MiB 碎片扩容卡顿）
        let total = reserve_mb * 1024 * 1024;
        let part = |frac: f64| ((total as f64) * frac) as u64;
        manager.vertex_positions.reserve(&render_device, part(0.250));
        manager.vertex_normals.reserve(&render_device, part(0.280));
        manager.vertex_uvs.reserve(&render_device, part(0.220));
        manager.indices.reserve(&render_device, part(0.210));
        manager.bvh_nodes.reserve(&render_device, part(0.004));
        manager.meshlets.reserve(&render_device, part(0.016));
        manager.meshlet_cull_data.reserve(&render_device, part(0.020));
        tracing::info!(
            "Meshlet GPU 缓冲已预留 {} MiB (positions {:.0} / normals {:.0} / uvs {:.0} / indices {:.0} MiB)，运行期不再逐步扩容",
            reserve_mb,
            total as f64 * 0.250 / 1048576.0,
            total as f64 * 0.280 / 1048576.0,
            total as f64 * 0.220 / 1048576.0,
            total as f64 * 0.210 / 1048576.0,
        );
    }
    commands.insert_resource(manager);
}

/// Packs `Vec2<f32>` UVs into `u32` (2x `u16` per vertex) using per-meshlet `[min_u, min_v, scale_u, scale_v]` bounds.
fn pack_meshlet_uvs(meshlets: &[Meshlet], vertex_uvs: &[Vec2]) -> (Vec<u32>, Vec<[f32; 4]>) {
    let mut packed = vec![0u32; vertex_uvs.len()];
    let mut bounds = Vec::with_capacity(meshlets.len());

    for ml in meshlets {
        let start = ml.start_vertex_attribute_id as usize;
        let count = ml.vertex_count_minus_one as usize + 1;
        let end = start.saturating_add(count).min(vertex_uvs.len());
        if start >= end {
            bounds.push([0.0, 0.0, 0.0, 0.0]);
            continue;
        }
        let slice = &vertex_uvs[start..end];
        let mut min_u = f32::INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for uv in slice {
            if uv.x.is_finite() {
                min_u = min_u.min(uv.x);
                max_u = max_u.max(uv.x);
            }
            if uv.y.is_finite() {
                min_v = min_v.min(uv.y);
                max_v = max_v.max(uv.y);
            }
        }
        if !min_u.is_finite() {
            min_u = 0.0;
            max_u = 0.0;
        }
        if !min_v.is_finite() {
            min_v = 0.0;
            max_v = 0.0;
        }
        let span_u = (max_u - min_u).max(0.0);
        let span_v = (max_v - min_v).max(0.0);
        let scale_u = if span_u > 1e-7 { span_u / 65535.0 } else { 0.0 };
        let scale_v = if span_v > 1e-7 { span_v / 65535.0 } else { 0.0 };
        bounds.push([min_u, min_v, scale_u, scale_v]);

        for (i, uv) in slice.iter().enumerate() {
            let u = if uv.x.is_finite() { uv.x } else { min_u };
            let v = if uv.y.is_finite() { uv.y } else { min_v };
            let qx = if scale_u > 0.0 {
                ((u - min_u) / scale_u).round().clamp(0.0, 65535.0) as u32
            } else {
                0
            };
            let qy = if scale_v > 0.0 {
                ((v - min_v) / scale_v).round().clamp(0.0, 65535.0) as u32
            } else {
                0
            };
            packed[start + i] = qx | (qy << 16);
        }
    }

    (packed, bounds)
}

impl MeshletMeshManager {
    pub fn uv_bounds_binding(&self) -> BindingResource<'_> {
        self.uv_bounds_buffer.as_entire_binding()
    }

    pub fn is_overflowed(&self, asset_id: &AssetId<MeshletMesh>) -> bool {
        self.overflowed_assets.contains(asset_id)
    }

    // Returns the index of the root BVH node, as well as the depth of the BVH,
    // or `None` if uploading the asset would exceed hardware single-buffer limits.
    pub fn queue_upload_if_needed(
        &mut self,
        asset_id: AssetId<MeshletMesh>,
        assets: &mut Assets<MeshletMesh>,
    ) -> Option<(u32, MeshletAabb, u32)> {
        let mut unlimited = u64::MAX;
        let mut uploaded_any = false;
        match self.queue_upload_if_needed_budgeted(
            asset_id,
            assets,
            &mut unlimited,
            &mut uploaded_any,
        ) {
            MeshletUploadResult::Ready(root, aabb, depth) => Some((root, aabb, depth)),
            _ => None,
        }
    }

    /// Queue GPU upload for `asset_id` if within the per-frame `remaining_upload_bytes` budget.
    pub fn queue_upload_if_needed_budgeted(
        &mut self,
        asset_id: AssetId<MeshletMesh>,
        assets: &mut Assets<MeshletMesh>,
        remaining_upload_bytes: &mut u64,
        uploaded_any: &mut bool,
    ) -> MeshletUploadResult {
        if let Some(([_, _, _, _, bvh_node_slice, _, _], aabb, bvh_depth)) =
            self.meshlet_mesh_slices.get(&asset_id)
        {
            return MeshletUploadResult::Ready(
                (bvh_node_slice.start / size_of::<BvhNode>() as u64) as u32,
                *aabb,
                *bvh_depth,
            );
        }
        if self.overflowed_assets.contains(&asset_id) {
            return MeshletUploadResult::Overflowed;
        }

        let Some(meshlet_mesh_ref) = assets.get(asset_id) else {
            return MeshletUploadResult::Missing;
        };
        if meshlet_mesh_ref.meshlets.is_empty() || meshlet_mesh_ref.bvh.is_empty() {
            self.overflowed_assets.insert(asset_id);
            warn!(
                "Skipping empty MeshletMesh {:?}: meshlets={}, bvh={}",
                asset_id,
                meshlet_mesh_ref.meshlets.len(),
                meshlet_mesh_ref.bvh.len()
            );
            return MeshletUploadResult::Overflowed;
        }
        let packed_uv_bytes = (meshlet_mesh_ref.vertex_uvs.len() * size_of::<u32>()) as u64;
        let uv_bounds_bytes = (meshlet_mesh_ref.meshlets.len() * size_of::<[f32; 4]>()) as u64;
        let raw_bytes = (meshlet_mesh_ref.vertex_positions.size_in_bytes() as u64)
            .saturating_add(meshlet_mesh_ref.vertex_normals.size_in_bytes() as u64)
            .saturating_add(packed_uv_bytes)
            .saturating_add(uv_bounds_bytes)
            .saturating_add(meshlet_mesh_ref.indices.size_in_bytes() as u64)
            .saturating_add(meshlet_mesh_ref.meshlets.size_in_bytes() as u64)
            .saturating_add(meshlet_mesh_ref.bvh.size_in_bytes() as u64)
            .saturating_add(meshlet_mesh_ref.meshlet_cull_data.size_in_bytes() as u64);

        if *uploaded_any && raw_bytes > *remaining_upload_bytes {
            return MeshletUploadResult::Deferred;
        }

        let mut pos_slice = self
            .vertex_positions
            .try_allocate(meshlet_mesh_ref.vertex_positions.size_in_bytes() as u64);
        let mut norm_slice = pos_slice.as_ref().and_then(|_| {
            self.vertex_normals
                .try_allocate(meshlet_mesh_ref.vertex_normals.size_in_bytes() as u64)
        });
        let mut uv_slice = norm_slice
            .as_ref()
            .and_then(|_| self.vertex_uvs.try_allocate(packed_uv_bytes));
        let mut idx_slice = uv_slice.as_ref().and_then(|_| {
            self.indices
                .try_allocate(meshlet_mesh_ref.indices.size_in_bytes() as u64)
        });
        let mut ml_slice = idx_slice.as_ref().and_then(|_| {
            self.meshlets
                .try_allocate(meshlet_mesh_ref.meshlets.size_in_bytes() as u64)
        });
        let mut bvh_slice = ml_slice.as_ref().and_then(|_| {
            self.bvh_nodes
                .try_allocate(meshlet_mesh_ref.bvh.size_in_bytes() as u64)
        });
        let mut cull_slice = bvh_slice.as_ref().and_then(|_| {
            self.meshlet_cull_data
                .try_allocate(meshlet_mesh_ref.meshlet_cull_data.size_in_bytes() as u64)
        });

        let (
            vertex_positions_slice,
            vertex_normals_slice,
            vertex_uvs_slice,
            indices_slice,
            meshlets_slice,
            bvh_node_slice,
            meshlet_cull_data_slice,
        ) = if pos_slice.is_some()
            && norm_slice.is_some()
            && uv_slice.is_some()
            && idx_slice.is_some()
            && ml_slice.is_some()
            && bvh_slice.is_some()
            && cull_slice.is_some()
        {
            (
                pos_slice.take().unwrap(),
                norm_slice.take().unwrap(),
                uv_slice.take().unwrap(),
                idx_slice.take().unwrap(),
                ml_slice.take().unwrap(),
                bvh_slice.take().unwrap(),
                cull_slice.take().unwrap(),
            )
        } else {
            if let Some(s) = pos_slice {
                self.vertex_positions.mark_slice_unused(s);
            }
            if let Some(s) = norm_slice {
                self.vertex_normals.mark_slice_unused(s);
            }
            if let Some(s) = uv_slice {
                self.vertex_uvs.mark_slice_unused(s);
            }
            if let Some(s) = idx_slice {
                self.indices.mark_slice_unused(s);
            }
            if let Some(s) = ml_slice {
                self.meshlets.mark_slice_unused(s);
            }
            if let Some(s) = bvh_slice {
                self.bvh_nodes.mark_slice_unused(s);
            }
            self.overflowed_assets.insert(asset_id);
            warn!(
                "Skipping MeshletMesh {:?}: GPU PersistentGpuBuffer reached max_buffer_size",
                asset_id
            );
            return MeshletUploadResult::Overflowed;
        };

        let Some(meshlet_mesh) = assets.remove_untracked(asset_id) else {
            self.vertex_positions
                .mark_slice_unused(vertex_positions_slice);
            self.vertex_normals.mark_slice_unused(vertex_normals_slice);
            self.vertex_uvs.mark_slice_unused(vertex_uvs_slice);
            self.indices.mark_slice_unused(indices_slice);
            self.bvh_nodes.mark_slice_unused(bvh_node_slice);
            self.meshlets.mark_slice_unused(meshlets_slice);
            self.meshlet_cull_data
                .mark_slice_unused(meshlet_cull_data_slice);
            return MeshletUploadResult::Missing;
        };
        let base_meshlet_index = (meshlets_slice.start / size_of::<Meshlet>() as u64) as u32;
        let bvh_root_index = (bvh_node_slice.start / size_of::<BvhNode>() as u64) as u32;
        let aabb = meshlet_mesh.aabb;
        let bvh_depth = meshlet_mesh.bvh_depth;
        let (packed_uvs, uv_bounds) =
            pack_meshlet_uvs(&meshlet_mesh.meshlets, &meshlet_mesh.vertex_uvs);

        self.vertex_positions.push_allocated(
            Arc::clone(&meshlet_mesh.vertex_positions),
            (),
            vertex_positions_slice.clone(),
        );
        self.vertex_normals.push_allocated(
            Arc::clone(&meshlet_mesh.vertex_normals),
            (),
            vertex_normals_slice.clone(),
        );
        self.vertex_uvs.push_allocated(
            Arc::<[u32]>::from(packed_uvs),
            (),
            vertex_uvs_slice.clone(),
        );
        self.uv_bounds_write_queue
            .push((uv_bounds, base_meshlet_index as u64 * size_of::<[f32; 4]>() as u64));
        self.indices.push_allocated(
            Arc::clone(&meshlet_mesh.indices),
            (),
            indices_slice.clone(),
        );
        self.meshlets.push_allocated(
            Arc::clone(&meshlet_mesh.meshlets),
            (
                vertex_positions_slice.start,
                vertex_normals_slice.start,
                indices_slice.start,
            ),
            meshlets_slice.clone(),
        );
        self.bvh_nodes.push_allocated(
            Arc::clone(&meshlet_mesh.bvh),
            base_meshlet_index,
            bvh_node_slice.clone(),
        );
        self.meshlet_cull_data.push_allocated(
            Arc::clone(&meshlet_mesh.meshlet_cull_data),
            (),
            meshlet_cull_data_slice.clone(),
        );

        self.meshlet_mesh_slices.insert(
            asset_id,
            (
                [
                    vertex_positions_slice,
                    vertex_normals_slice,
                    vertex_uvs_slice,
                    indices_slice,
                    bvh_node_slice,
                    meshlets_slice,
                    meshlet_cull_data_slice,
                ],
                aabb,
                bvh_depth,
            ),
        );

        *uploaded_any = true;
        *remaining_upload_bytes = remaining_upload_bytes.saturating_sub(raw_bytes);

        MeshletUploadResult::Ready(bvh_root_index, aabb, bvh_depth)
    }

    pub fn remove(&mut self, asset_id: &AssetId<MeshletMesh>) {
        self.overflowed_assets.remove(asset_id);
        if let Some((
            [vertex_positions_slice, vertex_normals_slice, vertex_uvs_slice, indices_slice, bvh_node_slice, meshlets_slice, meshlet_cull_data_slice],
            _,
            _,
        )) = self.meshlet_mesh_slices.remove(asset_id)
        {
            self.vertex_positions
                .mark_slice_unused(vertex_positions_slice);
            self.vertex_normals.mark_slice_unused(vertex_normals_slice);
            self.vertex_uvs.mark_slice_unused(vertex_uvs_slice);
            self.indices.mark_slice_unused(indices_slice);
            self.bvh_nodes.mark_slice_unused(bvh_node_slice);
            self.meshlets.mark_slice_unused(meshlets_slice);
            self.meshlet_cull_data
                .mark_slice_unused(meshlet_cull_data_slice);
        }
    }
}

/// Upload all newly queued [`MeshletMesh`] asset data to the GPU.
pub fn perform_pending_meshlet_mesh_writes(
    mut meshlet_mesh_manager: ResMut<MeshletMeshManager>,
    render_queue: Res<RenderQueue>,
    render_device: Res<RenderDevice>,
) {
    // Expand each persistent buffer one by one so old buffers are released immediately after their copy.
    meshlet_mesh_manager
        .vertex_positions
        .expand_if_needed(&render_device, &render_queue);
    meshlet_mesh_manager
        .vertex_normals
        .expand_if_needed(&render_device, &render_queue);
    meshlet_mesh_manager
        .vertex_uvs
        .expand_if_needed(&render_device, &render_queue);
    meshlet_mesh_manager
        .indices
        .expand_if_needed(&render_device, &render_queue);
    meshlet_mesh_manager
        .bvh_nodes
        .expand_if_needed(&render_device, &render_queue);
    meshlet_mesh_manager
        .meshlets
        .expand_if_needed(&render_device, &render_queue);
    meshlet_mesh_manager
        .meshlet_cull_data
        .expand_if_needed(&render_device, &render_queue);

    let target_uv_bounds_size = meshlet_mesh_manager
        .meshlets
        .capacity_bytes()
        .div_ceil(size_of::<Meshlet>() as u64)
        * size_of::<[f32; 4]>() as u64;
    if target_uv_bounds_size > meshlet_mesh_manager.uv_bounds_buffer.size() {
        let new_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_uv_bounds"),
            size: target_uv_bounds_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        if meshlet_mesh_manager.uv_bounds_buffer.size() > 0 {
            let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("meshlet_uv_bounds_expand"),
            });
            encoder.copy_buffer_to_buffer(
                &meshlet_mesh_manager.uv_bounds_buffer,
                0,
                &new_buffer,
                0,
                meshlet_mesh_manager.uv_bounds_buffer.size(),
            );
            render_queue.submit([encoder.finish()]);
        }
        meshlet_mesh_manager.uv_bounds_buffer = new_buffer;
    }

    meshlet_mesh_manager
        .vertex_positions
        .flush_writes(&render_queue);
    meshlet_mesh_manager
        .vertex_normals
        .flush_writes(&render_queue);
    meshlet_mesh_manager
        .vertex_uvs
        .flush_writes(&render_queue);
    meshlet_mesh_manager.indices.flush_writes(&render_queue);
    meshlet_mesh_manager.bvh_nodes.flush_writes(&render_queue);
    meshlet_mesh_manager.meshlets.flush_writes(&render_queue);
    meshlet_mesh_manager
        .meshlet_cull_data
        .flush_writes(&render_queue);

    let mgr = &mut *meshlet_mesh_manager;
    for (bounds, byte_offset) in mgr.uv_bounds_write_queue.drain(..) {
        if !bounds.is_empty() {
            render_queue.write_buffer(
                &mgr.uv_bounds_buffer,
                byte_offset,
                bytemuck::cast_slice(&bounds),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::pack_meshlet_uvs;
    use crate::meshlet::asset::Meshlet;
    use bevy_math::Vec2;

    fn dummy_meshlet(start_attr: u32, vcount: u8) -> Meshlet {
        Meshlet {
            start_vertex_position_bit: 0,
            start_vertex_attribute_id: start_attr,
            start_index_id: 0,
            vertex_count_minus_one: vcount.saturating_sub(1),
            triangle_count: 1,
            padding: 0,
            bits_per_vertex_position_channel_x: 0,
            bits_per_vertex_position_channel_y: 0,
            bits_per_vertex_position_channel_z: 0,
            vertex_position_quantization_factor: 0,
            min_vertex_position_channel_x: 0.0,
            min_vertex_position_channel_y: 0.0,
            min_vertex_position_channel_z: 0.0,
        }
    }

    #[test]
    fn pack_meshlet_uvs_roundtrip_high_precision() {
        let meshlets = [dummy_meshlet(0, 3), dummy_meshlet(3, 2)];
        let uvs = [
            Vec2::new(-8.035636, -3.992376),
            Vec2::new(10.472895, 4.040175),
            Vec2::new(0.123456, -0.654321),
            Vec2::new(2.5, 2.5),
            Vec2::new(f32::NAN, 2.5),
        ];
        let (packed, bounds) = pack_meshlet_uvs(&meshlets, &uvs);
        assert_eq!(packed.len(), uvs.len());
        assert_eq!(bounds.len(), meshlets.len());

        // First meshlet spans ~18.5 in U: error must remain < 18.6 / 65535 / 2 + 1e-4 (~0.00025)
        for i in 0..3 {
            let b = bounds[0];
            let p = packed[i];
            let du = b[0] + (p & 0xffff) as f32 * b[2];
            let dv = b[1] + ((p >> 16) & 0xffff) as f32 * b[3];
            assert!((du - uvs[i].x).abs() < 3e-4, "du={du} vs {}", uvs[i].x);
            assert!((dv - uvs[i].y).abs() < 2e-4, "dv={dv} vs {}", uvs[i].y);
        }

        // Second meshlet has zero span + NaN safety
        let b1 = bounds[1];
        assert!(b1.iter().all(|v| v.is_finite()));
        let du = b1[0] + (packed[4] & 0xffff) as f32 * b1[2];
        let dv = b1[1] + ((packed[4] >> 16) & 0xffff) as f32 * b1[3];
        assert!((du - 2.5).abs() < 1e-6);
        assert!((dv - 2.5).abs() < 1e-6);
    }
}
