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
    render_resource::{BufferAddress, CommandEncoderDescriptor},
    renderer::{RenderDevice, RenderQueue},
};
use core::ops::Range;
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
    pub vertex_uvs: PersistentGpuBuffer<Arc<[Vec2]>>,
    pub indices: PersistentGpuBuffer<Arc<[u8]>>,
    pub bvh_nodes: PersistentGpuBuffer<Arc<[BvhNode]>>,
    pub meshlets: PersistentGpuBuffer<Arc<[Meshlet]>>,
    pub meshlet_cull_data: PersistentGpuBuffer<Arc<[MeshletCullData]>>,
    meshlet_mesh_slices:
        HashMap<AssetId<MeshletMesh>, ([Range<BufferAddress>; 7], MeshletAabb, u32)>,
    overflowed_assets: HashSet<AssetId<MeshletMesh>>,
}

pub fn init_meshlet_mesh_manager(mut commands: Commands, render_device: Res<RenderDevice>) {
    commands.insert_resource(MeshletMeshManager {
        vertex_positions: PersistentGpuBuffer::new("meshlet_vertex_positions", &render_device),
        vertex_normals: PersistentGpuBuffer::new("meshlet_vertex_normals", &render_device),
        vertex_uvs: PersistentGpuBuffer::new("meshlet_vertex_uvs", &render_device),
        indices: PersistentGpuBuffer::new("meshlet_indices", &render_device),
        bvh_nodes: PersistentGpuBuffer::new("meshlet_bvh_nodes", &render_device),
        meshlets: PersistentGpuBuffer::new("meshlets", &render_device),
        meshlet_cull_data: PersistentGpuBuffer::new("meshlet_cull_data", &render_device),
        meshlet_mesh_slices: HashMap::default(),
        overflowed_assets: HashSet::default(),
    });
}

impl MeshletMeshManager {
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
        let raw_bytes = (meshlet_mesh_ref.vertex_positions.size_in_bytes() as u64)
            .saturating_add(meshlet_mesh_ref.vertex_normals.size_in_bytes() as u64)
            .saturating_add(meshlet_mesh_ref.vertex_uvs.size_in_bytes() as u64)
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
        let mut uv_slice = norm_slice.as_ref().and_then(|_| {
            self.vertex_uvs
                .try_allocate(meshlet_mesh_ref.vertex_uvs.size_in_bytes() as u64)
        });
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
            Arc::clone(&meshlet_mesh.vertex_uvs),
            (),
            vertex_uvs_slice.clone(),
        );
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
    let any_needs_expand = meshlet_mesh_manager.vertex_positions.needs_expand()
        || meshlet_mesh_manager.vertex_normals.needs_expand()
        || meshlet_mesh_manager.vertex_uvs.needs_expand()
        || meshlet_mesh_manager.indices.needs_expand()
        || meshlet_mesh_manager.bvh_nodes.needs_expand()
        || meshlet_mesh_manager.meshlets.needs_expand()
        || meshlet_mesh_manager.meshlet_cull_data.needs_expand();

    if any_needs_expand {
        let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("meshlet_persistent_buffers_expand"),
        });
        meshlet_mesh_manager
            .vertex_positions
            .record_expand(&render_device, &mut encoder);
        meshlet_mesh_manager
            .vertex_normals
            .record_expand(&render_device, &mut encoder);
        meshlet_mesh_manager
            .vertex_uvs
            .record_expand(&render_device, &mut encoder);
        meshlet_mesh_manager
            .indices
            .record_expand(&render_device, &mut encoder);
        meshlet_mesh_manager
            .bvh_nodes
            .record_expand(&render_device, &mut encoder);
        meshlet_mesh_manager
            .meshlets
            .record_expand(&render_device, &mut encoder);
        meshlet_mesh_manager
            .meshlet_cull_data
            .record_expand(&render_device, &mut encoder);
        render_queue.submit([encoder.finish()]);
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
}
