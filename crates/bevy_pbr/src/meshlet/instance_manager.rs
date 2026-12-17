use super::{
    meshlet_mesh_manager::{MeshletMeshManager, MeshletUploadResult},
    MeshletMesh, MeshletMesh3d,
};
use crate::{
    meshlet::asset::MeshletAabb, MeshFlags, MeshTransforms, MeshUniform, PreviousGlobalTransform,
    RenderMaterialInstances,
};
use bevy_asset::{AssetEvent, AssetId, AssetServer, Assets, UntypedAssetId};
use bevy_camera::{
    visibility::{InheritedVisibility, RenderLayers, ViewVisibility},
    Camera3d,
};
use bevy_ecs::{
    entity::{Entities, Entity, EntityHashMap},
    message::MessageReader,
    query::{Has, With},
    resource::Resource,
    system::{Local, Query, Res, ResMut, SystemState},
};
use bevy_light::{NotShadowCaster, NotShadowReceiver};
use bevy_math::{Vec3, Vec4, Vec4Swizzles};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    material_bind_groups::{MaterialBindingId, RenderMaterialBindings},
    render_resource::StorageBuffer,
    sync_world::MainEntity,
    view::ExtractedView,
    MainWorld,
};
use bevy_transform::components::GlobalTransform;
use core::ops::DerefMut;

/// Manages data for each entity with a [`MeshletMesh`].
#[derive(Resource)]
pub struct InstanceManager {
    /// Amount of instances in the scene.
    pub scene_instance_count: u32,
    /// The max BVH depth of any instance in the scene. This is used to control the number of
    /// dependent dispatches emitted for BVH traversal.
    pub max_bvh_depth: u32,

    /// Per-instance [`MainEntity`], [`RenderLayers`], and [`NotShadowCaster`].
    pub instances: Vec<(MainEntity, RenderLayers, bool)>,
    /// Per-instance world-space `(center, half_extent)` for fast CPU view-frustum material culling.
    instance_world_bounds: Vec<(Vec3, Vec3)>,
    /// Per-instance [`MeshUniform`].
    pub instance_uniforms: StorageBuffer<Vec<MeshUniform>>,
    /// Per-instance model-space AABB.
    pub instance_aabbs: StorageBuffer<Vec<MeshletAabb>>,
    /// Per-instance material ID.
    pub instance_material_ids: StorageBuffer<Vec<u32>>,
    /// Per-instance index to the root node of the instance's BVH.
    pub instance_bvh_root_nodes: StorageBuffer<Vec<u32>>,
    /// Per-view per-instance visibility bit. Used for [`RenderLayers`] and [`NotShadowCaster`] support.
    pub view_instance_visibility: EntityHashMap<StorageBuffer<Vec<u32>>>,

    /// Next material ID available.
    next_material_id: u32,
    /// Map of material asset to material ID.
    material_id_lookup: HashMap<UntypedAssetId, u32>,
    /// Set of material IDs used in the scene.
    material_ids_present_in_scene: HashSet<u32>,
}

impl InstanceManager {
    pub fn new() -> Self {
        Self {
            scene_instance_count: 0,
            max_bvh_depth: 0,

            instances: Vec::new(),
            instance_world_bounds: Vec::new(),
            instance_uniforms: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_uniforms"));
                buffer
            },
            instance_aabbs: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_aabbs"));
                buffer
            },
            instance_material_ids: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_material_ids"));
                buffer
            },
            instance_bvh_root_nodes: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_bvh_root_nodes"));
                buffer
            },
            view_instance_visibility: EntityHashMap::default(),

            next_material_id: 0,
            material_id_lookup: HashMap::default(),
            material_ids_present_in_scene: HashSet::default(),
        }
    }

    pub fn add_instance(
        &mut self,
        instance: MainEntity,
        root_bvh_node: u32,
        aabb: MeshletAabb,
        bvh_depth: u32,
        transform: &GlobalTransform,
        previous_transform: Option<&PreviousGlobalTransform>,
        render_layers: Option<&RenderLayers>,
        mesh_material_ids: &RenderMaterialInstances,
        render_material_bindings: &RenderMaterialBindings,
        not_shadow_receiver: bool,
        not_shadow_caster: bool,
    ) {
        // Build a MeshUniform for the instance
        let transform = transform.affine();
        let previous_transform = previous_transform.map(|t| t.0).unwrap_or(transform);
        let mut flags = if not_shadow_receiver {
            MeshFlags::empty()
        } else {
            MeshFlags::SHADOW_RECEIVER
        };
        if transform.matrix3.determinant().is_sign_positive() {
            flags |= MeshFlags::SIGN_DETERMINANT_MODEL_3X3;
        }
        let transforms = MeshTransforms {
            world_from_local: transform.into(),
            previous_world_from_local: previous_transform.into(),
            flags: flags.bits(),
        };

        let mesh_material = mesh_material_ids.mesh_material(instance);
        let mesh_material_binding_id = if let Some(mesh_material) = mesh_material {
            render_material_bindings
                .get(&mesh_material)
                .cloned()
                .unwrap_or_default()
        } else {
            // Use a dummy binding ID if the mesh has no material
            MaterialBindingId::default()
        };

        let mesh_uniform = MeshUniform::new(
            &transforms,
            0,
            mesh_material_binding_id.slot,
            None,
            None,
            None,
            None,
            None,
        );

        let world_center = transform.transform_point3(aabb.center);
        let m = transform.matrix3;
        let world_half_extent = m.x_axis.abs() * aabb.half_extent.x
            + m.y_axis.abs() * aabb.half_extent.y
            + m.z_axis.abs() * aabb.half_extent.z;

        // Append instance data
        self.instances.push((
            instance,
            render_layers.cloned().unwrap_or(RenderLayers::default()),
            not_shadow_caster,
        ));
        self.instance_world_bounds
            .push((world_center, world_half_extent.into()));
        self.instance_uniforms.get_mut().push(mesh_uniform);
        self.instance_aabbs.get_mut().push(aabb);
        self.instance_material_ids.get_mut().push(0);
        self.instance_bvh_root_nodes.get_mut().push(root_bvh_node);

        self.scene_instance_count += 1;
        self.max_bvh_depth = self.max_bvh_depth.max(bvh_depth);
    }

    /// Get the material ID for a [`crate::Material`].
    pub fn get_material_id(&mut self, material_asset_id: UntypedAssetId) -> u32 {
        *self
            .material_id_lookup
            .entry(material_asset_id)
            .or_insert_with(|| {
                self.next_material_id += 1;
                self.next_material_id
            })
    }

    pub fn material_present_in_scene(&self, material_id: &u32) -> bool {
        self.material_ids_present_in_scene.contains(material_id)
    }

    pub fn reset(&mut self, entities: &Entities) {
        self.scene_instance_count = 0;
        self.max_bvh_depth = 0;

        self.instances.clear();
        self.instance_world_bounds.clear();
        self.instance_uniforms.get_mut().clear();
        self.instance_aabbs.get_mut().clear();
        self.instance_material_ids.get_mut().clear();
        self.instance_bvh_root_nodes.get_mut().clear();
        self.view_instance_visibility
            .retain(|view_entity, _| entities.contains(*view_entity));
        self.view_instance_visibility
            .values_mut()
            .for_each(|b| b.get_mut().clear());

        self.next_material_id = 0;
        self.material_id_lookup.clear();
        self.material_ids_present_in_scene.clear();
    }
}

pub fn extract_meshlet_mesh_entities(
    mut meshlet_mesh_manager: ResMut<MeshletMeshManager>,
    mut instance_manager: ResMut<InstanceManager>,
    // TODO: Replace main_world and system_state when Extract<ResMut<Assets<MeshletMesh>>> is possible
    mut main_world: ResMut<MainWorld>,
    mesh_material_ids: Res<RenderMaterialInstances>,
    render_material_bindings: Res<RenderMaterialBindings>,
    mut system_state: Local<
        Option<
            SystemState<(
                Query<(
                    Entity,
                    &MeshletMesh3d,
                    &GlobalTransform,
                    Option<&PreviousGlobalTransform>,
                    Option<&RenderLayers>,
                    Option<&InheritedVisibility>,
                    Option<&ViewVisibility>,
                    Has<NotShadowReceiver>,
                    Has<NotShadowCaster>,
                )>,
                Res<AssetServer>,
                ResMut<Assets<MeshletMesh>>,
                MessageReader<AssetEvent<MeshletMesh>>,
            )>,
        >,
    >,
    render_entities: &Entities,
    mut pending_reloads: Local<HashSet<AssetId<MeshletMesh>>>,
) {
    // Get instances query
    if system_state.is_none() {
        *system_state = Some(SystemState::new(&mut main_world));
    }
    let system_state = system_state.as_mut().unwrap();
    let (instances_query, asset_server, mut assets, mut asset_events) =
        system_state.get_mut(&mut main_world).unwrap();

    // Reset per-frame data
    instance_manager.reset(render_entities);

    let active_ids: HashSet<AssetId<MeshletMesh>> =
        instances_query.iter().map(|(_, m, ..)| m.id()).collect();

    // Free GPU buffer space for any modified or dropped MeshletMesh assets
    for asset_event in asset_events.read() {
        match asset_event {
            AssetEvent::Modified { id } => {
                meshlet_mesh_manager.remove(id);
                pending_reloads.remove(id);
            }
            AssetEvent::Unused { id } if !active_ids.contains(id) => {
                meshlet_mesh_manager.remove(id);
                pending_reloads.remove(id);
            }
            _ => {}
        }
    }

    // Limit new MeshletMesh CPU->GPU staging writes per frame to prevent wgpu StagingBelt bloat on integrated GPUs.
    const MAX_GPU_UPLOAD_BYTES_PER_FRAME: u64 = 12 * 1024 * 1024;
    let mut remaining_upload_bytes = MAX_GPU_UPLOAD_BYTES_PER_FRAME;
    let mut uploaded_any_this_frame = false;

    // Iterate over every instance
    // TODO: Switch to change events to not upload every instance every frame.
    for (
        instance,
        meshlet_mesh,
        transform,
        previous_transform,
        render_layers,
        inherited_visibility,
        view_visibility,
        not_shadow_receiver,
        not_shadow_caster,
    ) in &instances_query
    {
        let asset_id = meshlet_mesh.id();
        // Skip instances with an unloaded MeshletMesh asset
        // TODO: This is a semi-expensive check
        if asset_server.is_managed(asset_id)
            && !asset_server.is_loaded_with_dependencies(asset_id)
        {
            continue;
        }

        // Upload the instance's MeshletMesh asset data if not done already
        let (root_bvh_node, aabb, bvh_depth) = match meshlet_mesh_manager
            .queue_upload_if_needed_budgeted(
                asset_id,
                &mut assets,
                &mut remaining_upload_bytes,
                &mut uploaded_any_this_frame,
            ) {
            MeshletUploadResult::Ready(root, aabb, depth) => (root, aabb, depth),
            MeshletUploadResult::Deferred | MeshletUploadResult::Overflowed => continue,
            MeshletUploadResult::Missing => {
                // Re-load from disk if CPU asset was stripped via remove_untracked and GPU slice was evicted.
                if pending_reloads.insert(asset_id)
                    && let Some(path) = asset_server.get_path(asset_id)
                {
                    asset_server.reload(path);
                }
                continue;
            }
        };
        pending_reloads.remove(&asset_id);

        // Hidden entities still complete GPU meshlet uploads above (for HLOD preloading),
        // but must not be rasterized into the visibility buffer (otherwise extract_mesh_materials
        // strips their material and they overwrite the frame with material_id == 0 black silhouettes).
        if inherited_visibility.is_some_and(|v| !v.get())
            || view_visibility.is_some_and(|v| !v.get())
        {
            continue;
        }

        // Add the instance's data to the instance manager
        instance_manager.add_instance(
            instance.into(),
            root_bvh_node,
            aabb,
            bvh_depth,
            transform,
            previous_transform,
            render_layers,
            &mesh_material_ids,
            &render_material_bindings,
            not_shadow_receiver,
            not_shadow_caster,
        );
    }
}

/// For each entity in the scene, record what material ID its material was assigned in the `prepare_material_meshlet_meshes` systems,
/// and note that the material is visible in at least one active camera frustum so off-frustum materials skip fullscreen shade draws.
pub fn queue_material_meshlet_meshes(
    mut instance_manager: ResMut<InstanceManager>,
    render_material_instances: Res<RenderMaterialInstances>,
    views: Query<&ExtractedView, With<Camera3d>>,
) {
    let instance_manager = instance_manager.deref_mut();

    let view_planes: Vec<[Vec4; 5]> = views
        .iter()
        .map(|view| {
            let clip_from_world = view.clip_from_world.unwrap_or_else(|| {
                view.clip_from_view * view.world_from_view.to_matrix().inverse()
            });
            let row_major = clip_from_world.transpose();
            [
                row_major.col(3) + row_major.col(0),
                row_major.col(3) - row_major.col(0),
                row_major.col(3) + row_major.col(1),
                row_major.col(3) - row_major.col(1),
                row_major.col(2),
            ]
        })
        .collect();

    for (i, (instance, _, _)) in instance_manager.instances.iter().enumerate() {
        if let Some(material_instance) = render_material_instances.instances.get(instance)
            && let Some(&material_id) = instance_manager
                .material_id_lookup
                .get(&material_instance.asset_id)
        {
            instance_manager.instance_material_ids.get_mut()[i] = material_id;
            if !instance_manager
                .material_ids_present_in_scene
                .contains(&material_id)
            {
                let in_any_view = if view_planes.is_empty() {
                    true
                } else {
                    let (center, half_extent) = instance_manager.instance_world_bounds[i];
                    view_planes.iter().any(|planes| {
                        planes.iter().all(|p| {
                            let n = p.xyz();
                            center.dot(n) + half_extent.dot(n.abs()) > -p.w
                        })
                    })
                };
                if in_any_view {
                    instance_manager
                        .material_ids_present_in_scene
                        .insert(material_id);
                }
            }
        }
    }
}
