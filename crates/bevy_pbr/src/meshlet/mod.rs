//! Render high-poly 3d meshes using an efficient GPU-driven method. See [`MeshletPlugin`] and [`MeshletMesh`] for details.

mod asset;
#[cfg(feature = "meshlet_processor")]
mod from_mesh;
mod instance_manager;
mod material_pipeline_prepare;
mod material_shade_nodes;
mod meshlet_mesh_manager;
mod persistent_buffer;
mod persistent_buffer_impls;
mod pipelines;
mod resource_manager;
mod visibility_buffer_raster_node;

pub(crate) use self::{
    instance_manager::{queue_material_meshlet_meshes, InstanceManager},
    material_pipeline_prepare::{
        prepare_material_meshlet_meshes_main_opaque_pass, prepare_material_meshlet_meshes_prepass,
    },
};

pub use self::asset::{
    MeshletMesh, MeshletMeshLoader, MeshletMeshSaver, MESHLET_MESH_ASSET_VERSION,
};
pub use self::meshlet_mesh_manager::set_meshlet_gpu_reserve_mb;
#[cfg(feature = "meshlet_processor")]
pub use self::from_mesh::{
    MeshToMeshletMeshConversionError, MeshletMeshBuildOptions,
    MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
};
use self::{
    instance_manager::extract_meshlet_mesh_entities,
    material_pipeline_prepare::{
        MeshletViewMaterialsDeferredGBufferPrepass, MeshletViewMaterialsMainOpaquePass,
        MeshletViewMaterialsPrepass,
    },
    material_shade_nodes::{
        meshlet_deferred_gbuffer_prepass, meshlet_main_opaque_pass, meshlet_prepass,
    },
    meshlet_mesh_manager::perform_pending_meshlet_mesh_writes,
    pipelines::*,
    resource_manager::{
        prepare_meshlet_per_frame_resources, prepare_meshlet_view_bind_groups, ResourceManager,
    },
    visibility_buffer_raster_node::meshlet_visibility_buffer_raster,
};
use crate::render::{per_view_shadow_pass, EARLY_SHADOW_PASS};
use crate::{meshlet::meshlet_mesh_manager::init_meshlet_mesh_manager, PreviousGlobalTransform};
use bevy_app::{App, Plugin};
use bevy_asset::{embedded_asset, AssetApp, AssetId, Handle};
use bevy_camera::visibility::{self, Visibility, VisibilityClass};
use bevy_core_pipeline::{
    core_3d::main_opaque_pass_3d,
    prepass::{DeferredPrepass, MotionVectorPrepass, NormalPrepass},
    schedule::{Core3d, Core3dSystems},
};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    query::Has,
    reflect::{ReflectComponent, ReflectResource},
    resource::Resource,
    schedule::IntoScheduleConfigs,
    system::{Commands, Query, Res},
    template::FromTemplate,
};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    extract_resource::{ExtractResource, ExtractResourcePlugin},
    renderer::RenderDevice,
    settings::WgpuFeatures,
    view::{prepare_view_targets, Msaa},
    ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::load_shader_library;
use bevy_transform::components::Transform;
use derive_more::From;
use tracing::error;

/// Provides a plugin for rendering large amounts of high-poly 3d meshes using an efficient GPU-driven method. See also [`MeshletMesh`].
///
/// Rendering dense scenes made of high-poly meshes with thousands or millions of triangles is extremely expensive in Bevy's standard renderer.
/// Once meshes are pre-processed into a [`MeshletMesh`], this plugin can render these kinds of scenes very efficiently.
///
/// In comparison to Bevy's standard renderer:
/// * Much more efficient culling. Meshlets can be culled individually, instead of all or nothing culling for entire meshes at a time.
///   Additionally, occlusion culling can eliminate meshlets that would cause overdraw.
/// * Much more efficient batching. All geometry can be rasterized in a single draw.
/// * Scales better with large amounts of dense geometry and overdraw. Bevy's standard renderer will bottleneck sooner.
/// * Near-seamless level of detail (LOD).
/// * Much greater base overhead. Rendering will be slower and use more memory than Bevy's standard renderer
///   with small amounts of geometry and overdraw.
/// * Requires preprocessing meshes. See [`MeshletMesh`] for details.
/// * Limitations on the kinds of materials you can use. See [`MeshletMesh`] for details.
///
/// This plugin requires a fairly recent GPU that supports [`WgpuFeatures::TEXTURE_INT64_ATOMIC`].
///
/// This plugin currently works only on the Vulkan and Metal backends.
///
/// This plugin is not compatible with [`Msaa`]. Any camera rendering a [`MeshletMesh`] must have
/// [`Msaa`] set to [`Msaa::Off`].
///
/// Mixing forward+prepass and deferred rendering for opaque materials is not currently supported when using this plugin.
/// You must use one or the other by setting [`crate::DefaultOpaqueRendererMethod`].
/// Do not override [`crate::Material::opaque_render_method`] for any material when using this plugin.
///
/// ![A render of the Stanford dragon as a `MeshletMesh`](https://raw.githubusercontent.com/bevyengine/bevy/main/crates/bevy_pbr/src/meshlet/meshlet_preview.png)
pub struct MeshletPlugin {
    /// The maximum amount of clusters that can be processed at once,
    /// used to control the size of a pre-allocated GPU buffer.
    ///
    /// If this number is too low, you'll see rendering artifacts like missing or blinking meshes.
    ///
    /// Each cluster slot costs 4 bytes of VRAM.
    ///
    /// Must not be greater than 2^25.
    pub cluster_buffer_slots: u32,
}

impl MeshletPlugin {
    /// [`WgpuFeatures`] required for this plugin to function.
    pub fn required_wgpu_features() -> WgpuFeatures {
        WgpuFeatures::SUBGROUP
            | WgpuFeatures::DEPTH_CLIP_CONTROL
            | WgpuFeatures::IMMEDIATES
    }
}

impl Plugin for MeshletPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(target_endian = "big")]
        compile_error!("MeshletPlugin is only supported on little-endian processors.");

        if self.cluster_buffer_slots > 2_u32.pow(25) {
            error!("MeshletPlugin::cluster_buffer_slots must not be greater than 2^25.");
            std::process::exit(1);
        }

        load_shader_library!(app, "bindings.wesl");
        load_shader_library!(app, "visibility_buffer_resolve.wesl");
        load_shader_library!(app, "cull_shared.wesl");
        embedded_asset!(app, "cull_instances.wesl");
        embedded_asset!(app, "cull_bvh.wesl");
        embedded_asset!(app, "cull_clusters.wesl");
        embedded_asset!(app, "visibility_buffer_hardware_raster.wesl");
        embedded_asset!(app, "meshlet_mesh_material.wesl");
        embedded_asset!(app, "resolve_render_targets.wesl");
        embedded_asset!(app, "remap_1d_to_2d_dispatch.wesl");
        embedded_asset!(app, "fill_counts.wesl");

        app.init_asset::<MeshletMesh>()
            .register_asset_loader(MeshletMeshLoader)
            .init_resource::<MeshletLodSettings>()
            .add_plugins(ExtractResourcePlugin::<MeshletLodSettings>::default());

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        // Create a variable here so we can move-capture it.
        let cluster_buffer_slots = self.cluster_buffer_slots;
        let init_resource_manager_system =
            move |mut commands: Commands, render_device: Res<RenderDevice>| {
                commands
                    .insert_resource(ResourceManager::new(cluster_buffer_slots, &render_device));
            };

        render_app
            .init_resource::<MeshletLodSettings>()
            .insert_resource(InstanceManager::new())
            .add_systems(
                RenderStartup,
                (
                    check_meshlet_features,
                    (
                        (init_resource_manager_system, init_meshlet_pipelines).chain(),
                        init_meshlet_mesh_manager,
                    ),
                )
                    .chain(),
            )
            .add_systems(ExtractSchedule, extract_meshlet_mesh_entities)
            .add_systems(
                Render,
                (
                    perform_pending_meshlet_mesh_writes.in_set(RenderSystems::PrepareAssets),
                    configure_meshlet_views
                        .after(prepare_view_targets)
                        .in_set(RenderSystems::PrepareViews),
                    prepare_meshlet_per_frame_resources.in_set(RenderSystems::PrepareResources),
                    prepare_meshlet_view_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                    queue_material_meshlet_meshes.in_set(RenderSystems::QueueMeshes),
                    prepare_material_meshlet_meshes_main_opaque_pass
                        .in_set(RenderSystems::QueueMeshes)
                        .before(queue_material_meshlet_meshes),
                ),
            )
            .add_systems(
                Core3d,
                (
                    meshlet_visibility_buffer_raster
                        .before(Core3dSystems::Prepass)
                        .before(per_view_shadow_pass::<EARLY_SHADOW_PASS>),
                    meshlet_prepass
                        .after(per_view_shadow_pass::<EARLY_SHADOW_PASS>)
                        .in_set(Core3dSystems::Prepass),
                    meshlet_deferred_gbuffer_prepass
                        .after(meshlet_prepass)
                        .in_set(Core3dSystems::Prepass),
                    meshlet_main_opaque_pass
                        .before(main_opaque_pass_3d)
                        .in_set(Core3dSystems::MainPass),
                ),
            );
    }
}

fn check_meshlet_features(render_device: Res<RenderDevice>) {
    let features = render_device.features();
    if !features.contains(MeshletPlugin::required_wgpu_features()) {
        error!(
            "MeshletPlugin can't be used. GPU lacks support for required features: {:?}.",
            MeshletPlugin::required_wgpu_features().difference(features)
        );
        std::process::exit(1);
    }
}

/// The meshlet mesh equivalent of [`bevy_mesh::Mesh3d`].
#[derive(
    Component, FromTemplate, Clone, Debug, Default, Deref, DerefMut, Reflect, PartialEq, Eq, From,
)]
#[reflect(Component, Default, Clone, PartialEq)]
#[require(Transform, PreviousGlobalTransform, Visibility, VisibilityClass)]
#[component(on_add = visibility::add_visibility_class::<MeshletMesh3d>)]
pub struct MeshletMesh3d(pub Handle<MeshletMesh>);

impl From<MeshletMesh3d> for AssetId<MeshletMesh> {
    fn from(mesh: MeshletMesh3d) -> Self {
        mesh.id()
    }
}

impl From<&MeshletMesh3d> for AssetId<MeshletMesh> {
    fn from(mesh: &MeshletMesh3d) -> Self {
        mesh.id()
    }
}

fn configure_meshlet_views(
    mut views_3d: Query<(
        Entity,
        &Msaa,
        Has<NormalPrepass>,
        Has<MotionVectorPrepass>,
        Has<DeferredPrepass>,
    )>,
    mut commands: Commands,
) {
    for (entity, msaa, normal_prepass, motion_vector_prepass, deferred_prepass) in &mut views_3d {
        if *msaa != Msaa::Off {
            error!("MeshletPlugin can't be used with MSAA. Add Msaa::Off to your camera to use this plugin.");
            std::process::exit(1);
        }

        if !(normal_prepass || motion_vector_prepass || deferred_prepass) {
            commands
                .entity(entity)
                .insert(MeshletViewMaterialsMainOpaquePass::default());
        } else {
            // TODO: Should we add both Prepass and DeferredGBufferPrepass materials here, and in other systems/nodes?
            commands.entity(entity).insert((
                MeshletViewMaterialsMainOpaquePass::default(),
                MeshletViewMaterialsPrepass::default(),
                MeshletViewMaterialsDeferredGBufferPrepass::default(),
            ));
        }
    }
}

/// Global screen-space LOD error threshold settings for [`MeshletPlugin`].
///
/// Controls how aggressively meshlet DAG simplification error is culled in screen space,
/// supporting both a base/near threshold and an optional instance-level distance ramp
/// (`near_distance` .. `far_distance`) that remains crack-free across every meshlet instance.
#[derive(Resource, ExtractResource, Clone, Copy, Debug, PartialEq, Reflect)]
#[reflect(Resource, Default, Clone, PartialEq)]
#[extract_app(RenderApp)]
pub struct MeshletLodSettings {
    /// Perspective view base (or near-distance) screen-space LOD error threshold in internal pixels.
    pub error_threshold: f32,
    /// Optional far-distance screen-space LOD error threshold in internal pixels.
    /// When `None`, `error_threshold` applies uniformly at all distances.
    pub far_error_threshold: Option<f32>,
    /// Distance (world units) from the camera to an instance's bounding sphere where relaxation begins.
    pub near_distance: f32,
    /// Distance (world units) from the camera to an instance's bounding sphere where `far_error_threshold` is reached.
    pub far_distance: f32,
    /// Orthographic shadow view LOD error threshold in shadow texels.
    pub shadow_error_threshold: f32,
}

impl Default for MeshletLodSettings {
    fn default() -> Self {
        Self {
            error_threshold: 1.0,
            far_error_threshold: None,
            near_distance: 10.0,
            far_distance: 40.0,
            shadow_error_threshold: 2.0,
        }
    }
}

impl MeshletLodSettings {
    /// Returns `[lod_error_near, lod_error_far, lod_dist_near, lod_dist_far]` for perspective views.
    pub fn perspective_gpu_params(&self) -> [f32; 4] {
        let near_err = if self.error_threshold.is_finite() {
            self.error_threshold.clamp(0.1, 16.0)
        } else {
            1.0
        };
        let far_err = match self.far_error_threshold {
            Some(v) if v.is_finite() => v.clamp(near_err, 16.0),
            _ => near_err,
        };
        let near_dist = if self.near_distance.is_finite() {
            self.near_distance.max(0.0)
        } else {
            10.0
        };
        let far_dist = if self.far_distance.is_finite() {
            self.far_distance.max(near_dist + 0.001)
        } else {
            near_dist + 30.0
        };
        [near_err, far_err, near_dist, far_dist]
    }

    /// Returns `[lod_error_near, lod_error_far, lod_dist_near, lod_dist_far]` for shadow views.
    pub fn shadow_gpu_params(&self) -> [f32; 4] {
        let shadow_err = if self.shadow_error_threshold.is_finite() {
            self.shadow_error_threshold.clamp(0.1, 16.0)
        } else {
            2.0
        };
        [shadow_err, shadow_err, 0.0, 1.0]
    }
}

#[cfg(test)]
mod tests {
    use super::MeshletLodSettings;

    #[test]
    fn meshlet_lod_settings_defaults_match_reference() {
        let s = MeshletLodSettings::default();
        assert_eq!(s.perspective_gpu_params(), [1.0, 1.0, 10.0, 40.0]);
        assert_eq!(s.shadow_gpu_params(), [2.0, 2.0, 0.0, 1.0]);
    }

    #[test]
    fn meshlet_lod_settings_clamps_non_finite_and_preserves_monotonic_range() {
        let s = MeshletLodSettings {
            error_threshold: f32::NAN,
            far_error_threshold: Some(0.25),
            near_distance: -5.0,
            far_distance: -10.0,
            shadow_error_threshold: 99.0,
        };
        let p = s.perspective_gpu_params();
        assert_eq!(p[0], 1.0);
        assert_eq!(p[1], 1.0); // clamped >= near_err
        assert_eq!(p[2], 0.0);
        assert!(p[3] > p[2]);
        assert_eq!(s.shadow_gpu_params(), [16.0, 16.0, 0.0, 1.0]);
    }
}
