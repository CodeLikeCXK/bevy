use super::{
    pipelines::MeshletPipelines,
    resource_manager::{MeshletViewBindGroups, MeshletViewResources, ResourceManager},
    MeshletLodSettings,
};
use crate::{LightEntity, ShadowView};
use bevy_color::LinearRgba;
use bevy_core_pipeline::prepass::PreviousViewUniformOffset;
use bevy_ecs::prelude::*;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_resource::*,
    renderer::{RenderContext, ViewQuery},
    view::{ViewDepthStencilTexture, ViewUniformOffset},
};

///
/// Rasterize meshlets into a depth buffer, and optional visibility buffer + material depth buffer for shading passes.
// TODO: Reuse compute/render passes between logical passes where possible, as they're expensive
pub fn meshlet_visibility_buffer_raster(
    world: &World,
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewDepthStencilTexture,
        &ViewUniformOffset,
        &PreviousViewUniformOffset,
        &MeshletViewBindGroups,
        &MeshletViewResources,
    )>,
    view_light_query: Query<(
        &ShadowView,
        &LightEntity,
        &ViewUniformOffset,
        &PreviousViewUniformOffset,
        &MeshletViewBindGroups,
        &MeshletViewResources,
    )>,
    resource_manager: Res<ResourceManager>,
    lod_settings: Option<Res<MeshletLodSettings>>,
    mut ctx: RenderContext,
) {
    let lod_settings = lod_settings.map(|s| *s).unwrap_or_default();
    let main_lod_params = lod_settings.perspective_gpu_params();
    let shadow_lod_params = lod_settings.shadow_gpu_params();
    let (
        camera,
        view_depth,
        view_offset,
        previous_view_offset,
        meshlet_view_bind_groups,
        meshlet_view_resources,
    ) = view.into_inner();

    let Some((
        first_instance_cull_pipeline,
        second_instance_cull_pipeline,
        first_bvh_cull_pipeline,
        second_bvh_cull_pipeline,
        first_meshlet_cull_pipeline,
        second_meshlet_cull_pipeline,
        downsample_depth_first_pipeline,
        downsample_depth_second_pipeline,
        visibility_buffer_hardware_raster_pipeline,
        visibility_buffer_hardware_raster_shadow_view_pipeline,
        visibility_buffer_hardware_raster_shadow_view_unclipped_pipeline,
        resolve_depth_pipeline,
        resolve_depth_shadow_view_pipeline,
        resolve_material_depth_pipeline,
        remap_1d_to_2d_dispatch_pipeline,
        fill_counts_pipeline,
    )) = MeshletPipelines::get(world)
    else {
        return;
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    ctx.command_encoder()
        .push_debug_group("meshlet_visibility_buffer_raster");
    let time_span =
        diagnostics.time_span(ctx.command_encoder(), "meshlet_visibility_buffer_raster");

    ctx.command_encoder().clear_buffer(
        &resource_manager.visibility_buffer_raster_cluster_prev_counts,
        0,
        None,
    );

    let main_visibility_view = meshlet_view_resources
        .visibility_buffer
        .as_ref()
        .map(|t| &t.default_view);

    ctx.command_encoder().push_debug_group("meshlet_first_pass");
    first_cull(
        &mut ctx,
        meshlet_view_bind_groups,
        meshlet_view_resources,
        view_offset,
        previous_view_offset,
        first_instance_cull_pipeline,
        first_bvh_cull_pipeline,
        first_meshlet_cull_pipeline,
        remap_1d_to_2d_dispatch_pipeline,
        main_lod_params,
    );
    raster_pass(
        true,
        &mut ctx,
        &meshlet_view_resources.visibility_buffer_hardware_raster_indirect_args,
        &meshlet_view_resources.depth_texture.default_view,
        main_visibility_view,
        meshlet_view_bind_groups,
        view_offset,
        visibility_buffer_hardware_raster_pipeline,
        fill_counts_pipeline,
        Some(camera),
        meshlet_view_resources.rightmost_slot,
    );
    ctx.command_encoder().pop_debug_group();

    meshlet_view_resources
        .depth_pyramid
        .downsample_depth_with_ctx(
            "downsample_depth",
            &mut ctx,
            meshlet_view_resources.view_size,
            &meshlet_view_bind_groups.downsample_depth,
            downsample_depth_first_pipeline,
            downsample_depth_second_pipeline,
        );

    ctx.command_encoder()
        .push_debug_group("meshlet_second_pass");
    second_cull(
        &mut ctx,
        meshlet_view_bind_groups,
        meshlet_view_resources,
        view_offset,
        previous_view_offset,
        second_instance_cull_pipeline,
        second_bvh_cull_pipeline,
        second_meshlet_cull_pipeline,
        remap_1d_to_2d_dispatch_pipeline,
        main_lod_params,
    );
    raster_pass(
        false,
        &mut ctx,
        &meshlet_view_resources.visibility_buffer_hardware_raster_indirect_args,
        &meshlet_view_resources.depth_texture.default_view,
        main_visibility_view,
        meshlet_view_bind_groups,
        view_offset,
        visibility_buffer_hardware_raster_pipeline,
        fill_counts_pipeline,
        Some(camera),
        meshlet_view_resources.rightmost_slot,
    );
    ctx.command_encoder().pop_debug_group();

    resolve_depth(
        &mut ctx,
        view_depth.get_attachment(StoreOp::Store),
        meshlet_view_bind_groups,
        resolve_depth_pipeline,
        Some(camera),
    );
    resolve_material_depth(
        &mut ctx,
        meshlet_view_resources,
        meshlet_view_bind_groups,
        resolve_material_depth_pipeline,
        camera,
    );
    meshlet_view_resources
        .depth_pyramid
        .downsample_depth_with_ctx(
            "downsample_depth",
            &mut ctx,
            meshlet_view_resources.view_size,
            &meshlet_view_bind_groups.downsample_depth,
            downsample_depth_first_pipeline,
            downsample_depth_second_pipeline,
        );
    ctx.command_encoder().pop_debug_group();
    time_span.end(ctx.command_encoder());

    for (
        shadow_view,
        light_type,
        view_offset,
        previous_view_offset,
        meshlet_view_bind_groups,
        meshlet_view_resources,
    ) in view_light_query.iter()
    {
        if meshlet_view_resources.visible_instance_count == 0 {
            continue;
        }
        let is_directional_shadow = matches!(light_type, LightEntity::Directional { .. });
        let shadow_visibility_buffer_hardware_raster_pipeline = if is_directional_shadow {
            visibility_buffer_hardware_raster_shadow_view_unclipped_pipeline
        } else {
            visibility_buffer_hardware_raster_shadow_view_pipeline
        };
        let shadow_visibility_view = meshlet_view_resources
            .visibility_buffer
            .as_ref()
            .map(|t| &t.default_view);

        ctx.command_encoder().push_debug_group(&format!(
            "meshlet_visibility_buffer_raster: {}",
            shadow_view.pass_name
        ));
        let time_span_shadow =
            diagnostics.time_span(ctx.command_encoder(), shadow_view.pass_name.clone());

        ctx.command_encoder().push_debug_group("meshlet_first_pass");
        first_cull(
            &mut ctx,
            meshlet_view_bind_groups,
            meshlet_view_resources,
            view_offset,
            previous_view_offset,
            first_instance_cull_pipeline,
            first_bvh_cull_pipeline,
            first_meshlet_cull_pipeline,
            remap_1d_to_2d_dispatch_pipeline,
            shadow_lod_params,
        );
        raster_pass(
            true,
            &mut ctx,
            &meshlet_view_resources.visibility_buffer_hardware_raster_indirect_args,
            &meshlet_view_resources.depth_texture.default_view,
            shadow_visibility_view,
            meshlet_view_bind_groups,
            view_offset,
            shadow_visibility_buffer_hardware_raster_pipeline,
            fill_counts_pipeline,
            None,
            meshlet_view_resources.rightmost_slot,
        );
        ctx.command_encoder().pop_debug_group();

        // Orthographic directional shadow cascades skip occlusion culling (`should_occlusion_cull_aabb`
        // returns false because ShadowView lacks PreviousViewData and rotates/snaps per frame),
        // so pass 2 and HZB mip generation would process zero candidates and can be skipped safely.
        if !is_directional_shadow {
            meshlet_view_resources
                .depth_pyramid
                .downsample_depth_with_ctx(
                    "downsample_depth",
                    &mut ctx,
                    meshlet_view_resources.view_size,
                    &meshlet_view_bind_groups.downsample_depth,
                    downsample_depth_first_pipeline,
                    downsample_depth_second_pipeline,
                );

            ctx.command_encoder()
                .push_debug_group("meshlet_second_pass");
            second_cull(
                &mut ctx,
                meshlet_view_bind_groups,
                meshlet_view_resources,
                view_offset,
                previous_view_offset,
                second_instance_cull_pipeline,
                second_bvh_cull_pipeline,
                second_meshlet_cull_pipeline,
                remap_1d_to_2d_dispatch_pipeline,
                shadow_lod_params,
            );
            raster_pass(
                false,
                &mut ctx,
                &meshlet_view_resources.visibility_buffer_hardware_raster_indirect_args,
                &meshlet_view_resources.depth_texture.default_view,
                shadow_visibility_view,
                meshlet_view_bind_groups,
                view_offset,
                shadow_visibility_buffer_hardware_raster_pipeline,
                fill_counts_pipeline,
                None,
                meshlet_view_resources.rightmost_slot,
            );
            ctx.command_encoder().pop_debug_group();
        }

        resolve_depth(
            &mut ctx,
            shadow_view.depth_attachment.get_attachment(StoreOp::Store),
            meshlet_view_bind_groups,
            resolve_depth_shadow_view_pipeline,
            None,
        );
        if !is_directional_shadow {
            meshlet_view_resources
                .depth_pyramid
                .downsample_depth_with_ctx(
                    "downsample_depth",
                    &mut ctx,
                    meshlet_view_resources.view_size,
                    &meshlet_view_bind_groups.downsample_depth,
                    downsample_depth_first_pipeline,
                    downsample_depth_second_pipeline,
                );
        }
        ctx.command_encoder().pop_debug_group();
        time_span_shadow.end(ctx.command_encoder());
    }
}

fn first_cull(
    ctx: &mut RenderContext,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    meshlet_view_resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
    previous_view_offset: &PreviousViewUniformOffset,
    first_instance_cull_pipeline: &ComputePipeline,
    first_bvh_cull_pipeline: &ComputePipeline,
    first_meshlet_cull_pipeline: &ComputePipeline,
    remap_1d_to_2d_pipeline: Option<&ComputePipeline>,
    lod_params: [f32; 4],
) {
    let lod_bits = [
        lod_params[0].to_bits(),
        lod_params[1].to_bits(),
        lod_params[2].to_bits(),
        lod_params[3].to_bits(),
    ];
    let workgroups = meshlet_view_resources.scene_instance_count.div_ceil(128);
    cull_pass(
        "meshlet_first_instance_cull",
        ctx,
        &meshlet_view_bind_groups.first_instance_cull,
        view_offset,
        previous_view_offset,
        first_instance_cull_pipeline,
        &[meshlet_view_resources.scene_instance_count],
    )
    .dispatch_workgroups(workgroups, 1, 1);

    ctx.command_encoder()
        .push_debug_group("meshlet_first_bvh_cull");
    let mut ping = true;
    for _ in 0..meshlet_view_resources.max_bvh_depth {
        cull_pass(
            "meshlet_first_bvh_cull_dispatch",
            ctx,
            if ping {
                &meshlet_view_bind_groups.first_bvh_cull_ping
            } else {
                &meshlet_view_bind_groups.first_bvh_cull_pong
            },
            view_offset,
            previous_view_offset,
            first_bvh_cull_pipeline,
            &[
                ping as u32,
                meshlet_view_resources.rightmost_slot,
                lod_bits[0],
                lod_bits[1],
                lod_bits[2],
                lod_bits[3],
            ],
        )
        .dispatch_workgroups_indirect(
            if ping {
                &meshlet_view_resources.first_bvh_cull_dispatch_front
            } else {
                &meshlet_view_resources.first_bvh_cull_dispatch_back
            },
            0,
        );
        ctx.command_encoder().clear_buffer(
            if ping {
                &meshlet_view_resources.first_bvh_cull_count_front
            } else {
                &meshlet_view_resources.first_bvh_cull_count_back
            },
            0,
            Some(4),
        );
        ctx.command_encoder().clear_buffer(
            if ping {
                &meshlet_view_resources.first_bvh_cull_dispatch_front
            } else {
                &meshlet_view_resources.first_bvh_cull_dispatch_back
            },
            0,
            Some(4),
        );
        ping = !ping;
    }
    ctx.command_encoder().pop_debug_group();

    let mut pass = cull_pass(
        "meshlet_first_meshlet_cull",
        ctx,
        &meshlet_view_bind_groups.first_meshlet_cull,
        view_offset,
        previous_view_offset,
        first_meshlet_cull_pipeline,
        &[
            meshlet_view_resources.rightmost_slot,
            lod_bits[0],
            lod_bits[1],
            lod_bits[2],
            lod_bits[3],
        ],
    );
    pass.dispatch_workgroups_indirect(&meshlet_view_resources.front_meshlet_cull_dispatch, 0);
    remap_1d_to_2d(
        pass,
        remap_1d_to_2d_pipeline,
        meshlet_view_bind_groups.remap_1d_to_2d_dispatch.as_ref(),
    );
}

fn second_cull(
    ctx: &mut RenderContext,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    meshlet_view_resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
    previous_view_offset: &PreviousViewUniformOffset,
    second_instance_cull_pipeline: &ComputePipeline,
    second_bvh_cull_pipeline: &ComputePipeline,
    second_meshlet_cull_pipeline: &ComputePipeline,
    remap_1d_to_2d_pipeline: Option<&ComputePipeline>,
    lod_params: [f32; 4],
) {
    let lod_bits = [
        lod_params[0].to_bits(),
        lod_params[1].to_bits(),
        lod_params[2].to_bits(),
        lod_params[3].to_bits(),
    ];
    cull_pass(
        "meshlet_second_instance_cull",
        ctx,
        &meshlet_view_bind_groups.second_instance_cull,
        view_offset,
        previous_view_offset,
        second_instance_cull_pipeline,
        &[meshlet_view_resources.scene_instance_count],
    )
    .dispatch_workgroups_indirect(&meshlet_view_resources.second_pass_dispatch, 0);

    ctx.command_encoder()
        .push_debug_group("meshlet_second_bvh_cull");
    let mut ping = true;
    for _ in 0..meshlet_view_resources.max_bvh_depth {
        cull_pass(
            "meshlet_second_bvh_cull_dispatch",
            ctx,
            if ping {
                &meshlet_view_bind_groups.second_bvh_cull_ping
            } else {
                &meshlet_view_bind_groups.second_bvh_cull_pong
            },
            view_offset,
            previous_view_offset,
            second_bvh_cull_pipeline,
            &[
                ping as u32,
                meshlet_view_resources.rightmost_slot,
                lod_bits[0],
                lod_bits[1],
                lod_bits[2],
                lod_bits[3],
            ],
        )
        .dispatch_workgroups_indirect(
            if ping {
                &meshlet_view_resources.second_bvh_cull_dispatch_front
            } else {
                &meshlet_view_resources.second_bvh_cull_dispatch_back
            },
            0,
        );
        ctx.command_encoder().clear_buffer(
            if ping {
                &meshlet_view_resources.second_bvh_cull_count_front
            } else {
                &meshlet_view_resources.second_bvh_cull_count_back
            },
            0,
            Some(4),
        );
        ctx.command_encoder().clear_buffer(
            if ping {
                &meshlet_view_resources.second_bvh_cull_dispatch_front
            } else {
                &meshlet_view_resources.second_bvh_cull_dispatch_back
            },
            0,
            Some(4),
        );
        ping = !ping;
    }
    ctx.command_encoder().pop_debug_group();

    let mut pass = cull_pass(
        "meshlet_second_meshlet_cull",
        ctx,
        &meshlet_view_bind_groups.second_meshlet_cull,
        view_offset,
        previous_view_offset,
        second_meshlet_cull_pipeline,
        &[
            meshlet_view_resources.rightmost_slot,
            lod_bits[0],
            lod_bits[1],
            lod_bits[2],
            lod_bits[3],
        ],
    );
    pass.dispatch_workgroups_indirect(&meshlet_view_resources.back_meshlet_cull_dispatch, 0);
    remap_1d_to_2d(
        pass,
        remap_1d_to_2d_pipeline,
        meshlet_view_bind_groups.remap_1d_to_2d_dispatch.as_ref(),
    );
}

fn cull_pass<'a>(
    label: &'static str,
    ctx: &'a mut RenderContext,
    bind_group: &'a BindGroup,
    view_offset: &'a ViewUniformOffset,
    previous_view_offset: &'a PreviousViewUniformOffset,
    pipeline: &'a ComputePipeline,
    immediates: &[u32],
) -> ComputePass<'a> {
    let command_encoder = ctx.command_encoder();
    let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(
        0,
        bind_group,
        &[view_offset.offset, previous_view_offset.offset],
    );
    pass.set_immediates(0, bytemuck::cast_slice(immediates));
    pass
}

fn remap_1d_to_2d(
    mut pass: ComputePass,
    pipeline: Option<&ComputePipeline>,
    bind_group: Option<&BindGroup>,
) {
    if let (Some(pipeline), Some(bind_group)) = (pipeline, bind_group) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

fn raster_pass(
    first_pass: bool,
    ctx: &mut RenderContext,
    visibility_buffer_hardware_raster_indirect_args: &Buffer,
    depth_texture: &TextureView,
    visibility_buffer: Option<&TextureView>,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    view_offset: &ViewUniformOffset,
    visibility_buffer_hardware_raster_pipeline: &RenderPipeline,
    fill_counts_pipeline: &ComputePipeline,
    camera: Option<&ExtractedCamera>,
    raster_cluster_rightmost_slot: u32,
) {
    let color_attachment = visibility_buffer.map(|vis_view| {
        Some(RenderPassColorAttachment {
            view: vis_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: if first_pass {
                    LoadOp::Clear(LinearRgba::NONE.into())
                } else {
                    LoadOp::Load
                },
                store: StoreOp::Store,
            },
        })
    });
    let mut hardware_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some(if first_pass {
            "raster_hardware_first"
        } else {
            "raster_hardware_second"
        }),
        color_attachments: color_attachment.as_slice(),
        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
            view: depth_texture,
            depth_ops: Some(Operations {
                load: if first_pass {
                    LoadOp::Clear(0.0)
                } else {
                    LoadOp::Load
                },
                store: StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let Some(viewport) = camera.and_then(|camera| camera.viewport.as_ref()) {
        hardware_pass.set_camera_viewport(viewport);
    }
    hardware_pass.set_render_pipeline(visibility_buffer_hardware_raster_pipeline);
    hardware_pass.set_immediates(0, &raster_cluster_rightmost_slot.to_le_bytes());
    hardware_pass.set_bind_group(
        0,
        &meshlet_view_bind_groups.visibility_buffer_raster,
        &[view_offset.offset],
    );
    hardware_pass.draw_indirect(visibility_buffer_hardware_raster_indirect_args, 0);
    drop(hardware_pass);

    let mut fill_counts_pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("fill_counts"),
            timestamp_writes: None,
        });
    fill_counts_pass.set_pipeline(fill_counts_pipeline);
    fill_counts_pass.set_bind_group(0, &meshlet_view_bind_groups.fill_counts, &[]);
    fill_counts_pass.dispatch_workgroups(1, 1, 1);
}

fn resolve_depth(
    ctx: &mut RenderContext,
    depth_stencil_attachment: RenderPassDepthStencilAttachment,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    resolve_depth_pipeline: &RenderPipeline,
    camera: Option<&ExtractedCamera>,
) {
    let mut resolve_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("resolve_depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(depth_stencil_attachment),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let Some(viewport) = camera.and_then(|camera| camera.viewport.as_ref()) {
        resolve_pass.set_camera_viewport(viewport);
    }
    resolve_pass.set_render_pipeline(resolve_depth_pipeline);
    resolve_pass.set_bind_group(0, &meshlet_view_bind_groups.resolve_depth, &[]);
    resolve_pass.draw(0..3, 0..1);
}

fn resolve_material_depth(
    ctx: &mut RenderContext,
    meshlet_view_resources: &MeshletViewResources,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    resolve_material_depth_pipeline: &RenderPipeline,
    camera: &ExtractedCamera,
) {
    if let (Some(material_depth), Some(resolve_material_depth_bind_group)) = (
        meshlet_view_resources.material_depth.as_ref(),
        meshlet_view_bind_groups.resolve_material_depth.as_ref(),
    ) {
        let mut resolve_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("resolve_material_depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &material_depth.default_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(0.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(viewport) = &camera.viewport {
            resolve_pass.set_camera_viewport(viewport);
        }
        resolve_pass.set_render_pipeline(resolve_material_depth_pipeline);
        resolve_pass.set_bind_group(0, resolve_material_depth_bind_group, &[]);
        resolve_pass.draw(0..3, 0..1);
    }
}
