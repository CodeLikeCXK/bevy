//! Functions to be used by materials for reading from a meshlet visibility buffer texture.

import package::{
    meshlet::bindings::{
        Meshlet,
        meshlet_visibility_buffer,
        meshlet_raster_clusters,
        meshlets,
        meshlet_instance_uniforms,
        get_meshlet_vertex_id,
        get_meshlet_vertex_position,
        get_meshlet_vertex_normal_and_ao,
        get_meshlet_vertex_uv,
    },
    render::{
        mesh_view_bindings::view,
        mesh_functions::mesh_position_local_to_world,
        mesh_types::Mesh,
        view_transformations::{position_world_to_clip, frag_coord_to_ndc},
    },
};
import bevy_render::maths::{affine3_to_square, mat2x4_f32_to_mat3x3_unpack};

@if(PREPASS_FRAGMENT && MOTION_VECTOR_PREPASS)
import package::{
    prepass::bindings::previous_view_uniforms,
    render::pbr_prepass_functions::calculate_motion_vector,
};

@if(MESHLET_MESH_MATERIAL_PASS)
struct PartialDerivatives {
    barycentrics: vec3<f32>,
    ddx: vec3<f32>,
    ddy: vec3<f32>,
    @if(AO_DEBUG_MESHLET_TRIANGLE_DENSITY)
    triangle_area_px: f32,
    @if(AO_DEBUG_MESHLET_TRIANGLE_DENSITY)
    triangle_edge_px: f32,
}

/// https://github.com/ConfettiFX/The-Forge/blob/9d43e69141a9cd0ce2ce2d2db5122234d3a2d5b5/Common_3/Renderer/VisibilityBuffer2/Shaders/FSL/vb_shading_utilities.h.fsl#L90-L150
@if(MESHLET_MESH_MATERIAL_PASS)
fn compute_partial_derivatives(vertex_world_positions: array<vec4<f32>, 3>, ndc_uv: vec2<f32>, two_over_screen_size: vec2<f32>) -> PartialDerivatives {
    var result: PartialDerivatives;

    let vertex_clip_position_0 = position_world_to_clip(vertex_world_positions[0].xyz);
    let vertex_clip_position_1 = position_world_to_clip(vertex_world_positions[1].xyz);
    let vertex_clip_position_2 = position_world_to_clip(vertex_world_positions[2].xyz);

    let w0 = select(vertex_clip_position_0.w, 1e-6, abs(vertex_clip_position_0.w) < 1e-6);
    let w1 = select(vertex_clip_position_1.w, 1e-6, abs(vertex_clip_position_1.w) < 1e-6);
    let w2 = select(vertex_clip_position_2.w, 1e-6, abs(vertex_clip_position_2.w) < 1e-6);
    let inv_w = 1.0 / vec3(w0, w1, w2);
    let ndc_0 = vertex_clip_position_0.xy * inv_w[0];
    let ndc_1 = vertex_clip_position_1.xy * inv_w[1];
    let ndc_2 = vertex_clip_position_2.xy * inv_w[2];

    let det = determinant(mat2x2(ndc_2 - ndc_1, ndc_0 - ndc_1));
    if abs(det) < 1e-12 {
        result.barycentrics = vec3(1.0 / 3.0);
        result.ddx = vec3(0.0);
        result.ddy = vec3(0.0);
        @if(AO_DEBUG_MESHLET_TRIANGLE_DENSITY) {
            result.triangle_area_px = 0.0;
            result.triangle_edge_px = 0.0;
        }
        return result;
    }

    let inv_det = 1.0 / det;
    result.ddx = vec3(ndc_1.y - ndc_2.y, ndc_2.y - ndc_0.y, ndc_0.y - ndc_1.y) * inv_det * inv_w;
    result.ddy = vec3(ndc_2.x - ndc_1.x, ndc_0.x - ndc_2.x, ndc_1.x - ndc_0.x) * inv_det * inv_w;

    var ddx_sum = dot(result.ddx, vec3(1.0));
    var ddy_sum = dot(result.ddy, vec3(1.0));

    let delta_v = ndc_uv - ndc_0;
    let interp_inv_w = inv_w.x + delta_v.x * ddx_sum + delta_v.y * ddy_sum;
    if abs(interp_inv_w) < 1e-12 {
        result.barycentrics = vec3(1.0 / 3.0);
        result.ddx = vec3(0.0);
        result.ddy = vec3(0.0);
        @if(AO_DEBUG_MESHLET_TRIANGLE_DENSITY) {
            result.triangle_area_px = 0.0;
            result.triangle_edge_px = 0.0;
        }
        return result;
    }
    let interp_w = 1.0 / interp_inv_w;

    result.barycentrics = vec3(
        interp_w * (inv_w[0] + delta_v.x * result.ddx.x + delta_v.y * result.ddy.x),
        interp_w * (delta_v.x * result.ddx.y + delta_v.y * result.ddy.y),
        interp_w * (delta_v.x * result.ddx.z + delta_v.y * result.ddy.z),
    );

    result.ddx *= two_over_screen_size.x;
    result.ddy *= two_over_screen_size.y;
    ddx_sum *= two_over_screen_size.x;
    ddy_sum *= two_over_screen_size.y;

    result.ddy *= -1.0;
    ddy_sum *= -1.0;

    let denom_ddx = interp_inv_w + ddx_sum;
    let denom_ddy = interp_inv_w + ddy_sum;
    if abs(denom_ddx) < 1e-12 {
        result.ddx = vec3(0.0);
    } else {
        let interp_ddx_w = 1.0 / denom_ddx;
        result.ddx = clamp(
            interp_ddx_w * (result.barycentrics * interp_inv_w + result.ddx) - result.barycentrics,
            vec3(-1e4),
            vec3(1e4),
        );
    }
    if abs(denom_ddy) < 1e-12 {
        result.ddy = vec3(0.0);
    } else {
        let interp_ddy_w = 1.0 / denom_ddy;
        result.ddy = clamp(
            interp_ddy_w * (result.barycentrics * interp_inv_w + result.ddy) - result.barycentrics,
            vec3(-1e4),
            vec3(1e4),
        );
    }

    @if(AO_DEBUG_MESHLET_TRIANGLE_DENSITY) {
        result.triangle_area_px = 0.5 * abs(det) / (two_over_screen_size.x * two_over_screen_size.y);
        let grad_len = sqrt(result.ddx * result.ddx + result.ddy * result.ddy);
        let edge_dists = max(result.barycentrics, vec3(0.0)) / max(grad_len, vec3(1e-6));
        result.triangle_edge_px = min(edge_dists.x, min(edge_dists.y, edge_dists.z));
    }

    let clamped_bary = max(result.barycentrics, vec3(0.0));
    let bary_sum = clamped_bary.x + clamped_bary.y + clamped_bary.z;
    result.barycentrics = select(vec3(1.0 / 3.0), clamped_bary / bary_sum, bary_sum > 1e-6);

    return result;
}

@if(MESHLET_MESH_MATERIAL_PASS)
struct VertexOutput {
    position: vec4<f32>,
    world_position: vec4<f32>,
    world_normal: vec3<f32>,
    uv: vec2<f32>,
    ddx_uv: vec2<f32>,
    ddy_uv: vec2<f32>,
    world_tangent: vec4<f32>,
    vertex_ao: f32,
    mesh_flags: u32,
    cluster_id: u32,
    material_bind_group_slot: u32,
    @if(AO_DEBUG_MESHLET_TRIANGLE_DENSITY)
    triangle_area_px: f32,
    @if(AO_DEBUG_MESHLET_TRIANGLE_DENSITY)
    triangle_edge_px: f32,
    @if(PREPASS_FRAGMENT && MOTION_VECTOR_PREPASS)
    motion_vector: vec2<f32>,
}

/// Load the visibility buffer texture and resolve it into a VertexOutput.
@if(MESHLET_MESH_MATERIAL_PASS)
fn resolve_vertex_output(frag_coord: vec4<f32>) -> VertexOutput {
    let packed_ids = textureLoad(meshlet_visibility_buffer, vec2<u32>(frag_coord.xy), 0).r;
    let cluster_id = packed_ids >> 7u;
    let instanced_offset = meshlet_raster_clusters[cluster_id];
    let meshlet_id = instanced_offset.offset;
    var meshlet = meshlets[meshlet_id];

    let triangle_id = extractBits(packed_ids, 0u, 7u);
    let index_ids = meshlet.start_index_id + (triangle_id * 3u) + vec3(0u, 1u, 2u);
    let vertex_ids = vec3(get_meshlet_vertex_id(index_ids[0]), get_meshlet_vertex_id(index_ids[1]), get_meshlet_vertex_id(index_ids[2]));
    let vertex_0 = load_vertex(meshlet_id, &meshlet, vertex_ids[0]);
    let vertex_1 = load_vertex(meshlet_id, &meshlet, vertex_ids[1]);
    let vertex_2 = load_vertex(meshlet_id, &meshlet, vertex_ids[2]);

    let instance_id = instanced_offset.instance_id;
    var instance_uniform = meshlet_instance_uniforms[instance_id];

    let world_from_local = affine3_to_square(instance_uniform.world_from_local);
    let world_position_0 = mesh_position_local_to_world(world_from_local, vec4(vertex_0.position, 1.0));
    let world_position_1 = mesh_position_local_to_world(world_from_local, vec4(vertex_1.position, 1.0));
    let world_position_2 = mesh_position_local_to_world(world_from_local, vec4(vertex_2.position, 1.0));

    let frag_coord_ndc = frag_coord_to_ndc(frag_coord).xy;
    let partial_derivatives = compute_partial_derivatives(
        array(world_position_0, world_position_1, world_position_2),
        frag_coord_ndc,
        2.0 / view.viewport.zw,
    );

    let world_position = mat3x4(world_position_0, world_position_1, world_position_2) * partial_derivatives.barycentrics;
    let world_positions_camera_relative = mat3x3(
        world_position_0.xyz - view.world_position,
        world_position_1.xyz - view.world_position,
        world_position_2.xyz - view.world_position,
    );
    let ddx_world_position = world_positions_camera_relative * partial_derivatives.ddx;
    let ddy_world_position = world_positions_camera_relative * partial_derivatives.ddy;

    let interpolated_normal = mat3x3(
        normal_local_to_world(vertex_0.normal, &instance_uniform),
        normal_local_to_world(vertex_1.normal, &instance_uniform),
        normal_local_to_world(vertex_2.normal, &instance_uniform),
    ) * partial_derivatives.barycentrics;
    let normal_len_sq = dot(interpolated_normal, interpolated_normal);
    var world_normal: vec3<f32>;
    if normal_len_sq > 1e-12 {
        world_normal = interpolated_normal * inverseSqrt(normal_len_sq);
    } else {
        let geometric_normal = cross(
            world_position_1.xyz - world_position_0.xyz,
            world_position_2.xyz - world_position_0.xyz,
        );
        let geom_len_sq = dot(geometric_normal, geometric_normal);
        world_normal = select(
            vec3(0.0, 1.0, 0.0),
            geometric_normal * inverseSqrt(max(geom_len_sq, 1e-12)),
            geom_len_sq > 1e-12,
        );
    }

    let uv = mat3x2(vertex_0.uv, vertex_1.uv, vertex_2.uv) * partial_derivatives.barycentrics;
    let ddx_uv = mat3x2(vertex_0.uv, vertex_1.uv, vertex_2.uv) * partial_derivatives.ddx;
    let ddy_uv = mat3x2(vertex_0.uv, vertex_1.uv, vertex_2.uv) * partial_derivatives.ddy;

    let world_tangent = calculate_world_tangent(world_normal, ddx_world_position, ddy_world_position, ddx_uv, ddy_uv);
    let vertex_ao = saturate(dot(vec3<f32>(vertex_0.ao, vertex_1.ao, vertex_2.ao), partial_derivatives.barycentrics));

    var motion_vector: vec2<f32>;
@if(PREPASS_FRAGMENT && MOTION_VECTOR_PREPASS) {
    let previous_world_from_local = affine3_to_square(instance_uniform.previous_world_from_local);
    let previous_world_position_0 = mesh_position_local_to_world(previous_world_from_local, vec4(vertex_0.position, 1.0));
    let previous_world_position_1 = mesh_position_local_to_world(previous_world_from_local, vec4(vertex_1.position, 1.0));
    let previous_world_position_2 = mesh_position_local_to_world(previous_world_from_local, vec4(vertex_2.position, 1.0));
    let previous_world_position = mat3x4(previous_world_position_0, previous_world_position_1, previous_world_position_2) * partial_derivatives.barycentrics;
    motion_vector = calculate_motion_vector(world_position, previous_world_position);
}

    var out: VertexOutput;
    out.position = frag_coord;
    out.world_position = world_position;
    out.world_normal = world_normal;
    out.uv = uv;
    out.ddx_uv = ddx_uv;
    out.ddy_uv = ddy_uv;
    out.world_tangent = world_tangent;
    out.vertex_ao = vertex_ao;
    out.mesh_flags = instance_uniform.flags;
    out.cluster_id = instance_id ^ meshlet_id;
    out.material_bind_group_slot = instance_uniform.material_and_lightmap_bind_group_slot & 0xffffu;
    @if(AO_DEBUG_MESHLET_TRIANGLE_DENSITY) {
        out.triangle_area_px = partial_derivatives.triangle_area_px;
        out.triangle_edge_px = partial_derivatives.triangle_edge_px;
    }
    @if(PREPASS_FRAGMENT && MOTION_VECTOR_PREPASS)
    out.motion_vector = motion_vector;
    return out;
}

@if(MESHLET_MESH_MATERIAL_PASS)
struct MeshletVertex {
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    ao: f32,
}

@if(MESHLET_MESH_MATERIAL_PASS)
fn load_vertex(meshlet_id: u32, meshlet: ptr<function, Meshlet>, vertex_id: u32) -> MeshletVertex {
    let normal_and_ao = get_meshlet_vertex_normal_and_ao(meshlet, vertex_id);
    return MeshletVertex(
        get_meshlet_vertex_position(meshlet, vertex_id),
        normal_and_ao.xyz,
        get_meshlet_vertex_uv(meshlet_id, meshlet, vertex_id),
        normal_and_ao.w,
    );
}

@if(MESHLET_MESH_MATERIAL_PASS)
fn normal_local_to_world(vertex_normal: vec3<f32>, instance_uniform: ptr<function, Mesh>) -> vec3<f32> {
    if any(vertex_normal != vec3<f32>(0.0)) {
        return normalize(
            mat2x4_f32_to_mat3x3_unpack(
                (*instance_uniform).local_from_world_transpose_a,
                (*instance_uniform).local_from_world_transpose_b,
            ) * vertex_normal
        );
    } else {
        return vertex_normal;
    }
}

/// https://www.jeremyong.com/graphics/2023/12/16/surface-gradient-bump-mapping/#surface-gradient-from-a-tangent-space-normal-vector-without-an-explicit-tangent-basis
@if(MESHLET_MESH_MATERIAL_PASS)
fn calculate_world_tangent(
    world_normal: vec3<f32>,
    ddx_world_position: vec3<f32>,
    ddy_world_position: vec3<f32>,
    ddx_uv: vec2<f32>,
    ddy_uv: vec2<f32>,
) -> vec4<f32> {
    // Project the position gradients onto the tangent plane
    let ddx_world_position_s = ddx_world_position - dot(ddx_world_position, world_normal) * world_normal;
    let ddy_world_position_s = ddy_world_position - dot(ddy_world_position, world_normal) * world_normal;

    // Compute the jacobian matrix to leverage the chain rule
    let jacobian_sign = sign(ddx_uv.x * ddy_uv.y - ddx_uv.y * ddy_uv.x);

    var world_tangent = jacobian_sign * (ddy_uv.y * ddx_world_position_s - ddx_uv.y * ddy_world_position_s);

    let tangent_len_sq = dot(world_tangent, world_tangent);
    if tangent_len_sq > 1e-12 {
        world_tangent = world_tangent * inverseSqrt(tangent_len_sq);
    } else {
        let up = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(world_normal.y) > 0.99);
        world_tangent = normalize(cross(up, world_normal));
        return vec4(world_tangent, 1.0);
    }

    // The second factor here ensures a consistent handedness between
    // the tangent frame and surface basis w.r.t. screenspace.
    let w = jacobian_sign * sign(dot(ddy_world_position, cross(world_normal, ddx_world_position)));
    let handedness = select(-w, 1.0, w == 0.0);

    return vec4(world_tangent, handedness); // TODO: Unclear why we need to negate this to match mikktspace generated tangents
}
