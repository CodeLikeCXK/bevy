import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import package::meshlet::bindings::InstancedOffset;

@group(0) @binding(0) var meshlet_depth_texture: texture_depth_2d;
@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT) {
@group(0) @binding(1) var<storage, read> meshlet_raster_clusters: array<InstancedOffset>;  // Per cluster
@group(0) @binding(2) var<storage, read> meshlet_instance_material_ids: array<u32>; // Per entity instance
@group(0) @binding(3) var meshlet_visibility_buffer: texture_2d<u32>;
}

/// This pass writes out the depth texture.
@fragment
fn resolve_depth(in: FullscreenVertexOutput) -> @builtin(frag_depth) f32 {
    let depth = textureLoad(meshlet_depth_texture, vec2<u32>(in.position.xy), 0);
    if depth <= 0.0 { discard; }

    return clamp(depth, 0.0, 1.0);
}

/// This pass writes out the material depth texture.
@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
@fragment
fn resolve_material_depth(in: FullscreenVertexOutput) -> @builtin(frag_depth) f32 {
    let coord = vec2<u32>(in.position.xy);
    let depth = textureLoad(meshlet_depth_texture, coord, 0);
    if depth <= 0.0 { discard; }

    let packed_ids = textureLoad(meshlet_visibility_buffer, coord, 0).r;
    let cluster_id = packed_ids >> 7u;
    let instance_id = meshlet_raster_clusters[cluster_id].instance_id;
    let material_id = meshlet_instance_material_ids[instance_id];
    return f32(material_id) / 65535.0;
}
