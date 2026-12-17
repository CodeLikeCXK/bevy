import package::render::mesh_view_bindings::{
    vlm_params,
    vlm_tile_buffer,
    vlm_atlas_texture,
    vlm_atlas_sampler,
    vlm_shadow_atlas_texture,
    vlm_gradient_atlas_texture,
};

@if(VIRTUAL_LIGHTMAP)
const VLM_TILE_NONE: u32 = 0xFFFFFFFFu;

@if(VIRTUAL_LIGHTMAP)
struct VlmSample {
    irradiance: vec3<f32>,
    sun_shadow: f32,
    coverage: f32,
    grad: vec3<f32>,
    has_grad: bool,
    used_fine_shadow: bool,
}

@if(VIRTUAL_LIGHTMAP)
struct VlmGiSample {
    rgba: vec4<f32>,
    grad: vec3<f32>,
}

@if(VIRTUAL_LIGHTMAP)
struct VlmTileLookup {
    tile_index: u32,
    local_uv: vec2<f32>,
}

@if(VIRTUAL_LIGHTMAP)
struct VlmZonedLookup {
    slot: u32,
    tile_index: u32,
    local_uv: vec2<f32>,
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_hash_u32(x: u32) -> u32 {
    var a = x;
    a = (a ^ 61u) ^ (a >> 16u);
    a = a + (a << 3u);
    a = a ^ (a >> 4u);
    a = a * 0x27d4eb2du;
    a = a ^ (a >> 15u);
    return a;
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_pcg_u32(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_get_tile_key_masked(tile_u: i32, tile_v: i32, w_slice: i32, dir_id: u32, level: u32, table_mask: u32) -> vec2<u32> {
    let u = bitcast<u32>(tile_u);
    let v = bitcast<u32>(tile_v);
    let w = bitcast<u32>(w_slice);
    let tile_meta = (dir_id & 7u) | ((level & 7u) << 3u);
    let h = vlm_hash_u32(u ^ vlm_hash_u32(v ^ vlm_hash_u32(w ^ vlm_hash_u32(tile_meta))));
    let key = max(h, 1u);
    let slot = vlm_pcg_u32(u + vlm_pcg_u32(v + vlm_pcg_u32(w + vlm_pcg_u32(tile_meta)))) & table_mask;
    return vec2<u32>(key, slot);
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_get_tile_key(tile_u: i32, tile_v: i32, w_slice: i32, dir_id: u32, level: u32) -> vec2<u32> {
    return vlm_get_tile_key_masked(tile_u, tile_v, w_slice, dir_id, level, vlm_params.table_mask);
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_find_tile_in_table(
    tile_u: i32,
    tile_v: i32,
    w_slice: i32,
    dir_id: u32,
    level: u32,
    table_offset: u32,
    table_mask: u32,
    search_count: u32,
) -> u32 {
    let key_slot = vlm_get_tile_key_masked(tile_u, tile_v, w_slice, dir_id, level, table_mask);
    let key = key_slot.x;
    var index = key_slot.y;
    for (var i = 0u; i < search_count; i = i + 1u) {
        let entry = vlm_tile_buffer[table_offset + index];
        if (entry.x == key) {
            return entry.y;
        }
        if (entry.x == 0u) {
            break;
        }
        index = (index + 1u) & table_mask;
    }
    return VLM_TILE_NONE;
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_find_tile(tile_u: i32, tile_v: i32, w_slice: i32, dir_id: u32, level: u32) -> u32 {
    return vlm_find_tile_in_table(
        tile_u,
        tile_v,
        w_slice,
        dir_id,
        level,
        0u,
        vlm_params.table_mask,
        vlm_params.search_count,
    );
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_dir_id_from_normal(n: vec3<f32>) -> u32 {
    let a = abs(n);
    if (a.x >= a.y && a.x >= a.z) {
        return select(1u, 0u, n.x >= 0.0);
    }
    if (a.y >= a.z) {
        return select(3u, 2u, n.y >= 0.0);
    }
    return select(5u, 4u, n.z >= 0.0);
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_dir_vec(dir_id: u32) -> vec3<f32> {
    switch dir_id {
        case 0u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, -1.0); }
    }
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_lookup_tile_and_uv(
    world_pos: vec3<f32>,
    dir_id: u32,
    level: u32,
    texel_size: f32,
    w_step_factor: f32,
    table_offset: u32,
    table_mask: u32,
    search_count: u32,
) -> VlmTileLookup {
    let dir_vec = vlm_dir_vec(dir_id);
    let p = world_pos + dir_vec * (texel_size * 0.15);

    var uv_world: vec2<f32>;
    var w_world: f32;
    if (dir_id < 2u) {
        uv_world = p.yz;
        w_world = p.x;
    } else if (dir_id < 4u) {
        uv_world = p.xz;
        w_world = p.y;
    } else {
        uv_world = p.xy;
        w_world = p.z;
    }

    let w_step = texel_size * w_step_factor;
    let w_scaled = w_world / w_step;
    let w_slice = i32(floor(w_scaled));
    let tile_world_size = texel_size * 8.0;
    let tile_coord_f = floor(uv_world / tile_world_size);
    let tile_u = i32(tile_coord_f.x);
    let tile_v = i32(tile_coord_f.y);

    // Prefer outward depth slice along the surface normal (+1 for +X/+Y/+Z, -1 for -X/-Y/-Z)
    // so 3D relief meshes never fall back into inner wall cavities.
    let is_positive_axis = (dir_id & 1u) == 0u;
    let first_delta = select(
        select(1, -1, fract(w_scaled) <= 0.65),
        select(-1, 1, fract(w_scaled) >= 0.35),
        is_positive_axis,
    );

    var tile_index = VLM_TILE_NONE;
    for (var attempt = 0u; attempt < 3u; attempt = attempt + 1u) {
        let dw = select(select(-first_delta, first_delta, attempt == 1u), 0, attempt == 0u);
        tile_index = vlm_find_tile_in_table(
            tile_u,
            tile_v,
            w_slice + dw,
            dir_id,
            level,
            table_offset,
            table_mask,
            search_count,
        );
        if (tile_index != VLM_TILE_NONE) {
            break;
        }
    }
    let local_uv = clamp((uv_world - tile_coord_f * tile_world_size) / texel_size, vec2<f32>(0.0), vec2<f32>(8.0));
    return VlmTileLookup(tile_index, local_uv);
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_select_zone(world_pos: vec3<f32>) -> u32 {
    if (vlm_params.zone_grid.z <= 1.5) {
        return 0u;
    }
    let zx = select(0u, 1u, world_pos.x >= vlm_params.zone_grid.x);
    let zz = select(0u, 1u, world_pos.z >= vlm_params.zone_grid.y);
    return zx + zz * 2u;
}

@if(VIRTUAL_LIGHTMAP)
struct VlmAltZone {
    slot: u32,
    weight: f32,
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_select_alt_zone(world_pos: vec3<f32>, slot0: u32, half_width: f32) -> VlmAltZone {
    if (vlm_params.zone_grid.z <= 1.5) {
        return VlmAltZone(slot0, 0.0);
    }
    let dx = abs(world_pos.x - vlm_params.zone_grid.x);
    let dz = abs(world_pos.z - vlm_params.zone_grid.y);
    let d_min = min(dx, dz);
    if (d_min >= half_width) {
        return VlmAltZone(slot0, 0.0);
    }
    let alt_slot = select(slot0 ^ 2u, slot0 ^ 1u, dx <= dz);
    let w = 0.5 * (1.0 - smoothstep(0.0, half_width, d_min));
    return VlmAltZone(alt_slot, w);
}

@if(VIRTUAL_LIGHTMAP)
struct VlmZoneProbe {
    alt1: u32,
    alt2: u32,
    blend_w: f32,
    iters: u32,
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_build_zone_probe(world_pos: vec3<f32>, slot0: u32) -> VlmZoneProbe {
    if (vlm_params.zone_grid.z <= 1.5) {
        return VlmZoneProbe(slot0, slot0, 0.0, 1u);
    }
    let dx = abs(world_pos.x - vlm_params.zone_grid.x);
    let dz = abs(world_pos.z - vlm_params.zone_grid.y);
    let d_min = min(dx, dz);
    let d_max = max(dx, dz);
    if (d_min >= 6.0) {
        return VlmZoneProbe(slot0, slot0, 0.0, 1u);
    }
    let alt1 = select(slot0 ^ 2u, slot0 ^ 1u, dx <= dz);
    let alt2 = select(slot0 ^ 1u, slot0 ^ 2u, dx <= dz);
    let blend_w = select(0.0, 0.5 * (1.0 - smoothstep(0.0, 1.5, d_min)), d_min < 1.5);
    let iters = select(2u, 3u, d_max < 6.0);
    return VlmZoneProbe(alt1, alt2, blend_w, iters);
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_lookup_zoned(
    world_pos: vec3<f32>,
    dir_id: u32,
    level: u32,
    texel_size: f32,
    w_step_factor: f32,
    is_shadow: bool,
) -> VlmZonedLookup {
    let slot0 = vlm_select_zone(world_pos);
    let alt = vlm_select_alt_zone(world_pos, slot0, 6.0);
    let iters = select(1u, 2u, alt.slot != slot0);
    for (var zi = 0u; zi < iters; zi = zi + 1u) {
        let slot = select(alt.slot, slot0, zi == 0u);
        let z = vlm_params.zones[slot];
        let tbl = select(z.gi_table, z.shd_table, is_shadow);
        if (tbl.z > 0u) {
            let r = vlm_lookup_tile_and_uv(
                world_pos,
                dir_id,
                level,
                texel_size,
                w_step_factor,
                tbl.x,
                tbl.y,
                tbl.z,
            );
            if (r.tile_index != VLM_TILE_NONE) {
                return VlmZonedLookup(slot, r.tile_index, r.local_uv);
            }
        }
    }
    return VlmZonedLookup(slot0, VLM_TILE_NONE, vec2<f32>(0.0));
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_unpack_quad_sun_vis(packed_byte: u32, local_uv: vec2<f32>) -> f32 {
    let q00 = f32(packed_byte & 3u) * (1.0 / 3.0);
    let q10 = f32((packed_byte >> 2u) & 3u) * (1.0 / 3.0);
    let q01 = f32((packed_byte >> 4u) & 3u) * (1.0 / 3.0);
    let q11 = f32((packed_byte >> 6u) & 3u) * (1.0 / 3.0);
    let tx = saturate((local_uv.x - 2.0) * 0.25);
    let ty = saturate((local_uv.y - 2.0) * 0.25);
    return mix(mix(q00, q10, tx), mix(q01, q11, tx), ty);
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_gi_in_slot(
    slot: u32,
    world_pos: vec3<f32>,
    dir_id: u32,
    level: u32,
    texel_size: f32,
    sample_grad: bool,
) -> VlmGiSample {
    let zone = vlm_params.zones[slot];
    if (zone.gi_table.z == 0u) {
        return VlmGiSample(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec3<f32>(0.0));
    }
    let lookup = vlm_lookup_tile_and_uv(
        world_pos,
        dir_id,
        level,
        texel_size,
        2.0,
        zone.gi_table.x,
        zone.gi_table.y,
        zone.gi_table.z,
    );
    if (lookup.tile_index == VLM_TILE_NONE) {
        return VlmGiSample(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec3<f32>(0.0));
    }

    let raw_tile = lookup.tile_index;
    let actual_tile_idx = raw_tile & 0x00FFFFFFu;
    let packed_sun_vis = vlm_unpack_quad_sun_vis(raw_tile >> 24u, lookup.local_uv);

    let tiles_per_row = max(zone.gi_atlas.x, 1u);
    let tiles_per_layer = max(zone.gi_atlas.y, 1u);
    let tile_stride = max(zone.gi_atlas.z & 0xFFFFu, 1u);
    let core_size = f32(max(zone.gi_atlas.z >> 16u, 1u));
    let packed_idx = zone.gi_atlas.w + actual_tile_idx;
    let layer = zone.gi_table.w + packed_idx / tiles_per_layer;
    let in_layer = packed_idx % tiles_per_layer;
    let tile_col = in_layer % tiles_per_row;
    let tile_row = in_layer / tiles_per_row;
    let scaled_uv = lookup.local_uv * (core_size / 8.0);
    let atlas_px = vec2<f32>(f32(tile_col * tile_stride + 1u), f32(tile_row * tile_stride + 1u)) + scaled_uv;
    let atlas_uv = atlas_px * vlm_params.inv_atlas_size;

    var sample = textureSampleLevel(vlm_atlas_texture, vlm_atlas_sampler, atlas_uv, i32(layer), 0.0);
    // Tighten empty-tile guard to 1e-7 so dim indoor shadow regions do not fall back into coarse quad blocks.
    if (level == 0u && vlm_params.level_count > 1u) {
        let zero_check = select(
            max(max(sample.r, sample.g), max(sample.b, sample.a)),
            max(max(sample.r, sample.g), sample.b),
            vlm_params.sun_dir_and_has_shadow.w > 0.5,
        );
        if (zero_check <= 1e-7) {
            return VlmGiSample(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec3<f32>(0.0));
        }
    }
    let uses_rgb9e5 = vlm_params.quality_params.w > 0.5;
    if (uses_rgb9e5) {
        sample.a = packed_sun_vis;
    }

    var grad = vec3<f32>(0.0);
    if (sample_grad && vlm_params.near_rt_shadow_fade.w > 0.5 && vlm_params.quality_params.x > 0.01) {
        let g_raw = textureSampleLevel(vlm_gradient_atlas_texture, vlm_atlas_sampler, atlas_uv, 0.0).rgb;
        grad = (g_raw * (1023.0 / 511.0) - vec3<f32>(1.0)) * 5.0;
    }
    return VlmGiSample(sample, grad);
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_dir_level(world_pos: vec3<f32>, dir_id: u32, level: u32, sample_grad: bool) -> VlmGiSample {
    let texel_size = vlm_params.texel_size_min * f32(1u << level);
    let slot0 = vlm_select_zone(world_pos);
    let zp = vlm_build_zone_probe(world_pos, slot0);
    var res = VlmGiSample(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec3<f32>(0.0));
    for (var zi = 0u; zi < zp.iters; zi = zi + 1u) {
        let slot = select(select(zp.alt2, zp.alt1, zi == 1u), slot0, zi == 0u);
        let s = vlm_sample_gi_in_slot(slot, world_pos, dir_id, level, texel_size, sample_grad);
        if (s.rgba.a >= 0.0) {
            if (res.rgba.a < 0.0) {
                res = s;
            } else if (zi == 1u && zp.blend_w > 0.001) {
                res.rgba = mix(res.rgba, s.rgba, zp.blend_w);
                res.grad = mix(res.grad, s.grad, zp.blend_w);
            }
            if (zi > 0u || zp.blend_w <= 0.001) {
                break;
            }
        }
    }
    return res;
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_shadow_in_slot(slot: u32, world_pos: vec3<f32>, dir_id: u32, level: u32, texel_size: f32) -> f32 {
    let zone = vlm_params.zones[slot];
    if (zone.shd_table.z == 0u) {
        return -1.0;
    }
    let lookup = vlm_lookup_tile_and_uv(
        world_pos,
        dir_id,
        level,
        texel_size,
        1.25,
        zone.shd_table.x,
        zone.shd_table.y,
        zone.shd_table.z,
    );
    if (lookup.tile_index == VLM_TILE_NONE) {
        return -1.0;
    }

    let tiles_per_row = max(zone.shd_atlas.x, 1u);
    let tiles_per_layer = max(zone.shd_atlas.y, 1u);
    let tile_stride = max(zone.shd_atlas.z & 0xFFFFu, 1u);
    let core_size = f32(max(zone.shd_atlas.z >> 16u, 1u));
    let packed_idx = zone.shd_atlas.w + lookup.tile_index;
    let layer = zone.shd_table.w + packed_idx / tiles_per_layer;
    let in_layer = packed_idx % tiles_per_layer;
    let tile_col = in_layer % tiles_per_row;
    let tile_row = in_layer / tiles_per_row;
    // C1-continuous smooth-bilinear sub-texel curve (zero extra texture fetches, seamless across 1px tile borders)
    let scaled_uv = lookup.local_uv * (core_size / 8.0);
    let atlas_px = vec2<f32>(f32(tile_col * tile_stride + 1u), f32(tile_row * tile_stride + 1u)) + scaled_uv;
    let u = atlas_px - 0.5;
    let uf = fract(u);
    let smooth_px = (u - uf) + uf * uf * (3.0 - 2.0 * uf) + 0.5;
    let atlas_uv = smooth_px * vlm_params.shadow_inv_atlas_size;
    return textureSampleLevel(vlm_shadow_atlas_texture, vlm_atlas_sampler, atlas_uv, i32(layer), 0.0).r;
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_shadow_dir_level(world_pos: vec3<f32>, dir_id: u32, level: u32) -> f32 {
    let texel_size = vlm_params.shadow_texel_size_min * f32(1u << level);
    let slot0 = vlm_select_zone(world_pos);
    let zp = vlm_build_zone_probe(world_pos, slot0);
    var res = -1.0;
    for (var zi = 0u; zi < zp.iters; zi = zi + 1u) {
        let slot = select(select(zp.alt2, zp.alt1, zi == 1u), slot0, zi == 0u);
        let s = vlm_sample_shadow_in_slot(slot, world_pos, dir_id, level, texel_size);
        if (s >= 0.0) {
            if (res < 0.0) {
                res = s;
            } else if (zi == 1u && zp.blend_w > 0.001) {
                res = mix(res, s, zp.blend_w);
            }
            if (zi > 0u || zp.blend_w <= 0.001) {
                break;
            }
        }
    }
    return res;
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_shadow_direction(world_pos: vec3<f32>, dir_id: u32, preferred_level: u32) -> f32 {
    let start_level = select(0u, preferred_level, vlm_params.shadow_level_count > 1u);
    let max_iters = select(1u, 2u, start_level + 1u < vlm_params.shadow_level_count);
    for (var li = 0u; li < max_iters; li = li + 1u) {
        let val = vlm_sample_shadow_dir_level(world_pos, dir_id, start_level + li);
        if (val >= 0.0) {
            return val;
        }
    }
    return -1.0;
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_direction(
    world_pos: vec3<f32>,
    dir_id: u32,
    eff_dist: f32,
    allow_grad: bool,
    allow_level_blend: bool,
) -> VlmGiSample {
    let d0 = vlm_params.level0_max_distance;
    let d1 = d0 * 2.0;
    let blend_start = clamp(vlm_params.quality_params.z, 0.5, 0.98);
    var base_level = 0u;
    var blend_t = 0.0;
    if (vlm_params.level_count > 1u) {
        if (eff_dist < d0) {
            base_level = 0u;
            blend_t = smoothstep(d0 * blend_start, d0, eff_dist);
            if (vlm_params.zone_grid.z > 1.5 && vlm_params.zone_grid.w > 0.01) {
                let pb = vlm_params.primary_bounds_xz;
                let d_edge = min(
                    min(world_pos.x - pb.x, pb.z - world_pos.x),
                    min(world_pos.z - pb.y, pb.w - world_pos.z),
                );
                let border_blend = 1.0 - smoothstep(0.0, vlm_params.zone_grid.w, d_edge);
                blend_t = max(blend_t, border_blend);
            }
        } else if (eff_dist < d1 || vlm_params.level_count <= 2u) {
            base_level = 1u;
            blend_t = select(0.0, smoothstep(d1 * blend_start, d1, eff_dist), vlm_params.level_count > 2u);
        } else {
            base_level = min(2u, vlm_params.level_count - 1u);
            blend_t = 0.0;
        }
    }

    var val = VlmGiSample(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec3<f32>(0.0));
    let max_iters = select(1u, 2u, base_level + 1u < vlm_params.level_count);
    for (var li = 0u; li < max_iters; li = li + 1u) {
        let cur_grad = select(allow_grad && val.rgba.a < 0.0, allow_grad, li == 0u);
        let s = vlm_sample_dir_level(world_pos, dir_id, base_level + li, cur_grad);
        if (li == 0u) {
            val = s;
            if (val.rgba.a >= 0.0 && (!allow_level_blend || blend_t <= 0.001)) {
                break;
            }
        } else if (s.rgba.a >= 0.0) {
            if (val.rgba.a < 0.0) {
                val = s;
            } else {
                val.rgba = mix(val.rgba, s.rgba, blend_t);
            }
        }
    }
    return val;
}

@if(VIRTUAL_LIGHTMAP)
fn sample_virtual_lightmap(world_pos: vec3<f32>, N: vec3<f32>, view_dist: f32, V: vec3<f32>) -> VlmSample {
    // Grazing-angle LOD distance adjustment + smooth adjacent-level blending
    let level_angle = clamp(vlm_params.near_rt_shadow_fade.z, 0.05, 1.0);
    let cos_view = abs(dot(N, V));
    let eff_dist = view_dist / max(cos_view, level_angle);

    let dir_gi_max_dist = vlm_params.quality_params.x;
    let dual_max_dist = vlm_params.quality_params.y;
    let has_baked_grad = vlm_params.near_rt_shadow_fade.w > 0.5;
    let want_grad = has_baked_grad && (dir_gi_max_dist > 0.01) && (view_dist < dir_gi_max_dist);

    let dir0 = vlm_dir_id_from_normal(N);
    var dir1 = dir0;
    var dual_w = 0.0;
    if (dual_max_dist > 0.01 && view_dist < dual_max_dist) {
        let dir0_vec = vlm_dir_vec(dir0);
        let rem_n = N * (vec3<f32>(1.0) - abs(dir0_vec));
        dir1 = vlm_dir_id_from_normal(rem_n);
        let dir1_vec = vlm_dir_vec(dir1);
        let primary_c = max(dot(abs(N), abs(dir0_vec)), 1e-4);
        let secondary_c = dot(abs(N), abs(dir1_vec));
        let ratio = secondary_c / primary_c;
        dual_w = 0.5 * smoothstep(clamp(vlm_params.direction_blend, 0.65, 0.92), 1.0, ratio);
    }

    // Near-field smooth dual-axis blend on ~45-degree slopes; runtime-bounded loop prevents inlining blowup.
    var final_gi = VlmGiSample(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec3<f32>(0.0));
    let gi_iters = select(1u, 2u, dual_w > 0.001);
    for (var di = 0u; di < gi_iters; di = di + 1u) {
        let d = select(dir1, dir0, di == 0u);
        let s = vlm_sample_direction(world_pos, d, eff_dist, want_grad && (di == 0u), di == 0u);
        if (di == 0u) {
            final_gi = s;
            if (want_grad) {
                let grad_fade = 1.0 - smoothstep(dir_gi_max_dist * 0.75, dir_gi_max_dist, view_dist);
                final_gi.grad *= grad_fade;
            }
        } else if (s.rgba.a >= 0.0) {
            if (final_gi.rgba.a >= 0.0) {
                final_gi = VlmGiSample(mix(final_gi.rgba, s.rgba, dual_w), final_gi.grad);
            } else {
                final_gi = s;
            }
        }
    }

    if (final_gi.rgba.a < 0.0) {
        return VlmSample(vec3<f32>(0.0), 1.0, 0.0, vec3<f32>(0.0), has_baked_grad, false);
    }

    var raw_sun_vis = final_gi.rgba.a;
    var used_fine_shadow = false;
    if (vlm_params.sun_dir_and_has_shadow.w > 0.5) {
        if (dot(N, vlm_params.sun_dir_and_has_shadow.xyz) <= -0.01) {
            raw_sun_vis = 0.0;
        } else {
            // Query dedicated R8Unorm sun shadow across all distances (GI uses Rgb9e5 without alpha).
            let shadow_pref_level = select(
                0u,
                min(1u, vlm_params.shadow_level_count - 1u),
                vlm_params.shadow_level_count > 1u && eff_dist > vlm_params.level0_max_distance,
            );
            var dedicated_shadow = -1.0;
            let sh_iters = select(1u, 2u, dual_w > 0.001);
            for (var di = 0u; di < sh_iters; di = di + 1u) {
                let d = select(dir1, dir0, di == 0u);
                let sh = vlm_sample_shadow_direction(world_pos, d, shadow_pref_level);
                if (di == 0u) {
                    dedicated_shadow = sh;
                    if (dedicated_shadow >= 0.0 && !(dual_w > 0.05 && view_dist < dual_max_dist)) {
                        break;
                    }
                } else if (sh >= 0.0) {
                    if (dedicated_shadow >= 0.0) {
                        dedicated_shadow = mix(dedicated_shadow, sh, dual_w);
                    } else {
                        dedicated_shadow = sh;
                    }
                }
            }
            if (dedicated_shadow >= 0.0) {
                used_fine_shadow = true;
                raw_sun_vis = dedicated_shadow;
            } else if (vlm_params.level_count > 1u
                && (vlm_params.quality_params.w > 0.5)
                && (eff_dist >= vlm_params.level0_max_distance * 0.70 || vlm_params.zone_grid.z > 1.5))
            {
                let l0_lookup = vlm_lookup_zoned(world_pos, dir0, 0u, vlm_params.texel_size_min, 2.0, false);
                if (l0_lookup.tile_index != VLM_TILE_NONE) {
                    raw_sun_vis = vlm_unpack_quad_sun_vis(l0_lookup.tile_index >> 24u, l0_lookup.local_uv);
                }
            }
        }
    }

    let sun_vis = mix(1.0, saturate(raw_sun_vis), vlm_params.sun_shadow_strength);
    return VlmSample(
        max(final_gi.rgba.rgb, vec3<f32>(0.0)) * vlm_params.intensity,
        sun_vis,
        1.0,
        final_gi.grad,
        has_baked_grad,
        used_fine_shadow,
    );
}

@if(VIRTUAL_LIGHTMAP && AO_DEBUG_VLM_TILES)
fn virtual_lightmap_debug_tile_color(world_pos: vec3<f32>, N: vec3<f32>, view_dist: f32) -> vec3<f32> {
    var level = select(
        0u,
        min(1u, vlm_params.level_count - 1u),
        vlm_params.level_count > 1u && view_dist > vlm_params.level0_max_distance,
    );
    let dir_id = vlm_dir_id_from_normal(N);
    let dir_vec = vlm_dir_vec(dir_id);

    var found_tile = VLM_TILE_NONE;
    var found_texel = vec2<i32>(0);
    var found_key = 0u;

    for (var attempt = 0u; attempt < 2u; attempt = attempt + 1u) {
        let cur_level = select(level, min(level + 1u, vlm_params.level_count - 1u), attempt == 1u);
        let texel_size = vlm_params.texel_size_min * f32(1u << cur_level);
        let p = world_pos + dir_vec * (texel_size * 0.15);
        var uv_world: vec2<f32>;
        var w_world: f32;
        if (dir_id < 2u) {
            uv_world = p.yz;
            w_world = p.x;
        } else if (dir_id < 4u) {
            uv_world = p.xz;
            w_world = p.y;
        } else {
            uv_world = p.xy;
            w_world = p.z;
        }
        let w_step = texel_size * 2.0;
        let w_scaled = w_world / w_step;
        let w_slice = i32(floor(w_scaled));
        let tile_world_size = texel_size * 8.0;
        let tile_coord_f = floor(uv_world / tile_world_size);
        let tile_u = i32(tile_coord_f.x);
        let tile_v = i32(tile_coord_f.y);

        let slot = vlm_select_zone(p);
        let z = vlm_params.zones[slot];
        var tid = VLM_TILE_NONE;
        var used_w = w_slice;
        if (z.gi_table.z > 0u) {
            tid = vlm_find_tile_in_table(tile_u, tile_v, w_slice, dir_id, cur_level, z.gi_table.x, z.gi_table.y, z.gi_table.z);
            if (tid == VLM_TILE_NONE) {
                let is_positive_axis = (dir_id & 1u) == 0u;
                let delta = select(
                    select(1, -1, fract(w_scaled) <= 0.65),
                    select(-1, 1, fract(w_scaled) >= 0.35),
                    is_positive_axis,
                );
                used_w = w_slice + delta;
                tid = vlm_find_tile_in_table(tile_u, tile_v, used_w, dir_id, cur_level, z.gi_table.x, z.gi_table.y, z.gi_table.z);
                if (tid == VLM_TILE_NONE) {
                    used_w = w_slice - delta;
                    tid = vlm_find_tile_in_table(tile_u, tile_v, used_w, dir_id, cur_level, z.gi_table.x, z.gi_table.y, z.gi_table.z);
                }
            }
            if (tid != VLM_TILE_NONE) {
                found_tile = tid & 0x00FFFFFFu;
                found_texel = vec2<i32>(floor((uv_world - tile_coord_f * tile_world_size) / texel_size));
                found_key = vlm_get_tile_key_masked(tile_u, tile_v, used_w, dir_id, cur_level, z.gi_table.y).x;
                level = cur_level;
                break;
            }
        }
        if (vlm_params.level_count <= 1u) {
            break;
        }
    }

    if (found_tile == VLM_TILE_NONE) {
        // Highlight uncovered hole pixels in bright magenta.
        return vec3<f32>(1.0, 0.0, 0.75);
    }

    let r = f32((found_key >> 0u) & 255u) / 255.0;
    let g = f32((found_key >> 8u) & 255u) / 255.0;
    let b = f32((found_key >> 16u) & 255u) / 255.0;
    let tile_color = vec3<f32>(0.22) + vec3<f32>(r, g, b) * 0.78;
    let checker = select(0.72, 1.0, ((found_texel.x + found_texel.y) & 1) == 0);
    // Subtle dark border on level 1 to visually distinguish LOD levels.
    let level_tint = select(vec3<f32>(1.0), vec3<f32>(0.75, 0.9, 1.0), level > 0u);
    return tile_color * checker * level_tint;
}
