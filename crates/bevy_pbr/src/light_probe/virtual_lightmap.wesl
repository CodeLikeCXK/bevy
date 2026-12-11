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
    for (var attempt = 0u; attempt < 2u; attempt = attempt + 1u) {
        let dw = select(first_delta, 0, attempt == 0u);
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
fn vlm_lookup_zoned(
    world_pos: vec3<f32>,
    dir_id: u32,
    level: u32,
    texel_size: f32,
    w_step_factor: f32,
    is_shadow: bool,
) -> VlmZonedLookup {
    let slot0 = vlm_select_zone(world_pos);
    let z0 = vlm_params.zones[slot0];
    let tbl0 = select(z0.gi_table, z0.shd_table, is_shadow);
    if (tbl0.z > 0u) {
        let r0 = vlm_lookup_tile_and_uv(
            world_pos,
            dir_id,
            level,
            texel_size,
            w_step_factor,
            tbl0.x,
            tbl0.y,
            tbl0.z,
        );
        if (r0.tile_index != VLM_TILE_NONE) {
            return VlmZonedLookup(slot0, r0.tile_index, r0.local_uv);
        }
    }
    if (vlm_params.zone_grid.z > 1.5) {
        if (abs(world_pos.x - vlm_params.zone_grid.x) < 1.2) {
            let alt_x = slot0 ^ 1u;
            let zx = vlm_params.zones[alt_x];
            let tblx = select(zx.gi_table, zx.shd_table, is_shadow);
            if (tblx.z > 0u) {
                let rx = vlm_lookup_tile_and_uv(
                    world_pos,
                    dir_id,
                    level,
                    texel_size,
                    w_step_factor,
                    tblx.x,
                    tblx.y,
                    tblx.z,
                );
                if (rx.tile_index != VLM_TILE_NONE) {
                    return VlmZonedLookup(alt_x, rx.tile_index, rx.local_uv);
                }
            }
        }
        if (abs(world_pos.z - vlm_params.zone_grid.y) < 1.2) {
            let alt_z = slot0 ^ 2u;
            let zz = vlm_params.zones[alt_z];
            let tblz = select(zz.gi_table, zz.shd_table, is_shadow);
            if (tblz.z > 0u) {
                let rz = vlm_lookup_tile_and_uv(
                    world_pos,
                    dir_id,
                    level,
                    texel_size,
                    w_step_factor,
                    tblz.x,
                    tblz.y,
                    tblz.z,
                );
                if (rz.tile_index != VLM_TILE_NONE) {
                    return VlmZonedLookup(alt_z, rz.tile_index, rz.local_uv);
                }
            }
        }
    }
    return VlmZonedLookup(slot0, VLM_TILE_NONE, vec2<f32>(0.0));
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_dir_level(world_pos: vec3<f32>, dir_id: u32, level: u32) -> VlmGiSample {
    let texel_size = vlm_params.texel_size_min * f32(1u << level);
    let lookup = vlm_lookup_zoned(world_pos, dir_id, level, texel_size, 2.0, false);
    if (lookup.tile_index == VLM_TILE_NONE) {
        return VlmGiSample(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec3<f32>(0.0));
    }

    let zone = vlm_params.zones[lookup.slot];
    let tiles_per_row = max(zone.gi_atlas.x, 1u);
    let tiles_per_layer = max(zone.gi_atlas.y, 1u);
    let tile_stride = max(zone.gi_atlas.z & 0xFFFFu, 1u);
    let core_size = f32(max(zone.gi_atlas.z >> 16u, 1u));
    let packed_idx = zone.gi_atlas.w + lookup.tile_index;
    let layer = zone.gi_table.w + packed_idx / tiles_per_layer;
    let in_layer = packed_idx % tiles_per_layer;
    let tile_col = in_layer % tiles_per_row;
    let tile_row = in_layer / tiles_per_row;
    let scaled_uv = lookup.local_uv * (core_size / 8.0);
    let atlas_px = vec2<f32>(f32(tile_col * tile_stride + 1u), f32(tile_row * tile_stride + 1u)) + scaled_uv;
    let atlas_uv = atlas_px * vlm_params.inv_atlas_size;

    let sample = textureSampleLevel(vlm_atlas_texture, vlm_atlas_sampler, atlas_uv, i32(layer), 0.0);
    // Guard against unpopulated/truncated all-zero Level-0 texels when coarser levels exist.
    // Note: Rgb9e5Ufloat forces .a = 1.0 even on empty black tiles when dedicated shadow layer is active.
    if (level == 0u && vlm_params.level_count > 1u) {
        let zero_check = select(
            max(max(sample.r, sample.g), max(sample.b, sample.a)),
            max(max(sample.r, sample.g), sample.b),
            vlm_params.sun_dir_and_has_shadow.w > 0.5,
        );
        if (zero_check <= 1e-5) {
            return VlmGiSample(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec3<f32>(0.0));
        }
    }

    var grad = vec3<f32>(0.0);
    if (vlm_params.near_rt_shadow_fade.w > 0.5) {
        let g_raw = textureSampleLevel(vlm_gradient_atlas_texture, vlm_atlas_sampler, atlas_uv, 0.0).rgb;
        grad = (g_raw * (1023.0 / 511.0) - vec3<f32>(1.0)) * 5.0;
    }
    return VlmGiSample(sample, grad);
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_shadow_dir_level(world_pos: vec3<f32>, dir_id: u32, level: u32) -> f32 {
    let texel_size = vlm_params.shadow_texel_size_min * f32(1u << level);
    let lookup = vlm_lookup_zoned(world_pos, dir_id, level, texel_size, 1.25, true);
    if (lookup.tile_index == VLM_TILE_NONE) {
        return -1.0;
    }

    let zone = vlm_params.zones[lookup.slot];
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
    // Note: 0.0 is valid full shadow in the dedicated R8Unorm layer; only VLM_TILE_NONE returns -1.0.
    return textureSampleLevel(vlm_shadow_atlas_texture, vlm_atlas_sampler, atlas_uv, i32(layer), 0.0).r;
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_shadow_direction(world_pos: vec3<f32>, dir_id: u32, preferred_level: u32) -> f32 {
    if (vlm_params.shadow_level_count <= 1u) {
        return vlm_sample_shadow_dir_level(world_pos, dir_id, 0u);
    }
    var val = vlm_sample_shadow_dir_level(world_pos, dir_id, preferred_level);
    if (val >= 0.0) {
        return val;
    }
    if (preferred_level + 1u < vlm_params.shadow_level_count) {
        val = vlm_sample_shadow_dir_level(world_pos, dir_id, preferred_level + 1u);
    }
    return val;
}

@if(VIRTUAL_LIGHTMAP)
fn vlm_sample_direction(world_pos: vec3<f32>, dir_id: u32, eff_dist: f32) -> VlmGiSample {
    if (vlm_params.level_count <= 1u) {
        return vlm_sample_dir_level(world_pos, dir_id, 0u);
    }

    let d0 = vlm_params.level0_max_distance;
    let d1 = d0 * 2.0;
    var base_level = 0u;
    var blend_t = 0.0;
    if (eff_dist < d0) {
        base_level = 0u;
        blend_t = smoothstep(d0 * 0.72, d0, eff_dist);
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
        blend_t = select(0.0, smoothstep(d1 * 0.72, d1, eff_dist), vlm_params.level_count > 2u);
    } else {
        base_level = min(2u, vlm_params.level_count - 1u);
        blend_t = 0.0;
    }

    var val = vlm_sample_dir_level(world_pos, dir_id, base_level);
    if (val.rgba.a < 0.0) {
        if (base_level + 1u < vlm_params.level_count) {
            return vlm_sample_dir_level(world_pos, dir_id, base_level + 1u);
        }
        return val;
    }

    if (blend_t > 0.001 && base_level + 1u < vlm_params.level_count) {
        let coarser = vlm_sample_dir_level(world_pos, dir_id, base_level + 1u);
        if (coarser.rgba.a >= 0.0) {
            val.rgba = mix(val.rgba, coarser.rgba, blend_t);
            val.grad = mix(val.grad, coarser.grad, blend_t);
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

    let dir0 = vlm_dir_id_from_normal(N);
    let s0 = vlm_sample_direction(world_pos, dir0, eff_dist);

    // Near-field smooth dual-axis blend on ~45-degree slopes; skip beyond 14m to avoid wave-divergent fetches.
    var final_gi = s0;
    var dir1 = dir0;
    var dual_w = 0.0;
    if (view_dist < 14.0) {
        let dir0_vec = vlm_dir_vec(dir0);
        let rem_n = N * (vec3<f32>(1.0) - abs(dir0_vec));
        dir1 = vlm_dir_id_from_normal(rem_n);
        let dir1_vec = vlm_dir_vec(dir1);
        let primary_c = max(dot(abs(N), abs(dir0_vec)), 1e-4);
        let secondary_c = dot(abs(N), abs(dir1_vec));
        let ratio = secondary_c / primary_c;
        dual_w = 0.5 * smoothstep(clamp(vlm_params.direction_blend, 0.65, 0.92), 1.0, ratio);
        if (dual_w > 0.001) {
            let s1 = vlm_sample_direction(world_pos, dir1, eff_dist);
            if (s1.rgba.a >= 0.0) {
                if (s0.rgba.a >= 0.0) {
                    final_gi = VlmGiSample(mix(s0.rgba, s1.rgba, dual_w), mix(s0.grad, s1.grad, dual_w));
                } else {
                    final_gi = s1;
                }
            }
        }
    }

    let has_grad = vlm_params.near_rt_shadow_fade.w > 0.5;
    if (final_gi.rgba.a < 0.0) {
        return VlmSample(vec3<f32>(0.0), 1.0, 0.0, vec3<f32>(0.0), has_grad, false);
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
            let sh0 = vlm_sample_shadow_direction(world_pos, dir0, shadow_pref_level);
            var dedicated_shadow = sh0;
            if (dual_w > 0.001) {
                let sh1 = vlm_sample_shadow_direction(world_pos, dir1, shadow_pref_level);
                if (sh1 >= 0.0) {
                    if (sh0 >= 0.0) {
                        dedicated_shadow = mix(sh0, sh1, dual_w);
                    } else {
                        dedicated_shadow = sh1;
                    }
                }
            }
            if (dedicated_shadow >= 0.0) {
                used_fine_shadow = true;
                raw_sun_vis = dedicated_shadow;
            }
        }
    }

    let sun_vis = mix(1.0, saturate(raw_sun_vis), vlm_params.sun_shadow_strength);
    return VlmSample(
        max(final_gi.rgba.rgb, vec3<f32>(0.0)) * vlm_params.intensity,
        sun_vis,
        1.0,
        final_gi.grad,
        has_grad,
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
                found_tile = tid;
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
