// GPU Compute Shader for offline Surface SpatialHash Virtual Lightmap baking.
// Mirrors CPU vlm_baker.rs math bit-for-bit:
//   - bake_direct_main: directional sun soft shadow (A) + static local lights direct diffuse + shadows
//   - bake_bounce_main: cosine-weighted hemisphere path tracing using the SpatialHash itself as a Radiance Cache

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const QBVH_LEAF_BIT: u32 = 0x80000000u;
const QBVH_EMPTY: u32 = 0xFFFFFFFFu;
const QBVH_STACK_SIZE: u32 = 20u;
const VLM_TILE_NONE: u32 = 0xFFFFFFFFu;
const TRIS_PER_BUFFER: u32 = 8388608u; // 8.38M tris * 48B = 384 MB (< 512 MB DX12 limit)
const TRI_FLAG_EMISSIVE: u32 = 1u << 16u;
const TRI_FLAG_DOUBLE_SIDED: u32 = 1u << 17u;
const TRI_FLAG_HAS_ALPHA_MASK: u32 = 1u << 18u;
const LOCAL_LIGHT_SHADOW_RAYS: u32 = 6u;
const GRADIENT_COSINE_MIN: f32 = 0.2;
const LUMA_WEIGHTS: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
const R2_A1: f32 = 0.75487766;
const R2_A2: f32 = 0.5698403;

struct BakeParams {
    // Dispatch chunking & sample batching (prevents Windows 2s TDR on low-end GPUs)
    active_offset: u32,
    active_count: u32,
    sample_start: u32,
    sample_batch_count: u32,

    total_samples: u32,
    bounce_salt: u32,
    sun_shadow_rays: u32,
    local_light_count: u32,

    // SpatialHash lookup parameters
    table_mask: u32,
    search_count: u32,
    level_count: u32,
    sky_width: u32,

    sky_height: u32,
    node_count: u32,
    local_light_clearance: f32,
    local_light_radius: f32,

    // Sun & lighting parameters
    sun_dir_and_cos_cone: vec4<f32>,
    sun_color_and_illuminance: vec4<f32>,

    // Scalar floats
    base_texel_size: f32,
    gi_scale: f32,
    sky_yaw_rad: f32,
    sky_scale: f32,

    has_alpha_masks: u32,
    firefly_max_lum: f32,
    has_translucent: u32,
    tri_count: u32,
};

struct QbvhNode {
    child_min_x: vec4<f32>,
    child_max_x: vec4<f32>,
    child_min_y: vec4<f32>,
    child_max_y: vec4<f32>,
    child_min_z: vec4<f32>,
    child_max_z: vec4<f32>,
    children: vec4<u32>,
};

struct GpuTriHot {
    p0: vec3<f32>,
    flags_and_pass: u32,
    e1: vec3<f32>,
    geom_n_oct: u32,
    e2: vec3<f32>,
    albedo_rgba8: u32,
};

struct GpuLocalLight {
    pos_and_range: vec4<f32>,
    forward_and_inv_range_sq: vec4<f32>,
    color_and_candela: vec4<f32>,
    // x = is_spot (>0.5), y = cos_inner, z = cos_outer, w = 0
    spot_params: vec4<f32>,
};

struct GpuActiveTexel {
    pos: vec3<f32>,
    tile_texel_idx: u32,
    normal: vec3<f32>,
    level_and_bn: u32,
    // xyz = sun_direct_over_pi, w = sun_vis
    sun_direct_and_vis: vec4<f32>,
    // xyz = local_direct_over_pi, w = 0
    local_direct_and_pad: vec4<f32>,
    // xyz = indirect_over_pi (or running sum across sample batches), w = 0
    indirect_and_pad: vec4<f32>,
    // xyz = local_grad_lum, w = 0
    local_grad_and_pad: vec4<f32>,
    // xyz = indirect_grad_lum (or running sum across sample batches), w = 0
    indirect_grad_and_pad: vec4<f32>,
};

struct GpuShadowTexel {
    pos: vec3<f32>,
    vis_out: f32,
    normal: vec3<f32>,
    level_and_bn: u32,
};

struct RayHit {
    hit: bool,
    t: f32,
    pos: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    emissive: vec3<f32>,
    backface: bool,
};

struct ClosestTraceResult {
    hit: RayHit,
    transmission: vec3<f32>,
};

struct GpuProbeJob {
    pos: vec3<f32>,
    axis_id: u32,
    out_rgb_and_backface: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: BakeParams;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<QbvhNode>;
@group(0) @binding(2) var<storage, read> tris_0: array<GpuTriHot>;
@group(0) @binding(3) var<storage, read_write> active_texels: array<GpuActiveTexel>;
@group(0) @binding(4) var<storage, read_write> tile_cache_write: array<vec4<f32>>;

// Pass 1 only
@group(0) @binding(5) var<storage, read> lights: array<GpuLocalLight>;

// Pass 2 only
@group(0) @binding(6) var<storage, read> sky_pixels: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> tile_table: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read> tile_cache_read: array<vec4<f32>>;

// Overflow triangle buffers beyond TRIS_PER_BUFFER (supports up to 4 * 8.38M - 4096 ≈ 33.55M tris on GPU)
@group(0) @binding(9) var<storage, read> tris_1: array<GpuTriHot>;

// Shadow-only streaming pass
@group(0) @binding(10) var<storage, read_write> shadow_texels: array<GpuShadowTexel>;

// QBVH leaf_tri_indices + AlphaMask packed table
@group(0) @binding(11) var<storage, read> alpha_data: array<u32>;

// Probe bake jobs
@group(0) @binding(12) var<storage, read_write> probe_jobs: array<GpuProbeJob>;

@group(0) @binding(13) var<storage, read> tris_2: array<GpuTriHot>;
@group(0) @binding(14) var<storage, read> tris_3: array<GpuTriHot>;
@group(0) @binding(15) var blue_noise_tex: texture_2d<f32>;
// Cold triangle attributes (n0_oct, n1_oct, n2_oct, rgb9e5 emissive), only bound & fetched on closest hit
@group(0) @binding(16) var<storage, read> tris_cold: array<vec4<u32>>;

fn load_tri_hot(tri_idx: u32) -> GpuTriHot {
    if (params.tri_count <= TRIS_PER_BUFFER || tri_idx < TRIS_PER_BUFFER) {
        return tris_0[tri_idx];
    }
    if (tri_idx < TRIS_PER_BUFFER * 2u) {
        return tris_1[tri_idx - TRIS_PER_BUFFER];
    }
    if (tri_idx < TRIS_PER_BUFFER * 3u) {
        return tris_2[tri_idx - TRIS_PER_BUFFER * 2u];
    }
    return tris_3[tri_idx - TRIS_PER_BUFFER * 3u];
}

fn unpack_rgb9e5(val: u32) -> vec3<f32> {
    if (val == 0u) {
        return vec3<f32>(0.0);
    }
    let rm = f32(val & 0x1FFu);
    let gm = f32((val >> 9u) & 0x1FFu);
    let bm = f32((val >> 18u) & 0x1FFu);
    let exp_i = i32((val >> 27u) & 0x1Fu) - 24;
    let scale = exp2(f32(exp_i));
    return vec3<f32>(rm, gm, bm) * scale;
}

// ============================================================================
// Hash & SpatialHash helpers (identical to vlm_baker.rs & virtual_lightmap.wesl)
// ============================================================================

fn vlm_hash_u32(x: u32) -> u32 {
    var a = x;
    a = (a ^ 61u) ^ (a >> 16u);
    a = a + (a << 3u);
    a = a ^ (a >> 4u);
    a = a * 0x27d4eb2du;
    a = a ^ (a >> 15u);
    return a;
}

fn vlm_pcg_u32(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn vlm_get_tile_key(tile_u: i32, tile_v: i32, w_slice: i32, dir_id: u32, level: u32) -> vec2<u32> {
    let u = bitcast<u32>(tile_u);
    let v = bitcast<u32>(tile_v);
    let w = bitcast<u32>(w_slice);
    let tile_meta = (dir_id & 7u) | ((level & 7u) << 3u);
    let h = vlm_hash_u32(u ^ vlm_hash_u32(v ^ vlm_hash_u32(w ^ vlm_hash_u32(tile_meta))));
    let key = max(h, 1u);
    let slot = vlm_pcg_u32(u + vlm_pcg_u32(v + vlm_pcg_u32(w + vlm_pcg_u32(tile_meta)))) & params.table_mask;
    return vec2<u32>(key, slot);
}

fn vlm_find_tile(tile_u: i32, tile_v: i32, w_slice: i32, dir_id: u32, level: u32) -> u32 {
    let key_slot = vlm_get_tile_key(tile_u, tile_v, w_slice, dir_id, level);
    let key = key_slot.x;
    var index = key_slot.y;
    for (var i = 0u; i < params.search_count; i = i + 1u) {
        let entry = tile_table[index];
        if (entry.x == key) {
            return entry.y;
        }
        if (entry.x == 0u) {
            break;
        }
        index = (index + 1u) & params.table_mask;
    }
    return VLM_TILE_NONE;
}

fn dir_id_from_normal(n: vec3<f32>) -> u32 {
    let a = abs(n);
    if (a.x >= a.y && a.x >= a.z) {
        return select(1u, 0u, n.x >= 0.0);
    }
    if (a.y >= a.z) {
        return select(3u, 2u, n.y >= 0.0);
    }
    return select(5u, 4u, n.z >= 0.0);
}

fn dir_vec_from_id(dir_id: u32) -> vec3<f32> {
    switch dir_id {
        case 0u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, -1.0); }
    }
}

fn lookup_cached_irradiance(p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    let dir_id = dir_id_from_normal(n);
    let dir_vec = dir_vec_from_id(dir_id);

    // Search from coarsest level down to finest (smoother radiance cache, higher hit rate)
    var lvl = i32(params.level_count) - 1;
    loop {
        if (lvl < 0) {
            break;
        }
        let level = u32(lvl);
        let texel_size = params.base_texel_size * f32(1u << level);
        let shifted = p + dir_vec * (texel_size * 0.15);

        var uv_world: vec2<f32>;
        var w_world: f32;
        if (dir_id < 2u) {
            uv_world = shifted.yz;
            w_world = shifted.x;
        } else if (dir_id < 4u) {
            uv_world = shifted.xz;
            w_world = shifted.y;
        } else {
            uv_world = shifted.xy;
            w_world = shifted.z;
        }

        let w_step = texel_size * 2.0;
        let w_scaled = w_world / w_step;
        let w_slice = i32(floor(w_scaled));
        let tile_world_size = texel_size * 8.0;
        let tile_coord_f = floor(uv_world / tile_world_size);
        let tile_u = i32(tile_coord_f.x);
        let tile_v = i32(tile_coord_f.y);
        let tx = u32(clamp(floor((uv_world.x - tile_coord_f.x * tile_world_size) / texel_size), 0.0, 7.0));
        let ty = u32(clamp(floor((uv_world.y - tile_coord_f.y * tile_world_size) / texel_size), 0.0, 7.0));

        let delta = select(-1, 1, fract(w_scaled) >= 0.5);
        for (var attempt = 0u; attempt < 2u; attempt = attempt + 1u) {
            let ws = select(w_slice, w_slice + delta, attempt == 1u);
            let tid = vlm_find_tile(tile_u, tile_v, ws, dir_id, level);
            if (tid != VLM_TILE_NONE) {
                let cached = tile_cache_read[tid * 64u + ty * 8u + tx];
                if (cached.w > 0.5) {
                    return cached;
                }
            }
        }
        lvl = lvl - 1;
    }
    return vec4<f32>(0.0);
}

// ============================================================================
// Sampling & Geometry Unpacking
// ============================================================================

fn unpack_oct_normal(packed: u32) -> vec3<f32> {
    let e = unpack2x16snorm(packed);
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
    }
    return normalize(n);
}

fn sample_blue_noise_raw(x: u32, y: u32) -> vec2<f32> {
    let t = textureLoad(blue_noise_tex, vec2<i32>(i32(x & 63u), i32(y & 63u)), 0);
    let qx = round(t.r * 255.0) * 256.0 + round(t.g * 255.0);
    let qy = round(t.b * 255.0) * 256.0 + round(t.a * 255.0);
    return vec2<f32>(qx / 65535.0, qy / 65535.0);
}

fn sample_blue_noise_r2_start(bn_x: u32, bn_y: u32, dim: u32) -> vec2<f32> {
    let sx = (bn_x + dim * 37u) & 63u;
    let sy = (bn_y + dim * 23u) & 63u;
    return sample_blue_noise_raw(sx, sy);
}

fn eval_r2_step(start: vec2<f32>, sample_idx: u32) -> vec2<f32> {
    let step = f32(sample_idx) + 0.5;
    return fract(start + vec2<f32>(step * R2_A1, step * R2_A2));
}

fn sample_blue_noise_r2(bn_x: u32, bn_y: u32, sample_idx: u32, dim: u32) -> vec2<f32> {
    return eval_r2_step(sample_blue_noise_r2_start(bn_x, bn_y, dim), sample_idx);
}

fn hemisphere_sector(rnd: vec2<f32>) -> u32 {
    if (rnd.y < 0.35) {
        return select(0u, 1u, rnd.x >= 0.5);
    }
    return 2u + min(u32(rnd.x * 6.0), 5u);
}

fn light_gradient_weighted(n: vec3<f32>, w: vec3<f32>, contrib: vec3<f32>) -> vec3<f32> {
    let lum = dot(contrib, LUMA_WEIGHTS);
    if (lum <= 0.0) {
        return vec3<f32>(0.0);
    }
    let cos_theta = max(dot(n, w), GRADIENT_COSINE_MIN);
    let tangent_dir = w - n * dot(n, w);
    return tangent_dir * (lum / cos_theta);
}

fn build_orthonormal_basis(n: vec3<f32>) -> mat2x3<f32> {
    if (n.z < -0.9999999) {
        return mat2x3<f32>(vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(-1.0, 0.0, 0.0));
    }
    let a = 1.0 / (1.0 + n.z);
    let b = -n.x * n.y * a;
    let t = vec3<f32>(1.0 - n.x * n.x * a, b, -n.x);
    let bt = vec3<f32>(b, 1.0 - n.y * n.y * a, -n.y);
    return mat2x3<f32>(t, bt);
}

fn sample_cone_dir(axis: vec3<f32>, cos_max_angle: f32, u1: f32, u2: f32) -> vec3<f32> {
    let cos_theta = 1.0 - u1 * (1.0 - cos_max_angle);
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let phi = TAU * u2;
    let basis = build_orthonormal_basis(axis);
    return normalize(basis[0] * (cos(phi) * sin_theta) + basis[1] * (sin(phi) * sin_theta) + axis * cos_theta);
}

fn sample_sky(dir: vec3<f32>) -> vec3<f32> {
    if (params.sky_width == 0u || params.sky_height == 0u) {
        let up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
        let ground = vec3<f32>(0.14, 0.13, 0.12);
        let horizon = vec3<f32>(0.62, 0.72, 0.86);
        let zenith = vec3<f32>(0.38, 0.58, 0.95);
        let c = select(mix(horizon, zenith, (up - 0.5) * 2.0), mix(ground, horizon, up * 2.0), up < 0.5);
        return c * params.sky_scale;
    }
    let sin_y = sin(-params.sky_yaw_rad);
    let cos_y = cos(-params.sky_yaw_rad);
    let rx = dir.x * cos_y + dir.z * sin_y;
    let rz = -dir.x * sin_y + dir.z * cos_y;
    let ry = clamp(dir.y, -1.0, 1.0);

    var u = atan2(rz, rx) / TAU + 0.5;
    u = u - floor(u);
    let v = clamp(acos(ry) / PI, 0.0, 1.0);
    let ix = min(u32(u * f32(params.sky_width)), params.sky_width - 1u);
    let iy = min(u32(v * f32(params.sky_height)), params.sky_height - 1u);
    return sky_pixels[iy * params.sky_width + ix].xyz * params.sky_scale;
}

// ============================================================================
// 4-Wide QBVH Ray Tracing & Translucent Transmission
// ============================================================================

struct Aabb4Result {
    d: vec4<f32>,
    c: vec4<u32>,
};

fn safe_inv_dir(dir: vec3<f32>) -> vec3<f32> {
    let sx = select(-1.0, 1.0, dir.x >= 0.0);
    let sy = select(-1.0, 1.0, dir.y >= 0.0);
    let sz = select(-1.0, 1.0, dir.z >= 0.0);
    return vec3<f32>(sx, sy, sz) / max(abs(dir), vec3<f32>(1e-8));
}

fn intersect_4_aabbs(
    neg_orig_inv: vec3<f32>,
    inv_dir: vec3<f32>,
    qn: QbvhNode,
    t_min: f32,
    t_max: f32,
) -> Aabb4Result {
    let tx0 = fma(qn.child_min_x, vec4<f32>(inv_dir.x), vec4<f32>(neg_orig_inv.x));
    let tx1 = fma(qn.child_max_x, vec4<f32>(inv_dir.x), vec4<f32>(neg_orig_inv.x));
    let ty0 = fma(qn.child_min_y, vec4<f32>(inv_dir.y), vec4<f32>(neg_orig_inv.y));
    let ty1 = fma(qn.child_max_y, vec4<f32>(inv_dir.y), vec4<f32>(neg_orig_inv.y));
    let tz0 = fma(qn.child_min_z, vec4<f32>(inv_dir.z), vec4<f32>(neg_orig_inv.z));
    let tz1 = fma(qn.child_max_z, vec4<f32>(inv_dir.z), vec4<f32>(neg_orig_inv.z));
    let enter = max(max(max(min(tx0, tx1), min(ty0, ty1)), min(tz0, tz1)), vec4<f32>(t_min));
    let exit = min(min(min(max(tx0, tx1), max(ty0, ty1)), max(tz0, tz1)), vec4<f32>(t_max));
    let miss_val = 1e30;
    var d = vec4<f32>(
        select(miss_val, enter.x, (qn.children.x != QBVH_EMPTY) && (enter.x <= exit.x)),
        select(miss_val, enter.y, (qn.children.y != QBVH_EMPTY) && (enter.y <= exit.y)),
        select(miss_val, enter.z, (qn.children.z != QBVH_EMPTY) && (enter.z <= exit.z)),
        select(miss_val, enter.w, (qn.children.w != QBVH_EMPTY) && (enter.w <= exit.w)),
    );
    var c = qn.children;
    // 6-step sorting network (nearest first)
    if (d.y < d.x) { let td = d.x; d.x = d.y; d.y = td; let tc = c.x; c.x = c.y; c.y = tc; }
    if (d.w < d.z) { let td = d.z; d.z = d.w; d.w = td; let tc = c.z; c.z = c.w; c.w = tc; }
    if (d.z < d.x) { let td = d.x; d.x = d.z; d.z = td; let tc = c.x; c.x = c.z; c.z = tc; }
    if (d.w < d.y) { let td = d.y; d.y = d.w; d.w = td; let tc = c.y; c.y = c.w; c.w = tc; }
    if (d.z < d.y) { let td = d.y; d.y = d.z; d.z = td; let tc = c.y; c.y = c.z; c.z = tc; }
    return Aabb4Result(d, c);
}

fn transmit_random(p: vec3<f32>, rd: vec3<f32>) -> f32 {
    var hx = bitcast<u32>(p.x) ^ (bitcast<u32>(rd.x) * 747796405u);
    var hy = bitcast<u32>(p.y) ^ (bitcast<u32>(rd.y) * 2891336453u);
    var hz = bitcast<u32>(p.z) ^ (bitcast<u32>(rd.z) * 277803737u);
    hx = hx * 1664525u + 1013904223u;
    hy = hy * 1664525u + 1013904223u;
    hz = hz * 1664525u + 1013904223u;
    hx = hx + hy * hz;
    hy = hy + hz * hx;
    hz = hz + hx * hy;
    hx = hx ^ (hx >> 16u);
    hy = hy ^ (hy >> 16u);
    hz = hz ^ (hz >> 16u);
    hx = hx + hy * hz;
    return f32(hx >> 8u) / 16777216.0;
}

fn wrap_alpha_coord(c: f32, mode: u32) -> f32 {
    if (mode == 1u) {
        return clamp(c, 0.0, 0.99999);
    }
    if (mode == 2u) {
        let p = c - 2.0 * floor(c * 0.5);
        let m = select(p, 2.0 - p, p >= 1.0);
        return clamp(m, 0.0, 0.99999);
    }
    return clamp(fract(c), 0.0, 0.99999);
}

fn sample_alpha_mask(mask_desc_off: u32, uv: vec2<f32>) -> f32 {
    let pixel_off = alpha_data[mask_desc_off];
    let width = alpha_data[mask_desc_off + 1u];
    let height = alpha_data[mask_desc_off + 2u];
    if (width == 0u || height == 0u) {
        return 1.0;
    }
    let wrap_packed = alpha_data[mask_desc_off + 3u];
    let wu = wrap_alpha_coord(uv.x, wrap_packed & 3u);
    let wv = wrap_alpha_coord(uv.y, (wrap_packed >> 2u) & 3u);
    let x = min(u32(floor(wu * f32(width))), width - 1u);
    let y = min(u32(floor(wv * f32(height))), height - 1u);
    let byte_idx = y * width + x;
    let word = alpha_data[pixel_off + (byte_idx >> 2u)];
    let shift = (byte_idx & 3u) * 8u;
    return f32((word >> shift) & 255u) / 255.0;
}

fn intersect_tri(
    origin: vec3<f32>,
    dir: vec3<f32>,
    tri_idx: u32,
    t_min: f32,
    t_max: f32,
    backface_guard_dist: f32,
    ignore_emissive: bool,
) -> vec4<f32> {
    let hot = load_tri_hot(tri_idx);
    let pass_prob = unpack2x16float(hot.flags_and_pass & 0xFFFFu).x;
    if (ignore_emissive && pass_prob <= 0.0 && (hot.flags_and_pass & TRI_FLAG_EMISSIVE) != 0u) {
        return vec4<f32>(-1.0, 0.0, 0.0, 1.0);
    }
    let p0 = hot.p0;
    let e1 = hot.e1;
    let e2 = hot.e2;

    let h = cross(dir, e2);
    let a = dot(e1, h);
    if (abs(a) < 1e-8) {
        return vec4<f32>(-1.0, 0.0, 0.0, 1.0);
    }
    let f = 1.0 / a;
    let s = origin - p0;
    let u = f * dot(s, h);
    if (u < 0.0 || u > 1.0) {
        return vec4<f32>(-1.0, 0.0, 0.0, 1.0);
    }
    let q = cross(s, e1);
    let v = f * dot(dir, q);
    if (v < 0.0 || u + v > 1.0) {
        return vec4<f32>(-1.0, 0.0, 0.0, 1.0);
    }
    let t = f * dot(e2, q);
    if (t < t_min || t >= t_max) {
        return vec4<f32>(-1.0, 0.0, 0.0, 1.0);
    }

    var local_alpha = 1.0;
    if (params.has_alpha_masks != 0u && (hot.flags_and_pass & TRI_FLAG_HAS_ALPHA_MASK) != 0u) {
        let alpha_table_off = alpha_data[0u];
        let alpha_off = select(0xFFFFFFFFu, alpha_data[alpha_table_off + tri_idx], alpha_table_off != 0xFFFFFFFFu);
        if (alpha_off != 0xFFFFFFFFu) {
            let uv0 = vec2<f32>(bitcast<f32>(alpha_data[alpha_off]), bitcast<f32>(alpha_data[alpha_off + 1u]));
            let uv1 = vec2<f32>(bitcast<f32>(alpha_data[alpha_off + 2u]), bitcast<f32>(alpha_data[alpha_off + 3u]));
            let uv2 = vec2<f32>(bitcast<f32>(alpha_data[alpha_off + 4u]), bitcast<f32>(alpha_data[alpha_off + 5u]));
            let mask_desc_off = alpha_data[alpha_off + 6u];
            let cutoff = bitcast<f32>(alpha_data[alpha_off + 7u]);
            let w = 1.0 - u - v;
            let uv = uv0 * w + uv1 * u + uv2 * v;
            local_alpha = sample_alpha_mask(mask_desc_off, uv);
            if (pass_prob <= 0.0 && local_alpha < cutoff) {
                return vec4<f32>(-1.0, 0.0, 0.0, 1.0);
            }
            return vec4<f32>(t, u, v, local_alpha);
        }
    }
    if (pass_prob <= 0.0 && t < backface_guard_dist) {
        let gn = unpack_oct_normal(hot.geom_n_oct);
        if (dot(dir, gn) > 0.0) {
            return vec4<f32>(-1.0, 0.0, 0.0, 1.0);
        }
    }
    return vec4<f32>(t, u, v, local_alpha);
}

// Returns vec4(tint.rgb, passed_flag (1.0 = transmitted, 0.0 = opaque block))
fn eval_translucent_pass(tri_idx: u32, hit_pos: vec3<f32>, dir: vec3<f32>, local_alpha: f32) -> vec4<f32> {
    let hot = load_tri_hot(tri_idx);
    let base_pass = unpack2x16float(hot.flags_and_pass & 0xFFFFu).x;
    if (base_pass <= 0.0) {
        return vec4<f32>(0.0);
    }
    let eff_pass = clamp(base_pass + (1.0 - local_alpha) * (1.0 - base_pass), 0.0, 1.0);
    if (transmit_random(hit_pos, dir) >= eff_pass) {
        return vec4<f32>(0.0);
    }
    if (local_alpha < 0.05) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let alb_ds = unpack4x8unorm(hot.albedo_rgba8);
    let tint = select(sqrt(alb_ds.xyz), alb_ds.xyz, alb_ds.w > 0.5);
    return vec4<f32>(tint, 1.0);
}

fn trace_any_opaque(
    origin: vec3<f32>,
    dir: vec3<f32>,
    t_min: f32,
    max_dist: f32,
    backface_guard_dist: f32,
    ignore_emissive: bool,
) -> bool {
    if (params.node_count == 0u) {
        return false;
    }
    let inv_dir = safe_inv_dir(dir);
    let neg_orig_inv = -origin * inv_dir;

    var stack: array<u32, QBVH_STACK_SIZE>;
    var sp = 0u;
    var node = 0u;

    loop {
        var pop = true;
        if ((node & QBVH_LEAF_BIT) != 0u) {
            let first = node & 0x0FFFFFFFu;
            let count = ((node >> 28u) & 7u) + 1u;
            for (var i = 0u; i < count; i = i + 1u) {
                let tri_idx = alpha_data[1u + first + i];
                let hit_res = intersect_tri(origin, dir, tri_idx, t_min, max_dist, backface_guard_dist, ignore_emissive);
                if (hit_res.x >= 0.0) {
                    return true;
                }
            }
        } else {
            let ab = intersect_4_aabbs(neg_orig_inv, inv_dir, bvh_nodes[node], t_min, max_dist);
            if (ab.d.x < 1e29) {
                node = ab.c.x;
                pop = false;
                if (ab.d.w < 1e29 && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.w; sp = sp + 1u; }
                if (ab.d.z < 1e29 && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.z; sp = sp + 1u; }
                if (ab.d.y < 1e29 && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.y; sp = sp + 1u; }
            }
        }
        if (pop) {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            node = stack[sp];
        }
    }
    return false;
}

fn trace_closest_opaque(
    origin: vec3<f32>,
    dir: vec3<f32>,
    t_min: f32,
    max_dist: f32,
    backface_guard_dist: f32,
) -> RayHit {
    var hit: RayHit;
    hit.hit = false;
    hit.t = max_dist;
    if (params.node_count == 0u) {
        return hit;
    }

    let inv_dir = safe_inv_dir(dir);
    let neg_orig_inv = -origin * inv_dir;
    var best_t = max_dist;
    var best_uv = vec2<f32>(0.0);
    var best_tri = QBVH_EMPTY;

    var stack: array<u32, QBVH_STACK_SIZE>;
    var sp = 0u;
    var node = 0u;

    loop {
        var pop = true;
        if ((node & QBVH_LEAF_BIT) != 0u) {
            let first = node & 0x0FFFFFFFu;
            let count = ((node >> 28u) & 7u) + 1u;
            for (var i = 0u; i < count; i = i + 1u) {
                let tri_idx = alpha_data[1u + first + i];
                let hit_res = intersect_tri(origin, dir, tri_idx, t_min, best_t, backface_guard_dist, false);
                if (hit_res.x >= 0.0) {
                    best_t = hit_res.x;
                    best_uv = hit_res.yz;
                    best_tri = tri_idx;
                }
            }
        } else {
            let ab = intersect_4_aabbs(neg_orig_inv, inv_dir, bvh_nodes[node], t_min, best_t);
            if (ab.d.x < 1e29) {
                node = ab.c.x;
                pop = false;
                if (ab.d.w < best_t && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.w; sp = sp + 1u; }
                if (ab.d.z < best_t && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.z; sp = sp + 1u; }
                if (ab.d.y < best_t && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.y; sp = sp + 1u; }
            }
        }
        if (pop) {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            node = stack[sp];
        }
    }

    if (best_tri == QBVH_EMPTY) {
        return hit;
    }

    let hot = load_tri_hot(best_tri);
    let cold = tris_cold[best_tri];
    let n0 = unpack_oct_normal(cold.x);
    let n1 = unpack_oct_normal(cold.y);
    let n2 = unpack_oct_normal(cold.z);
    let w = 1.0 - best_uv.x - best_uv.y;
    let raw_n = n0 * w + n1 * best_uv.x + n2 * best_uv.y;
    let raw_n_len_sq = dot(raw_n, raw_n);
    var n = select(unpack_oct_normal(hot.geom_n_oct), raw_n * inverseSqrt(raw_n_len_sq), raw_n_len_sq > 1e-10);

    let alb_ds = unpack4x8unorm(hot.albedo_rgba8);
    let is_ds = (hot.flags_and_pass & TRI_FLAG_DOUBLE_SIDED) != 0u;
    let geom_n = unpack_oct_normal(hot.geom_n_oct);
    let is_backface = (!is_ds) && (dot(geom_n, dir) > 0.0);
    if (is_ds && dot(n, dir) > 0.0) {
        n = -n;
    }

    hit.hit = true;
    hit.t = best_t;
    hit.pos = origin + dir * best_t;
    hit.normal = n;
    hit.albedo = alb_ds.xyz;
    hit.emissive = unpack_rgb9e5(cold.w);
    hit.backface = is_backface;
    return hit;
}

fn trace_shadow_transmission(
    origin: vec3<f32>,
    dir: vec3<f32>,
    t_min: f32,
    max_dist: f32,
    backface_guard_dist: f32,
    ignore_emissive: bool,
) -> vec3<f32> {
    if (params.node_count == 0u) {
        return vec3<f32>(1.0);
    }
    let inv_dir = safe_inv_dir(dir);
    let neg_orig_inv = -origin * inv_dir;

    var throughput = vec3<f32>(1.0);
    var passed_tris = array<u32, 4>(QBVH_EMPTY, QBVH_EMPTY, QBVH_EMPTY, QBVH_EMPTY);
    var passed_count = 0u;
    var stack: array<u32, QBVH_STACK_SIZE>;
    var sp = 0u;
    var node = 0u;

    loop {
        var pop = true;
        if ((node & QBVH_LEAF_BIT) != 0u) {
            let first = node & 0x0FFFFFFFu;
            let count = ((node >> 28u) & 7u) + 1u;
            for (var i = 0u; i < count; i = i + 1u) {
                let tri_idx = alpha_data[1u + first + i];
                let hit_res = intersect_tri(origin, dir, tri_idx, t_min, max_dist, backface_guard_dist, ignore_emissive);
                if (hit_res.x >= 0.0) {
                    if (params.has_translucent != 0u) {
                        var already_passed = false;
                        for (var pi = 0u; pi < passed_count; pi = pi + 1u) {
                            if (passed_tris[pi] == tri_idx) {
                                already_passed = true;
                                break;
                            }
                        }
                        if (already_passed) {
                            continue;
                        }
                        let pass_res = eval_translucent_pass(tri_idx, origin + dir * hit_res.x, dir, hit_res.w);
                        if (pass_res.w > 0.5) {
                            if (passed_count < 4u) {
                                passed_tris[passed_count] = tri_idx;
                                passed_count = passed_count + 1u;
                            }
                            throughput = throughput * pass_res.xyz;
                            if (max(throughput.x, max(throughput.y, throughput.z)) < 1e-3) {
                                return vec3<f32>(0.0);
                            }
                            continue;
                        }
                    }
                    return vec3<f32>(0.0);
                }
            }
        } else {
            let ab = intersect_4_aabbs(neg_orig_inv, inv_dir, bvh_nodes[node], t_min, max_dist);
            if (ab.d.x < 1e29) {
                node = ab.c.x;
                pop = false;
                if (ab.d.w < 1e29 && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.w; sp = sp + 1u; }
                if (ab.d.z < 1e29 && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.z; sp = sp + 1u; }
                if (ab.d.y < 1e29 && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.y; sp = sp + 1u; }
            }
        }
        if (pop) {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            node = stack[sp];
        }
    }
    return throughput;
}

fn trace_closest_with_transmission(
    origin: vec3<f32>,
    dir: vec3<f32>,
    t_min: f32,
    max_dist: f32,
    backface_guard_dist: f32,
) -> ClosestTraceResult {
    var out: ClosestTraceResult;
    out.hit.hit = false;
    out.hit.t = max_dist;
    out.transmission = vec3<f32>(1.0);
    if (params.node_count == 0u) {
        return out;
    }

    let inv_dir = safe_inv_dir(dir);
    let neg_orig_inv = -origin * inv_dir;
    var best_t = max_dist;
    var best_uv = vec2<f32>(0.0);
    var best_tri = QBVH_EMPTY;

    var passed_tris = array<u32, 4>(QBVH_EMPTY, QBVH_EMPTY, QBVH_EMPTY, QBVH_EMPTY);
    var passed_t = vec4<f32>(0.0);
    var passed_tint = array<vec3<f32>, 4>(vec3<f32>(1.0), vec3<f32>(1.0), vec3<f32>(1.0), vec3<f32>(1.0));
    var passed_count = 0u;

    var stack: array<u32, QBVH_STACK_SIZE>;
    var sp = 0u;
    var node = 0u;

    loop {
        var pop = true;
        if ((node & QBVH_LEAF_BIT) != 0u) {
            let first = node & 0x0FFFFFFFu;
            let count = ((node >> 28u) & 7u) + 1u;
            for (var i = 0u; i < count; i = i + 1u) {
                let tri_idx = alpha_data[1u + first + i];
                let hit_res = intersect_tri(origin, dir, tri_idx, t_min, best_t, backface_guard_dist, false);
                if (hit_res.x >= 0.0) {
                    if (params.has_translucent != 0u) {
                        var already_passed = false;
                        for (var pi = 0u; pi < passed_count; pi = pi + 1u) {
                            if (passed_tris[pi] == tri_idx) {
                                already_passed = true;
                                break;
                            }
                        }
                        if (already_passed) {
                            continue;
                        }
                        let pass_res = eval_translucent_pass(tri_idx, origin + dir * hit_res.x, dir, hit_res.w);
                        if (pass_res.w > 0.5) {
                            if (passed_count < 4u) {
                                passed_tris[passed_count] = tri_idx;
                                passed_t[passed_count] = hit_res.x;
                                passed_tint[passed_count] = pass_res.xyz;
                                passed_count = passed_count + 1u;
                            }
                            continue;
                        }
                    }
                    best_t = hit_res.x;
                    best_uv = hit_res.yz;
                    best_tri = tri_idx;
                }
            }
        } else {
            let ab = intersect_4_aabbs(neg_orig_inv, inv_dir, bvh_nodes[node], t_min, best_t);
            if (ab.d.x < 1e29) {
                node = ab.c.x;
                pop = false;
                if (ab.d.w < best_t && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.w; sp = sp + 1u; }
                if (ab.d.z < best_t && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.z; sp = sp + 1u; }
                if (ab.d.y < best_t && sp < QBVH_STACK_SIZE) { stack[sp] = ab.c.y; sp = sp + 1u; }
            }
        }
        if (pop) {
            if (sp == 0u) {
                break;
            }
            sp = sp - 1u;
            node = stack[sp];
        }
    }

    var transm = vec3<f32>(1.0);
    for (var i = 0u; i < passed_count; i = i + 1u) {
        if (passed_t[i] < best_t) {
            transm = transm * passed_tint[i];
        }
    }
    out.transmission = transm;

    if (best_tri == QBVH_EMPTY) {
        return out;
    }

    let hot = load_tri_hot(best_tri);
    let cold = tris_cold[best_tri];
    let n0 = unpack_oct_normal(cold.x);
    let n1 = unpack_oct_normal(cold.y);
    let n2 = unpack_oct_normal(cold.z);
    let w = 1.0 - best_uv.x - best_uv.y;
    let raw_n = n0 * w + n1 * best_uv.x + n2 * best_uv.y;
    let raw_n_len_sq = dot(raw_n, raw_n);
    var n = select(unpack_oct_normal(hot.geom_n_oct), raw_n * inverseSqrt(raw_n_len_sq), raw_n_len_sq > 1e-10);

    let alb_ds = unpack4x8unorm(hot.albedo_rgba8);
    let is_ds = (hot.flags_and_pass & TRI_FLAG_DOUBLE_SIDED) != 0u;
    let geom_n = unpack_oct_normal(hot.geom_n_oct);
    let is_backface = (!is_ds) && (dot(geom_n, dir) > 0.0);
    if (is_ds && dot(n, dir) > 0.0) {
        n = -n;
    }

    out.hit.hit = true;
    out.hit.t = best_t;
    out.hit.pos = origin + dir * best_t;
    out.hit.normal = n;
    out.hit.albedo = alb_ds.xyz;
    out.hit.emissive = unpack_rgb9e5(cold.w);
    out.hit.backface = is_backface;
    return out;
}

// ============================================================================
// Pass 1: Direct Sun Soft Shadows + Static Local Lights + Directional Gradient
// ============================================================================

@compute @workgroup_size(64, 1, 1)
fn bake_direct_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_i = gid.x;
    if (local_i >= params.active_count) {
        return;
    }
    let idx = params.active_offset + local_i;
    let texel = active_texels[idx];

    let p = texel.pos;
    let tile_texel_idx = texel.tile_texel_idx;
    let n = texel.normal;
    let bn_x = texel.level_and_bn & 63u;
    let bn_y = (texel.level_and_bn >> 6u) & 63u;
    let level = texel.level_and_bn >> 12u;

    let texel_size = params.base_texel_size * f32(1u << level);
    let bias = clamp(texel_size * 0.2, 0.004, 0.03);
    let t_min = max(texel_size * 0.35, 0.008);
    let backface_guard = texel_size * 4.0;
    let origin = p + n * bias;

    let sun_dir = params.sun_dir_and_cos_cone.xyz;
    let cos_sun_cone = params.sun_dir_and_cos_cone.w;
    let sun_color = params.sun_color_and_illuminance.xyz;
    let sun_illuminance = params.sun_color_and_illuminance.w;
    let ndotl_sun = dot(n, sun_dir);

    var sun_vis = 0.0;
    var sun_trans = vec3<f32>(0.0);
    if (ndotl_sun > 0.0) {
        var trans_sum = vec3<f32>(0.0);
        let n_rays = max(params.sun_shadow_rays, 1u);
        let r2_sun_start = sample_blue_noise_r2_start(bn_x, bn_y, 1u);
        for (var s = 0u; s < n_rays; s = s + 1u) {
            var ray_dir = sun_dir;
            if (n_rays > 1u) {
                let rnd = eval_r2_step(r2_sun_start, s);
                ray_dir = sample_cone_dir(sun_dir, cos_sun_cone, rnd.x, rnd.y);
            }
            trans_sum = trans_sum + trace_shadow_transmission(origin, ray_dir, t_min, 1e5, backface_guard, false);
        }
        sun_trans = trans_sum / f32(n_rays);
        sun_vis = clamp(dot(sun_trans, LUMA_WEIGHTS), 0.0, 1.0);
    }
    let sun_direct_over_pi = sun_color * sun_trans * (sun_illuminance * max(ndotl_sun, 0.0) / PI);

    let local_clearance = max(params.local_light_clearance, 0.05);
    let local_radius = max(params.local_light_radius, 0.0);
    var local_direct_over_pi = vec3<f32>(0.0);
    var local_grad_lum = vec3<f32>(0.0);
    for (var li = 0u; li < params.local_light_count; li = li + 1u) {
        let light = lights[li];
        let to_light = light.pos_and_range.xyz - p;
        let dist_sq = dot(to_light, to_light);
        let range = light.pos_and_range.w;
        if (dist_sq >= range * range || dist_sq < 1e-6) {
            continue;
        }
        let dist = sqrt(dist_sq);
        let l_dir = to_light / dist;
        let ndotl = dot(n, l_dir);
        if (ndotl <= 0.0) {
            continue;
        }

        var spot_att = 1.0;
        if (light.spot_params.x > 0.5) {
            let cos_a = dot(-l_dir, light.forward_and_inv_range_sq.xyz);
            let cos_outer = light.spot_params.z;
            if (cos_a <= cos_outer) {
                continue;
            }
            let denom = max(light.spot_params.y - cos_outer, 1e-4);
            let t = clamp((cos_a - cos_outer) / denom, 0.0, 1.0);
            spot_att = t * t;
        }

        var vis_trans = vec3<f32>(1.0);
        if (dist > local_clearance) {
            let eff_radius = min(local_radius, (dist - local_clearance) * 0.45);
            let l_basis = build_orthonormal_basis(l_dir);
            let r2_loc_start = sample_blue_noise_r2_start(bn_x, bn_y, 2u + (li % 8u));
            var trans_sum = vec3<f32>(0.0);
            for (var s = 0u; s < LOCAL_LIGHT_SHADOW_RAYS; s = s + 1u) {
                let rnd = eval_r2_step(r2_loc_start, s);
                let r = sqrt(rnd.y) * eff_radius;
                let phi = TAU * rnd.x;
                let sample_pos = light.pos_and_range.xyz + (l_basis[0] * cos(phi) + l_basis[1] * sin(phi)) * r;
                let ray_vec = sample_pos - origin;
                let ray_dist = length(ray_vec);
                let max_t = max(ray_dist - local_clearance, t_min);
                if (max_t <= t_min) {
                    trans_sum = trans_sum + vec3<f32>(1.0);
                } else {
                    trans_sum = trans_sum + trace_shadow_transmission(origin, ray_vec / max(ray_dist, 1e-6), t_min, max_t, backface_guard, true);
                }
            }
            vis_trans = trans_sum / f32(LOCAL_LIGHT_SHADOW_RAYS);
        }
        if (max(vis_trans.x, max(vis_trans.y, vis_trans.z)) <= 0.0) {
            continue;
        }

        let factor = dist_sq * light.forward_and_inv_range_sq.w;
        let smooth_f = clamp(1.0 - factor * factor, 0.0, 1.0);
        let range_att = (smooth_f * smooth_f) / max(dist_sq, 0.04);
        let contrib = light.color_and_candela.xyz * vis_trans * (light.color_and_candela.w * range_att * spot_att * ndotl / PI);
        local_direct_over_pi = local_direct_over_pi + contrib;
        local_grad_lum = local_grad_lum + light_gradient_weighted(n, l_dir, contrib);
    }

    active_texels[idx].sun_direct_and_vis = vec4<f32>(sun_direct_over_pi, sun_vis);
    active_texels[idx].local_direct_and_pad = vec4<f32>(local_direct_over_pi, 0.0);
    active_texels[idx].indirect_and_pad = vec4<f32>(0.0);
    active_texels[idx].local_grad_and_pad = vec4<f32>(local_grad_lum, 0.0);
    active_texels[idx].indirect_grad_and_pad = vec4<f32>(0.0);

    let on_shadow_edge = (sun_illuminance > 0.0) && (sun_vis > 0.02) && (sun_vis < 0.98);
    if (on_shadow_edge) {
        tile_cache_write[tile_texel_idx] = vec4<f32>(local_direct_over_pi, 2.0);
    } else {
        tile_cache_write[tile_texel_idx] = vec4<f32>(sun_direct_over_pi + local_direct_over_pi, 1.0);
    }
}

@compute @workgroup_size(64, 1, 1)
fn bake_direct_opaque_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_i = gid.x;
    if (local_i >= params.active_count) {
        return;
    }
    let idx = params.active_offset + local_i;
    let texel = active_texels[idx];

    let p = texel.pos;
    let tile_texel_idx = texel.tile_texel_idx;
    let n = texel.normal;
    let bn_x = texel.level_and_bn & 63u;
    let bn_y = (texel.level_and_bn >> 6u) & 63u;
    let level = texel.level_and_bn >> 12u;

    let texel_size = params.base_texel_size * f32(1u << level);
    let bias = clamp(texel_size * 0.2, 0.004, 0.03);
    let t_min = max(texel_size * 0.35, 0.008);
    let backface_guard = texel_size * 4.0;
    let origin = p + n * bias;

    let sun_dir = params.sun_dir_and_cos_cone.xyz;
    let cos_sun_cone = params.sun_dir_and_cos_cone.w;
    let sun_color = params.sun_color_and_illuminance.xyz;
    let sun_illuminance = params.sun_color_and_illuminance.w;
    let ndotl_sun = dot(n, sun_dir);

    var sun_vis = 0.0;
    if (ndotl_sun > 0.0) {
        var unocc = 0.0;
        let n_rays = max(params.sun_shadow_rays, 1u);
        let r2_sun_start = sample_blue_noise_r2_start(bn_x, bn_y, 1u);
        for (var s = 0u; s < n_rays; s = s + 1u) {
            var ray_dir = sun_dir;
            if (n_rays > 1u) {
                let rnd = eval_r2_step(r2_sun_start, s);
                ray_dir = sample_cone_dir(sun_dir, cos_sun_cone, rnd.x, rnd.y);
            }
            if (!trace_any_opaque(origin, ray_dir, t_min, 1e5, backface_guard, false)) {
                unocc = unocc + 1.0;
            }
        }
        sun_vis = clamp(unocc / f32(n_rays), 0.0, 1.0);
    }
    let sun_direct_over_pi = sun_color * (sun_vis * sun_illuminance * max(ndotl_sun, 0.0) / PI);

    let local_clearance = max(params.local_light_clearance, 0.05);
    let local_radius = max(params.local_light_radius, 0.0);
    var local_direct_over_pi = vec3<f32>(0.0);
    var local_grad_lum = vec3<f32>(0.0);
    for (var li = 0u; li < params.local_light_count; li = li + 1u) {
        let light = lights[li];
        let to_light = light.pos_and_range.xyz - p;
        let dist_sq = dot(to_light, to_light);
        let range = light.pos_and_range.w;
        if (dist_sq >= range * range || dist_sq < 1e-6) {
            continue;
        }
        let dist = sqrt(dist_sq);
        let l_dir = to_light / dist;
        let ndotl = dot(n, l_dir);
        if (ndotl <= 0.0) {
            continue;
        }

        var spot_att = 1.0;
        if (light.spot_params.x > 0.5) {
            let cos_a = dot(-l_dir, light.forward_and_inv_range_sq.xyz);
            let cos_outer = light.spot_params.z;
            if (cos_a <= cos_outer) {
                continue;
            }
            let denom = max(light.spot_params.y - cos_outer, 1e-4);
            let t = clamp((cos_a - cos_outer) / denom, 0.0, 1.0);
            spot_att = t * t;
        }

        var vis = 1.0;
        if (dist > local_clearance) {
            let eff_radius = min(local_radius, (dist - local_clearance) * 0.45);
            let l_basis = build_orthonormal_basis(l_dir);
            let r2_loc_start = sample_blue_noise_r2_start(bn_x, bn_y, 2u + (li % 8u));
            var unocc = 0.0;
            for (var s = 0u; s < LOCAL_LIGHT_SHADOW_RAYS; s = s + 1u) {
                let rnd = eval_r2_step(r2_loc_start, s);
                let r = sqrt(rnd.y) * eff_radius;
                let phi = TAU * rnd.x;
                let sample_pos = light.pos_and_range.xyz + (l_basis[0] * cos(phi) + l_basis[1] * sin(phi)) * r;
                let ray_vec = sample_pos - origin;
                let ray_dist = length(ray_vec);
                let max_t = max(ray_dist - local_clearance, t_min);
                if (max_t <= t_min || !trace_any_opaque(origin, ray_vec / max(ray_dist, 1e-6), t_min, max_t, backface_guard, true)) {
                    unocc = unocc + 1.0;
                }
            }
            vis = unocc / f32(LOCAL_LIGHT_SHADOW_RAYS);
        }
        if (vis <= 0.0) {
            continue;
        }

        let factor = dist_sq * light.forward_and_inv_range_sq.w;
        let smooth_f = clamp(1.0 - factor * factor, 0.0, 1.0);
        let range_att = (smooth_f * smooth_f) / max(dist_sq, 0.04);
        let contrib = light.color_and_candela.xyz * (vis * light.color_and_candela.w * range_att * spot_att * ndotl / PI);
        local_direct_over_pi = local_direct_over_pi + contrib;
        local_grad_lum = local_grad_lum + light_gradient_weighted(n, l_dir, contrib);
    }

    active_texels[idx].sun_direct_and_vis = vec4<f32>(sun_direct_over_pi, sun_vis);
    active_texels[idx].local_direct_and_pad = vec4<f32>(local_direct_over_pi, 0.0);
    active_texels[idx].indirect_and_pad = vec4<f32>(0.0);
    active_texels[idx].local_grad_and_pad = vec4<f32>(local_grad_lum, 0.0);
    active_texels[idx].indirect_grad_and_pad = vec4<f32>(0.0);

    let on_shadow_edge = (sun_illuminance > 0.0) && (sun_vis > 0.02) && (sun_vis < 0.98);
    if (on_shadow_edge) {
        tile_cache_write[tile_texel_idx] = vec4<f32>(local_direct_over_pi, 2.0);
    } else {
        tile_cache_write[tile_texel_idx] = vec4<f32>(sun_direct_over_pi + local_direct_over_pi, 1.0);
    }
}

// ============================================================================
// Pass 2: Multi-bounce Indirect Diffuse GI (8-Sector Coherent Ray-Packet Scheduling)
// ============================================================================

fn clamp_firefly_radiance(c: vec3<f32>, max_lum: f32) -> vec3<f32> {
    let lum = dot(c, LUMA_WEIGHTS);
    if (lum > max_lum && lum > 1e-6) {
        return c * (max_lum / lum);
    }
    return c;
}

@compute @workgroup_size(64, 1, 1)
fn bake_bounce_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_i = gid.x;
    if (local_i >= params.active_count) {
        return;
    }
    let idx = params.active_offset + local_i;
    let texel = active_texels[idx];

    let p = texel.pos;
    let tile_texel_idx = texel.tile_texel_idx;
    let n = texel.normal;
    let bn_x = texel.level_and_bn & 63u;
    let bn_y = (texel.level_and_bn >> 6u) & 63u;
    let level = texel.level_and_bn >> 12u;

    let texel_size = params.base_texel_size * f32(1u << level);
    let bias = clamp(texel_size * 0.2, 0.004, 0.03);
    let t_min = max(texel_size * 0.35, 0.008);
    let backface_guard = texel_size * 4.0;
    let hit_sun_bias = clamp(params.base_texel_size * 0.2, 0.004, 0.03);
    let origin = p + n * bias;

    let basis = build_orthonormal_basis(n);
    let inv_total = 1.0 / f32(max(params.total_samples, 1u));
    let sun_dir = params.sun_dir_and_cos_cone.xyz;
    let cos_sun_cone = params.sun_dir_and_cos_cone.w;
    let sun_color = params.sun_color_and_illuminance.xyz;
    let sun_illuminance = params.sun_color_and_illuminance.w;
    let n_sun_rays = max(params.sun_shadow_rays, 1u);

    let r2_dir_start = sample_blue_noise_r2_start(bn_x, bn_y, 16u + params.bounce_salt);
    let r2_sun_start = sample_blue_noise_r2_start(bn_x, bn_y, 32u + params.bounce_salt);

    var batch_sum = vec3<f32>(0.0);
    var batch_grad = vec3<f32>(0.0);
    let sec_end = min(params.sample_start + params.sample_batch_count, 8u);
    for (var sec = params.sample_start; sec < sec_end; sec = sec + 1u) {
        for (var s = 0u; s < params.total_samples; s = s + 1u) {
            let rnd = eval_r2_step(r2_dir_start, s);
            if (hemisphere_sector(rnd) != sec) {
                continue;
            }
            let u1 = rnd.x;
            let u2 = rnd.y * 0.992;
            let phi = TAU * u1;
            let r = sqrt(u2);
            let z = sqrt(max(1.0 - u2, 0.0));
            let rd = normalize(basis[0] * (r * cos(phi)) + basis[1] * (r * sin(phi)) + n * z);

            let tr = trace_closest_with_transmission(origin, rd, t_min, 1e5, backface_guard);
            var ray_rad = vec3<f32>(0.0);
            if (tr.hit.hit) {
                let cached = lookup_cached_irradiance(tr.hit.pos, tr.hit.normal);
                var cached_irr = vec3<f32>(0.0);
                if (cached.w > 0.5) {
                    if (cached.w >= 1.5 && sun_illuminance > 0.0) {
                        cached_irr = cached.xyz;
                        let ndotl_s = dot(tr.hit.normal, sun_dir);
                        if (ndotl_s > 0.0) {
                            var s_dir = sun_dir;
                            if (n_sun_rays > 1u) {
                                let srnd = eval_r2_step(r2_sun_start, s);
                                s_dir = sample_cone_dir(sun_dir, cos_sun_cone, srnd.x, srnd.y);
                            }
                            let s_trans = trace_shadow_transmission(
                                tr.hit.pos + tr.hit.normal * hit_sun_bias,
                                s_dir,
                                hit_sun_bias,
                                1e5,
                                hit_sun_bias * 8.0,
                                false,
                            );
                            cached_irr = cached_irr + sun_color * s_trans * (sun_illuminance * ndotl_s / PI);
                        }
                    } else {
                        cached_irr = cached.xyz;
                    }
                }
                ray_rad = (cached_irr * tr.hit.albedo + tr.hit.emissive) * tr.transmission;
            } else {
                ray_rad = sample_sky(rd) * tr.transmission;
            }
            let clamped_rad = clamp_firefly_radiance(ray_rad, params.firefly_max_lum);
            batch_sum = batch_sum + clamped_rad;
            batch_grad = batch_grad + light_gradient_weighted(n, rd, clamped_rad);
        }
    }

    var accum = batch_sum;
    var accum_grad = batch_grad;
    if (params.sample_start > 0u) {
        accum = accum + texel.indirect_and_pad.xyz;
        accum_grad = accum_grad + texel.indirect_grad_and_pad.xyz;
    }

    if (sec_end >= 8u) {
        let irr_over_pi = clamp(accum * inv_total * params.gi_scale, vec3<f32>(0.0), vec3<f32>(60000.0));
        let ind_grad_lum = accum_grad * inv_total * params.gi_scale;
        active_texels[idx].indirect_and_pad = vec4<f32>(irr_over_pi, 0.0);
        active_texels[idx].indirect_grad_and_pad = vec4<f32>(ind_grad_lum, 0.0);
        let sun_vis = texel.sun_direct_and_vis.w;
        let on_shadow_edge = (sun_illuminance > 0.0) && (sun_vis > 0.02) && (sun_vis < 0.98);
        if (on_shadow_edge) {
            tile_cache_write[tile_texel_idx] = vec4<f32>(texel.local_direct_and_pad.xyz + irr_over_pi, 2.0);
        } else {
            let total_irr = texel.sun_direct_and_vis.xyz + texel.local_direct_and_pad.xyz + irr_over_pi;
            tile_cache_write[tile_texel_idx] = vec4<f32>(total_irr, 1.0);
        }
    } else {
        active_texels[idx].indirect_and_pad = vec4<f32>(accum, 0.0);
        active_texels[idx].indirect_grad_and_pad = vec4<f32>(accum_grad, 0.0);
    }
}

@compute @workgroup_size(64, 1, 1)
fn bake_bounce_opaque_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_i = gid.x;
    if (local_i >= params.active_count) {
        return;
    }
    let idx = params.active_offset + local_i;
    let texel = active_texels[idx];

    let p = texel.pos;
    let tile_texel_idx = texel.tile_texel_idx;
    let n = texel.normal;
    let bn_x = texel.level_and_bn & 63u;
    let bn_y = (texel.level_and_bn >> 6u) & 63u;
    let level = texel.level_and_bn >> 12u;

    let texel_size = params.base_texel_size * f32(1u << level);
    let bias = clamp(texel_size * 0.2, 0.004, 0.03);
    let t_min = max(texel_size * 0.35, 0.008);
    let backface_guard = texel_size * 4.0;
    let hit_sun_bias = clamp(params.base_texel_size * 0.2, 0.004, 0.03);
    let origin = p + n * bias;

    let basis = build_orthonormal_basis(n);
    let inv_total = 1.0 / f32(max(params.total_samples, 1u));
    let sun_dir = params.sun_dir_and_cos_cone.xyz;
    let cos_sun_cone = params.sun_dir_and_cos_cone.w;
    let sun_color = params.sun_color_and_illuminance.xyz;
    let sun_illuminance = params.sun_color_and_illuminance.w;
    let n_sun_rays = max(params.sun_shadow_rays, 1u);

    let r2_dir_start = sample_blue_noise_r2_start(bn_x, bn_y, 16u + params.bounce_salt);
    let r2_sun_start = sample_blue_noise_r2_start(bn_x, bn_y, 32u + params.bounce_salt);

    var batch_sum = vec3<f32>(0.0);
    var batch_grad = vec3<f32>(0.0);
    let sec_end = min(params.sample_start + params.sample_batch_count, 8u);
    for (var sec = params.sample_start; sec < sec_end; sec = sec + 1u) {
        for (var s = 0u; s < params.total_samples; s = s + 1u) {
            let rnd = eval_r2_step(r2_dir_start, s);
            if (hemisphere_sector(rnd) != sec) {
                continue;
            }
            let u1 = rnd.x;
            let u2 = rnd.y * 0.992;
            let phi = TAU * u1;
            let r = sqrt(u2);
            let z = sqrt(max(1.0 - u2, 0.0));
            let rd = normalize(basis[0] * (r * cos(phi)) + basis[1] * (r * sin(phi)) + n * z);

            let hit = trace_closest_opaque(origin, rd, t_min, 1e5, backface_guard);
            var ray_rad = vec3<f32>(0.0);
            if (hit.hit) {
                let cached = lookup_cached_irradiance(hit.pos, hit.normal);
                var cached_irr = vec3<f32>(0.0);
                if (cached.w > 0.5) {
                    if (cached.w >= 1.5 && sun_illuminance > 0.0) {
                        cached_irr = cached.xyz;
                        let ndotl_s = dot(hit.normal, sun_dir);
                        if (ndotl_s > 0.0) {
                            var s_dir = sun_dir;
                            if (n_sun_rays > 1u) {
                                let srnd = eval_r2_step(r2_sun_start, s);
                                s_dir = sample_cone_dir(sun_dir, cos_sun_cone, srnd.x, srnd.y);
                            }
                            if (!trace_any_opaque(
                                hit.pos + hit.normal * hit_sun_bias,
                                s_dir,
                                hit_sun_bias,
                                1e5,
                                hit_sun_bias * 8.0,
                                false,
                            )) {
                                cached_irr = cached_irr + sun_color * (sun_illuminance * ndotl_s / PI);
                            }
                        }
                    } else {
                        cached_irr = cached.xyz;
                    }
                }
                ray_rad = cached_irr * hit.albedo + hit.emissive;
            } else {
                ray_rad = sample_sky(rd);
            }
            let clamped_rad = clamp_firefly_radiance(ray_rad, params.firefly_max_lum);
            batch_sum = batch_sum + clamped_rad;
            batch_grad = batch_grad + light_gradient_weighted(n, rd, clamped_rad);
        }
    }

    var accum = batch_sum;
    var accum_grad = batch_grad;
    if (params.sample_start > 0u) {
        accum = accum + texel.indirect_and_pad.xyz;
        accum_grad = accum_grad + texel.indirect_grad_and_pad.xyz;
    }

    if (sec_end >= 8u) {
        let irr_over_pi = clamp(accum * inv_total * params.gi_scale, vec3<f32>(0.0), vec3<f32>(60000.0));
        let ind_grad_lum = accum_grad * inv_total * params.gi_scale;
        active_texels[idx].indirect_and_pad = vec4<f32>(irr_over_pi, 0.0);
        active_texels[idx].indirect_grad_and_pad = vec4<f32>(ind_grad_lum, 0.0);
        let sun_vis = texel.sun_direct_and_vis.w;
        let on_shadow_edge = (sun_illuminance > 0.0) && (sun_vis > 0.02) && (sun_vis < 0.98);
        if (on_shadow_edge) {
            tile_cache_write[tile_texel_idx] = vec4<f32>(texel.local_direct_and_pad.xyz + irr_over_pi, 2.0);
        } else {
            let total_irr = texel.sun_direct_and_vis.xyz + texel.local_direct_and_pad.xyz + irr_over_pi;
            tile_cache_write[tile_texel_idx] = vec4<f32>(total_irr, 1.0);
        }
    } else {
        active_texels[idx].indirect_and_pad = vec4<f32>(accum, 0.0);
        active_texels[idx].indirect_grad_and_pad = vec4<f32>(accum_grad, 0.0);
    }
}

// ============================================================================
// Dedicated Shadow-Only Streaming Pass (Blue Noise + R2 + Translucent / Opaque)
// ============================================================================

@compute @workgroup_size(64, 1, 1)
fn bake_shadow_only_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_i = gid.x;
    if (local_i >= params.active_count) {
        return;
    }
    let idx = params.active_offset + local_i;
    let texel = shadow_texels[idx];

    let p = texel.pos;
    let n = texel.normal;
    let bn_x = texel.level_and_bn & 63u;
    let bn_y = (texel.level_and_bn >> 6u) & 63u;
    let level = texel.level_and_bn >> 12u;

    let texel_size = params.base_texel_size * f32(1u << level);
    let bias = clamp(texel_size * 0.2, 0.004, 0.03);
    let t_min = max(texel_size * 0.35, 0.008);
    let backface_guard = texel_size * 4.0;
    let origin = p + n * bias;

    let sun_dir = params.sun_dir_and_cos_cone.xyz;
    let cos_sun_cone = params.sun_dir_and_cos_cone.w;
    let ndotl_sun = dot(n, sun_dir);

    var sun_vis = 0.0;
    if (ndotl_sun > 0.0) {
        var trans_sum = vec3<f32>(0.0);
        let n_rays = max(params.sun_shadow_rays, 1u);
        let r2_sun_start = sample_blue_noise_r2_start(bn_x, bn_y, 1u);
        for (var s = 0u; s < n_rays; s = s + 1u) {
            var ray_dir = sun_dir;
            if (n_rays > 1u) {
                let rnd = eval_r2_step(r2_sun_start, s);
                ray_dir = sample_cone_dir(sun_dir, cos_sun_cone, rnd.x, rnd.y);
            }
            trans_sum = trans_sum + trace_shadow_transmission(origin, ray_dir, t_min, 1e5, backface_guard, false);
        }
        sun_vis = clamp(dot(trans_sum / f32(n_rays), LUMA_WEIGHTS), 0.0, 1.0);
    }

    shadow_texels[idx].vis_out = sun_vis;
}

@compute @workgroup_size(64, 1, 1)
fn bake_shadow_opaque_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_i = gid.x;
    if (local_i >= params.active_count) {
        return;
    }
    let idx = params.active_offset + local_i;
    let texel = shadow_texels[idx];

    let p = texel.pos;
    let n = texel.normal;
    let bn_x = texel.level_and_bn & 63u;
    let bn_y = (texel.level_and_bn >> 6u) & 63u;
    let level = texel.level_and_bn >> 12u;

    let texel_size = params.base_texel_size * f32(1u << level);
    let bias = clamp(texel_size * 0.2, 0.004, 0.03);
    let t_min = max(texel_size * 0.35, 0.008);
    let backface_guard = texel_size * 4.0;
    let origin = p + n * bias;

    let sun_dir = params.sun_dir_and_cos_cone.xyz;
    let cos_sun_cone = params.sun_dir_and_cos_cone.w;
    let ndotl_sun = dot(n, sun_dir);

    var sun_vis = 0.0;
    if (ndotl_sun > 0.0) {
        var unocc = 0.0;
        let n_rays = max(params.sun_shadow_rays, 1u);
        let r2_sun_start = sample_blue_noise_r2_start(bn_x, bn_y, 1u);
        for (var s = 0u; s < n_rays; s = s + 1u) {
            var ray_dir = sun_dir;
            if (n_rays > 1u) {
                let rnd = eval_r2_step(r2_sun_start, s);
                ray_dir = sample_cone_dir(sun_dir, cos_sun_cone, rnd.x, rnd.y);
            }
            if (!trace_any_opaque(origin, ray_dir, t_min, 1e5, backface_guard, false)) {
                unocc = unocc + 1.0;
            }
        }
        sun_vis = clamp(unocc / f32(n_rays), 0.0, 1.0);
    }

    shadow_texels[idx].vis_out = sun_vis;
}

// ============================================================================
// Irradiance Probe 1-Bounce Final Gather (reuses denoised VLM SpatialHash cache)
// ============================================================================

@compute @workgroup_size(64, 1, 1)
fn bake_probes_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_i = gid.x;
    if (local_i >= params.active_count) {
        return;
    }
    let idx = params.active_offset + local_i;
    let job = probe_jobs[idx];

    let origin = job.pos;
    let axis = dir_vec_from_id(job.axis_id);
    let basis = build_orthonormal_basis(axis);
    let bn_x = (idx * 19u) & 63u;
    let bn_y = ((idx >> 4u) * 31u) & 63u;

    let sun_dir = params.sun_dir_and_cos_cone.xyz;
    let cos_sun_cone = params.sun_dir_and_cos_cone.w;
    let sun_color = params.sun_color_and_illuminance.xyz;
    let sun_illuminance = params.sun_color_and_illuminance.w;
    let hit_sun_bias = clamp(params.base_texel_size * 0.2, 0.004, 0.03);

    let spp = max(params.total_samples, 1u);
    let inv_spp = 1.0 / f32(spp);
    var sum = vec3<f32>(0.0);
    var backface_hits = 0u;
    let r2_dir_start = sample_blue_noise_r2_start(bn_x, bn_y, 48u + job.axis_id);
    let r2_sun_start = sample_blue_noise_r2_start(bn_x, bn_y, 56u + job.axis_id);

    for (var s = 0u; s < spp; s = s + 1u) {
        let rnd = eval_r2_step(r2_dir_start, s);
        let u1 = rnd.x;
        let u2 = rnd.y * 0.992;
        let phi = TAU * u1;
        let r = sqrt(u2);
        let z = sqrt(max(1.0 - u2, 0.0));
        let rd = normalize(basis[0] * (r * cos(phi)) + basis[1] * (r * sin(phi)) + axis * z);

        let tr = trace_closest_with_transmission(origin, rd, 0.02, 1e5, 0.0);
        var sample_rad = vec3<f32>(0.0);
        if (tr.hit.hit) {
            if (tr.hit.backface) {
                backface_hits = backface_hits + 1u;
                continue;
            }
            let cached = lookup_cached_irradiance(tr.hit.pos, tr.hit.normal);
            var cached_irr = vec3<f32>(0.0);
            if (cached.w > 0.5) {
                if (cached.w >= 1.5 && sun_illuminance > 0.0) {
                    cached_irr = cached.xyz;
                    let ndotl_s = dot(tr.hit.normal, sun_dir);
                    if (ndotl_s > 0.0) {
                        let srnd = eval_r2_step(r2_sun_start, s);
                        let s_dir = sample_cone_dir(sun_dir, cos_sun_cone, srnd.x, srnd.y);
                        let s_trans = trace_shadow_transmission(
                            tr.hit.pos + tr.hit.normal * hit_sun_bias,
                            s_dir,
                            hit_sun_bias,
                            1e5,
                            hit_sun_bias * 8.0,
                            false,
                        );
                        cached_irr = cached_irr + sun_color * s_trans * (sun_illuminance * ndotl_s / PI);
                    }
                } else {
                    cached_irr = cached.xyz;
                }
            }
            sample_rad = (cached_irr * tr.hit.albedo + tr.hit.emissive) * tr.transmission;
        } else {
            sample_rad = sample_sky(rd) * tr.transmission;
        }
        sum = sum + clamp_firefly_radiance(sample_rad, params.firefly_max_lum);
    }

    let valid_samples = f32(max(spp - backface_hits, 1u));
    var avg = vec3<f32>(0.0);
    if (backface_hits < spp) {
        avg = clamp(sum / valid_samples, vec3<f32>(0.0), vec3<f32>(60000.0));
    }
    probe_jobs[idx].out_rgb_and_backface = vec4<f32>(avg, f32(backface_hits) * inv_spp);
}

@compute @workgroup_size(64, 1, 1)
fn bake_probes_opaque_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_i = gid.x;
    if (local_i >= params.active_count) {
        return;
    }
    let idx = params.active_offset + local_i;
    let job = probe_jobs[idx];

    let origin = job.pos;
    let axis = dir_vec_from_id(job.axis_id);
    let basis = build_orthonormal_basis(axis);
    let bn_x = (idx * 19u) & 63u;
    let bn_y = ((idx >> 4u) * 31u) & 63u;

    let sun_dir = params.sun_dir_and_cos_cone.xyz;
    let cos_sun_cone = params.sun_dir_and_cos_cone.w;
    let sun_color = params.sun_color_and_illuminance.xyz;
    let sun_illuminance = params.sun_color_and_illuminance.w;
    let hit_sun_bias = clamp(params.base_texel_size * 0.2, 0.004, 0.03);

    let spp = max(params.total_samples, 1u);
    let inv_spp = 1.0 / f32(spp);
    var sum = vec3<f32>(0.0);
    var backface_hits = 0u;
    let r2_dir_start = sample_blue_noise_r2_start(bn_x, bn_y, 48u + job.axis_id);
    let r2_sun_start = sample_blue_noise_r2_start(bn_x, bn_y, 56u + job.axis_id);

    for (var s = 0u; s < spp; s = s + 1u) {
        let rnd = eval_r2_step(r2_dir_start, s);
        let u1 = rnd.x;
        let u2 = rnd.y * 0.992;
        let phi = TAU * u1;
        let r = sqrt(u2);
        let z = sqrt(max(1.0 - u2, 0.0));
        let rd = normalize(basis[0] * (r * cos(phi)) + basis[1] * (r * sin(phi)) + axis * z);

        let hit = trace_closest_opaque(origin, rd, 0.02, 1e5, 0.0);
        var sample_rad = vec3<f32>(0.0);
        if (hit.hit) {
            if (hit.backface) {
                backface_hits = backface_hits + 1u;
                continue;
            }
            let cached = lookup_cached_irradiance(hit.pos, hit.normal);
            var cached_irr = vec3<f32>(0.0);
            if (cached.w > 0.5) {
                if (cached.w >= 1.5 && sun_illuminance > 0.0) {
                    cached_irr = cached.xyz;
                    let ndotl_s = dot(hit.normal, sun_dir);
                    if (ndotl_s > 0.0) {
                        let srnd = eval_r2_step(r2_sun_start, s);
                        let s_dir = sample_cone_dir(sun_dir, cos_sun_cone, srnd.x, srnd.y);
                        if (!trace_any_opaque(
                            hit.pos + hit.normal * hit_sun_bias,
                            s_dir,
                            hit_sun_bias,
                            1e5,
                            hit_sun_bias * 8.0,
                            false,
                        )) {
                            cached_irr = cached_irr + sun_color * (sun_illuminance * ndotl_s / PI);
                        }
                    }
                } else {
                    cached_irr = cached.xyz;
                }
            }
            sample_rad = cached_irr * hit.albedo + hit.emissive;
        } else {
            sample_rad = sample_sky(rd);
        }
        sum = sum + clamp_firefly_radiance(sample_rad, params.firefly_max_lum);
    }

    let valid_samples = f32(max(spp - backface_hits, 1u));
    var avg = vec3<f32>(0.0);
    if (backface_hits < spp) {
        avg = clamp(sum / valid_samples, vec3<f32>(0.0), vec3<f32>(60000.0));
    }
    probe_jobs[idx].out_rgb_and_backface = vec4<f32>(avg, f32(backface_hits) * inv_spp);
}
