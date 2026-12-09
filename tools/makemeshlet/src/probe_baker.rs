//! 一体化 3D Irradiance Volume（Valve Ambient Cube 6 轴探针）离线烘焙模块：
//! - 复用 VLM 的 SAH BVH、灯光、HDRI 与已烘焙完成的 SpatialHash VLM Radiance Cache 执行 1-Bounce Final Gather；
//! - 输出严格遵循 Bevy `irradiance_volume.wesl` 3D 排布 `(Rx, 2*Ry, 3*Rz)` 的标准 `RGB9E5` KTX2 纹理；
//! - 内置“墙内/石柱内黑斑剔除”：统计每个探针命中单面背面的比例，超出阈值时从 6 邻域有效探针迭代膨胀填补。

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::path::Path;
use std::time::Instant;

use bevy_math::Vec3;
use bevy_tasks::{AsyncComputeTaskPool, ParallelSlice};
use bytemuck::{Pod, Zeroable};

use crate::ktx2_writer::{create_ktx2_3d_rgb9e5, pack_rgb9e5};
use crate::vlm_baker::{
    BakedSunLight, SkySampler, TileCoord, TileData, VlmBvh, build_orthonormal_basis,
    clamp_firefly_radiance, compute_firefly_max_lum, lookup_cached_irradiance,
    sample_blue_noise_r2, sample_cone_dir,
};

/// 探针网格离线烘焙参数
#[derive(Debug, Clone, Copy)]
pub struct ProbeBakeConfig {
    pub enabled: bool,
    /// 体素分辨率 [Rx, Ry, Rz]
    pub resolution: [u32; 3],
    /// 每个轴向的余弦半球路径追踪采样数
    pub spp: u32,
    /// 背面命中比例超过此阈值则判为墙体内部无效探针，交由邻域膨胀替换
    pub max_backface_ratio: f32,
    /// 6 邻域有效探针膨胀迭代次数
    pub dilation_passes: u32,
    /// 可选垂直活动高度带裁剪 [min_y, max_y]（针对有限高低差动作游戏关卡）
    pub height_band: Option<[f32; 2]>,
    /// 可选自定义 XZ 探针体积包围盒 [min_x, max_x, min_z, max_z]（用于多 Zone 分区避免扩展遮挡几何拉大探针范围）
    pub custom_xz_bounds: Option<[f32; 4]>,
}

impl Default for ProbeBakeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            resolution: [24, 8, 24],
            spp: 64,
            max_backface_ratio: 0.25,
            dilation_passes: 4,
            height_band: None,
            custom_xz_bounds: None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuProbeJob {
    pub pos: [f32; 3],
    pub axis_id: u32,
    /// xyz = 辐照度 / PI, w = 背面命中占比 (0..=1)
    pub out_rgb_and_backface: [f32; 4],
}

pub(crate) struct ProbeBakeOutput {
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub resolution: [u32; 3],
    pub valid_count: usize,
    pub dilated_count: usize,
}

#[inline]
pub(crate) fn probe_axis_dir(axis_id: u32) -> Vec3 {
    match axis_id {
        0 => Vec3::X,
        1 => Vec3::NEG_X,
        2 => Vec3::Y,
        3 => Vec3::NEG_Y,
        4 => Vec3::Z,
        _ => Vec3::NEG_Z,
    }
}

/// 根据静态 BVH 包围盒与可选高度带/自定义 XZ 范围推导紧凑的探针体积世界范围
pub(crate) fn compute_probe_volume_bounds(
    bvh: &VlmBvh,
    height_band: Option<[f32; 2]>,
    custom_xz_bounds: Option<[f32; 4]>,
) -> ([f32; 3], [f32; 3]) {
    if bvh.is_empty() {
        return ([-1.0; 3], [1.0; 3]);
    }
    let mut bmin = Vec3::from_array(bvh.root_aabb_min);
    let mut bmax = Vec3::from_array(bvh.root_aabb_max);
    let extent = (bmax - bmin).max(Vec3::splat(0.5));
    let pad = (extent * 0.03).clamp(Vec3::splat(0.25), Vec3::splat(1.5));
    bmin -= pad;
    bmax += pad;

    if let Some([x0, x1, z0, z1]) = custom_xz_bounds {
        let lo_x = x0.min(x1);
        let hi_x = x0.max(x1).max(lo_x + 1.0);
        let lo_z = z0.min(z1);
        let hi_z = z0.max(z1).max(lo_z + 1.0);
        bmin.x = lo_x;
        bmax.x = hi_x;
        bmin.z = lo_z;
        bmax.z = hi_z;
    }

    if let Some([min_y, max_y]) = height_band {
        let lo = min_y.min(max_y);
        let hi = min_y.max(max_y).max(lo + 1.0);
        bmin.y = bmin.y.max(lo);
        bmax.y = bmax.y.min(hi).max(bmin.y + 1.0);
    }

    (bmin.to_array(), bmax.to_array())
}

pub(crate) fn build_probe_jobs(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    resolution: [u32; 3],
) -> Vec<GpuProbeJob> {
    let [rx, ry, rz] = [
        resolution[0].max(1),
        resolution[1].max(1),
        resolution[2].max(1),
    ];
    let bmin = Vec3::from_array(bounds_min);
    let size = (Vec3::from_array(bounds_max) - bmin).max(Vec3::splat(0.1));
    let mut jobs = Vec::with_capacity((rx * ry * rz * 6) as usize);

    for z in 0..rz {
        let fz = (z as f32 + 0.5) / rz as f32;
        for y in 0..ry {
            let fy = (y as f32 + 0.5) / ry as f32;
            for x in 0..rx {
                let fx = (x as f32 + 0.5) / rx as f32;
                let pos = bmin + size * Vec3::new(fx, fy, fz);
                for axis_id in 0..6u32 {
                    jobs.push(GpuProbeJob {
                        pos: pos.to_array(),
                        axis_id,
                        out_rgb_and_backface: [0.0; 4],
                    });
                }
            }
        }
    }
    jobs
}

/// CPU 多线程探针烘焙（无 GPU 或 `--vlm-cpu` 时自动使用）
pub(crate) fn bake_probes_cpu(
    bvh: &VlmBvh,
    sun: &BakedSunLight,
    cos_sun_cone: f32,
    sky: &SkySampler,
    tiles_map: &HashMap<TileCoord, usize>,
    tile_list: &[TileData],
    effective_texel_size: f32,
    levels: u32,
    spp: u32,
    jobs: &mut [GpuProbeJob],
) {
    let pool = AsyncComputeTaskPool::get();
    let spp = spp.max(8);
    let inv_spp = 1.0 / spp as f32;
    let sun_dir = sun.dir_to_light.normalize_or_zero();
    let firefly_max_lum = compute_firefly_max_lum(sun, &[], sky);
    let hit_sun_bias = (effective_texel_size * 0.2).clamp(0.004, 0.03);
    let indices: Vec<usize> = (0..jobs.len()).collect();

    let results: Vec<Vec<[f32; 4]>> = indices.par_chunk_map(pool, 64, |_, chunk| {
        let mut out = Vec::with_capacity(chunk.len());
        for &ji in chunk {
            let job = jobs[ji];
            let origin = Vec3::from_array(job.pos);
            let axis = probe_axis_dir(job.axis_id);
            let (tangent, bitangent) = build_orthonormal_basis(axis);
            let bn_x = (ji as u32).wrapping_mul(19) & 63;
            let bn_y = ((ji as u32).wrapping_shr(4)).wrapping_mul(31) & 63;

            let mut sum = Vec3::ZERO;
            let mut backface_hits = 0u32;
            for s in 0..spp {
                let (u1, u2_raw) = sample_blue_noise_r2(bn_x, bn_y, s, 48 + job.axis_id);
                let u2 = u2_raw * 0.992;
                let phi = TAU * u1;
                let r = u2.sqrt();
                let z = (1.0 - u2).sqrt();
                let rd = (tangent * (r * phi.cos()) + bitangent * (r * phi.sin()) + axis * z)
                    .normalize();

                // backface_guard_dist = 0.0 确保探针在墙体内能命中单面背面从而触发剔除
                let (hit_opt, ray_trans) =
                    bvh.trace_closest_with_transmission(origin, rd, 0.02, 1e5, 0.0);
                let sample_rad = if let Some(hit) = hit_opt {
                    if hit.backface {
                        backface_hits += 1;
                        continue;
                    }
                    let cached_irr = if let Some(cached) = lookup_cached_irradiance(
                        tiles_map,
                        tile_list,
                        hit.pos,
                        hit.normal,
                        effective_texel_size,
                        levels,
                    ) {
                        if sun.illuminance > 0.0 && cached.sun_vis > 0.02 && cached.sun_vis < 0.98 {
                            let n_dot_l = hit.normal.dot(sun_dir);
                            if n_dot_l > 0.0 {
                                let (su1, su2) =
                                    sample_blue_noise_r2(bn_x, bn_y, s, 56 + job.axis_id);
                                let s_dir = sample_cone_dir(sun_dir, cos_sun_cone, su1, su2);
                                let s_trans = bvh.trace_shadow_transmission(
                                    hit.pos + hit.normal * hit_sun_bias,
                                    s_dir,
                                    hit_sun_bias,
                                    1e5,
                                    hit_sun_bias * 8.0,
                                    false,
                                );
                                cached.non_sun_irr
                                    + sun.color * s_trans * (sun.illuminance * n_dot_l / PI)
                            } else {
                                cached.non_sun_irr
                            }
                        } else {
                            cached.total_irr
                        }
                    } else {
                        Vec3::ZERO
                    };
                    (cached_irr * hit.albedo + hit.emissive) * ray_trans
                } else {
                    // 未命中不透明几何体（或完全穿透半透明玻璃射向天空）
                    sky.sample(rd) * ray_trans
                };
                sum += clamp_firefly_radiance(sample_rad, firefly_max_lum);
            }

            let valid_samples = (spp - backface_hits).max(1) as f32;
            let avg = if backface_hits == spp {
                Vec3::ZERO
            } else {
                (sum / valid_samples).clamp(Vec3::ZERO, Vec3::splat(60000.0))
            };
            out.push([avg.x, avg.y, avg.z, backface_hits as f32 * inv_spp]);
        }
        out
    });

    let mut idx = 0usize;
    for chunk in results {
        for val in chunk {
            jobs[idx].out_rgb_and_backface = val;
            idx += 1;
        }
    }
}

/// 墙内探针防黑斑：若探针 6 轴平均背面命中比例超限，则从 6 邻域有效探针迭代均值膨胀替换
pub(crate) fn dilate_invalid_probes(
    resolution: [u32; 3],
    jobs: &mut [GpuProbeJob],
    max_backface_ratio: f32,
    dilation_passes: u32,
) -> (usize, usize) {
    let [rx, ry, rz] = [
        resolution[0].max(1) as usize,
        resolution[1].max(1) as usize,
        resolution[2].max(1) as usize,
    ];
    let probe_count = rx * ry * rz;
    if probe_count == 0 || jobs.len() != probe_count * 6 {
        return (0, 0);
    }

    let mut valid = vec![false; probe_count];
    let mut valid_count = 0usize;
    for p in 0..probe_count {
        let mut bf_sum = 0.0f32;
        for a in 0..6 {
            bf_sum += jobs[p * 6 + a].out_rgb_and_backface[3];
        }
        let bf_avg = bf_sum / 6.0;
        if bf_avg <= max_backface_ratio {
            valid[p] = true;
            valid_count += 1;
        }
    }

    if valid_count == 0 || valid_count == probe_count || dilation_passes == 0 {
        return (valid_count, 0);
    }

    let mut dilated_total = 0usize;
    let offsets: [(isize, isize, isize); 6] = [
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ];

    for _pass in 0..dilation_passes {
        let prev_valid = valid.clone();
        let mut updates: Vec<(usize, [[f32; 3]; 6])> = Vec::new();

        for z in 0..rz {
            for y in 0..ry {
                for x in 0..rx {
                    let p = (z * ry + y) * rx + x;
                    if prev_valid[p] {
                        continue;
                    }
                    let mut sum_axes = [[0.0f32; 3]; 6];
                    let mut nb_cnt = 0u32;
                    for &(dx, dy, dz) in &offsets {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        let nz = z as isize + dz;
                        if nx < 0
                            || ny < 0
                            || nz < 0
                            || nx >= rx as isize
                            || ny >= ry as isize
                            || nz >= rz as isize
                        {
                            continue;
                        }
                        let np = ((nz as usize) * ry + (ny as usize)) * rx + (nx as usize);
                        if !prev_valid[np] {
                            continue;
                        }
                        nb_cnt += 1;
                        for a in 0..6 {
                            let rgb = jobs[np * 6 + a].out_rgb_and_backface;
                            sum_axes[a][0] += rgb[0];
                            sum_axes[a][1] += rgb[1];
                            sum_axes[a][2] += rgb[2];
                        }
                    }
                    if nb_cnt > 0 {
                        let inv = 1.0 / nb_cnt as f32;
                        for a in 0..6 {
                            sum_axes[a][0] *= inv;
                            sum_axes[a][1] *= inv;
                            sum_axes[a][2] *= inv;
                        }
                        updates.push((p, sum_axes));
                    }
                }
            }
        }

        if updates.is_empty() {
            break;
        }
        for (p, axes) in updates {
            valid[p] = true;
            dilated_total += 1;
            for a in 0..6 {
                jobs[p * 6 + a].out_rgb_and_backface[0] = axes[a][0];
                jobs[p * 6 + a].out_rgb_and_backface[1] = axes[a][1];
                jobs[p * 6 + a].out_rgb_and_backface[2] = axes[a][2];
            }
        }
    }

    (valid_count, dilated_total)
}

/// 按 Bevy `irradiance_volume.wesl` 规范打包为 `(Rx, 2*Ry, 3*Rz)` 3D `RGB9E5` KTX2 字节流：
/// - `y ∈ [0, Ry)` 存 `+X, +Y, +Z`；`y ∈ [Ry, 2*Ry)` 存 `-X, -Y, -Z`；
/// - `z ∈ [0, Rz)` 存 `±X`；`z ∈ [Rz, 2*Rz)` 存 `±Y`；`z ∈ [2*Rz, 3*Rz)` 存 `±Z`。
pub(crate) fn pack_probes_to_ktx2(resolution: [u32; 3], jobs: &[GpuProbeJob]) -> Vec<u8> {
    let [rx, ry, rz] = [
        resolution[0].max(1) as usize,
        resolution[1].max(1) as usize,
        resolution[2].max(1) as usize,
    ];
    let tex_w = rx;
    let tex_h = ry * 2;
    let tex_d = rz * 3;
    let mut pixels = vec![0u32; tex_w * tex_h * tex_d];

    // axis_id: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z
    // Bevy `irradiance_volume.wesl` line 71:
    //   neg_offset = select(0.0, 0.5, N < 0.0) -> +XYZ in [0, Ry), -XYZ in [Ry, 2*Ry)
    let axis_map = [
        (0usize, 0usize, 0usize), // +X
        (1usize, 1usize, 0usize), // -X
        (2usize, 0usize, 1usize), // +Y
        (3usize, 1usize, 1usize), // -Y
        (4usize, 0usize, 2usize), // +Z
        (5usize, 1usize, 2usize), // -Z
    ];

    for z in 0..rz {
        for y in 0..ry {
            for x in 0..rx {
                let p = (z * ry + y) * rx + x;
                for &(axis_id, neg_half, slice_axis) in &axis_map {
                    let rgb = jobs[p * 6 + axis_id].out_rgb_and_backface;
                    let tx = x;
                    let ty = y + neg_half * ry;
                    let tz = z + slice_axis * rz;
                    let dst_idx = (tz * tex_h + ty) * tex_w + tx;
                    pixels[dst_idx] = pack_rgb9e5(rgb[0], rgb[1], rgb[2]);
                }
            }
        }
    }

    create_ktx2_3d_rgb9e5(tex_w as u32, tex_h as u32, tex_d as u32, &pixels)
}

pub(crate) fn bake_and_save_probes(
    bvh: &VlmBvh,
    sun: &BakedSunLight,
    cos_sun_cone: f32,
    sky: &SkySampler,
    tiles_map: &HashMap<TileCoord, usize>,
    tile_list: &[TileData],
    tile_table: &[[u32; 2]],
    table_mask: u32,
    search_count: u32,
    effective_texel_size: f32,
    levels: u32,
    gpu_ctx: Option<&crate::vlm_gpu::VlmGpuContext>,
    config: ProbeBakeConfig,
    out_probe_path: &Path,
) -> Result<ProbeBakeOutput, Box<dyn std::error::Error>> {
    let t_start = Instant::now();
    let resolution = [
        config.resolution[0].max(1),
        config.resolution[1].max(1),
        config.resolution[2].max(1),
    ];
    let (bounds_min, bounds_max) =
        compute_probe_volume_bounds(bvh, config.height_band, config.custom_xz_bounds);
    let mut jobs = build_probe_jobs(bounds_min, bounds_max, resolution);
    let spp = config.spp.max(8);

    let mut used_gpu = false;
    if let Some(ctx) = gpu_ctx {
        match ctx.bake_irradiance_probes(
            sun,
            cos_sun_cone,
            sky,
            tile_table,
            table_mask,
            search_count,
            tile_list,
            effective_texel_size,
            levels,
            spp,
            &mut jobs,
        ) {
            Ok(()) => {
                used_gpu = true;
            }
            Err(err) => {
                eprintln!(
                    "  [Probe-GPU] 探针 GPU 烘焙出错（{err}），自动回退多线程 CPU..."
                );
            }
        }
    }
    if !used_gpu {
        bake_probes_cpu(
            bvh,
            sun,
            cos_sun_cone,
            sky,
            tiles_map,
            tile_list,
            effective_texel_size,
            levels,
            spp,
            &mut jobs,
        );
    }

    let (valid_count, dilated_count) = dilate_invalid_probes(
        resolution,
        &mut jobs,
        config.max_backface_ratio,
        config.dilation_passes,
    );
    let ktx2_bytes = pack_probes_to_ktx2(resolution, &jobs);
    if let Some(parent) = out_probe_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_probe_path, &ktx2_bytes)?;

    println!(
        "  [Probe] 3D 辐照度探针烘焙完成 [{}] ({:.2}s): {}x{}x{} ({} 有效, 膨胀修复 {} 墙内点) -> {} ({:.1} KB)",
        if used_gpu { "GPU" } else { "CPU" },
        t_start.elapsed().as_secs_f64(),
        resolution[0],
        resolution[1],
        resolution[2],
        valid_count,
        dilated_count,
        out_probe_path.display(),
        ktx2_bytes.len() as f64 / 1024.0
    );

    Ok(ProbeBakeOutput {
        bounds_min,
        bounds_max,
        resolution,
        valid_count,
        dilated_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_dilation_fills_wall_interior_and_packs_valid_ktx2() {
        let res = [2u32, 2u32, 2u32];
        let mut jobs = build_probe_jobs([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], res);
        // 设定所有探针有效，唯独 (0,0,0) 判定为墙内（backface_ratio = 0.8）
        for p in 0..8 {
            for a in 0..6 {
                let idx = p * 6 + a;
                if p == 0 {
                    jobs[idx].out_rgb_and_backface = [0.0, 0.0, 0.0, 0.8];
                } else {
                    jobs[idx].out_rgb_and_backface = [12.0, 24.0, 36.0, 0.0];
                }
            }
        }
        let (valid_cnt, dilated_cnt) = dilate_invalid_probes(res, &mut jobs, 0.25, 2);
        assert_eq!(valid_cnt, 7);
        assert_eq!(dilated_cnt, 1);
        assert!((jobs[0].out_rgb_and_backface[0] - 12.0).abs() < 1e-4);

        let ktx = pack_probes_to_ktx2(res, &jobs);
        let reader = ktx2::Reader::new(&ktx).unwrap();
        assert_eq!(
            (
                reader.header().pixel_width,
                reader.header().pixel_height,
                reader.header().pixel_depth
            ),
            (2, 4, 6)
        );
    }
}
