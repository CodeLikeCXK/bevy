//! 标准 `Mesh3d` 多级 LOD 生成与 `.mesh3d_lod` 二进制资产导出模块
//!
//! 用途：
//! 针对不适合走 Meshlet 管线的物体（如植物树叶 `AlphaMode::Mask`、玻璃/酒瓶 `AlphaMode::Blend`），
//! 在离线阶段使用 `meshopt` 对三角形索引执行边界锁定边折叠简化，生成共享同一套顶点数据的多级 LOD，
//! 并使用 LZ4 流式压缩保存为 `.mesh3d_lod` 文件，供渲染器端配合 `VisibilityRange` 加载。
//!
//! `.mesh3d_lod` 文件二进制布局（Little-Endian）：
//! 1. Magic (8 bytes): `b"BM3DLOD1"`
//! 2. Version (u32): `1`（20 字节头）或 `2`（24 字节头，含 `flags: u32`）
//! 3. VertexCount (u32): 顶点数量 N
//! 4. LodCount (u32): LOD 级别数量 L
//! 4.5. Flags (仅 Version 2, u32): `bit 0 = HAS_VERTEX_COLORS (sRGB RGBA8)`，`bit 2 = SKIP_TANGENTS`
//! 5. LZ4 Frame 压缩体，解压后依次包含：
//!    - positions: N * [f32; 3]
//!    - normals:   N * [f32; 3]
//!    - uvs:       N * [f32; 2]
//!    - colors (仅置位 HAS_VERTEX_COLORS 时): N * [u8; 4]
//!    - 重复 L 次：
//!      - index_count (u32): 当前 LOD 的索引数量 K_i
//!      - indices: K_i * u32

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;

use lz4_flex::frame::{FrameDecoder, FrameEncoder};
use meshopt::{
    simplify_sloppy, simplify_with_attributes_and_locks, SimplifyOptions, VertexDataAdapter,
};

const MESH3D_LOD_MAGIC: &[u8; 8] = b"BM3DLOD1";
const MESH3D_LOD_VERSION: u32 = 1;
const MESH3D_LOD_VERSION_V2: u32 = 2;
pub const MESH3D_LOD_FLAG_VERTEX_COLORS: u32 = 1 << 0;
pub const MESH3D_LOD_FLAG_SKIP_TANGENTS: u32 = 1 << 2;

/// 一份完整的 Mesh3d 多级 LOD 资产数据
#[derive(Clone)]
pub struct Mesh3dLodAsset {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// 可选 sRGB RGBA8 顶点色（供 HLOD 合并代理免贴图/低开销绘制）
    pub colors: Option<Vec<[u8; 4]>>,
    /// 若为 true，加载期跳过生成 Tangent（节省 16B/顶点显存）
    pub skip_tangents: bool,
    /// 各级 LOD 的三角形索引（按从精细到粗糙排序：LOD0, LOD1, ...）
    pub lod_indices: Vec<Vec<u32>>,
}

/// 解析逗号分隔的 LOD 简化比例字符串（例如 `"1.0,0.4,0.15"`）
pub fn parse_lod_ratios(raw: Option<&str>, fallback: &[f32]) -> Vec<f32> {
    let Some(s) = raw else {
        return fallback.to_vec();
    };
    let parsed: Vec<f32> = s
        .split(',')
        .filter_map(|part| part.trim().parse::<f32>().ok())
        .map(|v| v.clamp(0.02, 1.0))
        .collect();
    if parsed.is_empty() {
        fallback.to_vec()
    } else {
        parsed
    }
}

/// 解析逗号分隔的 LOD 切换/剔除距离字符串（例如 `"18,45,120"`）
pub fn parse_lod_distances(raw: Option<&str>, fallback: &[f32]) -> Vec<f32> {
    let Some(s) = raw else {
        return fallback.to_vec();
    };
    let parsed: Vec<f32> = s
        .split(',')
        .filter_map(|part| part.trim().parse::<f32>().ok())
        .filter(|v| *v > 0.0)
        .collect();
    if parsed.is_empty() {
        fallback.to_vec()
    } else {
        parsed
    }
}

/// Mesh3d 多级 LOD 构建参数（控制离散叶片抽稀的面积补偿缩放）
#[derive(Debug, Clone, Copy)]
pub struct Mesh3dLodBuildOptions {
    pub leaf_area_compensation: bool,
    pub max_leaf_scale: f32,
}

impl Default for Mesh3dLodBuildOptions {
    fn default() -> Self {
        Self {
            leaf_area_compensation: true,
            max_leaf_scale: 1.75,
        }
    }
}

/// 仅保留 `LOD0` 索引实际引用的顶点与属性，确保反复运行 `--rebuild-mesh3d-lods` 幂等不膨胀
pub fn compact_mesh3d_to_lod0(asset: Mesh3dLodAsset) -> Mesh3dLodAsset {
    if asset.lod_indices.is_empty() || asset.positions.is_empty() {
        return asset;
    }
    let vert_count = asset.positions.len();
    let has_valid_colors = asset
        .colors
        .as_ref()
        .is_some_and(|c| c.len() == vert_count);
    let lod0 = &asset.lod_indices[0];
    let mut remap = vec![u32::MAX; vert_count];
    let mut out_pos = Vec::new();
    let mut out_nrm = Vec::new();
    let mut out_uv = Vec::new();
    let mut out_col = has_valid_colors.then(Vec::new);
    let mut out_lod0 = Vec::with_capacity(lod0.len());

    for &vi_u32 in lod0 {
        let vi = vi_u32 as usize;
        if vi >= vert_count {
            continue;
        }
        let mapped = if remap[vi] != u32::MAX {
            remap[vi]
        } else {
            let next = out_pos.len() as u32;
            remap[vi] = next;
            out_pos.push(asset.positions[vi]);
            out_nrm.push(asset.normals[vi]);
            out_uv.push(asset.uvs[vi]);
            if let (Some(src), Some(dst)) = (&asset.colors, &mut out_col) {
                dst.push(src[vi]);
            }
            next
        };
        out_lod0.push(mapped);
    }

    Mesh3dLodAsset {
        positions: out_pos,
        normals: out_nrm,
        uvs: out_uv,
        colors: out_col,
        skip_tangents: asset.skip_tangents,
        lod_indices: vec![out_lod0],
    }
}

/// 使用 `meshopt` 对输入网格按指定比例序列生成多级 LOD 索引缓冲
pub fn build_mesh3d_lod_asset(
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    base_indices: &[u32],
    ratios: &[f32],
) -> Result<Mesh3dLodAsset, String> {
    build_mesh3d_lod_asset_with_options(
        positions,
        normals,
        uvs,
        None,
        base_indices,
        ratios,
        Mesh3dLodBuildOptions::default(),
    )
}

/// 支持顶点色透传与离散叶片面积补偿的 `Mesh3d` 多级 LOD 构建入口
pub fn build_mesh3d_lod_asset_with_options(
    mut positions: Vec<[f32; 3]>,
    mut normals: Vec<[f32; 3]>,
    mut uvs: Vec<[f32; 2]>,
    colors: Option<Vec<[u8; 4]>>,
    base_indices: &[u32],
    ratios: &[f32],
    options: Mesh3dLodBuildOptions,
) -> Result<Mesh3dLodAsset, String> {
    let vert_count = positions.len();
    if vert_count == 0 || base_indices.len() < 3 {
        return Err("网格顶点或三角形数量为空，无法生成 LOD".to_string());
    }
    let has_valid_colors = colors.as_ref().is_some_and(|c| c.len() == vert_count);
    let mut extra_positions: Vec<[f32; 3]> = Vec::new();
    let mut extra_normals: Vec<[f32; 3]> = Vec::new();
    let mut extra_uvs: Vec<[f32; 2]> = Vec::new();
    let mut extra_colors: Vec<[u8; 4]> = Vec::new();

    // 构造 meshopt 位置适配器（stride = 12 bytes, offset = 0）
    let pos_bytes: &[u8] = bytemuck::cast_slice(&positions);
    let vertex_adapter = VertexDataAdapter::new(pos_bytes, size_of::<[f32; 3]>(), 0)
        .map_err(|e| format!("构造 VertexDataAdapter 失败: {e:?}"))?;

    // 将法线作为属性传入，避免简化过程破坏曲面明暗过渡
    let normal_floats: &[f32] = bytemuck::cast_slice(&normals);
    let normal_stride = size_of::<[f32; 3]>();
    let vertex_locks = vec![false; vert_count];

    let mut lod_indices = Vec::with_capacity(ratios.len());
    for &ratio in ratios {
        if ratio >= 0.999 {
            // LOD0 直接保留原始精细索引
            lod_indices.push(base_indices.to_vec());
            continue;
        }

        // 目标索引数必须是 3 的整数倍，且至少保留 1 个三角形
        let raw_target = ((base_indices.len() as f32) * ratio).round() as usize;
        let target_index_count = (raw_target / 3).max(1) * 3;

        // Pass 1：保边界有属性简化；对离散叶片卡片会自动进入 Pass 2/3/4 防止全顶点被 LockBorder 锁死
        let mut simplified = simplify_with_attributes_and_locks(
            base_indices,
            &vertex_adapter,
            normal_floats,
            &[0.5, 0.5, 0.5],
            normal_stride,
            &vertex_locks,
            target_index_count,
            f32::MAX,
            SimplifyOptions::LockBorder | SimplifyOptions::Permissive,
            None,
        );
        if simplified.len() < 3 {
            simplified = base_indices.to_vec();
        }
        // Pass 2：允许拓扑清理（Prune）跨越离散小片边界
        if simplified.len() > target_index_count.saturating_mul(5) / 4 {
            let s2 = simplify_with_attributes_and_locks(
                base_indices,
                &vertex_adapter,
                normal_floats,
                &[0.5, 0.5, 0.5],
                normal_stride,
                &vertex_locks,
                target_index_count,
                f32::MAX,
                SimplifyOptions::Permissive | SimplifyOptions::Prune,
                None,
            );
            if s2.len() >= 3 && s2.len() < simplified.len() {
                simplified = s2;
            }
        }
        // Pass 3：离散叶片连通岛均匀空间抽稀（彻底解决全开放边缘叶片无法减面的问题）
        let mut pending_prune: Option<PrunedIslandsResult> = None;
        if simplified.len() > target_index_count.saturating_mul(7) / 5 {
            let target_tris = (target_index_count / 3).max(1);
            let s3 = prune_disconnected_islands_to_target(&positions, &simplified, target_tris);
            if s3.indices.len() >= 3 && s3.indices.len() < simplified.len() {
                simplified = s3.indices.clone();
                pending_prune = Some(s3);
            }
        }
        // Pass 4：Sloppy 兜底
        if simplified.len() > target_index_count.saturating_mul(2) {
            let s4 = simplify_sloppy(&simplified, &vertex_adapter, target_index_count, 0.5, None);
            if s4.len() >= 3 && s4.len() < simplified.len() {
                simplified = s4;
                pending_prune = None;
            }
        }
        if options.leaf_area_compensation
            && options.max_leaf_scale > 1.01
            && let Some(pruned) = pending_prune
            && let Some(scaled_idx) = emit_scaled_leaf_islands(
                &pruned,
                &positions,
                &normals,
                &uvs,
                colors.as_deref().filter(|_| has_valid_colors),
                options.max_leaf_scale,
                &mut extra_positions,
                &mut extra_normals,
                &mut extra_uvs,
                &mut extra_colors,
            )
        {
            simplified = scaled_idx;
        }

        // 若极少数极端拓扑导致简化返回空，回退保留原始索引避免运行时缺面
        if simplified.len() < 3 {
            simplified = base_indices.to_vec();
        }

        lod_indices.push(simplified);
    }

    let mut out_colors = colors.filter(|_| has_valid_colors);
    if !extra_positions.is_empty() {
        positions.extend(extra_positions);
        normals.extend(extra_normals);
        uvs.extend(extra_uvs);
        if let Some(cols) = out_colors.as_mut() {
            cols.extend(extra_colors);
        }
    }

    Ok(Mesh3dLodAsset {
        positions,
        normals,
        uvs,
        colors: out_colors,
        skip_tangents: false,
        lod_indices,
    })
}

struct KeptLeafIsland {
    centroid: [f32; 3],
    tris: Vec<[u32; 3]>,
}

struct PrunedIslandsResult {
    indices: Vec<u32>,
    cur_tris: usize,
    kept_tris: usize,
    total_islands: usize,
    kept_islands: Vec<KeptLeafIsland>,
}

#[allow(clippy::too_many_arguments)]
fn emit_scaled_leaf_islands(
    pruned: &PrunedIslandsResult,
    orig_positions: &[[f32; 3]],
    orig_normals: &[[f32; 3]],
    orig_uvs: &[[f32; 2]],
    orig_colors: Option<&[[u8; 4]]>,
    max_leaf_scale: f32,
    extra_positions: &mut Vec<[f32; 3]>,
    extra_normals: &mut Vec<[f32; 3]>,
    extra_uvs: &mut Vec<[f32; 2]>,
    extra_colors: &mut Vec<[u8; 4]>,
) -> Option<Vec<u32>> {
    if pruned.total_islands < 16 || pruned.kept_tris == 0 || pruned.kept_tris >= pruned.cur_tris {
        return None;
    }
    let scale = ((pruned.cur_tris as f32) / (pruned.kept_tris as f32))
        .sqrt()
        .clamp(1.0, max_leaf_scale);
    if scale <= 1.01 {
        return None;
    }

    let orig_vert_count = orig_positions.len();
    let mut out = Vec::with_capacity(pruned.kept_tris * 3);
    for isl in &pruned.kept_islands {
        // 超过 16 面的大块连通体通常是枝干/藤蔓主干，保留原坐标避免胀破错位
        if isl.tris.len() > 16 {
            for t in &isl.tris {
                out.extend_from_slice(t);
            }
            continue;
        }
        let mut local_map: HashMap<u32, u32> = HashMap::with_capacity(isl.tris.len() * 3);
        let c = isl.centroid;
        for t in &isl.tris {
            for &vi in t {
                let new_idx = if let Some(&mapped) = local_map.get(&vi) {
                    mapped
                } else {
                    let v = vi as usize;
                    let p = orig_positions[v];
                    let scaled_p = [
                        c[0] + (p[0] - c[0]) * scale,
                        c[1] + (p[1] - c[1]) * scale,
                        c[2] + (p[2] - c[2]) * scale,
                    ];
                    let assigned = (orig_vert_count + extra_positions.len()) as u32;
                    extra_positions.push(scaled_p);
                    extra_normals.push(orig_normals[v]);
                    extra_uvs.push(orig_uvs[v]);
                    if let Some(cols) = orig_colors {
                        extra_colors.push(cols[v]);
                    }
                    local_map.insert(vi, assigned);
                    assigned
                };
                out.push(new_idx);
            }
        }
    }
    (out.len() >= 3).then_some(out)
}

/// 按空间网格排序后对离散连通叶片岛做确定性比例抽稀，保证外观分布均匀且三角面稳定收敛
fn prune_disconnected_islands_to_target(
    positions: &[[f32; 3]],
    indices: &[u32],
    target_tris: usize,
) -> PrunedIslandsResult {
    let cur_tris = indices.len() / 3;
    if cur_tris <= target_tris || positions.is_empty() || indices.len() < 3 {
        return PrunedIslandsResult {
            indices: indices.to_vec(),
            cur_tris,
            kept_tris: cur_tris,
            total_islands: 0,
            kept_islands: Vec::new(),
        };
    }
    let vert_count = positions.len();
    let mut parent: Vec<u32> = (0..vert_count as u32).collect();
    #[inline]
    fn find_root(parent: &mut [u32], mut x: usize) -> usize {
        while parent[x] as usize != x {
            let p = parent[x] as usize;
            parent[x] = parent[p];
            x = p;
        }
        x
    }
    #[inline]
    fn union_verts(parent: &mut [u32], a: usize, b: usize) {
        let ra = find_root(parent, a);
        let rb = find_root(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra as u32;
            } else {
                parent[ra] = rb as u32;
            }
        }
    }

    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a < vert_count && b < vert_count && c < vert_count {
            union_verts(&mut parent, a, b);
            union_verts(&mut parent, b, c);
        }
    }

    struct Island {
        key: (i32, i32, i32),
        pos_sum: [f64; 3],
        tris: Vec<[u32; 3]>,
    }
    let mut root_to_idx: HashMap<usize, usize> = HashMap::new();
    let mut islands: Vec<Island> = Vec::new();
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= vert_count || b >= vert_count || c >= vert_count {
            continue;
        }
        let r = find_root(&mut parent, a);
        let cx = ((positions[a][0] + positions[b][0] + positions[c][0]) / 3.0) as f64;
        let cy = ((positions[a][1] + positions[b][1] + positions[c][1]) / 3.0) as f64;
        let cz = ((positions[a][2] + positions[b][2] + positions[c][2]) / 3.0) as f64;
        if let Some(&idx) = root_to_idx.get(&r) {
            let isl = &mut islands[idx];
            isl.pos_sum[0] += cx;
            isl.pos_sum[1] += cy;
            isl.pos_sum[2] += cz;
            isl.tris.push([tri[0], tri[1], tri[2]]);
        } else {
            let idx = islands.len();
            root_to_idx.insert(r, idx);
            islands.push(Island {
                key: (0, 0, 0),
                pos_sum: [cx, cy, cz],
                tris: vec![[tri[0], tri[1], tri[2]]],
            });
        }
    }
    let total_islands = islands.len();
    if total_islands < 2 {
        return PrunedIslandsResult {
            indices: indices.to_vec(),
            cur_tris,
            kept_tris: cur_tris,
            total_islands,
            kept_islands: Vec::new(),
        };
    }
    for isl in &mut islands {
        let inv = 1.0 / (isl.tris.len().max(1) as f64);
        let cx = isl.pos_sum[0] * inv;
        let cy = isl.pos_sum[1] * inv;
        let cz = isl.pos_sum[2] * inv;
        isl.key = (
            (cx * 20.0).round() as i32,
            (cz * 20.0).round() as i32,
            (cy * 20.0).round() as i32,
        );
    }
    islands.sort_by_key(|isl| isl.key);

    let keep_ratio = (target_tris.max(1) as f64) / (cur_tris.max(1) as f64);
    let mut seen_tris = 0usize;
    let mut kept_tris = 0usize;
    let mut out = Vec::with_capacity(target_tris * 3);
    let mut kept_islands = Vec::new();
    for isl in islands {
        let n = isl.tris.len();
        seen_tris += n;
        if kept_tris < target_tris
            && (kept_tris == 0 || (kept_tris as f64) <= (seen_tris as f64) * keep_ratio)
        {
            kept_tris += n;
            let inv = 1.0 / (n.max(1) as f64);
            let centroid = [
                (isl.pos_sum[0] * inv) as f32,
                (isl.pos_sum[1] * inv) as f32,
                (isl.pos_sum[2] * inv) as f32,
            ];
            for t in &isl.tris {
                out.extend_from_slice(t);
            }
            kept_islands.push(KeptLeafIsland {
                centroid,
                tris: isl.tris,
            });
        }
    }
    if out.len() < 3 {
        return PrunedIslandsResult {
            indices: indices.to_vec(),
            cur_tris,
            kept_tris: cur_tris,
            total_islands,
            kept_islands: Vec::new(),
        };
    }
    PrunedIslandsResult {
        indices: out,
        cur_tris,
        kept_tris,
        total_islands,
        kept_islands,
    }
}

/// 将 `Mesh3dLodAsset` 写入 LZ4 压缩的 `.mesh3d_lod` 文件（无扩展属性时保持 v1 兼容）
pub fn save_mesh3d_lod_asset(
    asset: &Mesh3dLodAsset,
    out_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut raw_header_and_body = Vec::new();
    raw_header_and_body.extend_from_slice(MESH3D_LOD_MAGIC);

    let has_colors = asset
        .colors
        .as_ref()
        .is_some_and(|c| c.len() == asset.positions.len());
    let use_v2 = has_colors || asset.skip_tangents;
    let version = if use_v2 {
        MESH3D_LOD_VERSION_V2
    } else {
        MESH3D_LOD_VERSION
    };
    raw_header_and_body.extend_from_slice(&version.to_le_bytes());
    raw_header_and_body.extend_from_slice(&(asset.positions.len() as u32).to_le_bytes());
    raw_header_and_body.extend_from_slice(&(asset.lod_indices.len() as u32).to_le_bytes());
    if use_v2 {
        let mut flags = 0u32;
        if has_colors {
            flags |= MESH3D_LOD_FLAG_VERTEX_COLORS;
        }
        if asset.skip_tangents {
            flags |= MESH3D_LOD_FLAG_SKIP_TANGENTS;
        }
        raw_header_and_body.extend_from_slice(&flags.to_le_bytes());
    }

    // 压缩几何顶点与各级 LOD 索引数据
    let mut encoder = FrameEncoder::new(Vec::new());
    encoder.write_all(bytemuck::cast_slice(&asset.positions))?;
    encoder.write_all(bytemuck::cast_slice(&asset.normals))?;
    encoder.write_all(bytemuck::cast_slice(&asset.uvs))?;
    if has_colors && let Some(colors) = &asset.colors {
        encoder.write_all(bytemuck::cast_slice(colors))?;
    }

    for indices in &asset.lod_indices {
        let count = indices.len() as u32;
        encoder.write_all(&count.to_le_bytes())?;
        encoder.write_all(bytemuck::cast_slice(indices))?;
    }

    let compressed = encoder.finish()?;
    raw_header_and_body.extend_from_slice(&compressed);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, raw_header_and_body)?;
    Ok(())
}

/// 从 `.mesh3d_lod` 文件名尾部解析各级 LOD 简化比例（例如 `..._1.000_0.400_0.150.mesh3d_lod`）
pub fn infer_lod_ratios_from_filename(path: &Path, lod_count: usize) -> Vec<f32> {
    let fallback = match lod_count {
        0 | 1 => vec![1.0],
        2 => vec![1.0, 0.4],
        _ => vec![1.0, 0.4, 0.15],
    };
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return fallback;
    };
    let mut nums = Vec::new();
    for tok in stem.rsplit('_') {
        if let Ok(v) = tok.parse::<f32>()
            && v.is_finite()
            && v > 0.01
            && v <= 1.05
        {
            nums.push(v);
            if nums.len() == lod_count {
                break;
            }
        } else {
            break;
        }
    }
    if nums.len() == lod_count {
        nums.reverse();
        if nums.first().copied().unwrap_or(0.0) >= 0.99 {
            return nums;
        }
    }
    fallback
}

/// 从磁盘完整解码 `.mesh3d_lod` (v1/v2) 资产（含全部 LOD 级别、顶点色与 SkipTangents 标志）
pub fn load_mesh3d_lod_asset(path: &Path) -> Result<Mesh3dLodAsset, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读取 {} 失败: {e}", path.display()))?;
    if bytes.len() < 20 || &bytes[0..8] != MESH3D_LOD_MAGIC {
        return Err(format!("无效的 .mesh3d_lod 文件头: {}", path.display()));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let vert_count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let lod_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let (flags, body_offset) = match version {
        MESH3D_LOD_VERSION => (0u32, 20usize),
        MESH3D_LOD_VERSION_V2 => {
            if bytes.len() < 24 {
                return Err(format!("截断的 v2 .mesh3d_lod 文件: {}", path.display()));
            }
            (u32::from_le_bytes(bytes[20..24].try_into().unwrap()), 24usize)
        }
        _ => return Err(format!("不支持的 .mesh3d_lod 版本 {version}: {}", path.display())),
    };
    if vert_count == 0 || lod_count == 0 {
        return Err(format!("空的 .mesh3d_lod 几何: {}", path.display()));
    }

    let mut dec = FrameDecoder::new(&bytes[body_offset..]);
    let mut positions = vec![[0.0f32; 3]; vert_count];
    let mut normals = vec![[0.0f32; 3]; vert_count];
    let mut uvs = vec![[0.0f32; 2]; vert_count];
    dec.read_exact(bytemuck::cast_slice_mut(&mut positions))
        .map_err(|e| format!("解码 .mesh3d_lod 顶点失败: {e}"))?;
    dec.read_exact(bytemuck::cast_slice_mut(&mut normals))
        .map_err(|e| format!("解码 .mesh3d_lod 法线失败: {e}"))?;
    dec.read_exact(bytemuck::cast_slice_mut(&mut uvs))
        .map_err(|e| format!("解码 .mesh3d_lod UV 失败: {e}"))?;
    let colors = if (flags & MESH3D_LOD_FLAG_VERTEX_COLORS) != 0 {
        let mut cols = vec![[255u8; 4]; vert_count];
        dec.read_exact(bytemuck::cast_slice_mut(&mut cols))
            .map_err(|e| format!("解码 .mesh3d_lod 顶点色失败: {e}"))?;
        Some(cols)
    } else {
        None
    };
    let skip_tangents = (flags & MESH3D_LOD_FLAG_SKIP_TANGENTS) != 0;

    let mut lod_indices = Vec::with_capacity(lod_count);
    for lod_idx in 0..lod_count {
        let mut count_buf = [0u8; 4];
        dec.read_exact(&mut count_buf)
            .map_err(|e| format!("读取 LOD{lod_idx} 索引数量失败: {e}"))?;
        let idx_count = u32::from_le_bytes(count_buf) as usize;
        let mut indices = vec![0u32; idx_count];
        dec.read_exact(bytemuck::cast_slice_mut(&mut indices))
            .map_err(|e| format!("读取 LOD{lod_idx} 索引失败: {e}"))?;
        lod_indices.push(indices);
    }

    Ok(Mesh3dLodAsset {
        positions,
        normals,
        uvs,
        colors,
        skip_tangents,
        lod_indices,
    })
}

/// 从磁盘 `.mesh3d_lod` (v1/v2) 文件解码最高精度 LOD0 的顶点、法线、UV 与索引（供 `--vlm-only` 清单快车道复用）。
pub fn load_mesh3d_lod0_geometry(
    path: &Path,
) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>), String> {
    let asset = load_mesh3d_lod_asset(path)?;
    let lod0 = asset.lod_indices.into_iter().next().unwrap_or_default();
    Ok((asset.positions, asset.normals, asset.uvs, lod0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn save_mesh3d_lod_preserves_v1_and_writes_v2_with_colors() {
        let tmp_dir = std::env::temp_dir().join("makemeshlet_lod_mesh_test");
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let v1_path = tmp_dir.join("test_v1.mesh3d_lod");
        let v1_asset = Mesh3dLodAsset {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0]; 3],
            colors: None,
            skip_tangents: false,
            lod_indices: vec![vec![0, 1, 2]],
        };
        save_mesh3d_lod_asset(&v1_asset, &v1_path).unwrap();
        let v1_bytes = std::fs::read(&v1_path).unwrap();
        assert_eq!(&v1_bytes[0..8], b"BM3DLOD1");
        assert_eq!(u32::from_le_bytes(v1_bytes[8..12].try_into().unwrap()), 1);

        let v2_path = tmp_dir.join("test_v2.mesh3d_lod");
        let v2_asset = Mesh3dLodAsset {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0]; 3],
            colors: Some(vec![[255, 128, 64, 255]; 3]),
            skip_tangents: true,
            lod_indices: vec![vec![0, 1, 2]],
        };
        save_mesh3d_lod_asset(&v2_asset, &v2_path).unwrap();
        let v2_bytes = std::fs::read(&v2_path).unwrap();
        assert_eq!(u32::from_le_bytes(v2_bytes[8..12].try_into().unwrap()), 2);
        let flags = u32::from_le_bytes(v2_bytes[20..24].try_into().unwrap());
        assert_eq!(
            flags,
            MESH3D_LOD_FLAG_VERTEX_COLORS | MESH3D_LOD_FLAG_SKIP_TANGENTS
        );

        let mut dec = FrameDecoder::new(&v2_bytes[24..]);
        let mut pos = vec![[0.0f32; 3]; 3];
        let mut nrm = vec![[0.0f32; 3]; 3];
        let mut uv = vec![[0.0f32; 2]; 3];
        let mut col = vec![[0u8; 4]; 3];
        dec.read_exact(bytemuck::cast_slice_mut(&mut pos)).unwrap();
        dec.read_exact(bytemuck::cast_slice_mut(&mut nrm)).unwrap();
        dec.read_exact(bytemuck::cast_slice_mut(&mut uv)).unwrap();
        dec.read_exact(bytemuck::cast_slice_mut(&mut col)).unwrap();
        assert_eq!(col[0], [255, 128, 64, 255]);

        let (r1_pos, _, _, r1_idx) = load_mesh3d_lod0_geometry(&v1_path).unwrap();
        assert_eq!(r1_pos.len(), 3);
        assert_eq!(r1_idx, vec![0, 1, 2]);
        let (r2_pos, r2_nrm, _, r2_idx) = load_mesh3d_lod0_geometry(&v2_path).unwrap();
        assert_eq!(r2_pos.len(), 3);
        assert_eq!(r2_nrm[0], [0.0, 0.0, 1.0]);
        assert_eq!(r2_idx, vec![0, 1, 2]);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn build_mesh3d_lod_prunes_disconnected_leaf_cards() {
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();
        for i in 0..100u32 {
            let x = (i % 10) as f32 * 0.25;
            let y = (i / 10) as f32 * 0.25;
            let b = (pos.len()) as u32;
            pos.extend_from_slice(&[
                [x, y, 0.0],
                [x + 0.1, y, 0.0],
                [x + 0.1, y + 0.1, 0.0],
                [x, y + 0.1, 0.0],
            ]);
            nrm.extend_from_slice(&[[0.0, 0.0, 1.0]; 4]);
            uv.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let asset = build_mesh3d_lod_asset(pos, nrm, uv, &idx, &[1.0, 0.4, 0.15]).unwrap();
        let t0 = asset.lod_indices[0].len() / 3;
        let t1 = asset.lod_indices[1].len() / 3;
        let t2 = asset.lod_indices[2].len() / 3;
        assert_eq!(t0, 200);
        assert!(t1 <= 115 && t1 > 0, "expected LOD1 <= 115 tris, got {t1}");
        assert!(t2 <= 50 && t2 > 0, "expected LOD2 <= 50 tris, got {t2}");
    }

    #[test]
    fn leaf_area_compensation_scales_lod2_without_mutating_lod0_and_compacts_idempotently() {
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uv = Vec::new();
        let mut col = Vec::new();
        let mut idx = Vec::new();
        for i in 0..100u32 {
            let x = (i % 10) as f32 * 0.25;
            let y = (i / 10) as f32 * 0.25;
            let b = pos.len() as u32;
            pos.extend_from_slice(&[
                [x, y, 0.0],
                [x + 0.1, y, 0.0],
                [x + 0.1, y + 0.1, 0.0],
                [x, y + 0.1, 0.0],
            ]);
            nrm.extend_from_slice(&[[0.0, 0.0, 1.0]; 4]);
            uv.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            col.extend_from_slice(&[[128, 200, 64, 255]; 4]);
            idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let orig_pos = pos.clone();
        let asset = build_mesh3d_lod_asset_with_options(
            pos,
            nrm,
            uv,
            Some(col),
            &idx,
            &[1.0, 0.55, 0.28],
            Mesh3dLodBuildOptions {
                leaf_area_compensation: true,
                max_leaf_scale: 1.75,
            },
        )
        .unwrap();

        assert_eq!(asset.lod_indices[0].len() / 3, 200);
        // LOD0 顶点与原始完全一致，且颜色缓冲区保持等长
        assert_eq!(&asset.positions[0..400], &orig_pos[..]);
        assert_eq!(asset.colors.as_ref().unwrap().len(), asset.positions.len());
        assert!(asset.positions.len() > 400, "LOD1/LOD2 应追加缩放后的叶卡顶点");

        // 验证 LOD2 首张保留叶卡边长放大（不超过 1.75x，下界严格大于原边长 0.10）
        let i0 = asset.lod_indices[2][0] as usize;
        let i1 = asset.lod_indices[2][1] as usize;
        let i2 = asset.lod_indices[2][2] as usize;
        let p0 = asset.positions[i0];
        let p1 = asset.positions[i1];
        let p2 = asset.positions[i2];
        let span_x = (p0[0].max(p1[0]).max(p2[0])) - (p0[0].min(p1[0]).min(p2[0]));
        assert!(
            span_x > 0.12 && span_x <= 0.1755,
            "LOD2 leaf width expected in (0.12, 0.175], got {span_x:.4}"
        );

        // 幂等紧缩回 LOD0 后，顶点数回到 400
        let compacted = compact_mesh3d_to_lod0(asset);
        assert_eq!(compacted.positions.len(), 400);
        assert_eq!(compacted.colors.as_ref().unwrap().len(), 400);
        assert_eq!(compacted.lod_indices.len(), 1);
        assert_eq!(compacted.lod_indices[0].len() / 3, 200);
    }
}
