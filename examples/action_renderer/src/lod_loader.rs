//! `.mesh3d_lod` 二进制多级 LOD 资产加载器
//!
//! 对应 `tools/makemeshlet/src/lod_mesh.rs` 导出的资产格式：
//! 1. Magic: `b"BM3DLOD1"` (8 字节)
//! 2. Version: `u32` (`1` 为 20 字节头，`2` 为 24 字节头含 `flags: u32`)
//! 3. VertexCount: `u32` (N)
//! 4. LodCount: `u32` (L)
//! 4.5. Flags (仅 Version 2, `u32`): `bit 0 = HAS_VERTEX_COLORS (sRGB RGBA8)`, `bit 2 = SKIP_TANGENTS`
//! 5. LZ4 Frame 压缩流：依次存放 positions / normals / uvs / [colors] 以及各级 LOD 索引。
//!
//! 加载时通过 `load_context.add_labeled_asset("lod_0", ...)` 将每级 LOD 注册为独立的 Bevy `Mesh`，
//! 供 `StreamingPlugin` 配合 `VisibilityRange` 或 `HlodCluster` 自动挂载与切换。

use std::io::Read;

use bevy::{
    asset::{io::Reader, AssetLoader, LoadContext, RenderAssetUsages},
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use lz4_flex::frame::FrameDecoder;
use thiserror::Error;

const MESH3D_LOD_MAGIC: &[u8; 8] = b"BM3DLOD1";
const MESH3D_LOD_VERSION_V1: u32 = 1;
const MESH3D_LOD_VERSION_V2: u32 = 2;
const MESH3D_LOD_FLAG_VERTEX_COLORS: u32 = 1 << 0;
const MESH3D_LOD_FLAG_SKIP_TANGENTS: u32 = 1 << 2;

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// 一份包含多个简化级别（LOD0, LOD1, ...）的 Mesh 句柄集合资产
#[derive(Asset, TypePath, Debug, Clone)]
pub struct Mesh3dLodAsset {
    pub lod_meshes: Vec<Handle<Mesh>>,
    /// 各级 LOD 的三角形数量（在加载期缓存，避免 RenderWorld 提取后无法访问 Mesh CPU 缓冲区）
    pub lod_tri_counts: Vec<usize>,
    /// 局部网格在加载期自动居中扣减的包围盒中心偏移（用于在实例化 Transform 中补偿回原世界位置）
    pub pivot_offset: Vec3,
}

#[derive(Default, TypePath)]
pub struct Mesh3dLodLoader;

#[derive(Debug, Error)]
pub enum Mesh3dLodLoaderError {
    #[error("读取 .mesh3d_lod 文件失败: {0}")]
    Io(#[from] std::io::Error),
    #[error("无效的 .mesh3d_lod 魔数（非 BM3DLOD1 格式）")]
    InvalidMagic,
    #[error("不支持的 .mesh3d_lod 版本: {0}")]
    UnsupportedVersion(u32),
    #[error("二进制数据损坏或长度不足")]
    CorruptedData,
}

struct ParsedMesh3dLodLevel {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Option<Vec<[f32; 4]>>,
    indices: Vec<u32>,
    tri_count: usize,
}

fn decode_mesh3d_lod_bytes(
    bytes: &[u8],
) -> Result<(Vec<ParsedMesh3dLodLevel>, Vec3, bool), Mesh3dLodLoaderError> {
    if bytes.len() < 20 {
        return Err(Mesh3dLodLoaderError::CorruptedData);
    }
    if &bytes[0..8] != MESH3D_LOD_MAGIC {
        return Err(Mesh3dLodLoaderError::InvalidMagic);
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let (flags, data_offset) = match version {
        MESH3D_LOD_VERSION_V1 => (0u32, 20usize),
        MESH3D_LOD_VERSION_V2 => {
            if bytes.len() < 24 {
                return Err(Mesh3dLodLoaderError::CorruptedData);
            }
            (
                u32::from_le_bytes(bytes[20..24].try_into().unwrap()),
                24usize,
            )
        }
        other => return Err(Mesh3dLodLoaderError::UnsupportedVersion(other)),
    };
    let vertex_count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let lod_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let has_colors = (flags & MESH3D_LOD_FLAG_VERTEX_COLORS) != 0;
    let skip_tangents = (flags & MESH3D_LOD_FLAG_SKIP_TANGENTS) != 0;

    let mut decoder = FrameDecoder::new(&bytes[data_offset..]);
    let mut positions = vec![[0.0f32; 3]; vertex_count];
    let mut normals = vec![[0.0f32; 3]; vertex_count];
    let mut uvs = vec![[0.0f32; 2]; vertex_count];

    decoder.read_exact(bytemuck::cast_slice_mut(&mut positions))?;
    decoder.read_exact(bytemuck::cast_slice_mut(&mut normals))?;
    decoder.read_exact(bytemuck::cast_slice_mut(&mut uvs))?;

    let raw_colors = if has_colors {
        let mut cols = vec![[255u8; 4]; vertex_count];
        decoder.read_exact(bytemuck::cast_slice_mut(&mut cols))?;
        Some(cols)
    } else {
        None
    };

    // 将顶点坐标居中至局部 AABB 中心，避免 Blender 偏置原点触发 Bevy VisibilityRange Dither 距离撕裂
    let pivot_offset = if positions.is_empty() {
        Vec3::ZERO
    } else {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for p in &positions {
            let v = Vec3::from_array(*p);
            min = min.min(v);
            max = max.max(v);
        }
        let center = (min + max) * 0.5;
        if center.length_squared() > 1e-6 {
            for p in &mut positions {
                p[0] -= center.x;
                p[1] -= center.y;
                p[2] -= center.z;
            }
        }
        center
    };

    let mut levels = Vec::with_capacity(lod_count);
    let mut remap = vec![u32::MAX; vertex_count];
    for _lod_idx in 0..lod_count {
        let mut count_buf = [0u8; 4];
        decoder.read_exact(&mut count_buf)?;
        let index_count = u32::from_le_bytes(count_buf) as usize;
        let mut raw_indices = vec![0u32; index_count];
        decoder.read_exact(bytemuck::cast_slice_mut(&mut raw_indices))?;

        remap.fill(u32::MAX);
        let mut lod_positions = Vec::new();
        let mut lod_normals = Vec::new();
        let mut lod_uvs = Vec::new();
        let mut lod_colors = raw_colors.as_ref().map(|_| Vec::new());
        let mut lod_indices = Vec::with_capacity(raw_indices.len());
        for tri in raw_indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count {
                continue;
            }
            for &vi in &[i0, i1, i2] {
                let new_idx = if remap[vi] != u32::MAX {
                    remap[vi]
                } else {
                    let assigned = lod_positions.len() as u32;
                    remap[vi] = assigned;
                    lod_positions.push(positions[vi]);
                    lod_normals.push(normals[vi]);
                    lod_uvs.push(uvs[vi]);
                    if let (Some(src), Some(dst)) = (&raw_colors, &mut lod_colors) {
                        let c = src[vi];
                        dst.push([
                            srgb_u8_to_linear(c[0]),
                            srgb_u8_to_linear(c[1]),
                            srgb_u8_to_linear(c[2]),
                            c[3] as f32 / 255.0,
                        ]);
                    }
                    assigned
                };
                lod_indices.push(new_idx);
            }
        }
        let tri_count = lod_indices.len() / 3;
        levels.push(ParsedMesh3dLodLevel {
            positions: lod_positions,
            normals: lod_normals,
            uvs: lod_uvs,
            colors: lod_colors,
            indices: lod_indices,
            tri_count,
        });
    }

    Ok((levels, pivot_offset, skip_tangents))
}

impl AssetLoader for Mesh3dLodLoader {
    type Asset = Mesh3dLodAsset;
    type Settings = ();
    type Error = Mesh3dLodLoaderError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        load_context: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;

        let (levels, pivot_offset, skip_tangents) = decode_mesh3d_lod_bytes(&bytes)?;
        let mut lod_meshes = Vec::with_capacity(levels.len());
        let mut lod_tri_counts = Vec::with_capacity(levels.len());

        for (lod_idx, lvl) in levels.into_iter().enumerate() {
            lod_tri_counts.push(lvl.tri_count);

            let use_u16_indices = lvl.positions.len() <= u16::MAX as usize;
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::RENDER_WORLD,
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, lvl.positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, lvl.normals);
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, lvl.uvs);
            if let Some(cols) = lvl.colors {
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, cols);
            }
            if use_u16_indices {
                let u16_indices: Vec<u16> = lvl.indices.into_iter().map(|i| i as u16).collect();
                mesh.insert_indices(Indices::U16(u16_indices));
            } else {
                mesh.insert_indices(Indices::U32(lvl.indices));
            }
            // 仅近景非 HLOD LOD0 生成切线以支持法线贴图；远级 LOD 或 HLOD 省略 16B/顶点 Tangent 开销
            if lod_idx == 0 && !skip_tangents {
                let _ = mesh.generate_tangents();
            }

            let label = format!("lod_{lod_idx}");
            let handle = load_context.add_labeled_asset(label, mesh);
            lod_meshes.push(handle);
        }

        Ok(Mesh3dLodAsset {
            lod_meshes,
            lod_tri_counts,
            pivot_offset,
        })
    }

    fn extensions(&self) -> &[&str] {
        &["mesh3d_lod"]
    }
}

pub struct Mesh3dLodPlugin;

impl Plugin for Mesh3dLodPlugin {
    fn build(&self, app: &mut App) {
        app.init_asset::<Mesh3dLodAsset>()
            .init_asset_loader::<Mesh3dLodLoader>();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lz4_flex::frame::FrameEncoder;
    use std::io::Write;

    #[test]
    fn decode_mesh3d_lod_v2_parses_colors_and_pivot_offset() {
        let positions = [[10.0f32, 0.0, 0.0], [12.0, 0.0, 0.0], [10.0, 2.0, 0.0]];
        let normals = [[0.0f32, 0.0, 1.0]; 3];
        let uvs = [[0.0f32, 0.0]; 3];
        let colors = [[128u8, 64, 32, 255]; 3];
        let indices = [0u32, 1, 2];

        let mut bytes = Vec::new();
        bytes.extend_from_slice(MESH3D_LOD_MAGIC);
        bytes.extend_from_slice(&MESH3D_LOD_VERSION_V2.to_le_bytes());
        bytes.extend_from_slice(&(positions.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(
            &(MESH3D_LOD_FLAG_VERTEX_COLORS | MESH3D_LOD_FLAG_SKIP_TANGENTS).to_le_bytes(),
        );

        let mut enc = FrameEncoder::new(Vec::new());
        enc.write_all(bytemuck::cast_slice(&positions)).unwrap();
        enc.write_all(bytemuck::cast_slice(&normals)).unwrap();
        enc.write_all(bytemuck::cast_slice(&uvs)).unwrap();
        enc.write_all(bytemuck::cast_slice(&colors)).unwrap();
        enc.write_all(&(indices.len() as u32).to_le_bytes()).unwrap();
        enc.write_all(bytemuck::cast_slice(&indices)).unwrap();
        bytes.extend_from_slice(&enc.finish().unwrap());

        let (levels, pivot, skip_tan) = decode_mesh3d_lod_bytes(&bytes).unwrap();
        assert!(skip_tan);
        assert!((pivot - Vec3::new(11.0, 1.0, 0.0)).length() < 1e-4);
        assert_eq!(levels.len(), 1);
        assert_eq!(levels[0].tri_count, 1);
        let cols = levels[0].colors.as_ref().unwrap();
        assert_eq!(cols.len(), 3);
        assert!((cols[0][0] - srgb_u8_to_linear(128)).abs() < 1e-5);
        assert!((cols[0][3] - 1.0).abs() < 1e-5);
    }
}
