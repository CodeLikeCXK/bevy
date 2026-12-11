//! `.mesh3d_lod` 二进制多级 LOD 资产加载器
//!
//! 对应 `tools/makemeshlet/src/lod_mesh.rs` 导出的资产格式：
//! 1. Magic: `b"BM3DLOD1"` (8 字节)
//! 2. Version: `u32` (1)
//! 3. VertexCount: `u32` (N)
//! 4. LodCount: `u32` (L)
//! 5. LZ4 Frame 压缩流：依次存放 positions / normals / uvs 以及各级 LOD 索引。
//!
//! 加载时通过 `load_context.add_labeled_asset("lod_0", ...)` 将每级 LOD 注册为独立的 Bevy `Mesh`，
//! 供 `StreamingPlugin` 配合 `VisibilityRange` 自动挂载与距离切换。

use std::io::Read;

use bevy::{
    asset::{io::Reader, AssetLoader, LoadContext, RenderAssetUsages},
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use lz4_flex::frame::FrameDecoder;
use thiserror::Error;

const MESH3D_LOD_MAGIC: &[u8; 8] = b"BM3DLOD1";
const MESH3D_LOD_VERSION: u32 = 1;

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

        // 1. 解析固定头部（20 字节）
        if bytes.len() < 20 {
            return Err(Mesh3dLodLoaderError::CorruptedData);
        }
        if &bytes[0..8] != MESH3D_LOD_MAGIC {
            return Err(Mesh3dLodLoaderError::InvalidMagic);
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != MESH3D_LOD_VERSION {
            return Err(Mesh3dLodLoaderError::UnsupportedVersion(version));
        }
        let vertex_count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let lod_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;

        // 2. LZ4 解压共享顶点数据与各级 LOD 索引
        let mut decoder = FrameDecoder::new(&bytes[20..]);
        let mut positions = vec![[0.0f32; 3]; vertex_count];
        let mut normals = vec![[0.0f32; 3]; vertex_count];
        let mut uvs = vec![[0.0f32; 2]; vertex_count];

        decoder.read_exact(bytemuck::cast_slice_mut(&mut positions))?;
        decoder.read_exact(bytemuck::cast_slice_mut(&mut normals))?;
        decoder.read_exact(bytemuck::cast_slice_mut(&mut uvs))?;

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

        let mut lod_meshes = Vec::with_capacity(lod_count);
        let mut lod_tri_counts = Vec::with_capacity(lod_count);
        let mut remap = vec![u32::MAX; vertex_count];
        for lod_idx in 0..lod_count {
            let mut count_buf = [0u8; 4];
            decoder.read_exact(&mut count_buf)?;
            let index_count = u32::from_le_bytes(count_buf) as usize;
            let mut raw_indices = vec![0u32; index_count];
            decoder.read_exact(bytemuck::cast_slice_mut(&mut raw_indices))?;

            remap.fill(u32::MAX);
            let mut lod_positions = Vec::new();
            let mut lod_normals = Vec::new();
            let mut lod_uvs = Vec::new();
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
                        assigned
                    };
                    lod_indices.push(new_idx);
                }
            }
            lod_tri_counts.push(lod_indices.len() / 3);

            let use_u16_indices = lod_positions.len() <= u16::MAX as usize;
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::RENDER_WORLD,
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, lod_positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, lod_normals);
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, lod_uvs);
            if use_u16_indices {
                let u16_indices: Vec<u16> = lod_indices.into_iter().map(|i| i as u16).collect();
                mesh.insert_indices(Indices::U16(u16_indices));
            } else {
                mesh.insert_indices(Indices::U32(lod_indices));
            }
            // 仅近景 LOD0 生成切线以支持法线贴图；远级 LOD1/LOD2 植被省略 16B/顶点 Tangent 显存开销
            if lod_idx == 0 {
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
