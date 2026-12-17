use alloc::sync::Arc;
use bevy_asset::{
    io::{Reader, Writer},
    saver::{AssetSaver, SavedAsset},
    Asset, AssetLoader, AssetPath, AsyncReadExt, AsyncWriteExt, LoadContext,
};
use bevy_math::{Vec2, Vec3};
use bevy_reflect::TypePath;
use bevy_render::render_resource::ShaderType;
use bevy_tasks::block_on;
use bytemuck::{Pod, Zeroable};
use lz4_flex::frame::{FrameDecoder, FrameEncoder};
use std::io::{Cursor, Read, Write};
use thiserror::Error;

/// Unique identifier for the [`MeshletMesh`] asset format.
const MESHLET_MESH_ASSET_MAGIC: u64 = 1717551717668;

/// The current version of the [`MeshletMesh`] asset format.
pub const MESHLET_MESH_ASSET_VERSION: u64 = 4;

/// A mesh that has been pre-processed into multiple small clusters of triangles called meshlets.
///
/// A [`bevy_mesh::Mesh`] can be converted to a [`MeshletMesh`] using `MeshletMesh::from_mesh` when the `meshlet_processor` cargo feature is enabled.
/// The conversion step is very slow, and is meant to be ran once ahead of time, and not during runtime. This type of mesh is not suitable for
/// dynamically generated geometry.
///
/// There are restrictions on the [`Material`](`crate::Material`) functionality that can be used with this type of mesh.
/// * Materials have no control over the vertex shader or vertex attributes.
/// * Materials must be opaque. Transparent, alpha masked, and transmissive materials are not supported.
/// * Do not use normal maps baked from higher-poly geometry. Use the high-poly geometry directly and skip the normal map.
///   * If additional detail is needed, a smaller tiling normal map not baked from a mesh is ok.
/// * Material shaders must not use builtin functions that automatically calculate derivatives <https://gpuweb.github.io/gpuweb/wgsl/#derivatives>.
///   * Performing manual arithmetic on texture coordinates (UVs) is forbidden. Use the chain-rule version of arithmetic functions instead (TODO: not yet implemented).
/// * Limited control over [`bevy_render::render_resource::RenderPipelineDescriptor`] attributes.
/// * Materials must use the [`Material::meshlet_mesh_fragment_shader`](`crate::Material::meshlet_mesh_fragment_shader`) method (and similar variants for prepass/deferred shaders)
///   which requires certain shader patterns that differ from the regular material shaders.
///
/// See also [`MeshletMesh3d`](`super::MeshletMesh3d`) and [`MeshletPlugin`](`super::MeshletPlugin`).
#[derive(Asset, TypePath, Clone)]
pub struct MeshletMesh {
    /// Quantized and bitstream-packed vertex positions for meshlet vertices.
    pub(crate) vertex_positions: Arc<[u32]>,
    /// Octahedral-encoded 2x12-bit normals + 8-bit static vertex AO packed into `u32` for meshlet vertices.
    pub(crate) vertex_normals: Arc<[u32]>,
    /// Uncompressed vertex texture coordinates for meshlet vertices.
    pub(crate) vertex_uvs: Arc<[Vec2]>,
    /// Triangle indices for meshlets.
    pub(crate) indices: Arc<[u8]>,
    /// The BVH8 used for culling and LOD selection of the meshlets. The root is at index 0.
    pub(crate) bvh: Arc<[BvhNode]>,
    /// The list of meshlets making up this mesh.
    pub(crate) meshlets: Arc<[Meshlet]>,
    /// Spherical bounding volumes.
    pub(crate) meshlet_cull_data: Arc<[MeshletCullData]>,
    /// The tight AABB of the meshlet mesh, used for frustum and occlusion culling at the instance
    /// level.
    pub(crate) aabb: MeshletAabb,
    /// The depth of the culling BVH, used to determine the number of dispatches at runtime.
    pub(crate) bvh_depth: u32,
}

impl MeshletMesh {
    /// Returns the total number of meshlet clusters (across all LOD levels) in this asset.
    pub fn meshlet_count(&self) -> usize {
        self.meshlets.len()
    }

    /// Returns the total number of triangles stored across all LOD levels in this asset.
    pub fn total_triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Synchronously deserializes a `.meshlet_mesh` binary stream from any `std::io::Read`.
    pub fn load_from_reader<R: Read>(reader: &mut R) -> Result<Self, MeshletMeshSaveOrLoadError> {
        let magic = read_u64(reader)?;
        if magic != MESHLET_MESH_ASSET_MAGIC {
            return Err(MeshletMeshSaveOrLoadError::WrongFileType);
        }

        let version = read_u64(reader)?;
        if version != 3 && version != MESHLET_MESH_ASSET_VERSION {
            return Err(MeshletMeshSaveOrLoadError::WrongVersion { found: version });
        }

        let mut aabb_bytes = [0u8; size_of::<MeshletAabb>()];
        reader.read_exact(&mut aabb_bytes)?;
        let aabb = bytemuck::cast(aabb_bytes);
        let mut depth_bytes = [0u8; size_of::<u32>()];
        reader.read_exact(&mut depth_bytes)?;
        let bvh_depth = u32::from_le_bytes(depth_bytes);

        let dec = &mut FrameDecoder::new(reader);
        let vertex_positions = read_slice(dec)?;
        let mut vertex_normals: Arc<[u32]> = read_slice(dec)?;
        if version == 3 {
            let upgraded: Vec<u32> = vertex_normals
                .iter()
                .map(|&packed| unpack_v3_normal_to_v4(packed))
                .collect();
            vertex_normals = upgraded.into();
        }
        let vertex_uvs = read_slice(dec)?;
        let indices = read_slice(dec)?;
        let bvh = read_slice(dec)?;
        let meshlets = read_slice(dec)?;
        let meshlet_cull_data = read_slice(dec)?;

        Ok(MeshletMesh {
            vertex_positions,
            vertex_normals,
            vertex_uvs,
            indices,
            bvh,
            meshlets,
            meshlet_cull_data,
            aabb,
            bvh_depth,
        })
    }

    /// Synchronously loads a `.meshlet_mesh` from an in-memory byte slice.
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, MeshletMeshSaveOrLoadError> {
        let mut cursor = Cursor::new(bytes);
        Self::load_from_reader(&mut cursor)
    }

    /// Unpacks LOD0 clusters into standalone `(positions, normals, uvs, indices)` arrays for offline HLOD baking.
    pub fn extract_lod0_geometry(&self) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        let has_zero_error = self
            .meshlet_cull_data
            .iter()
            .any(|c| c.aabb.error <= 0.0);

        for (mi, m) in self.meshlets.iter().enumerate() {
            if has_zero_error
                && self
                    .meshlet_cull_data
                    .get(mi)
                    .is_some_and(|c| c.aabb.error > 0.0)
            {
                continue;
            }
            let vert_count = m.vertex_count_minus_one as usize + 1;
            let tri_count = m.triangle_count as usize;
            let base_vertex = positions.len() as u32;
            let q = (1u64 << m.vertex_position_quantization_factor.min(24)) as f32 * 100.0;
            let mut bit_cursor = m.start_vertex_position_bit as usize;
            let attr_start = m.start_vertex_attribute_id as usize;

            for lv in 0..vert_count {
                let dx = read_packed_bits(
                    &self.vertex_positions,
                    &mut bit_cursor,
                    m.bits_per_vertex_position_channel_x,
                );
                let dy = read_packed_bits(
                    &self.vertex_positions,
                    &mut bit_cursor,
                    m.bits_per_vertex_position_channel_y,
                );
                let dz = read_packed_bits(
                    &self.vertex_positions,
                    &mut bit_cursor,
                    m.bits_per_vertex_position_channel_z,
                );
                positions.push([
                    (m.min_vertex_position_channel_x + dx as f32) / q,
                    (m.min_vertex_position_channel_y + dy as f32) / q,
                    (m.min_vertex_position_channel_z + dz as f32) / q,
                ]);

                let attr_idx = attr_start + lv;
                let packed_n = self.vertex_normals.get(attr_idx).copied().unwrap_or(0);
                normals.push(unpack_v4_normal(packed_n));
                let uv = self
                    .vertex_uvs
                    .get(attr_idx)
                    .copied()
                    .unwrap_or(Vec2::ZERO);
                uvs.push([uv.x, uv.y]);
            }

            let idx_start = m.start_index_id as usize;
            let idx_end = (idx_start + tri_count * 3).min(self.indices.len());
            for tri in self.indices[idx_start..idx_end].chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 < vert_count && i1 < vert_count && i2 < vert_count {
                    indices.push(base_vertex + i0 as u32);
                    indices.push(base_vertex + i1 as u32);
                    indices.push(base_vertex + i2 as u32);
                }
            }
        }

        (positions, normals, uvs, indices)
    }
}

/// A single BVH8 node in the BVH used for culling and LOD selection of a [`MeshletMesh`].
#[derive(Copy, Clone, Default, Pod, Zeroable)]
#[repr(C)]
pub struct BvhNode {
    /// The tight AABBs of this node's children, used for frustum and occlusion during BVH
    /// traversal.
    pub aabbs: [MeshletAabbErrorOffset; 8],
    /// The LOD bounding spheres of this node's children, used for LOD selection during BVH
    /// traversal.
    pub lod_bounds: [MeshletBoundingSphere; 8],
    /// If `u8::MAX`, it indicates that the child of each children is a BVH node, otherwise it is the number of meshlets in the group.
    pub child_counts: [u8; 8],
    pub _padding: [u32; 2],
}

/// A single meshlet within a [`MeshletMesh`].
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct Meshlet {
    /// The bit offset within the parent mesh's [`MeshletMesh::vertex_positions`] buffer where the vertex positions for this meshlet begin.
    pub start_vertex_position_bit: u32,
    /// The offset within the parent mesh's [`MeshletMesh::vertex_normals`] and [`MeshletMesh::vertex_uvs`] buffers
    /// where non-position vertex attributes for this meshlet begin.
    pub start_vertex_attribute_id: u32,
    /// The offset within the parent mesh's [`MeshletMesh::indices`] buffer where the indices for this meshlet begin.
    pub start_index_id: u32,
    /// The amount of vertices in this meshlet (minus one to fit 256 in a `u8`).
    pub vertex_count_minus_one: u8,
    /// The amount of triangles in this meshlet.
    pub triangle_count: u8,
    /// Unused.
    pub padding: u16,
    /// Number of bits used to store the X channel of vertex positions within this meshlet.
    pub bits_per_vertex_position_channel_x: u8,
    /// Number of bits used to store the Y channel of vertex positions within this meshlet.
    pub bits_per_vertex_position_channel_y: u8,
    /// Number of bits used to store the Z channel of vertex positions within this meshlet.
    pub bits_per_vertex_position_channel_z: u8,
    /// Power of 2 factor used to quantize vertex positions within this meshlet.
    pub vertex_position_quantization_factor: u8,
    /// Minimum quantized X channel value of vertex positions within this meshlet.
    pub min_vertex_position_channel_x: f32,
    /// Minimum quantized Y channel value of vertex positions within this meshlet.
    pub min_vertex_position_channel_y: f32,
    /// Minimum quantized Z channel value of vertex positions within this meshlet.
    pub min_vertex_position_channel_z: f32,
}

/// Bounding spheres used for culling and choosing level of detail for a [`Meshlet`].
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct MeshletCullData {
    /// Tight bounding box, used for frustum and occlusion culling for this meshlet.
    pub aabb: MeshletAabbErrorOffset,
    /// Bounding sphere used for determining if this meshlet's group is at the correct level of detail for a given view.
    pub lod_group_sphere: MeshletBoundingSphere,
}

/// An axis-aligned bounding box used for a [`Meshlet`].
#[derive(Copy, Clone, Default, Pod, Zeroable, ShaderType)]
#[repr(C)]
pub struct MeshletAabb {
    pub center: Vec3,
    pub half_extent: Vec3,
}

// An axis-aligned bounding box used for a [`Meshlet`].
#[derive(Copy, Clone, Default, Pod, Zeroable, ShaderType)]
#[repr(C)]
pub struct MeshletAabbErrorOffset {
    pub center: Vec3,
    pub error: f32,
    pub half_extent: Vec3,
    pub child_offset: u32,
}

/// A spherical bounding volume used for a [`Meshlet`].
#[derive(Copy, Clone, Default, Pod, Zeroable)]
#[repr(C)]
pub struct MeshletBoundingSphere {
    pub center: Vec3,
    pub radius: f32,
}

/// An [`AssetSaver`] for `.meshlet_mesh` [`MeshletMesh`] assets.
#[derive(TypePath)]
pub struct MeshletMeshSaver;

impl AssetSaver for MeshletMeshSaver {
    type Asset = MeshletMesh;
    type Settings = ();
    type OutputLoader = MeshletMeshLoader;
    type Error = MeshletMeshSaveOrLoadError;

    async fn save(
        &self,
        writer: &mut Writer,
        asset: SavedAsset<'_, '_, MeshletMesh>,
        _settings: &(),
        _asset_path: AssetPath<'_>,
    ) -> Result<(), MeshletMeshSaveOrLoadError> {
        // Write asset magic number
        writer
            .write_all(&MESHLET_MESH_ASSET_MAGIC.to_le_bytes())
            .await?;

        // Write asset version
        writer
            .write_all(&MESHLET_MESH_ASSET_VERSION.to_le_bytes())
            .await?;

        writer.write_all(bytemuck::bytes_of(&asset.aabb)).await?;
        writer
            .write_all(bytemuck::bytes_of(&asset.bvh_depth))
            .await?;

        // Compress and write asset data
        let mut writer = FrameEncoder::new(AsyncWriteSyncAdapter(writer));
        write_slice(&asset.vertex_positions, &mut writer)?;
        write_slice(&asset.vertex_normals, &mut writer)?;
        write_slice(&asset.vertex_uvs, &mut writer)?;
        write_slice(&asset.indices, &mut writer)?;
        write_slice(&asset.bvh, &mut writer)?;
        write_slice(&asset.meshlets, &mut writer)?;
        write_slice(&asset.meshlet_cull_data, &mut writer)?;
        writer.finish()?;

        Ok(())
    }
}

/// An [`AssetLoader`] for `.meshlet_mesh` [`MeshletMesh`] assets.
#[derive(TypePath)]
pub struct MeshletMeshLoader;

impl AssetLoader for MeshletMeshLoader {
    type Asset = MeshletMesh;
    type Settings = ();
    type Error = MeshletMeshSaveOrLoadError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        _load_context: &mut LoadContext<'_>,
    ) -> Result<MeshletMesh, MeshletMeshSaveOrLoadError> {
        // Load and check magic number
        let magic = async_read_u64(reader).await?;
        if magic != MESHLET_MESH_ASSET_MAGIC {
            return Err(MeshletMeshSaveOrLoadError::WrongFileType);
        }

        // Load and check asset version (accept v3 legacy 2x16snorm normals and v4 2x12+8bit AO)
        let version = async_read_u64(reader).await?;
        if version != 3 && version != MESHLET_MESH_ASSET_VERSION {
            return Err(MeshletMeshSaveOrLoadError::WrongVersion { found: version });
        }

        let mut bytes = [0u8; size_of::<MeshletAabb>()];
        reader.read_exact(&mut bytes).await?;
        let aabb = bytemuck::cast(bytes);
        let mut bytes = [0u8; size_of::<u32>()];
        reader.read_exact(&mut bytes).await?;
        let bvh_depth = u32::from_le_bytes(bytes);

        // Load and decompress asset data
        let reader = &mut FrameDecoder::new(AsyncReadSyncAdapter(reader));
        let vertex_positions = read_slice(reader)?;
        let mut vertex_normals: Arc<[u32]> = read_slice(reader)?;
        if version == 3 {
            let upgraded: Vec<u32> = vertex_normals
                .iter()
                .map(|&packed| unpack_v3_normal_to_v4(packed))
                .collect();
            vertex_normals = upgraded.into();
        }
        let vertex_uvs = read_slice(reader)?;
        let indices = read_slice(reader)?;
        let bvh = read_slice(reader)?;
        let meshlets = read_slice(reader)?;
        let meshlet_cull_data = read_slice(reader)?;

        Ok(MeshletMesh {
            vertex_positions,
            vertex_normals,
            vertex_uvs,
            indices,
            bvh,
            meshlets,
            meshlet_cull_data,
            aabb,
            bvh_depth,
        })
    }

    fn extensions(&self) -> &[&str] {
        &["meshlet_mesh"]
    }
}

#[derive(Error, Debug)]
pub enum MeshletMeshSaveOrLoadError {
    #[error("file was not a MeshletMesh asset")]
    WrongFileType,
    #[error("expected asset version {MESHLET_MESH_ASSET_VERSION} but found version {found}")]
    WrongVersion { found: u64 },
    #[error("failed to compress or decompress asset data")]
    CompressionOrDecompression(#[from] lz4_flex::frame::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

async fn async_read_u64(reader: &mut dyn Reader) -> Result<u64, std::io::Error> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes).await?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_u64(reader: &mut dyn Read) -> Result<u64, std::io::Error> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn write_slice<T: Pod>(
    field: &[T],
    writer: &mut dyn Write,
) -> Result<(), MeshletMeshSaveOrLoadError> {
    writer.write_all(&(field.len() as u64).to_le_bytes())?;
    writer.write_all(bytemuck::cast_slice(field))?;
    Ok(())
}

fn read_slice<T: Pod>(reader: &mut dyn Read) -> Result<Arc<[T]>, std::io::Error> {
    let len = read_u64(reader)? as usize;

    let mut data: Arc<[T]> = core::iter::repeat_with(T::zeroed).take(len).collect();
    let slice = Arc::get_mut(&mut data).unwrap();
    reader.read_exact(bytemuck::cast_slice_mut(slice))?;

    Ok(data)
}

/// Converts legacy v3 `2x16snorm` octahedral normal into v4 `2x12 + 8-bit AO (1.0)` layout.
fn unpack_v3_normal_to_v4(packed: u32) -> u32 {
    let ix = (packed & 0xFFFF) as i16;
    let iy = ((packed >> 16) & 0xFFFF) as i16;
    let fx = (ix as f32 / 32767.0).clamp(-1.0, 1.0);
    let fy = (iy as f32 / 32767.0).clamp(-1.0, 1.0);
    let qx = ((fx * 2047.0).round() as i32 + 2047).clamp(0, 4094) as u32;
    let qy = ((fy * 2047.0).round() as i32 + 2047).clamp(0, 4094) as u32;
    qx | (qy << 12) | (255u32 << 24)
}

#[inline]
fn read_packed_bits(words: &[u32], bit_cursor: &mut usize, bit_count: u8) -> u32 {
    let n = bit_count as usize;
    if n == 0 {
        return 0;
    }
    let word_idx = *bit_cursor / 32;
    let bit_off = *bit_cursor % 32;
    *bit_cursor += n;
    let lo = words.get(word_idx).copied().unwrap_or(0) >> bit_off;
    let combined = if bit_off + n > 32 {
        let hi = words.get(word_idx + 1).copied().unwrap_or(0);
        lo | (hi << (32 - bit_off))
    } else {
        lo
    };
    let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
    combined & mask
}

#[inline]
fn unpack_v4_normal(packed: u32) -> [f32; 3] {
    let qx = (packed & 0xFFF) as f32;
    let qy = ((packed >> 12) & 0xFFF) as f32;
    let oct = Vec2::new(
        ((qx - 2047.0) / 2047.0).clamp(-1.0, 1.0),
        ((qy - 2047.0) / 2047.0).clamp(-1.0, 1.0),
    );
    let mut n = Vec3::new(oct.x, oct.y, 1.0 - oct.x.abs() - oct.y.abs());
    if n.z < 0.0 {
        let ox = (1.0 - n.y.abs()) * if n.x >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - n.x.abs()) * if n.y >= 0.0 { 1.0 } else { -1.0 };
        n.x = ox;
        n.y = oy;
    }
    n.normalize_or(Vec3::Y).to_array()
}

// TODO: Use async for everything and get rid of this adapter
struct AsyncWriteSyncAdapter<'a>(&'a mut Writer);

impl Write for AsyncWriteSyncAdapter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        block_on(self.0.write(buf))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        block_on(self.0.flush())
    }
}

// TODO: Use async for everything and get rid of this adapter
struct AsyncReadSyncAdapter<'a>(&'a mut dyn Reader);

impl Read for AsyncReadSyncAdapter<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        block_on(self.0.read(buf))
    }
}

#[cfg(all(test, feature = "meshlet_processor"))]
mod tests {
    use super::*;
    use bevy_asset::RenderAssetUsages;
    use bevy_mesh::{Indices, Mesh, PrimitiveTopology};
    use bevy_tasks::{AsyncComputeTaskPool, TaskPool};

    #[test]
    fn extract_lod0_geometry_roundtrip_and_sync_load() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);

        // Build a simple 12-triangle box [-1..1] x [-2..2] x [-3..3]
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        let faces = [
            // +Z, -Z, +X, -X, +Y, -Y
            ([0.0, 0.0, 1.0], [[-1.0, -2.0, 3.0], [1.0, -2.0, 3.0], [1.0, 2.0, 3.0], [-1.0, 2.0, 3.0]]),
            ([0.0, 0.0, -1.0], [[1.0, -2.0, -3.0], [-1.0, -2.0, -3.0], [-1.0, 2.0, -3.0], [1.0, 2.0, -3.0]]),
            ([1.0, 0.0, 0.0], [[1.0, -2.0, 3.0], [1.0, -2.0, -3.0], [1.0, 2.0, -3.0], [1.0, 2.0, 3.0]]),
            ([-1.0, 0.0, 0.0], [[-1.0, -2.0, -3.0], [-1.0, -2.0, 3.0], [-1.0, 2.0, 3.0], [-1.0, 2.0, -3.0]]),
            ([0.0, 1.0, 0.0], [[-1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, -3.0], [-1.0, 2.0, -3.0]]),
            ([0.0, -1.0, 0.0], [[-1.0, -2.0, -3.0], [1.0, -2.0, -3.0], [1.0, -2.0, 3.0], [-1.0, -2.0, 3.0]]),
        ];
        for (n, corners) in faces {
            let base = positions.len() as u32;
            positions.extend_from_slice(&corners);
            normals.extend_from_slice(&[n, n, n, n]);
            uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
        mesh.insert_indices(Indices::U32(indices));

        let built = MeshletMesh::from_mesh(&mesh, 4).unwrap();

        let mut raw = Vec::new();
        raw.extend_from_slice(&MESHLET_MESH_ASSET_MAGIC.to_le_bytes());
        raw.extend_from_slice(&MESHLET_MESH_ASSET_VERSION.to_le_bytes());
        raw.extend_from_slice(bytemuck::bytes_of(&built.aabb));
        raw.extend_from_slice(bytemuck::bytes_of(&built.bvh_depth));
        let mut enc = FrameEncoder::new(&mut raw);
        write_slice(&built.vertex_positions, &mut enc).unwrap();
        write_slice(&built.vertex_normals, &mut enc).unwrap();
        write_slice(&built.vertex_uvs, &mut enc).unwrap();
        write_slice(&built.indices, &mut enc).unwrap();
        write_slice(&built.bvh, &mut enc).unwrap();
        write_slice(&built.meshlets, &mut enc).unwrap();
        write_slice(&built.meshlet_cull_data, &mut enc).unwrap();
        enc.finish().unwrap();

        let loaded = MeshletMesh::load_from_bytes(&raw).unwrap();
        let (pos, nrm, uvs, idx) = loaded.extract_lod0_geometry();
        assert_eq!(idx.len(), 12 * 3, "Box has 12 triangles");
        assert_eq!(pos.len(), nrm.len());
        assert_eq!(pos.len(), uvs.len());

        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for p in &pos {
            let v = Vec3::from_array(*p);
            min_p = min_p.min(v);
            max_p = max_p.max(v);
        }
        assert!((min_p - Vec3::new(-1.0, -2.0, -3.0)).abs().max_element() < 0.002);
        assert!((max_p - Vec3::new(1.0, 2.0, 3.0)).abs().max_element() < 0.002);

        for n in &nrm {
            let v = Vec3::from_array(*n);
            assert!((v.length() - 1.0).abs() < 0.02);
        }
    }
}
