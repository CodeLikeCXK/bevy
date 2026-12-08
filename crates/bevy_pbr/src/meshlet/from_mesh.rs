use crate::meshlet::asset::{MeshletAabb, MeshletAabbErrorOffset, MeshletCullData};

use super::asset::{BvhNode, Meshlet, MeshletBoundingSphere, MeshletMesh};
use alloc::borrow::Cow;
use bevy_math::{ops::log2, IVec3, Isometry3d, Vec2, Vec3, Vec3A, Vec3Swizzles};
use bevy_mesh::{Indices, Mesh, MeshVertexAttribute};
use bevy_platform::collections::HashMap;
use bevy_render::render_resource::PrimitiveTopology;
use bevy_shape::{Aabb3d, BoundingSphere, BoundingVolume};
use bevy_tasks::{AsyncComputeTaskPool, ParallelSlice};
use bitvec::{order::Lsb0, vec::BitVec, view::BitView};
use core::ops::Range;
use itertools::Itertools;
use meshopt::{
    build_meshlets, ffi::meshopt_Meshlet, generate_position_remap, simplify_scale,
    simplify_sloppy_with_locks, simplify_with_attributes_and_locks, Meshlets, SimplifyOptions,
    VertexDataAdapter,
};
use metis::{option::Opt, Graph};
use smallvec::SmallVec;
use thiserror::Error;
use tracing::debug_span;

// Aim to have 8 meshlets per group
const TARGET_MESHLETS_PER_GROUP: usize = 8;
// Reject groups that keep over 60% of their original triangles. We'd much rather render a few
// extra triangles than create too many meshlets, increasing cull overhead.
const SIMPLIFICATION_FAILURE_PERCENTAGE: f32 = 0.60;
// Foliage / disconnected-leaf simplification allows slightly looser per-step retention before
// falling back to sloppy spatial collapse.
const FOLIAGE_SIMPLIFICATION_FAILURE_PERCENTAGE: f32 = 0.75;

/// Options controlling how [`MeshletMesh`] clusters and LODs are built.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MeshletMeshBuildOptions {
    /// Enable foliage / disconnected-island aware clustering and simplification fallback.
    pub foliage_mode: bool,
}

/// Default vertex position quantization factor for use with [`MeshletMesh::from_mesh`].
///
/// Snaps vertices to the nearest 1/16th of a centimeter (1/2^4).
pub const MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR: u8 = 4;

const CENTIMETERS_PER_METER: f32 = 100.0;

impl MeshletMesh {
    /// Process a [`Mesh`] to generate a [`MeshletMesh`].
    ///
    /// This process is very slow, and should be done ahead of time, and not at runtime.
    ///
    /// # Requirements
    ///
    /// This function requires the `meshlet_processor` cargo feature.
    ///
    /// The input mesh must:
    /// 1. Use [`PrimitiveTopology::TriangleList`]
    /// 2. Use indices
    /// 3. Have the exact following set of vertex attributes: `{POSITION, NORMAL, UV_0}` (tangents can be used in material shaders, but are calculated at runtime and are not stored in the mesh)
    ///
    /// # Vertex precision
    ///
    /// `vertex_position_quantization_factor` is the amount of precision to use when quantizing vertex positions.
    ///
    /// Vertices are snapped to the nearest (1/2^x)th of a centimeter, where x = `vertex_position_quantization_factor`.
    /// E.g. if x = 4, then vertices are snapped to the nearest 1/2^4 = 1/16th of a centimeter.
    ///
    /// Use [`MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR`] as a default, adjusting lower to save memory and disk space, and higher to prevent artifacts if needed.
    ///
    /// To ensure that two different meshes do not have cracks between them when placed directly next to each other:
    ///   * Use the same quantization factor when converting each mesh to a meshlet mesh
    ///   * Ensure that their [`bevy_transform::components::Transform::translation`]s are a multiple of 1/2^x centimeters (note that translations are in meters)
    ///   * Ensure that their [`bevy_transform::components::Transform::scale`]s are the same
    ///   * Ensure that their [`bevy_transform::components::Transform::rotation`]s are a multiple of 90 degrees
    pub fn from_mesh(
        mesh: &Mesh,
        vertex_position_quantization_factor: u8,
    ) -> Result<Self, MeshToMeshletMeshConversionError> {
        Self::from_mesh_with_ao(mesh, vertex_position_quantization_factor, None)
    }

    /// Process a [`Mesh`] along with optional per-vertex static ambient occlusion (`0.0..=1.0`)
    /// to generate a [`MeshletMesh`].
    pub fn from_mesh_with_ao(
        mesh: &Mesh,
        vertex_position_quantization_factor: u8,
        vertex_ao: Option<&[f32]>,
    ) -> Result<Self, MeshToMeshletMeshConversionError> {
        Self::from_mesh_with_options(
            mesh,
            vertex_position_quantization_factor,
            vertex_ao,
            MeshletMeshBuildOptions::default(),
        )
    }

    /// Process a [`Mesh`] along with optional per-vertex static ambient occlusion (`0.0..=1.0`)
    /// and custom [`MeshletMeshBuildOptions`] to generate a [`MeshletMesh`].
    pub fn from_mesh_with_options(
        mesh: &Mesh,
        vertex_position_quantization_factor: u8,
        vertex_ao: Option<&[f32]>,
        options: MeshletMeshBuildOptions,
    ) -> Result<Self, MeshToMeshletMeshConversionError> {
        let s = debug_span!("build meshlet mesh");
        let _e = s.enter();

        // Validate mesh format
        let indices = validate_input_mesh(mesh)?;
        if let Some(ao) = vertex_ao
            && ao.len() != mesh.count_vertices()
        {
            return Err(MeshToMeshletMeshConversionError::InvalidVertexAoLength {
                expected: mesh.count_vertices(),
                actual: ao.len(),
            });
        }

        // Get meshlet vertices
        let vertex_buffer = mesh.create_packed_vertex_buffer_data();
        let vertex_stride = mesh.get_vertex_size() as usize;
        let vertices = VertexDataAdapter::new(&vertex_buffer, vertex_stride, 0).unwrap();
        let vertex_attributes: &[f32] = if vertex_buffer.len() >= 12 {
            bytemuck::cast_slice(&vertex_buffer[12..])
        } else {
            &[]
        };
        let mesh_error_scale = if options.foliage_mode {
            simplify_scale(&vertices)
        } else {
            1.0
        };

        // Generate a position-only vertex buffer for determining triangle/meshlet connectivity
        let position_only_vertex_remap = generate_position_remap(&vertices);

        // Split the mesh into an initial list of meshlets (LOD 0)
        let (mut meshlets, mut cull_data) = compute_meshlets(
            &indices,
            &vertices,
            &position_only_vertex_remap,
            None,
            options.foliage_mode,
        );

        let mut vertex_locks = vec![false; vertices.vertex_count];

        // Build further LODs
        let mut bvh = BvhBuilder::default();
        let mut all_groups = Vec::new();
        let mut simplification_queue: Vec<_> = (0..meshlets.len() as u32).collect();
        let mut stuck = Vec::new();
        let mut lod_level: u32 = 0;
        while !simplification_queue.is_empty() {
            let s = debug_span!("simplify lod", meshlets = simplification_queue.len());
            let _e = s.enter();

            // For each meshlet build a list of connected meshlets (meshlets that share a vertex)
            let connected_meshlets_per_meshlet = find_connected_meshlets(
                &simplification_queue,
                &meshlets,
                &position_only_vertex_remap,
            );

            // Group meshlets into roughly groups of size TARGET_MESHLETS_PER_GROUP,
            // grouping meshlets with a high number of shared vertices (plus spatial neighbors for foliage)
            let groups = group_meshlets(
                &simplification_queue,
                &cull_data,
                &connected_meshlets_per_meshlet,
                options.foliage_mode,
            );
            simplification_queue.clear();

            // Lock borders between groups to prevent cracks when simplifying
            lock_group_borders(
                &mut vertex_locks,
                &groups,
                &meshlets,
                &position_only_vertex_remap,
            );

            let simplified = groups.par_chunk_map(AsyncComputeTaskPool::get(), 1, |_, groups| {
                let mut group = groups[0].clone();

                // If the group only has a single meshlet we can't simplify it
                if group.meshlets.len() == 1 {
                    return Err(group);
                }

                let s = debug_span!("simplify group", meshlets = group.meshlets.len());
                let _e = s.enter();

                // Simplify the group to ~50% triangle count
                let Some((simplified_group_indices, mut group_error)) = simplify_meshlet_group(
                    &group,
                    &meshlets,
                    &vertices,
                    vertex_attributes,
                    vertex_stride,
                    &vertex_locks,
                    options.foliage_mode,
                    lod_level,
                    mesh_error_scale,
                ) else {
                    // Couldn't simplify the group enough
                    return Err(group);
                };

                // Force the group error to be atleast as large as all of its constituent meshlet's
                // individual errors.
                for &id in group.meshlets.iter() {
                    group_error = group_error.max(cull_data[id as usize].error);
                }
                group.parent_error = group_error;

                // Build new meshlets using the simplified group
                let new_meshlets = compute_meshlets(
                    &simplified_group_indices,
                    &vertices,
                    &position_only_vertex_remap,
                    Some((group.lod_bounds, group.parent_error)),
                    options.foliage_mode,
                );

                Ok((group, new_meshlets))
            });

            let first_group = all_groups.len() as u32;
            let mut passed_tris = 0;
            let mut stuck_tris = 0;
            for group in simplified {
                match group {
                    Ok((group, (new_meshlets, new_cull_data))) => {
                        let start = meshlets.len();
                        merge_meshlets(&mut meshlets, new_meshlets);
                        cull_data.extend(new_cull_data);
                        let end = meshlets.len();
                        let new_meshlet_ids = start as u32..end as u32;

                        passed_tris += triangles_in_meshlets(&meshlets, new_meshlet_ids.clone());
                        simplification_queue.extend(new_meshlet_ids);
                        all_groups.push(group);
                    }
                    Err(group) => {
                        stuck_tris +=
                            triangles_in_meshlets(&meshlets, group.meshlets.iter().copied());
                        stuck.push(group);
                    }
                }
            }

            // If we have enough triangles that passed, we can retry simplifying the stuck
            // meshlets.
            if passed_tris > stuck_tris / 3 {
                simplification_queue.extend(stuck.drain(..).flat_map(|group| group.meshlets));
            }

            bvh.add_lod(first_group, &all_groups);
            lod_level += 1;
        }

        // If there's any stuck meshlets left, add another LOD level with only them
        if !stuck.is_empty() {
            let first_group = all_groups.len() as u32;
            all_groups.extend(stuck);
            bvh.add_lod(first_group, &all_groups);
        }

        let (bvh, aabb, depth) = bvh.build(&mut meshlets, all_groups, &mut cull_data);

        // Copy vertex attributes per meshlet and compress
        let mut vertex_positions = BitVec::<u32, Lsb0>::new();
        let mut vertex_normals = Vec::new();
        let mut vertex_uvs = Vec::new();
        let mut bevy_meshlets = Vec::with_capacity(meshlets.len());
        for (i, meshlet) in meshlets.meshlets.iter().enumerate() {
            build_and_compress_per_meshlet_vertex_data(
                meshlet,
                meshlets.get(i).vertices,
                &vertex_buffer,
                vertex_stride,
                vertex_ao,
                &mut vertex_positions,
                &mut vertex_normals,
                &mut vertex_uvs,
                &mut bevy_meshlets,
                vertex_position_quantization_factor,
            );
        }
        vertex_positions.set_uninitialized(false);

        Ok(Self {
            vertex_positions: vertex_positions.into_vec().into(),
            vertex_normals: vertex_normals.into(),
            vertex_uvs: vertex_uvs.into(),
            indices: meshlets.triangles.into(),
            bvh: bvh.into(),
            meshlets: bevy_meshlets.into(),
            meshlet_cull_data: cull_data
                .into_iter()
                .map(|cull_data| MeshletCullData {
                    aabb: aabb_to_meshlet(cull_data.aabb, cull_data.error, 0),
                    lod_group_sphere: sphere_to_meshlet(cull_data.lod_group_sphere),
                })
                .collect(),
            aabb,
            bvh_depth: depth,
        })
    }
}

fn validate_input_mesh(mesh: &Mesh) -> Result<Cow<'_, [u32]>, MeshToMeshletMeshConversionError> {
    if mesh.primitive_topology() != PrimitiveTopology::TriangleList {
        return Err(MeshToMeshletMeshConversionError::WrongMeshPrimitiveTopology);
    }

    let required_attributes = [
        Mesh::ATTRIBUTE_POSITION,
        Mesh::ATTRIBUTE_NORMAL,
        Mesh::ATTRIBUTE_UV_0,
    ];
    if mesh
        .attributes()
        .map(|(attribute, _)| (attribute.id, attribute.format))
        .ne(required_attributes
            .iter()
            .map(|attribute| (attribute.id, attribute.format)))
    {
        return Err(
            MeshToMeshletMeshConversionError::WrongMeshVertexAttributes {
                required: required_attributes,
                provided: mesh.attributes().map(|(attribute, _)| *attribute).collect(),
            },
        );
    }

    match mesh.indices() {
        Some(Indices::U32(indices)) => Ok(Cow::Borrowed(indices.as_slice())),
        Some(Indices::U16(indices)) => Ok(indices.iter().map(|i| *i as u32).collect()),
        _ => Err(MeshToMeshletMeshConversionError::MeshMissingIndices),
    }
}

fn triangles_in_meshlets(meshlets: &Meshlets, ids: impl IntoIterator<Item = u32>) -> u32 {
    ids.into_iter()
        .map(|id| meshlets.get(id as _).triangles.len() as u32 / 3)
        .sum()
}

fn expand_bits_10(mut v: u32) -> u32 {
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

fn morton3d(pos: Vec3, min: Vec3, inv_extent: Vec3) -> u32 {
    let norm = ((pos - min) * inv_extent).clamp(Vec3::ZERO, Vec3::splat(1.0));
    let qx = (norm.x * 1023.0).round() as u32;
    let qy = (norm.y * 1023.0).round() as u32;
    let qz = (norm.z * 1023.0).round() as u32;
    expand_bits_10(qx) | (expand_bits_10(qy) << 1) | (expand_bits_10(qz) << 2)
}

fn compute_meshlets(
    indices: &[u32],
    vertices: &VertexDataAdapter,
    position_only_vertex_remap: &[u32],
    prev_lod_data: Option<(BoundingSphere, f32)>,
    foliage_mode: bool,
) -> (Meshlets, Vec<TempMeshletCullData>) {
    // For each vertex, build a list of all triangles that use it
    let mut vertices_to_triangles = vec![Vec::new(); position_only_vertex_remap.len()];
    for (i, index) in indices.iter().enumerate() {
        let vertex_id = position_only_vertex_remap[*index as usize];
        let vertex_to_triangles = &mut vertices_to_triangles[vertex_id as usize];
        vertex_to_triangles.push(i / 3);
    }

    // For each triangle pair, count how many vertices they share (weighted for spatial foliage if enabled)
    let mut triangle_pair_to_weight = <HashMap<_, i32>>::default();
    let shared_weight_mul = if foliage_mode { 16 } else { 1 };
    for vertex_triangle_ids in vertices_to_triangles {
        for (triangle_id1, triangle_id2) in vertex_triangle_ids.into_iter().tuple_combinations() {
            if triangle_id1 == triangle_id2 {
                continue;
            }
            let weight = triangle_pair_to_weight
                .entry((
                    triangle_id1.min(triangle_id2),
                    triangle_id1.max(triangle_id2),
                ))
                .or_insert(0);
            *weight += shared_weight_mul;
        }
    }

    let get_vertex = |v: u32| -> Vec3 {
        *bytemuck::from_bytes::<Vec3>(
            &vertices.reader.get_ref()
                [vertices.position_offset + v as usize * vertices.vertex_stride..][..12],
        )
    };

    let triangle_count = indices.len() / 3;
    if foliage_mode && triangle_count > 1 {
        let mut centroids = Vec::with_capacity(triangle_count);
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for tri_id in 0..triangle_count {
            let base = tri_id * 3;
            let c = (get_vertex(indices[base])
                + get_vertex(indices[base + 1])
                + get_vertex(indices[base + 2]))
                * (1.0 / 3.0);
            cmin = cmin.min(c);
            cmax = cmax.max(c);
            centroids.push(c);
        }
        let extent = (cmax - cmin).max(Vec3::splat(1e-5));
        let inv_extent = Vec3::ONE / extent;
        let mut sorted_tris: Vec<(u32, usize)> = centroids
            .iter()
            .enumerate()
            .map(|(tri_id, &c)| (morton3d(c, cmin, inv_extent), tri_id))
            .collect();
        sorted_tris.sort_unstable();

        for i in 0..sorted_tris.len() {
            let ti = sorted_tris[i].1;
            let end = (i + 3).min(sorted_tris.len());
            for j in (i + 1)..end {
                let tj = sorted_tris[j].1;
                if ti != tj {
                    triangle_pair_to_weight
                        .entry((ti.min(tj), ti.max(tj)))
                        .or_insert(1);
                }
            }
        }
    }

    // For each triangle, gather all adjacent triangles along with their edge weights
    let mut connected_triangles_per_triangle = vec![Vec::new(); triangle_count];
    for ((triangle_id1, triangle_id2), edge_weight) in triangle_pair_to_weight {
        // We record both id1->id2 and id2->id1 as adjacency is symmetrical
        connected_triangles_per_triangle[triangle_id1].push((triangle_id2, edge_weight));
        connected_triangles_per_triangle[triangle_id2].push((triangle_id1, edge_weight));
    }

    // The order of triangles depends on hash traversal order; to produce deterministic results, sort them
    for list in connected_triangles_per_triangle.iter_mut() {
        list.sort_unstable();
    }

    let mut xadj = Vec::with_capacity(triangle_count + 1);
    let mut adjncy = Vec::new();
    let mut adjwgt = Vec::new();
    for connected_triangles in connected_triangles_per_triangle {
        xadj.push(adjncy.len() as i32);
        for (connected_triangle_id, edge_weight) in connected_triangles {
            adjncy.push(connected_triangle_id as i32);
            adjwgt.push(edge_weight.max(1));
        }
    }
    xadj.push(adjncy.len() as i32);

    let mut options = [-1; metis::NOPTIONS];
    options[metis::option::Seed::INDEX] = 17;
    options[metis::option::UFactor::INDEX] = 1; // Important that there's very little imbalance between partitions

    let mut meshlet_per_triangle = vec![0; triangle_count];
    let partition_count = triangle_count.div_ceil(126).max(1); // Need to undershoot to prevent METIS from going over 128 triangles per meshlet
    if partition_count > 1 && triangle_count > 1 {
        Graph::new(1, partition_count as i32, &xadj, &adjncy)
            .unwrap()
            .set_options(&options)
            .set_adjwgt(&adjwgt)
            .part_recursive(&mut meshlet_per_triangle)
            .unwrap();
    }

    let mut indices_per_meshlet = vec![Vec::new(); partition_count];
    for (triangle_id, meshlet) in meshlet_per_triangle.into_iter().enumerate() {
        let meshlet_indices = &mut indices_per_meshlet[meshlet as usize];
        let base_index = triangle_id * 3;
        meshlet_indices.extend_from_slice(&indices[base_index..(base_index + 3)]);
    }

    // Use meshopt to build meshlets from the sets of triangles
    let mut meshlets = Meshlets {
        meshlets: Vec::new(),
        vertices: Vec::new(),
        triangles: Vec::new(),
    };
    let mut cull_data = Vec::new();
    for meshlet_indices in &indices_per_meshlet {
        if meshlet_indices.is_empty() {
            continue;
        }
        let meshlet = build_meshlets(meshlet_indices, vertices, 256, 128, 0.0);
        for meshlet in meshlet.iter() {
            let (lod_group_sphere, error) = prev_lod_data.unwrap_or_else(|| {
                let bounds = meshopt::compute_meshlet_bounds(meshlet, vertices);
                (BoundingSphere::new(bounds.center, bounds.radius), 0.0)
            });

            cull_data.push(TempMeshletCullData {
                aabb: Aabb3d::from_point_cloud(
                    Isometry3d::IDENTITY,
                    meshlet.vertices.iter().map(|&v| get_vertex(v)),
                ),
                lod_group_sphere,
                error,
            });
        }
        merge_meshlets(&mut meshlets, meshlet);
    }
    (meshlets, cull_data)
}

fn find_connected_meshlets(
    simplification_queue: &[u32],
    meshlets: &Meshlets,
    position_only_vertex_remap: &[u32],
) -> Vec<Vec<(usize, usize)>> {
    // For each vertex, build a list of all meshlets that use it
    let mut vertices_to_meshlets = vec![Vec::new(); position_only_vertex_remap.len()];
    for (id_index, &meshlet_id) in simplification_queue.iter().enumerate() {
        let meshlet = meshlets.get(meshlet_id as _);
        for index in meshlet.triangles {
            let vertex_id = position_only_vertex_remap[meshlet.vertices[*index as usize] as usize];
            let vertex_to_meshlets = &mut vertices_to_meshlets[vertex_id as usize];
            // Meshlets are added in order, so we can just check the last element to deduplicate,
            // in the case of two triangles sharing the same vertex within a single meshlet
            if vertex_to_meshlets.last() != Some(&id_index) {
                vertex_to_meshlets.push(id_index);
            }
        }
    }

    // For each meshlet pair, count how many vertices they share
    let mut meshlet_pair_to_shared_vertex_count = <HashMap<_, _>>::default();
    for vertex_meshlet_ids in vertices_to_meshlets {
        for (meshlet_id1, meshlet_id2) in vertex_meshlet_ids.into_iter().tuple_combinations() {
            let count = meshlet_pair_to_shared_vertex_count
                .entry((meshlet_id1.min(meshlet_id2), meshlet_id1.max(meshlet_id2)))
                .or_insert(0);
            *count += 1;
        }
    }

    // For each meshlet, gather all other meshlets that share at least one vertex along with their shared vertex count
    let mut connected_meshlets_per_meshlet = vec![Vec::new(); simplification_queue.len()];
    for ((meshlet_id1, meshlet_id2), shared_vertex_count) in meshlet_pair_to_shared_vertex_count {
        // We record both id1->id2 and id2->id1 as adjacency is symmetrical
        connected_meshlets_per_meshlet[meshlet_id1].push((meshlet_id2, shared_vertex_count));
        connected_meshlets_per_meshlet[meshlet_id2].push((meshlet_id1, shared_vertex_count));
    }

    // The order of meshlets depends on hash traversal order; to produce deterministic results, sort them
    // TODO: Wouldn't it be faster to use a `BTreeMap` above instead of `HashMap` + sorting?
    for list in connected_meshlets_per_meshlet.iter_mut() {
        list.sort_unstable();
    }

    connected_meshlets_per_meshlet
}

// METIS manual: https://github.com/KarypisLab/METIS/blob/e0f1b88b8efcb24ffa0ec55eabb78fbe61e58ae7/manual/manual.pdf
fn group_meshlets(
    simplification_queue: &[u32],
    meshlet_cull_data: &[TempMeshletCullData],
    connected_meshlets_per_meshlet: &[Vec<(usize, usize)>],
    foliage_mode: bool,
) -> Vec<TempMeshletGroup> {
    let n = simplification_queue.len();
    let mut edge_weights = <HashMap<(usize, usize), i32>>::default();
    let shared_mul = if foliage_mode { 16 } else { 1 };
    for (u, connected_meshlets) in connected_meshlets_per_meshlet.iter().enumerate() {
        for &(v, shared_vertex_count) in connected_meshlets {
            if u >= v {
                continue;
            }
            let w = if foliage_mode {
                (shared_vertex_count as i32).saturating_mul(shared_mul).max(shared_mul)
            } else {
                shared_vertex_count as i32
            };
            edge_weights.insert((u, v), w);
        }
    }

    if foliage_mode && n > 1 {
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        let mut centers = Vec::with_capacity(n);
        for &meshlet_id in simplification_queue {
            let c = Vec3::from(meshlet_cull_data[meshlet_id as usize].aabb.center());
            cmin = cmin.min(c);
            cmax = cmax.max(c);
            centers.push(c);
        }
        let extent = (cmax - cmin).max(Vec3::splat(1e-5));
        let inv_extent = Vec3::ONE / extent;
        let mut sorted: Vec<(u32, usize)> = centers
            .iter()
            .enumerate()
            .map(|(idx, &c)| (morton3d(c, cmin, inv_extent), idx))
            .collect();
        sorted.sort_unstable();

        for i in 0..sorted.len() {
            let u = sorted[i].1;
            let end = (i + 5).min(sorted.len());
            for j in (i + 1)..end {
                let v = sorted[j].1;
                if u == v {
                    continue;
                }
                let dist = j - i;
                let w = (5 - dist as i32).max(1);
                edge_weights
                    .entry((u.min(v), u.max(v)))
                    .and_modify(|e| *e = (*e).saturating_add(w))
                    .or_insert(w);
            }
        }
    }

    let mut combined_adj = vec![Vec::new(); n];
    for ((u, v), w) in edge_weights {
        combined_adj[u].push((v, w));
        combined_adj[v].push((u, w));
    }
    for list in combined_adj.iter_mut() {
        list.sort_unstable();
    }

    let mut xadj = Vec::with_capacity(n + 1);
    let mut adjncy = Vec::new();
    let mut adjwgt = Vec::new();
    for connected_meshlets in combined_adj {
        xadj.push(adjncy.len() as i32);
        for (connected_meshlet_id, weight) in connected_meshlets {
            adjncy.push(connected_meshlet_id as i32);
            adjwgt.push(weight.max(1));
        }
    }
    xadj.push(adjncy.len() as i32);

    let mut options = [-1; metis::NOPTIONS];
    options[metis::option::Seed::INDEX] = 17;
    options[metis::option::UFactor::INDEX] = 200;

    let mut group_per_meshlet = vec![0; n];
    let partition_count = n.div_ceil(TARGET_MESHLETS_PER_GROUP).max(1); // TODO: Nanite uses groups of 8-32, probably based on some kind of heuristic
    if partition_count > 1 && n > 1 {
        Graph::new(1, partition_count as i32, &xadj, &adjncy)
            .unwrap()
            .set_options(&options)
            .set_adjwgt(&adjwgt)
            .part_recursive(&mut group_per_meshlet)
            .unwrap();
    }

    let mut groups = vec![TempMeshletGroup::default(); partition_count];
    for (i, meshlet_group) in group_per_meshlet.into_iter().enumerate() {
        let group = &mut groups[meshlet_group as usize];
        let meshlet_id = simplification_queue[i];

        let data = &meshlet_cull_data[meshlet_id as usize];
        group.aabb = group.aabb.merge(&data.aabb);
        group.lod_bounds = if group.meshlets.is_empty() {
            data.lod_group_sphere
        } else {
            merge_spheres(group.lod_bounds, data.lod_group_sphere)
        };
        group.meshlets.push(meshlet_id);
    }
    groups.retain(|g| !g.meshlets.is_empty());
    groups
}

fn lock_group_borders(
    vertex_locks: &mut [bool],
    groups: &[TempMeshletGroup],
    meshlets: &Meshlets,
    position_only_vertex_remap: &[u32],
) {
    let mut position_only_locks = vec![-1; position_only_vertex_remap.len()];

    // Iterate over position-only based vertices of all meshlets in all groups
    for (group_id, group) in groups.iter().enumerate() {
        for &meshlet_id in group.meshlets.iter() {
            let meshlet = meshlets.get(meshlet_id as usize);
            for index in meshlet.triangles {
                let vertex_id =
                    position_only_vertex_remap[meshlet.vertices[*index as usize] as usize] as usize;

                // If the vertex is not yet claimed by any group, or was already claimed by this group
                if position_only_locks[vertex_id] == -1
                    || position_only_locks[vertex_id] == group_id as i32
                {
                    position_only_locks[vertex_id] = group_id as i32; // Then claim the vertex for this group
                } else {
                    position_only_locks[vertex_id] = -2; // Else vertex was already claimed by another group or was already locked, lock it
                }
            }
        }
    }

    // Lock vertices used by more than 1 group
    for i in 0..vertex_locks.len() {
        let vertex_id = position_only_vertex_remap[i] as usize;
        vertex_locks[i] = position_only_locks[vertex_id] == -2;
    }
}

fn simplify_meshlet_group(
    group: &TempMeshletGroup,
    meshlets: &Meshlets,
    vertices: &VertexDataAdapter<'_>,
    vertex_attributes: &[f32],
    vertex_stride: usize,
    vertex_locks: &[bool],
    foliage_mode: bool,
    lod_level: u32,
    mesh_error_scale: f32,
) -> Option<(Vec<u32>, f32)> {
    // Build a new index buffer into the mesh vertex data by combining all meshlet data in the group
    let group_indices = group
        .meshlets
        .iter()
        .flat_map(|&meshlet_id| {
            let meshlet = meshlets.get(meshlet_id as _);
            meshlet
                .triangles
                .iter()
                .map(|&meshlet_index| meshlet.vertices[meshlet_index as usize])
        })
        .collect::<Vec<_>>();

    if group_indices.len() < 3 {
        return None;
    }

    if !foliage_mode {
        // Simplify the group to ~50% triangle count while weighing both normals and UVs
        // and keeping triangles regular so coplanar tiled floors do not collapse into sliver fans.
        let mut error = 0.0;
        let simplified_group_indices = simplify_with_attributes_and_locks(
            &group_indices,
            vertices,
            vertex_attributes,
            &[0.8, 0.8, 0.8, 1.0, 1.0],
            vertex_stride,
            vertex_locks,
            group_indices.len() / 2,
            f32::MAX,
            SimplifyOptions::Sparse
                | SimplifyOptions::ErrorAbsolute
                | SimplifyOptions::Regularize,
            Some(&mut error),
        );

        // Check if we were able to simplify
        if simplified_group_indices.len() >= 3
            && simplified_group_indices.len() as f32 / group_indices.len() as f32
                <= SIMPLIFICATION_FAILURE_PERCENTAGE
        {
            return Some((simplified_group_indices, error));
        }

        // Retry with SimplifyOptions::Permissive while keeping inter-group borders locked
        // and strong normal/UV + Regularize protection so Zorah meshes build watertight LOD levels.
        let mut perm_error = 0.0;
        let perm_indices = simplify_with_attributes_and_locks(
            &group_indices,
            vertices,
            vertex_attributes,
            &[0.8, 0.8, 0.8, 1.0, 1.0],
            vertex_stride,
            vertex_locks,
            group_indices.len() / 2,
            f32::MAX,
            SimplifyOptions::Sparse
                | SimplifyOptions::ErrorAbsolute
                | SimplifyOptions::Regularize
                | SimplifyOptions::Permissive,
            Some(&mut perm_error),
        );
        if perm_indices.len() >= 3
            && (perm_indices.len() as f32 / group_indices.len() as f32) <= 0.68
        {
            return Some((perm_indices, perm_error));
        }

        return None;
    }

    let pruned_error_floor = (group.aabb.half_size().length() * 0.04).max(0.004);
    let target_index_count = ((group_indices.len() / 6).max(1)) * 3;

    // Preserve branch/leaf topology at LOD 0 -> LOD 1 before resorting to island pruning.
    if lod_level == 0 {
        let mut topo_error = 0.0;
        let topo_indices = simplify_with_attributes_and_locks(
            &group_indices,
            vertices,
            vertex_attributes,
            &[0.5, 0.5, 0.5, 0.5, 0.5],
            vertex_stride,
            vertex_locks,
            target_index_count,
            f32::MAX,
            SimplifyOptions::Sparse
                | SimplifyOptions::ErrorAbsolute
                | SimplifyOptions::Permissive,
            Some(&mut topo_error),
        );
        if topo_indices.len() >= 3
            && topo_indices.len() < group_indices.len()
            && (topo_indices.len() as f32 / group_indices.len() as f32)
                <= FOLIAGE_SIMPLIFICATION_FAILURE_PERCENTAGE
        {
            return Some((topo_indices, topo_error));
        }
    }

    let mut error = 0.0;
    let simplified_group_indices = simplify_with_attributes_and_locks(
        &group_indices,
        vertices,
        vertex_attributes,
        &[0.5, 0.5, 0.5, 0.5, 0.5],
        vertex_stride,
        vertex_locks,
        target_index_count,
        f32::MAX,
        SimplifyOptions::Sparse
            | SimplifyOptions::ErrorAbsolute
            | SimplifyOptions::Prune
            | SimplifyOptions::Permissive,
        Some(&mut error),
    );
    if simplified_group_indices.len() >= 3
        && simplified_group_indices.len() < group_indices.len()
        && (simplified_group_indices.len() as f32 / group_indices.len() as f32)
            <= FOLIAGE_SIMPLIFICATION_FAILURE_PERCENTAGE
    {
        return Some((simplified_group_indices, error.max(pruned_error_floor)));
    }

    // Disconnected leaf islands rarely simplify well under strict topology rules: fall back to
    // sloppy spatial collapse and convert relative error into absolute local-space units.
    let mut sloppy_rel_error = 0.0;
    let sloppy_indices = simplify_sloppy_with_locks(
        &group_indices,
        vertices,
        vertex_locks,
        target_index_count,
        1.0,
        Some(&mut sloppy_rel_error),
    );
    if sloppy_indices.len() >= 3
        && sloppy_indices.len() < group_indices.len()
        && (sloppy_indices.len() as f32 / group_indices.len() as f32)
            <= FOLIAGE_SIMPLIFICATION_FAILURE_PERCENTAGE
    {
        let mut abs_error = sloppy_rel_error * mesh_error_scale;
        if !abs_error.is_finite() || abs_error <= 0.0 {
            abs_error = group.aabb.half_size().length().max(1e-4);
        }
        return Some((sloppy_indices, abs_error.max(pruned_error_floor)));
    }

    None
}

fn merge_meshlets(meshlets: &mut Meshlets, merge: Meshlets) {
    let vertex_offset = meshlets.vertices.len() as u32;
    let triangle_offset = meshlets.triangles.len() as u32;
    meshlets.vertices.extend_from_slice(&merge.vertices);
    meshlets.triangles.extend_from_slice(&merge.triangles);
    meshlets
        .meshlets
        .extend(merge.meshlets.into_iter().map(|mut meshlet| {
            meshlet.vertex_offset += vertex_offset;
            meshlet.triangle_offset += triangle_offset;
            meshlet
        }));
}

fn build_and_compress_per_meshlet_vertex_data(
    meshlet: &meshopt_Meshlet,
    meshlet_vertex_ids: &[u32],
    vertex_buffer: &[u8],
    vertex_stride: usize,
    vertex_ao: Option<&[f32]>,
    vertex_positions: &mut BitVec<u32, Lsb0>,
    vertex_normals: &mut Vec<u32>,
    vertex_uvs: &mut Vec<Vec2>,
    meshlets: &mut Vec<Meshlet>,
    vertex_position_quantization_factor: u8,
) {
    let start_vertex_position_bit = vertex_positions.len() as u32;
    let start_vertex_attribute_id = vertex_normals.len() as u32;

    let quantization_factor =
        (1 << vertex_position_quantization_factor) as f32 * CENTIMETERS_PER_METER;

    let mut min_quantized_position_channels = IVec3::MAX;
    let mut max_quantized_position_channels = IVec3::MIN;

    // Lossy vertex compression
    let mut quantized_positions = [IVec3::ZERO; 256];
    for (i, vertex_id) in meshlet_vertex_ids.iter().enumerate() {
        // Load source vertex attributes
        let vertex_id_byte = *vertex_id as usize * vertex_stride;
        let vertex_data = &vertex_buffer[vertex_id_byte..(vertex_id_byte + vertex_stride)];
        let position = Vec3::from_slice(bytemuck::cast_slice(&vertex_data[0..12]));
        let normal = Vec3::from_slice(bytemuck::cast_slice(&vertex_data[12..24]));
        let uv = Vec2::from_slice(bytemuck::cast_slice(&vertex_data[24..32]));

        // Copy uncompressed UV
        vertex_uvs.push(uv);

        // Compress octahedral normal (2x12-bit) + static vertex AO (8-bit) into u32
        let ao = vertex_ao.map_or(1.0, |aos| aos[*vertex_id as usize]);
        vertex_normals.push(pack_normal_and_ao(octahedral_encode(normal), ao));

        // Quantize position to a fixed-point IVec3
        let quantized_position = (position * quantization_factor + 0.5).as_ivec3();
        quantized_positions[i] = quantized_position;

        // Compute per X/Y/Z-channel quantized position min/max for this meshlet
        min_quantized_position_channels = min_quantized_position_channels.min(quantized_position);
        max_quantized_position_channels = max_quantized_position_channels.max(quantized_position);
    }

    // Calculate bits needed to encode each quantized vertex position channel based on the range of each channel
    let range = max_quantized_position_channels - min_quantized_position_channels + 1;
    let bits_per_vertex_position_channel_x = log2(range.x as f32).ceil() as u8;
    let bits_per_vertex_position_channel_y = log2(range.y as f32).ceil() as u8;
    let bits_per_vertex_position_channel_z = log2(range.z as f32).ceil() as u8;

    // Lossless encoding of vertex positions in the minimum number of bits per channel
    for quantized_position in quantized_positions.iter().take(meshlet_vertex_ids.len()) {
        // Remap [range_min, range_max] IVec3 to [0, range_max - range_min] UVec3
        let position = (quantized_position - min_quantized_position_channels).as_uvec3();

        // Store as a packed bitstream
        vertex_positions.extend_from_bitslice(
            &position.x.view_bits::<Lsb0>()[..bits_per_vertex_position_channel_x as usize],
        );
        vertex_positions.extend_from_bitslice(
            &position.y.view_bits::<Lsb0>()[..bits_per_vertex_position_channel_y as usize],
        );
        vertex_positions.extend_from_bitslice(
            &position.z.view_bits::<Lsb0>()[..bits_per_vertex_position_channel_z as usize],
        );
    }

    meshlets.push(Meshlet {
        start_vertex_position_bit,
        start_vertex_attribute_id,
        start_index_id: meshlet.triangle_offset,
        vertex_count_minus_one: (meshlet.vertex_count - 1) as u8,
        triangle_count: meshlet.triangle_count as u8,
        padding: 0,
        bits_per_vertex_position_channel_x,
        bits_per_vertex_position_channel_y,
        bits_per_vertex_position_channel_z,
        vertex_position_quantization_factor,
        min_vertex_position_channel_x: min_quantized_position_channels.x as f32,
        min_vertex_position_channel_y: min_quantized_position_channels.y as f32,
        min_vertex_position_channel_z: min_quantized_position_channels.z as f32,
    });
}

fn merge_spheres(a: BoundingSphere, b: BoundingSphere) -> BoundingSphere {
    if a.radius() < 0.0 {
        return b;
    }
    if b.radius() < 0.0 {
        return a;
    }
    let sr = a.radius().min(b.radius());
    let br = a.radius().max(b.radius());
    let len = a.center.distance(b.center);
    if len + sr <= br || len == 0.0 {
        if a.radius() >= b.radius() {
            a
        } else {
            b
        }
    } else {
        let radius = (sr + br + len) / 2.0;
        let center =
            (a.center + b.center + (a.radius() - b.radius()) * (a.center - b.center) / len) / 2.0;
        BoundingSphere::new(center, radius)
    }
}

#[derive(Copy, Clone)]
struct TempMeshletCullData {
    aabb: Aabb3d,
    lod_group_sphere: BoundingSphere,
    error: f32,
}

#[derive(Clone)]
struct TempMeshletGroup {
    aabb: Aabb3d,
    lod_bounds: BoundingSphere,
    parent_error: f32,
    meshlets: SmallVec<[u32; TARGET_MESHLETS_PER_GROUP]>,
}

impl Default for TempMeshletGroup {
    fn default() -> Self {
        Self {
            aabb: aabb_default(), // Default AABB to merge into
            lod_bounds: BoundingSphere::new(Vec3A::ZERO, 0.0),
            parent_error: f32::MAX,
            meshlets: SmallVec::new(),
        }
    }
}

// All the BVH build code was stolen from https://github.com/SparkyPotato/radiance/blob/4aa17a3a5be7a0466dc69713e249bbcee9f46057/crates/rad-renderer/src/assets/mesh/virtual_mesh.rs because it works and I'm lazy and don't want to reimplement it
struct TempBvhNode {
    group: u32,
    aabb: Aabb3d,
    children: SmallVec<[u32; 8]>,
}

#[derive(Default)]
struct BvhBuilder {
    nodes: Vec<TempBvhNode>,
    lods: Vec<Range<u32>>,
}

impl BvhBuilder {
    fn add_lod(&mut self, offset: u32, all_groups: &[TempMeshletGroup]) {
        let first = self.nodes.len() as u32;
        self.nodes.extend(
            all_groups
                .iter()
                .enumerate()
                .skip(offset as _)
                .map(|(i, group)| TempBvhNode {
                    group: i as u32,
                    aabb: group.aabb,
                    children: SmallVec::new(),
                }),
        );
        let end = self.nodes.len() as u32;
        if first != end {
            self.lods.push(first..end);
        }
    }

    fn surface_area(&self, nodes: &[u32]) -> f32 {
        nodes
            .iter()
            .map(|&x| self.nodes[x as usize].aabb)
            .reduce(|a, b| a.merge(&b))
            .expect("cannot find surface area of zero nodes")
            .visible_area()
    }

    fn sort_nodes_by_sah(&self, nodes: &mut [u32], splits: [usize; 8]) {
        // We use a BVH8, so just recursively binary split 3 times for near-optimal SAH
        for i in 0..3 {
            let parts = 1 << i; // 2^i
            let nodes_per_split = 8 >> i; // 8 / 2^i
            let half_count = nodes_per_split / 2;
            let mut offset = 0;
            for p in 0..parts {
                let first = p * nodes_per_split;
                let mut s0 = 0;
                let mut s1 = 0;
                for i in 0..half_count {
                    s0 += splits[first + i];
                    s1 += splits[first + half_count + i];
                }
                let c = s0 + s1;
                let nodes = &mut nodes[offset..(offset + c)];
                offset += c;

                let mut cost = f32::MAX;
                let mut axis = 0;
                let key = |x, ax| self.nodes[x as usize].aabb.center()[ax];
                for ax in 0..3 {
                    nodes.sort_unstable_by(|&x, &y| key(x, ax).partial_cmp(&key(y, ax)).unwrap());
                    let (left, right) = nodes.split_at(s0);
                    let c = self.surface_area(left) + self.surface_area(right);
                    if c < cost {
                        axis = ax;
                        cost = c;
                    }
                }
                if axis != 2 {
                    nodes.sort_unstable_by(|&x, &y| {
                        key(x, axis).partial_cmp(&key(y, axis)).unwrap()
                    });
                }
            }
        }
    }

    fn build_temp_inner(&mut self, nodes: &mut [u32], optimize: bool) -> u32 {
        let count = nodes.len();
        if count == 1 {
            nodes[0]
        } else if count <= 8 {
            let i = self.nodes.len();
            self.nodes.push(TempBvhNode {
                group: u32::MAX,
                aabb: aabb_default(),
                children: nodes.iter().copied().collect(),
            });
            i as _
        } else {
            // We need to split the nodes into 8 groups, with the smallest possible tree depth.
            // Additionally, no child should be more than one level deeper than the others.
            // At `l` levels, we can fit upto 8^l nodes.
            // The `max_child_size` is the largest power of 8 <= `count` (any larger and we'd have
            // unfilled nodes).
            // The `min_child_size` is thus 1 level (8 times) smaller.
            // After distributing `min_child_size` to all children, we have distributed
            // `min_child_size * 8` nodes (== `max_child_size`).
            // The remaining nodes are then distributed left to right.
            let max_child_size = 1 << ((count.ilog2() / 3) * 3);
            let min_child_size = max_child_size >> 3;
            let max_extra_per_node = max_child_size - min_child_size;
            let mut extra = count - max_child_size; // 8 * min_child_size
            let splits = core::array::from_fn(|_| {
                let size = extra.min(max_extra_per_node);
                extra -= size;
                min_child_size + size
            });

            if optimize {
                self.sort_nodes_by_sah(nodes, splits);
            }

            let mut offset = 0;
            let children = splits
                .into_iter()
                .map(|size| {
                    let i = self.build_temp_inner(&mut nodes[offset..(offset + size)], optimize);
                    offset += size;
                    i
                })
                .collect();

            let i = self.nodes.len();
            self.nodes.push(TempBvhNode {
                group: u32::MAX,
                aabb: aabb_default(),
                children,
            });
            i as _
        }
    }

    fn build_temp(&mut self) -> u32 {
        let mut lods = Vec::with_capacity(self.lods.len());
        for lod in core::mem::take(&mut self.lods) {
            let mut lod: Vec<_> = lod.collect();
            let root = self.build_temp_inner(&mut lod, true);
            let node = &self.nodes[root as usize];
            if node.group != u32::MAX || node.children.len() == 8 {
                lods.push(root);
            } else {
                lods.extend(node.children.iter().copied());
            }
        }
        self.build_temp_inner(&mut lods, false)
    }

    fn build_inner(
        &self,
        groups: &[TempMeshletGroup],
        out: &mut Vec<BvhNode>,
        max_depth: &mut u32,
        node: u32,
        depth: u32,
    ) -> u32 {
        *max_depth = depth.max(*max_depth);
        let node = &self.nodes[node as usize];
        let onode = out.len();
        out.push(BvhNode::default());

        for (i, &child_id) in node.children.iter().enumerate() {
            let child = &self.nodes[child_id as usize];
            if child.group != u32::MAX {
                let group = &groups[child.group as usize];
                let out = &mut out[onode];
                out.aabbs[i] = aabb_to_meshlet(group.aabb, group.parent_error, group.meshlets[0]);
                out.lod_bounds[i] = sphere_to_meshlet(group.lod_bounds);
                out.child_counts[i] = group.meshlets[1] as _;
            } else {
                let child_id = self.build_inner(groups, out, max_depth, child_id, depth + 1);
                let child = &out[child_id as usize];
                let mut aabb = aabb_default();
                let mut parent_error = 0.0f32;
                let mut lod_bounds: Option<BoundingSphere> = None;
                for i in 0..8 {
                    if child.child_counts[i] == 0 {
                        break;
                    }

                    aabb = aabb.merge(&Aabb3d::new(
                        child.aabbs[i].center,
                        child.aabbs[i].half_extent,
                    ));
                    let child_sphere =
                        BoundingSphere::new(child.lod_bounds[i].center, child.lod_bounds[i].radius);
                    lod_bounds = Some(match lod_bounds {
                        Some(prev) => merge_spheres(prev, child_sphere),
                        None => child_sphere,
                    });
                    parent_error = parent_error.max(child.aabbs[i].error);
                }
                let lod_bounds =
                    lod_bounds.unwrap_or_else(|| BoundingSphere::new(Vec3A::ZERO, 0.0));

                let out = &mut out[onode];
                out.aabbs[i] = aabb_to_meshlet(aabb, parent_error, child_id);
                out.lod_bounds[i] = sphere_to_meshlet(lod_bounds);
                out.child_counts[i] = u8::MAX;
            }
        }

        onode as _
    }

    fn build(
        mut self,
        meshlets: &mut Meshlets,
        mut groups: Vec<TempMeshletGroup>,
        cull_data: &mut Vec<TempMeshletCullData>,
    ) -> (Vec<BvhNode>, MeshletAabb, u32) {
        // The BVH requires group meshlets to be contiguous, so remap them first.
        let mut remap = Vec::with_capacity(meshlets.meshlets.len());
        let mut remapped_cull_data = Vec::with_capacity(cull_data.len());
        for group in groups.iter_mut() {
            let first = remap.len() as u32;
            let count = group.meshlets.len() as u32;
            remap.extend(
                group
                    .meshlets
                    .iter()
                    .map(|&m| meshlets.meshlets[m as usize]),
            );
            remapped_cull_data.extend(group.meshlets.iter().map(|&m| cull_data[m as usize]));
            group.meshlets.resize(2, 0);
            group.meshlets[0] = first;
            group.meshlets[1] = count;
        }
        meshlets.meshlets = remap;
        *cull_data = remapped_cull_data;

        let mut out = vec![];
        let mut aabb = aabb_default();
        let mut max_depth = 0;

        if self.nodes.len() == 1 {
            let mut o = BvhNode::default();
            let group = &groups[0];
            o.aabbs[0] = aabb_to_meshlet(group.aabb, group.parent_error, group.meshlets[0]);
            o.lod_bounds[0] = sphere_to_meshlet(group.lod_bounds);
            o.child_counts[0] = group.meshlets[1] as _;
            out.push(o);
            aabb = group.aabb;
            max_depth = 1;
        } else {
            let root = self.build_temp();
            let root = self.build_inner(&groups, &mut out, &mut max_depth, root, 1);
            assert_eq!(root, 0, "root must be 0");

            let root = &out[0];
            for i in 0..8 {
                if root.child_counts[i] == 0 {
                    break;
                }

                aabb = aabb.merge(&Aabb3d::new(
                    root.aabbs[i].center,
                    root.aabbs[i].half_extent,
                ));
            }
        }

        let mut reachable = vec![false; meshlets.meshlets.len()];
        verify_bvh(&out, cull_data, &mut reachable, 0);
        assert!(
            reachable.iter().all(|&x| x),
            "all meshlets must be reachable"
        );

        (
            out,
            MeshletAabb {
                center: aabb.center().into(),
                half_extent: aabb.half_size().into(),
            },
            max_depth,
        )
    }
}

fn verify_bvh(
    out: &[BvhNode],
    cull_data: &[TempMeshletCullData],
    reachable: &mut [bool],
    node: u32,
) {
    let node = &out[node as usize];
    for i in 0..8 {
        let sphere = node.lod_bounds[i];
        let error = node.aabbs[i].error;
        if node.child_counts[i] == u8::MAX {
            let child = &out[node.aabbs[i].child_offset as usize];
            for i in 0..8 {
                if child.child_counts[i] == 0 {
                    break;
                }
                assert!(
                    child.aabbs[i].error <= error,
                    "BVH errors are not monotonic"
                );
                let sphere_error = (sphere.center - child.lod_bounds[i].center).length()
                    - (sphere.radius - child.lod_bounds[i].radius);
                assert!(
                    sphere_error <= 0.0001,
                    "BVH lod spheres are not monotonic ({sphere_error})"
                );
            }
            verify_bvh(out, cull_data, reachable, node.aabbs[i].child_offset);
        } else {
            for m in 0..node.child_counts[i] as u32 {
                let mid = (m + node.aabbs[i].child_offset) as usize;
                let meshlet = &cull_data[mid];
                assert!(meshlet.error <= error, "meshlet errors are not monotonic");
                let sphere_error = (Vec3A::from(sphere.center) - meshlet.lod_group_sphere.center)
                    .length()
                    - (sphere.radius - meshlet.lod_group_sphere.radius());
                assert!(
                    sphere_error <= 0.0001,
                    "meshlet lod spheres are not monotonic: ({sphere_error})"
                );
                reachable[mid] = true;
            }
        }
    }
}

fn aabb_default() -> Aabb3d {
    Aabb3d {
        min: Vec3A::INFINITY,
        max: Vec3A::NEG_INFINITY,
    }
}

fn aabb_to_meshlet(aabb: Aabb3d, error: f32, child_offset: u32) -> MeshletAabbErrorOffset {
    MeshletAabbErrorOffset {
        center: aabb.center().into(),
        error,
        half_extent: aabb.half_size().into(),
        child_offset,
    }
}

fn sphere_to_meshlet(sphere: BoundingSphere) -> MeshletBoundingSphere {
    MeshletBoundingSphere {
        center: sphere.center.into(),
        radius: sphere.radius(),
    }
}

// TODO: Precise encode variant
fn octahedral_encode(v: Vec3) -> Vec2 {
    let denom = v.x.abs() + v.y.abs() + v.z.abs();
    if denom < 1e-12 || !denom.is_finite() {
        return Vec2::ZERO;
    }
    let n = v / denom;
    let octahedral_wrap = (1.0 - n.yx().abs())
        * Vec2::new(
            if n.x >= 0.0 { 1.0 } else { -1.0 },
            if n.y >= 0.0 { 1.0 } else { -1.0 },
        );
    if n.z >= 0.0 {
        n.xy()
    } else {
        octahedral_wrap
    }
}

/// Packs 2x12-bit octahedral normal (`[-1, 1]` mapped to `[0, 4094]` so `0.0` is exact)
/// and 8-bit unsigned normalized static AO (`[0, 255]`) into a single `u32`.
fn pack_normal_and_ao(oct: Vec2, ao: f32) -> u32 {
    let qx = ((oct.x.clamp(-1.0, 1.0) * 2047.0).round() as i32 + 2047).clamp(0, 4094) as u32;
    let qy = ((oct.y.clamp(-1.0, 1.0) * 2047.0).round() as i32 + 2047).clamp(0, 4094) as u32;
    let qao = (ao.clamp(0.0, 1.0) * 255.0).round() as u32;
    qx | (qy << 12) | (qao << 24)
}

/// An error produced by [`MeshletMesh::from_mesh`].
#[derive(Error, Debug)]
pub enum MeshToMeshletMeshConversionError {
    #[error("Mesh primitive topology is not TriangleList")]
    WrongMeshPrimitiveTopology,
    #[error("Mesh vertex attributes must be {required:?}, but got {provided:?}")]
    WrongMeshVertexAttributes {
        required: [MeshVertexAttribute; 3],
        provided: Vec<MeshVertexAttribute>,
    },
    #[error("Mesh has no indices")]
    MeshMissingIndices,
    #[error("Vertex AO slice length mismatch: expected {expected}, got {actual}")]
    InvalidVertexAoLength { expected: usize, actual: usize },
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_asset::RenderAssetUsages;
    use bevy_tasks::TaskPool;

    #[test]
    fn test_pack_normal_and_ao_roundtrip() {
        let normals = [
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::NEG_X,
            Vec3::NEG_Y,
            Vec3::NEG_Z,
            Vec3::new(0.4, 0.7, -0.5).normalize(),
        ];
        let aos = [0.0, 0.25, 0.5, 0.75, 1.0, 0.125, 0.875];
        for (n, ao) in normals.into_iter().zip(aos) {
            let oct = octahedral_encode(n);
            let packed = pack_normal_and_ao(oct, ao);
            let oct_x = ((packed & 0xFFF) as f32 - 2047.0) / 2047.0;
            let oct_y = (((packed >> 12) & 0xFFF) as f32 - 2047.0) / 2047.0;
            let decoded_ao = ((packed >> 24) & 0xFF) as f32 / 255.0;
            assert!((oct_x - oct.x).abs() <= 1e-3);
            assert!((oct_y - oct.y).abs() <= 1e-3);
            assert!((decoded_ao - ao).abs() <= 1.0 / 255.0 + 1e-5);
        }
    }

    #[test]
    fn test_foliage_mode_simplifies_disconnected_leaves() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);

        // 2500 disconnected 2-triangle leaf quads (~5000 tris, ~40 LOD0 meshlets) scattered inside a 3m x 3m x 3m canopy volume
        const LEAF_COUNT: usize = 2500;
        let mut positions = Vec::with_capacity(LEAF_COUNT * 4);
        let mut normals = Vec::with_capacity(LEAF_COUNT * 4);
        let mut uvs = Vec::with_capacity(LEAF_COUNT * 4);
        let mut indices = Vec::with_capacity(LEAF_COUNT * 6);

        let mut seed: u32 = 1234567;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / ((1u32 << 24) as f32)
        };

        for i in 0..LEAF_COUNT {
            let cx = (next_f32() - 0.5) * 3.0;
            let cy = next_f32() * 3.0;
            let cz = (next_f32() - 0.5) * 3.0;
            let half = 0.08;
            let base = (i * 4) as u32;
            positions.push([cx - half, cy, cz - half]);
            positions.push([cx + half, cy + 0.02, cz - half]);
            positions.push([cx + half, cy + 0.04, cz + half]);
            positions.push([cx - half, cy + 0.02, cz + half]);

            let n = [0.0, 1.0, 0.0];
            normals.extend_from_slice(&[n, n, n, n]);
            uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
        mesh.insert_indices(Indices::U32(indices));

        let standard = MeshletMesh::from_mesh_with_options(
            &mesh,
            MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
            None,
            MeshletMeshBuildOptions {
                foliage_mode: false,
            },
        )
        .expect("standard meshlet build should not panic");

        let foliage = MeshletMesh::from_mesh_with_options(
            &mesh,
            MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
            None,
            MeshletMeshBuildOptions { foliage_mode: true },
        )
        .expect("foliage meshlet build should succeed");

        let lod0_est = (LEAF_COUNT * 2).div_ceil(126);
        assert!(
            foliage.meshlets.len() > lod0_est,
            "foliage_mode should generate LOD meshlets beyond LOD 0 ({} <= {})",
            foliage.meshlets.len(),
            lod0_est
        );
        assert!(
            foliage
                .meshlet_cull_data
                .iter()
                .any(|c| c.aabb.error > 0.0 && c.aabb.error.is_finite()),
            "foliage_mode should produce simplified parent meshlets with positive finite error"
        );
        assert!(
            foliage.bvh_depth >= 2,
            "foliage_mode should produce multi-level BVH (depth={})",
            foliage.bvh_depth
        );
        let avg_aabb_radius = |m: &MeshletMesh| -> f32 {
            let sum: f32 = m
                .meshlet_cull_data
                .iter()
                .map(|c| Vec3::from(c.aabb.half_extent).length())
                .sum();
            sum / m.meshlet_cull_data.len().max(1) as f32
        };
        let foliage_avg_r = avg_aabb_radius(&foliage);
        let standard_avg_r = avg_aabb_radius(&standard);
        assert!(
            foliage_avg_r < standard_avg_r * 0.75,
            "foliage_mode spatial clustering should produce much tighter meshlet AABBs (foliage avg_r={foliage_avg_r:.3} vs standard avg_r={standard_avg_r:.3})"
        );
    }

    #[test]
    fn test_foliage_mode_protects_near_lod_from_tiny_prune_error() {
        AsyncComputeTaskPool::get_or_init(TaskPool::default);

        const LEAF_COUNT: usize = 2000;
        let mut positions = Vec::with_capacity(LEAF_COUNT * 4);
        let mut normals = Vec::with_capacity(LEAF_COUNT * 4);
        let mut uvs = Vec::with_capacity(LEAF_COUNT * 4);
        let mut indices = Vec::with_capacity(LEAF_COUNT * 6);

        let mut seed: u32 = 987654321;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / ((1u32 << 24) as f32)
        };

        for i in 0..LEAF_COUNT {
            let cx = (next_f32() - 0.5) * 3.0;
            let cy = next_f32() * 3.0;
            let cz = (next_f32() - 0.5) * 3.0;
            let half = 0.06;
            let base = (i * 4) as u32;
            // Flat leaf blades tend to yield tiny planar QEM errors when pruned.
            positions.push([cx - half, cy, cz - half]);
            positions.push([cx + half, cy, cz - half]);
            positions.push([cx + half, cy, cz + half]);
            positions.push([cx - half, cy, cz + half]);

            let n = [0.0, 1.0, 0.0];
            normals.extend_from_slice(&[n, n, n, n]);
            uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
        mesh.insert_indices(Indices::U32(indices));

        let foliage = MeshletMesh::from_mesh_with_options(
            &mesh,
            MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
            None,
            MeshletMeshBuildOptions { foliage_mode: true },
        )
        .expect("foliage meshlet build should succeed");

        let parent_errors: Vec<f32> = foliage
            .meshlet_cull_data
            .iter()
            .filter(|c| c.aabb.error > 0.0)
            .map(|c| c.aabb.error)
            .collect();
        assert!(
            !parent_errors.is_empty(),
            "foliage_mode should generate parent LOD meshlets with positive error"
        );
        for err in parent_errors {
            assert!(
                err.is_finite() && err >= 0.004,
                "pruned/sloppy foliage parent LOD error {err} should be >= 0.004 to prevent premature close-range LOD switching"
            );
        }
    }
}
