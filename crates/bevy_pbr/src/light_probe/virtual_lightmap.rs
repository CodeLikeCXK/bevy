//! Surface tangent-plane spatial-hash Virtual Lightmap (VLM) runtime support.
//!
//! Stores offline-baked static surface irradiance (`RGB`, pre-divided by `PI`) and
//! stationary directional sun soft-shadow visibility (`A`, in `0..=1`) inside a compact
//! open-addressing hash table (`[key, compact_tile_idx]`) pointing into a hardware-filterable
//! `Rgba16Float` 2D atlas of `10x10` physical tiles (`8x8` logical texels + `1px` cross-tile
//! neighbor border for seamless single-tap hardware bilinear filtering).

use alloc::sync::Arc;
use bevy_app::{App, Plugin};
use bevy_asset::{AssetId, Handle};
use bevy_ecs::{
    resource::Resource,
    schedule::IntoScheduleConfigs,
    system::{Res, ResMut},
};
use bevy_image::Image;
use bevy_math::{UVec4, Vec2, Vec3, Vec4};
use bevy_render::{
    render_asset::{prepare_assets, RenderAssets},
    render_resource::{
        binding_types::{
            sampler, storage_buffer_read_only, storage_buffer_read_only_sized, texture_2d,
            texture_2d_array,
        },
        BindGroupLayoutEntryBuilder, BindingResource, Buffer, BufferDescriptor, BufferUsages,
        Sampler, SamplerBindingType, ShaderType, StorageBuffer, TextureSampleType, TextureView,
    },
    renderer::{RenderDevice, RenderQueue},
    texture::{FallbackImage, GpuImage},
    Extract, ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderSystems,
};

use crate::check_views_need_specialization;

/// Main-world resource controlling the active surface spatial-hash Virtual Lightmap.
#[derive(Resource, Clone)]
pub struct VirtualLightmap {
    /// Master toggle for runtime A/B comparison without unloading GPU data.
    pub enabled: bool,
    /// Multiplier applied to baked diffuse irradiance (`RGB`).
    pub intensity: f32,
    /// Blend strength of baked directional sun shadow mask (`A`, `0.0..=1.0`).
    pub sun_shadow_strength: f32,
    /// Normal secondary/primary axis ratio threshold where dual-axis blending begins (`0.0..=1.0`).
    pub direction_blend: f32,
    /// World distance (meters) from camera beyond which sampling switches from Level 0 to Level 1.
    pub level0_max_distance: f32,
    /// Physical size (meters) of a GI Level 0 texel.
    pub texel_size_min: f32,
    /// Number of baked GI spatial levels (`1..=3`).
    pub level_count: u32,
    /// GI hash table slot count (always a power of two).
    pub table_capacity: u32,
    /// Number of occupied GI tiles stored in the compact atlas.
    pub used_tile_count: u32,
    /// Maximum linear probing steps required for the GI hash table.
    pub search_count: u32,
    /// Number of `10x10` GI tiles packed along each row of `atlas_image`.
    pub tiles_per_row: u32,
    /// GI atlas width in pixels (`tiles_per_row * 10`).
    pub atlas_width: u32,
    /// GI atlas height in pixels (`tiles_per_col * 10`).
    pub atlas_height: u32,
    /// Physical size (meters) of a dedicated Sun Shadow Level 0 texel (`0.0` when disabled / v1).
    pub shadow_texel_size_min: f32,
    /// Number of dedicated Sun Shadow spatial levels (`1..=2`).
    pub shadow_level_count: u32,
    /// Dedicated Sun Shadow hash table slot count (`0` when disabled, otherwise power of two).
    pub shadow_table_capacity: u32,
    /// Number of occupied Sun Shadow tiles stored in `shadow_atlas_image`.
    pub shadow_used_tile_count: u32,
    /// Maximum linear probing steps required for the Sun Shadow hash table.
    pub shadow_search_count: u32,
    /// Number of `10x10` Sun Shadow tiles along each row of one `Texture2DArray` layer.
    pub shadow_tiles_per_row: u32,
    /// Total Sun Shadow tiles stored per `Texture2DArray` layer.
    pub shadow_tiles_per_layer: u32,
    /// Sun Shadow `Texture2DArray` layer width in pixels.
    pub shadow_atlas_width: u32,
    /// Sun Shadow `Texture2DArray` layer height in pixels.
    pub shadow_atlas_height: u32,
    /// Number of layers in `shadow_atlas_image`.
    pub shadow_atlas_layers: u32,
    /// Normalized world-space direction pointing toward the baked directional sun.
    pub sun_dir_to_light: Vec3,
    /// Concatenated open-addressing hash tables `[gi_table..., shadow_table...]`,
    /// where each entry is `[checksum_key, compact_tile_index]`.
    pub tile_table: Arc<[[u32; 2]]>,
    /// Hardware-filterable `Rgba16Float` 2D GI tile atlas.
    pub atlas_image: Handle<Image>,
    /// Hardware-filterable `R8Unorm` `Texture2DArray` Sun Shadow tile atlas.
    pub shadow_atlas_image: Handle<Image>,
    /// Hardware-filterable `Rgb10a2Unorm` 2D directional irradiance gradient atlas matching `atlas_image` UVs.
    pub gradient_atlas_image: Handle<Image>,
    /// True when `.vlm.bin` v3 directional irradiance gradients are present in `gradient_atlas_image`.
    pub has_directional_gradient: bool,
    /// Grazing-angle VLM LOD distance clamp (`cos_view` floor in `0.05..=1.0`, default `0.5`).
    pub level_angle: f32,
    /// Monotonic revision bumped whenever `tile_table` changes.
    pub revision: u64,
    /// Camera distance `[fade_start, fade_end]` (meters) for fading from near-field real-time
    /// directional sun shadows into VLM static shadows. Zero disables fading (`min(rt, vlm)`).
    pub near_rt_shadow_fade: Vec2,
    /// Multi-zone 2x2 sliding-window parameters `[split_x, split_z, zone_count, border_fade_m]`.
    pub zone_grid: Vec4,
    /// Primary zone XZ bounds `[min_x, min_z, max_x, max_z]` for Level 0 -> Level 1 border feathering.
    pub primary_bounds_xz: Vec4,
    /// Maximum camera distance (meters) for sampling `DirGI` gradient atlas (`<= 0.0` disables).
    pub dir_gi_max_distance: f32,
    /// Maximum camera distance (meters) for dual-axis VLM normal blending (`<= 0.0` disables).
    pub dual_axis_max_distance: f32,
    /// Normalized `eff_dist / level0_max_distance` fraction in `0.5..=0.98` where L0->L1 blending begins.
    pub level_blend_start: f32,
    /// True when the GI atlas uses `Rgb9e5Ufloat` with 2x2 quad sun visibility packed in tile table high 8 bits.
    pub packed_gi_rgb9e5: bool,
    /// Per-zone hash-table & atlas slice descriptors for up to 4 sliding-window zones.
    pub zones: [GpuVirtualLightmapZone; 4],
}

/// Per-zone VLM hash-table & Texture2DArray slice descriptor uploaded to GPU.
#[derive(Clone, Copy, ShaderType, Default, Debug)]
pub struct GpuVirtualLightmapZone {
    /// `[gi_table_offset, gi_table_mask, gi_search_count, gi_layer_offset]`
    pub gi_table: UVec4,
    /// `[gi_tiles_per_row, gi_tiles_per_layer, gi_tile_stride | (gi_core_size << 16), gi_tile_offset]`
    pub gi_atlas: UVec4,
    /// `[shd_table_offset, shd_table_mask, shd_search_count, shd_layer_offset]`
    pub shd_table: UVec4,
    /// `[shd_tiles_per_row, shd_tiles_per_layer, shd_tile_stride | (shd_core_size << 16), shd_tile_offset]`
    pub shd_atlas: UVec4,
    /// `[bounds_min_x, bounds_min_z, bounds_max_x, bounds_max_z]`
    pub bounds_xz: Vec4,
}

impl VirtualLightmap {
    pub fn is_valid(&self) -> bool {
        let is_multi_zone = self.zone_grid.z > 1.5;
        let shadow_ok = if self.shadow_used_tile_count == 0 {
            self.shadow_table_capacity == 0 || is_multi_zone
        } else {
            (is_multi_zone || (self.shadow_table_capacity > 0 && self.shadow_table_capacity.is_power_of_two()))
                && self.shadow_tiles_per_row > 0
                && self.shadow_tiles_per_layer > 0
                && self.shadow_atlas_width > 0
                && self.shadow_atlas_height > 0
                && self.shadow_atlas_layers > 0
        };
        let table_ok = if is_multi_zone {
            !self.tile_table.is_empty() && self.zones.iter().any(|z| z.gi_table.z > 0)
        } else {
            self.used_tile_count > 0
                && self.table_capacity > 0
                && self.table_capacity.is_power_of_two()
                && self.tile_table.len()
                    >= (self.table_capacity as usize) + (self.shadow_table_capacity as usize)
        };
        self.enabled
            && table_ok
            && shadow_ok
            && self.tiles_per_row > 0
            && self.atlas_width > 0
            && self.atlas_height > 0
    }
}

/// GPU uniform parameters matching `VirtualLightmapParams` in `mesh_view_types.wesl`.
#[derive(Clone, Copy, ShaderType, Default, Debug)]
pub struct GpuVirtualLightmapParams {
    pub texel_size_min: f32,
    pub level0_max_distance: f32,
    pub intensity: f32,
    pub sun_shadow_strength: f32,
    pub table_mask: u32,
    pub search_count: u32,
    pub tiles_per_row: u32,
    pub level_count: u32,
    pub inv_atlas_size: Vec2,
    pub direction_blend: f32,
    pub shadow_texel_size_min: f32,
    pub shadow_table_offset: u32,
    pub shadow_table_mask: u32,
    pub shadow_search_count: u32,
    pub shadow_tiles_per_row: u32,
    pub shadow_tiles_per_layer: u32,
    pub shadow_level_count: u32,
    pub shadow_inv_atlas_size: Vec2,
    pub sun_dir_and_has_shadow: Vec4,
    pub near_rt_shadow_fade: Vec4,
    pub zone_grid: Vec4,
    pub primary_bounds_xz: Vec4,
    pub quality_params: Vec4,
    pub zones: [GpuVirtualLightmapZone; 4],
}

#[derive(Resource, Default)]
pub(crate) struct ExtractedVirtualLightmap {
    pub valid: bool,
    pub params: GpuVirtualLightmapParams,
    pub tile_table: Option<Arc<[[u32; 2]]>>,
    pub atlas_image_id: Option<AssetId<Image>>,
    pub shadow_atlas_image_id: Option<AssetId<Image>>,
    pub gradient_atlas_image_id: Option<AssetId<Image>>,
    pub has_directional_gradient: bool,
    pub revision: u64,
}

/// Render-world GPU resources for the active [`VirtualLightmap`].
#[derive(Resource, Default)]
pub struct GpuVirtualLightmap {
    params_buffer: StorageBuffer<GpuVirtualLightmapParams>,
    tile_buffer: Option<Buffer>,
    uploaded_revision: u64,
    atlas_image_id: Option<AssetId<Image>>,
    shadow_atlas_image_id: Option<AssetId<Image>>,
    gradient_atlas_image_id: Option<AssetId<Image>>,
    ready: bool,
}

impl GpuVirtualLightmap {
    /// Returns `true` when the VLM uniform, hash table SSBO, and atlas GPU textures are all ready
    /// to be bound in `@group(1)` for the current frame.
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.ready
    }

    pub(crate) fn bindings<'a>(
        &'a self,
        images: &'a RenderAssets<GpuImage>,
        fallback_image: &'a FallbackImage,
    ) -> Option<(
        BindingResource<'a>,
        BindingResource<'a>,
        &'a TextureView,
        &'a Sampler,
        &'a TextureView,
        &'a TextureView,
    )> {
        if !self.ready {
            return None;
        }
        let params_binding = self.params_buffer.binding()?;
        let tile_buffer = self.tile_buffer.as_ref()?;
        let atlas_id = self.atlas_image_id?;
        let gpu_image = images.get(atlas_id)?;
        let shadow_atlas_id = self.shadow_atlas_image_id?;
        let shadow_gpu_image = images.get(shadow_atlas_id)?;
        let gradient_atlas_view = self
            .gradient_atlas_image_id
            .and_then(|id| images.get(id))
            .map_or(&fallback_image.d2.texture_view, |img| &img.texture_view);
        Some((
            params_binding,
            tile_buffer.as_entire_binding(),
            &gpu_image.texture_view,
            &gpu_image.sampler,
            &shadow_gpu_image.texture_view,
            gradient_atlas_view,
        ))
    }
}

pub(crate) fn get_bind_group_layout_entries() -> [BindGroupLayoutEntryBuilder; 6] {
    [
        storage_buffer_read_only::<GpuVirtualLightmapParams>(false),
        storage_buffer_read_only_sized(false, None),
        texture_2d_array(TextureSampleType::Float { filterable: true }),
        sampler(SamplerBindingType::Filtering),
        texture_2d_array(TextureSampleType::Float { filterable: true }),
        texture_2d(TextureSampleType::Float { filterable: true }),
    ]
}

pub struct VirtualLightmapPlugin;

impl Plugin for VirtualLightmapPlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .init_resource::<ExtractedVirtualLightmap>()
            .init_gpu_resource::<GpuVirtualLightmap>()
            .add_systems(ExtractSchedule, extract_virtual_lightmap)
            .add_systems(
                Render,
                prepare_virtual_lightmap
                    .in_set(RenderSystems::PrepareAssets)
                    .after(prepare_assets::<GpuImage>)
                    .before(check_views_need_specialization),
            );
    }
}

fn extract_virtual_lightmap(
    vlm: Extract<Option<Res<VirtualLightmap>>>,
    mut extracted: ResMut<ExtractedVirtualLightmap>,
) {
    let Some(vlm) = vlm.as_deref() else {
        extracted.valid = false;
        extracted.tile_table = None;
        extracted.atlas_image_id = None;
        extracted.shadow_atlas_image_id = None;
        extracted.gradient_atlas_image_id = None;
        extracted.has_directional_gradient = false;
        return;
    };

    if !vlm.is_valid() {
        extracted.valid = false;
        extracted.atlas_image_id = None;
        extracted.shadow_atlas_image_id = None;
        extracted.gradient_atlas_image_id = None;
        extracted.has_directional_gradient = false;
        return;
    }

    let has_shadow = vlm.shadow_used_tile_count > 0
        && (vlm.shadow_table_capacity > 0 || vlm.zones.iter().any(|z| z.shd_table.z > 0));
    let has_grad = vlm.has_directional_gradient;
    let sun_dir = vlm.sun_dir_to_light.normalize_or(Vec3::Y);
    let mut zones = vlm.zones;
    let zone_grid = if vlm.zone_grid.z > 0.5 {
        vlm.zone_grid
    } else {
        Vec4::new(0.0, 0.0, 1.0, 0.0)
    };
    if zones[0].gi_table.z == 0 && zone_grid.z <= 1.5 {
        zones[0] = GpuVirtualLightmapZone {
            gi_table: UVec4::new(
                0,
                vlm.table_capacity.saturating_sub(1),
                vlm.search_count.clamp(1, 256),
                0,
            ),
            gi_atlas: UVec4::new(vlm.tiles_per_row.max(1), u32::MAX / 2, 10 | (8 << 16), 0),
            shd_table: if has_shadow {
                UVec4::new(
                    vlm.table_capacity,
                    vlm.shadow_table_capacity.saturating_sub(1),
                    vlm.shadow_search_count.clamp(1, 256),
                    0,
                )
            } else {
                UVec4::ZERO
            },
            shd_atlas: UVec4::new(
                vlm.shadow_tiles_per_row.max(1),
                vlm.shadow_tiles_per_layer.max(1),
                10 | (8 << 16),
                0,
            ),
            bounds_xz: vlm.primary_bounds_xz,
        };
    }

    extracted.valid = true;
    extracted.params = GpuVirtualLightmapParams {
        texel_size_min: vlm.texel_size_min.max(1e-4),
        level0_max_distance: vlm.level0_max_distance.max(1.0),
        intensity: vlm.intensity.max(0.0),
        sun_shadow_strength: vlm.sun_shadow_strength.clamp(0.0, 1.0),
        table_mask: vlm.table_capacity.saturating_sub(1),
        search_count: vlm.search_count.clamp(1, 256),
        tiles_per_row: vlm.tiles_per_row.max(1),
        level_count: vlm.level_count.clamp(1, 4),
        inv_atlas_size: Vec2::new(1.0 / vlm.atlas_width as f32, 1.0 / vlm.atlas_height as f32),
        direction_blend: vlm.direction_blend.clamp(0.0, 0.99),
        shadow_texel_size_min: if has_shadow {
            vlm.shadow_texel_size_min.max(1e-4)
        } else {
            vlm.texel_size_min.max(1e-4)
        },
        shadow_table_offset: vlm.table_capacity,
        shadow_table_mask: if has_shadow {
            vlm.shadow_table_capacity.saturating_sub(1)
        } else {
            0
        },
        shadow_search_count: if has_shadow {
            vlm.shadow_search_count.clamp(1, 256)
        } else {
            0
        },
        shadow_tiles_per_row: vlm.shadow_tiles_per_row.max(1),
        shadow_tiles_per_layer: vlm.shadow_tiles_per_layer.max(1),
        shadow_level_count: if has_shadow {
            vlm.shadow_level_count.clamp(1, 4)
        } else {
            0
        },
        shadow_inv_atlas_size: if has_shadow {
            Vec2::new(
                1.0 / vlm.shadow_atlas_width as f32,
                1.0 / vlm.shadow_atlas_height as f32,
            )
        } else {
            Vec2::ONE
        },
        sun_dir_and_has_shadow: Vec4::new(
            sun_dir.x,
            sun_dir.y,
            sun_dir.z,
            if has_shadow { 1.0 } else { 0.0 },
        ),
        near_rt_shadow_fade: Vec4::new(
            vlm.near_rt_shadow_fade.x.max(0.0),
            vlm.near_rt_shadow_fade.y.max(0.0),
            vlm.level_angle.clamp(0.05, 1.0),
            if has_grad { 1.0 } else { 0.0 },
        ),
        zone_grid,
        primary_bounds_xz: vlm.primary_bounds_xz,
        quality_params: Vec4::new(
            if has_grad { vlm.dir_gi_max_distance.max(0.0) } else { 0.0 },
            vlm.dual_axis_max_distance.max(0.0),
            vlm.level_blend_start.clamp(0.5, 0.98),
            if vlm.packed_gi_rgb9e5 { 1.0 } else { 0.0 },
        ),
        zones,
    };
    extracted.atlas_image_id = Some(vlm.atlas_image.id());
    extracted.shadow_atlas_image_id = Some(vlm.shadow_atlas_image.id());
    extracted.gradient_atlas_image_id = has_grad.then(|| vlm.gradient_atlas_image.id());
    extracted.has_directional_gradient = has_grad;
    if extracted.revision != vlm.revision || extracted.tile_table.is_none() {
        extracted.tile_table = Some(Arc::clone(&vlm.tile_table));
        extracted.revision = vlm.revision;
    }
}

fn prepare_virtual_lightmap(
    extracted: Res<ExtractedVirtualLightmap>,
    images: Res<RenderAssets<GpuImage>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut gpu_vlm: ResMut<GpuVirtualLightmap>,
) {
    if !extracted.valid {
        gpu_vlm.ready = false;
        gpu_vlm.atlas_image_id = None;
        gpu_vlm.shadow_atlas_image_id = None;
        gpu_vlm.gradient_atlas_image_id = None;
        return;
    }

    let (Some(atlas_id), Some(shadow_atlas_id)) =
        (extracted.atlas_image_id, extracted.shadow_atlas_image_id)
    else {
        gpu_vlm.ready = false;
        gpu_vlm.atlas_image_id = None;
        gpu_vlm.shadow_atlas_image_id = None;
        gpu_vlm.gradient_atlas_image_id = None;
        return;
    };

    let grad_ready = !extracted.has_directional_gradient
        || extracted
            .gradient_atlas_image_id
            .is_some_and(|id| images.get(id).is_some());
    if images.get(atlas_id).is_none() || images.get(shadow_atlas_id).is_none() || !grad_ready {
        gpu_vlm.ready = false;
        gpu_vlm.atlas_image_id = Some(atlas_id);
        gpu_vlm.shadow_atlas_image_id = Some(shadow_atlas_id);
        gpu_vlm.gradient_atlas_image_id = extracted.gradient_atlas_image_id;
        return;
    }

    gpu_vlm.params_buffer.set(extracted.params);
    gpu_vlm
        .params_buffer
        .write_buffer(&render_device, &render_queue);

    if (gpu_vlm.tile_buffer.is_none() || gpu_vlm.uploaded_revision != extracted.revision)
        && let Some(ref table) = extracted.tile_table
    {
        let byte_data: &[u8] = bytemuck::cast_slice(table);
        let buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("virtual_lightmap_tile_table"),
            size: byte_data.len().max(8) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        render_queue.write_buffer(&buffer, 0, byte_data);
        gpu_vlm.tile_buffer = Some(buffer);
        gpu_vlm.uploaded_revision = extracted.revision;
    }

    gpu_vlm.atlas_image_id = Some(atlas_id);
    gpu_vlm.shadow_atlas_image_id = Some(shadow_atlas_id);
    gpu_vlm.gradient_atlas_image_id = extracted.gradient_atlas_image_id;
    gpu_vlm.ready = gpu_vlm.params_buffer.binding().is_some() && gpu_vlm.tile_buffer.is_some();
}
