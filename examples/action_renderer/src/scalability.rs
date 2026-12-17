//! 两轴正交可缩放性框架（Hardware Quality × Scene Scale）与瓶颈感知运行期调度器（Governor）
//!
//! 职责：
//! 1. 启动时探测物理内存并统计 `.meshlet_scene.json` 规模（Compact / Standard / Massive）；
//! 2. 将硬件性能预算与场景规模正交组合，生成各管线模块的最优默认参数，并允许 CLI 显式逐项覆盖；
//! 3. 运行期在 `AutoMeshletLod` 试探失效时自动识别 Pixel-Bound 瓶颈，优先回退几何精度、收紧 VLM 采样与 DRS。

use bevy::{light::ShadowFilteringMethod, prelude::*};

use crate::streaming::FarMaterialMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityPreset {
    Auto,
    Low,
    Medium,
    High,
    Ultra,
}

impl QualityPreset {
    pub fn from_cli_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" => Self::Low,
            "medium" | "med" => Self::Medium,
            "high" => Self::High,
            "ultra" => Self::Ultra,
            _ => Self::Auto,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Low => "Low",
            Self::Medium => "Med",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowFilterChoice {
    Auto,
    Hardware2x2,
    Gaussian,
    Temporal,
}

impl ShadowFilterChoice {
    pub fn from_cli_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hardware2x2" | "hw2x2" | "pcf" | "fast" => Self::Hardware2x2,
            "gaussian" | "gauss" => Self::Gaussian,
            "temporal" | "temp" => Self::Temporal,
            _ => Self::Auto,
        }
    }

    pub fn to_bevy(self) -> ShadowFilteringMethod {
        match self {
            Self::Hardware2x2 | Self::Auto => ShadowFilteringMethod::Hardware2x2,
            Self::Gaussian => ShadowFilteringMethod::Gaussian,
            Self::Temporal => ShadowFilteringMethod::Temporal,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Hardware2x2 | Self::Auto => "HW2x2",
            Self::Gaussian => "Gauss",
            Self::Temporal => "Temp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneScaleTier {
    Compact,
    Standard,
    Massive,
}

impl SceneScaleTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Compact => "Compact",
            Self::Standard => "Standard",
            Self::Massive => "Massive",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SceneScaleStats {
    pub meshlet_instance_count: usize,
    pub mesh3d_instance_count: usize,
    pub material_count: usize,
    pub lighting_zone_count: usize,
    pub has_proxies: bool,
    pub estimated_meshlet_disk_bytes: u64,
    pub has_hlod: bool,
    pub hlod_cluster_count: usize,
}

#[cfg(windows)]
pub fn detect_total_ram_mb() -> u64 {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status as *mut MemoryStatusEx) };
    if ok != 0 && status.ull_total_phys > 0 {
        (status.ull_total_phys / (1024 * 1024)).max(1024)
    } else {
        16384
    }
}

#[cfg(not(windows))]
pub fn detect_total_ram_mb() -> u64 {
    16384
}

pub fn classify_scene_scale(stats: &SceneScaleStats) -> SceneScaleTier {
    if stats.meshlet_instance_count >= 2500
        || stats.material_count >= 300
        || stats.lighting_zone_count >= 4
        || (stats.has_proxies && stats.meshlet_instance_count >= 800)
    {
        SceneScaleTier::Massive
    } else if stats.meshlet_instance_count <= 500
        && stats.material_count <= 100
        && !stats.has_proxies
        && stats.lighting_zone_count <= 1
        && stats.estimated_meshlet_disk_bytes <= 512 * 1024 * 1024
    {
        SceneScaleTier::Compact
    } else {
        SceneScaleTier::Standard
    }
}

#[derive(Resource, Debug, Clone)]
pub struct ResolvedScalability {
    pub requested_quality: QualityPreset,
    pub effective_quality: QualityPreset,
    pub scene_scale: SceneScaleTier,
    pub total_ram_mb: u64,
    pub target_fps: f32,
    pub internal_width: u32,
    pub internal_height: u32,
    pub anisotropy_clamp: u16,
    pub shadow_filter: ShadowFilterChoice,
    pub shadow_size: usize,
    pub runtime_tex_max_size: u32,
    pub foliage_alpha_mask: bool,
    pub no_streaming: bool,
    pub far_material_mode: FarMaterialMode,
    pub far_material_distance: f32,
    pub color_material_distance: f32,
    pub gpu_reserve_mb: u32,
    pub meshlet_budget_mb: u64,
    pub detail_budget_mb: u64,
    pub detail_distance: f32,
    pub detail_unload_distance: f32,
    pub landmark_load_distance: f32,
    pub arch_load_distance: f32,
    pub prop_load_distance: f32,
    pub small_load_distance: f32,
    pub foliage_near_distance: f32,
    pub foliage_far_distance: f32,
    pub vlm_level0_distance: f32,
    pub vlm_dir_gi_max_distance: f32,
    pub vlm_dual_axis_max_distance: f32,
    pub vlm_level_blend_start: f32,
    pub meshlet_lod_error: f32,
    pub meshlet_lod_far_error: f32,
    pub auto_lod_max_near: f32,
    pub auto_lod_max_far: f32,
    pub vlm_intensity: f32,
    pub mesh3d_lod_scale: f32,
    pub max_mesh3d_tris: usize,
}

pub fn resolve_scalability(
    requested_quality: QualityPreset,
    total_ram_mb: u64,
    stats: &SceneScaleStats,
    vlm_active: bool,
    static_rt_shadows: bool,
) -> ResolvedScalability {
    let scene_scale = classify_scene_scale(stats);
    let effective_quality = match requested_quality {
        QualityPreset::Auto => {
            if total_ram_mb <= 18_000 {
                match scene_scale {
                    SceneScaleTier::Compact | SceneScaleTier::Standard => QualityPreset::Medium,
                    SceneScaleTier::Massive => QualityPreset::Low,
                }
            } else {
                match scene_scale {
                    SceneScaleTier::Compact | SceneScaleTier::Standard => QualityPreset::High,
                    SceneScaleTier::Massive => QualityPreset::Medium,
                }
            }
        }
        explicit => explicit,
    };

    let disk_mb = ((stats.estimated_meshlet_disk_bytes + (1024 * 1024 - 1)) / (1024 * 1024)).max(64);
    let compact_gpu_reserve_mb = ((disk_mb * 20 / 10).clamp(512, 1024)) as u32;

    let mut out = match (scene_scale, effective_quality) {
        // Sponza 等中小规模场景 + 中档（8cx Gen 3 60fps 黄金甜点档）
        (SceneScaleTier::Compact, QualityPreset::Medium) => ResolvedScalability {
            requested_quality,
            effective_quality,
            scene_scale,
            total_ram_mb,
            target_fps: 60.0,
            internal_width: 960,
            internal_height: 540,
            anisotropy_clamp: 2,
            shadow_filter: ShadowFilterChoice::Hardware2x2,
            shadow_size: 512,
            runtime_tex_max_size: 0,
            foliage_alpha_mask: true,
            no_streaming: true,
            far_material_mode: FarMaterialMode::Full,
            far_material_distance: 200.0,
            color_material_distance: 400.0,
            gpu_reserve_mb: compact_gpu_reserve_mb,
            meshlet_budget_mb: 0,
            detail_budget_mb: 0,
            detail_distance: 24.0,
            detail_unload_distance: 36.0,
            landmark_load_distance: 180.0,
            arch_load_distance: 120.0,
            prop_load_distance: 60.0,
            small_load_distance: 40.0,
            foliage_near_distance: 45.0,
            foliage_far_distance: 75.0,
            vlm_level0_distance: 8.0,
            vlm_dir_gi_max_distance: 10.0,
            vlm_dual_axis_max_distance: 6.0,
            vlm_level_blend_start: 0.86,
            meshlet_lod_error: 0.30,
            meshlet_lod_far_error: 1.80,
            auto_lod_max_near: 0.80,
            auto_lod_max_far: 2.80,
            vlm_intensity: 1.0,
            mesh3d_lod_scale: 1.0,
            max_mesh3d_tris: 0,
        },
        (SceneScaleTier::Compact, QualityPreset::Low) => ResolvedScalability {
            requested_quality,
            effective_quality,
            scene_scale,
            total_ram_mb,
            target_fps: 60.0,
            internal_width: 960,
            internal_height: 540,
            anisotropy_clamp: 1,
            shadow_filter: ShadowFilterChoice::Hardware2x2,
            shadow_size: 512,
            runtime_tex_max_size: 512,
            foliage_alpha_mask: true,
            no_streaming: true,
            far_material_mode: FarMaterialMode::Full,
            far_material_distance: 200.0,
            color_material_distance: 400.0,
            gpu_reserve_mb: compact_gpu_reserve_mb,
            meshlet_budget_mb: 0,
            detail_budget_mb: 0,
            detail_distance: 18.0,
            detail_unload_distance: 28.0,
            landmark_load_distance: 180.0,
            arch_load_distance: 120.0,
            prop_load_distance: 50.0,
            small_load_distance: 30.0,
            foliage_near_distance: 30.0,
            foliage_far_distance: 50.0,
            vlm_level0_distance: 6.0,
            vlm_dir_gi_max_distance: 0.0,
            vlm_dual_axis_max_distance: 0.0,
            vlm_level_blend_start: 0.90,
            meshlet_lod_error: 0.45,
            meshlet_lod_far_error: 2.20,
            auto_lod_max_near: 1.10,
            auto_lod_max_far: 3.40,
            vlm_intensity: 1.0,
            mesh3d_lod_scale: 0.75,
            max_mesh3d_tris: 0,
        },
        (SceneScaleTier::Compact, QualityPreset::High | QualityPreset::Ultra) => ResolvedScalability {
            requested_quality,
            effective_quality,
            scene_scale,
            total_ram_mb,
            target_fps: 60.0,
            internal_width: 0,
            internal_height: 0,
            anisotropy_clamp: 4,
            shadow_filter: if vlm_active && !static_rt_shadows {
                ShadowFilterChoice::Hardware2x2
            } else {
                ShadowFilterChoice::Gaussian
            },
            shadow_size: 1024,
            runtime_tex_max_size: 0,
            foliage_alpha_mask: false,
            no_streaming: true,
            far_material_mode: FarMaterialMode::Full,
            far_material_distance: 250.0,
            color_material_distance: 500.0,
            gpu_reserve_mb: compact_gpu_reserve_mb,
            meshlet_budget_mb: 0,
            detail_budget_mb: 0,
            detail_distance: 36.0,
            detail_unload_distance: 50.0,
            landmark_load_distance: 220.0,
            arch_load_distance: 160.0,
            prop_load_distance: 80.0,
            small_load_distance: 50.0,
            foliage_near_distance: 60.0,
            foliage_far_distance: 90.0,
            vlm_level0_distance: 15.0,
            vlm_dir_gi_max_distance: 18.0,
            vlm_dual_axis_max_distance: 12.0,
            vlm_level_blend_start: 0.80,
            meshlet_lod_error: 0.20,
            meshlet_lod_far_error: 1.40,
            auto_lod_max_near: 0.65,
            auto_lod_max_far: 2.20,
            vlm_intensity: 1.0,
            mesh3d_lod_scale: 1.0,
            max_mesh3d_tris: 0,
        },
        // FullZorah 等超大规模场景 + 低档（16GB 统一内存防爆红线档）
        (SceneScaleTier::Massive, QualityPreset::Low) => ResolvedScalability {
            requested_quality,
            effective_quality,
            scene_scale,
            total_ram_mb,
            target_fps: 32.0,
            internal_width: 960,
            internal_height: 540,
            anisotropy_clamp: 1,
            shadow_filter: ShadowFilterChoice::Hardware2x2,
            shadow_size: 512,
            runtime_tex_max_size: 512,
            foliage_alpha_mask: true,
            no_streaming: false,
            far_material_mode: FarMaterialMode::AlbedoOnly,
            far_material_distance: 35.0,
            color_material_distance: 105.0,
            gpu_reserve_mb: 2200,
            meshlet_budget_mb: 820,
            detail_budget_mb: 450,
            detail_distance: 18.0,
            detail_unload_distance: 28.0,
            landmark_load_distance: 180.0,
            arch_load_distance: 105.0,
            prop_load_distance: 20.0,
            small_load_distance: 10.0,
            foliage_near_distance: 9.0,
            foliage_far_distance: 19.0,
            vlm_level0_distance: 7.0,
            vlm_dir_gi_max_distance: 6.0,
            vlm_dual_axis_max_distance: 5.0,
            vlm_level_blend_start: 0.88,
            meshlet_lod_error: 0.35,
            meshlet_lod_far_error: 2.20,
            auto_lod_max_near: 0.75,
            auto_lod_max_far: 2.80,
            vlm_intensity: 1.45,
            mesh3d_lod_scale: 0.55,
            max_mesh3d_tris: 750_000,
        },
        (SceneScaleTier::Massive, QualityPreset::Medium) => ResolvedScalability {
            requested_quality,
            effective_quality,
            scene_scale,
            total_ram_mb,
            target_fps: 36.0,
            internal_width: 960,
            internal_height: 540,
            anisotropy_clamp: 2,
            shadow_filter: ShadowFilterChoice::Hardware2x2,
            shadow_size: 512,
            runtime_tex_max_size: 512,
            foliage_alpha_mask: true,
            no_streaming: false,
            far_material_mode: FarMaterialMode::AlbedoOnly,
            far_material_distance: 55.0,
            color_material_distance: 120.0,
            gpu_reserve_mb: 2750,
            meshlet_budget_mb: 1024,
            detail_budget_mb: 550,
            detail_distance: 20.0,
            detail_unload_distance: 32.0,
            landmark_load_distance: 200.0,
            arch_load_distance: 120.0,
            prop_load_distance: 26.0,
            small_load_distance: 14.0,
            foliage_near_distance: 12.0,
            foliage_far_distance: 24.0,
            vlm_level0_distance: 10.0,
            vlm_dir_gi_max_distance: 10.0,
            vlm_dual_axis_max_distance: 6.0,
            vlm_level_blend_start: 0.86,
            meshlet_lod_error: 0.25,
            meshlet_lod_far_error: 2.00,
            auto_lod_max_near: 0.65,
            auto_lod_max_far: 2.40,
            vlm_intensity: 1.45,
            mesh3d_lod_scale: 0.75,
            max_mesh3d_tris: 900_000,
        },
        (SceneScaleTier::Massive, QualityPreset::High | QualityPreset::Ultra) => ResolvedScalability {
            requested_quality,
            effective_quality,
            scene_scale,
            total_ram_mb,
            target_fps: 60.0,
            internal_width: 0,
            internal_height: 0,
            anisotropy_clamp: 4,
            shadow_filter: if vlm_active && !static_rt_shadows {
                ShadowFilterChoice::Hardware2x2
            } else {
                ShadowFilterChoice::Gaussian
            },
            shadow_size: 1024,
            runtime_tex_max_size: 0,
            foliage_alpha_mask: false,
            no_streaming: false,
            far_material_mode: FarMaterialMode::Full,
            far_material_distance: 90.0,
            color_material_distance: 180.0,
            gpu_reserve_mb: 4200,
            meshlet_budget_mb: 1600,
            detail_budget_mb: 800,
            detail_distance: 28.0,
            detail_unload_distance: 42.0,
            landmark_load_distance: 260.0,
            arch_load_distance: 160.0,
            prop_load_distance: 42.0,
            small_load_distance: 22.0,
            foliage_near_distance: 18.0,
            foliage_far_distance: 32.0,
            vlm_level0_distance: 15.0,
            vlm_dir_gi_max_distance: 18.0,
            vlm_dual_axis_max_distance: 12.0,
            vlm_level_blend_start: 0.80,
            meshlet_lod_error: 0.20,
            meshlet_lod_far_error: 1.50,
            auto_lod_max_near: 0.55,
            auto_lod_max_far: 2.00,
            vlm_intensity: 1.0,
            mesh3d_lod_scale: 1.0,
            max_mesh3d_tris: 0,
        },
        // Standard 常规动作游戏关卡
        (SceneScaleTier::Standard, QualityPreset::Low) => ResolvedScalability {
            requested_quality,
            effective_quality,
            scene_scale,
            total_ram_mb,
            target_fps: 60.0,
            internal_width: 960,
            internal_height: 540,
            anisotropy_clamp: 1,
            shadow_filter: ShadowFilterChoice::Hardware2x2,
            shadow_size: 512,
            runtime_tex_max_size: 512,
            foliage_alpha_mask: true,
            no_streaming: false,
            far_material_mode: FarMaterialMode::AlbedoOnly,
            far_material_distance: 45.0,
            color_material_distance: 90.0,
            gpu_reserve_mb: 1360,
            meshlet_budget_mb: 520,
            detail_budget_mb: 256,
            detail_distance: 16.0,
            detail_unload_distance: 26.0,
            landmark_load_distance: 150.0,
            arch_load_distance: 85.0,
            prop_load_distance: 28.0,
            small_load_distance: 14.0,
            foliage_near_distance: 14.0,
            foliage_far_distance: 24.0,
            vlm_level0_distance: 7.0,
            vlm_dir_gi_max_distance: 0.0,
            vlm_dual_axis_max_distance: 0.0,
            vlm_level_blend_start: 0.88,
            meshlet_lod_error: 0.40,
            meshlet_lod_far_error: 2.20,
            auto_lod_max_near: 1.00,
            auto_lod_max_far: 3.20,
            vlm_intensity: 1.0,
            mesh3d_lod_scale: 0.65,
            max_mesh3d_tris: 400_000,
        },
        (SceneScaleTier::Standard, QualityPreset::Medium) => ResolvedScalability {
            requested_quality,
            effective_quality,
            scene_scale,
            total_ram_mb,
            target_fps: 60.0,
            internal_width: 960,
            internal_height: 540,
            anisotropy_clamp: 2,
            shadow_filter: ShadowFilterChoice::Hardware2x2,
            shadow_size: 512,
            runtime_tex_max_size: 512,
            foliage_alpha_mask: true,
            no_streaming: false,
            far_material_mode: FarMaterialMode::AlbedoOnly,
            far_material_distance: 55.0,
            color_material_distance: 110.0,
            gpu_reserve_mb: 1800,
            meshlet_budget_mb: 680,
            detail_budget_mb: 340,
            detail_distance: 22.0,
            detail_unload_distance: 32.0,
            landmark_load_distance: 180.0,
            arch_load_distance: 100.0,
            prop_load_distance: 38.0,
            small_load_distance: 20.0,
            foliage_near_distance: 18.0,
            foliage_far_distance: 28.0,
            vlm_level0_distance: 10.0,
            vlm_dir_gi_max_distance: 10.0,
            vlm_dual_axis_max_distance: 6.0,
            vlm_level_blend_start: 0.86,
            meshlet_lod_error: 0.30,
            meshlet_lod_far_error: 1.80,
            auto_lod_max_near: 0.85,
            auto_lod_max_far: 2.80,
            vlm_intensity: 1.0,
            mesh3d_lod_scale: 0.85,
            max_mesh3d_tris: 0,
        },
        (SceneScaleTier::Standard, QualityPreset::High | QualityPreset::Ultra) => ResolvedScalability {
            requested_quality,
            effective_quality,
            scene_scale,
            total_ram_mb,
            target_fps: 60.0,
            internal_width: 0,
            internal_height: 0,
            anisotropy_clamp: 4,
            shadow_filter: if vlm_active && !static_rt_shadows {
                ShadowFilterChoice::Hardware2x2
            } else {
                ShadowFilterChoice::Gaussian
            },
            shadow_size: 1024,
            runtime_tex_max_size: 0,
            foliage_alpha_mask: false,
            no_streaming: false,
            far_material_mode: FarMaterialMode::Full,
            far_material_distance: 80.0,
            color_material_distance: 160.0,
            gpu_reserve_mb: 3150,
            meshlet_budget_mb: 1200,
            detail_budget_mb: 600,
            detail_distance: 28.0,
            detail_unload_distance: 42.0,
            landmark_load_distance: 220.0,
            arch_load_distance: 130.0,
            prop_load_distance: 50.0,
            small_load_distance: 28.0,
            foliage_near_distance: 24.0,
            foliage_far_distance: 40.0,
            vlm_level0_distance: 15.0,
            vlm_dir_gi_max_distance: 18.0,
            vlm_dual_axis_max_distance: 12.0,
            vlm_level_blend_start: 0.80,
            meshlet_lod_error: 0.25,
            meshlet_lod_far_error: 1.50,
            auto_lod_max_near: 0.65,
            auto_lod_max_far: 2.20,
            vlm_intensity: 1.0,
            mesh3d_lod_scale: 1.0,
            max_mesh3d_tris: 0,
        },
        // Auto 已提前归一，理论上不会命中
        (_, QualityPreset::Auto) => unreachable!(),
    };

    if effective_quality == QualityPreset::Ultra {
        out.anisotropy_clamp = 8;
        out.shadow_size = 2048;
        out.vlm_dir_gi_max_distance = 24.0;
        out.vlm_dual_axis_max_distance = 16.0;
    }

    if !stats.has_proxies {
        out.detail_budget_mb = 0;
    }

    if !out.no_streaming && out.meshlet_budget_mb > 0 {
        let needed_disk_mb = out.meshlet_budget_mb.saturating_add(out.detail_budget_mb);
        let min_reserve_mb = ((needed_disk_mb * 100).div_ceil(58)) as u32;
        if out.gpu_reserve_mb < min_reserve_mb {
            out.gpu_reserve_mb = min_reserve_mb;
        }
    }

    // 若场景携带离线合并 HLOD，远景由 15~40MB 常驻 Mesh3d HLOD 接管，近中景建筑加载半径自动收敛以解放 70%+ Meshlet Base 预算
    if stats.has_hlod && !out.no_streaming {
        match (scene_scale, effective_quality) {
            (SceneScaleTier::Massive, QualityPreset::Low) => {
                out.landmark_load_distance = 54.0;
                out.arch_load_distance = 48.0;
                out.far_material_distance = 32.0;
                out.color_material_distance = 58.0;
            }
            (SceneScaleTier::Massive, QualityPreset::Medium) => {
                out.landmark_load_distance = 64.0;
                out.arch_load_distance = 56.0;
            }
            (SceneScaleTier::Standard, QualityPreset::Low) => {
                out.landmark_load_distance = 64.0;
                out.arch_load_distance = 56.0;
            }
            (SceneScaleTier::Standard, QualityPreset::Medium) => {
                out.landmark_load_distance = 76.0;
                out.arch_load_distance = 64.0;
            }
            _ => {}
        }
    }

    if !vlm_active {
        out.shadow_size = out.shadow_size.max(1024);
        if requested_quality == QualityPreset::Auto && effective_quality != QualityPreset::Low {
            out.shadow_filter = ShadowFilterChoice::Gaussian;
        }
    }

    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BottleneckKind {
    #[default]
    Balanced,
    GeometryBound,
    PixelBound,
}

impl BottleneckKind {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Balanced => "Bal",
            Self::GeometryBound => "Geo",
            Self::PixelBound => "Px",
        }
    }
}

/// 瓶颈感知动态调控器：通过「LOD 试探 -> 观测帧时改善幅度」区分 GeometryBound 与 PixelBound。
#[derive(Resource, Debug, Clone)]
pub struct ScalabilityGovernor {
    pub bottleneck: BottleneckKind,
    /// VLM 运行期分级：0=基准, 1=距离减半, 2=关闭 DirGI/DualAxis
    pub vlm_tier: u8,
    pub base_dir_gi_dist: f32,
    pub base_dual_axis_dist: f32,
    pub probe_active: bool,
    pub probe_start_ms: f32,
    pub probe_elapsed_secs: f32,
    pub pixel_relief_secs: f32,
    pub recovery_secs: f32,
    pub manual_vlm_override: bool,
}

impl Default for ScalabilityGovernor {
    fn default() -> Self {
        Self {
            bottleneck: BottleneckKind::Balanced,
            vlm_tier: 0,
            base_dir_gi_dist: 10.0,
            base_dual_axis_dist: 6.0,
            probe_active: false,
            probe_start_ms: 0.0,
            probe_elapsed_secs: 0.0,
            pixel_relief_secs: 0.0,
            recovery_secs: 0.0,
            manual_vlm_override: false,
        }
    }
}

impl ScalabilityGovernor {
    pub fn new(base_dir_gi_dist: f32, base_dual_axis_dist: f32) -> Self {
        Self {
            base_dir_gi_dist: base_dir_gi_dist.max(0.0),
            base_dual_axis_dist: base_dual_axis_dist.max(0.0),
            ..default()
        }
    }

    pub fn effective_vlm_distances(&self) -> (f32, f32) {
        match self.vlm_tier {
            0 => (self.base_dir_gi_dist, self.base_dual_axis_dist),
            1 => (
                (self.base_dir_gi_dist * 0.5).max(0.0),
                (self.base_dual_axis_dist * 0.5).max(0.0),
            ),
            _ => (0.0, 0.0),
        }
    }

    /// 当 AutoLOD 已显著放宽但帧率仍不达标时，用 1.0 秒窗口检测放宽几何是否真正带来 >= 5% 帧时改善；
    /// 若改善不足 5%，判定为 `PixelBound` 并返回 `Some(true)`（需升级像素降载档位）。
    pub fn update_probe(&mut self, dt: f32, frame_ms: f32, target_ms: f32, lod_scale: f32) -> bool {
        if frame_ms <= target_ms * 1.06 {
            self.probe_active = false;
            self.probe_elapsed_secs = 0.0;
            self.pixel_relief_secs = 0.0;
            if frame_ms < target_ms * 0.85 {
                self.recovery_secs += dt;
                if self.recovery_secs >= 2.5 {
                    self.recovery_secs = 0.0;
                    if self.vlm_tier > 0 && !self.manual_vlm_override {
                        self.vlm_tier -= 1;
                    }
                    if self.vlm_tier == 0 {
                        self.bottleneck = BottleneckKind::Balanced;
                    }
                    return true;
                }
            } else {
                self.recovery_secs = (self.recovery_secs - dt).max(0.0);
            }
            return false;
        }

        self.recovery_secs = 0.0;
        if self.bottleneck == BottleneckKind::PixelBound {
            self.pixel_relief_secs += dt;
            if !self.manual_vlm_override && self.vlm_tier < 2 && self.pixel_relief_secs >= 2.0 {
                self.vlm_tier += 1;
                self.pixel_relief_secs = 0.0;
                return true;
            }
            if self.pixel_relief_secs >= 5.0
                || (self.pixel_relief_secs >= 2.0
                    && self.probe_start_ms > 1.0
                    && frame_ms > self.probe_start_ms * 1.25)
            {
                self.bottleneck = BottleneckKind::Balanced;
                self.pixel_relief_secs = 0.0;
                self.probe_active = false;
                self.probe_elapsed_secs = 0.0;
            }
            return false;
        }

        self.pixel_relief_secs = 0.0;
        if lod_scale < 1.55 {
            self.probe_active = false;
            self.probe_elapsed_secs = 0.0;
            return false;
        }

        if !self.probe_active {
            self.probe_active = true;
            self.probe_start_ms = frame_ms;
            self.probe_elapsed_secs = 0.0;
            return false;
        }

        self.probe_elapsed_secs += dt;
        if self.probe_elapsed_secs < 1.0 {
            return false;
        }

        let improvement = (self.probe_start_ms - frame_ms) / self.probe_start_ms.max(1e-3);
        self.probe_active = false;
        self.probe_elapsed_secs = 0.0;

        if improvement < 0.05 {
            self.bottleneck = BottleneckKind::PixelBound;
            if !self.manual_vlm_override && self.vlm_tier < 2 {
                self.vlm_tier += 1;
                return true;
            }
        } else {
            self.bottleneck = BottleneckKind::GeometryBound;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sponza_stats() -> SceneScaleStats {
        SceneScaleStats {
            meshlet_instance_count: 161,
            mesh3d_instance_count: 12,
            material_count: 37,
            lighting_zone_count: 0,
            has_proxies: false,
            estimated_meshlet_disk_bytes: 262 * 1024 * 1024,
            has_hlod: false,
            hlod_cluster_count: 0,
        }
    }

    fn zorah_stats() -> SceneScaleStats {
        SceneScaleStats {
            meshlet_instance_count: 14_500,
            mesh3d_instance_count: 942,
            material_count: 1487,
            lighting_zone_count: 28,
            has_proxies: true,
            estimated_meshlet_disk_bytes: 2400 * 1024 * 1024,
            has_hlod: false,
            hlod_cluster_count: 0,
        }
    }

    #[test]
    fn test_classify_scene_scale() {
        assert_eq!(classify_scene_scale(&sponza_stats()), SceneScaleTier::Compact);
        assert_eq!(classify_scene_scale(&zorah_stats()), SceneScaleTier::Massive);
        let std_stats = SceneScaleStats {
            meshlet_instance_count: 900,
            mesh3d_instance_count: 80,
            material_count: 140,
            lighting_zone_count: 1,
            has_proxies: false,
            estimated_meshlet_disk_bytes: 400 * 1024 * 1024,
            has_hlod: false,
            hlod_cluster_count: 0,
        };
        assert_eq!(classify_scene_scale(&std_stats), SceneScaleTier::Standard);
    }

    #[test]
    fn test_auto_quality_on_16gb_vs_32gb() {
        let s16 = resolve_scalability(QualityPreset::Auto, 16_384, &sponza_stats(), true, false);
        assert_eq!(s16.effective_quality, QualityPreset::Medium);
        assert_eq!(s16.scene_scale, SceneScaleTier::Compact);
        assert!(s16.no_streaming);
        assert_eq!(s16.target_fps, 60.0);
        assert_eq!(s16.internal_width, 960);
        assert_eq!(s16.meshlet_budget_mb, 0);
        assert_eq!(s16.detail_budget_mb, 0);
        assert!(s16.gpu_reserve_mb >= 512);

        let z16 = resolve_scalability(QualityPreset::Auto, 16_384, &zorah_stats(), true, false);
        assert_eq!(z16.effective_quality, QualityPreset::Low);
        assert_eq!(z16.scene_scale, SceneScaleTier::Massive);
        assert!(!z16.no_streaming);
        assert_eq!(z16.gpu_reserve_mb, 2200);
        assert_eq!(z16.meshlet_budget_mb, 820);
        assert_eq!(z16.detail_budget_mb, 450);
        assert_eq!(z16.runtime_tex_max_size, 512);

        let s32 = resolve_scalability(QualityPreset::Auto, 32_768, &sponza_stats(), true, false);
        assert_eq!(s32.effective_quality, QualityPreset::High);
        assert_eq!(s32.internal_width, 0);

        let z32 = resolve_scalability(QualityPreset::Auto, 32_768, &zorah_stats(), true, false);
        assert_eq!(z32.effective_quality, QualityPreset::Medium);
    }

    #[test]
    fn test_governor_detects_pixel_bound_when_lod_probe_fails() {
        let mut gov = ScalabilityGovernor::new(10.0, 6.0);
        assert!(!gov.update_probe(0.4, 20.0, 16.67, 1.7));
        assert!(gov.probe_active);
        // 1.1 秒后帧时仅从 20.0 -> 19.6ms (< 5% 改善)，判定 PixelBound 并降级 VLM tier 0 -> 1
        let changed = gov.update_probe(1.1, 19.6, 16.67, 1.8);
        assert!(changed);
        assert_eq!(gov.bottleneck, BottleneckKind::PixelBound);
        assert_eq!(gov.vlm_tier, 1);
        assert_eq!(gov.effective_vlm_distances(), (5.0, 3.0));
    }

    #[test]
    fn test_all_streaming_presets_preserve_full_base_and_detail_budgets() {
        let stats = zorah_stats();
        for quality in [
            QualityPreset::Low,
            QualityPreset::Medium,
            QualityPreset::High,
            QualityPreset::Ultra,
        ] {
            for (ram, expected_scale) in [
                (16_384, SceneScaleTier::Massive),
                (32_768, SceneScaleTier::Massive),
            ] {
                let resolved = resolve_scalability(quality, ram, &stats, true, false);
                assert_eq!(resolved.scene_scale, expected_scale);
                let total_cap = (resolved.gpu_reserve_mb as u64) * 58 / 100;
                assert!(
                    total_cap >= resolved.meshlet_budget_mb + resolved.detail_budget_mb,
                    "Massive {:?}: total_cap ({total_cap}) < base ({}) + detail ({})",
                    quality,
                    resolved.meshlet_budget_mb,
                    resolved.detail_budget_mb
                );
                assert!(
                    resolved.detail_budget_mb <= total_cap * 45 / 100,
                    "Massive {:?}: detail ({}) > 45% of total_cap ({total_cap})",
                    quality,
                    resolved.detail_budget_mb
                );
            }
        }

        let std_stats = SceneScaleStats {
            meshlet_instance_count: 650,
            mesh3d_instance_count: 80,
            material_count: 140,
            lighting_zone_count: 1,
            has_proxies: true,
            estimated_meshlet_disk_bytes: 400 * 1024 * 1024,
            has_hlod: false,
            hlod_cluster_count: 0,
        };
        for quality in [
            QualityPreset::Low,
            QualityPreset::Medium,
            QualityPreset::High,
            QualityPreset::Ultra,
        ] {
            let resolved = resolve_scalability(quality, 16_384, &std_stats, true, false);
            assert_eq!(resolved.scene_scale, SceneScaleTier::Standard);
            let total_cap = (resolved.gpu_reserve_mb as u64) * 58 / 100;
            assert!(
                total_cap >= resolved.meshlet_budget_mb + resolved.detail_budget_mb,
                "Standard {:?}: total_cap ({total_cap}) < base ({}) + detail ({})",
                quality,
                resolved.meshlet_budget_mb,
                resolved.detail_budget_mb
            );
            assert!(
                resolved.detail_budget_mb <= total_cap * 45 / 100,
                "Standard {:?}: detail ({}) > 45% of total_cap ({total_cap})",
                quality,
                resolved.detail_budget_mb
            );
        }
    }

    #[test]
    fn test_governor_breaks_pixel_bound_deadlock_and_escalates() {
        let mut gov = ScalabilityGovernor::new(10.0, 6.0);
        // 首次试探失败 -> PixelBound + tier 1
        assert!(!gov.update_probe(0.4, 20.0, 16.67, 1.7));
        assert!(gov.update_probe(1.1, 19.6, 16.67, 1.8));
        assert_eq!(gov.bottleneck, BottleneckKind::PixelBound);
        assert_eq!(gov.vlm_tier, 1);

        // 即使 AutoLOD 被拉回 1.15，持续超帧 2s 后仍应推进到 tier 2
        assert!(!gov.update_probe(1.0, 21.0, 16.67, 1.15));
        assert!(gov.update_probe(1.1, 21.0, 16.67, 1.15));
        assert_eq!(gov.vlm_tier, 2);
        assert_eq!(gov.effective_vlm_distances(), (0.0, 0.0));

        // 帧时暴涨 > 1.25 * probe_start_ms 且经过 >= 2s，应解除 PixelBound 回到 Balanced
        assert!(!gov.update_probe(1.0, 28.0, 16.67, 1.15));
        assert!(!gov.update_probe(1.1, 28.0, 16.67, 1.15));
        assert_eq!(gov.bottleneck, BottleneckKind::Balanced);
    }

    #[test]
    fn hlod_converges_massive_low_load_distances_and_preserves_budgets() {
        let mut stats = zorah_stats();
        stats.has_hlod = true;
        stats.hlod_cluster_count = 48;
        let z_hlod = resolve_scalability(QualityPreset::Low, 16_384, &stats, true, false);
        assert_eq!(z_hlod.landmark_load_distance, 54.0);
        assert_eq!(z_hlod.arch_load_distance, 48.0);
        assert_eq!(z_hlod.far_material_distance, 32.0);
        assert_eq!(z_hlod.color_material_distance, 58.0);
        assert!((z_hlod.vlm_intensity - 1.45).abs() < 1e-4);
        assert_eq!(z_hlod.max_mesh3d_tris, 350_000);
        let total_cap = (z_hlod.gpu_reserve_mb as u64) * 58 / 100;
        assert!(total_cap >= z_hlod.meshlet_budget_mb + z_hlod.detail_budget_mb);
    }
}
