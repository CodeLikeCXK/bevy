#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, FontFamily, RichText, TextStyle};
use serde::{Deserialize, Serialize};

const MAX_LOG_LINES: usize = 50_000;
const CONFIG_FILE_NAME: &str = "makemeshlet_gui_config.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
enum BakeMode {
    #[default]
    FullScene,
    VlmOnly,
    HlodOnly,
    SingleModel,
}

impl BakeMode {
    fn label(self) -> &'static str {
        match self {
            Self::FullScene => "完整场景 (--scene)",
            Self::VlmOnly => "仅重烘 VLM (--vlm-only)",
            Self::HlodOnly => "仅烘焙 HLOD (--hlod-only)",
            Self::SingleModel => "单模型转换",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::FullScene => {
                "遍历场景树、合并分块、生成 Meshlet/LOD、导出贴图、烘焙 AO/VLM/HLOD 并输出 .meshlet_scene.json"
            }
            Self::VlmOnly => {
                "仅重烘 .vlm.bin（跳过贴图、AO 与 Meshlet/LOD 构建），无损更新现有 .meshlet_scene.json"
            }
            Self::HlodOnly => {
                "仅烘焙区块合并 HLOD (.mesh3d_lod)：支持直接输入 .meshlet_scene.json 增量更新，或输入含 HLOD_PROXY 的 .glb/.gltf"
            }
            Self::SingleModel => {
                "将单个 .gltf/.glb 的各个图元直接转换为 .meshlet_mesh 资产（默认附带逐顶点 AO）"
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
struct GuiConfig {
    mode: BakeMode,
    input_path: String,
    output_path: String,
    cli_path_override: String,
    quantization: u8,

    // Scene export options
    no_merge: bool,
    dynamic_prefixes_text: String,
    export_textures: bool,
    max_texture_size: u32,
    max_normal_size_custom: bool,
    max_normal_size: u32,
    max_orm_size_custom: bool,
    max_orm_size: u32,
    no_pack_orm: bool,
    grid_size: f32,
    max_batch_tris: usize,
    auto_instance_min: usize,
    lod_keep_blend: bool,
    foliage_meshlet: bool,

    // Scene traversal / cropping / incremental options
    resume: bool,
    crop_aabb_enabled: bool,
    crop_aabb_min: [f32; 3],
    crop_aabb_max: [f32; 3],
    filter_nodes_text: String,
    skip_nodes_text: String,
    skip_meshes_text: String,

    // Geometry simplification / precision budget options
    max_prim_tris: usize,
    proxy_max_tris: usize,
    rebuild_proxies: bool,
    presimplify_enabled: bool,
    presimplify_ratio: f32,
    presimplify_rules_text: String,
    detail_boost_rules_text: String,
    foliage_lod_dists_text: String,

    // Static per-vertex AO options
    no_ao: bool,
    ao_samples: u32,
    ao_radius: f32,
    ao_power: f32,
    ao_bias_custom: bool,
    ao_bias: f32,
    ao_max_tris: usize,

    // Virtual Lightmap (VLM) options
    no_vlm: bool,
    vlm_texel_size: f32,
    vlm_levels: u32,
    vlm_samples: u32,
    vlm_bounces: u32,
    vlm_sun_angle_deg: f32,
    vlm_shadow_rays: u32,
    vlm_gi_scale: f32,
    vlm_sky_scale: f32,
    vlm_light_clearance: f32,
    vlm_light_radius: f32,
    vlm_cpu: bool,
    vlm_gpu_duty: f32,
    vlm_max_tiles: usize,
    vlm_max_tris: usize,
    vlm_shadow_texel_size: f32,
    vlm_shadow_levels: u32,
    vlm_shadow_max_tiles: usize,
    vlm_alpha_mask_shadows: bool,
    vlm_alpha_mask_size: u32,
    no_vlm_sparse_shadow: bool,
    no_vlm_directional: bool,
    no_vlm_translucent: bool,

    // 3D Irradiance Volume probes
    no_probes: bool,
    probe_res: [u32; 3],
    probe_spp: u32,
    probe_height_band_enabled: bool,
    probe_height_min: f32,
    probe_height_max: f32,

    // Environment lighting (HDRI / sun override)
    hdri_path: String,
    hdri_strength: f32,
    hdri_yaw: f32,
    sun_dir_enabled: bool,
    sun_dir: [f32; 3],
    sun_color_enabled: bool,
    sun_color: [f32; 3],
    sun_illuminance_enabled: bool,
    sun_illuminance: f32,

    // Multi-zone lighting
    zone_size: f32,
    zone_overlap: f32,
    zone_filter_text: String,

    // Block-merged HLOD options
    hlod_auto: bool,
    hlod_cell_size: f32,
    hlod_switch_dist: f32,
    hlod_target_tris: usize,
    hlod_tiers_text: String,
    hlod_groups_json_path: String,
    hlod_mode: String,
    hlod_voxel_size: f32,
    hlod_atlas_size: u32,
}

impl Default for GuiConfig {
    fn default() -> Self {
        Self {
            mode: BakeMode::FullScene,
            input_path: String::new(),
            output_path: String::new(),
            cli_path_override: String::new(),
            quantization: 4,

            no_merge: false,
            dynamic_prefixes_text: String::new(),
            export_textures: false,
            max_texture_size: 1024,
            max_normal_size_custom: false,
            max_normal_size: 1024,
            max_orm_size_custom: false,
            max_orm_size: 1024,
            no_pack_orm: false,
            grid_size: 12.0,
            max_batch_tris: 250_000,
            auto_instance_min: 3,
            lod_keep_blend: false,
            foliage_meshlet: false,

            resume: false,
            crop_aabb_enabled: false,
            crop_aabb_min: [-50.0, -10.0, -50.0],
            crop_aabb_max: [50.0, 50.0, 50.0],
            filter_nodes_text: String::new(),
            skip_nodes_text: String::new(),
            skip_meshes_text: String::new(),

            max_prim_tris: 0,
            proxy_max_tris: 0,
            rebuild_proxies: false,
            presimplify_enabled: false,
            presimplify_ratio: 0.5,
            presimplify_rules_text: String::new(),
            detail_boost_rules_text: String::new(),
            foliage_lod_dists_text: String::new(),

            no_ao: false,
            ao_samples: 32,
            ao_radius: 1.5,
            ao_power: 1.0,
            ao_bias_custom: false,
            ao_bias: 0.0038,
            ao_max_tris: 4_000_000,

            no_vlm: false,
            vlm_texel_size: 0.06,
            vlm_levels: 2,
            vlm_samples: 32,
            vlm_bounces: 2,
            vlm_sun_angle_deg: 1.2,
            vlm_shadow_rays: 24,
            vlm_gi_scale: 1.0,
            vlm_sky_scale: 1.0,
            vlm_light_clearance: 0.35,
            vlm_light_radius: 0.15,
            vlm_cpu: false,
            vlm_gpu_duty: 0.88,
            vlm_max_tiles: 240_000,
            vlm_max_tris: 0,
            vlm_shadow_texel_size: 0.04,
            vlm_shadow_levels: 1,
            vlm_shadow_max_tiles: 800_000,
            vlm_alpha_mask_shadows: true,
            vlm_alpha_mask_size: 256,
            no_vlm_sparse_shadow: false,
            no_vlm_directional: false,
            no_vlm_translucent: false,

            no_probes: false,
            probe_res: [24, 8, 24],
            probe_spp: 64,
            probe_height_band_enabled: false,
            probe_height_min: 0.0,
            probe_height_max: 10.0,

            hdri_path: String::new(),
            hdri_strength: 1.0,
            hdri_yaw: 0.0,
            sun_dir_enabled: false,
            sun_dir: [0.6, 0.7, 0.36],
            sun_color_enabled: false,
            sun_color: [1.0, 0.96, 0.9],
            sun_illuminance_enabled: false,
            sun_illuminance: 22000.0,

            zone_size: 0.0,
            zone_overlap: 6.0,
            zone_filter_text: String::new(),

            hlod_auto: false,
            hlod_cell_size: 16.0,
            hlod_switch_dist: 25.0,
            hlod_target_tris: 12000,
            hlod_tiers_text: "Landmark,Architecture".to_string(),
            hlod_groups_json_path: String::new(),
            hlod_mode: "auto".to_string(),
            hlod_voxel_size: 0.12,
            hlod_atlas_size: 512,
        }
    }
}

impl GuiConfig {
    fn apply_scene_recommended_preset(&mut self) {
        let input = self.input_path.clone();
        let output = self.output_path.clone();
        let cli = self.cli_path_override.clone();
        *self = Self::default();
        self.mode = BakeMode::FullScene;
        self.export_textures = true;
        self.input_path = input;
        self.output_path = output;
        self.cli_path_override = cli;
    }

    fn apply_large_scene_hlod_preset(&mut self) {
        let input = self.input_path.clone();
        let output = self.output_path.clone();
        let cli = self.cli_path_override.clone();
        *self = Self::default();
        self.mode = BakeMode::FullScene;
        self.export_textures = true;
        self.hlod_auto = true;
        self.hlod_cell_size = 16.0;
        self.hlod_switch_dist = 25.0;
        self.hlod_target_tris = 12000;
        self.hlod_tiers_text = "Landmark,Architecture".to_string();
        self.hlod_mode = "auto".to_string();
        self.hlod_voxel_size = 0.12;
        self.hlod_atlas_size = 512;
        self.input_path = input;
        self.output_path = output;
        self.cli_path_override = cli;
    }

    fn apply_fast_draft_preset(&mut self) {
        let input = self.input_path.clone();
        let output = self.output_path.clone();
        let cli = self.cli_path_override.clone();
        *self = Self::default();
        self.mode = BakeMode::FullScene;
        self.export_textures = true;
        self.no_ao = true;
        self.no_vlm = true;
        self.input_path = input;
        self.output_path = output;
        self.cli_path_override = cli;
    }

    fn reset_params_keep_paths(&mut self) {
        let input = self.input_path.clone();
        let output = self.output_path.clone();
        let cli = self.cli_path_override.clone();
        let mode = self.mode;
        *self = Self::default();
        self.mode = mode;
        self.input_path = input;
        self.output_path = output;
        self.cli_path_override = cli;
    }

    fn parse_dynamic_prefixes(&self) -> Vec<String> {
        self.dynamic_prefixes_text
            .split([',', ';', '\n', '\r'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    }

    fn parse_filter_list(text: &str) -> Vec<String> {
        text.split(['\n', '\r'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    }

    fn is_json_input(&self) -> bool {
        Path::new(self.input_path.trim())
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("json"))
            .unwrap_or(false)
    }

    fn build_cli_args(&self) -> Vec<String> {
        let mut args = Vec::new();
        let is_json_input = self.is_json_input();

        match self.mode {
            BakeMode::FullScene => args.push("--scene".to_string()),
            BakeMode::VlmOnly => args.push("--vlm-only".to_string()),
            BakeMode::HlodOnly => args.push("--hlod-only".to_string()),
            BakeMode::SingleModel => {}
        }

        let input = self.input_path.trim();
        args.push("-i".to_string());
        args.push(if input.is_empty() {
            if self.mode == BakeMode::HlodOnly {
                "<输入.meshlet_scene.json 或 .glb路径>".to_string()
            } else {
                "<输入.glb路径>".to_string()
            }
        } else {
            input.to_string()
        });

        let output = self.output_path.trim();
        if !output.is_empty() {
            args.push("-o".to_string());
            args.push(output.to_string());
        }

        let supports_mesh_build = matches!(self.mode, BakeMode::FullScene | BakeMode::SingleModel);
        if self.quantization != 4 && supports_mesh_build {
            args.push("-q".to_string());
            args.push(self.quantization.to_string());
        }
        if self.foliage_meshlet && supports_mesh_build {
            args.push("--foliage-meshlet".to_string());
        }

        if self.mode == BakeMode::FullScene {
            if self.export_textures {
                args.push("--export-textures".to_string());
            }
            if self.max_texture_size != 1024 {
                args.push("--max-texture-size".to_string());
                args.push(self.max_texture_size.to_string());
            }
            if self.max_normal_size_custom {
                args.push("--max-normal-size".to_string());
                args.push(self.max_normal_size.to_string());
            }
            if self.max_orm_size_custom {
                args.push("--max-orm-size".to_string());
                args.push(self.max_orm_size.to_string());
            }
            if self.no_pack_orm {
                args.push("--no-pack-orm".to_string());
            }
            if self.no_merge {
                args.push("--no-merge".to_string());
            }
            for prefix in self.parse_dynamic_prefixes() {
                args.push("--dynamic-prefix".to_string());
                args.push(prefix);
            }
            if (self.grid_size - 12.0).abs() > 1e-5 {
                args.push("--grid-size".to_string());
                args.push(format_float(self.grid_size));
            }
            if self.max_batch_tris != 250_000 {
                args.push("--max-batch-tris".to_string());
                args.push(self.max_batch_tris.to_string());
            }
            if self.auto_instance_min != 3 {
                args.push("--auto-instance-min".to_string());
                args.push(self.auto_instance_min.to_string());
            }
            if self.lod_keep_blend {
                args.push("--lod-keep-blend".to_string());
            }
            if self.max_prim_tris != 0 {
                args.push("--max-prim-tris".to_string());
                args.push(self.max_prim_tris.to_string());
            }
            if self.proxy_max_tris != 0 {
                args.push("--proxy-max-tris".to_string());
                args.push(self.proxy_max_tris.to_string());
            }
            if self.rebuild_proxies {
                args.push("--rebuild-proxies".to_string());
            }
            if self.presimplify_enabled {
                args.push("--presimplify-ratio".to_string());
                args.push(format_float(self.presimplify_ratio));
            }
            for rule in Self::parse_filter_list(&self.presimplify_rules_text) {
                args.push("--presimplify-rule".to_string());
                args.push(rule);
            }
            for rule in Self::parse_filter_list(&self.detail_boost_rules_text) {
                args.push("--detail-boost-rule".to_string());
                args.push(rule);
            }
            let foliage_lod_dists = self.foliage_lod_dists_text.trim();
            if !foliage_lod_dists.is_empty() {
                args.push("--foliage-lod-dists".to_string());
                args.push(foliage_lod_dists.to_string());
            }
        }

        let supports_glb_filters = matches!(self.mode, BakeMode::FullScene | BakeMode::VlmOnly)
            || (self.mode == BakeMode::HlodOnly && !is_json_input);
        if supports_glb_filters {
            if self.crop_aabb_enabled {
                args.push("--crop-aabb".to_string());
                args.push(format!(
                    "{},{},{},{},{},{}",
                    format_float(self.crop_aabb_min[0]),
                    format_float(self.crop_aabb_min[1]),
                    format_float(self.crop_aabb_min[2]),
                    format_float(self.crop_aabb_max[0]),
                    format_float(self.crop_aabb_max[1]),
                    format_float(self.crop_aabb_max[2]),
                ));
            }
            for pattern in Self::parse_filter_list(&self.filter_nodes_text) {
                args.push("--filter-node".to_string());
                args.push(pattern);
            }
            for pattern in Self::parse_filter_list(&self.skip_nodes_text) {
                args.push("--skip-node".to_string());
                args.push(pattern);
            }
            for pattern in Self::parse_filter_list(&self.skip_meshes_text) {
                args.push("--skip-mesh".to_string());
                args.push(pattern);
            }
            if self.resume {
                args.push("--resume".to_string());
            }
        }

        if matches!(self.mode, BakeMode::FullScene | BakeMode::VlmOnly) {
            if self.zone_size > 0.0 {
                args.push("--zone-size".to_string());
                args.push(format_float(self.zone_size));
            }
            if (self.zone_overlap - 6.0).abs() > 1e-5 {
                args.push("--zone-overlap".to_string());
                args.push(format_float(self.zone_overlap));
            }
            let zone_filter = self.zone_filter_text.trim();
            if !zone_filter.is_empty() {
                args.push("--zone-filter".to_string());
                args.push(zone_filter.to_string());
            }
            let hdri = self.hdri_path.trim();
            if !hdri.is_empty() {
                args.push("--hdri".to_string());
                args.push(hdri.to_string());
                if (self.hdri_strength - 1.0).abs() > 1e-5 {
                    args.push("--hdri-strength".to_string());
                    args.push(format_float(self.hdri_strength));
                }
                if self.hdri_yaw.abs() > 1e-5 {
                    args.push("--hdri-yaw".to_string());
                    args.push(format_float(self.hdri_yaw));
                }
            }
            if self.sun_dir_enabled {
                args.push("--sun-dir".to_string());
                args.push(format!(
                    "{},{},{}",
                    format_float(self.sun_dir[0]),
                    format_float(self.sun_dir[1]),
                    format_float(self.sun_dir[2]),
                ));
            }
            if self.sun_color_enabled {
                args.push("--sun-color".to_string());
                args.push(format!(
                    "{},{},{}",
                    format_float(self.sun_color[0]),
                    format_float(self.sun_color[1]),
                    format_float(self.sun_color[2]),
                ));
            }
            if self.sun_illuminance_enabled {
                args.push("--sun-illuminance".to_string());
                args.push(format_float(self.sun_illuminance));
            }
        }

        if matches!(self.mode, BakeMode::FullScene | BakeMode::SingleModel) {
            if self.no_ao {
                args.push("--no-ao".to_string());
            } else {
                if self.ao_samples != 32 {
                    args.push("--ao-samples".to_string());
                    args.push(self.ao_samples.to_string());
                }
                if (self.ao_radius - 1.5).abs() > 1e-5 {
                    args.push("--ao-radius".to_string());
                    args.push(format_float(self.ao_radius));
                }
                if (self.ao_power - 1.0).abs() > 1e-5 {
                    args.push("--ao-power".to_string());
                    args.push(format_float(self.ao_power));
                }
                if self.ao_bias_custom {
                    args.push("--ao-bias".to_string());
                    args.push(format_float(self.ao_bias));
                }
                if self.mode == BakeMode::FullScene && self.ao_max_tris != 4_000_000 {
                    args.push("--ao-max-tris".to_string());
                    args.push(self.ao_max_tris.to_string());
                }
            }
        }

        if matches!(self.mode, BakeMode::FullScene | BakeMode::VlmOnly) {
            let vlm_active = self.mode == BakeMode::VlmOnly || !self.no_vlm;
            if self.mode == BakeMode::FullScene && self.no_vlm {
                args.push("--no-vlm".to_string());
            }
            if vlm_active {
                if (self.vlm_texel_size - 0.06).abs() > 1e-5 {
                    args.push("--vlm-texel-size".to_string());
                    args.push(format_float(self.vlm_texel_size));
                }
                if self.vlm_levels != 2 {
                    args.push("--vlm-levels".to_string());
                    args.push(self.vlm_levels.to_string());
                }
                if self.vlm_samples != 32 {
                    args.push("--vlm-samples".to_string());
                    args.push(self.vlm_samples.to_string());
                }
                if self.vlm_bounces != 2 {
                    args.push("--vlm-bounces".to_string());
                    args.push(self.vlm_bounces.to_string());
                }
                if (self.vlm_sun_angle_deg - 1.2).abs() > 1e-5 {
                    args.push("--vlm-sun-angle-deg".to_string());
                    args.push(format_float(self.vlm_sun_angle_deg));
                }
                if self.vlm_shadow_rays != 24 {
                    args.push("--vlm-shadow-rays".to_string());
                    args.push(self.vlm_shadow_rays.to_string());
                }
                if (self.vlm_gi_scale - 1.0).abs() > 1e-5 {
                    args.push("--vlm-gi-scale".to_string());
                    args.push(format_float(self.vlm_gi_scale));
                }
                if (self.vlm_sky_scale - 1.0).abs() > 1e-5 {
                    args.push("--vlm-sky-scale".to_string());
                    args.push(format_float(self.vlm_sky_scale));
                }
                if (self.vlm_light_clearance - 0.35).abs() > 1e-5 {
                    args.push("--vlm-light-clearance".to_string());
                    args.push(format_float(self.vlm_light_clearance));
                }
                if (self.vlm_light_radius - 0.15).abs() > 1e-5 {
                    args.push("--vlm-light-radius".to_string());
                    args.push(format_float(self.vlm_light_radius));
                }
                if self.vlm_cpu {
                    args.push("--vlm-cpu".to_string());
                }
                if self.vlm_max_tiles != 240_000 {
                    args.push("--vlm-max-tiles".to_string());
                    args.push(self.vlm_max_tiles.to_string());
                }
                if (self.vlm_shadow_texel_size - 0.04).abs() > 1e-5 {
                    args.push("--vlm-shadow-texel-size".to_string());
                    args.push(format_float(self.vlm_shadow_texel_size));
                }
                if self.vlm_shadow_levels != 1 {
                    args.push("--vlm-shadow-levels".to_string());
                    args.push(self.vlm_shadow_levels.to_string());
                }
                if self.vlm_shadow_max_tiles != 800_000 {
                    args.push("--vlm-shadow-max-tiles".to_string());
                    args.push(self.vlm_shadow_max_tiles.to_string());
                }
                if !self.vlm_alpha_mask_shadows {
                    args.push("--no-vlm-alpha-mask-shadows".to_string());
                }
                if self.vlm_alpha_mask_size != 256 {
                    args.push("--vlm-alpha-mask-size".to_string());
                    args.push(self.vlm_alpha_mask_size.to_string());
                }
                if self.no_vlm_sparse_shadow {
                    args.push("--no-vlm-sparse-shadow".to_string());
                }
                if self.no_vlm_directional {
                    args.push("--no-vlm-directional".to_string());
                }
                if self.no_vlm_translucent {
                    args.push("--no-vlm-translucent".to_string());
                }
                if !self.vlm_cpu && (self.vlm_gpu_duty - 0.88).abs() > 1e-5 {
                    args.push("--vlm-gpu-duty".to_string());
                    args.push(format_float(self.vlm_gpu_duty));
                }
                if self.vlm_max_tris != 0 {
                    args.push("--vlm-max-tris".to_string());
                    args.push(self.vlm_max_tris.to_string());
                }
                if self.no_probes {
                    args.push("--no-probes".to_string());
                } else {
                    if self.probe_res != [24, 8, 24] {
                        args.push("--probe-res".to_string());
                        args.push(format!(
                            "{},{},{}",
                            self.probe_res[0], self.probe_res[1], self.probe_res[2]
                        ));
                    }
                    if self.probe_spp != 64 {
                        args.push("--probe-spp".to_string());
                        args.push(self.probe_spp.to_string());
                    }
                    if self.probe_height_band_enabled {
                        args.push("--probe-height-band".to_string());
                        args.push(format!(
                            "{},{}",
                            format_float(self.probe_height_min),
                            format_float(self.probe_height_max)
                        ));
                    }
                }
            }
        }

        let hlod_active = (self.mode == BakeMode::FullScene && self.hlod_auto)
            || self.mode == BakeMode::HlodOnly;
        if hlod_active {
            if self.mode == BakeMode::FullScene && self.hlod_auto {
                args.push("--hlod-auto".to_string());
            }
            if (self.hlod_cell_size - 20.0).abs() > 1e-5 {
                args.push("--hlod-cell-size".to_string());
                args.push(format_float(self.hlod_cell_size));
            }
            if (self.hlod_switch_dist - 36.0).abs() > 1e-5 {
                args.push("--hlod-switch-dist".to_string());
                args.push(format_float(self.hlod_switch_dist));
            }
            if self.hlod_target_tris != 12000 {
                args.push("--hlod-target-tris".to_string());
                args.push(self.hlod_target_tris.to_string());
            }
            let hlod_tiers = self.hlod_tiers_text.trim();
            if !hlod_tiers.is_empty() && hlod_tiers != "Landmark,Architecture" {
                args.push("--hlod-tiers".to_string());
                args.push(hlod_tiers.to_string());
            }
            let hlod_groups_json = self.hlod_groups_json_path.trim();
            if !hlod_groups_json.is_empty() {
                args.push("--hlod-groups-json".to_string());
                args.push(hlod_groups_json.to_string());
            }
            let hlod_mode = self.hlod_mode.trim();
            if !hlod_mode.is_empty() && hlod_mode != "auto" {
                args.push("--hlod-mode".to_string());
                args.push(hlod_mode.to_string());
            }
            if (self.hlod_voxel_size - 0.12).abs() > 1e-5 {
                args.push("--hlod-voxel-size".to_string());
                args.push(format_float(self.hlod_voxel_size));
            }
            if self.hlod_atlas_size != 512 {
                args.push("--hlod-atlas-size".to_string());
                args.push(self.hlod_atlas_size.to_string());
            }
        }

        args
    }
}

fn format_float(v: f32) -> String {
    let s = format!("{:.6}", v);
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn quote_arg_if_needed(s: &str) -> String {
    if s.is_empty() || s.chars().any(|c| c.is_whitespace() || c == '"') {
        format!("\"{}\"", s.replace('"', "\\\""))
    } else {
        s.to_string()
    }
}

fn format_command_preview(exe: &Path, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_arg_if_needed(&exe.display().to_string()));
    for a in args {
        parts.push(quote_arg_if_needed(a));
    }
    parts.join(" ")
}

fn config_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            paths.push(dir.join(CONFIG_FILE_NAME));
        }
    }
    paths.push(std::env::temp_dir().join(CONFIG_FILE_NAME));
    paths
}

fn load_saved_config() -> GuiConfig {
    for path in config_paths() {
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(cfg) = serde_json::from_str::<GuiConfig>(&text) {
                return cfg;
            }
        }
    }
    GuiConfig::default()
}

fn save_config(cfg: &GuiConfig) {
    let Ok(json) = serde_json::to_string_pretty(cfg) else {
        return;
    };
    for path in config_paths() {
        if std::fs::write(&path, &json).is_ok() {
            return;
        }
    }
}

fn resolve_cli_executable(override_path: &str) -> (PathBuf, bool) {
    let trimmed = override_path.trim();
    if !trimmed.is_empty() {
        let p = PathBuf::from(trimmed);
        let exists = p.is_file();
        return (p, exists);
    }

    let cli_name = if cfg!(windows) {
        "makemeshlet.exe"
    } else {
        "makemeshlet"
    };

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join(cli_name);
            if sibling.is_file() {
                return (sibling, true);
            }
            return (sibling, false);
        }
    }

    (PathBuf::from(cli_name), false)
}

fn open_directory_in_os(dir: &Path) {
    if !dir.exists() {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("explorer").arg(dir).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(dir).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(dir).spawn();
    }
}

fn configure_cjk_fonts(ctx: &egui::Context) {
    let candidates: &[&str] = if cfg!(target_os = "windows") {
        &[
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
    } else if cfg!(target_os = "macos") {
        &[
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
        ]
    } else {
        &[
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
    };

    let mut fonts = egui::FontDefinitions::default();
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("cjk".to_owned(), egui::FontData::from_owned(bytes).into());
            if let Some(family) = fonts.families.get_mut(&FontFamily::Proportional) {
                family.push("cjk".to_owned());
            }
            if let Some(family) = fonts.families.get_mut(&FontFamily::Monospace) {
                family.push("cjk".to_owned());
            }
            ctx.set_fonts(fonts);
            return;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogKind {
    Stdout,
    Stderr,
    System,
}

#[derive(Debug, Clone)]
struct LogLine {
    text: String,
    kind: LogKind,
}

struct RunningJob {
    child: Child,
    rx: Receiver<LogLine>,
    rx_disconnected: bool,
    exit_status: Option<ExitStatus>,
    started_at: Instant,
    was_cancelled: bool,
}

#[derive(Debug, Clone)]
enum RunStatus {
    Idle,
    Running {
        stage: String,
        progress: Option<f32>,
    },
    Finished {
        success: bool,
        cancelled: bool,
        code: Option<i32>,
        elapsed: Duration,
    },
    SpawnFailed(String),
}

fn parse_hlod_sub_fraction(line: &str) -> Option<f32> {
    let after_tag = line.split_once(']')?.1;
    for raw_tok in after_tag.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, '(' | ')' | ',' | ':'));
        if let Some((a, b)) = tok.split_once('/')
            && let (Ok(cur), Ok(tot)) = (a.parse::<f32>(), b.parse::<f32>())
            && tot > 0.0
        {
            return Some((cur / tot).clamp(0.0, 1.0));
        }
    }
    None
}

fn parse_stage_progress(line: &str) -> Option<(f32, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    if trimmed.contains("处理完成")
        || trimmed.contains("场景导出完成")
        || trimmed.contains("VLM 独立烘焙完成")
        || trimmed.contains("HLOD-Only 增量烘焙完成")
        || trimmed.contains("已无损更新现有场景清单")
    {
        return Some((1.0, trimmed.to_string()));
    }

    // Parse stage prefixes like "[1/5] ...", "[4.5/5] ...", "[2/4] ..."
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(end_idx) = rest.find(']') {
            let bracket = &rest[..end_idx];
            if let Some((num_s, den_s)) = bracket.split_once('/') {
                if let (Ok(num), Ok(den)) = (num_s.parse::<f32>(), den_s.parse::<f32>()) {
                    if den > 0.0 && num >= 0.0 && num <= den {
                        let ratio = ((num - 0.5).max(0.05) / den).clamp(0.05, 0.96);
                        return Some((ratio, trimmed.to_string()));
                    }
                }
            }
        }
    }

    // Parse VLM sub-stages (GPU or CPU, v1 & v2)
    if trimmed.contains("[VLM-GPU]") || trimmed.contains("[VLM-CPU]") {
        if trimmed.contains("已启用硬件加速") {
            return Some((0.76, trimmed.to_string()));
        }
        if trimmed.contains("直接光与太阳软阴影烘焙完成") || trimmed.contains("GI 直接光烘焙完成") {
            return Some((0.80, trimmed.to_string()));
        }
        if trimmed.contains("高精度太阳阴影层") {
            return Some((0.94, trimmed.to_string()));
        }
        if let Some(idx) = trimmed.find("Bounce ") {
            let after = &trimmed[idx + "Bounce ".len()..];
            if let Some(token) = after.split_whitespace().next() {
                if let Some((cur_s, tot_s)) = token.split_once('/') {
                    if let (Ok(cur), Ok(tot)) = (cur_s.parse::<f32>(), tot_s.parse::<f32>()) {
                        if tot > 0.0 {
                            let frac = (cur / tot).clamp(0.0, 1.0);
                            return Some((0.80 + 0.10 * frac, trimmed.to_string()));
                        }
                    }
                }
            }
        }
    }

    if trimmed.contains("[VLM-Shadow] 向光面体素化完成") {
        return Some((0.91, trimmed.to_string()));
    }

    if trimmed.contains("[VLM] 降噪打包与落盘完成") {
        return Some((0.96, trimmed.to_string()));
    }

    if trimmed.contains("[HLOD 1/4]") {
        let frac = parse_hlod_sub_fraction(trimmed).unwrap_or(0.05);
        return Some((0.05 + 0.25 * frac, trimmed.to_string()));
    }
    if trimmed.contains("[HLOD 2/4]") {
        let frac = parse_hlod_sub_fraction(trimmed).unwrap_or(0.05);
        return Some((0.30 + 0.20 * frac, trimmed.to_string()));
    }
    if trimmed.contains("[HLOD 3/4]") {
        if trimmed.contains("区块合并烘焙完成") {
            return Some((0.95, trimmed.to_string()));
        }
        let frac = parse_hlod_sub_fraction(trimmed).unwrap_or(0.05);
        return Some((0.50 + 0.45 * frac, trimmed.to_string()));
    }
    if trimmed.contains("[HLOD 4/4]") {
        return Some((0.97, trimmed.to_string()));
    }
    if trimmed.contains("[HLOD]") {
        if trimmed.contains("命中目标实例") {
            return Some((0.20, trimmed.to_string()));
        }
        if trimmed.contains("已构建贴图色彩缩略图") || trimmed.contains("已预解码") {
            return Some((0.45, trimmed.to_string()));
        }
        if trimmed.contains("区块合并烘焙完成") {
            return Some((0.95, trimmed.to_string()));
        }
    }

    None
}

fn spawn_pipe_reader<R: std::io::Read + Send + 'static>(
    reader: R,
    kind: LogKind,
    tx: Sender<LogLine>,
    ctx: egui::Context,
) {
    thread::spawn(move || {
        let mut buf_reader = BufReader::new(reader);
        let mut raw_line = Vec::with_capacity(256);
        loop {
            raw_line.clear();
            match buf_reader.read_until(b'\n', &mut raw_line) {
                Ok(0) => break,
                Ok(_) => {
                    while matches!(raw_line.last(), Some(b'\n' | b'\r')) {
                        raw_line.pop();
                    }
                    let text = String::from_utf8_lossy(&raw_line).into_owned();
                    if tx.send(LogLine { text, kind }).is_err() {
                        break;
                    }
                    ctx.request_repaint();
                }
                Err(err) => {
                    let _ = tx.send(LogLine {
                        text: format!("[GUI] 读取输出管道失败: {err}"),
                        kind: LogKind::Stderr,
                    });
                    ctx.request_repaint();
                    break;
                }
            }
        }
        ctx.request_repaint();
    });
}

fn format_duration(d: Duration) -> String {
    let total_secs = d.as_secs();
    let mins = total_secs / 60;
    let secs = total_secs % 60;
    let tenths = d.subsec_millis() / 100;
    if mins > 0 {
        format!("{mins:02}:{secs:02}.{tenths}")
    } else {
        format!("{secs}.{tenths}s")
    }
}

struct MakemeshletGuiApp {
    config: GuiConfig,
    logs: VecDeque<LogLine>,
    auto_scroll: bool,
    running: Option<RunningJob>,
    status: RunStatus,
    toast_message: Option<(String, Instant)>,
}

impl MakemeshletGuiApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_cjk_fonts(&cc.egui_ctx);
        let config = load_saved_config();
        let mut app = Self {
            config,
            logs: VecDeque::new(),
            auto_scroll: true,
            running: None,
            status: RunStatus::Idle,
            toast_message: None,
        };
        app.push_log(
            "就绪：拖入 .glb / .gltf 或 .meshlet_scene.json（仅 HLOD 模式），点击“开始烘焙”。".to_string(),
            LogKind::System,
        );
        app
    }

    fn push_log(&mut self, text: String, kind: LogKind) {
        if self.logs.len() >= MAX_LOG_LINES {
            self.logs.pop_front();
        }
        self.logs.push_back(LogLine { text, kind });
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast_message = Some((msg.into(), Instant::now()));
    }

    fn effective_output_dir(&self) -> Option<PathBuf> {
        let out = self.config.output_path.trim();
        if !out.is_empty() {
            let p = PathBuf::from(out);
            if p.is_file() {
                return p.parent().map(Path::to_path_buf);
            }
            return Some(p);
        }
        let inp = self.config.input_path.trim();
        if !inp.is_empty() {
            return Path::new(inp).parent().map(Path::to_path_buf);
        }
        None
    }

    fn start_bake(&mut self, ctx: &egui::Context) {
        if self.running.is_some() {
            return;
        }

        let input = self.config.input_path.trim();
        if input.is_empty() {
            self.status = RunStatus::SpawnFailed(
                "请先选择输入的 .glb/.gltf 模型或 .meshlet_scene.json 清单。".to_string(),
            );
            return;
        }
        if !Path::new(input).exists() {
            self.status = RunStatus::SpawnFailed(format!("输入文件不存在: {input}"));
            return;
        }

        let (cli_exe, cli_found) = resolve_cli_executable(&self.config.cli_path_override);
        if !cli_found {
            self.status = RunStatus::SpawnFailed(format!(
                "未找到 CLI 可执行文件: {}（请先编译 makemeshlet 或手动指定路径）",
                cli_exe.display()
            ));
            return;
        }

        save_config(&self.config);
        let args = self.config.build_cli_args();
        let preview = format_command_preview(&cli_exe, &args);

        self.logs.clear();
        self.push_log(format!("> {preview}"), LogKind::System);

        let mut cmd = Command::new(&cli_exe);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        match cmd.spawn() {
            Ok(mut child) => {
                let (tx, rx) = mpsc::channel::<LogLine>();
                if let Some(stdout) = child.stdout.take() {
                    spawn_pipe_reader(stdout, LogKind::Stdout, tx.clone(), ctx.clone());
                }
                if let Some(stderr) = child.stderr.take() {
                    spawn_pipe_reader(stderr, LogKind::Stderr, tx.clone(), ctx.clone());
                }
                drop(tx);

                self.running = Some(RunningJob {
                    child,
                    rx,
                    rx_disconnected: false,
                    exit_status: None,
                    started_at: Instant::now(),
                    was_cancelled: false,
                });
                self.status = RunStatus::Running {
                    stage: "正在启动 makemeshlet...".to_string(),
                    progress: Some(0.02),
                };
            }
            Err(err) => {
                let msg = format!("启动 CLI 进程失败: {err}");
                self.push_log(msg.clone(), LogKind::Stderr);
                self.status = RunStatus::SpawnFailed(msg);
            }
        }
    }

    fn stop_bake(&mut self) {
        if let Some(job) = self.running.as_mut() {
            job.was_cancelled = true;
            match job.child.kill() {
                Ok(()) => {
                    self.push_log(
                        "[GUI] 已发送终止信号，正在停止烘焙进程...".to_string(),
                        LogKind::System,
                    );
                }
                Err(err) => {
                    self.push_log(format!("[GUI] 停止进程失败: {err}"), LogKind::Stderr);
                }
            }
        }
    }

    fn poll_running_job(&mut self, ctx: &egui::Context) {
        let mut drained = Vec::new();
        let mut finished_info: Option<(bool, bool, Option<i32>, Duration)> = None;

        if let Some(job) = self.running.as_mut() {
            loop {
                match job.rx.try_recv() {
                    Ok(line) => drained.push(line),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        job.rx_disconnected = true;
                        break;
                    }
                }
            }

            if job.exit_status.is_none() {
                if let Ok(Some(status)) = job.child.try_wait() {
                    job.exit_status = Some(status);
                }
            }

            if let Some(status) = job.exit_status {
                if job.rx_disconnected {
                    finished_info = Some((
                        status.success(),
                        job.was_cancelled,
                        status.code(),
                        job.started_at.elapsed(),
                    ));
                }
            }
        }

        for line in drained {
            if let Some((prog, stage)) = parse_stage_progress(&line.text) {
                if let RunStatus::Running {
                    stage: cur_stage,
                    progress: cur_prog,
                } = &mut self.status
                {
                    *cur_stage = stage;
                    *cur_prog = Some(cur_prog.map_or(prog, |prev| prev.max(prog)));
                }
            }
            self.push_log(line.text, line.kind);
        }

        if let Some((success, cancelled, code, elapsed)) = finished_info {
            self.running = None;
            if cancelled {
                self.push_log(
                    format!("[GUI] 任务已手动停止（耗时 {}）。", format_duration(elapsed)),
                    LogKind::System,
                );
            } else if success {
                self.push_log(
                    format!("[GUI] 烘焙成功完成（耗时 {}）。", format_duration(elapsed)),
                    LogKind::System,
                );
            } else {
                self.push_log(
                    format!(
                        "[GUI] 烘焙异常退出（退出码 {:?}，耗时 {}）。",
                        code,
                        format_duration(elapsed)
                    ),
                    LogKind::Stderr,
                );
            }
            self.status = RunStatus::Finished {
                success,
                cancelled,
                code,
                elapsed,
            };
        } else if self.running.is_some() {
            ctx.request_repaint_after(Duration::from_millis(150));
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        if self.running.is_some() {
            return;
        }
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            if let Some(path) = file.path {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .unwrap_or_default();
                if matches!(ext.as_str(), "glb" | "gltf" | "json") {
                    self.config.input_path = path.display().to_string();
                    if ext == "json" {
                        self.config.mode = BakeMode::HlodOnly;
                        self.set_toast(format!(
                            "已载入清单并切换至仅 HLOD 模式: {}",
                            path.display()
                        ));
                    } else {
                        self.set_toast(format!("已载入输入文件: {}", path.display()));
                    }
                    break;
                } else if path.is_dir() {
                    self.config.output_path = path.display().to_string();
                    self.set_toast(format!("已设置输出目录: {}", path.display()));
                    break;
                }
            }
        }
    }

    fn ui_top_panel(&mut self, ui: &mut egui::Ui, is_running: bool) {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("模式:").strong());
            ui.add_enabled_ui(!is_running, |ui| {
                for mode in [
                    BakeMode::FullScene,
                    BakeMode::VlmOnly,
                    BakeMode::HlodOnly,
                    BakeMode::SingleModel,
                ] {
                    ui.selectable_value(&mut self.config.mode, mode, mode.label())
                        .on_hover_text(mode.description());
                }
            });

            ui.separator();

            ui.add_enabled_ui(!is_running, |ui| {
                if ui
                    .button("场景推荐(含贴图)")
                    .on_hover_text("完整场景模式 + 导出降采样贴图 + AO + VLM")
                    .clicked()
                {
                    self.config.apply_scene_recommended_preset();
                }
                if ui
                    .button("大场景+HLOD")
                    .on_hover_text("完整场景 + 导出贴图 + 自动区块合并 HLOD（16m网格 / 25m切换 / 6000面）")
                    .clicked()
                {
                    self.config.apply_large_scene_hlod_preset();
                }
                if ui
                    .button("快速草稿(无AO/VLM)")
                    .on_hover_text("完整场景模式 + 导出贴图，关闭 AO 与 VLM 以便快速迭代几何")
                    .clicked()
                {
                    self.config.apply_fast_draft_preset();
                }
                if ui
                    .button("恢复默认")
                    .on_hover_text("将当前模式的参数重置为 CLI 默认值（保留路径）")
                    .clicked()
                {
                    self.config.reset_params_keep_paths();
                }
            });
        });

        ui.add_space(4.0);
        ui.label(
            RichText::new(self.config.mode.description())
                .small()
                .weak(),
        );
        ui.add_space(4.0);

        egui::Grid::new("io_paths_grid")
            .num_columns(3)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                ui.label("输入模型/清单 (-i):");
                ui.add_enabled(
                    !is_running,
                    egui::TextEdit::singleline(&mut self.config.input_path)
                        .desired_width(ui.available_width() - 180.0)
                        .hint_text("拖入 .glb / .gltf 或 .meshlet_scene.json，或点击右侧浏览..."),
                );
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!is_running, egui::Button::new("浏览文件..."))
                        .clicked()
                    {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("glTF/GLB 或场景清单 JSON", &["glb", "gltf", "json"])
                            .pick_file()
                        {
                            let is_json = path
                                .extension()
                                .and_then(|e| e.to_str())
                                .map(|e| e.eq_ignore_ascii_case("json"))
                                .unwrap_or(false);
                            self.config.input_path = path.display().to_string();
                            if is_json {
                                self.config.mode = BakeMode::HlodOnly;
                                self.set_toast("已自动切换至“仅烘焙 HLOD”模式");
                            }
                        }
                    }
                });
                ui.end_row();

                ui.label("输出路径 (-o):");
                ui.add_enabled(
                    !is_running,
                    egui::TextEdit::singleline(&mut self.config.output_path)
                        .desired_width(ui.available_width() - 180.0)
                        .hint_text("留空则默认输出到输入文件所在目录"),
                );
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!is_running, egui::Button::new("选择目录..."))
                        .clicked()
                    {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.config.output_path = dir.display().to_string();
                        }
                    }
                    let out_dir = self.effective_output_dir();
                    let can_open = out_dir.as_ref().is_some_and(|p| p.exists());
                    if ui
                        .add_enabled(can_open, egui::Button::new("打开目录"))
                        .on_hover_text("在系统文件管理器中打开输出目录")
                        .clicked()
                    {
                        if let Some(dir) = out_dir {
                            open_directory_in_os(&dir);
                        }
                    }
                });
                ui.end_row();
            });

        let (cli_exe, cli_found) = resolve_cli_executable(&self.config.cli_path_override);
        egui::CollapsingHeader::new(if cli_found {
            RichText::new(format!("CLI 程序已就绪: {}", cli_exe.display()))
                .small()
                .color(Color32::from_rgb(100, 200, 130))
        } else {
            RichText::new(format!("未找到 CLI 程序: {}", cli_exe.display()))
                .small()
                .color(Color32::from_rgb(235, 110, 110))
        })
        .id_salt("cli_path_override_header")
        .default_open(!cli_found)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("自定义 CLI 路径:");
                ui.add_enabled(
                    !is_running,
                    egui::TextEdit::singleline(&mut self.config.cli_path_override)
                        .desired_width(ui.available_width() - 140.0)
                        .hint_text("留空自动查找同目录 makemeshlet.exe"),
                );
                if ui
                    .add_enabled(!is_running, egui::Button::new("选择..."))
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new().pick_file() {
                        self.config.cli_path_override = path.display().to_string();
                    }
                }
                if ui
                    .add_enabled(!is_running, egui::Button::new("自动"))
                    .clicked()
                {
                    self.config.cli_path_override.clear();
                }
            });
        });

        ui.add_space(2.0);
    }

    fn ui_params_panel(&mut self, ui: &mut egui::Ui, is_running: bool) {
        egui::ScrollArea::vertical()
            .id_salt("params_scroll")
            .show(ui, |ui| {
                ui.add_enabled_ui(!is_running, |ui| {
                    // 1. 基础与量化
                    egui::CollapsingHeader::new(RichText::new("1. 基础与量化").strong())
                        .default_open(true)
                        .show(ui, |ui| {
                            let enabled = matches!(self.config.mode, BakeMode::FullScene | BakeMode::SingleModel);
                            ui.add_enabled_ui(enabled, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("量化因子 (-q):")
                                        .on_hover_text("定点数对齐精度 1/2^x 厘米，默认 4 = 1/16 cm (0.0625 cm)");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.quantization)
                                            .range(0..=12),
                                    );
                                    let precision_cm = 1.0_f32 / (1u32 << self.config.quantization.min(12)) as f32;
                                    ui.label(RichText::new(format!("({precision_cm:.4} cm)")).small().weak());
                                });
                                ui.checkbox(
                                    &mut self.config.foliage_meshlet,
                                    "植被离散叶片 Meshlet 模式 (--foliage-meshlet)",
                                )
                                .on_hover_text(
                                    "启用空间邻近聚类与 sloppy 远景兜底简化（场景模式下也可通过节点 bevy_foliage=true 逐物体启用）",
                                );
                            });
                            if !enabled {
                                ui.label(RichText::new("当前仅 VLM / 仅 HLOD 模式会跳过常规 Meshlet 构建").small().weak());
                            }
                        });

                    ui.add_space(6.0);

                    // 2. 场景导出与分块流送
                    egui::CollapsingHeader::new(RichText::new("2. 场景导出与分块流送 (--scene)").strong())
                        .default_open(self.config.mode == BakeMode::FullScene)
                        .show(ui, |ui| {
                            let enabled = self.config.mode == BakeMode::FullScene;
                            if !enabled {
                                ui.label(RichText::new("仅在“完整场景 (--scene)”模式下生效").small().weak());
                            }
                            ui.add_enabled_ui(enabled, |ui| {
                                ui.checkbox(&mut self.config.export_textures, "导出 PBR 贴图 (--export-textures)")
                                    .on_hover_text("导出 sRGB / Normal / ORM 贴图至 textures/ 子目录");
                                ui.horizontal(|ui| {
                                    ui.label("最大贴图边长 (px):")
                                        .on_hover_text("--max-texture-size，超过此尺寸按比例降采样，0 表示不限制；核显推荐 1024 或 512");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.max_texture_size)
                                            .range(0..=8192)
                                            .speed(64),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.checkbox(
                                        &mut self.config.max_normal_size_custom,
                                        "单独设置法线贴图上限 (--max-normal-size):",
                                    )
                                    .on_hover_text("不勾选时跟随 --max-texture-size；0 表示不限制");
                                    ui.add_enabled(
                                        self.config.max_normal_size_custom,
                                        egui::DragValue::new(&mut self.config.max_normal_size)
                                            .range(0..=8192)
                                            .speed(64),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.checkbox(
                                        &mut self.config.max_orm_size_custom,
                                        "单独设置 ORM 贴图上限 (--max-orm-size):",
                                    )
                                    .on_hover_text("不勾选时跟随 --max-texture-size；0 表示不限制");
                                    ui.add_enabled(
                                        self.config.max_orm_size_custom,
                                        egui::DragValue::new(&mut self.config.max_orm_size)
                                            .range(0..=8192)
                                            .speed(64),
                                    );
                                });
                                ui.checkbox(&mut self.config.no_pack_orm, "禁用自动 ORM 打包 (--no-pack-orm)")
                                    .on_hover_text("默认自动合并 Occlusion + MetallicRoughness 为单张 ORM 贴图");

                                ui.separator();

                                ui.checkbox(&mut self.config.no_merge, "禁用按材质静态合并 (--no-merge)")
                                    .on_hover_text("保留各节点独立实例与坐标（仍去重共享 Mesh）");
                                ui.horizontal(|ui| {
                                    ui.label("空间分块边长 (m):")
                                        .on_hover_text("静态合批空间自动切分网格尺寸（米），0 表示禁用");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.grid_size)
                                            .range(0.0..=500.0)
                                            .speed(0.5),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.label("单批次最大三角面:")
                                        .on_hover_text("单个静态 Meshlet 批次的最大三角形数上限，0 表示不限制");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.max_batch_tris)
                                            .range(0..=5_000_000)
                                            .speed(5000),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.label("自动实例化阈值:")
                                        .on_hover_text("同一图元出现 >= N 次时自动局部实例化复用，0 表示禁用");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.auto_instance_min)
                                            .range(0..=1000),
                                    );
                                });
                                ui.checkbox(
                                    &mut self.config.lod_keep_blend,
                                    "MESH3D_LOD 保留 Blend (--lod-keep-blend)",
                                )
                                .on_hover_text("默认自动转为 AlphaMode::Mask 以避免透明通道过绘瓶颈");

                                ui.label("动态节点前缀 (--dynamic-prefix):")
                                    .on_hover_text("用逗号、分号或换行分隔，例如: Wheel_, Door_");
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.config.dynamic_prefixes_text)
                                        .desired_width(f32::INFINITY)
                                        .hint_text("如: Wheel_, Door_"),
                                );
                            });
                        });

                    ui.add_space(6.0);

                    // 3. 场景裁剪、节点过滤与断点续传
                    let is_json_input = self.config.is_json_input();
                    egui::CollapsingHeader::new(
                        RichText::new("3. 场景裁剪、节点过滤与断点续传").strong(),
                    )
                    .default_open(matches!(self.config.mode, BakeMode::FullScene | BakeMode::VlmOnly))
                    .show(ui, |ui| {
                        let enabled = matches!(self.config.mode, BakeMode::FullScene | BakeMode::VlmOnly)
                            || (self.config.mode == BakeMode::HlodOnly && !is_json_input);
                        if !enabled {
                            ui.label(
                                RichText::new("仅在完整场景 / 仅重烘 VLM / HLOD-Only(.glb) 模式下生效")
                                    .small()
                                    .weak(),
                            );
                        }
                        ui.add_enabled_ui(enabled, |ui| {
                            ui.checkbox(&mut self.config.resume, "断点续传 (--resume)")
                                .on_hover_text(
                                    "跳过输出目录中已存在且非空的 .meshlet_mesh / .mesh3d_lod / .ktx2 / .dds / VLM 文件",
                                );

                            ui.separator();

                            ui.checkbox(
                                &mut self.config.crop_aabb_enabled,
                                "启用世界空间 AABB 裁剪 (--crop-aabb)",
                            )
                            .on_hover_text("零 IO 访问器包围盒过滤，仅处理与裁剪盒相交的图元");
                            ui.add_enabled_ui(self.config.crop_aabb_enabled, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Min (x, y, z):");
                                    for i in 0..3 {
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.crop_aabb_min[i])
                                                .range(-100_000.0..=100_000.0)
                                                .speed(0.5),
                                        );
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Max (x, y, z):");
                                    for i in 0..3 {
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.crop_aabb_max[i])
                                                .range(-100_000.0..=100_000.0)
                                                .speed(0.5),
                                        );
                                    }
                                });
                            });

                            ui.separator();

                            ui.label("仅保留匹配节点子树 (--filter-node):")
                                .on_hover_text("每行一条正则；名称或祖先名称命中才保留");
                            ui.add(
                                egui::TextEdit::multiline(&mut self.config.filter_nodes_text)
                                    .desired_rows(2)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("每行一条正则，如 ^Sponza_"),
                            );
                            ui.label("跳过匹配节点子树 (--skip-node):")
                                .on_hover_text("每行一条正则；命中节点及其全部子树会被跳过");
                            ui.add(
                                egui::TextEdit::multiline(&mut self.config.skip_nodes_text)
                                    .desired_rows(2)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("每行一条正则，如 ^Collision_"),
                            );
                            ui.label("跳过匹配网格/材质图元 (--skip-mesh):")
                                .on_hover_text("每行一条正则；网格名、材质名或节点名命中即跳过该图元");
                            ui.add(
                                egui::TextEdit::multiline(&mut self.config.skip_meshes_text)
                                    .desired_rows(2)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("每行一条正则，如 ^Skybox"),
                            );
                        });
                    });

                    ui.add_space(6.0);

                    // 4. 几何预处理与精度预算
                    egui::CollapsingHeader::new(
                        RichText::new("4. 几何预处理与精度预算 (--scene)").strong(),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        let enabled = self.config.mode == BakeMode::FullScene;
                        if !enabled {
                            ui.label(
                                RichText::new("仅在“完整场景 (--scene)”模式下生效")
                                    .small()
                                    .weak(),
                            );
                        }
                        ui.add_enabled_ui(enabled, |ui| {
                            ui.horizontal(|ui| {
                                ui.label("单图元三角面硬上限:")
                                    .on_hover_text(
                                        "--max-prim-tris，超出时自动 meshopt 简化至此上限；0 表示不限制",
                                    );
                                ui.add(
                                    egui::DragValue::new(&mut self.config.max_prim_tris)
                                        .range(0..=5_000_000)
                                        .speed(5000),
                                );
                            });
                            ui.horizontal(|ui| {
                                ui.label("双层流送代理面数上限:")
                                    .on_hover_text(
                                        "--proxy-max-tris，>0 时为高模生成伴随 `*_proxy.meshlet_mesh`；0 表示禁用",
                                    );
                                ui.add(
                                    egui::DragValue::new(&mut self.config.proxy_max_tris)
                                        .range(0..=5_000_000)
                                        .speed(5000),
                                );
                            });
                            ui.checkbox(
                                &mut self.config.rebuild_proxies,
                                "增量重烘所有代理网格 (--rebuild-proxies)",
                            )
                            .on_hover_text("配合 --resume 跳过已导出的贴图与完好高模，仅重生成代理网格");

                            ui.separator();

                            ui.horizontal(|ui| {
                                ui.checkbox(
                                    &mut self.config.presimplify_enabled,
                                    "全局预简化 (--presimplify-ratio):",
                                )
                                .on_hover_text("在构建 Meshlet/VLM 前用 meshopt 全局减面");
                                ui.add_enabled(
                                    self.config.presimplify_enabled,
                                    egui::DragValue::new(&mut self.config.presimplify_ratio)
                                        .range(0.05..=1.0)
                                        .speed(0.01),
                                );
                            });
                            ui.label("按正则预简化规则 (--presimplify-rule):")
                                .on_hover_text("每行一条 `REGEX=RATIO`，按顺序命中第一条");
                            ui.add(
                                egui::TextEdit::multiline(&mut self.config.presimplify_rules_text)
                                    .desired_rows(2)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("每行一条，如 ^Tree_=0.35"),
                            );
                            ui.label("近景高精度加成规则 (--detail-boost-rule):")
                                .on_hover_text(
                                    "每行一条 `REGEX=MAX_TRIS[:ERR_MM]`，命中图元使用更大三角预算与绝对误差上限",
                                );
                            ui.add(
                                egui::TextEdit::multiline(&mut self.config.detail_boost_rules_text)
                                    .desired_rows(2)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("每行一条，如 ^Hero_=80000:2"),
                            );
                            ui.horizontal(|ui| {
                                ui.label("植被 LOD 切换距离 (m):")
                                    .on_hover_text(
                                        "--foliage-lod-dists，格式 d0,d1,d2，如 18,45,90；留空使用默认",
                                    );
                                ui.add(
                                    egui::TextEdit::singleline(
                                        &mut self.config.foliage_lod_dists_text,
                                    )
                                    .desired_width(f32::INFINITY)
                                    .hint_text("18,45,90"),
                                );
                            });
                        });
                    });

                    ui.add_space(6.0);

                    // 5. 静态逐顶点 AO
                    egui::CollapsingHeader::new(RichText::new("5. 静态逐顶点 AO 烘焙").strong())
                        .default_open(false)
                        .show(ui, |ui| {
                            let mode_supports_ao = matches!(self.config.mode, BakeMode::FullScene | BakeMode::SingleModel);
                            if !mode_supports_ao {
                                ui.label(RichText::new("仅 VLM / 仅 HLOD 模式下自动关闭顶点 AO").small().weak());
                            }
                            ui.add_enabled_ui(mode_supports_ao, |ui| {
                                ui.checkbox(&mut self.config.no_ao, "禁用逐顶点 AO (--no-ao)");
                                ui.add_enabled_ui(!self.config.no_ao, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label("半球采样数:");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.ao_samples)
                                                .range(1..=512),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("遮蔽半径 (m):");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.ao_radius)
                                                .range(0.05..=50.0)
                                                .speed(0.05),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("对比度幂指数:");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.ao_power)
                                                .range(0.1..=5.0)
                                                .speed(0.05),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut self.config.ao_bias_custom, "自定义射线偏移 (m):");
                                        ui.add_enabled(
                                            self.config.ao_bias_custom,
                                            egui::DragValue::new(&mut self.config.ao_bias)
                                                .range(0.0001..=0.1)
                                                .speed(0.0005),
                                        );
                                    });
                                    if self.config.mode == BakeMode::FullScene {
                                        ui.horizontal(|ui| {
                                            ui.label("AO BVH 代理面数上限:")
                                                .on_hover_text(
                                                    "--ao-max-tris，默认 4000000，避免百亿面级场景实时展开 OOM；0 表示不限制",
                                                );
                                            ui.add(
                                                egui::DragValue::new(&mut self.config.ao_max_tris)
                                                    .range(0..=100_000_000)
                                                    .speed(100_000),
                                            );
                                        });
                                    }
                                });
                            });
                        });

                    ui.add_space(6.0);

                    // 6. Virtual Lightmap (VLM)
                    egui::CollapsingHeader::new(RichText::new("6. Virtual Lightmap (VLM) 烘焙").strong())
                        .default_open(matches!(self.config.mode, BakeMode::FullScene | BakeMode::VlmOnly))
                        .show(ui, |ui| {
                            let mode_supports_vlm = matches!(self.config.mode, BakeMode::FullScene | BakeMode::VlmOnly);
                            if !mode_supports_vlm {
                                ui.label(RichText::new("仅在“完整场景”或“仅重烘 VLM”模式下生效").small().weak());
                            }
                            ui.add_enabled_ui(mode_supports_vlm, |ui| {
                                if self.config.mode == BakeMode::FullScene {
                                    ui.checkbox(&mut self.config.no_vlm, "禁用 VLM 光照贴图 (--no-vlm)");
                                }
                                let vlm_enabled = self.config.mode == BakeMode::VlmOnly || !self.config.no_vlm;
                                ui.add_enabled_ui(vlm_enabled, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label("GI L0 纹素尺寸 (m):")
                                            .on_hover_text("默认 0.06m (6cm)，单 8x8 砖块覆盖 48cm x 48cm");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_texel_size)
                                                .range(0.01..=1.0)
                                                .speed(0.005),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("GI 安全砖块上限:")
                                            .on_hover_text("--vlm-max-tiles，默认 240000；超出后仅对 GI 自动放大纹素尺寸，防止突破 DX12 512MB GI 缓存上限");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_max_tiles)
                                                .range(10_000..=1_000_000)
                                                .speed(10_000),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("VLM 几何总面数上限:")
                                            .on_hover_text("--vlm-max-tris，超出时用 meshopt 自动生成粗糙代理几何进行光线追踪；0 表示不限制");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_max_tris)
                                                .range(0..=50_000_000)
                                                .speed(100_000),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("LOD 层级数 (1..=3):");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_levels)
                                                .range(1..=3),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("路径追踪采样数 (spp):");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_samples)
                                                .range(1..=512),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("间接反弹次数 (bounces):");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_bounces)
                                                .range(0..=8),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("太阳软阴影角 (°):")
                                            .on_hover_text("--vlm-sun-angle-deg，默认 1.2°；>0 发射多条锥形软阴影射线，0 为硬阴影");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_sun_angle_deg)
                                                .range(0.0..=15.0)
                                                .speed(0.05),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("太阳阴影射线数:")
                                            .on_hover_text("--vlm-shadow-rays，默认 24；仅在软阴影角 > 0 时生效");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_shadow_rays)
                                                .range(1..=64),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("间接光 GI 倍率:");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_gi_scale)
                                                .range(0.0..=5.0)
                                                .speed(0.05),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("天光烘焙倍率:")
                                            .on_hover_text("--vlm-sky-scale，默认 1.0；调整离线天光基础照度以控制阴影亮度与冷暖比例");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_sky_scale)
                                                .range(0.0..=5.0)
                                                .speed(0.05),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("灯具避让半径 (m):")
                                            .on_hover_text("点/聚光灯射线终点避让半径，跳过灯罩自身几何");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_light_clearance)
                                                .range(0.0..=5.0)
                                                .speed(0.02),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("局部光软阴影半径 (m):");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_light_radius)
                                                .range(0.0..=2.0)
                                                .speed(0.01),
                                        );
                                    });
                                    ui.horizontal(|ui| {
                                        ui.checkbox(
                                            &mut self.config.vlm_alpha_mask_shadows,
                                            "静态 AlphaMask 透射投射阴影",
                                        )
                                        .on_hover_text("让静态树叶/镂空 AlphaMode::Mask 物体穿透 Alpha 遮罩投射树影到地面（0 表面砖块，动态植被可在 Blender 标记跳过）");
                                        if self.config.vlm_alpha_mask_shadows {
                                            ui.label("遮罩上限:");
                                            ui.add(
                                                egui::DragValue::new(
                                                    &mut self.config.vlm_alpha_mask_size,
                                                )
                                                .range(64..=1024)
                                                .speed(16),
                                            );
                                        }
                                    });
                                    ui.checkbox(
                                        &mut self.config.no_vlm_directional,
                                        "禁用方向辐射照度梯度图集 (--no-vlm-directional)",
                                    )
                                    .on_hover_text(
                                        "禁用 .vlm.bin v3 方向梯度图集，回退 v1/v2 运行时环境光比值法线重光照",
                                    );
                                    ui.checkbox(
                                        &mut self.config.no_vlm_translucent,
                                        "禁用半透明彩色透射阴影 (--no-vlm-translucent)",
                                    )
                                    .on_hover_text(
                                        "关闭玻璃 / AlphaBlend / MESH3D_TRANS 物件的随机彩色滤光透射与色溢烘焙",
                                    );

                                    ui.separator();
                                    ui.label(
                                        RichText::new("独立高精度太阳阴影层 (R8Unorm 2D Array)")
                                            .small()
                                            .strong(),
                                    );
                                    ui.horizontal(|ui| {
                                        ui.label("阴影 L0 纹素尺寸 (m):")
                                            .on_hover_text("--vlm-shadow-texel-size，默认 0.04m (4cm)；设为 0 禁用独立阴影层并回退 GI Alpha");
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.vlm_shadow_texel_size)
                                                .range(0.0..=1.0)
                                                .speed(0.005),
                                        );
                                    });
                                    ui.add_enabled_ui(self.config.vlm_shadow_texel_size > 0.0, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label("阴影 LOD 层数 (1..=2):")
                                                .on_hover_text("--vlm-shadow-levels，默认 1");
                                            ui.add(
                                                egui::DragValue::new(&mut self.config.vlm_shadow_levels)
                                                    .range(1..=2),
                                            );
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label("阴影安全砖块上限:")
                                                .on_hover_text("--vlm-shadow-max-tiles，默认 800000；每层 4090x4090 R8Unorm 容纳 167281 砖块 (约 16 MB/层)");
                                            ui.add(
                                                egui::DragValue::new(&mut self.config.vlm_shadow_max_tiles)
                                                    .range(0..=4_000_000)
                                                    .speed(20_000),
                                            );
                                            if self.config.vlm_shadow_max_tiles > 0 {
                                                let est_layers = self.config.vlm_shadow_max_tiles.div_ceil(167_281);
                                                let est_mb = est_layers * 16;
                                                ui.label(
                                                    RichText::new(format!("(≤{est_layers} 层, ~{est_mb} MB)"))
                                                        .small()
                                                        .weak(),
                                                );
                                            }
                                        });
                                        ui.checkbox(
                                            &mut self.config.no_vlm_sparse_shadow,
                                            "禁用稀疏边缘压缩 (--no-vlm-sparse-shadow)",
                                        )
                                        .on_hover_text(
                                            "默认剔除全亮/全暗一致砖块，仅对半影边缘砖块做足迹膨胀；禁用后退化为全砖块密集阴影层",
                                        );
                                    });

                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut self.config.vlm_cpu, "强制使用 CPU 后端 (--vlm-cpu)")
                                            .on_hover_text("默认优先使用 headless wgpu GPU Compute 加速，失败自动回退 CPU");
                                        ui.add_enabled(!self.config.vlm_cpu, egui::DragValue::new(&mut self.config.vlm_gpu_duty)
                                            .range(0.30..=1.0)
                                            .speed(0.01))
                                            .on_hover_text("--vlm-gpu-duty，GPU 烘焙占空比上限；1.0 表示无人值守满载全速");
                                    });
                                });
                            });
                        });

                    ui.add_space(6.0);

                    // 7. 3D Irradiance Volume 探针
                    egui::CollapsingHeader::new(
                        RichText::new("7. 3D Irradiance 探针烘焙").strong(),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        let enabled = matches!(self.config.mode, BakeMode::FullScene | BakeMode::VlmOnly);
                        if !enabled {
                            ui.label(
                                RichText::new("仅在“完整场景”或“仅重烘 VLM”模式下生效")
                                    .small()
                                    .weak(),
                            );
                        }
                        ui.add_enabled_ui(enabled, |ui| {
                            ui.checkbox(
                                &mut self.config.no_probes,
                                "禁用 3D Irradiance 探针 (--no-probes)",
                            )
                            .on_hover_text("关闭随 VLM 同步烘焙的 .irradiance.ktx2 探针体积");
                            ui.add_enabled_ui(!self.config.no_probes, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("探针分辨率 (x, y, z):")
                                        .on_hover_text("--probe-res，默认 24,8,24");
                                    for i in 0..3 {
                                        ui.add(
                                            egui::DragValue::new(&mut self.config.probe_res[i])
                                                .range(1..=256),
                                        );
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.label("每轴半球采样数 (spp):")
                                        .on_hover_text("--probe-spp，默认 64");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.probe_spp)
                                            .range(8..=1024),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.checkbox(
                                        &mut self.config.probe_height_band_enabled,
                                        "裁剪垂直活动高度带 (--probe-height-band):",
                                    )
                                    .on_hover_text("适用有限高低差关卡，格式 min_y,max_y");
                                    ui.add_enabled(
                                        self.config.probe_height_band_enabled,
                                        egui::DragValue::new(&mut self.config.probe_height_min)
                                            .range(-10_000.0..=10_000.0)
                                            .speed(0.5),
                                    );
                                    ui.add_enabled(
                                        self.config.probe_height_band_enabled,
                                        egui::DragValue::new(&mut self.config.probe_height_max)
                                            .range(-10_000.0..=10_000.0)
                                            .speed(0.5),
                                    );
                                });
                            });
                        });
                    });

                    ui.add_space(6.0);

                    // 8. 环境光照与太阳覆盖
                    egui::CollapsingHeader::new(
                        RichText::new("8. 环境光照与太阳覆盖").strong(),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        let enabled = matches!(self.config.mode, BakeMode::FullScene | BakeMode::VlmOnly);
                        if !enabled {
                            ui.label(
                                RichText::new("仅在“完整场景”或“仅重烘 VLM”模式下生效")
                                    .small()
                                    .weak(),
                            );
                        }
                        ui.add_enabled_ui(enabled, |ui| {
                            ui.horizontal(|ui| {
                                ui.label("World HDRI (--hdri):")
                                    .on_hover_text("显式指定环境贴图路径，覆盖 glTF extras / 旁路 JSON");
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.config.hdri_path)
                                        .desired_width(ui.available_width() - 130.0)
                                        .hint_text("留空沿用场景内嵌 HDRI 配置"),
                                );
                                if ui.button("选择...").clicked()
                                    && let Some(path) = rfd::FileDialog::new()
                                        .add_filter("HDRI 环境贴图", &["hdr"])
                                        .pick_file()
                                {
                                    self.config.hdri_path = path.display().to_string();
                                }
                                if ui.button("清除").clicked() {
                                    self.config.hdri_path.clear();
                                }
                            });
                            let hdri_set = !self.config.hdri_path.trim().is_empty();
                            ui.add_enabled_ui(hdri_set, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("HDRI 强度倍率:")
                                        .on_hover_text("--hdri-strength，默认 1.0");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.hdri_strength)
                                            .range(0.0..=20.0)
                                            .speed(0.05),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.label("HDRI 偏航角 (°):")
                                        .on_hover_text("--hdri-yaw，默认 0.0");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.hdri_yaw)
                                            .range(-360.0..=360.0)
                                            .speed(0.5),
                                    );
                                });
                            });

                            ui.separator();
                            ui.label(
                                RichText::new("主平行光（太阳）覆盖，未勾选项沿用场景灯光")
                                    .small()
                                    .weak(),
                            );
                            ui.horizontal(|ui| {
                                ui.checkbox(
                                    &mut self.config.sun_dir_enabled,
                                    "覆盖方向 (--sun-dir):",
                                )
                                .on_hover_text("指向光源的单位向量 x,y,z");
                                for i in 0..3 {
                                    ui.add_enabled(
                                        self.config.sun_dir_enabled,
                                        egui::DragValue::new(&mut self.config.sun_dir[i])
                                            .range(-1.0..=1.0)
                                            .speed(0.01),
                                    );
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.checkbox(
                                    &mut self.config.sun_color_enabled,
                                    "覆盖颜色 (--sun-color):",
                                )
                                .on_hover_text("线性 RGB 颜色");
                                for i in 0..3 {
                                    ui.add_enabled(
                                        self.config.sun_color_enabled,
                                        egui::DragValue::new(&mut self.config.sun_color[i])
                                            .range(0.0..=20.0)
                                            .speed(0.01),
                                    );
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.checkbox(
                                    &mut self.config.sun_illuminance_enabled,
                                    "覆盖照度 (--sun-illuminance):",
                                )
                                .on_hover_text("单位 lux，注入太阳时默认 22000");
                                ui.add_enabled(
                                    self.config.sun_illuminance_enabled,
                                    egui::DragValue::new(&mut self.config.sun_illuminance)
                                        .range(0.0..=200_000.0)
                                        .speed(100.0),
                                );
                            });
                        });
                    });

                    ui.add_space(6.0);

                    // 9. 多 Zone 光照分区
                    egui::CollapsingHeader::new(
                        RichText::new("9. 多 Zone 光照分区").strong(),
                    )
                    .default_open(self.config.zone_size > 0.0)
                    .show(ui, |ui| {
                        let enabled = matches!(self.config.mode, BakeMode::FullScene | BakeMode::VlmOnly);
                        if !enabled {
                            ui.label(
                                RichText::new("仅在“完整场景”或“仅重烘 VLM”模式下生效")
                                    .small()
                                    .weak(),
                            );
                        }
                        ui.add_enabled_ui(enabled, |ui| {
                            ui.horizontal(|ui| {
                                ui.label("XZ 分区尺寸 (m):")
                                    .on_hover_text("--zone-size，0 表示全局单一 VLM + 探针；>0 启用分区热切换");
                                ui.add(
                                    egui::DragValue::new(&mut self.config.zone_size)
                                        .range(0.0..=1000.0)
                                        .speed(0.5),
                                );
                            });
                            ui.horizontal(|ui| {
                                ui.label("边界遮挡外扩 (m):")
                                    .on_hover_text("--zone-overlap，默认 6.0，防止边界反弹看到虚空");
                                ui.add(
                                    egui::DragValue::new(&mut self.config.zone_overlap)
                                        .range(0.0..=200.0)
                                        .speed(0.5),
                                );
                            });
                            ui.horizontal(|ui| {
                                ui.label("分区烘焙过滤 (--zone-filter):")
                                    .on_hover_text("仅烘焙匹配的分区 ID 子串，逗号分隔；其余分区保留磁盘已有结果");
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.config.zone_filter_text)
                                        .desired_width(f32::INFINITY)
                                        .hint_text("如: zone_1_0,zone_1_-1"),
                                );
                            });
                            if self.config.zone_size <= 0.0 {
                                ui.label(
                                    RichText::new("当前为单 Zone 模式，分区过滤不会生效")
                                        .small()
                                        .weak(),
                                );
                            }
                        });
                    });

                    ui.add_space(6.0);

                    // 10. 区块合并 HLOD 远景代理
                    egui::CollapsingHeader::new(
                        RichText::new("10. 区块合并 HLOD 远景代理 (--hlod-auto / --hlod-only)").strong(),
                    )
                    .default_open(self.config.mode == BakeMode::HlodOnly || self.config.hlod_auto)
                    .show(ui, |ui| {
                        let mode_supports_hlod = matches!(self.config.mode, BakeMode::FullScene | BakeMode::HlodOnly);
                        if !mode_supports_hlod {
                            ui.label(
                                RichText::new("仅在“完整场景”或“仅烘焙 HLOD”模式下生效")
                                    .small()
                                    .weak(),
                            );
                        }
                        ui.add_enabled_ui(mode_supports_hlod, |ui| {
                            if self.config.mode == BakeMode::FullScene {
                                ui.checkbox(
                                    &mut self.config.hlod_auto,
                                    "启用自动区块合并 HLOD (--hlod-auto)",
                                )
                                .on_hover_text(
                                    "将远景 Landmark/Architecture 静态分块与 HLOD_PROXY 烘焙为 Mesh3dLod v2 低面代理，绕开 Meshlet 常驻池瓶颈",
                                );
                            } else if self.config.mode == BakeMode::HlodOnly {
                                ui.label(
                                    RichText::new("当前为 --hlod-only 增量模式（可直接输入 .meshlet_scene.json 零重烘）")
                                        .small()
                                        .color(Color32::from_rgb(130, 200, 255)),
                                );
                            }

                            let hlod_active = self.config.mode == BakeMode::HlodOnly
                                || (self.config.mode == BakeMode::FullScene && self.config.hlod_auto);
                            ui.add_enabled_ui(hlod_active, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("合批网格边长 (m):")
                                        .on_hover_text("--hlod-cell-size，默认 20.0；控制空间合批网格单元尺寸");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.hlod_cell_size)
                                            .range(8.0..=200.0)
                                            .speed(1.0),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.label("切换距离阈值 (m):")
                                        .on_hover_text("--hlod-switch-dist，默认 25.0；子块就绪后原子替换 HLOD");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.hlod_switch_dist)
                                            .range(8.0..=300.0)
                                            .speed(1.0),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.label("单集群目标三角面:")
                                        .on_hover_text("--hlod-target-tris，默认 12000（按 matte/metal 双桶面积占比分配）");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.hlod_target_tris)
                                            .range(200..=50_000)
                                            .speed(200),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.label("纳入层级 (--hlod-tiers):")
                                        .on_hover_text("逗号分隔，默认 Landmark,Architecture");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.config.hlod_tiers_text)
                                            .desired_width(f32::INFINITY)
                                            .hint_text("Landmark,Architecture"),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.label("简化策略 (--hlod-mode):")
                                        .on_hover_text("auto=高密集群自动切换体素 Surface Nets 外壳；remesh=强制体素外壳；simplify=仅拓扑简化");
                                    egui::ComboBox::from_id_salt("hlod_mode_combo")
                                        .selected_text(self.config.hlod_mode.as_str())
                                        .show_ui(ui, |ui| {
                                            for opt in ["auto", "remesh", "simplify"] {
                                                ui.selectable_value(
                                                    &mut self.config.hlod_mode,
                                                    opt.to_string(),
                                                    opt,
                                                );
                                            }
                                        });
                                    ui.label("体素边长 (m):")
                                        .on_hover_text("--hlod-voxel-size，默认 0.12；控制 remesh/auto 模式的 Surface Nets 体素精度");
                                    ui.add(
                                        egui::DragValue::new(&mut self.config.hlod_voxel_size)
                                            .range(0.08..=1.0)
                                            .speed(0.02),
                                    );
                                    ui.label("图集 (px):")
                                        .on_hover_text("--hlod-atlas-size，默认 512；0=纯顶点色，>0 为每个 HLOD 集群烘焙 Albedo+AO 贴图");
                                    egui::ComboBox::from_id_salt("hlod_atlas_size_combo")
                                        .selected_text(format!("{}", self.config.hlod_atlas_size))
                                        .show_ui(ui, |ui| {
                                            for sz in [0u32, 256, 512, 1024] {
                                                ui.selectable_value(
                                                    &mut self.config.hlod_atlas_size,
                                                    sz,
                                                    if sz == 0 { "0 (纯顶点色)".to_string() } else { format!("{sz}") },
                                                );
                                            }
                                        });
                                });
                                ui.horizontal(|ui| {
                                    ui.label("分组规则 (--hlod-groups-json):")
                                        .on_hover_text("可选手动分组规则与排除正则 JSON 文件");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.config.hlod_groups_json_path)
                                            .desired_width(ui.available_width() - 130.0)
                                            .hint_text("留空仅使用默认网格与 glTF 节点 HLOD 标签"),
                                    );
                                    if ui.button("选择...").clicked()
                                        && let Some(path) = rfd::FileDialog::new()
                                            .add_filter("HLOD 分组规则 JSON", &["json"])
                                            .pick_file()
                                    {
                                        self.config.hlod_groups_json_path = path.display().to_string();
                                    }
                                    if ui.button("清除").clicked() {
                                        self.config.hlod_groups_json_path.clear();
                                    }
                                });
                            });
                        });
                    });
                });
            });
    }

    fn ui_bottom_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let is_running = self.running.is_some();
        let (cli_exe, cli_found) = resolve_cli_executable(&self.config.cli_path_override);
        let args = self.config.build_cli_args();
        let mut preview = format_command_preview(&cli_exe, &args);

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("等效命令:").small().strong());
            ui.add(
                egui::TextEdit::singleline(&mut preview)
                    .interactive(false)
                    .font(TextStyle::Monospace)
                    .desired_width(ui.available_width() - 90.0),
            );
            if ui.button("复制命令").clicked() {
                ctx.copy_text(preview.clone());
                self.set_toast("已复制命令行到剪贴板");
            }
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let can_start = !is_running && cli_found && !self.config.input_path.trim().is_empty();
            let start_btn = egui::Button::new(RichText::new("▶ 开始烘焙").strong())
                .min_size(egui::vec2(120.0, 32.0));
            if ui.add_enabled(can_start, start_btn).clicked() {
                self.start_bake(ctx);
            }

            let stop_btn = egui::Button::new(
                RichText::new("■ 强制停止")
                    .strong()
                    .color(if is_running {
                        Color32::WHITE
                    } else {
                        Color32::GRAY
                    }),
            )
            .fill(if is_running {
                Color32::from_rgb(175, 45, 45)
            } else {
                ui.visuals().widgets.inactive.bg_fill
            })
            .min_size(egui::vec2(105.0, 32.0));
            if ui.add_enabled(is_running, stop_btn).clicked() {
                self.stop_bake();
            }

            ui.separator();

            match &self.status {
                RunStatus::Idle => {
                    ui.label(RichText::new("状态: 空闲").weak());
                }
                RunStatus::Running { stage, progress } => {
                    let elapsed = self
                        .running
                        .as_ref()
                        .map(|j| format_duration(j.started_at.elapsed()))
                        .unwrap_or_default();
                    let bar = egui::ProgressBar::new(progress.unwrap_or(0.0))
                        .animate(true)
                        .show_percentage()
                        .desired_width(180.0);
                    ui.add(bar);
                    ui.label(RichText::new(format!("已用时 {elapsed} | {stage}")).small());
                }
                RunStatus::Finished {
                    success,
                    cancelled,
                    code,
                    elapsed,
                } => {
                    if *cancelled {
                        ui.label(
                            RichText::new(format!("已停止（耗时 {}）", format_duration(*elapsed)))
                                .color(Color32::from_rgb(230, 180, 70)),
                        );
                    } else if *success {
                        ui.label(
                            RichText::new(format!("✓ 烘焙完成（耗时 {}）", format_duration(*elapsed)))
                                .strong()
                                .color(Color32::from_rgb(100, 210, 130)),
                        );
                    } else {
                        ui.label(
                            RichText::new(format!(
                                "✗ 烘焙失败（退出码 {:?}，耗时 {}）",
                                code,
                                format_duration(*elapsed)
                            ))
                            .strong()
                            .color(Color32::from_rgb(235, 100, 100)),
                        );
                    }
                }
                RunStatus::SpawnFailed(err) => {
                    ui.label(RichText::new(err).color(Color32::from_rgb(235, 100, 100)));
                }
            }

            if let Some((msg, at)) = &self.toast_message {
                if at.elapsed() < Duration::from_secs(3) {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(msg)
                                .small()
                                .color(Color32::from_rgb(130, 200, 255)),
                        );
                    });
                    ctx.request_repaint_after(Duration::from_millis(500));
                }
            }
        });
        ui.add_space(4.0);
    }

    fn ui_console_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("实时输出日志 ({} 行)", self.logs.len())).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("清空").clicked() {
                    self.logs.clear();
                }
                if ui.button("复制全部日志").clicked() {
                    let all: String = self
                        .logs
                        .iter()
                        .map(|l| l.text.as_str())
                        .collect::<Vec<_>>()
                        .join("\n");
                    ctx.copy_text(all);
                    self.set_toast("已复制全部日志到剪贴板");
                }
                ui.checkbox(&mut self.auto_scroll, "自动滚底");
            });
        });

        ui.add_space(4.0);

        let console_frame = egui::Frame::NONE
            .fill(Color32::from_rgb(18, 20, 24))
            .stroke(egui::Stroke::new(1.0_f32, Color32::from_rgb(50, 55, 65)))
            .inner_margin(egui::Margin::same(8))
            .corner_radius(4.0);

        console_frame.show(ui, |ui| {
            ui.set_min_size(ui.available_size());
            let row_height = ui.text_style_height(&TextStyle::Monospace) + 2.0;
            let total_rows = self.logs.len();

            egui::ScrollArea::both()
                .id_salt("console_log_scroll")
                .auto_shrink([false, false])
                .stick_to_bottom(self.auto_scroll)
                .show_rows(ui, row_height, total_rows, |ui, row_range| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                    for row in row_range {
                        let line = &self.logs[row];
                        let color = match line.kind {
                            LogKind::Stderr => Color32::from_rgb(245, 130, 110),
                            LogKind::System => Color32::from_rgb(120, 195, 255),
                            LogKind::Stdout => {
                                let trimmed = line.text.trim_start();
                                if trimmed.starts_with('[') && trimmed.contains('/') {
                                    Color32::from_rgb(110, 225, 215)
                                } else if trimmed.starts_with("===") {
                                    Color32::from_rgb(150, 210, 160)
                                } else {
                                    Color32::from_rgb(220, 224, 230)
                                }
                            }
                        };
                        ui.label(
                            RichText::new(&line.text)
                                .font(egui::FontId::monospace(13.0))
                                .color(color),
                        );
                    }
                });
        });
    }
}

impl eframe::App for MakemeshletGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_running_job(ctx);
        self.handle_dropped_files(ctx);

        let is_running = self.running.is_some();

        egui::TopBottomPanel::top("top_io_panel")
            .resizable(false)
            .show(ctx, |ui| {
                self.ui_top_panel(ui, is_running);
            });

        egui::TopBottomPanel::bottom("bottom_action_panel")
            .resizable(false)
            .show(ctx, |ui| {
                self.ui_bottom_panel(ui, ctx);
            });

        egui::SidePanel::left("left_params_panel")
            .resizable(true)
            .default_width(390.0)
            .min_width(300.0)
            .max_width(560.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                self.ui_params_panel(ui, is_running);
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            self.ui_console_panel(ui, ctx);
        });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        save_config(&self.config);
        if let Some(mut job) = self.running.take() {
            let _ = job.child.kill();
            let _ = job.child.wait();
        }
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("makemeshlet - Bevy 离线网格与光照烘焙工具")
            .with_inner_size([1200.0, 780.0])
            .with_min_inner_size([860.0, 560.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "makemeshlet-gui",
        options,
        Box::new(|cc| Ok(Box::new(MakemeshletGuiApp::new(cc)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_deserializes_with_missing_new_fields() {
        let old_json = r#"{"mode":"FullScene","input_path":"scene.glb","quantization":4}"#;
        let cfg: GuiConfig = serde_json::from_str(old_json).unwrap();
        assert_eq!(cfg.mode, BakeMode::FullScene);
        assert_eq!(cfg.input_path, "scene.glb");
        assert_eq!(cfg.quantization, 4);
        assert_eq!(cfg.probe_res, [24, 8, 24]);
        assert_eq!(cfg.probe_spp, 64);
        assert_eq!(cfg.zone_overlap, 6.0);
        assert_eq!(cfg.ao_max_tris, 4_000_000);
        assert!(cfg.hdri_path.is_empty());
        assert!(!cfg.crop_aabb_enabled);
    }

    #[test]
    fn test_build_cli_args_single_model_defaults_and_custom() {
        let mut cfg = GuiConfig::default();
        cfg.mode = BakeMode::SingleModel;
        cfg.input_path = "assets/hero.glb".to_string();
        cfg.output_path = "out/".to_string();
        cfg.quantization = 6;
        cfg.no_ao = true;
        // Scene/VLM options should not be emitted in SingleModel mode
        cfg.export_textures = true;
        cfg.vlm_cpu = true;
        cfg.vlm_max_tiles = 500_000;
        cfg.vlm_shadow_texel_size = 0.03;
        cfg.vlm_shadow_levels = 2;
        cfg.vlm_shadow_max_tiles = 1_200_000;
        // Scene-only options must not leak into SingleModel mode
        cfg.max_normal_size_custom = true;
        cfg.max_normal_size = 2048;
        cfg.max_orm_size_custom = true;
        cfg.max_orm_size = 512;
        cfg.resume = true;
        cfg.crop_aabb_enabled = true;
        cfg.filter_nodes_text = "^Level_".to_string();
        cfg.max_prim_tris = 90_000;
        cfg.proxy_max_tris = 12_000;
        cfg.rebuild_proxies = true;
        cfg.presimplify_enabled = true;
        cfg.detail_boost_rules_text = "^Hero_=80000:2".to_string();
        cfg.foliage_lod_dists_text = "18,45,90".to_string();
        cfg.ao_max_tris = 1_000_000;
        cfg.vlm_max_tris = 2_000_000;
        cfg.no_vlm_sparse_shadow = true;
        cfg.no_vlm_directional = true;
        cfg.no_vlm_translucent = true;
        cfg.no_probes = true;
        cfg.hdri_path = "env/sunset.hdr".to_string();
        cfg.sun_dir_enabled = true;
        cfg.zone_size = 32.0;
        cfg.zone_filter_text = "zone_1_0".to_string();

        let args = cfg.build_cli_args();
        assert_eq!(
            args,
            vec!["-i", "assets/hero.glb", "-o", "out/", "-q", "6", "--no-ao"]
        );
    }

    #[test]
    fn test_build_cli_args_full_scene_custom_and_prefixes() {
        let mut cfg = GuiConfig::default();
        cfg.mode = BakeMode::FullScene;
        cfg.input_path = "scene.glb".to_string();
        cfg.output_path = "scene_out".to_string();
        cfg.export_textures = true;
        cfg.max_texture_size = 512;
        cfg.no_merge = true;
        cfg.dynamic_prefixes_text = "Wheel_, Door_\nProp_".to_string();
        cfg.grid_size = 0.0;
        cfg.max_batch_tris = 100_000;
        cfg.auto_instance_min = 5;
        cfg.lod_keep_blend = true;
        cfg.ao_samples = 64;
        cfg.ao_bias_custom = true;
        cfg.ao_bias = 0.005;
        cfg.vlm_texel_size = 0.08;
        cfg.vlm_bounces = 3;
        cfg.vlm_sun_angle_deg = 1.6;
        cfg.vlm_shadow_rays = 32;
        cfg.vlm_sky_scale = 1.25;
        cfg.vlm_cpu = true;
        cfg.vlm_max_tiles = 180_000;
        cfg.vlm_shadow_texel_size = 0.03;
        cfg.vlm_shadow_levels = 2;
        cfg.vlm_shadow_max_tiles = 1_000_000;
        cfg.vlm_alpha_mask_shadows = false;
        cfg.vlm_alpha_mask_size = 128;

        let args = cfg.build_cli_args();
        assert!(args.contains(&"--no-vlm-alpha-mask-shadows".to_string()));
        assert!(args.contains(&"--vlm-alpha-mask-size".to_string()));
        assert!(args.contains(&"128".to_string()));
        assert!(args.contains(&"--scene".to_string()));
        assert!(args.contains(&"--no-merge".to_string()));
        assert!(args.contains(&"--export-textures".to_string()));
        assert!(args.contains(&"--max-texture-size".to_string()));
        assert!(args.contains(&"512".to_string()));
        assert!(args.contains(&"--grid-size".to_string()));
        assert!(args.contains(&"0".to_string()));
        assert!(args.contains(&"--lod-keep-blend".to_string()));
        assert!(args.contains(&"--ao-samples".to_string()));
        assert!(args.contains(&"64".to_string()));
        assert!(args.contains(&"--ao-bias".to_string()));
        assert!(args.contains(&"0.005".to_string()));
        assert!(args.contains(&"--vlm-texel-size".to_string()));
        assert!(args.contains(&"0.08".to_string()));
        assert!(args.contains(&"--vlm-bounces".to_string()));
        assert!(args.contains(&"3".to_string()));
        assert!(args.contains(&"--vlm-sun-angle-deg".to_string()));
        assert!(args.contains(&"1.6".to_string()));
        assert!(args.contains(&"--vlm-shadow-rays".to_string()));
        assert!(args.contains(&"32".to_string()));
        assert!(args.contains(&"--vlm-sky-scale".to_string()));
        assert!(args.contains(&"1.25".to_string()));
        assert!(args.contains(&"--vlm-cpu".to_string()));
        assert!(args.contains(&"--vlm-max-tiles".to_string()));
        assert!(args.contains(&"180000".to_string()));
        assert!(args.contains(&"--vlm-shadow-texel-size".to_string()));
        assert!(args.contains(&"0.03".to_string()));
        assert!(args.contains(&"--vlm-shadow-levels".to_string()));
        assert!(args.contains(&"2".to_string()));
        assert!(args.contains(&"--vlm-shadow-max-tiles".to_string()));
        assert!(args.contains(&"1000000".to_string()));

        let prefix_count = args.iter().filter(|a| *a == "--dynamic-prefix").count();
        assert_eq!(prefix_count, 3);
        assert!(args.contains(&"Wheel_".to_string()));
        assert!(args.contains(&"Door_".to_string()));
        assert!(args.contains(&"Prop_".to_string()));
    }

    #[test]
    fn test_build_cli_args_scene_filters_and_precision_budget() {
        let mut cfg = GuiConfig::default();
        cfg.mode = BakeMode::FullScene;
        cfg.input_path = "scene.glb".to_string();
        cfg.max_normal_size_custom = true;
        cfg.max_normal_size = 2048;
        cfg.max_orm_size_custom = true;
        cfg.max_orm_size = 512;
        cfg.resume = true;
        cfg.crop_aabb_enabled = true;
        cfg.crop_aabb_min = [-10.0, -2.5, -20.0];
        cfg.crop_aabb_max = [10.0, 8.0, 20.0];
        cfg.filter_nodes_text = "^Level_\n^Props_".to_string();
        cfg.skip_nodes_text = "Collision\nDebug".to_string();
        cfg.skip_meshes_text = "^Skybox".to_string();
        cfg.max_prim_tris = 90_000;
        cfg.proxy_max_tris = 12_000;
        cfg.rebuild_proxies = true;
        cfg.presimplify_enabled = true;
        cfg.presimplify_ratio = 0.35;
        cfg.presimplify_rules_text = "^Tree_=0.2\n^Rock_=0.5".to_string();
        cfg.detail_boost_rules_text = "^Hero_=80000:2".to_string();
        cfg.foliage_lod_dists_text = "18,45,90".to_string();

        let args = cfg.build_cli_args();
        let joined = format!(" {}", args.join(" "));

        assert!(joined.contains(" --max-normal-size 2048"));
        assert!(joined.contains(" --max-orm-size 512"));
        assert!(joined.contains(" --resume"));
        assert!(joined.contains(" --crop-aabb -10,-2.5,-20,10,8,20"));
        assert_eq!(
            args.iter().filter(|a| *a == "--filter-node").count(),
            2
        );
        assert!(joined.contains(" --filter-node ^Level_"));
        assert!(joined.contains(" --filter-node ^Props_"));
        assert!(joined.contains(" --skip-node Collision"));
        assert!(joined.contains(" --skip-node Debug"));
        assert!(joined.contains(" --skip-mesh ^Skybox"));
        assert!(joined.contains(" --max-prim-tris 90000"));
        assert!(joined.contains(" --proxy-max-tris 12000"));
        assert!(joined.contains(" --rebuild-proxies"));
        assert!(joined.contains(" --presimplify-ratio 0.35"));
        assert!(joined.contains(" --presimplify-rule ^Tree_=0.2"));
        assert!(joined.contains(" --presimplify-rule ^Rock_=0.5"));
        assert!(joined.contains(" --detail-boost-rule ^Hero_=80000:2"));
        assert!(joined.contains(" --foliage-lod-dists 18,45,90"));
    }

    #[test]
    fn test_build_cli_args_vlm_advanced_probes_and_environment() {
        let mut cfg = GuiConfig::default();
        cfg.mode = BakeMode::VlmOnly;
        cfg.input_path = "scene.glb".to_string();
        cfg.crop_aabb_enabled = true;
        cfg.crop_aabb_min = [-5.0, 0.0, -5.0];
        cfg.crop_aabb_max = [5.0, 4.0, 5.0];
        cfg.resume = true;
        cfg.zone_size = 32.0;
        cfg.zone_overlap = 8.0;
        cfg.zone_filter_text = "zone_1_0,zone_2_0".to_string();
        cfg.vlm_max_tris = 2_000_000;
        cfg.no_vlm_sparse_shadow = true;
        cfg.no_vlm_directional = true;
        cfg.no_vlm_translucent = true;
        cfg.vlm_gpu_duty = 1.0;
        cfg.probe_res = [32, 16, 32];
        cfg.probe_spp = 128;
        cfg.probe_height_band_enabled = true;
        cfg.probe_height_min = -1.0;
        cfg.probe_height_max = 12.0;
        cfg.hdri_path = r"D:\env\sunset.hdr".to_string();
        cfg.hdri_strength = 1.5;
        cfg.hdri_yaw = 90.0;
        cfg.sun_dir_enabled = true;
        cfg.sun_dir = [0.0, 1.0, 0.0];
        cfg.sun_color_enabled = true;
        cfg.sun_color = [1.0, 0.9, 0.8];
        cfg.sun_illuminance_enabled = true;
        cfg.sun_illuminance = 30000.0;

        let args = cfg.build_cli_args();
        let joined = format!(" {}", args.join(" "));

        assert!(joined.contains(" --resume"));
        assert!(joined.contains(" --crop-aabb -5,0,-5,5,4,5"));
        assert!(joined.contains(" --zone-size 32"));
        assert!(joined.contains(" --zone-overlap 8"));
        assert!(joined.contains(" --zone-filter zone_1_0,zone_2_0"));
        assert!(joined.contains(" --vlm-max-tris 2000000"));
        assert!(joined.contains(" --no-vlm-sparse-shadow"));
        assert!(joined.contains(" --no-vlm-directional"));
        assert!(joined.contains(" --no-vlm-translucent"));
        assert!(joined.contains(" --vlm-gpu-duty 1"));
        assert!(joined.contains(" --probe-res 32,16,32"));
        assert!(joined.contains(" --probe-spp 128"));
        assert!(joined.contains(" --probe-height-band -1,12"));
        assert!(joined.contains(r" --hdri D:\env\sunset.hdr"));
        assert!(joined.contains(" --hdri-strength 1.5"));
        assert!(joined.contains(" --hdri-yaw 90"));
        assert!(joined.contains(" --sun-dir 0,1,0"));
        assert!(joined.contains(" --sun-color 1,0.9,0.8"));
        assert!(joined.contains(" --sun-illuminance 30000"));

        // --no-probes replaces all fine-grained probe options.
        cfg.no_probes = true;
        let args = cfg.build_cli_args();
        assert!(args.contains(&"--no-probes".to_string()));
        assert!(!args.contains(&"--probe-res".to_string()));
        assert!(!args.contains(&"--probe-spp".to_string()));
        assert!(!args.contains(&"--probe-height-band".to_string()));

        // GPU duty cycle is meaningless when the CPU backend is forced.
        cfg.no_probes = false;
        cfg.vlm_cpu = true;
        let args = cfg.build_cli_args();
        assert!(!args.contains(&"--vlm-gpu-duty".to_string()));
    }

    #[test]
    fn test_build_cli_args_vlm_only() {
        let mut cfg = GuiConfig::default();
        cfg.mode = BakeMode::VlmOnly;
        cfg.input_path = "sponza.glb".to_string();
        cfg.output_path = "sponza_out".to_string();
        cfg.no_vlm = true; // Should be ignored in VlmOnly mode
        cfg.no_ao = true; // Should not be emitted in VlmOnly mode
        cfg.export_textures = true; // Should not be emitted in VlmOnly mode
        cfg.vlm_samples = 64;
        cfg.vlm_levels = 3;
        cfg.vlm_shadow_texel_size = 0.0;
        cfg.vlm_shadow_max_tiles = 1_200_000;
        // Mesh-building options must not be emitted in VlmOnly mode
        cfg.max_prim_tris = 90_000;
        cfg.proxy_max_tris = 12_000;
        cfg.rebuild_proxies = true;
        cfg.presimplify_enabled = true;
        cfg.detail_boost_rules_text = "^Hero_=80000:2".to_string();
        cfg.foliage_lod_dists_text = "18,45,90".to_string();

        let args = cfg.build_cli_args();
        assert_eq!(
            args,
            vec![
                "--vlm-only",
                "-i",
                "sponza.glb",
                "-o",
                "sponza_out",
                "--vlm-levels",
                "3",
                "--vlm-samples",
                "64",
                "--vlm-shadow-texel-size",
                "0",
                "--vlm-shadow-max-tiles",
                "1200000",
            ]
        );
    }

    #[test]
    fn test_parse_stage_progress() {
        let (p1, _) = parse_stage_progress("[1/5] 正在解析 GLTF 文件...").unwrap();
        let (p45, _) =
            parse_stage_progress("[4.5/5] 正在离线路径追踪烘焙静态表面 Virtual Lightmap (.vlm.bin)...")
                .unwrap();
        let (p5, _) = parse_stage_progress("[5/5] 正在生成场景清单 (.meshlet_scene.json)...").unwrap();
        let (pdone, _) = parse_stage_progress("场景导出完成！").unwrap();

        assert!(p1 > 0.0 && p1 < p45);
        assert!(p45 < p5);
        assert_eq!(pdone, 1.0);

        let (m1, _) = parse_stage_progress("[1/4] 正在解析 GLTF 文件...").unwrap();
        let (m4, _) = parse_stage_progress("[4/4] 导出成功！").unwrap();
        assert!(m1 < m4);

        let (gd, _) =
            parse_stage_progress("  [VLM-GPU] GI 直接光烘焙完成 (0.50s)").unwrap();
        let (b1, _) =
            parse_stage_progress("  [VLM-GPU] 间接反弹 Bounce 1/2 完成 (32 spp, 1.20s)").unwrap();
        let (b2, _) =
            parse_stage_progress("  [VLM-GPU] 间接反弹 Bounce 2/2 完成 (32 spp, 1.20s)").unwrap();
        let (sv, _) =
            parse_stage_progress("  [VLM-Shadow] 向光面体素化完成: 100 砖块, 5000 有效纹素, res=4.0cm (0.10s)").unwrap();
        let (sb, _) =
            parse_stage_progress("  [VLM-GPU] 高精度太阳阴影层流式烘焙完成 (5000 有效纹素, 16 rays/px, 0.20s)").unwrap();
        assert!(gd < b1 && b1 < b2 && b2 < sv && sv < sb && sb < 1.0);

        let (h1, _) =
            parse_stage_progress("  [HLOD 1/4] Meshlet LOD0 解包进度: 60/120 (50%)").unwrap();
        let (h2, _) =
            parse_stage_progress("  [HLOD 2/4] GPU BCn 缩略图解码进度: 16/32 (50%)").unwrap();
        let (h3, _) =
            parse_stage_progress("  [HLOD 3/4] (12/24) grid_-1_-1: 120000 -> 5800 tris (matte=5000, metal=800)").unwrap();
        let (h3done, _) =
            parse_stage_progress("  [HLOD 3/4] 区块合并烘焙完成: 共 24 个集群 (cell=20m, switch=36m, 耗时 1.2s)").unwrap();
        let (h4, _) =
            parse_stage_progress("  [HLOD 4/4] 正在写回场景清单: scene.meshlet_scene.json").unwrap();
        let (hdone, _) = parse_stage_progress("HLOD-Only 增量烘焙完成！(总耗时 2.50s)").unwrap();
        assert!(h1 < h2 && h2 < h3 && h3 < h3done && h3done < h4 && h4 < hdone && hdone == 1.0);
    }

    #[test]
    fn test_build_cli_args_hlod_only_json_and_full_scene_hlod_auto() {
        let mut cfg = GuiConfig::default();
        cfg.mode = BakeMode::HlodOnly;
        cfg.input_path = r"C:\bevy\assets\zorah_baked\FullZorah\zorah_textured_public.v1.meshlet_scene.json".to_string();
        cfg.hlod_cell_size = 40.0;
        cfg.hlod_switch_dist = 50.0;
        cfg.hlod_target_tris = 3200;
        cfg.hlod_tiers_text = "Landmark".to_string();
        cfg.hlod_groups_json_path = r"C:\bevy\hlod_groups.json".to_string();
        // JSON HLOD-Only mode must omit GLB-only / VLM / AO options cleanly.
        cfg.resume = true;
        cfg.crop_aabb_enabled = true;
        cfg.export_textures = true;
        cfg.no_ao = true;
        cfg.vlm_samples = 64;

        let args = cfg.build_cli_args();
        assert_eq!(
            args,
            vec![
                "--hlod-only",
                "-i",
                r"C:\bevy\assets\zorah_baked\FullZorah\zorah_textured_public.v1.meshlet_scene.json",
                "--hlod-cell-size",
                "40",
                "--hlod-switch-dist",
                "50",
                "--hlod-target-tris",
                "3200",
                "--hlod-tiers",
                "Landmark",
                "--hlod-groups-json",
                r"C:\bevy\hlod_groups.json",
            ]
        );

        let mut cfg_scene = GuiConfig::default();
        cfg_scene.apply_large_scene_hlod_preset();
        cfg_scene.input_path = "scene.glb".to_string();
        let scene_args = cfg_scene.build_cli_args();
        assert!(scene_args.contains(&"--scene".to_string()));
        assert!(scene_args.contains(&"--export-textures".to_string()));
        assert!(scene_args.contains(&"--hlod-auto".to_string()));
        assert!(!scene_args.contains(&"--hlod-cell-size".to_string()));
    }

    #[test]
    fn test_format_command_preview_quotes_spaces() {
        let preview = format_command_preview(
            Path::new(r"C:\my tools\makemeshlet.exe"),
            &[
                "--scene".into(),
                "-i".into(),
                r"D:\my scenes\sponza.glb".into(),
            ],
        );
        assert_eq!(
            preview,
            r#""C:\my tools\makemeshlet.exe" --scene -i "D:\my scenes\sponza.glb""#
        );
    }
}
