mod character_stub;
mod hud;
mod irradiance;
mod lod_loader;
mod scene_loader;
mod skybox;
mod streaming;
mod vlm;

use std::path::{Path, PathBuf};

use bevy::{
    anti_alias::{
        contrast_adaptive_sharpening::ContrastAdaptiveSharpening,
        fxaa::Fxaa,
    },
    asset::io::AssetSourceBuilder,
    camera::RenderTarget,
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    diagnostic::{FrameTimeDiagnosticsPlugin, LogDiagnosticsPlugin},
    image::{
        set_runtime_ktx2_max_texture_size, ImageAddressMode, ImagePlugin, ImageSampler,
        ImageSamplerDescriptor,
    },
    light::DirectionalLightShadowMap,
    pbr::{
        experimental::meshlet::{set_meshlet_gpu_reserve_mb, MeshletLodSettings, MeshletPlugin},
        AoDebugView,
    },
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{Extent3d, TextureFormat},
        settings::{Backends, Dx12Compiler, WgpuSettings},
        RenderPlugin,
    },
    window::{PresentMode, PrimaryWindow, WindowResized, WindowResolution},
};
use clap::Parser;

use character_stub::CharacterActionStubPlugin;
use hud::HudPlugin;
use irradiance::{IrradianceConfig, IrradianceScenePlugin};
use lod_loader::Mesh3dLodPlugin;
use scene_loader::{
    find_manifest_path, MeshletSceneConfig, MeshletSceneManifest, MeshletScenePlugin,
    SceneInitialView, SceneLightingZone, SceneWorldHdri,
};
use skybox::{SkyboxConfig, SkyboxScenePlugin};
use streaming::{StreamingConfig, StreamingPlugin};
use vlm::{find_vlm_file_in_dir, ResolvedLightingZone, VlmConfig, VlmScenePlugin};

#[derive(Parser, Debug)]
#[command(
    name = "action_renderer",
    about = "Standalone hybrid Meshlet + Irradiance Volume renderer for character action games"
)]
struct Cli {
    /// Meshlet 场景目录（包含 meshes/ 与 .meshlet_scene.json）
    #[arg(
        long,
        default_value = r"C:\Users\12410\Downloads\lego_technic_test\out_meshlet"
    )]
    scene_dir: PathBuf,

    /// 可选的 .meshlet_scene.json 文件名（未指定时自动扫描 scene_dir）
    #[arg(long)]
    manifest: Option<String>,

    /// 可选：外部 Irradiance Volume .ktx2 路径（覆盖清单自带集成探针）
    #[arg(long)]
    irradiance_ktx2: Option<String>,

    /// 可选：外部 Irradiance Volume .meta.json 路径（配合 --irradiance-ktx2 使用）
    #[arg(long)]
    irradiance_meta: Option<String>,

    /// Irradiance Volume 间接光强度（清单自带探针默认 1.0，外部 Mutbaker meta 默认 1200.0）
    #[arg(long)]
    irradiance_intensity: Option<f32>,

    /// 禁用按距离流送（全部实例常驻）
    #[arg(long, default_value_t = false)]
    no_streaming: bool,

    /// 场景最大实时局部光激活上限（依靠视锥前向优先 + GPU Clustered Lighting；0 表示不限制）
    #[arg(long, default_value_t = 16)]
    max_lights: usize,

    /// 区块加载时每帧最多生成的 Meshlet 实体数，避免 GPU staging/PersistentBuffer 同帧暴涨触发 TDR（0 表示不限制）
    #[arg(long, default_value_t = 8)]
    max_spawns_per_frame: usize,

    /// 区块加载时每帧最多发起加载/展开的 Mesh3d_LOD 项数，避免大面积植被同帧暴涨卡顿（0 表示不限制）
    #[arg(long, default_value_t = 32)]
    max_mesh3d_spawns_per_frame: usize,

    /// 运行期 `Mesh3d` 非透明植被 LOD 切换距离缩放因子（0.2..=2.0；< 1.0 可零重烘削减远景植被面数）
    #[arg(long, default_value_t = 1.0)]
    mesh3d_lod_scale: f32,

    /// 手动覆盖初始相机世界坐标（格式 `x,y,z`，如 `--camera-pos -36,5,0`）
    #[arg(long, allow_hyphen_values = true)]
    camera_pos: Option<String>,

    /// 区块开始异步加载的相机距离（米，匹配 --grid-size 10 空间切分）
    #[arg(long, default_value_t = 45.0)]
    load_distance: f32,

    /// 区块滞后卸载的相机距离（米）
    #[arg(long, default_value_t = 65.0)]
    unload_distance: f32,

    /// `Mesh3d_LOD` 植被/半透明物体开始异步加载的相机距离（米；<= 0 表示沿用 --load-distance）
    #[arg(long, default_value_t = 0.0)]
    mesh3d_load_distance: f32,

    /// `Mesh3d_LOD` 植被/半透明物体滞后卸载的相机距离（米；<= 0 表示沿用 --unload-distance）
    #[arg(long, default_value_t = 0.0)]
    mesh3d_unload_distance: f32,

    /// 双层流送 Layer 1 高精细节升格距离（米，结合前向速度预取焦点）
    #[arg(long, default_value_t = 18.0)]
    detail_distance: f32,

    /// 双层流送 Layer 1 高精细节回落至 Layer 0 代理的卸载距离（米）
    #[arg(long, default_value_t = 28.0)]
    detail_unload_distance: f32,

    /// 双层流送 Layer 1 高精细节常驻预算上限 (MB)
    #[arg(long, default_value_t = 450)]
    detail_budget_mb: u64,

    /// 每帧最多发起的 Layer 1 高精网格异步升格数量
    #[arg(long, default_value_t = 2)]
    max_detail_upgrades_per_frame: usize,

    /// 运行期 2D `.ktx2` 贴图最大边长上限（像素，0 表示按磁盘原分辨率加载；设为 512 可无需重烘跳过 1024px 顶层 Mip 以节省 ~1GB 显存）
    #[arg(long, default_value_t = 0)]
    runtime_tex_max_size: u32,

    /// Meshlet 磁盘资产常驻预算上限 (MB，防止超大型场景突破 DX12 2GiB 单缓冲上限；0 表示不限制)
    #[arg(long, default_value_t = 1800)]
    meshlet_budget_mb: u64,

    /// 启动时一次性预留的 Meshlet GPU 几何缓冲总量 (MiB，0 表示关闭预留、运行期按需逐步扩容)。
    /// 逐步扩容时「旧缓冲 + 新缓冲」同时驻留，常驻约 2 GB 时会因瞬时峰值触发 Out of Memory；
    /// 建议设为略高于 --meshlet-budget-mb 的值（例如预算 2200 -> 预留 2600）。
    #[arg(long, default_value_t = 0)]
    gpu_reserve_mb: u32,

    /// VLM 光照贴图 Level 0（精细 texel）使用的最大视距（米）；超过后改用 2 倍粗的 Level 1，
    /// 远处高大穹顶/天花板出现方块状光照时可调大（会增加精细 tile 的采样范围）
    #[arg(long, default_value_t = 15.0)]
    vlm_level0_distance: f32,
    /// 窗口渲染宽度（像素，默认 960 适配 8cx Gen 3 等集显以兼顾阴影与 30+ FPS；可指定 1280）
    #[arg(long, default_value_t = 960)]
    width: u32,

    /// 窗口渲染高度（像素，默认 540；可指定 720）
    #[arg(long, default_value_t = 540)]
    height: u32,

    /// 强制 DPI 缩放倍率（默认 1.0，避免 Windows 高分屏把物理像素放大 2x~4x 导致集显掉帧）
    #[arg(long, default_value_t = 1.0)]
    scale_factor: f32,

    /// 平行光阴影贴图尺寸（2 的幂，默认 512 适配集显配合 VLM 静态阴影；0 表示关闭实时阴影投射）
    #[arg(long, default_value_t = 512)]
    shadow_size: usize,

    /// 平行光阴影覆盖最远半径（米）
    #[arg(long, default_value_t = 12.0)]
    shadow_distance: f32,

    /// 平行光阴影级联数（1~4，启用 VLM 混合阴影时自动使用 1 级联近景高精阴影）
    #[arg(long, default_value_t = 1)]
    shadow_cascades: usize,

    /// 第 1 级联（近景静态 + 动态混合实时太阳阴影）覆盖半径（米）
    #[arg(long, default_value_t = 12.0)]
    first_cascade_distance: f32,

    /// 覆盖自动计算的阴影法线偏移（texels）；未指定时按阴影纹素物理尺寸自动限制，防止 512px 阴影穿透薄窗帘产生黑斑
    #[arg(long)]
    shadow_normal_bias: Option<f32>,

    /// 覆盖自动计算的阴影深度偏移
    #[arg(long)]
    shadow_depth_bias: Option<f32>,

    /// 关闭垂直同步（避免 60Hz VSync 在帧耗时刚过 16.6ms/33.3ms 时断崖掉档至 30/15 FPS）
    #[arg(long, default_value_t = false)]
    no_vsync: bool,

    /// 开启 GPU Pass 级耗时诊断日志（RenderDiagnosticsPlugin）
    #[arg(long, default_value_t = false)]
    gpu_profile: bool,

    /// 开启 Bloom 泛光后处理（默认关闭以节省集显显存带宽）
    #[arg(long, default_value_t = false)]
    bloom: bool,

    /// 允许植物/半透明 Mesh3d LOD 物体投射实时阴影（默认关闭以减少 AlphaMask 阴影 Overdraw）
    #[arg(long, default_value_t = false)]
    foliage_shadows: bool,

    /// 清单灯光统一强度倍率（可配合快速调亮/调暗场景直光）
    #[arg(long, default_value_t = 1.0)]
    light_intensity_scale: f32,

    /// 当场景清单中的 Sun/DirectionalLight 导出强度 <= 0.01（常见于 FBX 导入 Blender 未设 Strength）时的兜底照度 (lux)
    #[arg(long, default_value_t = 22000.0)]
    default_sun_illuminance: f32,

    /// 当场景清单中的 Point/Spot 灯光导出强度 <= 0.01（如 Power=0.000）时的兜底流明 (lumens)
    #[arg(long, default_value_t = 1600.0)]
    default_point_lumens: f32,

    /// 天空盒 / HDRI 贴图路径（支持 Cubemap .ktx2 / 6层拼接图 / 2:1 等距柱状 .hdr/.exr；未指定时自动读取场景导出的 World HDRI）
    #[arg(long, visible_alias = "hdri")]
    skybox: Option<String>,

    /// 可选预烘培 Diffuse 环境光 Cubemap (.ktx2)；配合 --env-specular 可跳过运行时 IBL 卷积
    #[arg(long)]
    env_diffuse: Option<String>,

    /// 可选预烘培 Specular 环境光 Cubemap (.ktx2)；配合 --env-diffuse 可跳过运行时 IBL 卷积
    #[arg(long)]
    env_specular: Option<String>,

    /// 当输入为 2:1 等距柱状 HDRI 时展开的 Cubemap 单面尺寸（2 的幂，默认 512）
    #[arg(long, default_value_t = 512)]
    skybox_cubemap_size: u32,

    /// 天空盒背景亮度 (cd/m^2；未指定时按场景 HDRI strength 自动缩放，默认约 1500)
    #[arg(long)]
    skybox_brightness: Option<f32>,

    /// HDRI 环境反射/漫反射强度 (cd/m^2；未指定时默认 150~250)
    #[arg(long)]
    env_intensity: Option<f32>,

    /// 天空盒与环境光绕世界 Y 轴旋转角度（度；未指定时读取场景清单或 0）
    #[arg(long)]
    skybox_yaw: Option<f32>,

    /// 禁用天空盒显示与场景清单自动加载 HDRI（仅保留默认占位环境光）
    #[arg(long, default_value_t = false)]
    no_skybox: bool,

    /// 3D 场景内部分辨率缩放比例 (0.25..=1.0)，低于 1.0 时先渲染到缩放 RT 再全屏双线性放大（HUD 保持原生清晰度）
    #[arg(long, default_value_t = 1.0)]
    render_scale: f32,

    /// 启用运行期阶梯式动态内部分辨率缩放（AutoLOD 满负荷后平滑下调分辨率，按 [R] 键实时开关）
    #[arg(long, default_value_t = false)]
    dynamic_render_scale: bool,

    /// 动态内部分辨率下限比例 (0.25..=1.0)
    #[arg(long, default_value_t = 0.35)]
    min_render_scale: f32,

    /// 动态内部分辨率上限比例 (0.25..=1.0；<= 0 时默认使用 --render-scale)
    #[arg(long, default_value_t = 0.0)]
    max_render_scale: f32,

    /// 固定 3D 内部渲染宽度（像素，0 表示跟随窗口尺寸 × --render-scale；指定后窗口拖拽缩放不跌破该基准）
    #[arg(long, default_value_t = 0)]
    internal_width: u32,

    /// 固定 3D 内部渲染高度（像素，0 表示跟随窗口尺寸 × --render-scale）
    #[arg(long, default_value_t = 0)]
    internal_height: u32,

    /// 内置 Contrast Adaptive Sharpening (CAS) 锐化强度 (0.0..=1.0；<= 0 表示关闭，仅作用于 3D 相机后处理)
    #[arg(long, default_value_t = 0.0)]
    cas: f32,

    /// 禁用自动加载场景附带的预构建 Virtual Lightmap (.vlm.bin)
    #[arg(long, default_value_t = false)]
    no_vlm: bool,

    /// 可选显式覆盖 Virtual Lightmap (.vlm.bin) 路径（未指定时自动随场景清单或场景目录加载，无需额外参数）
    #[arg(long)]
    vlm: Option<String>,

    /// Virtual Lightmap 烘焙漫反射强度倍率（默认 1.0，运行时可按 ; / ' 微调）
    #[arg(long, default_value_t = 1.0)]
    vlm_intensity: f32,

    /// 启用 VLM 时仍在近景 (0..~14m) 保留静态场景实时太阳阴影（默认开启，平滑过渡至 VLM 静态阴影；可用 --no-static-realtime-shadows 关闭）
    #[arg(long, default_value_t = false)]
    static_realtime_shadows: bool,

    /// 禁用启用 VLM 时的近景静态实时太阳阴影，仅动态角色投射实时阴影（静态表面纯用 VLM）
    #[arg(long, default_value_t = false)]
    no_static_realtime_shadows: bool,

    /// Meshlet 屏幕空间 LOD 误差阈值（渲染像素，默认 0.45 保持近景几何结构完整性；可用 , / . 键实时调节）
    #[arg(long, default_value_t = 0.45)]
    meshlet_lod_error: f32,

    /// 远景 Meshlet 屏幕 LOD 误差阈值（渲染像素，默认 1.8；<= --meshlet-lod-error 或 <= 0 表示全距离统一阈值）
    #[arg(long, default_value_t = 1.8)]
    meshlet_lod_far_error: f32,

    /// Meshlet 远景 LOD 放宽起始距离（米，实例包围球距相机距离）
    #[arg(long, default_value_t = 6.0)]
    meshlet_lod_near_dist: f32,

    /// Meshlet 远景 LOD 达到最大阈值的距离（米）
    #[arg(long, default_value_t = 26.0)]
    meshlet_lod_far_dist: f32,

    /// Meshlet 阴影视图 LOD 误差阈值（阴影纹素，默认 3.0 以降低近景静态阴影光栅化开销）
    #[arg(long, default_value_t = 3.0)]
    meshlet_shadow_lod_error: f32,

    /// 禁用基于目标帧率的 Meshlet LOD 精度自动调节（默认开启，按帧耗时动态调节屏幕空间误差阈值）
    #[arg(long, default_value_t = false)]
    no_auto_lod: bool,

    /// Meshlet LOD 自动调节的目标帧率 (FPS，默认 60.0)
    #[arg(long, default_value_t = 60.0)]
    target_fps: f32,

    /// AutoLOD 放宽时的近景最大误差上限（渲染像素，默认 1.40）
    #[arg(long, default_value_t = 1.40)]
    auto_lod_max_near: f32,

    /// AutoLOD 放宽时的远景最大误差上限（渲染像素，默认 4.80）
    #[arg(long, default_value_t = 4.80)]
    auto_lod_max_far: f32,
}

#[derive(Resource, Clone)]
pub struct AutoMeshletLod {
    pub enabled: bool,
    pub target_fps: f32,
    pub base_near_error: f32,
    pub base_far_error: f32,
    pub max_near_error: f32,
    pub max_far_error: f32,
    pub current_scale: f32,
    pub motion_boost: f32,
}

#[derive(Resource, Clone)]
struct RenderOptions {
    enable_bloom: bool,
    cas_strength: f32,
}

#[derive(Resource, Clone, Copy, Debug)]
pub struct RenderResolutionConfig {
    pub scale: f32,
    pub internal_size: UVec2,
    pub output_size: UVec2,
    pub fixed_internal_size: Option<UVec2>,
}

#[derive(Resource, Clone, Debug)]
pub struct DynamicRenderScale {
    pub enabled: bool,
    pub base_scale: f32,
    pub steps: Vec<f32>,
    pub current_step: usize,
    pub ema_frame_ms: f32,
    pub down_pressure_secs: f32,
    pub up_headroom_secs: f32,
    pub cooldown_secs: f32,
}

#[derive(Resource)]
pub(crate) struct ScaledRenderTarget {
    pub(crate) image: Handle<Image>,
}

#[derive(Resource, Clone, Copy, Debug)]
struct CameraOverridePos(Option<Vec3>);

fn parse_vec3_csv(raw: &str) -> Option<Vec3> {
    let parts: Vec<f32> = raw
        .split(',')
        .filter_map(|p| p.trim().parse::<f32>().ok())
        .collect();
    if parts.len() == 3 && parts.iter().all(|v| v.is_finite()) {
        Some(Vec3::new(parts[0], parts[1], parts[2]))
    } else {
        None
    }
}

fn resolve_bevy_assets_dir() -> String {
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets"),
        PathBuf::from("assets"),
        PathBuf::from("../../assets"),
        PathBuf::from(r"C:\bevy\assets"),
    ];
    for candidate in candidates {
        if candidate.is_dir()
            && let Ok(abs) = std::path::absolute(&candidate)
        {
            return abs.to_string_lossy().to_string();
        }
    }
    r"C:\bevy\assets".to_string()
}

/// 若传入的是绝对路径或磁盘上直接存在的外部文件，则自动为其父目录注册独立的 Bevy AssetSource，
/// 并改写为 `<source_name>://<filename>`，避免触发 `UnapprovedPathMode::Forbid` 报错；
/// 若为相对 `assets/` 目录的资源路径则原样返回。
fn resolve_external_asset_source(app: &mut App, raw_path: &str, source_name: &str) -> String {
    let path = Path::new(raw_path);
    if path.is_absolute() || path.exists() {
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            return raw_path.to_string();
        };
        let parent_dir = path
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let dir_str = parent_dir.to_string_lossy().to_string();
        app.register_asset_source(
            source_name.to_string(),
            AssetSourceBuilder::platform_default(&dir_str, None),
        );
        return format!("{source_name}://{file_name}");
    }
    raw_path.to_string()
}

#[derive(Default)]
struct PeekedManifestExtras {
    world_hdri: Option<SceneWorldHdri>,
    vlm_file: Option<String>,
    irradiance_file: Option<String>,
    irradiance_bounds_min: Option<[f32; 3]>,
    irradiance_bounds_max: Option<[f32; 3]>,
    lighting_zones: Vec<SceneLightingZone>,
}

fn peek_manifest_extras(scene_dir: &Path, manifest_file: Option<&str>) -> PeekedManifestExtras {
    let Some(manifest_path) = find_manifest_path(scene_dir, manifest_file) else {
        return PeekedManifestExtras::default();
    };
    let Ok(bytes) = std::fs::read(manifest_path) else {
        return PeekedManifestExtras::default();
    };
    let Ok(manifest) = serde_json::from_slice::<MeshletSceneManifest>(&bytes) else {
        return PeekedManifestExtras::default();
    };
    PeekedManifestExtras {
        world_hdri: manifest.world_hdri,
        vlm_file: manifest.vlm_file,
        irradiance_file: manifest.irradiance_file,
        irradiance_bounds_min: manifest.irradiance_bounds_min,
        irradiance_bounds_max: manifest.irradiance_bounds_max,
        lighting_zones: manifest.lighting_zones,
    }
}

/// 优先解析为 `meshlet_scene://` 相对路径，其次通过外部文件源或内置 `assets/` 加载
fn resolve_scene_or_external_asset(
    app: &mut App,
    scene_dir: &Path,
    raw_path: &str,
    source_name: &str,
) -> String {
    let norm = raw_path.replace('\\', "/");
    if !Path::new(raw_path).is_absolute() && scene_dir.join(&norm).is_file() {
        return format!("meshlet_scene://{norm}");
    }
    resolve_external_asset_source(app, raw_path, source_name)
}

fn main() {
    let cli = Cli::parse();
    set_meshlet_gpu_reserve_mb(cli.gpu_reserve_mb);
    set_runtime_ktx2_max_texture_size(cli.runtime_tex_max_size);
    let bevy_assets_dir = resolve_bevy_assets_dir();
    let scene_dir_str = cli.scene_dir.to_string_lossy().to_string();

    let mut app = App::new();
    app.register_asset_source(
        "meshlet_scene",
        AssetSourceBuilder::platform_default(&scene_dir_str, None),
    );

    let peeked = peek_manifest_extras(&cli.scene_dir, cli.manifest.as_deref());
    let manifest_hdri = if cli.no_skybox {
        None
    } else {
        peeked.world_hdri.clone()
    };

    // 解析多 Zone 分区光照（Scope A 分区热切换）
    let resolved_zones: Vec<ResolvedLightingZone> = if cli.no_vlm || cli.vlm.is_some() {
        Vec::new()
    } else {
        peeked
            .lighting_zones
            .iter()
            .enumerate()
            .map(|(zi, z)| {
                let vlm_asset_path = resolve_scene_or_external_asset(
                    &mut app,
                    &cli.scene_dir,
                    &z.vlm_file,
                    &format!("zone_vlm_{zi}"),
                );
                let irradiance_asset_path = z.irradiance_file.as_deref().map(|p| {
                    resolve_scene_or_external_asset(
                        &mut app,
                        &cli.scene_dir,
                        p,
                        &format!("zone_irr_{zi}"),
                    )
                });
                let disk_rel = PathBuf::from(z.vlm_file.replace('\\', "/"));
                let vlm_disk_path = if disk_rel.is_absolute() {
                    disk_rel
                } else {
                    cli.scene_dir.join(disk_rel)
                };
                ResolvedLightingZone {
                    id: z.id.clone(),
                    bounds_min: Vec3::from_array(z.bounds_min),
                    bounds_max: Vec3::from_array(z.bounds_max),
                    vlm_asset_path,
                    vlm_disk_path,
                    irradiance_asset_path,
                    irradiance_bounds_min: z.irradiance_bounds_min.map(Vec3::from_array),
                    irradiance_bounds_max: z.irradiance_bounds_max.map(Vec3::from_array),
                }
            })
            .collect()
    };

    // 解析单区 VLM（仅在非多 Zone 模式或显式 --vlm 覆盖时启用）
    let raw_vlm_path = if cli.no_vlm || !resolved_zones.is_empty() {
        None
    } else {
        cli.vlm
            .clone()
            .or(peeked.vlm_file.clone())
            .or_else(|| find_vlm_file_in_dir(&cli.scene_dir))
    };
    let vlm_asset_path = raw_vlm_path.as_deref().map(|p| {
        resolve_scene_or_external_asset(&mut app, &cli.scene_dir, p, "vlm_external_src")
    });
    let vlm_active = vlm_asset_path.is_some() || !resolved_zones.is_empty();
    let static_rt_shadows = cli.static_realtime_shadows && !cli.no_static_realtime_shadows;
    let near_rt_shadow_fade = if vlm_active && static_rt_shadows && cli.shadow_size > 0 {
        let near_max = cli.first_cascade_distance.clamp(8.0, 18.0);
        Vec2::new(near_max * 0.72, near_max * 0.95)
    } else {
        Vec2::ZERO
    };
    let vlm_config = VlmConfig {
        asset_path: vlm_asset_path,
        zones: resolved_zones.clone(),
        enabled: vlm_active,
        intensity: cli.vlm_intensity,
        level0_max_distance: cli.vlm_level0_distance.max(1.0),
        near_rt_shadow_fade,
        ..default()
    };

    // 解析 3D Irradiance Volume：
    // 1. CLI 显式覆盖 (--irradiance-ktx2 / --irradiance-meta)
    // 2. 多 Zone 分区热切换 (由 ZoneLightingManager 同步管理)
    // 3. Manifest v3 自带单区集成探针 (无需任何 CLI 参数)
    let irradiance_config = if let Some(ref raw_ktx2) = cli.irradiance_ktx2 {
        let ktx2_asset_path =
            Some(resolve_external_asset_source(&mut app, raw_ktx2, "irradiance_ktx2_src"));
        let meta_asset_path = cli
            .irradiance_meta
            .as_deref()
            .map(|m| resolve_external_asset_source(&mut app, m, "irradiance_meta_src"));
        let explicit_bounds = if meta_asset_path.is_none() {
            peeked.irradiance_bounds_min.zip(peeked.irradiance_bounds_max)
        } else {
            None
        };
        let default_intensity = if meta_asset_path.is_some() { 1200.0 } else { 1.0 };
        IrradianceConfig {
            ktx2_asset_path,
            meta_asset_path,
            explicit_bounds,
            managed_by_zones: false,
            enabled: true,
            intensity: cli.irradiance_intensity.unwrap_or(default_intensity),
        }
    } else if !resolved_zones.is_empty() {
        IrradianceConfig {
            ktx2_asset_path: None,
            meta_asset_path: None,
            explicit_bounds: None,
            managed_by_zones: true,
            enabled: true,
            intensity: cli.irradiance_intensity.unwrap_or(1.0),
        }
    } else if let (Some(irr_file), Some(bmin), Some(bmax)) = (
        peeked.irradiance_file.as_deref(),
        peeked.irradiance_bounds_min,
        peeked.irradiance_bounds_max,
    ) {
        let ktx2_asset_path = Some(resolve_scene_or_external_asset(
            &mut app,
            &cli.scene_dir,
            irr_file,
            "scene_irradiance_src",
        ));
        IrradianceConfig {
            ktx2_asset_path,
            meta_asset_path: None,
            explicit_bounds: Some((bmin, bmax)),
            managed_by_zones: false,
            enabled: true,
            intensity: cli.irradiance_intensity.unwrap_or(1.0),
        }
    } else {
        IrradianceConfig {
            ktx2_asset_path: None,
            meta_asset_path: None,
            explicit_bounds: None,
            managed_by_zones: false,
            enabled: false,
            intensity: cli.irradiance_intensity.unwrap_or(1.0),
        }
    };
    let raw_skybox_path = if cli.no_skybox {
        None
    } else {
        cli.skybox
            .clone()
            .or_else(|| manifest_hdri.as_ref().map(|h| h.image.clone()))
    };
    let skybox_asset = raw_skybox_path.as_deref().map(|p| {
        resolve_scene_or_external_asset(&mut app, &cli.scene_dir, p, "skybox_hdri_src")
    });
    let env_diffuse_asset = cli.env_diffuse.as_deref().map(|p| {
        resolve_scene_or_external_asset(&mut app, &cli.scene_dir, p, "env_diffuse_src")
    });
    let env_specular_asset = cli.env_specular.as_deref().map(|p| {
        resolve_scene_or_external_asset(&mut app, &cli.scene_dir, p, "env_specular_src")
    });
    let manifest_strength = manifest_hdri.as_ref().map_or(1.0, |h| h.strength);
    let skybox_brightness = cli
        .skybox_brightness
        .unwrap_or(1500.0 * manifest_strength);
    let env_intensity = cli.env_intensity.unwrap_or(
        if skybox_asset.is_some() || (env_diffuse_asset.is_some() && env_specular_asset.is_some())
        {
            250.0 * manifest_strength
        } else {
            150.0
        },
    );
    let yaw_degrees = cli
        .skybox_yaw
        .unwrap_or_else(|| manifest_hdri.as_ref().map_or(0.0, |h| h.yaw_degrees));
    let skybox_config = SkyboxConfig {
        skybox_asset,
        env_diffuse_asset,
        env_specular_asset,
        cubemap_size: cli.skybox_cubemap_size,
        skybox_brightness,
        env_intensity,
        yaw_degrees,
        enabled: !cli.no_skybox,
    };

    let shadows_enabled = cli.shadow_size > 0;
    let shadow_map_size = if shadows_enabled {
        cli.shadow_size.next_power_of_two().max(256)
    } else {
        256
    };

    // 将默认贴图寻址模式设为 Repeat + 各向异性过滤，作为平铺 UV（Sponza/Bistro 墙砖/地面）的全局兜底
    let mut default_sampler = ImageSamplerDescriptor::linear();
    default_sampler.set_address_mode(ImageAddressMode::Repeat);
    default_sampler.anisotropy_clamp = 4;

    let mut render_scale = cli.render_scale.clamp(0.25, 1.0);
    let min_drs = cli.min_render_scale.clamp(0.25, 1.0);
    let max_drs = (if cli.max_render_scale > 0.0 {
        cli.max_render_scale
    } else {
        render_scale
    })
    .clamp(min_drs, 1.0);
    let drs_steps = build_render_scale_steps(min_drs, max_drs);
    if cli.dynamic_render_scale {
        render_scale = render_scale.clamp(min_drs, max_drs);
    }
    let current_drs_step = drs_steps
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            ((*a) - render_scale)
                .abs()
                .total_cmp(&((*b) - render_scale).abs())
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    if cli.dynamic_render_scale
        && let Some(&snapped) = drs_steps.get(current_drs_step)
    {
        render_scale = snapped;
    }
    let dynamic_render_scale = DynamicRenderScale {
        enabled: cli.dynamic_render_scale,
        base_scale: render_scale,
        steps: drs_steps,
        current_step: current_drs_step,
        ema_frame_ms: 0.0,
        down_pressure_secs: 0.0,
        up_headroom_secs: 0.0,
        cooldown_secs: 0.0,
    };

    let initial_output_size = UVec2::new(
        ((cli.width as f32) * cli.scale_factor).round().max(1.0) as u32,
        ((cli.height as f32) * cli.scale_factor).round().max(1.0) as u32,
    );
    let fixed_internal_size = match (cli.internal_width, cli.internal_height) {
        (w, h) if w > 0 && h > 0 => Some(UVec2::new(w.max(64), h.max(64))),
        (w, 0) if w > 0 => {
            let h = ((w as f32) * (initial_output_size.y.max(1) as f32)
                / (initial_output_size.x.max(1) as f32))
                .round()
                .max(64.0) as u32;
            Some(UVec2::new(w.max(64), h))
        }
        (0, h) if h > 0 => {
            let w = ((h as f32) * (initial_output_size.x.max(1) as f32)
                / (initial_output_size.y.max(1) as f32))
                .round()
                .max(64.0) as u32;
            Some(UVec2::new(w, h.max(64)))
        }
        _ => None,
    };
    let initial_internal_size =
        compute_scaled_size(initial_output_size, render_scale, fixed_internal_size);

    let lod_near_error = if cli.meshlet_lod_error.is_finite() {
        cli.meshlet_lod_error.clamp(0.1, 8.0)
    } else {
        0.5
    };
    let lod_far_error = if cli.meshlet_lod_far_error.is_finite()
        && cli.meshlet_lod_far_error > lod_near_error + 0.001
    {
        Some(cli.meshlet_lod_far_error.clamp(lod_near_error, 8.0))
    } else {
        None
    };
    let lod_near_dist = if cli.meshlet_lod_near_dist.is_finite() {
        cli.meshlet_lod_near_dist.max(0.0)
    } else {
        5.0
    };
    let lod_far_dist = if cli.meshlet_lod_far_dist.is_finite() {
        cli.meshlet_lod_far_dist.max(lod_near_dist + 1.0)
    } else {
        lod_near_dist + 25.0
    };
    let lod_shadow_error = if cli.meshlet_shadow_lod_error.is_finite() {
        cli.meshlet_shadow_lod_error.clamp(0.5, 8.0)
    } else {
        2.0
    };
    let meshlet_lod_settings = MeshletLodSettings {
        error_threshold: lod_near_error,
        far_error_threshold: lod_far_error,
        near_distance: lod_near_dist,
        far_distance: lod_far_dist,
        shadow_error_threshold: lod_shadow_error,
    };

    let base_far_error = lod_far_error.unwrap_or(lod_near_error.max(1.8));
    let max_near_error = cli
        .auto_lod_max_near
        .clamp(lod_near_error.max(0.25), 8.0);
    let max_far_error = cli
        .auto_lod_max_far
        .clamp(base_far_error.max(max_near_error + 0.4), 10.0);
    let auto_meshlet_lod = AutoMeshletLod {
        enabled: !cli.no_auto_lod,
        target_fps: cli.target_fps.clamp(24.0, 120.0),
        base_near_error: lod_near_error,
        base_far_error,
        max_near_error,
        max_far_error,
        current_scale: 1.0,
        motion_boost: 1.0,
    };

    app.insert_resource(meshlet_lod_settings)
        .insert_resource(auto_meshlet_lod)
        .insert_resource(dynamic_render_scale)
        .insert_resource(GlobalAmbientLight {
        color: Color::WHITE,
        brightness: 0.02,
        ..default()
    })
    .insert_resource(DirectionalLightShadowMap {
        size: shadow_map_size,
    })
    .insert_resource(RenderOptions {
        enable_bloom: cli.bloom,
        cas_strength: if cli.cas.is_finite() {
            cli.cas.clamp(0.0, 1.0)
        } else {
            0.0
        },
    })
    .insert_resource(RenderResolutionConfig {
        scale: render_scale,
        internal_size: initial_internal_size,
        output_size: initial_output_size,
        fixed_internal_size,
    })
    .insert_resource(MeshletSceneConfig {
        scene_dir: cli.scene_dir,
        manifest_file: cli.manifest,
        asset_source: "meshlet_scene".to_string(),
        max_lights: cli.max_lights,
        shadows_enabled,
        shadow_map_size,
        shadow_cascades: cli.shadow_cascades.clamp(1, 4),
        first_cascade_distance: cli.first_cascade_distance.max(2.0),
        shadow_distance: cli.shadow_distance,
        shadow_normal_bias: cli.shadow_normal_bias,
        shadow_depth_bias: cli.shadow_depth_bias,
        foliage_shadows: cli.foliage_shadows,
        light_intensity_scale: cli.light_intensity_scale,
        default_sun_illuminance: cli.default_sun_illuminance,
        default_point_lumens: cli.default_point_lumens,
        vlm_active,
        static_realtime_shadows: static_rt_shadows,
    })
    .insert_resource(irradiance_config)
    .insert_resource(vlm_config)
    .insert_resource(skybox_config)
    .insert_resource(CameraOverridePos(
        cli.camera_pos.as_deref().and_then(parse_vec3_csv),
    ))
    .insert_resource(StreamingConfig {
        enabled: !cli.no_streaming,
        load_distance: cli.load_distance,
        unload_distance: cli.unload_distance.max(cli.load_distance + 8.0),
        mesh3d_load_distance: cli.mesh3d_load_distance.max(0.0),
        mesh3d_unload_distance: cli.mesh3d_unload_distance.max(0.0),
        max_spawns_per_frame: cli.max_spawns_per_frame,
        max_mesh3d_spawns_per_frame: cli.max_mesh3d_spawns_per_frame,
        meshlet_budget_bytes: cli.meshlet_budget_mb.saturating_mul(1024 * 1024),
        total_meshlet_budget_bytes: if cli.gpu_reserve_mb > 0 {
            ((cli.gpu_reserve_mb as u64) * 90 / 100).saturating_mul(1024 * 1024)
        } else {
            0
        },
        detail_distance: cli.detail_distance.max(4.0),
        detail_unload_distance: cli.detail_unload_distance.max(cli.detail_distance + 4.0),
        detail_budget_bytes: cli.detail_budget_mb.saturating_mul(1024 * 1024),
        max_detail_upgrades_per_frame: cli.max_detail_upgrades_per_frame,
        mesh3d_lod_scale: if cli.mesh3d_lod_scale.is_finite() {
            cli.mesh3d_lod_scale.clamp(0.2, 2.0)
        } else {
            1.0
        },
        ..default()
    })
        .add_plugins((
            DefaultPlugins
                .set(AssetPlugin {
                    file_path: bevy_assets_dir,
                    ..default()
                })
                .set(ImagePlugin::default().with_default_sampler(default_sampler))
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Action Renderer (Meshlet + Irradiance Volume + Hybrid)".into(),
                        resolution: WindowResolution::new(cli.width, cli.height)
                            .with_scale_factor_override(cli.scale_factor),
                        present_mode: if cli.no_vsync {
                            PresentMode::AutoNoVsync
                        } else {
                            PresentMode::AutoVsync
                        },
                        ..default()
                    }),
                    ..default()
                })
                .set(RenderPlugin {
                    render_creation: WgpuSettings {
                        backends: Some(Backends::DX12 | Backends::VULKAN),
                        dx12_shader_compiler: Dx12Compiler::DynamicDxc {
                            dxc_path: "dxcompiler.dll".to_string(),
                        },
                        ..default()
                    }
                    .into(),
                    ..default()
                }),
            MeshletPlugin {
                // 提升至 209 万槽位 (~8MB VRAM)，防止大规模建筑流送 + 2 级联阴影并发光栅化时 Cluster 溢出破洞
                cluster_buffer_slots: 1 << 21,
            },
            FreeCameraPlugin,
            FrameTimeDiagnosticsPlugin::default(),
            LogDiagnosticsPlugin::default(),
            MeshletScenePlugin,
            Mesh3dLodPlugin,
            IrradianceScenePlugin,
            VlmScenePlugin,
            SkyboxScenePlugin,
            StreamingPlugin,
            CharacterActionStubPlugin,
            HudPlugin,
        ));

    if cli.gpu_profile {
        app.add_plugins(RenderDiagnosticsPlugin);
    }

    app.add_systems(Startup, setup_camera)
        .add_systems(PostStartup, apply_initial_camera_pose)
        .add_systems(Update, sync_scaled_render_target_on_resize)
        .run();
}

fn apply_initial_camera_pose(
    override_pos: Res<CameraOverridePos>,
    scene_view: Option<Res<SceneInitialView>>,
    mut cam_q: Query<&mut Transform, With<Camera3d>>,
) {
    let Ok(mut cam_tf) = cam_q.single_mut() else {
        return;
    };
    if let Some(pos) = override_pos.0 {
        let look_at = scene_view
            .as_ref()
            .map(|v| v.look_at)
            .filter(|t| t.distance_squared(pos) > 1.0)
            .unwrap_or(pos + Vec3::new(0.0, -0.5, -5.0));
        *cam_tf = Transform::from_translation(pos).looking_at(look_at, Vec3::Y);
        info!("已按 --camera-pos 覆盖初始相机坐标: pos={:?}, look_at={:?}", pos, look_at);
    } else if let Some(view) = scene_view {
        let target = if view.look_at.distance_squared(view.position) > 1.0 {
            view.look_at
        } else {
            view.position + Vec3::NEG_Z * 5.0
        };
        *cam_tf = Transform::from_translation(view.position).looking_at(target, Vec3::Y);
    }
}

fn build_render_scale_steps(min_scale: f32, max_scale: f32) -> Vec<f32> {
    if max_scale - min_scale < 0.02 {
        return vec![(max_scale * 100.0).round() / 100.0];
    }
    let mut steps = Vec::with_capacity(4);
    for i in 0..4 {
        let s = min_scale + (max_scale - min_scale) * (i as f32 / 3.0);
        steps.push(((s * 100.0).round() / 100.0).clamp(0.25, 1.0));
    }
    steps.dedup_by(|a, b| (*a - *b).abs() < 0.015);
    steps
}

pub(crate) fn apply_render_scale(
    new_scale: f32,
    resolution_cfg: &mut RenderResolutionConfig,
    scaled_target: Option<&ScaledRenderTarget>,
    images: &mut Assets<Image>,
) -> bool {
    let clamped = new_scale.clamp(0.25, 1.0);
    let new_internal = compute_scaled_size(
        resolution_cfg.output_size,
        clamped,
        resolution_cfg.fixed_internal_size,
    );
    let size_changed = new_internal != resolution_cfg.internal_size;
    resolution_cfg.scale = clamped;
    resolution_cfg.internal_size = new_internal;
    if size_changed
        && let Some(target) = scaled_target
        && let Some(mut image) = images.get_mut(&target.image)
    {
        image.resize(Extent3d {
            width: new_internal.x,
            height: new_internal.y,
            depth_or_array_layers: 1,
        });
    }
    size_changed
}

fn compute_scaled_size(
    output_size: UVec2,
    scale: f32,
    fixed_internal: Option<UVec2>,
) -> UVec2 {
    if let Some(fixed) = fixed_internal {
        let base = fixed.max(UVec2::splat(64));
        if scale >= 0.999 {
            return base;
        }
        let w = ((base.x as f32) * scale).round().max(64.0) as u32;
        let h = ((base.y as f32) * scale).round().max(64.0) as u32;
        return UVec2::new(w.min(base.x), h.min(base.y));
    }
    let clamped_out = output_size.max(UVec2::ONE);
    if scale >= 0.999 {
        return clamped_out;
    }
    let w = ((clamped_out.x as f32) * scale).round().max(64.0) as u32;
    let h = ((clamped_out.y as f32) * scale).round().max(64.0) as u32;
    UVec2::new(w.min(clamped_out.x.max(64)), h.min(clamped_out.y.max(64)))
}

fn setup_camera(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    render_opts: Res<RenderOptions>,
    drs: Res<DynamicRenderScale>,
    mut resolution_cfg: ResMut<RenderResolutionConfig>,
    skybox_config: Res<SkyboxConfig>,
    mut images: ResMut<Assets<Image>>,
    primary_window: Option<Single<&Window, With<PrimaryWindow>>>,
) {
    if let Some(window) = primary_window {
        let phys = UVec2::new(window.physical_width(), window.physical_height());
        if phys.x > 0 && phys.y > 0 {
            resolution_cfg.output_size = phys;
            resolution_cfg.internal_size = compute_scaled_size(
                phys,
                resolution_cfg.scale,
                resolution_cfg.fixed_internal_size,
            );
        }
    }

    let mut cam = commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(4.5, 2.2, 5.5).looking_at(Vec3::new(0.0, 0.6, 0.8), Vec3::Y),
        // MeshletPlugin 强制要求关闭 MSAA；保留 FXAA 避免触发 Bevy 主干 meshlet_prepass 的 bind_group 槽位 bug
        Msaa::Off,
        Fxaa::default(),
        AoDebugView::default(),
        EnvironmentMapLight {
            diffuse_map: asset_server.load("environment_maps/pisa_diffuse_rgb9e5_zstd.ktx2"),
            specular_map: asset_server.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2"),
            intensity: skybox_config.env_intensity,
            ..default()
        },
        FreeCamera::default(),
    ));
    if render_opts.cas_strength > 0.001 {
        cam.insert(ContrastAdaptiveSharpening {
            enabled: true,
            sharpening_strength: render_opts.cas_strength.clamp(0.0, 1.0),
            denoise: false,
        });
    }
    if render_opts.enable_bloom {
        cam.insert(Bloom::NATURAL);
    }

    if resolution_cfg.fixed_internal_size.is_some()
        || resolution_cfg.scale < 0.999
        || drs.steps.iter().any(|&s| s < 0.999)
    {
        let internal = resolution_cfg.internal_size;
        let mut target_image = Image::new_target_texture(
            internal.x,
            internal.y,
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Rgba8UnormSrgb),
        );
        // 显式使用 ClampToEdge + 双线性过滤，避免全局默认 Repeat 寻址在全屏放大边缘采到对面像素
        target_image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::linear());
        let target_handle = images.add(target_image);

        cam.insert((
            Camera {
                order: -1,
                ..default()
            },
            RenderTarget::Image(target_handle.clone().into()),
        ));

        commands.insert_resource(ScaledRenderTarget {
            image: target_handle.clone(),
        });

        // 原生分辨率 UI 合成相机：先画全屏缩放后的 3D 画面，再由上层 HudRoot (GlobalZIndex 0) 渲染原生清晰度文字
        commands.spawn((
            Camera2d,
            Camera {
                order: 1,
                clear_color: ClearColorConfig::Custom(Color::BLACK),
                ..default()
            },
            Msaa::Off,
            IsDefaultUiCamera,
        ));

        commands.spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                top: Val::Px(0.0),
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                ..default()
            },
            ImageNode::new(target_handle),
            GlobalZIndex(-100),
        ));

        info!(
            "启用 3D 内部分辨率缩放: scale={:.2}x, internal={}x{}, output={}x{}",
            resolution_cfg.scale,
            resolution_cfg.internal_size.x,
            resolution_cfg.internal_size.y,
            resolution_cfg.output_size.x,
            resolution_cfg.output_size.y,
        );
    }
}

fn sync_scaled_render_target_on_resize(
    mut resize_events: MessageReader<WindowResized>,
    primary_window: Option<Single<&Window, With<PrimaryWindow>>>,
    mut resolution_cfg: ResMut<RenderResolutionConfig>,
    scaled_target: Option<Res<ScaledRenderTarget>>,
    mut images: ResMut<Assets<Image>>,
) {
    let Some(window) = primary_window else {
        resize_events.clear();
        return;
    };
    let mut has_primary_resize = false;
    for _ev in resize_events.read() {
        has_primary_resize = true;
    }
    if !has_primary_resize {
        return;
    }

    let phys = UVec2::new(window.physical_width(), window.physical_height());
    if phys.x == 0 || phys.y == 0 || phys == resolution_cfg.output_size {
        return;
    }

    let new_internal = compute_scaled_size(
        phys,
        resolution_cfg.scale,
        resolution_cfg.fixed_internal_size,
    );
    let size_changed = new_internal != resolution_cfg.internal_size;
    resolution_cfg.output_size = phys;
    resolution_cfg.internal_size = new_internal;

    if size_changed
        && let Some(target) = scaled_target
        && let Some(mut image) = images.get_mut(&target.image)
    {
        image.resize(Extent3d {
            width: new_internal.x,
            height: new_internal.y,
            depth_or_array_layers: 1,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_internal_size_ignores_window_resize_when_unscaled() {
        let fixed = Some(UVec2::new(960, 540));
        assert_eq!(
            compute_scaled_size(UVec2::new(1578, 852), 1.0, fixed),
            UVec2::new(960, 540)
        );
        assert_eq!(
            compute_scaled_size(UVec2::new(2560, 1600), 1.0, fixed),
            UVec2::new(960, 540)
        );
        // 没有固定尺寸时保持 output * scale 原有行为
        assert_eq!(
            compute_scaled_size(UVec2::new(2560, 1600), 0.5, None),
            UVec2::new(1280, 800)
        );
    }
}
