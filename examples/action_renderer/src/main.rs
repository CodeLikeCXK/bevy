mod character_stub;
mod hud;
mod irradiance;
mod lod_loader;
mod scalability;
mod scene_loader;
mod skybox;
mod streaming;
mod vlm;

use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

use bevy::{
    anti_alias::{
        contrast_adaptive_sharpening::ContrastAdaptiveSharpening,
        fxaa::Fxaa,
    },
    asset::io::AssetSourceBuilder,
    camera::RenderTarget,
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    core_pipeline::prepass::DepthPrepass,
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
        batching::gpu_preprocessing::GpuPreprocessingSupport,
        diagnostic::RenderDiagnosticsPlugin,
        occlusion_culling::OcclusionCulling,
        render_resource::{Extent3d, TextureFormat},
        settings::{Backends, Dx12Compiler, InstanceFlags, WgpuSettings},
        ExtractSchedule, RenderApp, RenderPlugin,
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
use scalability::{
    detect_total_ram_mb, resolve_scalability, QualityPreset, ResolvedScalability,
    ScalabilityGovernor, SceneScaleStats, ShadowFilterChoice,
};
use skybox::{SkyboxConfig, SkyboxScenePlugin};
use streaming::{FarMaterialMode, RoomOcclusionConfig, StreamingConfig, StreamingPlugin};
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

    /// 可扩展画质/预算预设: auto（按内存与场景规模自动适配）| low | medium | high | ultra
    #[arg(long, default_value = "auto")]
    quality: String,

    /// 平行光阴影滤波模式: auto（VLM 减负时默认 Hardware2x2）| hardware2x2 | gaussian | temporal
    #[arg(long, default_value = "auto")]
    shadow_filter: String,

    /// 场景 PBR 贴图各向异性过滤倍率 (1..=16；未指定时随 --quality 自动设定)
    #[arg(long)]
    anisotropy: Option<u16>,

    /// 禁用 VLM v3 定向法线梯度（DirGI），并跳过梯度图集上传以节省 ~83MB 显存
    #[arg(long, default_value_t = false)]
    no_vlm_dir_gi: bool,

    /// VLM 定向法线梯度（DirGI）最大采样距离（米，<=0 关闭梯度采样；未指定时随 --quality 自动设定）
    #[arg(long)]
    vlm_dir_gi_distance: Option<f32>,

    /// VLM 双轴法线混合最大距离（米，<=0 关闭双轴混合；未指定时随 --quality 自动设定）
    #[arg(long)]
    vlm_dual_axis_distance: Option<f32>,

    /// 强制将植被/叶片类 AlphaBlend 材质转为 AlphaMask 以消除树叶透明过绘
    #[arg(long, default_value_t = false)]
    foliage_alpha_mask: bool,

    /// 禁止自动将植被类 AlphaBlend 材质转为 AlphaMask
    #[arg(long, default_value_t = false)]
    no_foliage_alpha_mask: bool,

    /// 禁用按距离流送（全部实例常驻）
    #[arg(long, default_value_t = false)]
    no_streaming: bool,

    /// 即使场景被判定为 Compact（如 Sponza），也强制开启分块距离流送
    #[arg(long, default_value_t = false)]
    force_streaming: bool,

    /// 场景最大实时局部光激活上限（依靠视锥前向优先 + GPU Clustered Lighting；0 表示不限制）
    #[arg(long, default_value_t = 16)]
    max_lights: usize,

    /// 区块加载时每帧最多生成的 Meshlet 实体数，避免 GPU staging/PersistentBuffer 同帧暴涨触发 TDR（0 表示不限制）
    #[arg(long, default_value_t = 8)]
    max_spawns_per_frame: usize,

    /// 区块加载时每帧最多发起加载/展开的 Mesh3d_LOD 项数，避免大面积植被同帧暴涨卡顿（0 表示不限制）
    #[arg(long, default_value_t = 32)]
    max_mesh3d_spawns_per_frame: usize,

    /// 运行期 `Mesh3d` 非透明植被 LOD 切换距离缩放因子（0.2..=2.0；未指定时随 --quality 自动设定）
    #[arg(long)]
    mesh3d_lod_scale: Option<f32>,

    /// 常驻 `Mesh3d` 植被估算三角面总上限（0 表示不限制；未指定时随 --quality 自动设定，防止百万面植被压垮集显）
    #[arg(long)]
    max_mesh3d_tris: Option<usize>,

    /// HLOD 切换距离倍率（默认 1.0；调小可更远保持 HLOD 以省内存，调大更早切入高精 Meshlet）
    #[arg(long, default_value_t = 1.0)]
    hlod_distance_scale: f32,

    /// 禁用离线区块合并 HLOD 代理，直接流送原始远景建筑（用于性能对照测试）
    #[arg(long, default_value_t = false)]
    no_hlod: bool,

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

    /// 地标级大建筑（>=10m 或 bevy_stream_tier=Landmark）加载距离（米，0 表示全图常驻；未指定时随场景规模自动设定）
    #[arg(long)]
    landmark_load_distance: Option<f32>,

    /// 地标级大建筑滞后卸载距离（米）
    #[arg(long)]
    landmark_unload_distance: Option<f32>,

    /// 主建筑结构（4~10m 或 Architecture）加载距离（米）
    #[arg(long)]
    arch_load_distance: Option<f32>,

    /// 主建筑结构滞后卸载距离（米）
    #[arg(long)]
    arch_unload_distance: Option<f32>,

    /// 中型道具（1.5~4m 或 Prop）加载距离（米）
    #[arg(long)]
    prop_load_distance: Option<f32>,

    /// 中型道具滞后卸载距离（米）
    #[arg(long)]
    prop_unload_distance: Option<f32>,

    /// 近景小件（<1.5m 或 Small）加载距离（米）
    #[arg(long)]
    small_load_distance: Option<f32>,

    /// 近景小件滞后卸载距离（米）
    #[arg(long)]
    small_unload_distance: Option<f32>,

    /// 矮草/灌木/半透明件激进加载与硬消失距离（米）
    #[arg(long)]
    foliage_near_distance: Option<f32>,

    /// 高大乔木/大型藤蔓激进加载与硬消失距离（米）
    #[arg(long)]
    foliage_far_distance: Option<f32>,

    /// 常驻 Mesh3d_LOD 实例总数硬上限（超限时优先卸载最远植被，0 表示不限制）
    #[arg(long, default_value_t = 2500)]
    max_mesh3d_resident: usize,

    /// 远景建筑（Landmark/Architecture）切换省贴图材质的距离阈值（米）
    #[arg(long)]
    far_material_distance: Option<f32>,

    /// 超远距建筑（Landmark/Architecture）退化为零贴图纯色材质的距离阈值（米）
    #[arg(long)]
    color_material_distance: Option<f32>,

    /// 远景建筑省贴图材质模式: albedo-only（仅留反照率省Normal/ORM）| color-only（纯材质底色）| full（关闭）
    #[arg(long)]
    far_material_mode: Option<String>,

    /// 双层流送 Layer 1 高精细节升格距离（米，结合前向速度预取焦点）
    #[arg(long)]
    detail_distance: Option<f32>,

    /// 双层流送 Layer 1 高精细节回落至 Layer 0 代理的卸载距离（米）
    #[arg(long)]
    detail_unload_distance: Option<f32>,

    /// 双层流送 Layer 1 高精细节常驻预算上限 (MB)
    #[arg(long)]
    detail_budget_mb: Option<u64>,

    /// 每帧最多发起的 Layer 1 高精网格异步升格数量
    #[arg(long, default_value_t = 2)]
    max_detail_upgrades_per_frame: usize,

    /// 关闭 4s 细节收敛突刺限制（按 `--max-detail-upgrades-per-frame` 匀速持续升级；运行期可按 `[U]` 切换）
    #[arg(long)]
    no_detail_4s_limit: bool,

    /// 运行期 2D `.ktx2` 贴图最大边长上限（像素，0 表示按磁盘原分辨率加载；设为 512 可无需重烘跳过 1024px 顶层 Mip 以节省 ~1GB 显存）
    #[arg(long)]
    runtime_tex_max_size: Option<u32>,

    /// Meshlet 磁盘资产常驻预算上限 (MB，防止超大型场景突破 DX12 2GiB 单缓冲上限；0 表示不限制)
    #[arg(long)]
    meshlet_budget_mb: Option<u64>,

    /// 启动时一次性预留的 Meshlet GPU 几何缓冲总量 (MiB，0 表示关闭预留、运行期按需逐步扩容)。
    /// 逐步扩容时「旧缓冲 + 新缓冲」同时驻留，常驻约 2 GB 时会因瞬时峰值触发 Out of Memory；
    /// 建议设为略高于 --meshlet-budget-mb 的值（例如预算 2200 -> 预留 2600）。
    #[arg(long)]
    gpu_reserve_mb: Option<u32>,

    /// VLM 光照贴图 Level 0（精细 texel）使用的最大视距（米）；超过后改用 2 倍粗的 Level 1，
    /// 远处高大穹顶/天花板出现方块状光照时可调大（会增加精细 tile 的采样范围）
    #[arg(long)]
    vlm_level0_distance: Option<f32>,
    /// 窗口渲染宽度（像素，默认 960 适配 8cx Gen 3 等集显以兼顾阴影与 30+ FPS；可指定 1280）
    #[arg(long, default_value_t = 960)]
    width: u32,

    /// 窗口渲染高度（像素，默认 540；可指定 720）
    #[arg(long, default_value_t = 540)]
    height: u32,

    /// 强制 DPI 缩放倍率（默认 1.0，避免 Windows 高分屏把物理像素放大 2x~4x 导致集显掉帧）
    #[arg(long, default_value_t = 1.0)]
    scale_factor: f32,

    /// 平行光阴影贴图尺寸（2 的幂，0 表示关闭实时阴影投射；未指定时随 --quality 自动设定）
    #[arg(long)]
    shadow_size: Option<usize>,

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

    /// 开启轻量级 GPU Debug Markers / Shader 调试信息（wgpu InstanceFlags::DEBUG，不影响正常帧率）
    #[arg(long, default_value_t = false)]
    gpu_debug: bool,

    /// 开启重型 DX12/Vulkan API 校验层（InstanceFlags::VALIDATION，会严重拖慢帧率，仅用于排查 DeviceLost/Validation）
    #[arg(long, default_value_t = false)]
    gpu_validation: bool,

    /// 开启每 2 秒一次的流送诊断摘要日志（输出 Base/Detail/M3D 占用与 HLOD 缺块详情）
    #[arg(long, default_value_t = false)]
    debug_stream: bool,

    /// 覆盖日志过滤表达式（例如 info,wgpu=warn,naga=warn,action_renderer=debug）
    #[arg(long)]
    log_filter: Option<String>,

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

    /// 固定 3D 内部渲染宽度（像素，0 表示跟随窗口尺寸 × --render-scale；未指定时随 --quality 与场景自动设定）
    #[arg(long)]
    internal_width: Option<u32>,

    /// 固定 3D 内部渲染高度（像素，0 表示跟随窗口尺寸 × --render-scale）
    #[arg(long)]
    internal_height: Option<u32>,

    /// 内置 Contrast Adaptive Sharpening (CAS) 锐化强度 (0.0..=1.0；<= 0 表示关闭，仅作用于 3D 相机后处理)
    #[arg(long, default_value_t = 0.0)]
    cas: f32,

    /// 禁用自动加载场景附带的预构建 Virtual Lightmap (.vlm.bin)
    #[arg(long, default_value_t = false)]
    no_vlm: bool,

    /// 可选显式覆盖 Virtual Lightmap (.vlm.bin) 路径（未指定时自动随场景清单或场景目录加载，无需额外参数）
    #[arg(long)]
    vlm: Option<String>,

    /// Virtual Lightmap 烘焙漫反射强度倍率（未指定时随场景规模自动设定，运行时可按 ; / ' 微调）
    #[arg(long)]
    vlm_intensity: Option<f32>,

    /// 启用 VLM 时仍在近景 (0..~14m) 保留静态场景实时太阳阴影（默认关闭，仅动态角色投射实时阴影以防室内门洞漏光与浮雕锯齿）
    #[arg(long, visible_alias = "static-rt-shadows", default_value_t = false)]
    static_realtime_shadows: bool,

    /// 禁用启用 VLM 时的近景静态实时太阳阴影，仅动态角色投射实时阴影（静态表面纯用 VLM）
    #[arg(long, default_value_t = false)]
    no_static_realtime_shadows: bool,

    /// Meshlet 屏幕空间 LOD 误差阈值（渲染像素，未指定时随 --quality 自动设定；可用 , / . 键实时调节）
    #[arg(long)]
    meshlet_lod_error: Option<f32>,

    /// 远景 Meshlet 屏幕 LOD 误差阈值（渲染像素，<= --meshlet-lod-error 或 <= 0 表示全距离统一阈值）
    #[arg(long)]
    meshlet_lod_far_error: Option<f32>,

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

    /// Meshlet LOD 自动调节的目标帧率 (FPS，未指定时随 --quality 与场景自动设定)
    #[arg(long)]
    target_fps: Option<f32>,

    /// AutoLOD 放宽时的近景最大误差上限（渲染像素）
    #[arg(long)]
    auto_lod_max_near: Option<f32>,

    /// AutoLOD 放宽时的远景最大误差上限（渲染像素）
    #[arg(long)]
    auto_lod_max_far: Option<f32>,

    /// 禁用基于 Room/Portal 的室内外区块遮挡剔除（默认开启，进入大殿后自动隐藏门洞视野外的外部区块）
    #[arg(long, default_value_t = false)]
    no_room_occlusion: bool,

    /// 为标准 Mesh3d / HLOD 启用实验性 GPU Hi-Z 遮挡剔除（会挂载 DepthPrepass + OcclusionCulling；默认关闭以防与 meshlet_prepass 冲突）
    #[arg(long, default_value_t = false)]
    gpu_occlusion_culling: bool,

    /// 动作游戏移动/冲刺速度上限 (m/s，Shift 加速)；默认 8.0 m/s 匹配无缝流送评测标准
    #[arg(long, default_value_t = 8.0)]
    camera_speed: f32,

    /// 普通步行速度 (m/s)；默认 4.5 m/s
    #[arg(long, default_value_t = 4.5)]
    walk_speed: f32,

    /// 解锁鼠标滚轮自由缩放相机速度（默认开启 Walk/Action 限速模式，按 [C] 可在运行期切换 Walk / Action / Free）
    #[arg(long, default_value_t = false)]
    unlock_camera_speed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraSpeedPreset {
    Walk,
    Action,
    Free,
}

#[derive(Resource, Clone, Debug)]
pub struct CameraSpeedConfig {
    pub preset: CameraSpeedPreset,
    pub action_walk_speed: f32,
    pub action_run_speed: f32,
    pub scroll_unlocked: bool,
}

impl CameraSpeedConfig {
    pub fn active_speeds(&self) -> (f32, f32, f32) {
        let locked_scroll = if self.scroll_unlocked { 0.06 } else { 0.0 };
        match self.preset {
            CameraSpeedPreset::Walk => (3.0, 4.5, locked_scroll),
            CameraSpeedPreset::Action => (
                self.action_walk_speed,
                self.action_run_speed,
                locked_scroll,
            ),
            CameraSpeedPreset::Free => (14.0, 28.0, 0.1),
        }
    }

    pub fn cycle_next(&mut self) {
        self.preset = match self.preset {
            CameraSpeedPreset::Action => CameraSpeedPreset::Free,
            CameraSpeedPreset::Free => CameraSpeedPreset::Walk,
            CameraSpeedPreset::Walk => CameraSpeedPreset::Action,
        };
    }

    pub fn label(&self) -> String {
        match self.preset {
            CameraSpeedPreset::Walk => "Walk 4.5m/s".to_string(),
            CameraSpeedPreset::Action => format!("Action {:.1}m/s", self.action_run_speed),
            CameraSpeedPreset::Free => "Free 28m/s".to_string(),
        }
    }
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
    shadow_filter: ShadowFilterChoice,
    gpu_occlusion_culling: bool,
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
    scale_stats: SceneScaleStats,
}

fn peek_manifest_extras(scene_dir: &Path, manifest_file: Option<&str>, no_hlod: bool) -> PeekedManifestExtras {
    let Some(manifest_path) = find_manifest_path(scene_dir, manifest_file) else {
        return PeekedManifestExtras::default();
    };
    let Ok(bytes) = std::fs::read(manifest_path) else {
        return PeekedManifestExtras::default();
    };
    let Ok(manifest) = serde_json::from_slice::<MeshletSceneManifest>(&bytes) else {
        return PeekedManifestExtras::default();
    };
    let mut unique_meshes: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut has_proxies = false;
    let mut estimated_meshlet_disk_bytes = 0u64;
    for inst in &manifest.meshlet_instances {
        if inst.proxy_mesh.is_some() {
            has_proxies = true;
        }
        if unique_meshes.insert(inst.mesh.as_str()) {
            let mesh_path = scene_dir.join(inst.mesh.replace('\\', "/"));
            estimated_meshlet_disk_bytes = estimated_meshlet_disk_bytes
                .saturating_add(std::fs::metadata(&mesh_path).map(|m| m.len()).unwrap_or(0));
        }
    }
    let hlod_cluster_count = manifest.hlod_clusters.len();
    let scale_stats = SceneScaleStats {
        meshlet_instance_count: manifest.meshlet_instances.len(),
        mesh3d_instance_count: manifest.mesh3d_instances.len(),
        material_count: manifest.materials.len(),
        lighting_zone_count: manifest.lighting_zones.len(),
        has_proxies,
        estimated_meshlet_disk_bytes,
        has_hlod: !no_hlod && hlod_cluster_count > 0,
        hlod_cluster_count,
    };
    PeekedManifestExtras {
        world_hdri: manifest.world_hdri,
        vlm_file: manifest.vlm_file,
        irradiance_file: manifest.irradiance_file,
        irradiance_bounds_min: manifest.irradiance_bounds_min,
        irradiance_bounds_max: manifest.irradiance_bounds_max,
        lighting_zones: manifest.lighting_zones,
        scale_stats,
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
    let bevy_assets_dir = resolve_bevy_assets_dir();
    let scene_dir_str = cli.scene_dir.to_string_lossy().to_string();

    let mut app = App::new();
    app.register_asset_source(
        "meshlet_scene",
        AssetSourceBuilder::platform_default(&scene_dir_str, None),
    );

    let peeked = peek_manifest_extras(&cli.scene_dir, cli.manifest.as_deref(), cli.no_hlod);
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

    let total_ram_mb = detect_total_ram_mb();
    let requested_quality = QualityPreset::from_cli_str(&cli.quality);
    let scalability = resolve_scalability(
        requested_quality,
        total_ram_mb,
        &peeked.scale_stats,
        vlm_active,
        static_rt_shadows,
    );

    let resolved_shadow_filter = match ShadowFilterChoice::from_cli_str(&cli.shadow_filter) {
        ShadowFilterChoice::Auto => scalability.shadow_filter,
        explicit => explicit,
    };
    let resolved_anisotropy = cli.anisotropy.unwrap_or(scalability.anisotropy_clamp).clamp(1, 16);
    let resolved_foliage_alpha_mask = if cli.no_foliage_alpha_mask {
        false
    } else if cli.foliage_alpha_mask {
        true
    } else {
        scalability.foliage_alpha_mask
    };
    let resolved_no_streaming = if cli.force_streaming {
        false
    } else {
        cli.no_streaming || scalability.no_streaming
    };
    let resolved_runtime_tex_max_size = cli
        .runtime_tex_max_size
        .unwrap_or(scalability.runtime_tex_max_size);
    let resolved_gpu_reserve_mb = cli.gpu_reserve_mb.unwrap_or(scalability.gpu_reserve_mb);
    let resolved_meshlet_budget_mb = cli
        .meshlet_budget_mb
        .unwrap_or(scalability.meshlet_budget_mb);
    let resolved_detail_budget_mb = cli
        .detail_budget_mb
        .unwrap_or(scalability.detail_budget_mb);
    let resolved_detail_distance = cli.detail_distance.unwrap_or(scalability.detail_distance);
    let resolved_detail_unload_distance = cli
        .detail_unload_distance
        .unwrap_or_else(|| scalability.detail_unload_distance.max(resolved_detail_distance + 6.0));
    let resolved_landmark_load_distance = cli
        .landmark_load_distance
        .unwrap_or(scalability.landmark_load_distance);
    let resolved_landmark_unload_distance = cli
        .landmark_unload_distance
        .unwrap_or_else(|| {
            if resolved_landmark_load_distance <= 0.0 {
                0.0
            } else {
                resolved_landmark_load_distance + 40.0
            }
        });
    let resolved_arch_load_distance = cli
        .arch_load_distance
        .unwrap_or(scalability.arch_load_distance);
    let resolved_arch_unload_distance = cli
        .arch_unload_distance
        .unwrap_or(resolved_arch_load_distance + 20.0);
    let resolved_prop_load_distance = cli
        .prop_load_distance
        .unwrap_or(scalability.prop_load_distance);
    let resolved_prop_unload_distance = cli
        .prop_unload_distance
        .unwrap_or(resolved_prop_load_distance + 12.0);
    let resolved_small_load_distance = cli
        .small_load_distance
        .unwrap_or(scalability.small_load_distance);
    let resolved_small_unload_distance = cli
        .small_unload_distance
        .unwrap_or(resolved_small_load_distance + 8.0);
    let resolved_foliage_near_distance = cli
        .foliage_near_distance
        .unwrap_or(scalability.foliage_near_distance);
    let resolved_foliage_far_distance = cli
        .foliage_far_distance
        .unwrap_or(scalability.foliage_far_distance);
    let resolved_far_material_distance = cli
        .far_material_distance
        .unwrap_or(scalability.far_material_distance);
    let resolved_color_material_distance = cli
        .color_material_distance
        .unwrap_or(scalability.color_material_distance);
    let resolved_far_material_mode = cli
        .far_material_mode
        .as_deref()
        .map(FarMaterialMode::from_cli_str)
        .unwrap_or(scalability.far_material_mode);
    let resolved_vlm_level0_distance = cli
        .vlm_level0_distance
        .unwrap_or(scalability.vlm_level0_distance)
        .max(1.0);
    let resolved_dir_gi_distance = if cli.no_vlm_dir_gi {
        0.0
    } else {
        cli.vlm_dir_gi_distance
            .unwrap_or(scalability.vlm_dir_gi_max_distance)
            .max(0.0)
    };
    let resolved_dual_axis_distance = cli
        .vlm_dual_axis_distance
        .unwrap_or(scalability.vlm_dual_axis_max_distance)
        .max(0.0);
    let resolved_shadow_size = cli.shadow_size.unwrap_or(scalability.shadow_size);
    let resolved_internal_width = cli.internal_width.unwrap_or(scalability.internal_width);
    let resolved_internal_height = cli.internal_height.unwrap_or(scalability.internal_height);
    let resolved_lod_error = cli.meshlet_lod_error.unwrap_or(scalability.meshlet_lod_error);
    let resolved_lod_far_error = cli
        .meshlet_lod_far_error
        .unwrap_or(scalability.meshlet_lod_far_error);
    let resolved_target_fps = cli.target_fps.unwrap_or(scalability.target_fps);
    let resolved_auto_lod_max_near = cli
        .auto_lod_max_near
        .unwrap_or(scalability.auto_lod_max_near);
    let resolved_auto_lod_max_far = cli.auto_lod_max_far.unwrap_or(scalability.auto_lod_max_far);

    set_meshlet_gpu_reserve_mb(resolved_gpu_reserve_mb);
    set_runtime_ktx2_max_texture_size(resolved_runtime_tex_max_size);

    let near_rt_shadow_fade = if vlm_active && static_rt_shadows && resolved_shadow_size > 0 {
        let max_cov = if cli.shadow_cascades.clamp(1, 4) <= 1 {
            cli.shadow_distance.min(cli.first_cascade_distance.max(8.0))
        } else {
            cli.first_cascade_distance
        };
        let near_max = max_cov.clamp(6.0, 16.0);
        Vec2::new(near_max * 0.55, near_max * 0.88)
    } else {
        Vec2::ZERO
    };
    let resolved_vlm_intensity = cli.vlm_intensity.unwrap_or(scalability.vlm_intensity);
    let resolved_mesh3d_lod_scale = cli.mesh3d_lod_scale.unwrap_or(scalability.mesh3d_lod_scale);
    let resolved_max_mesh3d_tris = cli.max_mesh3d_tris.unwrap_or(scalability.max_mesh3d_tris);
    let vlm_config = VlmConfig {
        asset_path: vlm_asset_path,
        zones: resolved_zones.clone(),
        enabled: vlm_active,
        intensity: resolved_vlm_intensity,
        level0_max_distance: resolved_vlm_level0_distance,
        near_rt_shadow_fade,
        allow_dir_gi: !cli.no_vlm_dir_gi,
        dir_gi_max_distance: resolved_dir_gi_distance,
        dual_axis_max_distance: resolved_dual_axis_distance,
        level_blend_start: scalability.vlm_level_blend_start,
        ..default()
    };
    let vlm_governor = ScalabilityGovernor::new(resolved_dir_gi_distance, resolved_dual_axis_distance);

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

    let shadows_enabled = resolved_shadow_size > 0;
    let shadow_map_size = if shadows_enabled {
        resolved_shadow_size.next_power_of_two().max(256)
    } else {
        256
    };

    // 将默认贴图寻址模式设为 Repeat + 各向异性过滤，作为平铺 UV（Sponza/Bistro 墙砖/地面）的全局兜底
    let mut default_sampler = ImageSamplerDescriptor::linear();
    default_sampler.set_address_mode(ImageAddressMode::Repeat);
    default_sampler.anisotropy_clamp = resolved_anisotropy;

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
    let fixed_internal_size = match (resolved_internal_width, resolved_internal_height) {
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

    let lod_near_error = if resolved_lod_error.is_finite() {
        resolved_lod_error.clamp(0.1, 8.0)
    } else {
        0.5
    };
    let lod_far_error = if resolved_lod_far_error.is_finite()
        && resolved_lod_far_error > lod_near_error + 0.001
    {
        Some(resolved_lod_far_error.clamp(lod_near_error, 8.0))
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
    let max_near_error = resolved_auto_lod_max_near
        .clamp(lod_near_error.max(0.25), 8.0);
    let max_far_error = resolved_auto_lod_max_far
        .clamp(base_far_error.max(max_near_error + 0.4), 10.0);
    let auto_meshlet_lod = AutoMeshletLod {
        enabled: !cli.no_auto_lod,
        target_fps: resolved_target_fps.clamp(24.0, 120.0),
        base_near_error: lod_near_error,
        base_far_error,
        max_near_error,
        max_far_error,
        current_scale: 1.0,
        motion_boost: 1.0,
    };

    let mut wgpu_instance_flags = WgpuSettings::default().instance_flags;
    if cli.gpu_debug {
        wgpu_instance_flags.insert(InstanceFlags::DEBUG);
    }
    if cli.gpu_validation {
        wgpu_instance_flags.insert(InstanceFlags::VALIDATION);
    } else {
        wgpu_instance_flags.remove(InstanceFlags::VALIDATION);
    }
    let resolved_log_filter = cli
        .log_filter
        .clone()
        .or_else(|| std::env::var("RUST_LOG").ok())
        .unwrap_or_else(|| "info,wgpu=warn,naga=warn".to_string());

    app.insert_resource(meshlet_lod_settings)
        .insert_resource(auto_meshlet_lod)
        .insert_resource(dynamic_render_scale)
        .insert_resource(scalability.clone())
        .insert_resource(vlm_governor)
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
        shadow_filter: resolved_shadow_filter,
        gpu_occlusion_culling: cli.gpu_occlusion_culling,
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
        anisotropy_clamp: resolved_anisotropy,
        foliage_alpha_mask: resolved_foliage_alpha_mask,
        effective_shadow_cascades: cli.shadow_cascades.clamp(1, 4),
        shadow_filter_label: resolved_shadow_filter.label().to_string(),
    })
    .insert_resource(irradiance_config)
    .insert_resource(vlm_config)
    .insert_resource(skybox_config)
    .insert_resource(CameraOverridePos(
        cli.camera_pos.as_deref().and_then(parse_vec3_csv),
    ))
    .insert_resource(StreamingConfig {
        enabled: !resolved_no_streaming,
        load_distance: cli.load_distance,
        unload_distance: cli.unload_distance.max(cli.load_distance + 8.0),
        mesh3d_load_distance: cli.mesh3d_load_distance.max(0.0),
        mesh3d_unload_distance: cli.mesh3d_unload_distance.max(0.0),
        landmark_load_distance: resolved_landmark_load_distance.max(0.0),
        landmark_unload_distance: if resolved_landmark_load_distance <= 0.0 {
            0.0
        } else {
            resolved_landmark_unload_distance
                .max(resolved_landmark_load_distance + 15.0)
        },
        arch_load_distance: resolved_arch_load_distance.max(10.0),
        arch_unload_distance: resolved_arch_unload_distance.max(resolved_arch_load_distance + 12.0),
        prop_load_distance: resolved_prop_load_distance.max(6.0),
        prop_unload_distance: resolved_prop_unload_distance.max(resolved_prop_load_distance + 8.0),
        small_load_distance: resolved_small_load_distance.max(4.0),
        small_unload_distance: resolved_small_unload_distance.max(resolved_small_load_distance + 6.0),
        foliage_near_distance: resolved_foliage_near_distance.max(4.0),
        foliage_far_distance: resolved_foliage_far_distance.max(6.0),
        max_mesh3d_resident: cli.max_mesh3d_resident,
        max_mesh3d_tris: resolved_max_mesh3d_tris,
        far_material_distance: resolved_far_material_distance.max(8.0),
        color_material_distance: resolved_color_material_distance.max(resolved_far_material_distance + 15.0),
        far_material_mode: resolved_far_material_mode,
        max_spawns_per_frame: cli.max_spawns_per_frame,
        max_mesh3d_spawns_per_frame: cli.max_mesh3d_spawns_per_frame,
        meshlet_budget_bytes: resolved_meshlet_budget_mb.saturating_mul(1024 * 1024),
        total_meshlet_budget_bytes: if !resolved_no_streaming
            && resolved_meshlet_budget_mb > 0
            && resolved_gpu_reserve_mb > 0
        {
            // 磁盘 .meshlet_mesh 含 LZ4 压缩（解压进 GPU 后膨胀约 1.35x~1.6x）；
            // 将磁盘总盘预算封顶在预留缓冲的 58%，从根源杜绝运行时 PersistentGpuBuffer 扩容拷贝 OOM
            ((resolved_gpu_reserve_mb as u64) * 58 / 100).saturating_mul(1024 * 1024)
        } else {
            0
        },
        detail_distance: resolved_detail_distance.max(4.0),
        detail_unload_distance: resolved_detail_unload_distance.max(resolved_detail_distance + 4.0),
        detail_budget_bytes: resolved_detail_budget_mb.saturating_mul(1024 * 1024),
        max_detail_upgrades_per_frame: cli.max_detail_upgrades_per_frame,
        detail_sla_burst: !cli.no_detail_4s_limit,
        mesh3d_lod_scale: if resolved_mesh3d_lod_scale.is_finite() {
            resolved_mesh3d_lod_scale.clamp(0.2, 2.0)
        } else {
            1.0
        },
        static_rt_shadows,
        ..default()
    })
        .insert_resource(streaming::HlodConfig {
            enabled: !cli.no_hlod,
            distance_scale: cli.hlod_distance_scale.clamp(0.3, 3.0),
        })
        .add_plugins((
            DefaultPlugins
                .set(bevy::log::LogPlugin {
                    filter: resolved_log_filter,
                    level: bevy::log::Level::INFO,
                    ..default()
                })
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
                        instance_flags: wgpu_instance_flags,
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

    if cli.gpu_occlusion_culling
        && let Some(render_app) = app.get_sub_app_mut(RenderApp)
    {
        render_app.add_systems(ExtractSchedule, detect_gpu_occlusion_culling_support);
    }

    let resolved_run_speed = if cli.camera_speed.is_finite() {
        cli.camera_speed.clamp(1.0, 60.0)
    } else {
        8.0
    };
    let resolved_walk_speed = if cli.walk_speed.is_finite() {
        cli.walk_speed.clamp(0.5, resolved_run_speed)
    } else {
        4.5f32.min(resolved_run_speed)
    };

    app.insert_resource(CameraSpeedConfig {
        preset: CameraSpeedPreset::Action,
        action_walk_speed: resolved_walk_speed,
        action_run_speed: resolved_run_speed,
        scroll_unlocked: cli.unlock_camera_speed,
    })
    .insert_resource(RoomOcclusionConfig {
        enabled: !cli.no_room_occlusion,
        ..default()
    })
    .insert_resource(streaming::StreamProgressStatus {
        debug_diag_log: cli.debug_stream,
        ..default()
    })
    .add_systems(Startup, (setup_camera, log_scalability_profile))
    .add_systems(PostStartup, apply_initial_camera_pose)
    .add_systems(
        Update,
        (
            sync_scaled_render_target_on_resize,
            auto_disable_unsupported_gpu_occlusion_culling,
        ),
    )
    .run();
}

static GPU_CULLING_CHECKED: AtomicBool = AtomicBool::new(false);
static GPU_CULLING_SUPPORTED: AtomicBool = AtomicBool::new(false);

fn detect_gpu_occlusion_culling_support(
    support: Option<Res<GpuPreprocessingSupport>>,
    mut done: Local<bool>,
) {
    if *done {
        return;
    }
    if let Some(sup) = support {
        GPU_CULLING_SUPPORTED.store(sup.is_culling_supported(), Ordering::Relaxed);
        GPU_CULLING_CHECKED.store(true, Ordering::Release);
        *done = true;
    }
}

fn auto_disable_unsupported_gpu_occlusion_culling(
    mut commands: Commands,
    render_opts: Res<RenderOptions>,
    cams: Query<Entity, (With<Camera3d>, With<OcclusionCulling>)>,
    mut handled: Local<bool>,
) {
    if *handled || !render_opts.gpu_occlusion_culling {
        return;
    }
    if !GPU_CULLING_CHECKED.load(Ordering::Acquire) {
        return;
    }
    *handled = true;
    if !GPU_CULLING_SUPPORTED.load(Ordering::Relaxed) {
        for entity in &cams {
            commands
                .entity(entity)
                .remove::<(DepthPrepass, OcclusionCulling)>();
        }
        warn!(
            "当前 GPU 不支持 GPU Preprocessing / Indirect Drawing，--gpu-occlusion-culling 无法执行硬件遮挡剔除且会白跑 DepthPrepass；已自动移除 DepthPrepass/OcclusionCulling 以恢复帧率"
        );
    }
}

fn log_scalability_profile(
    scalability: Res<ResolvedScalability>,
    scene_config: Res<MeshletSceneConfig>,
    streaming: Res<StreamingConfig>,
    hlod_config: Res<streaming::HlodConfig>,
    vlm_config: Res<VlmConfig>,
    shadow_map: Res<DirectionalLightShadowMap>,
) {
    info!(
        "可扩展配置就绪: RAM={}MB | Scene={} (hlod={}x{:.2}) | Quality={} (req={}) | Target={:.0}fps | Shadow={}px {} | Aniso={}x | FoliageMask={} | Streaming={} | GpuReserve={}MB | Base={:.0}MB | Detail={:.0}MB | TotalCap={:.0}MB | VLM(L0<={:.0}m, DirGI<={:.0}m, Dual<={:.0}m)",
        scalability.total_ram_mb,
        scalability.scene_scale.label(),
        hlod_config.enabled,
        hlod_config.distance_scale,
        scalability.effective_quality.label(),
        scalability.requested_quality.label(),
        scalability.target_fps,
        shadow_map.size,
        scene_config.shadow_filter_label,
        scene_config.anisotropy_clamp,
        scene_config.foliage_alpha_mask,
        streaming.enabled,
        scalability.gpu_reserve_mb,
        (streaming.meshlet_budget_bytes as f64) / (1024.0 * 1024.0),
        (streaming.detail_budget_bytes as f64) / (1024.0 * 1024.0),
        (streaming.total_meshlet_budget_bytes as f64) / (1024.0 * 1024.0),
        vlm_config.level0_max_distance,
        vlm_config.dir_gi_max_distance,
        vlm_config.dual_axis_max_distance,
    );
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
    speed_cfg: Res<CameraSpeedConfig>,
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
        render_opts.shadow_filter.to_bevy(),
        AoDebugView::default(),
        EnvironmentMapLight {
            diffuse_map: asset_server.load("environment_maps/pisa_diffuse_rgb9e5_zstd.ktx2"),
            specular_map: asset_server.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2"),
            intensity: skybox_config.env_intensity,
            ..default()
        },
        FreeCamera {
            walk_speed: speed_cfg.active_speeds().0,
            run_speed: speed_cfg.active_speeds().1,
            scroll_factor: speed_cfg.active_speeds().2,
            ..default()
        },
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
    if render_opts.gpu_occlusion_culling {
        cam.insert((DepthPrepass, OcclusionCulling));
        info!("已为 Camera3d 启用实验性 GPU Hi-Z 遮挡剔除 (DepthPrepass + OcclusionCulling)");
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
