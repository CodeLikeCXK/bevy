mod ao_baker;
mod gltf_stream;
mod hlod_baker;
mod ktx2_writer;
mod lod_mesh;
mod probe_baker;
mod scene;
mod texture_export;
mod vlm_baker;
mod vlm_gpu;

use std::path::{Path, PathBuf};
use std::time::Instant;

use ao_baker::{bake_vertex_ao, AoBakeConfig, AoBvh};
use gltf_stream::{MeshViewCache, StreamingGltf};
use hlod_baker::{HlodBakeConfig, HlodSimplifyMode};
use probe_baker::ProbeBakeConfig;
use regex::Regex;
use vlm_baker::VlmBakeConfig;

use bevy_asset::saver::{AssetSaver, SavedAsset};
use bevy_asset::{AssetPath, RenderAssetUsages};
use bevy_mesh::{Indices, Mesh, PrimitiveTopology};
use bevy_pbr::experimental::meshlet::{
    MeshletMesh, MeshletMeshBuildOptions, MeshletMeshSaver,
    MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
};
use clap::Parser;
use scene::{MemoryWriter, SceneExportOptions};

/// 命令行参数
#[derive(Parser, Debug)]
#[command(
    name = "makemeshlet",
    about = "离线独立预处理工具：将 Blender/GLTF 网格转换为 Bevy MeshletMesh 资产 (.meshlet_mesh)"
)]
struct Args {
    /// 输入的 .gltf 或 .glb 文件路径
    #[arg(short, long)]
    input: PathBuf,

    /// 输出文件路径或目标目录（默认输出到与输入文件相同目录）
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// 顶点坐标定点数对齐量化因子 (x 表示 1/2^x 厘米，默认 4 = 1/16 厘米)
    #[arg(short, long, default_value_t = MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR)]
    quantization: u8,

    /// 启用场景模式：遍历节点树变换、按材质合并静态图元、提取灯光与材质并导出 .meshlet_scene.json
    #[arg(long, default_value_t = false)]
    scene: bool,

    /// 场景模式下禁用按材质合并（保留各节点独立实例与坐标，仍去重共享同一 Mesh 的资产）
    #[arg(long, default_value_t = false)]
    no_merge: bool,

    /// 场景模式下不参与静态合并的节点名称前缀（可多次指定，如 --dynamic-prefix Wheel_）
    #[arg(long = "dynamic-prefix")]
    dynamic_prefixes: Vec<String>,

    /// 场景模式下导出 GLB 内嵌/引用贴图到输出目录的 textures/ 子目录
    #[arg(long, default_value_t = false)]
    export_textures: bool,

    /// 导出贴图的最大边长（像素）；超过该尺寸将按比例降采样，0 表示不限制（针对集显/轻薄本推荐 1024 或 512）
    #[arg(long, default_value_t = 1024)]
    max_texture_size: u32,

    /// 法线贴图最大边长（像素）；未指定时默认跟随 --max-texture-size，0 表示不限制
    #[arg(long)]
    max_normal_size: Option<u32>,

    /// ORM / Occlusion / MetallicRoughness 贴图最大边长（像素）；未指定时默认跟随 --max-texture-size，0 表示不限制
    #[arg(long)]
    max_orm_size: Option<u32>,

    /// 禁用将分离的 Occlusion 与 MetallicRoughness 贴图自动打包为单张标准 ORM 贴图（默认开启自动打包）
    #[arg(long, default_value_t = false)]
    no_pack_orm: bool,

    /// 场景模式下静态合批的空间网格边长（米），用于自动切分超大房间以便分块流送卸载；0 表示禁用空间切分
    #[arg(long, default_value_t = 12.0)]
    grid_size: f32,

    /// 场景模式下单个静态 Meshlet 批次的最大三角形数上限，超出自动拆批；0 表示不限制
    #[arg(long, default_value_t = 250000)]
    max_batch_tris: usize,

    /// 场景模式下同一图元出现 >= N 次时自动走局部实例化复用（不并入静态大网格）；0 表示禁用自动实例化
    #[arg(long, default_value_t = 3)]
    auto_instance_min: usize,

    /// 禁用离线静态逐顶点 AO 烘焙（默认开启；禁用后所有顶点 AO 为 1.0）
    #[arg(long, default_value_t = false)]
    no_ao: bool,

    /// 静态逐顶点 AO 每个顶点的余弦加权半球射线采样数（默认 32）
    #[arg(long, default_value_t = 32)]
    ao_samples: u32,

    /// 静态逐顶点 AO 最大遮蔽检测半径（米，默认 1.5；建议控制为接触遮蔽尺度，避免与 IrradianceVolume 重复压暗室内）
    #[arg(long, default_value_t = 1.5)]
    ao_radius: f32,

    /// 静态逐顶点 AO 对比度幂指数（默认 1.0，>1.0 会加深缝隙对比度）
    #[arg(long, default_value_t = 1.0)]
    ao_power: f32,

    /// 静态逐顶点 AO 射线法线偏移量（米）；未指定时自动取 clamp(ao_radius * 0.0025, 0.0005, 0.01)
    #[arg(long)]
    ao_bias: Option<f32>,

    /// 允许显式标记为 MESH3D_LOD 的物体保留 glTF AlphaMode::Blend（默认自动转为 AlphaMode::Mask 以避免透明过绘瓶颈）
    #[arg(long, default_value_t = false)]
    lod_keep_blend: bool,

    /// 禁用离线静态表面虚拟光照贴图（Virtual Lightmap SpatialHash Tile）烘焙（场景模式下默认开启）
    #[arg(long, default_value_t = false)]
    no_vlm: bool,

    /// 仅离线烘焙静态表面虚拟光照贴图 (.vlm.bin)，跳过贴图导出、逐顶点 AO 与 Meshlet/LOD 网格构建（自动启用 --scene）
    #[arg(long, default_value_t = false)]
    vlm_only: bool,

    /// VLM Level 0 单纹素物理尺寸（米，默认 0.06m = 6cm；单 8x8 砖块覆盖 48cm x 48cm）
    #[arg(long, default_value_t = 0.06)]
    vlm_texel_size: f32,

    /// VLM 空间层级数量（1..=3，默认 2：Level 0 精细 + Level 1 远景平滑回退）
    #[arg(long, default_value_t = 2)]
    vlm_levels: u32,

    /// VLM 每有效纹素的半球路径追踪采样数（默认 32，配合 3x3 切平面法线感知平滑）
    #[arg(long, default_value_t = 32)]
    vlm_samples: u32,

    /// VLM 间接漫反射反弹迭代次数（基于哈希缓存自举，默认 2）
    #[arg(long, default_value_t = 2)]
    vlm_bounces: u32,

    /// VLM 主平行光软阴影视锥角半径（度，默认 1.2°）
    #[arg(long, default_value_t = 1.2)]
    vlm_sun_angle_deg: f32,

    /// VLM 主平行光软阴影锥形射线采样数（1..=64，默认 24）
    #[arg(long, default_value_t = 24)]
    vlm_shadow_rays: u32,

    /// VLM 间接光反弹强度倍率（默认 1.0）
    #[arg(long, default_value_t = 1.0)]
    vlm_gi_scale: f32,

    /// VLM 天光离线烘焙强度倍率（默认 1.0；控制暗部天光基础照度）
    #[arg(long, default_value_t = 1.0)]
    vlm_sky_scale: f32,

    /// VLM 点/聚光灯遮挡测试终点灯具避让半径（米，默认 0.35；跳过灯笼/灯罩自身几何体，消除圆点走样）
    #[arg(long, default_value_t = 0.35)]
    vlm_light_clearance: f32,

    /// VLM 点/聚光灯球面软阴影采样半径（米，默认 0.15）
    #[arg(long, default_value_t = 0.15)]
    vlm_light_radius: f32,

    /// 强制使用多线程 CPU 烘焙 VLM（默认优先启用 headless wgpu GPU 加速，不可用时自动回退 CPU）
    #[arg(long, default_value_t = false)]
    vlm_cpu: bool,

    /// VLM GI 层安全砖块上限（默认 240000；独立高精度太阳阴影层由 --vlm-shadow-max-tiles 控制）
    #[arg(long, default_value_t = 240_000)]
    vlm_max_tiles: usize,

    /// VLM 独立太阳阴影层 (R8Unorm 2D Array) Level 0 物理纹素尺寸（米，默认 0.04 = 4cm；<=0 禁用独立阴影层）
    #[arg(long, default_value_t = 0.04)]
    vlm_shadow_texel_size: f32,

    /// VLM 独立太阳阴影层空间 LOD 层数（1..=2，默认 1）
    #[arg(long, default_value_t = 1)]
    vlm_shadow_levels: u32,

    /// VLM 独立太阳阴影层安全砖块上限（默认 800000；每层 4090x4090 R8Unorm 可容纳 167281 砖块，约 16MB/层）
    #[arg(long, default_value_t = 800_000)]
    vlm_shadow_max_tiles: usize,

    /// 禁用静态 AlphaMode::Mask 物件（如树叶/镂空栏杆）的 VLM 透明穿透阴影烘焙
    #[arg(long, default_value_t = false)]
    no_vlm_alpha_mask_shadows: bool,

    /// VLM AlphaMask 透射遮罩降采样最大边长（像素，默认 256，范围 64..=1024）
    #[arg(long, default_value_t = 256)]
    vlm_alpha_mask_size: u32,

    /// 禁用 VLM 独立太阳阴影层的方差稀疏边缘压缩（退化为全砖块密集阴影层）
    #[arg(long, default_value_t = false)]
    no_vlm_sparse_shadow: bool,

    /// 禁用 `.vlm.bin` v3 方向辐射照度梯度图集生成
    #[arg(long, default_value_t = false)]
    no_vlm_directional: bool,

    /// 禁用静态半透明物体（玻璃/AlphaBlend）对 VLM 的彩色透射色溢阴影烘焙
    #[arg(long, default_value_t = false)]
    no_vlm_translucent: bool,

    /// GPU VLM 烘焙占空比上限 (0.30..=1.0；默认 0.88 在每次计算片之间为桌面指针刷新留出微间隙，设为 1.0 可无人值守满载全速)
    #[arg(long, default_value_t = 0.88)]
    vlm_gpu_duty: f32,

    /// 启用植被/离散叶片 Meshlet 构建模式（空间邻近聚类 + sloppy 远景兜底简化；场景模式下也可由节点 extras bevy_foliage=true 逐物体触发）
    #[arg(long, default_value_t = false)]
    foliage_meshlet: bool,

    /// 世界空间 AABB 裁剪盒，格式: min_x,min_y,min_z,max_x,max_y,max_z（零 IO 访问器包围盒过滤）
    #[arg(long, allow_hyphen_values = true)]
    crop_aabb: Option<String>,

    /// 仅保留名称或祖先名称匹配正则的节点子树（可多次指定）
    #[arg(long = "filter-node")]
    filter_nodes: Vec<String>,

    /// 跳过名称匹配正则的节点及其全部子树（可多次指定）
    #[arg(long = "skip-node")]
    skip_nodes: Vec<String>,

    /// 跳过网格名或材质名匹配正则的图元（可多次指定）
    #[arg(long = "skip-mesh")]
    skip_meshes: Vec<String>,

    /// 全局预简化比例 (0.05..=1.0)，在构建 Meshlet/VLM 前用 meshopt 减面
    #[arg(long)]
    presimplify_ratio: Option<f32>,

    /// 按正则规则指定预简化比例，格式: REGEX=RATIO（可多次指定，按顺序命中第一条）
    #[arg(long = "presimplify-rule")]
    presimplify_rules: Vec<String>,

    /// 近景高精度加成规则，格式: REGEX=MAX_TRIS[:ERR_MM]（可多次指定，按顺序命中第一条）。
    /// 命中的图元使用更大的单图元三角预算 MAX_TRIS，并以绝对误差上限 ERR_MM 毫米（默认 3）且不启用 Permissive 进行简化。
    #[arg(long = "detail-boost-rule")]
    detail_boost_rules: Vec<String>,

    /// 单图元三角面数硬上限（超出时自动 meshopt 简化至此上限；0 表示不限制）
    #[arg(long, default_value_t = 0)]
    max_prim_tris: usize,

    /// 断点续传：跳过输出目录中已存在且非空的 .meshlet_mesh/.mesh3d_lod/.ktx2/.dds/VLM 文件
    #[arg(long, default_value_t = false)]
    resume: bool,

    /// 多 Zone 光照分区 XZ 网格尺寸（米，0 表示全局单一 VLM + 探针，>0 启用分区热切换）
    #[arg(long, default_value_t = 0.0)]
    zone_size: f32,

    /// 多 Zone 烘焙时边界向外扩充的静态遮挡外缘宽度（米，默认 6.0，防止边界反弹看到虚空）
    #[arg(long, default_value_t = 6.0)]
    zone_overlap: f32,

    /// VLM 离线烘焙几何总面数上限（超出时用 meshopt 自动生成粗糙代理几何进行光线追踪，0 表示不限制）
    #[arg(long, default_value_t = 0)]
    vlm_max_tris: usize,

    /// 全局静态逐顶点 AO BVH 代理面数上限（默认 4000000，避免百亿面级场景实时展开 OOM；0 表示不限制）
    #[arg(long, default_value_t = 4_000_000)]
    ao_max_tris: usize,

    /// 禁用随 VLM 同步烘焙的 3D Irradiance Volume 探针 (.irradiance.ktx2)
    #[arg(long, default_value_t = false)]
    no_probes: bool,

    /// 3D Irradiance Volume 探针体素分辨率，格式: Rx,Ry,Rz（默认 24,8,24）
    #[arg(long)]
    probe_res: Option<String>,

    /// 探针每个轴向余弦半球采样数（默认 64）
    #[arg(long, default_value_t = 64)]
    probe_spp: u32,

    /// 可选探针垂直活动高度带裁剪，格式: min_y,max_y（适用于有限高低差关卡）
    #[arg(long, allow_hyphen_values = true)]
    probe_height_band: Option<String>,

    /// 显式指定 World HDRI 环境贴图路径（覆盖 glTF extras / 旁路 JSON）
    #[arg(long)]
    hdri: Option<PathBuf>,

    /// CLI HDRI 强度倍率（默认 1.0）
    #[arg(long, default_value_t = 1.0)]
    hdri_strength: f32,

    /// CLI HDRI 偏航旋转角（度，默认 0.0）
    #[arg(long, default_value_t = 0.0)]
    hdri_yaw: f32,

    /// 显式注入/覆盖主平行光朝向光源的单位向量，格式: x,y,z（如 0.6,0.7,0.36）
    #[arg(long, allow_hyphen_values = true)]
    sun_dir: Option<String>,

    /// 显式主平行光线性 RGB 颜色，格式: r,g,b（默认 1.0,1.0,1.0）
    #[arg(long)]
    sun_color: Option<String>,

    /// 显式主平行光照度（lux，未指定 --sun-color/--sun-dir 时默认沿用场景灯光，注入太阳默认 22000 lux）
    #[arg(long)]
    sun_illuminance: Option<f32>,

    /// 覆盖植被 MESH3D_LOD 默认切换与剔除距离，格式: d0,d1,d2（如 18,45,90）
    #[arg(long)]
    foliage_lod_dists: Option<String>,

    /// 双层流送 Layer 0 保拓扑代理 Meshlet 面数上限（>0 时为高模生成伴随 `*_proxy.meshlet_mesh`）
    #[arg(long, default_value_t = 0)]
    proxy_max_tris: usize,

    /// 增量重烘所有伴随 `*_proxy.meshlet_mesh`（配合 --resume 跳过已导出的贴图与完好高模，仅重生成代理网格）
    #[arg(long, default_value_t = false)]
    rebuild_proxies: bool,

    /// 局部代理面数加成规则，格式: REGEX=MAX_TRIS（例如 WallArchGrate=15000，可多次指定）
    #[arg(long = "proxy-boost-rule")]
    proxy_boost_rules: Vec<String>,

    /// 在 --rebuild-proxies 模式下仅重生成命中 --proxy-boost-rule 的代理，其余保持原样
    #[arg(long, default_value_t = false)]
    proxy_boost_only: bool,

    /// 仅从现有 `.mesh3d_lod` 并行重算多级 LOD1/LOD2（应用离散叶片抽稀，跳过 glTF 遍历）
    #[arg(long, default_value_t = false)]
    rebuild_mesh3d_lods: bool,

    /// 多 Zone 模式下仅烘焙匹配的分区 ID 子串（逗号分隔，如 zone_1_0,zone_1_-1,zone_2_0；其余分区保留磁盘已有结果）
    #[arg(long)]
    zone_filter: Option<String>,

    /// 开启自动网格空间合并 HLOD（将远景 Architecture/Landmark 静态分块烘焙为 `Mesh3dLod` 低面双桶代理）
    #[arg(long, default_value_t = false)]
    hlod_auto: bool,

    /// 仅对已有 `.meshlet_scene.json`（或 `.glb`）执行 HLOD 烘焙并更新清单 `hlod_clusters`，跳过 Meshlet/VLM/贴图构建
    #[arg(long, default_value_t = false)]
    hlod_only: bool,

    /// HLOD 自动合批网格边长（米，默认 16.0）
    #[arg(long, default_value_t = 16.0)]
    hlod_cell_size: f32,

    /// HLOD 与精细 Meshlet 子块切换距离阈值（米，默认 25.0）
    #[arg(long, default_value_t = 25.0)]
    hlod_switch_dist: f32,

    /// 单个 HLOD 集群简化后的最大目标三角面数（默认 12000）
    #[arg(long, default_value_t = 12000)]
    hlod_target_tris: usize,

    /// 允许纳入 HLOD 的分级标签白名单（逗号分隔，默认 Landmark,Architecture）
    #[arg(long, default_value = "Landmark,Architecture")]
    hlod_tiers: String,

    /// 可选手动分组规则与排除正则 JSON 配置文件路径
    #[arg(long)]
    hlod_groups_json: Option<PathBuf>,

    /// HLOD 简化策略: auto(高密自动体素外壳,默认) | simplify(拓扑简化) | remesh(强制体素 Surface Nets 外壳)
    #[arg(long, default_value = "auto")]
    hlod_mode: String,

    /// HLOD 体素外壳重网格化体素边长（米，默认 0.12，仅 remesh/auto 生效）
    #[arg(long, default_value_t = 0.12)]
    hlod_voxel_size: f32,

    /// HLOD 离线烘焙 Albedo+AO 贴图图集尺寸（像素，默认 512；设为 0 禁用贴图退回纯顶点色）
    #[arg(long, default_value_t = 512)]
    hlod_atlas_size: u32,

    /// HLOD 单资产预减面参考绝对误差（米，默认 0.03，范围 0.005..=0.25）
    #[arg(long, default_value_t = 0.03)]
    hlod_asset_error: f32,

    /// HLOD 单资产预减面面数安全阀倍率（默认 2.0，范围 0.5..=4.0；16GB 内存保护下可能自动降档）
    #[arg(long, default_value_t = 2.0)]
    hlod_asset_cap_scale: f32,
}

fn parse_csv_f32<const N: usize>(raw: &str, name: &str) -> Result<[f32; N], Box<dyn std::error::Error>> {
    let parts: Vec<f32> = raw
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("解析 --{name} 失败 ('{raw}'): {e}"))?;
    if parts.len() != N {
        return Err(format!("--{name} 需要 {N} 个逗号分隔数值，实际收到 {}: '{raw}'", parts.len()).into());
    }
    let mut out = [0.0f32; N];
    out.copy_from_slice(&parts);
    Ok(out)
}

fn parse_csv_u32<const N: usize>(raw: &str, name: &str) -> Result<[u32; N], Box<dyn std::error::Error>> {
    let parts: Vec<u32> = raw
        .split(',')
        .map(|s| s.trim().parse::<u32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("解析 --{name} 失败 ('{raw}'): {e}"))?;
    if parts.len() != N {
        return Err(format!("--{name} 需要 {N} 个逗号分隔正整数，实际收到 {}: '{raw}'", parts.len()).into());
    }
    let mut out = [0u32; N];
    out.copy_from_slice(&parts);
    Ok(out)
}

fn compile_regex_list(patterns: &[String], flag_name: &str) -> Result<Vec<Regex>, Box<dyn std::error::Error>> {
    patterns
        .iter()
        .map(|p| Regex::new(p).map_err(|e| format!("--{flag_name} 正则 '{p}' 无效: {e}").into()))
        .collect()
}

use bevy_tasks::{AsyncComputeTaskPool, TaskPool};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    // 初始化多线程任务池（供 METIS 与 Meshlet 简化算法并行加速）
    AsyncComputeTaskPool::get_or_init(TaskPool::default);

    let hlod_config = HlodBakeConfig {
        enabled: args.hlod_auto || args.hlod_only,
        hlod_only: args.hlod_only,
        cell_size: args.hlod_cell_size.max(8.0),
        switch_distance: args.hlod_switch_dist.max(8.0),
        target_tris: args.hlod_target_tris.max(200),
        tiers: args
            .hlod_tiers
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        groups_json: args.hlod_groups_json.clone(),
        mode: HlodSimplifyMode::from_cli_str(&args.hlod_mode),
        voxel_size: args.hlod_voxel_size.clamp(0.07, 1.0),
        atlas_size: args.hlod_atlas_size,
        asset_error: args.hlod_asset_error.clamp(0.005, 0.25),
        asset_cap_scale: args.hlod_asset_cap_scale.clamp(0.5, 4.0),
        sun_dir_to_light: None,
    };

    if args.hlod_only
        && args
            .input
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.eq_ignore_ascii_case("json"))
            .unwrap_or(false)
    {
        if !args.input.exists() {
            return Err(format!("输入清单文件不存在: {}", args.input.display()).into());
        }
        let out_dir = args
            .output
            .clone()
            .unwrap_or_else(|| args.input.parent().unwrap_or_else(|| Path::new(".")).to_path_buf());
        return hlod_baker::bake_hlod_from_manifest(&args.input, &out_dir, &hlod_config);
    }

    if args.rebuild_mesh3d_lods
        && args
            .input
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.eq_ignore_ascii_case("json"))
            .unwrap_or(false)
    {
        if !args.input.exists() {
            return Err(format!("输入清单文件不存在: {}", args.input.display()).into());
        }
        let out_dir = args
            .output
            .clone()
            .unwrap_or_else(|| args.input.parent().unwrap_or_else(|| Path::new(".")).to_path_buf());
        return scene::rebuild_mesh3d_lods_from_manifest(&args.input, &out_dir);
    }

    let scene_mode = args.scene || args.vlm_only || args.hlod_only;

    let ao_config = AoBakeConfig {
        enabled: !args.no_ao && !args.vlm_only && !args.hlod_only,
        samples: args.ao_samples,
        radius: args.ao_radius,
        power: args.ao_power,
        bias: args.ao_bias,
    };

    let vlm_config = VlmBakeConfig {
        enabled: (!args.no_vlm && !args.hlod_only) || args.vlm_only,
        texel_size: args.vlm_texel_size,
        levels: args.vlm_levels,
        samples: args.vlm_samples,
        bounces: args.vlm_bounces,
        sun_angle_deg: args.vlm_sun_angle_deg,
        sun_shadow_rays: args.vlm_shadow_rays,
        gi_scale: args.vlm_gi_scale,
        sky_scale: args.vlm_sky_scale,
        max_tiles: args.vlm_max_tiles,
        shadow_texel_size: args.vlm_shadow_texel_size,
        shadow_levels: args.vlm_shadow_levels,
        shadow_max_tiles: args.vlm_shadow_max_tiles,
        local_light_clearance: args.vlm_light_clearance,
        local_light_radius: args.vlm_light_radius,
        use_gpu: !args.vlm_cpu,
        gpu_duty_cycle: if args.vlm_gpu_duty.is_finite() {
            args.vlm_gpu_duty.clamp(0.30, 1.0)
        } else {
            0.88
        },
        alpha_mask_shadows: !args.no_vlm_alpha_mask_shadows,
        alpha_mask_max_size: args.vlm_alpha_mask_size.clamp(64, 1024),
        shadow_sparse_edges: !args.no_vlm_sparse_shadow,
        directional_gradient: !args.no_vlm_directional,
        translucent_transmission: !args.no_vlm_translucent,
        ..Default::default()
    };

    let crop_aabb = match args.crop_aabb.as_deref() {
        Some(s) => {
            let v = parse_csv_f32::<6>(s, "crop-aabb")?;
            Some((
                [v[0].min(v[3]), v[1].min(v[4]), v[2].min(v[5])],
                [v[0].max(v[3]), v[1].max(v[4]), v[2].max(v[5])],
            ))
        }
        None => None,
    };
    let filter_node_regexes = compile_regex_list(&args.filter_nodes, "filter-node")?;
    let skip_node_regexes = compile_regex_list(&args.skip_nodes, "skip-node")?;
    let skip_mesh_regexes = compile_regex_list(&args.skip_meshes, "skip-mesh")?;
    let presimplify_rules: Vec<(Regex, f32)> = args
        .presimplify_rules
        .iter()
        .map(|raw| -> Result<(Regex, f32), Box<dyn std::error::Error>> {
            let (pat, ratio_str) = raw
                .rsplit_once('=')
                .ok_or_else(|| format!("--presimplify-rule 格式应为 REGEX=RATIO，实际为 '{raw}'"))?;
            let re = Regex::new(pat.trim())
                .map_err(|e| format!("--presimplify-rule 正则 '{pat}' 无效: {e}"))?;
            let ratio: f32 = ratio_str
                .trim()
                .parse()
                .map_err(|e| format!("--presimplify-rule 比例 '{ratio_str}' 无效: {e}"))?;
            Ok((re, ratio.clamp(0.01, 1.0)))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let proxy_boost_rules: Vec<(Regex, usize)> = args
        .proxy_boost_rules
        .iter()
        .map(|raw| -> Result<(Regex, usize), Box<dyn std::error::Error>> {
            let (pat, tris_str) = raw.rsplit_once('=').ok_or_else(|| {
                format!("--proxy-boost-rule 格式应为 REGEX=MAX_TRIS，实际为 '{raw}'")
            })?;
            let re = Regex::new(pat.trim())
                .map_err(|e| format!("--proxy-boost-rule 正则 '{pat}' 无效: {e}"))?;
            let max_tris: usize = tris_str
                .trim()
                .parse()
                .map_err(|e| format!("--proxy-boost-rule 三角数 '{tris_str}' 无效: {e}"))?;
            if max_tris == 0 {
                return Err(format!("--proxy-boost-rule 三角数必须 > 0，实际为 '{raw}'").into());
            }
            Ok((re, max_tris))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let detail_boost_rules: Vec<(Regex, usize, f32)> = args
        .detail_boost_rules
        .iter()
        .map(|raw| -> Result<(Regex, usize, f32), Box<dyn std::error::Error>> {
            let (pat, spec) = raw.rsplit_once('=').ok_or_else(|| {
                format!("--detail-boost-rule 格式应为 REGEX=MAX_TRIS[:ERR_MM]，实际为 '{raw}'")
            })?;
            let re = Regex::new(pat.trim())
                .map_err(|e| format!("--detail-boost-rule 正则 '{pat}' 无效: {e}"))?;
            let (tris_str, err_str) = match spec.split_once(':') {
                Some((t, e)) => (t, Some(e)),
                None => (spec, None),
            };
            let max_tris: usize = tris_str
                .trim()
                .parse()
                .map_err(|e| format!("--detail-boost-rule 三角数 '{tris_str}' 无效: {e}"))?;
            let err_mm: f32 = match err_str {
                Some(s) => s
                    .trim()
                    .parse()
                    .map_err(|e| format!("--detail-boost-rule 误差(mm) '{s}' 无效: {e}"))?,
                None => 3.0,
            };
            Ok((re, max_tris.max(1000), (err_mm * 0.001).clamp(0.0005, 0.05)))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let proxy_boost_rules: Vec<(Regex, usize)> = args
        .proxy_boost_rules
        .iter()
        .map(|raw| -> Result<(Regex, usize), Box<dyn std::error::Error>> {
            let (pat, tris_str) = raw.rsplit_once('=').ok_or_else(|| {
                format!("--proxy-boost-rule 格式应为 REGEX=MAX_TRIS，实际为 '{raw}'")
            })?;
            let re = Regex::new(pat.trim())
                .map_err(|e| format!("--proxy-boost-rule 正则 '{pat}' 无效: {e}"))?;
            let max_tris: usize = tris_str
                .trim()
                .parse()
                .map_err(|e| format!("--proxy-boost-rule 三角数 '{tris_str}' 无效: {e}"))?;
            if max_tris == 0 {
                return Err(format!("--proxy-boost-rule 三角数必须 > 0，实际为 '{raw}'").into());
            }
            Ok((re, max_tris))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let probe_res = match args.probe_res.as_deref() {
        Some(s) => parse_csv_u32::<3>(s, "probe-res")?,
        None => [24, 8, 24],
    };
    let probe_height_band = match args.probe_height_band.as_deref() {
        Some(s) => Some(parse_csv_f32::<2>(s, "probe-height-band")?),
        None => None,
    };
    let probe_config = ProbeBakeConfig {
        enabled: vlm_config.enabled && !args.no_probes,
        resolution: [probe_res[0].max(1), probe_res[1].max(1), probe_res[2].max(1)],
        spp: args.probe_spp.max(8),
        height_band: probe_height_band,
        ..Default::default()
    };

    let sun_dir = match args.sun_dir.as_deref() {
        Some(s) => Some(parse_csv_f32::<3>(s, "sun-dir")?),
        None => None,
    };
    let sun_color = match args.sun_color.as_deref() {
        Some(s) => Some(parse_csv_f32::<3>(s, "sun-color")?),
        None => None,
    };
    let foliage_lod_dists = args.foliage_lod_dists.as_deref().map(|s| {
        s.split(',')
            .filter_map(|p| p.trim().parse::<f32>().ok())
            .filter(|v| *v > 0.0)
            .collect::<Vec<_>>()
    }).filter(|v| !v.is_empty());

    println!("=======================================================");
    println!("           Bevy Meshlet 离线预处理工具: makemeshlet     ");
    println!("=======================================================");
    println!("输入文件: {}", args.input.display());
    println!("量化因子: {} (精度: 1/2^{} cm)", args.quantization, args.quantization);
    if args.vlm_only {
        println!("模式: 仅烘焙 Virtual Lightmap (--vlm-only，跳过 Meshlet/LOD/AO/贴图导出)");
    } else if hlod_config.hlod_only {
        println!("模式: 仅烘焙 HLOD (--hlod-only，跳过 Meshlet/VLM/AO/贴图导出)");
    }
    if hlod_config.enabled {
        println!(
            "区块合并 HLOD: ON (mode={}, voxel={:.2}m, atlas={}px, cell={:.0}m, switch={:.0}m, target_tris={}, tiers={:?})",
            hlod_config.mode.as_str(),
            hlod_config.voxel_size,
            hlod_config.atlas_size,
            hlod_config.cell_size,
            hlod_config.switch_distance,
            hlod_config.target_tris,
            hlod_config.tiers
        );
    }
    if let Some((cmin, cmax)) = crop_aabb {
        println!(
            "空间裁剪 --crop-aabb: [{:.1}, {:.1}, {:.1}] .. [{:.1}, {:.1}, {:.1}]",
            cmin[0], cmin[1], cmin[2], cmax[0], cmax[1], cmax[2]
        );
    }
    if args.resume {
        println!("断点续传 --resume: ON (跳过已存在非空导出资产)");
    }
    if ao_config.is_active() {
        println!(
            "静态顶点 AO: ON (samples={}, radius={:.2}m, power={:.2}, bias={:.4}m)",
            ao_config.samples,
            ao_config.radius,
            ao_config.power,
            ao_config.effective_bias()
        );
    } else {
        println!("静态顶点 AO: OFF");
    }
    if args.max_prim_tris > 0 || args.proxy_max_tris > 0 {
        println!(
            "Meshlet 精度预算: detail max_prim_tris={}, proxy_max_tris={}",
            args.max_prim_tris, args.proxy_max_tris
        );
    }
    if scene_mode {
        if vlm_config.enabled {
            println!(
                "静态 Virtual Lightmap: ON (backend={}, GI={:.3}m/L{}/max={}, Shadow={:.3}m/L{}/max={}, samples={}, bounces={}, sun_angle={:.2}°/{}rays, sky_scale={:.2}, zone_size={:.1}m, vlm_max_tris={})",
                if vlm_config.use_gpu {
                    "GPU 优先 (自动回退 CPU)"
                } else {
                    "CPU (--vlm-cpu)"
                },
                vlm_config.texel_size,
                vlm_config.levels,
                vlm_config.max_tiles,
                vlm_config.shadow_texel_size,
                vlm_config.shadow_levels,
                vlm_config.shadow_max_tiles,
                vlm_config.samples,
                vlm_config.bounces,
                vlm_config.sun_angle_deg,
                vlm_config.sun_shadow_rays,
                vlm_config.sky_scale,
                args.zone_size,
                args.vlm_max_tris,
            );
            if probe_config.enabled {
                println!(
                    "一体化 3D Irradiance 探针: ON (res={:?}, spp={}, height_band={:?})",
                    probe_config.resolution, probe_config.spp, probe_config.height_band
                );
            } else {
                println!("一体化 3D Irradiance 探针: OFF (--no-probes)");
            }
        } else {
            println!("静态 Virtual Lightmap: OFF (--no-vlm)");
        }
    }

    if !args.input.exists() {
        return Err(format!("输入文件不存在: {}", args.input.display()).into());
    }

    let input_dir = args.input.parent().unwrap_or_else(|| Path::new("."));
    let is_json_input = args
        .input
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    let input_stem = if is_json_input {
        args.input
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_suffix(".meshlet_scene.json"))
            .or_else(|| args.input.file_stem().and_then(|s| s.to_str()))
            .unwrap_or("output")
    } else {
        args.input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output")
    };

    let zone_filters: Vec<String> = args
        .zone_filter
        .as_deref()
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let out_dir = args.output.clone().unwrap_or_else(|| input_dir.to_path_buf());
    let eff_proxy_max_tris = if is_json_input && args.rebuild_proxies && args.proxy_max_tris == 0 {
        6000
    } else {
        args.proxy_max_tris
    };
    let options = SceneExportOptions {
        input: &args.input,
        out_dir: &out_dir,
        input_stem,
        quantization: args.quantization,
        merge_by_material: !args.no_merge,
        dynamic_prefixes: &args.dynamic_prefixes,
        export_textures: args.export_textures,
        max_texture_size: args.max_texture_size,
        max_normal_size: args.max_normal_size.unwrap_or(args.max_texture_size),
        max_orm_size: args.max_orm_size.unwrap_or(args.max_texture_size),
        pack_orm: !args.no_pack_orm,
        grid_size: args.grid_size,
        max_batch_tris: args.max_batch_tris,
        auto_instance_min: args.auto_instance_min,
        ao: ao_config,
        ao_max_tris: args.ao_max_tris,
        vlm: vlm_config,
        probes: probe_config,
        lod_keep_blend: args.lod_keep_blend,
        vlm_only: args.vlm_only,
        foliage_meshlet: args.foliage_meshlet,
        crop_aabb,
        filter_node_regexes: &filter_node_regexes,
        skip_node_regexes: &skip_node_regexes,
        skip_mesh_regexes: &skip_mesh_regexes,
        presimplify_ratio: args.presimplify_ratio.map(|r| r.clamp(0.01, 1.0)),
        presimplify_rules: &presimplify_rules,
        detail_boost_rules: &detail_boost_rules,
        max_prim_tris: args.max_prim_tris,
        proxy_max_tris: eff_proxy_max_tris,
        rebuild_proxies: args.rebuild_proxies,
        proxy_boost_rules: &proxy_boost_rules,
        proxy_boost_only: args.proxy_boost_only,
        zone_filter: &zone_filters,
        resume: args.resume,
        zone_size: args.zone_size.max(0.0),
        zone_overlap: args.zone_overlap.max(0.0),
        vlm_max_tris: args.vlm_max_tris,
        hdri_override: args.hdri.as_deref(),
        hdri_strength: args.hdri_strength,
        hdri_yaw: args.hdri_yaw,
        sun_dir,
        sun_color,
        sun_illuminance: args.sun_illuminance,
        foliage_lod_dists: foliage_lod_dists.as_deref(),
        hlod: hlod_config,
    };

    if is_json_input {
        if args.vlm_only {
            return scene::bake_vlm_from_manifest(&args.input, &options);
        }
        if args.rebuild_proxies {
            return scene::rebuild_proxies_from_manifest(&args.input, &options);
        }
        if args.rebuild_mesh3d_lods {
            return scene::rebuild_mesh3d_lods_from_manifest(&args.input, &out_dir);
        }
        return Err(
            "输入 .json 清单文件仅支持配合 --hlod-only、--rebuild-proxies、--rebuild-mesh3d-lods 或 --vlm-only 使用"
                .into(),
        );
    }

    // 1. 流式解析 glTF JSON（严禁整包 gltf::import，按需切片解压 .bin / EXT_meshopt_compression）
    println!("\n[1/4] 正在流式解析 GLTF JSON 结构...");
    let start_load = Instant::now();
    let streaming_gltf = StreamingGltf::open(&args.input)?;
    println!("      JSON 解析完成，耗时 {:.2}ms", start_load.elapsed().as_secs_f64() * 1000.0);

    if scene_mode {
        return scene::run_scene_export(&streaming_gltf, &options);
    }

    // 计算总网格与图元数量
    let document = &streaming_gltf.document;
    let total_meshes = document.meshes().count();
    let mut total_primitives = 0;
    for mesh in document.meshes() {
        total_primitives += mesh.primitives().count();
    }
    println!("      场景包含 {} 个 Mesh, 共 {} 个 Primitive", total_meshes, total_primitives);
    if total_primitives > 10 {
        eprintln!(
            "\n[警告] 当前处于单模型转换模式（未传 --scene），场景却包含 {} 个图元！\n      若要烘焙完整场景（如 Zorah/Sponza），请加上 --scene（或使用 run_zorah_test.ps1），否则只会逐一导出裸 .meshlet_mesh 而不会生成 .meshlet_scene.json / 贴图 / VLM。",
            total_primitives
        );
    }

    let mut processed_count = 0;
    let mut mesh_cache = MeshViewCache::default();

    // 2. 遍历网格并预处理各个 Primitive
    for mesh in document.meshes() {
        mesh_cache.clear();
        let mesh_name = mesh.name().unwrap_or("mesh");
        for (prim_idx, primitive) in mesh.primitives().enumerate() {
            println!("\n-------------------------------------------------------");
            println!(
                "正在处理 Primitive [{}/{}]: {} (索引 #{})",
                processed_count + 1,
                total_primitives,
                mesh_name,
                prim_idx
            );

            // 检查拓扑模式
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                eprintln!(
                    "  [跳过] 图元拓扑不是 Triangles ({:?})，请在建模软件中三角化！",
                    primitive.mode()
                );
                continue;
            }

            let raw = match streaming_gltf.read_primitive_geometry(&primitive, &mut mesh_cache) {
                Ok(Some(geom)) => geom,
                Ok(None) => {
                    eprintln!("  [跳过] 图元缺少 POSITION 坐标！");
                    continue;
                }
                Err(err) => {
                    eprintln!("  [跳过] 流式解码图元失败: {err}");
                    continue;
                }
            };

            let positions = raw.positions;
            let vert_count = positions.len();

            // 计算包围盒尺寸
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for p in &positions {
                for i in 0..3 {
                    min[i] = min[i].min(p[i]);
                    max[i] = max[i].max(p[i]);
                }
            }
            let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
            println!("  顶点数: {}", vert_count);
            println!(
                "  包围盒尺寸: [{:.2}, {:.2}, {:.2}] (Min: [{:.2}, {:.2}, {:.2}], Max: [{:.2}, {:.2}, {:.2}])",
                size[0], size[1], size[2], min[0], min[1], min[2], max[0], max[1], max[2]
            );

            let normals = raw.normals;
            let uvs = raw.uvs;
            let indices = raw.indices;

            let tri_count = indices.len() / 3;
            println!("  三角形数: {}", tri_count);
            if indices.len() < 3 {
                eprintln!("  [跳过] 图元缺少有效三角形索引！");
                continue;
            }

            // 构造符合 Bevy 规范的纯净 Mesh (严格白名单：Position, Normal, UV_0；必须先写入索引再算平滑法线)
            let bevy_mesh = build_single_bevy_mesh(positions, normals, uvs, indices);

            let vertex_ao = if ao_config.is_active() {
                let t_ao = Instant::now();
                let pos_slice = bevy_mesh
                    .attribute(Mesh::ATTRIBUTE_POSITION)
                    .and_then(|a| a.as_float3())
                    .unwrap_or(&[]);
                let norm_slice = bevy_mesh
                    .attribute(Mesh::ATTRIBUTE_NORMAL)
                    .and_then(|a| a.as_float3())
                    .unwrap_or(&[]);
                let idx_slice: &[u32] = match bevy_mesh.indices() {
                    Some(Indices::U32(v)) => v.as_slice(),
                    _ => &[],
                };
                let bvh = AoBvh::from_indexed_mesh(pos_slice, idx_slice);
                let ao = bake_vertex_ao(&bvh, pos_slice, norm_slice, ao_config);
                println!(
                    "  [AO] 静态顶点 AO 烘焙完成 ({} 顶点, {:.2}s)",
                    ao.len(),
                    t_ao.elapsed().as_secs_f64()
                );
                Some(ao)
            } else {
                None
            };

            // 3. 执行核心 Meshlet 预处理算法
            println!("\n[2/4] 正在执行 Meshlet 簇划分与分层 LOD 构建...");
            println!("      (METIS 图分割 + 边界锁定边折叠简化 + BVH8 树构建)");
            let start_meshlet = Instant::now();
            let meshlet_mesh = match MeshletMesh::from_mesh_with_options(
                &bevy_mesh,
                args.quantization,
                vertex_ao.as_deref(),
                MeshletMeshBuildOptions {
                    foliage_mode: args.foliage_meshlet,
                },
            ) {
                Ok(meshlet) => meshlet,
                Err(err) => {
                    eprintln!("  [错误] 预处理失败: {:?}", err);
                    continue;
                }
            };
            let meshlet_duration = start_meshlet.elapsed();
            println!(
                "      Meshlet 构建完成！耗时: {:.2}s",
                meshlet_duration.as_secs_f64()
            );

            // 4. 序列化为 Bevy 原生 .meshlet_mesh 资产文件
            println!("\n[3/4] 正在序列化与位流打包 (LZ4 压缩)...");
            let saver = MeshletMeshSaver;
            let mut memory_writer = MemoryWriter(Vec::new());
            let saved_asset = SavedAsset::from_asset(&meshlet_mesh);

            bevy_tasks::block_on(saver.save(
                &mut memory_writer,
                saved_asset,
                &(),
                AssetPath::default(),
            ))?;

            // 确定目标输出路径（多图元未指定 .meshlet_mesh 后缀时强制作为目录并自动建目录，防止把所有图元反复覆盖写进同一个无后缀文件）
            let safe_mesh_name = scene::sanitize_filename(mesh_name);
            let out_file_path = if let Some(ref out) = args.output {
                let explicit_meshlet_file =
                    out.extension().and_then(|e| e.to_str()) == Some("meshlet_mesh");
                if out.is_dir() || (total_primitives > 1 && !explicit_meshlet_file) {
                    if out.is_file() {
                        return Err(format!(
                            "输出路径 '{}' 已是普通文件而非目录（多图元导出需要目录或以 .meshlet_mesh 结尾的文件路径）；请先删除该文件或传入 --scene",
                            out.display()
                        )
                        .into());
                    }
                    std::fs::create_dir_all(out)?;
                    if total_primitives > 1 {
                        out.join(format!("{}_{}_{}.meshlet_mesh", input_stem, safe_mesh_name, prim_idx))
                    } else {
                        out.join(format!("{}.meshlet_mesh", input_stem))
                    }
                } else {
                    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                        std::fs::create_dir_all(parent)?;
                    }
                    out.clone()
                }
            } else if total_primitives > 1 {
                input_dir.join(format!("{}_{}_{}.meshlet_mesh", input_stem, safe_mesh_name, prim_idx))
            } else {
                input_dir.join(format!("{}.meshlet_mesh", input_stem))
            };

            // 写入磁盘
            std::fs::write(&out_file_path, &memory_writer.0)?;
            let file_kb = memory_writer.0.len() as f64 / 1024.0;

            println!("\n[4/4] 导出成功！");
            println!("      输出文件: {}", out_file_path.display());
            println!("      文件大小: {:.2} KB ({} 字节)", file_kb, memory_writer.0.len());

            processed_count += 1;
        }
    }

    println!("\n=======================================================");
    println!("处理完成！共成功导出 {} 个 .meshlet_mesh 文件。", processed_count);
    println!("可在 Bevy 中直接使用:");
    println!(r#"  let handle = asset_server.load("path/to/{}.meshlet_mesh");"#, input_stem);
    println!("=======================================================");

    Ok(())
}

fn build_single_bevy_mesh(
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
) -> Mesh {
    let mut bevy_mesh =
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    bevy_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    bevy_mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    bevy_mesh.insert_indices(Indices::U32(indices));

    if let Some(normals) = normals {
        bevy_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    } else {
        println!("  [提示] 自动计算平滑法线 (compute_smooth_normals)...");
        bevy_mesh.compute_smooth_normals();
    }
    bevy_mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_mesh_computes_smooth_normals_when_missing() {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let indices = vec![0, 1, 2];

        let mesh = build_single_bevy_mesh(positions, None, uvs, indices);
        let normals = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .and_then(|a| a.as_float3())
            .expect("smooth normals should be populated");
        assert_eq!(normals.len(), 3);
        for n in normals {
            assert!((n[2] - 1.0).abs() < 1e-4, "expected +Z normal, got {n:?}");
        }
    }
}
