mod ao_baker;
mod lod_mesh;
mod scene;
mod texture_export;
mod vlm_baker;
mod vlm_gpu;

use std::path::{Path, PathBuf};
use std::time::Instant;

use ao_baker::{bake_vertex_ao, AoBakeConfig, AoBvh};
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

    /// 启用植被/离散叶片 Meshlet 构建模式（空间邻近聚类 + sloppy 远景兜底简化；场景模式下也可由节点 extras bevy_foliage=true 逐物体触发）
    #[arg(long, default_value_t = false)]
    foliage_meshlet: bool,
}

use bevy_tasks::{AsyncComputeTaskPool, TaskPool};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    // 初始化多线程任务池（供 METIS 与 Meshlet 简化算法并行加速）
    AsyncComputeTaskPool::get_or_init(TaskPool::default);

    let scene_mode = args.scene || args.vlm_only;

    let ao_config = AoBakeConfig {
        enabled: !args.no_ao && !args.vlm_only,
        samples: args.ao_samples,
        radius: args.ao_radius,
        power: args.ao_power,
        bias: args.ao_bias,
    };

    let vlm_config = VlmBakeConfig {
        enabled: (!args.no_vlm) || args.vlm_only,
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
        alpha_mask_shadows: !args.no_vlm_alpha_mask_shadows,
        alpha_mask_max_size: args.vlm_alpha_mask_size.clamp(64, 1024),
        ..Default::default()
    };

    println!("=======================================================");
    println!("           Bevy Meshlet 离线预处理工具: makemeshlet     ");
    println!("=======================================================");
    println!("输入文件: {}", args.input.display());
    println!("量化因子: {} (精度: 1/2^{} cm)", args.quantization, args.quantization);
    if args.vlm_only {
        println!("模式: 仅烘焙 Virtual Lightmap (--vlm-only，跳过 Meshlet/LOD/AO/贴图导出)");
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
    if scene_mode {
        if vlm_config.enabled {
            println!(
                "静态 Virtual Lightmap: ON (backend={}, GI={:.3}m/L{}/max={}, Shadow={:.3}m/L{}/max={}, samples={}, bounces={}, sun_angle={:.2}°/{}rays, sky_scale={:.2})",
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
                vlm_config.sky_scale
            );
        } else {
            println!("静态 Virtual Lightmap: OFF (--no-vlm)");
        }
    }

    if !args.input.exists() {
        return Err(format!("输入文件不存在: {}", args.input.display()).into());
    }

    // 1. 加载 glTF 文档与缓冲区
    println!("\n[1/4] 正在解析 GLTF 文件...");
    let start_load = Instant::now();
    let (document, buffers, images) = gltf::import(&args.input)?;
    println!("      解析完成，耗时 {:.2}ms", start_load.elapsed().as_secs_f64() * 1000.0);

    let input_dir = args.input.parent().unwrap_or_else(|| Path::new("."));
    let input_stem = args
        .input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    if scene_mode {
        let out_dir = args.output.clone().unwrap_or_else(|| input_dir.to_path_buf());
        let options = SceneExportOptions {
            input: &args.input,
            out_dir: &out_dir,
            input_stem,
            quantization: args.quantization,
            merge_by_material: !args.no_merge,
            dynamic_prefixes: &args.dynamic_prefixes,
            export_textures: args.export_textures,
            max_texture_size: args.max_texture_size,
            pack_orm: !args.no_pack_orm,
            grid_size: args.grid_size,
            max_batch_tris: args.max_batch_tris,
            auto_instance_min: args.auto_instance_min,
            ao: ao_config,
            vlm: vlm_config,
            lod_keep_blend: args.lod_keep_blend,
            vlm_only: args.vlm_only,
            foliage_meshlet: args.foliage_meshlet,
        };
        return scene::run_scene_export(&document, &buffers, &images, &options);
    }

    // 计算总网格与图元数量
    let total_meshes = document.meshes().count();
    let mut total_primitives = 0;
    for mesh in document.meshes() {
        total_primitives += mesh.primitives().count();
    }
    println!("      场景包含 {} 个 Mesh, 共 {} 个 Primitive", total_meshes, total_primitives);

    let mut processed_count = 0;

    // 2. 遍历网格并预处理各个 Primitive
    for mesh in document.meshes() {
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

            let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));

            // 读取顶点坐标
            let positions: Vec<[f32; 3]> = match reader.read_positions() {
                Some(iter) => iter.collect(),
                None => {
                    eprintln!("  [跳过] 图元缺少 POSITION 坐标！");
                    continue;
                }
            };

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

            // 读取法线
            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|iter| iter.collect());

            // 读取 UV0（纹理贴图坐标）
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|iter| iter.into_f32().collect())
                .unwrap_or_else(|| {
                    println!("  [警告] 图元未找到 TEXCOORD_0，自动填充默认 UV [0.0, 0.0]...");
                    vec![[0.0, 0.0]; vert_count]
                });

            // 读取三角形索引
            let indices: Vec<u32> = reader
                .read_indices()
                .map(|iter| iter.into_u32().collect())
                .unwrap_or_else(|| {
                    println!("  [警告] 图元未找到索引缓冲，自动生成顺序索引...");
                    (0..vert_count as u32).collect()
                });

            let tri_count = indices.len() / 3;
            println!("  三角形数: {}", tri_count);

            // 构造符合 Bevy 规范的纯净 Mesh (严格白名单：Position, Normal, UV_0)
            let mut bevy_mesh =
                Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
            bevy_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);

            if let Some(normals) = normals {
                bevy_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
            } else {
                println!("  [提示] 自动计算平滑法线 (compute_smooth_normals)...");
                bevy_mesh.compute_smooth_normals();
            }

            bevy_mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
            bevy_mesh.insert_indices(Indices::U32(indices));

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

            // 确定目标输出路径
            let out_file_path = if let Some(ref out) = args.output {
                if out.is_dir() {
                    if total_primitives > 1 {
                        out.join(format!("{}_{}_{}.meshlet_mesh", input_stem, mesh_name, prim_idx))
                    } else {
                        out.join(format!("{}.meshlet_mesh", input_stem))
                    }
                } else {
                    out.clone()
                }
            } else if total_primitives > 1 {
                input_dir.join(format!("{}_{}_{}.meshlet_mesh", input_stem, mesh_name, prim_idx))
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
