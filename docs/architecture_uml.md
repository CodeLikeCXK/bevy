# ActionRenderer / MakeMeshlet / BevyTagger 架构与 UML 类图手册

> 快照日期：`2026-12-17` | 覆盖范围：`tools/blender_bevy_tagger.py`、`tools/run_zorah_test.ps1`、`tools/makemeshlet`、`examples/action_renderer` 以及 `crates/bevy_pbr` / `crates/bevy_image` 定制扩展（含近期落地的 `update_hlod_clusters` 室内遮挡子块跳过、`Mesh3d` `LOD2 -> LOD1` 走近升回、`Stage 2` 死区优先限帧淘汰、离散叶片面积补偿与 `GrassEdge` 降面、`HLOD` 米制 `max_sloppy_err_m` 回落）。

---

## 0. 模块规模与源码索引

| 层级 | 文件 | 行数 | 核心职责 |
|---|---|---:|---|
| 美术制作 | [blender_bevy_tagger.py](file:///C:/bevy/tools/blender_bevy_tagger.py) | 3,195 | Blender `View3D > Sidebar` 面板、审计/清洗算子、`bevy_*` `extras` 写入与 GLB 导出 |
| 脚本调度 | [run_zorah_test.ps1](file:///C:/bevy/tools/run_zorah_test.ps1) | 576 | Zorah 预设烘焙（`-MeshesOnly` / `-VlmOnly` / `-RebuildMesh3dLods` / `-HlodOnly`）、日志落盘与渲染器启动 |
| 离线入口 | [main.rs (makemeshlet)](file:///C:/bevy/tools/makemeshlet/src/main.rs) | 1,100 | CLI 参数解析、`--scene` / `--vlm-only` / `--hlod-only` / `--rebuild-proxies` / `--rebuild-mesh3d-lods` 分发与单模型转换 |
| 离线 GUI | [makemeshlet_gui.rs](file:///C:/bevy/tools/makemeshlet/src/bin/makemeshlet_gui.rs) | 3,104 | `eframe` 可视化面板、`GuiConfig` 持久化、异步子进程命令拼接与日志流监控 |
| 场景导出 | [scene.rs](file:///C:/bevy/tools/makemeshlet/src/scene.rs) | 7,272 | 流式场景遍历、静态批合并、并行预简化、`Mesh3d` LOD 重建、清单序列化 |
| HLOD 烘焙 | [hlod_baker.rs](file:///C:/bevy/tools/makemeshlet/src/hlod_baker.rs) | 6,032 | 16m 自动网格 / 手动规则聚类、`Simplify+Tex` / `SurfaceNets Remesh`、`max_sloppy_err_m` 回落、图集烘焙 |
| VLM 烘焙 | [vlm_baker.rs](file:///C:/bevy/tools/makemeshlet/src/vlm_baker.rs) | 5,828 | 表面空间哈希 VLM（6cm GI + 4cm 太阳阴影 + 方向梯度）、QBVH 光线追踪、多 Zone 分区导出 |
| VLM GPU | [vlm_gpu.rs](file:///C:/bevy/tools/makemeshlet/src/vlm_gpu.rs) | 1,912 | 无头 `wgpu` Compute Shader 路径追踪与 `GpuPacer` DWM 占空比限速（失败回退 CPU） |
| 贴图与压缩 | [texture_export.rs](file:///C:/bevy/tools/makemeshlet/src/texture_export.rs) / [ktx2_writer.rs](file:///C:/bevy/tools/makemeshlet/src/ktx2_writer.rs) | 1,563 / 549 | KTX2 Mip 裁顶直通、ORM 打包、BC1/BC5 2D 编码与 RGB9E5 3D Irradiance KTX2 写出 |
| glTF 流式读取 | [gltf_stream.rs](file:///C:/bevy/tools/makemeshlet/src/gltf_stream.rs) | 888 | `EXT_meshopt_compression` 流式解压、`EXT_mesh_gpu_instancing` 展开、`MeshViewCache` |
| 离散 LOD / AO / 探针 | [lod_mesh.rs](file:///C:/bevy/tools/makemeshlet/src/lod_mesh.rs) / [ao_baker.rs](file:///C:/bevy/tools/makemeshlet/src/ao_baker.rs) / [probe_baker.rs](file:///C:/bevy/tools/makemeshlet/src/probe_baker.rs) | 858 / 593 / 559 | `BM3DLOD1` 生成与叶片面积补偿、逐顶点 AO BVH、3D Irradiance Volume 探针烘焙 |
| 运行时流送 | [streaming.rs](file:///C:/bevy/examples/action_renderer/src/streaming.rs) | 5,214 | 分层流送、HLOD 四态切换、室内外 Room/Portal 遮挡、Base/Detail 双预算与 Mesh3d 升/降级及死区淘汰 |
| 运行时加载 | [scene_loader.rs](file:///C:/bevy/examples/action_renderer/src/scene_loader.rs) / [lod_loader.rs](file:///C:/bevy/examples/action_renderer/src/lod_loader.rs) | 2,222 / 309 | 清单反序列化、`ChunkMaterialPool`（Full/AlbedoOnly/ColorOnly）、Mip 异步生成、`.mesh3d_lod` 解码 |
| 运行时光照环境 | [vlm.rs](file:///C:/bevy/examples/action_renderer/src/vlm.rs) / [irradiance.rs](file:///C:/bevy/examples/action_renderer/src/irradiance.rs) / [skybox.rs](file:///C:/bevy/examples/action_renderer/src/skybox.rs) | 2,260 / 291 / 652 | `BVVLM001` 解析与 2x2 滑窗分区切换、3D 探针体、HDRI 6 面 Skybox/IBL 展开 |
| 运行时入口与 HUD | [main.rs (action_renderer)](file:///C:/bevy/examples/action_renderer/src/main.rs) / [scalability.rs](file:///C:/bevy/examples/action_renderer/src/scalability.rs) / [hud.rs](file:///C:/bevy/examples/action_renderer/src/hud.rs) / [character_stub.rs](file:///C:/bevy/examples/action_renderer/src/character_stub.rs) | 1,742 / 1,019 / 1,231 / 77 | CLI 与渲染分辨率缩放、`ScalabilityGovernor`、双流送进度条 + `[Diag]` HUD、动作主角桩 |
| 引擎扩展 | [virtual_lightmap.rs](file:///C:/bevy/crates/bevy_pbr/src/light_probe/virtual_lightmap.rs) / [meshlet/](file:///C:/bevy/crates/bevy_pbr/src/meshlet/asset.rs) / [pbr_material.rs](file:///C:/bevy/crates/bevy_pbr/src/pbr_material.rs) / [image_loader.rs](file:///C:/bevy/crates/bevy_image/src/image_loader.rs) | 495+ | `VirtualLightmapPlugin`、Meshlet 定制加载/隐藏上传/缺材质剔除、`SKIP_VIRTUAL_LIGHTMAP`、`_hlod_` 贴图免裁顶 |

---

## 1. 端到端工具链与资产数据流总览

```mermaid
flowchart LR
    subgraph Authoring["1. Blender 制作与打标"]
        Tagger["blender_bevy_tagger.py (BevyPipelineSettings / Operators)"]
        GltfOut["导出的 .gltf / .glb (含 bevy_* extras 与 bevy_world_hdri)"]
        Tagger --> GltfOut
    end

    subgraph Orchestration["2. 调度与入口"]
        Gui["makemeshlet_gui (eframe/egui)"]
        Ps1["run_zorah_test.ps1 (Preset + VlmQuality)"]
        Cli["makemeshlet CLI (Args)"]
        Gui --> Cli
        Ps1 --> Cli
    end

    subgraph OfflineBake["3. makemeshlet 离线烘焙"]
        GltfStream["StreamingGltf + MeshViewCache"]
        SceneExport["scene::run_scene_export (完整场景流水线)"]
        RebuildLod["scene::rebuild_mesh3d_lods_from_manifest (--rebuild-mesh3d-lods)"]
        RebuildProxy["scene::rebuild_proxies_from_manifest (--rebuild-proxies)"]
        VlmOnly["scene::bake_vlm_from_manifest (--vlm-only)"]
        HlodOnly["hlod_baker::bake_hlod_from_manifest_with_manual (--hlod-only)"]
        Cli --> GltfStream
        GltfStream --> SceneExport
        Cli --> RebuildLod
        Cli --> RebuildProxy
        Cli --> VlmOnly
        Cli --> HlodOnly
    end

    subgraph DiskAssets["4. 磁盘契约资产"]
        Manifest[".meshlet_scene.json (MeshletSceneManifest)"]
        MlFiles[".meshlet_mesh (v3/v4, LZ4)"]
        LodFiles[".mesh3d_lod (BM3DLOD1 v1/v2, LZ4)"]
        VlmFile[".vlm.bin (BVVLM001 v3) + .irradiance.ktx2"]
        TexFiles["2D .ktx2 (BC1/BC5) + .hdr Skybox"]
    end

    subgraph Runtime["5. action_renderer 运行时"]
        Gov["ScalabilityGovernor + ResolvedScalability"]
        ScenePlug["MeshletScenePlugin + Mesh3dLodPlugin"]
        StreamPlug["StreamingPlugin (HLOD / Chunk / Budget / RoomOcclusion)"]
        LightPlug["VlmScenePlugin + IrradianceScenePlugin + SkyboxScenePlugin"]
        UiPlug["HudPlugin + CharacterActionStubPlugin"]
    end

    subgraph EngineHooks["6. Bevy 引擎定制扩展 (crates)"]
        VlmPlug["VirtualLightmapPlugin (Extract -> PrepareAssets)"]
        MlPlug["MeshletPlugin (MeshletMesh / InstanceManager / ResourceManager)"]
        PbrFlag["StandardMaterialFlags::SKIP_VIRTUAL_LIGHTMAP"]
        ImgHook["ImageLoader / ktx2_buffer_to_image_with_max_size"]
    end

    GltfOut --> Gui
    GltfOut --> Ps1
    GltfOut --> GltfStream
    SceneExport --> Manifest
    SceneExport --> MlFiles
    SceneExport --> LodFiles
    SceneExport --> VlmFile
    SceneExport --> TexFiles
    Manifest --> RebuildLod
    Manifest --> RebuildProxy
    Manifest --> VlmOnly
    Manifest --> HlodOnly
    Manifest --> Gov
    Manifest --> ScenePlug
    MlFiles --> MlPlug
    LodFiles --> ScenePlug
    VlmFile --> LightPlug
    TexFiles --> ImgHook
    LightPlug --> VlmPlug
    StreamPlug --> MlPlug
    ScenePlug --> PbrFlag
```

---

## 2. Blender 工具链类图（[blender_bevy_tagger.py](file:///C:/bevy/tools/blender_bevy_tagger.py)）

`blender_bevy_tagger.py` 基于 Blender 3.6+ `bpy` 注册 1 个场景设置类 `BevyPipelineSettings`、1 个侧边栏面板 `BEVY_PT_pipeline_panel`、26 个核心 `Operator`（按功能分组）以及 3 个 glTF 导出期挂钩与进度桥接类。

```mermaid
classDiagram
    class bpy_PropertyGroup["bpy.types.PropertyGroup"] {
        <<Blender API>>
    }
    class bpy_Operator["bpy.types.Operator"] {
        <<Blender API>>
        +execute(context) set
    }
    class bpy_Panel["bpy.types.Panel"] {
        <<Blender API>>
        +draw(context)
    }
    class logging_Handler["logging.Handler"] {
        <<stdlib>>
        +emit(record)
    }

    class BevyPipelineSettings {
        +bool show_tagger
        +bool show_stream_hlod
        +bool show_audit
        +bool show_export
        +str export_filepath
        +str world_hdri_path
    }

    class BEVY_PT_pipeline_panel {
        +bl_space_type = VIEW_3D
        +bl_region_type = UI
        +draw(context)
    }

    class TaggingOperators {
        <<Operator Group>>
        +BEVY_OT_apply_tag
        +BEVY_OT_clear_tag
        +BEVY_OT_select_by_tag
        +BEVY_OT_set_cast_shadow
        +BEVY_OT_set_vlm_shadow
        +BEVY_OT_set_vlm_occluder_only
        +BEVY_OT_set_foliage_meshlet
        +BEVY_OT_disable_foliage_shadows
    }

    class StreamAndHlodOperators {
        <<Operator Group>>
        +BEVY_OT_set_stream_tier
        +BEVY_OT_select_by_stream_tier
        +BEVY_OT_auto_assign_stream_tiers
        +BEVY_OT_set_hlod_group
        +BEVY_OT_set_hlod_exclude
        +BEVY_OT_select_by_hlod_group
        +BEVY_OT_generate_hlod_proxy_draft
    }

    class AuditAndCleanupOperators {
        <<Operator Group>>
        +BEVY_OT_audit_scene
        +BEVY_OT_select_audit_issue
        +BEVY_OT_clean_topology
        +BEVY_OT_apply_scale
        +BEVY_OT_clamp_subsurf
        +BEVY_OT_decimate_discrete_leaves
        +BEVY_OT_bake_gn_meshlet_tree
        +BEVY_OT_merge_similar_materials
        +BEVY_OT_fix_fbx_materials
        +BEVY_OT_fix_zero_lights
        +BEVY_OT_rescale_scene
    }

    class BEVY_OT_export_glb {
        +execute(context) set
    }
    class BEVY_OT_toggle_console {
        +execute(context) set
    }

    class _ExportProgressTracker {
        +begin(total, stage)
        +update(item)
        +set_stage(stage)
        +_heartbeat_loop()
        +log_external(msg)
        +finish()
    }

    class _GltfLogForwardHandler {
        +emit(record)
    }

    class glTF2ExportUserExtension {
        +gather_node_hook(gltf2_node, blender_object)
        +gather_mesh_hook(gltf2_mesh, blender_mesh)
        +gather_material_hook(gltf2_material, blender_material)
        +gather_image_hook(gltf2_image, blender_image)
        +gather_scene_hook(gltf2_scene, blender_scene)
        +gather_gltf_hook(gltf2_plan)
    }

    bpy_PropertyGroup <|-- BevyPipelineSettings
    bpy_Panel <|-- BEVY_PT_pipeline_panel
    bpy_Operator <|-- TaggingOperators
    bpy_Operator <|-- StreamAndHlodOperators
    bpy_Operator <|-- AuditAndCleanupOperators
    bpy_Operator <|-- BEVY_OT_export_glb
    bpy_Operator <|-- BEVY_OT_toggle_console
    logging_Handler <|-- _GltfLogForwardHandler

    BEVY_PT_pipeline_panel ..> BevyPipelineSettings : reads Scene.bevy_pipeline_settings
    BEVY_PT_pipeline_panel ..> TaggingOperators : invokes
    BEVY_PT_pipeline_panel ..> StreamAndHlodOperators : invokes
    BEVY_PT_pipeline_panel ..> AuditAndCleanupOperators : invokes
    BEVY_PT_pipeline_panel ..> BEVY_OT_export_glb : invokes

    BEVY_OT_export_glb --> _ExportProgressTracker : tracks stages
    BEVY_OT_export_glb --> _GltfLogForwardHandler : forwards glTF log
    BEVY_OT_export_glb ..> glTF2ExportUserExtension : registers hook
    _GltfLogForwardHandler --> _ExportProgressTracker : log_external
    glTF2ExportUserExtension --> _ExportProgressTracker : reports node progress
```

### Blender `bevy_*` Extras 契约矩阵（写入 glTF，由 `makemeshlet/src/scene.rs` 解析）

| 属性名 | 宿主 | 取值 / 说明 | 下游消费模块 |
|---|---|---|---|
| `bevy_tag` | Node / Mesh | `MESHLET_STATIC` / `MESHLET_DYN` / `MESH3D_LOD` / `MESH3D_TRANS` / `GAME_SPAWN` / `GAME_COLLIDER` | `scene.rs`（`InheritedNodeTags` 分流） |
| `bevy_chunk` | Node | 手动指定区块名前缀（覆盖自动空间网格划块） | `scene.rs` |
| `bevy_stream_tier` | Node | `Landmark` / `Architecture` / `Prop` / `Small` / `FoliageNear` / `FoliageFar` | `scene.rs` -> `SceneMeshletInstance.stream_tier` / `streaming.rs` |
| `bevy_cull_dist` | Node | 单体加载或硬剔除距离覆写（米） | `scene_loader.rs` -> `streaming.rs` |
| `bevy_lod_ratios` / `bevy_lod_dists` | Node | 覆盖默认 `.mesh3d_lod` 简化比例与切换距离 | `scene.rs` -> `lod_mesh.rs` |
| `bevy_cast_shadow` / `bevy_foliage` | Node | 实时光投影开关 / 叶片 Meshlet `foliage` 分流 | `scene.rs` / `scene_loader.rs` |
| `bevy_vlm_shadow` / `bevy_vlm_occluder_only` | Node | VLM 静态阴影投射开关 / 仅遮挡不铺砖（`StaticBatchVlmMode::OccluderOnly`） | `scene.rs` -> `vlm_baker.rs` |
| `bevy_hlod_group` / `bevy_hlod_dist` / `bevy_hlod_tris` / `bevy_hlod_exclude` | Node | 手动 HLOD 分组名、切换距离、目标面数、排除标记 | `scene.rs` -> `hlod_baker.rs` |
| `bevy_spawn_group` | Node | `GAME_SPAWN` 刷怪点/重生点分组名 | `scene.rs` -> `SceneGameplayMarker` |
| `bevy_world_hdri` / `bevy_hdri` | Scene | 场景世界环境 HDRI 贴图路径与强度元数据 | `glTF2ExportUserExtension` -> `SceneWorldHdri` |

---

## 3. 离线烘焙工具链 `makemeshlet` 类图

为避免单图过密，拆分为 **3A（入口、glTF 流式读取、几何/贴图/`Mesh3d` LOD 管线）** 与 **3B（VLM / AO / Probe / HLOD 烘焙子系统）**。

### 图 3A：入口、glTF 流式解析与几何/贴图流水线

```mermaid
classDiagram
    class Args {
        <<CLI main.rs>>
        +PathBuf input
        +PathBuf output
        +bool scene
        +bool vlm_only
        +bool hlod_only
        +bool rebuild_proxies
        +bool rebuild_mesh3d_lods
        +f32 meshlet_lod_error
        +bool foliage_meshlet
    }

    class MakemeshletGuiApp {
        -GuiConfig config
        -Option~RunningJob~ running
        -Vec~LogLine~ logs
        -bool hlod_panel_open
        +build_cli_args() Vec~String~
    }
    class GuiConfig {
        -BakeMode mode
        -String input_path
        -String output_path
        -bool foliage_meshlet
        -bool hlod_auto
    }
    class BakeMode {
        <<enumeration>>
        FullScene
        VlmOnly
        HlodOnly
        SingleModel
    }
    class RunningJob {
        -RunStatus status
        -u64 started_at
    }
    class RunStatus {
        <<enumeration>>
        Running
        Succeeded
        Failed
    }
    class LogLine {
        -LogKind kind
        -String text
    }

    class StreamingGltf {
        +gltf::Document document
        +MeshViewCache mesh_cache
        +open(path) Result~StreamingGltf~
        +read_primitive_geometry() RawPrimitiveGeometry
    }
    class MeshViewCache {
        +PathBuf gltf_dir
    }
    class RawPrimitiveGeometry {
        +Vec~Pos3~ positions
        +Option~NormalsVec~ normals
        +Vec~Uv2~ uvs
        +Vec~u32~ indices
    }

    class SceneExportOptions {
        +PathBuf out_dir
        +bool no_merge
        +bool vlm_only
        +bool rebuild_proxies
        +bool foliage_meshlet
        +VlmBakeConfig vlm
        +AoBakeConfig ao
        +ProbeBakeConfig probe
        +HlodBakeConfig hlod
    }
    class SceneContext {
        +Vec~SceneMaterial~ materials
        +Vec~SceneMeshletInstance~ meshlet_instances
        +Vec~SceneMesh3dInstance~ mesh3d_instances
        +HashMap~MaterialKey, StaticBatch~ static_batches
        +Vec~PendingAssetJob~ pending_jobs
        +Vec~VlmPlacement~ vlm_placements
    }
    class InheritedNodeTags {
        +Option~String~ tag
        +Option~String~ stream_tier
        +Option~f32~ cull_dist
        +Option~String~ hlod_group
        +bool vlm_occluder_only
    }
    class MaterialKey {
        +usize chunk_idx
        +usize mat_id
        +StaticBatchVlmMode vlm_mode
    }
    class StaticBatch {
        +Vec~Pos3~ positions
        +Vec~u32~ indices
        +bool is_foliage
    }
    class PendingAssetJob {
        <<enumeration>>
        Meshlet
        Mesh3d
    }
    class SimplifyProfile {
        <<enumeration>>
        Standard
        Foliage
        Proxy
    }

    class SemanticTextureExporter {
        +export_material_textures()
    }
    class ImageProvider {
        <<enumeration>>
        ExternalFile
        EmbeddedBuffer
    }
    class Ktx2Writer {
        <<Module ktx2_writer.rs>>
        +pack_rgb9e5(rgb) u32
        +create_ktx2_3d_rgb9e5()
        +create_ktx2_2d_bc1_srgb()
        +create_ktx2_2d_bc5_unorm()
    }

    class Mesh3dLodAsset {
        +Vec~Pos3~ positions
        +Vec~Nrm3~ normals
        +Vec~Uv2~ uvs
        +Option~ColorsVec~ colors
        +bool skip_tangents
        +Vec~LodIndices~ lod_indices
    }
    class Mesh3dLodBuildOptions {
        +bool leaf_area_compensation
        +f32 max_leaf_scale
    }
    class PrunedIslandsResult {
        +Vec~u32~ indices
        +usize cur_tris
        +usize kept_tris
        +usize total_islands
        +Vec~KeptLeafIsland~ kept_islands
    }
    class KeptLeafIsland {
        +Pos3 centroid
        +Vec~Tri3~ tris
    }
    class MemoryWriter {
        +Vec~u8~ data
    }

    MakemeshletGuiApp *-- GuiConfig
    MakemeshletGuiApp o-- RunningJob
    MakemeshletGuiApp *-- LogLine
    GuiConfig --> BakeMode
    RunningJob --> RunStatus
    MakemeshletGuiApp ..> Args : spawns CLI process

    Args ..> StreamingGltf : opens glTF
    Args ..> SceneExportOptions : constructs
    Args ..> SceneContext : calls run_scene_export or manifest fast-paths
    StreamingGltf *-- MeshViewCache
    StreamingGltf ..> RawPrimitiveGeometry : produces

    SceneContext ..> SceneExportOptions : configured by
    SceneContext *-- StaticBatch
    SceneContext *-- MaterialKey
    SceneContext *-- PendingAssetJob
    SceneContext ..> InheritedNodeTags : propagates down tree
    SceneContext ..> SimplifyProfile : selects presimplify rule
    SceneContext ..> SemanticTextureExporter : exports PBR/ORM
    SceneContext ..> MemoryWriter : writes .meshlet_mesh
    SemanticTextureExporter --> ImageProvider
    SemanticTextureExporter ..> Ktx2Writer : compresses KTX2

    SceneContext ..> Mesh3dLodAsset : builds via build_mesh3d_lod_asset_with_options
    SceneContext ..> Mesh3dLodBuildOptions : resolve_rebuild_lod_profile
    Mesh3dLodAsset ..> Mesh3dLodBuildOptions : leaf scaling
    PrunedIslandsResult *-- KeptLeafIsland
    Mesh3dLodAsset ..> PrunedIslandsResult : Pass 3 prune_disconnected_islands_to_target
```

### 图 3B：VLM / AO / Probe 光照烘焙与 HLOD 烘焙器

```mermaid
classDiagram
    class VlmBakeConfig {
        +bool enabled
        +f32 texel_size
        +u32 levels
        +u32 samples
        +u32 bounces
        +f32 shadow_texel_size
        +bool use_gpu
        +f32 gpu_duty_cycle
        +bool shadow_sparse_edges
        +bool directional_gradient
    }
    class VlmSceneCollector {
        +Vec~VlmTri~ tris
        +Vec~VlmMaterialInfo~ materials
        +Vec~VlmAlphaMask~ alpha_masks
        +Vec~BakedSunLight~ sun_lights
        +Vec~BakedLocalLight~ local_lights
    }
    class VlmBvh {
        +Vec~QbvhNode~ nodes
        +Vec~VlmTri~ tris
        +intersect() Option~RayHit~
    }
    class VlmGpuContext {
        +GpuBakeParams params
        +GpuPacer pacer
        +dispatch_gi_and_shadow()
    }
    class RasterTileStorage {
        <<Trait>>
    }
    class TileData {
        +TileCoord coord
        +Vec~TexelSampleData~ texels
    }
    class ShadowTileRaster {
        +Vec~ShadowTexelRaster~ texels
    }
    class VlmBakeReport {
        +f32 effective_texel_size
        +u32 used_tile_count
        +u32 shadow_used_tile_count
        +bool has_directional_gradient
        +usize file_bytes
    }

    class AoBakeConfig {
        +bool enabled
        +u32 samples
        +f32 radius
        +f32 power
    }
    class AoOccluderCollector
    class AoBvh {
        +Vec~AoBvhNode~ nodes
        +Vec~AoTri~ tris
    }

    class ProbeBakeConfig {
        +bool enabled
        +f32 cell_size
        +u32 max_probes
    }
    class ProbeBakeOutput {
        +PathBuf irradiance_ktx2
        +UVec3 resolution
    }

    class HlodBakeConfig {
        +bool enabled
        +bool hlod_only
        +f32 cell_size
        +f32 switch_distance
        +usize target_tris
        +HlodSimplifyMode mode
        +f32 voxel_size
        +u32 atlas_size
        +f32 asset_error
        +f32 asset_cap_scale
    }
    class HlodSimplifyMode {
        <<enumeration>>
        Simplify
        Remesh
        Auto
    }
    class CompiledHlodOverrides {
        +Vec~CompiledHlodRule~ rules
    }
    class HlodTextureColorSampler {
        +HashMap~u32, DecodedThumb~ thumbs
    }
    class HlodSharedGeometry {
        +Vec~Pos3~ positions
        +Vec~Nrm3~ normals
        +Vec~Uv2~ uvs
    }
    class HlodInputMesh {
        +String chunk
        +HlodTierKind tier
        +Arc~HlodSharedGeometry~ geom
        +u32 material_id
    }
    class SimplifyStats {
        +f32 max_abs_err_m
        +bool hit_hard_cap
        +bool used_sloppy
        +f32 max_sloppy_rel
        +f32 max_sloppy_err_m
        +merge(other)
    }
    class HlodVoxelOccGrid
    class ClusterWork {
        +String id
        +String mode
        +usize target_tris
        +HlodBucketGeometry matte
        +HlodBucketGeometry metal
    }
    class BakedAutoCluster {
        +String work_id
        +SceneHlodCluster cluster
    }

    VlmSceneCollector ..> VlmBakeConfig : configured by
    VlmSceneCollector --> VlmBvh : builds QBVH
    VlmSceneCollector ..> VlmGpuContext : GPU path trace
    VlmSceneCollector ..> RasterTileStorage : CPU rasterize
    RasterTileStorage <|.. TileData
    RasterTileStorage <|.. ShadowTileRaster
    VlmSceneCollector ..> VlmBakeReport : produces

    AoOccluderCollector --> AoBvh : builds BVH
    AoBvh ..> AoBakeConfig
    ProbeBakeOutput ..> ProbeBakeConfig : uses VlmBvh & Ktx2Writer

    HlodBakeConfig --> HlodSimplifyMode
    ClusterWork ..> HlodBakeConfig : configured by
    ClusterWork ..> HlodInputMesh : collects chunks
    HlodInputMesh --> HlodSharedGeometry
    ClusterWork ..> CompiledHlodOverrides : manual group rules
    ClusterWork ..> HlodTextureColorSampler : samples albedo/normal
    ClusterWork ..> SimplifyStats : checks max_abs_err_m and max_sloppy_err_m
    ClusterWork ..> HlodVoxelOccGrid : remesh SurfaceNets + AO
    ClusterWork ..> BakedAutoCluster : outputs HLOD SceneHlodCluster
```

---

## 4. 跨工具链清单与二进制资产契约类图

`MeshletSceneManifest`（定义于 [scene.rs](file:///C:/bevy/tools/makemeshlet/src/scene.rs#L93-L290) 与 [scene_loader.rs](file:///C:/bevy/examples/action_renderer/src/scene_loader.rs#L35-L270)）是离线烘焙与运行时之间的核心 JSON 契约；四种二进制文件通过固定魔数与版本号跨进程校验。

```mermaid
classDiagram
    class MeshletSceneManifest {
        <<JSON Contract>>
        +u32 version
        +String source_file
        +Vec~SceneMaterial~ materials
        +Vec~SceneMeshletInstance~ meshlet_instances
        +Vec~SceneMesh3dInstance~ mesh3d_instances
        +Vec~SceneLight~ lights
        +Vec~SceneGameplayMarker~ gameplay_markers
        +Option~SceneWorldHdri~ world_hdri
        +Option~String~ vlm_file
        +Option~String~ irradiance_file
        +Vec~SceneLightingZone~ lighting_zones
        +Vec~SceneHlodCluster~ hlod_clusters
        +Vec~SceneInitialView~ initial_views
    }

    class SceneMaterial {
        +u32 id
        +String name
        +Rgba4 base_color
        +f32 metallic
        +f32 roughness
        +String alpha_mode
        +f32 alpha_cutoff
        +Option~String~ base_color_texture
        +Option~String~ normal_texture
        +Option~String~ metallic_roughness_texture
        +bool double_sided
        +bool unlit
        +f32 ior
        +f32 reflectance
        +Option~SceneUvTransform~ uv_transform
    }
    class SceneUvTransform {
        +Vec2 offset
        +Vec2 scale
        +f32 rotation
    }
    class SceneMeshletInstance {
        +String name
        +String chunk
        +String tag
        +String mesh
        +Option~String~ proxy_mesh
        +u32 material_id
        +bool cast_shadows
        +bool dynamic
        +Option~String~ stream_tier
        +Option~f32~ cull_dist
        +Option~String~ hlod_group
    }
    class SceneMesh3dInstance {
        +String name
        +String chunk
        +String tag
        +String mesh
        +u32 material_id
        +Vec~f32~ lod_distances
        +bool cast_shadows
        +Option~String~ stream_tier
        +Option~f32~ cull_dist
    }
    class SceneHlodCluster {
        +String id
        +String mode
        +Vec3 aabb_min
        +Vec3 aabb_max
        +f32 switch_distance
        +Vec~SceneHlodPart~ parts
        +Vec~String~ child_chunks
    }
    class SceneHlodPart {
        +String mesh
        +u32 material_id
        +Vec3 translation
        +Quat4 rotation
        +Vec3 scale
    }
    class SceneLightingZone {
        +String id
        +Vec3 bounds_min
        +Vec3 bounds_max
        +String vlm_file
        +Option~String~ irradiance_file
    }
    class SceneLight
    class SceneGameplayMarker
    class SceneWorldHdri

    class MeshletMeshFile {
        <<Binary .meshlet_mesh>>
        +u64 magic = 1717551717668
        +u64 version = 3 or 4
        +LZ4 Frame body
        +BVH + Meshlets + CullData
    }
    class Mesh3dLodFile {
        <<Binary .mesh3d_lod>>
        +bytes magic = BM3DLOD1
        +u32 version = 1 or 2
        +u32 flags = HAS_VERTEX_COLORS or SKIP_TANGENTS
        +LZ4 Frame body
        +Shared Verts + PerLod Indices
    }
    class VlmFile {
        <<Binary .vlm.bin>>
        +bytes magic = BVVLM001
        +u32 version = 3
        +GI HashTable + Rgba16F Atlas
        +Shadow HashTable + R8 Array
        +Rgb10a2 Directional Gradient
    }
    class Ktx2TextureFile {
        <<Binary .ktx2>>
        +2D BC1_SRGB Albedo
        +2D BC5_UNORM Normal
        +3D RGB9E5 Irradiance
    }

    MeshletSceneManifest *-- SceneMaterial
    SceneMaterial o-- SceneUvTransform
    MeshletSceneManifest *-- SceneMeshletInstance
    MeshletSceneManifest *-- SceneMesh3dInstance
    MeshletSceneManifest *-- SceneHlodCluster
    SceneHlodCluster *-- SceneHlodPart
    MeshletSceneManifest *-- SceneLightingZone
    MeshletSceneManifest *-- SceneLight
    MeshletSceneManifest *-- SceneGameplayMarker
    MeshletSceneManifest o-- SceneWorldHdri

    SceneMeshletInstance ..> MeshletMeshFile : mesh and proxy_mesh
    SceneMesh3dInstance ..> Mesh3dLodFile : mesh
    SceneHlodPart ..> Mesh3dLodFile : HLOD matte/metal mesh
    SceneLightingZone ..> VlmFile : vlm_file
    MeshletSceneManifest ..> VlmFile : vlm_file
    SceneMaterial ..> Ktx2TextureFile : textures
```

---

## 5. 运行时 `action_renderer` 与 Bevy 引擎扩展类图

同样拆分为 **5A（入口、缩放治理、场景加载、VLM/IBL/HUD 插件）** 与 **5B（流送/HLOD/遮挡状态与引擎 `crates` 定制钩子）**。

### 图 5A：应用入口、自适应缩放、加载器与光照/HUD 插件

```mermaid
classDiagram
    class Cli {
        <<clap Parser main.rs>>
        +Option~PathBuf~ scene_dir
        +String quality
        +f32 target_fps
        +bool gpu_debug
        +bool gpu_validation
        +bool debug_stream
    }
    class RenderOptions {
        +f32 target_fps
        +bool drs_enabled
    }
    class RenderResolutionConfig {
        +u32 internal_width
        +u32 internal_height
        +f32 render_scale
    }
    class DynamicRenderScale {
        +bool enabled
        +Vec~f32~ steps
        +usize current_idx
    }
    class CameraSpeedConfig {
        +CameraSpeedPreset preset
        +f32 custom_max_speed
        +cycle_next()
    }
    class CameraSpeedPreset {
        <<enumeration>>
        Explore
        Action
        Fast
    }
    class AutoMeshletLod {
        +bool enabled
        +f32 min_error
        +f32 max_error
    }

    class ScalabilityGovernor {
        <<Resource scalability.rs>>
        +f32 ema_frame_ms
        +BottleneckKind last_bottleneck
    }
    class ResolvedScalability {
        +QualityPreset requested_quality
        +QualityPreset effective_quality
        +SceneScaleTier scene_scale
        +u64 meshlet_budget_mb
        +u64 detail_budget_mb
        +usize max_mesh3d_tris
    }
    class QualityPreset {
        <<enumeration>>
        Auto
        Low
        Medium
        High
        Ultra
    }
    class SceneScaleTier {
        <<enumeration>>
        Compact
        Standard
        Massive
    }
    class BottleneckKind {
        <<enumeration>>
        Balanced
        PixelBound
        GeometryBound
        CpuBound
    }

    class MeshletScenePlugin {
        <<Bevy Plugin>>
        +build(app)
    }
    class MeshletSceneConfig {
        +PathBuf manifest_path
        +bool vlm_enabled
    }
    class ChunkMaterialPool {
        -Vec~SceneMaterial~ specs
        -HashMap~u32, LoadedMaterialEntry~ active
        -HashMap~u32, LoadedMaterialEntry~ far_active
        +acquire(id, mode)
        +acquire_hlod(id)
        +acquire_far(id)
        +release(id)
    }
    class PendingSceneMipmaps {
        +HashMap~TexKey, TextureMipRole~ pending
    }

    class Mesh3dLodPlugin {
        <<Bevy Plugin>>
        +build(app)
    }
    class Mesh3dLodLoader {
        <<AssetLoader BM3DLOD1>>
        +load(reader) RuntimeMesh3dLodAsset
    }
    class RuntimeMesh3dLodAsset["Mesh3dLodAsset (lod_loader.rs)"] {
        +Vec~HandleMesh~ lod_meshes
        +Vec~usize~ lod_tri_counts
        +Vec3 pivot_offset
    }

    class VlmScenePlugin {
        <<Bevy Plugin>>
        +build(app)
    }
    class VlmConfig
    class VlmStatus
    class VlmRuntime {
        -Vec~ResolvedLightingZone~ zones
        -VlmUploadStage stage
    }
    class VirtualLightmapLoader {
        <<AssetLoader BVVLM001>>
        +load(reader) VirtualLightmapAsset
    }
    class VirtualLightmapAsset

    class IrradianceScenePlugin {
        <<Bevy Plugin>>
        +build(app)
    }
    class IrradianceConfig
    class IrradianceHandles
    class IrradianceVolumeMetaLoader

    class SkyboxScenePlugin {
        <<Bevy Plugin>>
        +build(app)
    }
    class SkyboxConfig
    class SkyboxStatus
    class IblFilterCompletionFlag

    class HudPlugin {
        <<Bevy Plugin>>
        +build(app)
    }
    class CharacterActionStubPlugin {
        <<Bevy Plugin>>
        +build(app)
    }

    Cli ..> ScalabilityGovernor : initializes ResolvedScalability
    Cli ..> RenderOptions
    Cli ..> RenderResolutionConfig
    Cli ..> DynamicRenderScale
    Cli ..> CameraSpeedConfig
    CameraSpeedConfig --> CameraSpeedPreset
    Cli ..> AutoMeshletLod

    ScalabilityGovernor --> BottleneckKind
    ScalabilityGovernor ..> ResolvedScalability : reads
    ResolvedScalability --> QualityPreset
    ResolvedScalability --> SceneScaleTier

    Cli ..> MeshletScenePlugin : registers
    Cli ..> Mesh3dLodPlugin : registers
    Cli ..> VlmScenePlugin : registers
    Cli ..> IrradianceScenePlugin : registers
    Cli ..> SkyboxScenePlugin : registers
    Cli ..> HudPlugin : registers
    Cli ..> CharacterActionStubPlugin : registers

    MeshletScenePlugin *-- MeshletSceneConfig
    MeshletScenePlugin *-- ChunkMaterialPool
    MeshletScenePlugin *-- PendingSceneMipmaps
    Mesh3dLodPlugin --> Mesh3dLodLoader
    Mesh3dLodLoader ..> RuntimeMesh3dLodAsset : loads
    VlmScenePlugin *-- VlmConfig
    VlmScenePlugin *-- VlmStatus
    VlmScenePlugin *-- VlmRuntime
    VlmScenePlugin --> VirtualLightmapLoader
    VirtualLightmapLoader ..> VirtualLightmapAsset : loads
    IrradianceScenePlugin *-- IrradianceConfig
    IrradianceScenePlugin *-- IrradianceHandles
    IrradianceScenePlugin --> IrradianceVolumeMetaLoader
    SkyboxScenePlugin *-- SkyboxConfig
    SkyboxScenePlugin *-- SkyboxStatus
    SkyboxScenePlugin *-- IblFilterCompletionFlag
```

### 图 5B：流送 / HLOD / 遮挡子系统 与 Bevy 引擎定制扩展

```mermaid
classDiagram
    class StreamingPlugin {
        <<Bevy Plugin streaming.rs>>
        +build(app)
    }
    class StreamingConfig {
        +bool enabled
        +f32 load_distance
        +f32 unload_distance
        +f32 detail_distance
        +f32 foliage_near_distance
        +f32 foliage_far_distance
        +usize max_mesh3d_tris
        +usize max_mesh3d_resident
        +FarMaterialMode far_material_mode
    }
    class StreamTier {
        <<enumeration>>
        Landmark
        Architecture
        Prop
        Small
        FoliageNear
        FoliageFar
    }
    class FarMaterialMode {
        <<enumeration>>
        Full
        AlbedoOnly
        ColorOnly
    }
    class MeshletBudgetTracker {
        +u64 budget_bytes
        +u64 resident_bytes
        +usize active_mesh3d_tris
        +usize resident_mesh3d_tris
        +Mesh3dStreamTelemetry m3d_telemetry
    }
    class DetailBudgetTracker {
        +u64 budget_bytes
        +u64 resident_bytes
    }
    class Mesh3dStreamTelemetry {
        +record_load(now)
        +record_unload(now)
        +record_evict(now)
        +record_downgrade(now)
    }
    class CameraMotionState {
        +Vec3 last_pos
        +Vec3 velocity
        +f32 speed_mps
        +f32 stationary_secs
    }
    class RoomOcclusionConfig {
        +bool enabled
        +Vec~OcclusionRoom~ rooms
        +usize occluded_chunk_count
    }
    class OcclusionRoom {
        +String name
        +Vec3 bounds_min
        +Vec3 bounds_max
    }
    class StreamProgressStatus {
        +String area_label
        +usize base_ready_chunks
        +usize base_total_chunks
        +usize detail_near_active
        +usize detail_near_eligible
        +bool debug_diag_log
    }

    class SceneChunk {
        <<Component>>
        +String chunk_name
        +StreamTier tier
        +FarMaterialMode material_level
        +Vec~ChunkMeshletItem~ meshlets
        +Vec~ChunkMesh3dItem~ mesh3ds
        +Vec~SpawnedMesh3dEntity~ spawned_mesh3d_entities
        +bool loaded
        +bool mesh3d_loaded
        +bool visibility_occluded
        +bool hlod_hidden
        +bool hlod_preload_requested
    }
    class ChunkMeshletItem {
        +String asset_path
        +Option~String~ proxy_asset_path
        +u32 material_id
        +f32 importance_score
    }
    class ChunkMesh3dItem {
        +String name
        +String asset_path
        +Option~f32~ cull_dist
        +bool lods_spawned
        +f32 evicted_cooldown
    }
    class SpawnedMesh3dEntity {
        +u32 item_idx
        +u8 lod_idx
        +usize tri_count
        +Entity entity
        +VisibilityRange vis_range
    }

    class HlodCluster {
        <<Component>>
        +String id
        +f32 switch_distance
        +HlodState state
        +Vec~HlodPartRuntime~ parts
        +Vec~Entity~ child_chunks
    }
    class HlodState {
        <<enumeration>>
        ShowingHlod
        PreloadingChildren
        ShowingChildren
        HiddenByRoom
    }
    class HlodPartRuntime {
        +u32 material_id
        +Option~Entity~ spawned_entity
        +usize tri_count
    }

    class VirtualLightmapPlugin {
        <<Engine crates/bevy_pbr>>
        +build(app)
    }
    class VirtualLightmap {
        <<MainWorld Resource>>
        +bool enabled
        +bool packed_gi_rgb9e5
        +GpuVirtualLightmapZone4 zones
    }
    class GpuVirtualLightmap {
        <<RenderWorld Resource>>
        -StorageBuffer params_buffer
        -Option~Buffer~ tile_buffer
        +is_ready() bool
    }

    class MeshletPlugin {
        <<Engine crates/bevy_pbr>>
        +build(app)
    }
    class MeshletMesh {
        +load_from_reader(reader)
        +load_from_bytes(bytes)
        +extract_lod0_geometry()
    }
    class MeshletMeshManager {
        <<Persistent GPU Buffers 25/28/22/21%>>
        +reserve_with_gpu_reserve_mb()
    }
    class InstanceManager {
        <<Allows Hidden Upload / Skips Raster>>
    }
    class ResourceManager {
        +prepare_meshlet_per_frame_resources()
    }
    class MeshletViewResources {
        +u32 visible_instance_count
    }

    class StandardMaterial {
        <<Engine pbr_material.rs>>
        +f32 lightmap_exposure
        +SKIP_VIRTUAL_LIGHTMAP flag
    }
    class ImageLoader {
        <<Engine crates/bevy_image>>
        +ktx2_buffer_to_image_with_max_size()
    }

    StreamingPlugin *-- StreamingConfig
    StreamingPlugin *-- MeshletBudgetTracker
    StreamingPlugin *-- DetailBudgetTracker
    StreamingPlugin *-- CameraMotionState
    StreamingPlugin *-- RoomOcclusionConfig
    StreamingPlugin *-- StreamProgressStatus
    StreamingConfig --> FarMaterialMode
    MeshletBudgetTracker *-- Mesh3dStreamTelemetry
    RoomOcclusionConfig *-- OcclusionRoom

    SceneChunk --> StreamTier
    SceneChunk --> FarMaterialMode
    SceneChunk *-- ChunkMeshletItem
    SceneChunk *-- ChunkMesh3dItem
    SceneChunk *-- SpawnedMesh3dEntity
    SceneChunk o-- HlodCluster

    HlodCluster --> HlodState
    HlodCluster *-- HlodPartRuntime

    StreamingPlugin ..> SceneChunk : updates & budgets
    StreamingPlugin ..> HlodCluster : drives state machine
    StreamingPlugin ..> MeshletMeshManager : drives Base/Detail IO
    HlodPartRuntime ..> StandardMaterial : sets negative lightmap_exposure
    StandardMaterial ..> VirtualLightmap : checked via SKIP_VIRTUAL_LIGHTMAP

    VirtualLightmapPlugin ..> VirtualLightmap : extracts
    VirtualLightmapPlugin ..> GpuVirtualLightmap : prepares GPU buffers
    MeshletPlugin *-- MeshletMeshManager
    MeshletPlugin *-- InstanceManager
    MeshletPlugin *-- ResourceManager
    ResourceManager ..> MeshletViewResources : sets visible_instance_count
    MeshletPlugin ..> MeshletMesh : manages
    SceneChunk ..> ImageLoader : bypasses max cap for _hlod_ KTX2
```

---

## 6. 运行时帧内时序与 HLOD 状态机

### 图 6A：`StreamingPlugin` 与引擎渲染管线帧内协作时序

```mermaid
sequenceDiagram
    participant App as Update (MainWorld)
    participant HLOD as update_hlod_clusters
    participant Chunk as update_chunk_streaming
    participant Detail as update_camera_motion_and_detail_streaming
    participant M3D as spawn_ready_mesh3d_lods
    participant Ext as ExtractSchedule / Render

    App->>HLOD: 1. 评估 room_occluded 与实时 is_aabb_occluded
    HLOD->>HLOD: 跳过被遮挡室内子块计数, 限流发放 HLOD 预取槽位
    HLOD->>Chunk: 同步 hlod_preload_requested 与 hlod_hidden

    HLOD->>Chunk: 2. Room/Portal 遮挡 + 准入闸门 + Pass A/B Base 预算淘汰
    Chunk->>Chunk: Stage 1 降 LOD (90%~115%) / Stage 2 死区优先限帧淘汰 (240%~200%)

    Chunk->>Detail: 3. 测速静止计时 + Detail 代理转正升级 (proxy -> detail)
    Detail->>M3D: 4. 生成就绪 Mesh3d + 阶段 2.5 走近 LOD2 -> LOD1 升回 (<=85%)

    M3D->>Ext: ExtractSchedule (extract_virtual_lightmap + instance_manager)
    Ext->>Ext: prepare_virtual_lightmap + prepare_meshlet_per_frame_resources
    Ext->>Ext: meshlet_visibility_buffer_raster (visible_instance_count > 0)
```

### 图 6B：`HlodCluster` 四态切换机（`evaluate_hlod_transition`）

```mermaid
stateDiagram-v2
    [*] --> ShowingHlod

    ShowingHlod --> HiddenByRoom : room_occluded
    PreloadingChildren --> HiddenByRoom : room_occluded
    ShowingChildren --> HiddenByRoom : room_occluded
    HiddenByRoom --> ShowingHlod : unoccluded & far
    HiddenByRoom --> PreloadingChildren : unoccluded & dist <= preload_dist
    HiddenByRoom --> ShowingChildren : unoccluded & can_switch_children

    ShowingHlod --> PreloadingChildren : dist <= preload_dist & slot_granted
    ShowingHlod --> ShowingChildren : can_switch_children

    PreloadingChildren --> ShowingChildren : (dist <= switch_dist & all_ready) or near_override_ready
    PreloadingChildren --> ShowingHlod : dist > preload_dist + 6.0

    ShowingChildren --> ShowingHlod : dist >= switch_dist + 6.0 or all_unloaded or child_evicted
```

> 说明：`all_ready` 仅统计**未被 `is_aabb_occluded` 遮挡的核心子块**（`Landmark | Architecture`），并由 `raw_core_total > 0` 保护“全部核心子块都被室内遮挡”的集群不误判就绪。

---

## 7. 跨模块关键不变量与高风险耦合点（维护必读）

| # | 耦合双方 | 关键不变量 | 违反后果 |
|---|---|---|---|
| 1 | [scene_loader.rs](file:///C:/bevy/examples/action_renderer/src/scene_loader.rs) ↔ [pbr_material.rs](file:///C:/bevy/crates/bevy_pbr/src/pbr_material.rs#L1007-L1118) | HLOD 材质通过负值 `lightmap_exposure < 0.0` 触发 `StandardMaterialFlags::SKIP_VIRTUAL_LIGHTMAP` | HLOD 远景大面片错误采样近场 6cm VLM，出现大片色斑或黑块 |
| 2 | [hlod_baker.rs](file:///C:/bevy/tools/makemeshlet/src/hlod_baker.rs) ↔ [image_loader.rs](file:///C:/bevy/crates/bevy_image/src/image_loader.rs#L241-L257) | 含 `_hlod_` 且 `_albedo.`/`_normal.` 的 KTX2 由 `ktx2_buffer_to_image_with_max_size(..., Some(0))` 跳过运行时 512px 裁顶 | 1024/2048 HLOD 烘焙图集被强制缩糊 |
| 3 | [lod_mesh.rs](file:///C:/bevy/tools/makemeshlet/src/lod_mesh.rs#L103-L149) ↔ [lod_loader.rs](file:///C:/bevy/examples/action_renderer/src/lod_loader.rs#L141-L193) | `Mesh3dLodAsset` 离线共享顶点、运行期按 LOD 独立紧缩；重跑 `--rebuild-mesh3d-lods` 前必须 `compact_mesh3d_to_lod0` | `LOD0` 原坐标被叶片放大污染，或反复重烘焙导致孤立顶点指数膨胀 |
| 4 | [streaming.rs](file:///C:/bevy/examples/action_renderer/src/streaming.rs#L974-L1250) ↔ [streaming.rs](file:///C:/bevy/examples/action_renderer/src/streaming.rs#L2137-L2327) | `update_hlod_clusters` 先于 `update_chunk_streaming` 执行，必须实时计算 `is_aabb_occluded` 并从 `core_total` 剔除被遮挡室内子块 | 室外横跨室内墙的 HLOD 集群（如 `hlod_grid_-2_-1`）永久缺块卡死无法切出 |
| 5 | `Stage 1` 降级 vs `LOD2 -> LOD1` 升回（[streaming.rs](file:///C:/bevy/examples/action_renderer/src/streaming.rs#L2530-L2653) / [`L3980-L4160`](file:///C:/bevy/examples/action_renderer/src/streaming.rs#L3980-L4160)） | `Stage 1` 在 `115%` 触发、降回 `90%`；`spawn_ready_mesh3d_lods` 仅在 `< 85%` 升回 | 升回后立即触发降级，出现每帧乒乓闪烁 |
| 6 | [instance_manager.rs](file:///C:/bevy/crates/bevy_pbr/src/meshlet/instance_manager.rs) ↔ [resource_manager.rs](file:///C:/bevy/crates/bevy_pbr/src/meshlet/resource_manager.rs#L511-L529) | 隐藏实体（HLOD 预取）仍上传 GPU 网格但跳过光栅化，主视图对 `material_id == 0` 强制剔除 | HLOD 切换闪现 1 帧白模/黑影，或预取实体污染可见缓冲区 |
| 7 | [scene.rs](file:///C:/bevy/tools/makemeshlet/src/scene.rs#L178-L180) ↔ `rebuild_mesh3d_lods_from_manifest` | `SceneMaterial` 查找必须以 `mat.id` 建哈希表，严禁假设 `manifest.materials[material_id]` 下标一致 | 重建 `Mesh3d` LOD 时错判 `GrassEdge` / `Mask` 语义 |
| 8 | [run_zorah_test.ps1](file:///C:/bevy/tools/run_zorah_test.ps1#L340-L365) | `-RebuildMesh3dLods` 与 `-HlodOnly` 在脚本中处于同一 `if / elseif` 互斥链 | 同一次调用同时传两个开关会导致后一个分支静默跳过 |
