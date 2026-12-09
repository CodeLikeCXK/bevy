# action_renderer CLI 使用指南

`action_renderer` 是基于 Bevy 的实时场景与动作游戏渲染前端，用于直接加载 `makemeshlet --scene` 导出的场景目录（`.meshlet_scene.json`），支持 **Meshlet Visibility Buffer**、**Mesh3d 多级 LOD（植被/半透明）**、**Virtual Lightmap（`.vlm.bin`）**、**Irradiance Volume（`.ktx2`）**、**HDRI 运行时 IBL / 天空盒** 以及 **按空间区块流送加载**。

---

## 目录

1. [编译与快速开始](#1-编译与快速开始)
2. [常用启动预设示例](#2-常用启动预设示例)
3. [完整命令行参数手册](#3-完整命令行参数手册)
   - [3.1 场景与相机参数](#31-场景与相机参数)
   - [3.2 窗口、分辨率与性能参数](#32-窗口分辨率与性能参数)
   - [3.3 Meshlet 屏幕空间 LOD 参数](#33-meshlet-屏幕空间-lod-参数)
   - [3.4 区块流送与分帧生成参数](#34-区块流送与分帧生成参数)
   - [3.5 Virtual Lightmap（VLM）与 Irradiance Volume（GI）参数](#35-virtual-lightmapvlm与-irradiance-volumegi参数)
   - [3.6 天空盒与环境光（HDRI / IBL）参数](#36-天空盒与环境光hdri--ibl参数)
   - [3.7 实时灯光与阴影参数](#37-实时灯光与阴影参数)
4. [运行时快捷键与调试视图](#4-运行时快捷键与调试视图)

---

## 1. 编译与快速开始

在 Bevy 仓库根目录下编译 Release 版本（Meshlet 与高清场景强烈建议使用 `--release`）：

```powershell
cargo build --release --manifest-path examples/action_renderer/Cargo.toml
```

查看内置 CLI 帮助信息：

```powershell
.\examples\action_renderer\target\release\action_renderer.exe --help
```

> **Windows DX12 提示**：若运行时需要外部 `dxcompiler.dll`（动态 DXC 编译着色器），请确保其位于可执行文件同目录或系统 `PATH` 中。

---

## 2. 常用启动预设示例

### 2.1 标准场景浏览（自动加载清单、HDRI 与 VLM）
只要指定 `--scene-dir`，渲染器会自动扫描目录下的 `.meshlet_scene.json`，并自动加载清单关联（或同目录发现）的 World HDRI 与 `.vlm.bin`：

```powershell
.\examples\action_renderer\target\release\action_renderer.exe `
  --scene-dir "C:\path\to\scene_out"
```

### 2.2 集显 / 移动 GPU（如 8cx Gen 3）流畅预设
开启 `0.50x` 内部渲染缩放、关闭 VSync、限制阴影分辨率，并启用**近精远省的实例级距离自适应 Meshlet LOD**：

```powershell
.\examples\action_renderer\target\release\action_renderer.exe `
  --scene-dir "C:\path\to\scene_out" `
  --width 1280 --height 800 --scale-factor 2.0 `
  --render-scale 0.5 --no-vsync `
  --shadow-size 2048 --shadow-cascades 1 --shadow-distance 60 `
  --meshlet-lod-error 1.0 --meshlet-lod-far-error 2.5 `
  --meshlet-lod-near-dist 10 --meshlet-lod-far-dist 40
```

### 2.3 高画质静帧与近景细节检查预设
全分辨率渲染、开启 Bloom 与静态实体实时 CSM 阴影，并收紧 Meshlet 误差阈值到 `0.75 px`：

```powershell
.\examples\action_renderer\target\release\action_renderer.exe `
  --scene-dir "C:\path\to\scene_out" `
  --width 1920 --height 1080 --render-scale 1.0 `
  --meshlet-lod-error 0.75 `
  --shadow-size 2048 --shadow-cascades 2 --first-cascade-distance 16 `
  --static-realtime-shadows --bloom
```

### 2.4 全量常驻 + 预烘焙 IBL + GPU 耗时剖析
跳过距离流送、直接使用离线烘焙好的漫反射/镜面 Cubemap（跳过启动时 HDRI 卷积），并开启 `RenderDiagnosticsPlugin` 输出 Pass 级 GPU 耗时：

```powershell
.\examples\action_renderer\target\release\action_renderer.exe `
  --scene-dir "C:\path\to\scene_out" `
  --no-streaming `
  --env-diffuse "env_diffuse.ktx2" `
  --env-specular "env_specular.ktx2" `
  --gpu-profile
```

---

## 3. 完整命令行参数手册

> 说明：共 46 个 CLI 参数（以下全部按 `clap` 定义分组整理，含 `--hdri` 别名与 `-h / --help`）。

### 3.1 场景与相机参数

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--scene-dir <SCENE_DIR>` | 路径 | `C:\Users\12410\Downloads\lego_technic_test\out_meshlet` | Meshlet 场景输出目录（包含 `meshes/`、贴图与 `.meshlet_scene.json`） |
| `--manifest <MANIFEST>` | 字符串 | 自动扫描 | 显式指定 `.meshlet_scene.json` 文件名；未指定时自动扫描 `--scene-dir` |
| `--camera-pos <CAMERA_POS>` | `x,y,z` | 清单视角 | 手动覆盖初始相机世界坐标（例如 `--camera-pos 72,155,-60`） |

### 3.2 窗口、分辨率与性能参数

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--width <WIDTH>` | `u32` | `960` | 窗口逻辑宽度（像素） |
| `--height <HEIGHT>` | `u32` | `540` | 窗口逻辑高度（像素） |
| `--scale-factor <SCALE_FACTOR>` | `f32` | `1.0` | 强制 DPI 缩放倍率，避免高分屏将物理分辨率自动放大 `2x~4x` |
| `--render-scale <RENDER_SCALE>` | `f32` | `1.0` | 3D 场景内部分辨率缩放（钳位至 `0.25..=1.0`）；低于 `1.0` 时先渲染到缩放 RT 再全屏双线性放大，HUD 保持原生清晰度 |
| `--no-vsync` | 开关 | `false` | 关闭垂直同步（`PresentMode::AutoNoVsync`），避免 60Hz VSync 导致掉档至 30/15 FPS |
| `--bloom` | 开关 | `false` | 开启 Bloom 泛光后处理（默认关闭以节省集显显存带宽） |
| `--gpu-profile` | 开关 | `false` | 启用 Bevy `RenderDiagnosticsPlugin`，采集 GPU Pass 级耗时诊断日志 |

### 3.3 Meshlet 屏幕空间 LOD 参数

> 远景放宽（`--meshlet-lod-far-error`）按**实例整体包围球距相机距离**计算单一插值阈值，同一实例内部使用完全一致的阈值，确保 Meshlet DAG 切口水密、零裂缝。

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--meshlet-lod-error <MESHLET_LOD_ERROR>` | `f32` | `1.0` | 透视视图基础 / 近景屏幕空间误差阈值（内部渲染像素，建议 `1.0~3.0`，钳位 `0.25..=8.0`；可用 `,` / `.` 实时微调） |
| `--meshlet-lod-far-error <MESHLET_LOD_FAR_ERROR>` | `f32`（可选） | `None` | 可选远景屏幕空间误差阈值（渲染像素，自动钳位为 `>= --meshlet-lod-error` 且 `<= 8.0`；不传则全距离统一使用基础阈值） |
| `--meshlet-lod-near-dist <MESHLET_LOD_NEAR_DIST>` | `f32` | `10.0` | 远景 LOD 放宽的起始距离（米，实例包围球表面到相机距离，`>= 0.0`） |
| `--meshlet-lod-far-dist <MESHLET_LOD_FAR_DIST>` | `f32` | `40.0` | 远景 LOD 达到 `--meshlet-lod-far-error` 的距离（米，最小为 `near_dist + 1.0`） |
| `--meshlet-shadow-lod-error <MESHLET_SHADOW_LOD_ERROR>` | `f32` | `2.0` | 正交阴影视图 Meshlet LOD 误差阈值（阴影纹素，钳位 `0.5..=8.0`） |

### 3.4 区块流送与分帧生成参数

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--no-streaming` | 开关 | `false` | 禁用按距离流送，所有区块实例常驻内存/显存 |
| `--load-distance <LOAD_DISTANCE>` | `f32` | `32.0` | 空间区块开始异步加载的相机距离（米） |
| `--unload-distance <UNLOAD_DISTANCE>` | `f32` | `45.0` | 空间区块滞后卸载距离（米，最小为 `load_distance + 8.0` 防止边界抖动） |
| `--max-spawns-per-frame <MAX_SPAWNS_PER_FRAME>` | `usize` | `2` | 每帧最多生成的 Meshlet 实体数，避免同帧 GPU staging 暴涨触发 TDR（`0` 表示不限制） |
| `--max-mesh3d-spawns-per-frame <MAX_MESH3D_SPAWNS_PER_FRAME>` | `usize` | `32` | 每帧最多展开/生成的 `Mesh3d_LOD` 项数，防止大面积植被同时加载卡顿（`0` 表示不限制） |

### 3.5 Virtual Lightmap（VLM）与 Irradiance Volume（GI）参数

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--no-vlm` | 开关 | `false` | 禁用自动加载场景附带的预构建 Virtual Lightmap（`.vlm.bin`） |
| `--vlm <VLM>` | 路径 | 自动发现 | 显式覆盖 `.vlm.bin` 路径（未指定时依次检查清单 `vlm_file` 与 `--scene-dir` 下 `*.vlm.bin`） |
| `--vlm-intensity <VLM_INTENSITY>` | `f32` | `1.0` | Virtual Lightmap 烘焙漫反射强度倍率（运行时可按 `;` / `'` 调节） |
| `--static-realtime-shadows` | 开关 | `false` | 启用 VLM 时仍强制静态场景投射实时 CSM 阴影（默认关闭以省去静态高模阴影光栅化开销） |
| `--irradiance-ktx2 <IRRADIANCE_KTX2>` | 路径 | `irradiance_volumes/lego_technic_bugatti_chiron_lighted_Irradiance_Info.ktx2` | Irradiance Volume 3D 贴图（`.ktx2`）路径（支持相对 `assets/` 或外部绝对路径） |
| `--irradiance-meta <IRRADIANCE_META>` | 路径 | `irradiance_volumes/lego_technic_bugatti_chiron_lighted_Irradiance_Info.meta.json` | Irradiance Volume 包围盒与体素参数元数据（`.meta.json`）路径 |
| `--irradiance-intensity <IRRADIANCE_INTENSITY>` | `f32` | `1200.0` | Irradiance Volume 实时 GI 强度（运行时可按 `[` / `]` 调节） |

### 3.6 天空盒与环境光（HDRI / IBL）参数

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--skybox <SKYBOX>` | 路径 | 读取清单 | 天空盒 / HDRI 路径（支持 Cubemap `.ktx2` / 6 层拼接图 / `2:1` 等距柱状 `.hdr` / `.exr`；**别名 `--hdri`**） |
| `--env-diffuse <ENV_DIFFUSE>` | 路径 | `None` | 可选预烘焙 Diffuse IBL Cubemap（`.ktx2`）；与 `--env-specular` 同传可跳过运行时 IBL 卷积 |
| `--env-specular <ENV_SPECULAR>` | 路径 | `None` | 可选预烘焙 Specular IBL Cubemap（`.ktx2`）；与 `--env-diffuse` 同传可跳过运行时 IBL 卷积 |
| `--skybox-cubemap-size <SKYBOX_CUBEMAP_SIZE>` | `u32` | `512` | 等距柱状 HDRI 展开为 Cubemap 时的单面边长（2 的幂） |
| `--skybox-brightness <SKYBOX_BRIGHTNESS>` | `f32` | `1500.0 * strength` | 天空盒背景显示亮度（`cd/m^2`）；未指定时按场景 HDRI `strength` 自动缩放 |
| `--env-intensity <ENV_INTENSITY>` | `f32` | `250.0 * strength` / `150.0` | IBL 环境漫反射/镜面反射强度（`cd/m^2`）；有 HDRI/Cubemap 时默认 `250 * strength`，占位光默认 `150` |
| `--skybox-yaw <SKYBOX_YAW>` | `f32` | 读取清单或 `0.0` | 天空盒与环境光绕世界 Y 轴旋转角度（度） |
| `--no-skybox` | 开关 | `false` | 禁用天空盒显示并忽略清单中的 HDRI，仅保留默认占位环境光 |

### 3.7 实时灯光与阴影参数

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--max-lights <MAX_LIGHTS>` | `usize` | `16` | 场景实时局部光（Point/Spot）最大激活数，按视锥前向优先筛选；`0` 表示不限制 |
| `--light-intensity-scale <LIGHT_INTENSITY_SCALE>` | `f32` | `1.0` | 场景清单所有灯光的统一强度倍率 |
| `--default-sun-illuminance <DEFAULT_SUN_ILLUMINANCE>` | `f32` | `22000.0` | 当清单中 Sun/Directional 强度 `<= 0.01`（如 FBX 导入未设强度的平行光）时的兜底照度（`lux`） |
| `--default-point-lumens <DEFAULT_POINT_LUMENS>` | `f32` | `1600.0` | 当清单中 Point/Spot 强度 `<= 0.01` 时的兜底光通量（`lumens`） |
| `--shadow-size <SHADOW_SIZE>` | `usize` | `512` | 平行光阴影贴图尺寸（向上取 2 的幂，最小 `256`）；`0` 表示完全关闭实时阴影 |
| `--shadow-distance <SHADOW_DISTANCE>` | `f32` | `48.0` | 平行光阴影覆盖最远半径（米） |
| `--shadow-cascades <SHADOW_CASCADES>` | `usize` | `2` | 平行光 CSM 阴影级联数（自动钳位至 `1..=4`） |
| `--first-cascade-distance <FIRST_CASCADE_DISTANCE>` | `f32` | `12.0` | 第 1 级联高精度近景阴影半径（米，仅当级联数 `> 1` 时生效，最小 `2.0`） |
| `--shadow-normal-bias <SHADOW_NORMAL_BIAS>` | `f32`（可选） | 自动计算 | 覆盖自动计算的阴影法线偏移（texels） |
| `--shadow-depth-bias <SHADOW_DEPTH_BIAS>` | `f32`（可选） | 自动计算 | 覆盖自动计算的阴影深度偏移 |
| `--foliage-shadows` | 开关 | `false` | 允许植物 / AlphaMask 等 `Mesh3d_LOD` 物体投射实时阴影（默认关闭以减少 Overdraw） |

---

## 4. 运行时快捷键与调试视图

### 4.1 快捷键一览

| 按键 | 功能 |
| :--- | :--- |
| `W A S D` / `Q E` + 鼠标右键拖拽 | `FreeCamera` 漫游移动、升降与视角旋转 |
| `F3` | 显示 / 隐藏右上角性能与渲染诊断 HUD 面板 |
| `F4` | 循环切换调试可视化视图（共 11 种，见下表） |
| `,` / `.` | 实时调整 Meshlet 基础/近景 LOD 误差阈值（每次 `±0.25 px`，范围 `0.50~4.00 px`） |
| `Shift + ,` / `Shift + .` | 实时调整远景 LOD 误差阈值（每次 `±0.25 px`，最大 `6.00 px`；降到等于近景时自动关闭远景放宽） |
| `V` | 开关 Virtual Lightmap（VLM）采样 |
| `;` / `'` | 实时增减 VLM 漫反射强度倍率 |
| `Space` | 开关 Irradiance Volume（GI） |
| `[` / `]` | 实时增减 Irradiance Volume 强度 |
| `B` | 开关天空盒显示 |
| `-` / `=` | 实时增减环境光（IBL `env_intensity`）强度 |

### 4.2 `F4` 调试视图清单

1. **Lit**：完整 PBR 最终着色画面（默认）
2. **Vertex AO**：查看离线烘焙的宏观逐顶点 AO
3. **Diffuse Occlusion**：漫反射环境光遮蔽项
4. **Specular Occlusion**：镜面环境光遮蔽项
5. **IBL Specular Only**：纯 IBL 镜面反射贡献检查
6. **Meshlet Clusters**：每个光栅化的 Meshlet Cluster 着不同随机色（深灰表示普通 `Mesh3d`）
7. **Meshlet Tri Density**：Meshlet 三角面屏幕面积密度热力图（洋红 `<=0.25px²` / 红 `1px²` / 黄 `4px²` / 绿 `16px²` / 蓝 `64+px²`）
8. **VLM Baked GI**：Virtual Lightmap 烘焙静态间接漫反射（洋红表示未覆盖空洞）
9. **VLM Sun Shadow Mask**：暖/冷灰度区分稀疏高精度细阴影命中与粗层 GI `.a` 回退，青色叠加动态角色实时阴影
10. **VLM Spatial Tiles**：空间哈希 8×8 砖块分布与 texel 棋盘格检查
11. **VLM Directional GI**：检查 `.vlm.bin` v3 `Rgb10a2Unorm` 方向梯度法线重光照效果（蓝色降暗回退表示 v1/v2 无梯度文件，洋红表示未覆盖空洞）
