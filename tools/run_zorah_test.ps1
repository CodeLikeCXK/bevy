<#
.SYNOPSIS
    Scope A ("口径 A") 离线烘焙与 540p@60fps 动作游戏基准测试脚本 (NVIDIA Zorah Textured glTF).

.DESCRIPTION
    使用 `makemeshlet` 对 C:\zorah\zorah_textured_public.v1\zorah_textured_public.v1.gltf 执行流式预处理:
      - EXT_meshopt_compression 流式解压 + EXT_mesh_gpu_instancing 展开
      - 零重压缩 .ktx2 高分辨率 Mip 裁顶 (--max-texture-size)
      - 材质分流 (KHR_materials_transmission -> MESH3D_TRANS, Opaque+double_sided -> foliage_meshlet)
      - meshopt 预简化规则 + 单区/多 Zone VLM & 一体化 3D Irradiance Volume 探针烘焙
    并在最后给出/启动 960x540 类 Ninja Gaiden / NieR:Automata 视角参数的 action_renderer.exe 验证命令。

.EXAMPLE
    pwsh -File C:\bevy\tools\run_zorah_test.ps1 -Preset ThroneRoom
    pwsh -File C:\bevy\tools\run_zorah_test.ps1 -Preset CourtyardCore -Resume
    pwsh -File C:\bevy\tools\run_zorah_test.ps1 -Preset ThroneRoom -SkipBake -LaunchRenderer
#>
[CmdletBinding()]
param(
    [ValidateSet("ThroneRoom", "CourtyardCore", "FullZorah")]
    [string]$Preset = "ThroneRoom",

    [string]$ZorahDir = "C:\zorah\zorah_textured_public.v1\zorah_textured_public.v1",

    [string]$OutRoot = "C:\bevy\assets\zorah_baked",

    [int]$MaxTextureSize = 1024,

    [switch]$SkipBake,
    [switch]$VlmOnly,
    [switch]$MeshesOnly,
    [switch]$Resume,
    [switch]$LaunchRenderer
)

$ErrorActionPreference = "Stop"

$GltfPath = Join-Path $ZorahDir "zorah_textured_public.v1.gltf"
$HdriPath = Join-Path $ZorahDir "envmaps\pizzo_pernice_4k.hdr"
$OutDir = Join-Path $OutRoot $Preset

# 清理可能污染 MSVC 链接器或 DX12 的残留环境变量（与 makemeshlet/README.md 一致）
$env:LIB = $null
$env:LIBPATH = $null
$env:INCLUDE = $null

$MakemeshletExe = "C:\bevy\target\release\makemeshlet.exe"
$RendererExe = "C:\bevy\examples\action_renderer\target\release\action_renderer.exe"
if (-not (Test-Path $RendererExe)) {
    $WorkspaceRenderer = "C:\bevy\target\release\action_renderer.exe"
    if (Test-Path $WorkspaceRenderer) {
        $RendererExe = $WorkspaceRenderer
    }
}

Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host " Scope A Zorah 预处理与 540p@60fps 基准测试 ($Preset)" -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "输入 glTF : $GltfPath"
Write-Host "输出目录  : $OutDir"
Write-Host "贴图上限  : $MaxTextureSize px"

if (-not $SkipBake) {
    if (-not (Test-Path $GltfPath)) {
        throw "未找到 Zorah glTF 文件: $GltfPath"
    }
    if (-not (Test-Path $MakemeshletExe)) {
        Write-Host "`n[Prep] 未检测到 release 版 makemeshlet.exe，正在编译..." -ForegroundColor Yellow
        & cargo build --release --package makemeshlet
        if ($LASTEXITCODE -ne 0) { throw "makemeshlet 编译失败" }
    }

    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

    $BakeArgs = @(
        "--input", $GltfPath,
        "--output", $OutDir,
        "--scene",
        "--export-textures",
        "--max-texture-size", "$MaxTextureSize",
        "--no-ao",
        "--skip-mesh", "SM_Courtyard_Kite_Frame_A01_01.*|SM_Kite_VAT.*",
        "--presimplify-rule", "SM_LeafPile=0.25",
        "--max-prim-tris", "28000",
        "--max-batch-tris", "44000",
        "--proxy-max-tris", "6000",
        "--detail-boost-rule", "WallArchGrate=400000:3",
        "--detail-boost-rule", "SmallDoor=150000:3",
        "--detail-boost-rule", "SM_ThroneRoom_Wall_A5=150000:4",
        "--detail-boost-rule", "Column_Grate_B1=150000:4",
        "--vlm-max-tris", "11500000",
        "--foliage-lod-dists", "18,45,90",
        "--sun-dir", "0.6,0.7,0.36",
        "--sun-color", "1.0,0.8,0.5",
        "--sun-illuminance", "22000"
    )

    if (Test-Path $HdriPath) {
        $BakeArgs += @(
            "--hdri", $HdriPath,
            "--hdri-strength", "1.0",
            "--hdri-yaw", "262.174"
        )
    }

    if ($VlmOnly) {
        $BakeArgs += "--vlm-only"
    }
    if ($MeshesOnly) {
        $BakeArgs += "--no-vlm"
    }
    if ($Resume) {
        $BakeArgs += "--resume"
    }

    switch ($Preset) {
        "ThroneRoom" {
            $BakeArgs += @(
                "--crop-aabb", "-55,0,-15,-18,30,15",
                "--zone-size", "0",
                "--zone-overlap", "4",
                "--vlm-texel-size", "0.085",
                "--vlm-max-tiles", "480000",
                "--vlm-samples", "40",
                "--vlm-bounces", "2",
                "--vlm-shadow-rays", "16",
                "--vlm-shadow-texel-size", "0.048",
                "--vlm-shadow-max-tiles", "620000",
                "--probe-res", "28,10,24",
                "--probe-spp", "64",
                "--probe-height-band", "0.5,14.0"
            )
        }
        "CourtyardCore" {
            $BakeArgs += @(
                "--crop-aabb", "-120,-5,-120,120,45,120",
                "--zone-size", "40",
                "--zone-overlap", "6",
                "--probe-res", "20,8,20",
                "--probe-spp", "48",
                "--probe-height-band", "0.0,16.0"
            )
        }
        "FullZorah" {
            $BakeArgs += @(
                "--zone-size", "32",
                "--zone-overlap", "6",
                "--vlm-texel-size", "0.055",
                "--vlm-max-tiles", "280000",
                "--vlm-samples", "36",
                "--vlm-shadow-texel-size", "0.04",
                "--probe-res", "20,8,20",
                "--probe-spp", "48"
            )
        }
    }

    Write-Host "`n[Step 1] 执行 makemeshlet:" -ForegroundColor Green
    Write-Host "$MakemeshletExe $($BakeArgs -join ' ')"
    & $MakemeshletExe @BakeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "makemeshlet 执行失败 (退出码: $LASTEXITCODE)"
    }
}

$RendererArgs = @(
    "--scene-dir", $OutDir,
    "--width", "2560",
    "--height", "1600",
    "--scale-factor", "1.0",
    "--render-scale", "0.4",
    "--load-distance", "45",
    "--unload-distance", "65",
    "--meshlet-budget-mb", "2200",
    "--detail-budget-mb", "1400",
    "--detail-distance", "22",
    "--detail-unload-distance", "32",
    "--max-spawns-per-frame", "8",
    "--shadow-size", "1024",
    "--shadow-cascades", "2",
    "--shadow-distance", "36",
    "--first-cascade-distance", "12",
    "--meshlet-shadow-lod-error", "1.0",
    "--meshlet-lod-error", "0.1",
    "--meshlet-lod-far-error", "2.5",
    "--meshlet-lod-near-dist", "4",
    "--meshlet-lod-far-dist", "32",
    "--vlm-level0-distance", "28",
    "--no-vsync"
)

if ($Preset -eq "ThroneRoom") {
    $RendererArgs += @("--camera-pos", "-36,5,0")
}

Write-Host "`n[Step 2] 2560x1600@0.4x (1024x640) 动作游戏渲染启动命令:" -ForegroundColor Green
Write-Host "$RendererExe $($RendererArgs -join ' ')"

if ($LaunchRenderer) {
    if (-not (Test-Path $RendererExe)) {
        Write-Host "`n[Prep] 未检测到 release 版 action_renderer.exe，正在编译..." -ForegroundColor Yellow
        & cargo build --release --manifest-path C:\bevy\examples\action_renderer\Cargo.toml
        if ($LASTEXITCODE -ne 0) { throw "action_renderer 编译失败" }
        if (-not (Test-Path $RendererExe)) {
            $RendererExe = "C:\bevy\target\release\action_renderer.exe"
        }
    }
    & $RendererExe @RendererArgs
    if ($LASTEXITCODE -ne 0) {
        throw "action_renderer 运行失败 (退出码: $LASTEXITCODE)"
    }
}
