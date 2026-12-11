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

    # 0 表示按 Preset 自动分配：ThroneRoom/CourtyardCore=1024，FullZorah=512
    [int]$MaxNormalSize = 0,

    [int]$MaxOrmSize = 512,

    [switch]$SkipBake,
    [switch]$VlmOnly,
    [switch]$MeshesOnly,
    [switch]$Resume,
    [switch]$LaunchRenderer,

    # 仅对 CourtyardCore / FullZorah 的分区 VLM 生效 (ThroneRoom 固定使用高质量单区参数)。
    # High   : 8.5cm / 40spp / 2 反弹 / 16 射线 (与 ThroneRoom 一致，单分区约 35-40 分钟，实测)
    # Medium : 8.5cm / 32spp / 1 反弹 / 16 射线 (约为 High 的 55-60%，按实测阶段耗时折算的估计值)
    # Fast   : 11cm  / 16spp / 1 反弹 / 8 射线  (约为 High 的 40%，估计值，仅用于流程验证)
    [ValidateSet("High", "Medium", "Fast")]
    [string]$VlmQuality = "Medium",

    # 全场景预设磁盘空间预检下限 (GB)；ThroneRoom 不检查
    [int]$MinFreeGB = 60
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

$EffectiveNormalSize = if ($MaxNormalSize -gt 0) {
    $MaxNormalSize
} elseif ($Preset -eq "FullZorah") {
    512
} else {
    $MaxTextureSize
}
$EffectiveOrmSize = if ($MaxOrmSize -gt 0) {
    $MaxOrmSize
} else {
    [math]::Min($MaxTextureSize, 512)
}

$PresetCfg = switch ($Preset) {
    "ThroneRoom" {
        @{
            MaxPrimTris = "32000"; MaxBatchTris = "48000"; ProxyMaxTris = "6000"; FoliageLodDists = "18,45,90"
            LoadDist = "45"; UnloadDist = "65"; Mesh3dLoadDist = "0"; Mesh3dUnloadDist = "0"
            DetailDist = "22"; DetailUnloadDist = "32"
            GpuReserveMb = "2400"; MeshletBudgetMb = "850"; DetailBudgetMb = "1300"
            MaxMesh3dSpawns = "16"; MaxDetailUpgrades = "2"; RuntimeTexMaxSize = 0
            Width = "2560"; Height = "1600"; InternalWidth = 0; InternalHeight = 0
            RenderScale = "0.50"; UseDrs = $true; MinRenderScale = "0.35"; MaxRenderScale = "0.50"
            TargetFps = "58"; LodError = "0.20"; LodFarError = "2.2"; AutoLodMaxNear = "1.40"; AutoLodMaxFar = "4.80"
            Mesh3dLodScale = "1.0"; Cas = "0.35"
            VlmIntensity = "1.20"; FirstCascadeDist = "12"; ShadowDist = "36"
        }
    }
    "CourtyardCore" {
        @{
            MaxPrimTris = "32000"; MaxBatchTris = "48000"; ProxyMaxTris = "6000"; FoliageLodDists = "15,38,80"
            LoadDist = "50"; UnloadDist = "68"; Mesh3dLoadDist = "26"; Mesh3dUnloadDist = "36"
            DetailDist = "18"; DetailUnloadDist = "26"
            GpuReserveMb = "2000"; MeshletBudgetMb = "750"; DetailBudgetMb = "1050"
            MaxMesh3dSpawns = "8"; MaxDetailUpgrades = "2"; RuntimeTexMaxSize = 0
            Width = "2560"; Height = "1600"; InternalWidth = 0; InternalHeight = 0
            RenderScale = "0.50"; UseDrs = $true; MinRenderScale = "0.35"; MaxRenderScale = "0.50"
            TargetFps = "58"; LodError = "0.20"; LodFarError = "2.2"; AutoLodMaxNear = "1.40"; AutoLodMaxFar = "4.80"
            Mesh3dLodScale = "0.80"; Cas = "0.35"
            VlmIntensity = "1.35"; FirstCascadeDist = "10"; ShadowDist = "32"
        }
    }
    "FullZorah" {
        @{
            MaxPrimTris = "28000"; MaxBatchTris = "44000"; ProxyMaxTris = "5000"; FoliageLodDists = "12,32,68"
            LoadDist = "65"; UnloadDist = "85"; Mesh3dLoadDist = "24"; Mesh3dUnloadDist = "32"
            DetailDist = "18"; DetailUnloadDist = "26"
            GpuReserveMb = "2200"; MeshletBudgetMb = "1050"; DetailBudgetMb = "850"
            MaxMesh3dSpawns = "8"; MaxDetailUpgrades = "4"; RuntimeTexMaxSize = 512
            Width = "1920"; Height = "1080"; InternalWidth = 960; InternalHeight = 540
            RenderScale = "1.0"; UseDrs = $false; MinRenderScale = ""; MaxRenderScale = ""
            TargetFps = "32"; LodError = "0.20"; LodFarError = "1.80"; AutoLodMaxNear = "0.55"; AutoLodMaxFar = "2.40"
            Mesh3dLodScale = "0.55"; Cas = "0.45"
            VlmIntensity = "1.45"; FirstCascadeDist = "9"; ShadowDist = "32"
        }
    }
}

Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host " Scope A Zorah 预处理与 30->60fps 弹性缩放基准测试 ($Preset)" -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "输入 glTF : $GltfPath"
Write-Host "输出目录  : $OutDir"
Write-Host "贴图上限  : Albedo $MaxTextureSize px / Normal $EffectiveNormalSize px / ORM $EffectiveOrmSize px"

if (-not $SkipBake) {
    if (-not (Test-Path $GltfPath)) {
        throw "未找到 Zorah glTF 文件: $GltfPath"
    }
    if ($Preset -ne "ThroneRoom") {
        $driveName = (Split-Path -Path $OutRoot -Qualifier).TrimEnd(':')
        $freeGB = [math]::Round((Get-PSDrive -Name $driveName).Free / 1GB, 1)
        Write-Host "磁盘预检: $driveName 盘剩余 $freeGB GB (要求 >= $MinFreeGB GB; 全场景产物按 ThroneRoom 外推约 15-40 GB, 为估计值)"
        if ($freeGB -lt $MinFreeGB) {
            throw "磁盘剩余空间 $freeGB GB 小于 $MinFreeGB GB，已中止 (可用 -MinFreeGB 调整)"
        }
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
        "--max-normal-size", "$EffectiveNormalSize",
        "--max-orm-size", "$EffectiveOrmSize",
        "--no-ao",
        "--skip-mesh", "SM_Courtyard_Kite_Frame_A01_01.*|SM_Kite_VAT.*",
        "--presimplify-rule", "SM_LeafPile=0.25",
        "--max-prim-tris", $PresetCfg.MaxPrimTris,
        "--max-batch-tris", $PresetCfg.MaxBatchTris,
        "--proxy-max-tris", $PresetCfg.ProxyMaxTris,
        "--detail-boost-rule", "WallArchGrate=400000:3",
        "--detail-boost-rule", "SmallDoor=150000:3",
        "--detail-boost-rule", "SM_ThroneRoom_Wall_A5=150000:4",
        "--detail-boost-rule", "Column_Grate_B1=150000:4",
        "--vlm-max-tris", "11500000",
        "--foliage-lod-dists", $PresetCfg.FoliageLodDists,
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

    # 分区 VLM 质量档位 (仅 CourtyardCore / FullZorah 使用)
    $VlmTier = switch ($VlmQuality) {
        "High"   { @{ Texel = "0.085"; Tiles = "480000"; Spp = "40"; Bounces = "2"; Rays = "16"; ShTexel = "0.067"; ShTiles = "620000" } }
        "Medium" { @{ Texel = "0.085"; Tiles = "480000"; Spp = "32"; Bounces = "1"; Rays = "16"; ShTexel = "0.067"; ShTiles = "620000" } }
        "Fast"   { @{ Texel = "0.11";  Tiles = "360000"; Spp = "16"; Bounces = "1"; Rays = "8";  ShTexel = "0.085"; ShTiles = "480000" } }
    }
    $VlmZoneArgs = @(
        "--vlm-texel-size", $VlmTier.Texel,
        "--vlm-max-tiles", $VlmTier.Tiles,
        "--vlm-samples", $VlmTier.Spp,
        "--vlm-bounces", $VlmTier.Bounces,
        "--vlm-shadow-rays", $VlmTier.Rays,
        "--vlm-shadow-texel-size", $VlmTier.ShTexel,
        "--vlm-shadow-max-tiles", $VlmTier.ShTiles
    )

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
                "--zone-size", "32",
                "--zone-overlap", "6"
            ) + $VlmZoneArgs + @(
                "--probe-res", "20,8,20",
                "--probe-spp", "48",
                "--probe-height-band", "0.0,16.0"
            )
        }
        "FullZorah" {
            $BakeArgs += @(
                "--zone-size", "32",
                "--zone-overlap", "6"
            ) + $VlmZoneArgs + @(
                "--probe-res", "20,8,20",
                "--probe-spp", "48"
            )
        }
    }

    Write-Host "`n[Step 1] 执行 makemeshlet:" -ForegroundColor Green
    Write-Host "$MakemeshletExe $($BakeArgs -join ' ')"
    $LogMode = if ($VlmOnly) { "vlm" } elseif ($MeshesOnly) { "meshes" } else { "all" }
    $LogPath = Join-Path $OutDir ("bake_{0}_{1}.log" -f $LogMode, (Get-Date -Format "yyyyMMdd_HHmmss"))
    Write-Host "日志文件: $LogPath"
    Start-Transcript -Path $LogPath -Append | Out-Null
    try {
        & $MakemeshletExe @BakeArgs
        if ($LASTEXITCODE -ne 0) {
            throw "makemeshlet 执行失败 (退出码: $LASTEXITCODE)"
        }
    } finally {
        Stop-Transcript | Out-Null
    }
}

$RendererArgs = @(
    "--scene-dir", $OutDir,
    "--width", $PresetCfg.Width,
    "--height", $PresetCfg.Height,
    "--scale-factor", "1.0"
)
if ($PresetCfg.InternalWidth -gt 0 -and $PresetCfg.InternalHeight -gt 0) {
    $RendererArgs += @("--internal-width", "$($PresetCfg.InternalWidth)", "--internal-height", "$($PresetCfg.InternalHeight)")
}
$RendererArgs += @("--render-scale", $PresetCfg.RenderScale)
if ($PresetCfg.UseDrs) {
    $RendererArgs += @(
        "--dynamic-render-scale",
        "--min-render-scale", $PresetCfg.MinRenderScale,
        "--max-render-scale", $PresetCfg.MaxRenderScale
    )
}
$RendererArgs += @(
    "--load-distance", $PresetCfg.LoadDist,
    "--unload-distance", $PresetCfg.UnloadDist
)
if ([double]$PresetCfg.Mesh3dLoadDist -gt 0) {
    $RendererArgs += @(
        "--mesh3d-load-distance", $PresetCfg.Mesh3dLoadDist,
        "--mesh3d-unload-distance", $PresetCfg.Mesh3dUnloadDist
    )
}
$RendererArgs += @(
    "--meshlet-budget-mb", $PresetCfg.MeshletBudgetMb,
    "--gpu-reserve-mb", $PresetCfg.GpuReserveMb,
    "--detail-budget-mb", $PresetCfg.DetailBudgetMb,
    "--detail-distance", $PresetCfg.DetailDist,
    "--detail-unload-distance", $PresetCfg.DetailUnloadDist,
    "--max-detail-upgrades-per-frame", $PresetCfg.MaxDetailUpgrades,
    "--max-spawns-per-frame", "8",
    "--max-mesh3d-spawns-per-frame", $PresetCfg.MaxMesh3dSpawns,
    "--mesh3d-lod-scale", $PresetCfg.Mesh3dLodScale
)
if ($PresetCfg.RuntimeTexMaxSize -gt 0) {
    $RendererArgs += @("--runtime-tex-max-size", "$($PresetCfg.RuntimeTexMaxSize)")
}
$RendererArgs += @(
    "--cas", $PresetCfg.Cas,
    "--vlm-intensity", $PresetCfg.VlmIntensity,
    "--shadow-size", "1024",
    "--shadow-cascades", "2",
    "--shadow-distance", $PresetCfg.ShadowDist,
    "--first-cascade-distance", $PresetCfg.FirstCascadeDist,
    "--meshlet-shadow-lod-error", "1.2",
    "--target-fps", $PresetCfg.TargetFps,
    "--meshlet-lod-error", $PresetCfg.LodError,
    "--meshlet-lod-far-error", $PresetCfg.LodFarError,
    "--auto-lod-max-near", $PresetCfg.AutoLodMaxNear,
    "--auto-lod-max-far", $PresetCfg.AutoLodMaxFar,
    "--meshlet-lod-near-dist", "4",
    "--meshlet-lod-far-dist", "32",
    "--vlm-level0-distance", "28",
    "--no-vsync"
)

if ($Preset -eq "ThroneRoom") {
    $RendererArgs += @("--camera-pos", "-36,5,0")
}

$RenderModeDesc = if ($PresetCfg.InternalWidth -gt 0 -and $PresetCfg.InternalHeight -gt 0) {
    "固定 $($PresetCfg.InternalWidth)x$($PresetCfg.InternalHeight) @ $($PresetCfg.TargetFps)fps (输出 $($PresetCfg.Width)x$($PresetCfg.Height))"
} else {
    "$($PresetCfg.Width)x$($PresetCfg.Height) (DRS $($PresetCfg.MinRenderScale)x-$($PresetCfg.MaxRenderScale)x + AutoLOD $($PresetCfg.TargetFps)fps)"
}
Write-Host "`n[Step 2] $RenderModeDesc 动作游戏渲染启动命令:" -ForegroundColor Green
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
