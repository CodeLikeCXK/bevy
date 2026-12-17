# -*- coding: utf-8 -*-
"""
Blender -> Bevy (Meshlet + Mesh3d LOD) 资产打标与一键导出插件

设计目的：
1. 在 Solid（实体）视图下完成场景整理、资产清洗与打标，避免在低算力集显上触发 EEVEE 着色器编译卡死。
2. 所有角标（Tag）均集中在顶部的 `BEVY_TAG_REGISTRY` 配置表中，后续只需在此增删条目即可自动生成 UI 按钮。
3. 导出 GLB 时将自定义属性写入节点的 `extras` JSON 字段，供 `makemeshlet --scene` 自动分流处理：
   - 静态不透明高模 -> 按 chunk + material 合并为 .meshlet_mesh
   - 植物/镂空件     -> 使用 meshopt 自动生成多级 LOD (.mesh3d_lod) + VisibilityRange
   - 半透明玻璃/酒瓶 -> 保留透明材质 + 远距剔除
   - Gameplay 标记点 -> 仅导出坐标供引擎编辑器读取
"""

bl_info = {
    "name": "Bevy Pipeline Tagger & GLB Exporter",
    "author": "ActionRenderer Pipeline",
    "version": (1, 0, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > Bevy Pipeline",
    "description": "为 Bevy Meshlet / Mesh3d LOD 混合管线批量打标、清洗 FBX 材质并导出 GLB",
    "category": "Import-Export",
}

import array
import json
import logging
import math
import os
import random
import sys
import threading
import time
from collections import defaultdict, deque
import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Matrix, Vector


# ==============================================================================
# 1. 角标类型注册表（人工扩展点）
#    如需新增角标类型，直接在此列表中追加元组即可，面板按钮会自动更新：
#    (枚举ID, 显示名称, 说明文字, Solid视图颜色RGBA, 默认写入物体的自定义属性字典)
# ==============================================================================
BEVY_TAG_REGISTRY = [
    (
        "MESHLET_STATIC",
        "Meshlet 静态高模",
        "静态不透明建筑/大件：按 chunk + 材质合并烘焙为 .meshlet_mesh",
        (0.20, 0.55, 0.95, 1.0),  # 蓝色
        {"bevy_chunk": "main"},
    ),
    (
        "MESH3D_LOD",
        "Mesh3d 多级 LOD",
        "植物/树叶/镂空件：离线通过 meshopt 生成多级 LOD 并用 VisibilityRange 切换",
        (0.20, 0.80, 0.35, 1.0),  # 绿色
        {"bevy_chunk": "main", "bevy_lod_ratios": "1.0,0.4,0.15", "bevy_lod_dists": "18,45,120"},
    ),
    (
        "MESH3D_TRANS",
        "Mesh3d 半透明件",
        "玻璃/酒瓶/水面等半透明材质：不走 Meshlet，保留半透明并按距离剔除",
        (0.15, 0.85, 0.90, 1.0),  # 青色
        {"bevy_chunk": "main", "bevy_lod_ratios": "1.0", "bevy_lod_dists": "18,30"},
    ),
    (
        "MESHLET_DYN",
        "Meshlet 动态独立件",
        "需要独立运动/旋转的高模零件（如车轮/门）：不参与静态合并，保留局部坐标",
        (0.95, 0.55, 0.15, 1.0),  # 橙色
        {"bevy_chunk": "dynamic"},
    ),
    (
        "GAME_SPAWN",
        "Gameplay 标记点",
        "出生点/刷怪点/相机锚点：不导出渲染网格，仅写入场景清单的 gameplay_markers",
        (0.95, 0.85, 0.15, 1.0),  # 黄色
        {"bevy_spawn_group": "default"},
    ),
    (
        "GAME_COLLIDER",
        "仅物理碰撞体",
        "空气墙/碰撞盒：跳过渲染转换，仅保留用于物理生成",
        (0.90, 0.20, 0.20, 1.0),  # 红色
        {},
    ),
    (
        "VIS_ROOM",
        "室内可视区盒 (VIS_ROOM)",
        "标记封闭室内空间 AABB（不导出渲染网格），人在内部时剔除门洞视野外的外部区块",
        (0.65, 0.25, 0.90, 1.0),  # 紫色
        {"bevy_spawn_group": "VIS_ROOM"},
    ),
    (
        "VIS_PORTAL",
        "门洞可视窗口 (VIS_PORTAL)",
        "标记室内外门洞/大窗连通区（不导出渲染网格），面向门洞时自动解除对应室外遮挡",
        (0.95, 0.35, 0.75, 1.0),  # 粉紫
        {"bevy_spawn_group": "VIS_PORTAL"},
    ),
    (
        "HLOD_PROXY",
        "手工 HLOD 远景代理",
        "绑定的自定义低模远景代理（不参与 Meshlet/VLM，自动替代同组建筑远景）",
        (0.45, 0.30, 0.95, 1.0),  # 靛蓝
        {"bevy_hlod_group": "hlod_group_01"},
    ),
]


# ==============================================================================
# 1.5 流送层级注册表（运行期分距离加载、内存分级保护与远景省贴图）
#     导出 glTF 时写入 `bevy_stream_tier` / `bevy_cull_dist` 并支持父节点向下继承
# ==============================================================================
BEVY_STREAM_TIER_REGISTRY = [
    (
        "Landmark",
        "地标常驻 (Landmark)",
        "远景大建筑/穹顶/城墙（>=10m）：180m+ 常驻可见、永不被内存预算淘汰，远距自动切换省贴图材质",
        (0.15, 0.45, 0.98, 1.0),  # 深蓝
    ),
    (
        "Architecture",
        "主建筑结构 (Architecture)",
        "立柱/主墙/楼板/阶梯（4~10m）：90m 可见，远距自动切换 albedo-only 省贴图材质",
        (0.15, 0.80, 0.90, 1.0),  # 天青
    ),
    (
        "Prop",
        "中型道具 (Prop)",
        "栏杆/雕像/灯笼/掩体（1.5~4m）：38m 加载、50m 卸载",
        (0.95, 0.78, 0.15, 1.0),  # 金黄
    ),
    (
        "Small",
        "近景小件 (Small)",
        "碎石/花盆/门饰（<1.5m）：20m 加载、28m 卸载，预算紧张时最先淘汰让位给建筑",
        (0.65, 0.65, 0.70, 1.0),  # 浅灰
    ),
    (
        "Foliage",
        "短距植被/半透明 (Foliage)",
        "草木/藤蔓/玻璃：16~28m 外硬消失并直接卸载，保护帧率与显存",
        (0.20, 0.85, 0.30, 1.0),  # 翠绿
    ),
]


# 材质名称中包含这些关键字时，FBX 修复脚本会保留其金属度；其余默认视为非金属
METAL_KEYWORDS = (
    "metal", "iron", "steel", "brass", "copper", "gold", "silver",
    "chrome", "alu", "bronze", "tin", "zinc", "titanium",
)

# 材质或物体名称包含这些关键字时，一键清洗脚本会将其识别为植物（转为 AlphaClip）
FOLIAGE_KEYWORDS = (
    "leaf", "leaves", "foliage", "ivy", "tree", "bush", "plant",
    "fern", "grass", "flower", "vine", "branch", "hedge",
    "cypress", "canopy", "twig", "needle", "pine", "oak", "shrub", "bough", "frond", "crown",
)


def _find_tag_entry(tag_id: str):
    """根据 tag_id 从注册表查找对应配置。"""
    for entry in BEVY_TAG_REGISTRY:
        if entry[0] == tag_id:
            return entry
    return None


def _collect_target_objects(context, include_collection: bool):
    """收集需要打标的对象：选中对象，或当前激活集合下的全部对象。"""
    if include_collection and context.collection:
        return list(context.collection.all_objects)
    return list(context.selected_objects)


def _ensure_solid_object_color_view(context):
    """将当前 3D 视口设为 Solid + Object Color 模式，方便直观查看各物体的角标分类。"""
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "SOLID"
                    space.shading.color_type = "OBJECT"


# ==============================================================================
# 2. Blender 属性组（存储在 Scene 中，控制面板交互参数）
# ==============================================================================
class BevyPipelineSettings(bpy.types.PropertyGroup):
    target_scope: EnumProperty(
        name="作用范围",
        description="选择将角标应用到当前选中物体，还是整个激活 Collection",
        items=[
            ("SELECTED", "选中物体", "仅对当前选中的物体打标"),
            ("COLLECTION", "激活集合", "对当前 Outliner 激活的 Collection 内所有物体打标"),
        ],
        default="SELECTED",
    )
    chunk_name: StringProperty(
        name="Chunk 分块名",
        description="用于引擎流送的区块标识（如 exterior_main, interior, wine）",
        default="main",
    )
    lod_ratios: StringProperty(
        name="LOD 面数比例",
        description="逗号分隔的简化比例（仅 MESH3D_LOD 生效，例如 1.0,0.4,0.15）",
        default="1.0,0.4,0.15",
    )
    lod_dists: StringProperty(
        name="LOD 切换距离",
        description="逗号分隔的距离上限（米），最后一级表示完全剔除距离（例如 18,45,120）",
        default="18,45,120",
    )
    cast_shadows: BoolProperty(
        name="投射实时阴影",
        description="取消勾选后写入 bevy_cast_shadow=False，Meshlet/Mesh3d 将挂载 NotShadowCaster 跳过阴影光栅化（适合高密藤蔓/碎物）",
        default=True,
    )
    cull_dist: FloatProperty(
        name="自定义流送/剔除距离 (m)",
        description="写入 bevy_cull_dist（米）；0 表示跟随流送层级默认距离（如 Landmark 180m / Small 20m / Foliage 18m）",
        default=0.0,
        min=0.0,
        max=500.0,
        precision=1,
    )
    spawn_group: StringProperty(
        name="Gameplay 分组",
        description="用于 GAME_SPAWN 标记点的分组名称",
        default="default",
    )
    export_path: StringProperty(
        name="导出 GLB 路径",
        description="导出 .glb / .gltf 文件的目标路径（支持 // 相对路径）",
        subtype="FILE_PATH",
        default="//scene_tagged.glb",
    )
    export_format: EnumProperty(
        name="导出格式",
        description="默认 GLB 兼容 makemeshlet；若贴图极多且希望零重编码，可切为 GLTF_SEPARATE（同样兼容 makemeshlet）",
        items=[
            ("GLB", "GLB (单文件，默认)", "打包为单个 .glb 文件"),
            ("GLTF_SEPARATE", "glTF Separate (极速分离)", "导出 .gltf + .bin + 原始贴图，跳过贴图重编码"),
        ],
        default="GLB",
    )
    export_image_format: EnumProperty(
        name="贴图编码格式",
        description="默认 AUTO 对原始已打包贴图零重编码直出最快；仅含大尺寸无压缩 PNG 时可改用 JPEG",
        items=[
            ("AUTO", "AUTO (原图直出/推荐)", "原始已打包 JPEG/PNG 零重编码直出（多数场景最快）；仅含大尺寸无压缩 PNG 时可切 JPEG"),
            ("JPEG", "JPEG (有损重编码)", "不透明贴图强制按 JPEG 重编码，带 Alpha 贴图仍用 PNG"),
            ("WEBP", "WebP", "使用 WebP 压缩导出贴图"),
            ("NONE", "NONE (跳过贴图)", "仅导出几何/材质参数，不打包贴图（适合仅重导结构）"),
        ],
        default="AUTO",
    )
    export_image_quality: IntProperty(
        name="贴图压缩质量",
        description="JPEG / WebP 导出质量（60~100，默认 92 兼顾高画质与导出速度）",
        default=92,
        min=60,
        max=100,
    )
    export_static_fast: BoolProperty(
        name="静态极速导出 (关动画/骨骼/切线)",
        description="跳过静态场景不需要的动画、骨骼、形变目标、切线与顶点色扫描，显著加速导出",
        default=True,
    )
    export_apply_modifiers: BoolProperty(
        name="应用修改器",
        description="仅在场景存在未应用修改器时勾选；开启会打散 Mesh 实例化并显著拖慢大场景导出",
        default=False,
    )
    export_visible_only: BoolProperty(
        name="仅导出可见/可渲染物体",
        description="过滤隐藏或关闭渲染图标的备份高模、切割盒与辅助体",
        default=True,
    )
    max_subsurf_level: IntProperty(
        name="细分修改器上限",
        description="限制 SUBSURF 修改器的最高细分级别，避免导出千万面爆炸",
        default=1,
        min=0,
        max=4,
    )
    merge_dist: FloatProperty(
        name="重合点焊接距离",
        description="拓扑净化时合并重合顶点的阈值（米），0 表示不焊接",
        default=0.0001,
        min=0.0,
        max=0.01,
        precision=5,
    )
    auto_create_uv: BoolProperty(
        name="缺失 UV 时自动补投影",
        description="Meshlet 强依赖 UV_0，对缺少 UV 层的网格自动补三平面投影 UV",
        default=True,
    )
    leaf_remove_ratio: FloatProperty(
        name="抽稀删面比例",
        description="要随机剔除的离散叶片比例（0.80 表示删掉 80% 叶片，保留 20%）",
        default=0.80,
        min=0.05,
        max=0.98,
        subtype="FACTOR",
    )
    leaf_keep_scale: FloatProperty(
        name="保留叶片放大倍率",
        description="对保留下来的叶片绕各自质心放大倍率，以补偿抽稀后的视觉蓬松度与外形",
        default=1.35,
        min=0.5,
        max=3.0,
        precision=2,
    )
    leaf_max_island_faces: IntProperty(
        name="单叶片最大面数",
        description="连通多边形数量超过该阈值的块视为连续树干/大枝干，将完整保留不做抽稀与缩放",
        default=32,
        min=1,
        max=1000,
    )
    leaf_random_seed: IntProperty(
        name="抽稀随机种子",
        description="空间分层抽稀的随机数种子，修改可切换保留叶片组合",
        default=42,
        min=0,
    )
    mat_merge_scalar_tol: FloatProperty(
        name="同质材质合并容差",
        description="将贴图通道一致且颜色/粗糙度差异在该容差内的材质合并（减少 Meshlet 全屏 Draw Pass）",
        default=0.08,
        min=0.0,
        max=0.5,
        precision=2,
    )
    mat_merge_ignore_vertex_color: BoolProperty(
        name="合并忽略顶点色混合",
        description="Meshlet 管线暂不保留顶点色，勾选可将仅顶点色节点有差异的同贴图材质合并",
        default=True,
    )
    scene_rescale_factor: FloatProperty(
        name="整场景缩放倍率",
        description="将微缩场景（如 1.36m 沙盘比例）整体放大回真实米制尺寸（只缩放顶层根节点，保留全部父子层级与坐标关系）",
        default=50.0,
        min=0.01,
        max=1000.0,
        precision=2,
    )
    gn_tree_target_tris: IntProperty(
        name="Meshlet 树目标面数",
        description="将 POINTCLOUD / 几何节点植物安全抽稀并实体化为单棵 Meshlet 网格的三角面预算上限（防止数亿面 Realize 爆内存）",
        default=300000,
        min=10000,
        max=2000000,
    )
    gn_tree_scale_boost: FloatProperty(
        name="GN抽稀体积补偿",
        description="按面数预算抽稀节点实例后，适度放大保留枝叶簇尺寸以维持树冠饱满剪影",
        default=1.35,
        min=1.0,
        max=3.0,
        precision=2,
    )
    gn_tree_force_opaque: BoolProperty(
        name="强制不透明材质 (走Meshlet)",
        description="将转换后的植物材质设为纯不透明（断开 Alpha 输入），使 makemeshlet 将其编入静态 Meshlet 簇而非 AlphaMask Mesh3d",
        default=True,
    )
    hlod_group: StringProperty(
        name="HLOD 手动分组",
        description="写入 bevy_hlod_group（空字符串时清除分组并走自动空间网格 HLOD）",
        default="",
    )
    hlod_dist: FloatProperty(
        name="HLOD 切换距离 (m)",
        description="写入 bevy_hlod_dist（米）；0 表示跟随烘焙/运行期全局切换距离（推荐 45m）",
        default=45.0,
        min=0.0,
        max=500.0,
        precision=1,
    )
    hlod_tris: IntProperty(
        name="HLOD 目标面数",
        description="自动合并或生成手工 HLOD 代理草稿时的目标三角面数预算",
        default=4000,
        min=200,
        max=50000,
    )
    hlod_draft_bake_atlas: BoolProperty(
        name="代理草稿重建 Smart UV",
        description="生成手工 HLOD 代理草稿时自动重展轻量 Smart UV，便于后续烘焙 256/512px 图集",
        default=False,
    )
    audit_summary: StringProperty(default="")
    audit_heavy_top: StringProperty(default="")


# ==============================================================================
# 3. 操作算子（Operators）
# ==============================================================================
class BEVY_OT_apply_tag(bpy.types.Operator):
    """为选中物体或集合写入 Bevy 角标及参数"""
    bl_idname = "bevy.apply_tag"
    bl_label = "应用 Bevy 角标"
    bl_options = {"REGISTER", "UNDO"}

    tag_id: StringProperty()

    def execute(self, context):
        entry = _find_tag_entry(self.tag_id)
        if not entry:
            self.report({"ERROR"}, f"未知角标类型: {self.tag_id}")
            return {"CANCELLED"}

        _, label, _, color_rgba, defaults = entry
        settings = context.scene.bevy_pipeline_settings
        use_collection = (settings.target_scope == "COLLECTION")
        targets = _collect_target_objects(context, use_collection)

        if not targets:
            self.report({"WARNING"}, "未选中任何物体或激活集合为空")
            return {"CANCELLED"}

        total = len(targets)
        t_start = time.perf_counter()
        last_log = t_start
        wm = context.window_manager
        wm.progress_begin(0, max(total, 1))
        try:
            for idx, obj in enumerate(targets):
                # 写入核心角标 ID（仅在值变化时写入，避免万级物体触发多余 RNA 脏标记）
                export_tag = "GAME_SPAWN" if self.tag_id in {"VIS_ROOM", "VIS_PORTAL"} else self.tag_id
                if obj.get("bevy_tag") != export_tag:
                    obj["bevy_tag"] = export_tag

                # 写入分块与参数（优先采用注册表默认值，若用户面板有修改则按场景需求覆盖）
                if "bevy_chunk" in defaults:
                    val = settings.chunk_name.strip() or defaults["bevy_chunk"]
                    if obj.get("bevy_chunk") != val:
                        obj["bevy_chunk"] = val
                if "bevy_lod_ratios" in defaults:
                    val = settings.lod_ratios.strip() or defaults["bevy_lod_ratios"]
                    if obj.get("bevy_lod_ratios") != val:
                        obj["bevy_lod_ratios"] = val
                if "bevy_lod_dists" in defaults:
                    val = settings.lod_dists.strip() or defaults["bevy_lod_dists"]
                    if obj.get("bevy_lod_dists") != val:
                        obj["bevy_lod_dists"] = val
                if "bevy_spawn_group" in defaults:
                    val = (
                        defaults["bevy_spawn_group"]
                        if self.tag_id in {"VIS_ROOM", "VIS_PORTAL"}
                        else (settings.spawn_group.strip() or defaults["bevy_spawn_group"])
                    )
                    if obj.get("bevy_spawn_group") != val:
                        obj["bevy_spawn_group"] = val
                if "bevy_hlod_group" in defaults:
                    val = settings.hlod_group.strip() or defaults["bevy_hlod_group"]
                    if obj.get("bevy_hlod_group") != val:
                        obj["bevy_hlod_group"] = val
                    if settings.hlod_dist > 0.0:
                        obj["bevy_hlod_dist"] = float(settings.hlod_dist)
                if self.tag_id not in {"GAME_SPAWN", "GAME_COLLIDER", "VIS_ROOM", "VIS_PORTAL"}:
                    if settings.cast_shadows:
                        if "bevy_cast_shadow" in obj:
                            del obj["bevy_cast_shadow"]
                    elif obj.get("bevy_cast_shadow") is not False:
                        obj["bevy_cast_shadow"] = False

                # 设置 Solid 视图颜色，便于无材质着色器编译环境下可视化检查分类结果
                cur_col = obj.color
                if any(abs(cur_col[i] - color_rgba[i]) > 1e-4 for i in range(4)):
                    obj.color = color_rgba

                if total >= 200 and (idx & 63) == 63:
                    wm.progress_update(idx + 1)
                    now = time.perf_counter()
                    if now - last_log >= 0.5:
                        last_log = now
                        print(
                            f"[BevyPipeline] 批量打标 [{label}]: {idx + 1}/{total} ({(idx + 1) * 100.0 / total:.1f}%)",
                            flush=True,
                        )
        finally:
            wm.progress_end()

        _ensure_solid_object_color_view(context)
        self.report({"INFO"}, f"已为 {len(targets)} 个物体打标为 [{label}]")
        return {"FINISHED"}


class BEVY_OT_clear_tag(bpy.types.Operator):
    """清除选中物体上的 Bevy 角标属性并恢复默认颜色"""
    bl_idname = "bevy.clear_tag"
    bl_label = "清除 Bevy 角标"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        keys = (
            "bevy_tag",
            "bevy_chunk",
            "bevy_lod_ratios",
            "bevy_lod_dists",
            "bevy_spawn_group",
            "bevy_cast_shadow",
            "bevy_vlm_shadow",
            "bevy_vlm_occluder_only",
            "bevy_foliage",
            "bevy_stream_tier",
            "bevy_cull_dist",
        )
        count = 0
        for obj in targets:
            for k in keys:
                if k in obj:
                    del obj[k]
            obj.color = (1.0, 1.0, 1.0, 1.0)
            count += 1
        self.report({"INFO"}, f"已清除 {count} 个物体的 Bevy 角标")
        return {"FINISHED"}


class BEVY_OT_select_by_tag(bpy.types.Operator):
    """选中场景中所有带指定角标的物体（用于检查是否漏标）"""
    bl_idname = "bevy.select_by_tag"
    bl_label = "按角标筛选选中"
    bl_options = {"REGISTER", "UNDO"}

    tag_id: StringProperty()

    def execute(self, context):
        bpy.ops.object.select_all(action="DESELECT")
        matched = 0
        for obj in context.scene.objects:
            if obj.get("bevy_tag") == self.tag_id:
                obj.select_set(True)
                matched += 1
        self.report({"INFO"}, f"已选中 {matched} 个角标为 {self.tag_id} 的物体")
        return {"FINISHED"}


def _mat_is_alpha_blend(mat) -> bool:
    """检测材质是否会以 glTF AlphaMode::Blend 导出（易触发 Transparent Pass 过绘）。"""
    if not mat:
        return False
    blend_method = getattr(mat, "blend_method", None)
    if blend_method == "BLEND":
        return True
    surface_method = getattr(mat, "surface_render_method", None)
    if surface_method == "BLENDED":
        return True
    return False


class BEVY_OT_fix_fbx_materials(bpy.types.Operator):
    """清洗 FBX 导入材质：修复非金属物体的错误金属度，并将植物/MESH3D_LOD材质设为 AlphaClip"""
    bl_idname = "bevy.fix_fbx_materials"
    bl_label = "一键清洗 FBX 材质 (金属度 + 植物AlphaClip)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        fixed_metallic = 0
        fixed_foliage = 0

        # 收集被标为 MESH3D_LOD 或物体名命中植物关键字的材质，避免材质命名不含关键字时漏洗
        foliage_mat_ptrs = set()
        for obj in context.scene.objects:
            if obj.type != "MESH":
                continue
            obj_is_foliage = (
                obj.get("bevy_tag") == "MESH3D_LOD"
                or any(kw in obj.name.lower() for kw in FOLIAGE_KEYWORDS)
            )
            if obj_is_foliage:
                for slot in obj.material_slots:
                    if slot.material:
                        foliage_mat_ptrs.add(slot.material.as_pointer())

        for mat in bpy.data.materials:
            if not mat.use_nodes or not mat.node_tree:
                continue

            mat_name_lower = mat.name.lower()
            is_metal = any(kw in mat_name_lower for kw in METAL_KEYWORDS)
            is_foliage = (
                any(kw in mat_name_lower for kw in FOLIAGE_KEYWORDS)
                or mat.as_pointer() in foliage_mat_ptrs
            )

            # 查找 Principled BSDF 节点调整 Metallic 与 Alpha
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    metallic_input = node.inputs.get("Metallic")
                    if metallic_input and not is_metal and not metallic_input.is_linked:
                        if metallic_input.default_value > 0.0:
                            metallic_input.default_value = 0.0
                            fixed_metallic += 1
                    if is_foliage:
                        alpha_input = node.inputs.get("Alpha")
                        if alpha_input and not alpha_input.is_linked and alpha_input.default_value < 0.99:
                            alpha_input.default_value = 1.0

            # 兼容 Blender 3.x/4.x 的 Alpha Clip 与 Blender 4.2+ EEVEE Next surface_render_method
            if is_foliage:
                changed = False
                if hasattr(mat, "blend_method") and mat.blend_method in {"BLEND", "HASHED"}:
                    mat.blend_method = "CLIP"
                    if hasattr(mat, "alpha_threshold"):
                        mat.alpha_threshold = 0.5
                    changed = True
                if hasattr(mat, "surface_render_method") and mat.surface_render_method == "BLENDED":
                    mat.surface_render_method = "DITHERED"
                    changed = True
                if changed:
                    fixed_foliage += 1

        self.report(
            {"INFO"},
            f"材质清洗完成：修复 {fixed_metallic} 个非金属度，转换 {fixed_foliage} 个植物 AlphaClip",
        )
        return {"FINISHED"}


class BEVY_OT_set_cast_shadow(bpy.types.Operator):
    """批量开启或关闭选中物体/集合的实时阴影投射 (bevy_cast_shadow)"""
    bl_idname = "bevy.set_cast_shadow"
    bl_label = "设置实时阴影投射"
    bl_options = {"REGISTER", "UNDO"}

    enable_shadow: BoolProperty(default=True)

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            self.report({"WARNING"}, "未选中任何物体或激活集合为空")
            return {"CANCELLED"}
        count = 0
        for obj in targets:
            if obj.type != "MESH":
                continue
            if self.enable_shadow:
                if "bevy_cast_shadow" in obj:
                    del obj["bevy_cast_shadow"]
            else:
                obj["bevy_cast_shadow"] = False
            count += 1
        state = "开启" if self.enable_shadow else "关闭(NotShadowCaster)"
        self.report({"INFO"}, f"已为 {count} 个网格 {state} 实时阴影投射")
        return {"FINISHED"}


class BEVY_OT_set_vlm_shadow(bpy.types.Operator):
    """设置选中物体是否参与离线 VLM 静态阴影烘焙（动态植被/可砍树请关闭，避免地面留下永久树影）"""
    bl_idname = "bevy.set_vlm_shadow"
    bl_label = "设置 VLM 烘焙阴影参与"
    bl_options = {"REGISTER", "UNDO"}

    enable_vlm_shadow: BoolProperty(default=True)

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            self.report({"WARNING"}, "未选中任何物体或激活集合为空")
            return {"CANCELLED"}
        count = 0
        for obj in targets:
            if obj.type != "MESH":
                continue
            if self.enable_vlm_shadow:
                if "bevy_vlm_shadow" in obj:
                    del obj["bevy_vlm_shadow"]
            else:
                obj["bevy_vlm_shadow"] = False
            count += 1
        state = "参与 (静态)" if self.enable_vlm_shadow else "跳过 (动态植被)"
        self.report({"INFO"}, f"已为 {count} 个网格设置 VLM 烘焙阴影: {state}")
        return {"FINISHED"}


class BEVY_OT_set_vlm_occluder_only(bpy.types.Operator):
    """设置选中物体仅向地面/建筑投射 VLM 阴影而不为其自身表面分配 VLM 砖块（适合纯几何 Meshlet 树冠）"""
    bl_idname = "bevy.set_vlm_occluder_only"
    bl_label = "设置 VLM 只投影不铺砖"
    bl_options = {"REGISTER", "UNDO"}

    occluder_only: BoolProperty(default=True)

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            self.report({"WARNING"}, "未选中任何物体或激活集合为空")
            return {"CANCELLED"}
        count = 0
        for obj in targets:
            if obj.type != "MESH":
                continue
            if self.occluder_only:
                obj["bevy_vlm_occluder_only"] = True
            elif "bevy_vlm_occluder_only" in obj:
                del obj["bevy_vlm_occluder_only"]
            count += 1
        state = "仅投影不铺砖 (occluder_only)" if self.occluder_only else "正常铺砖烘焙"
        self.report({"INFO"}, f"已为 {count} 个网格设置 VLM 模式: {state}")
        return {"FINISHED"}


class BEVY_OT_set_foliage_meshlet(bpy.types.Operator):
    """标记选中物体启用植被离散叶片 Meshlet 构建模式（空间邻近聚类 + sloppy 远景 LOD）"""
    bl_idname = "bevy.set_foliage_meshlet"
    bl_label = "设置植物 Meshlet 简化模式"
    bl_options = {"REGISTER", "UNDO"}

    enable_foliage: BoolProperty(default=True)

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            self.report({"WARNING"}, "未选中任何物体或激活集合为空")
            return {"CANCELLED"}
        count = 0
        for obj in targets:
            if obj.type != "MESH":
                continue
            if self.enable_foliage:
                obj["bevy_foliage"] = True
            elif "bevy_foliage" in obj:
                del obj["bevy_foliage"]
            count += 1
        state = "启用 (离散叶片简化)" if self.enable_foliage else "关闭 (标准拓扑)"
        self.report({"INFO"}, f"已为 {count} 个网格设置植物 Meshlet 模式: {state}")
        return {"FINISHED"}


class BEVY_OT_disable_foliage_shadows(bpy.types.Operator):
    """自动为所有 MESH3D_LOD 或植物关键词物体关闭实时阴影投射，大幅降低 Meshlet 阴影 Pass 耗时"""
    bl_idname = "bevy.disable_foliage_shadows"
    bl_label = "高密植物一键关闭阴影 (NotShadowCaster)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        count = 0
        for obj in context.scene.objects:
            if obj.type != "MESH":
                continue
            is_foliage = (
                obj.get("bevy_tag") == "MESH3D_LOD"
                or any(kw in obj.name.lower() for kw in FOLIAGE_KEYWORDS)
            )
            if is_foliage:
                obj["bevy_cast_shadow"] = False
                count += 1
        self.report({"INFO"}, f"已为 {count} 个植物/LOD 网格写入 bevy_cast_shadow=False")
        return {"FINISHED"}


def _world_aabb_diagonal(obj) -> float:
    """计算物体在世界空间下的包围盒对角线长度（米）。"""
    if obj.type != "MESH" or not getattr(obj, "bound_box", None):
        return 0.0
    mw = obj.matrix_world
    pts = [mw @ Vector(corner) for corner in obj.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    return math.sqrt(
        (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2
    )


def _find_stream_tier_color(tier_id: str):
    for tid, _label, _desc, color in BEVY_STREAM_TIER_REGISTRY:
        if tid == tier_id:
            return color
    return (1.0, 1.0, 1.0, 1.0)


class BEVY_OT_set_stream_tier(bpy.types.Operator):
    """为选中物体或集合（支持空物体父节点继承）设置 Bevy 运行期流送层级"""
    bl_idname = "bevy.set_stream_tier"
    bl_label = "设置 Bevy 流送层级"
    bl_options = {"REGISTER", "UNDO"}

    tier_id: StringProperty()

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            self.report({"WARNING"}, "未选中任何物体或激活集合为空")
            return {"CANCELLED"}

        color_rgba = _find_stream_tier_color(self.tier_id)
        count = 0
        for obj in targets:
            if obj.get("bevy_stream_tier") != self.tier_id:
                obj["bevy_stream_tier"] = self.tier_id
            if settings.cull_dist > 0.0:
                obj["bevy_cull_dist"] = float(settings.cull_dist)
            elif "bevy_cull_dist" in obj and self.tier_id == "AUTO":
                del obj["bevy_cull_dist"]

            # 植被/半透明短距层级同时为 MESH3D_LOD/TRANS 收紧默认 LOD 剔除距离
            if self.tier_id == "Foliage":
                tag = obj.get("bevy_tag")
                diag = _world_aabb_diagonal(obj)
                if tag == "MESH3D_TRANS":
                    obj["bevy_lod_dists"] = "16"
                elif tag == "MESH3D_LOD":
                    obj["bevy_lod_dists"] = "12,22,28" if diag >= 3.0 else "8,14,18"

            obj.color = color_rgba
            count += 1

        _ensure_solid_object_color_view(context)
        self.report({"INFO"}, f"已为 {count} 个物体设置流送层级 [{self.tier_id}]（已切换 Solid 颜色预览）")
        return {"FINISHED"}


class BEVY_OT_select_by_stream_tier(bpy.types.Operator):
    """选中场景中所有带指定 bevy_stream_tier 的物体"""
    bl_idname = "bevy.select_by_stream_tier"
    bl_label = "按流送层级筛选选中"
    bl_options = {"REGISTER", "UNDO"}

    tier_id: StringProperty()

    def execute(self, context):
        bpy.ops.object.select_all(action="DESELECT")
        matched = 0
        for obj in context.scene.objects:
            if obj.get("bevy_stream_tier") == self.tier_id:
                obj.select_set(True)
                matched += 1
        self.report({"INFO"}, f"已选中 {matched} 个流送层级为 {self.tier_id} 的物体")
        return {"FINISHED"}


class BEVY_OT_auto_assign_stream_tiers(bpy.types.Operator):
    """按世界包围盒尺寸与植被/半透明特征一键自动分配 5 级流送标签并着色预览"""
    bl_idname = "bevy.auto_assign_stream_tiers"
    bl_label = "按尺寸自动分配流送层级"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            targets = list(context.scene.objects)

        counts = {tid: 0 for tid, _, _, _ in BEVY_STREAM_TIER_REGISTRY}
        for obj in targets:
            if obj.type != "MESH":
                continue
            tag = obj.get("bevy_tag", "")
            if tag in {"GAME_SPAWN", "GAME_COLLIDER", "VIS_ROOM", "VIS_PORTAL"}:
                continue

            name_lower = obj.name.lower()
            is_fol = (
                tag in {"MESH3D_LOD", "MESH3D_TRANS"}
                or bool(obj.get("bevy_foliage", False))
                or any(kw in name_lower for kw in FOLIAGE_KEYWORDS)
            )
            diag = _world_aabb_diagonal(obj)
            if is_fol:
                tier_id = "Foliage"
                if tag == "MESH3D_TRANS":
                    obj["bevy_lod_dists"] = "16"
                elif tag == "MESH3D_LOD":
                    obj["bevy_lod_dists"] = "12,22,28" if diag >= 3.0 else "8,14,18"
            elif diag >= 10.0:
                tier_id = "Landmark"
            elif diag >= 4.0:
                tier_id = "Architecture"
            elif diag >= 1.5:
                tier_id = "Prop"
            else:
                tier_id = "Small"

            obj["bevy_stream_tier"] = tier_id
            obj.color = _find_stream_tier_color(tier_id)
            counts[tier_id] += 1

        _ensure_solid_object_color_view(context)
        summary = ", ".join(f"{k}:{v}" for k, v in counts.items())
        self.report({"INFO"}, f"自动分层完成 ({summary})")
        return {"FINISHED"}


class BEVY_OT_set_hlod_group(bpy.types.Operator):
    """为选中物体或集合设置/清除手动 HLOD 分组（空串则退回自动网格 HLOD）"""
    bl_idname = "bevy.set_hlod_group"
    bl_label = "应用 HLOD 分组"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            self.report({"WARNING"}, "未选中任何物体或激活集合为空")
            return {"CANCELLED"}

        grp = settings.hlod_group.strip()
        updated = 0
        for obj in targets:
            if not grp:
                for key in ("bevy_hlod_group", "bevy_hlod_dist", "bevy_hlod_tris"):
                    if key in obj:
                        del obj[key]
                updated += 1
                continue

            obj["bevy_hlod_group"] = grp
            if settings.hlod_dist > 0.0:
                obj["bevy_hlod_dist"] = float(settings.hlod_dist)
            elif "bevy_hlod_dist" in obj:
                del obj["bevy_hlod_dist"]
            if settings.hlod_tris > 0:
                obj["bevy_hlod_tris"] = int(settings.hlod_tris)
            updated += 1

        msg = (
            f"已清除 {updated} 个物体的手动 HLOD 分组（回退自动网格）"
            if not grp
            else f"已将 {updated} 个物体绑定至 HLOD 分组 '{grp}' (dist={settings.hlod_dist:.0f}m, tris={settings.hlod_tris})"
        )
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class BEVY_OT_set_hlod_exclude(bpy.types.Operator):
    """切换物体是否被排除出 HLOD 合并（如动态门、室内小件）"""
    bl_idname = "bevy.set_hlod_exclude"
    bl_label = "切换 HLOD 排除状态"
    bl_options = {"REGISTER", "UNDO"}

    exclude: BoolProperty(default=True)

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            self.report({"WARNING"}, "未选中任何物体或激活集合为空")
            return {"CANCELLED"}
        for obj in targets:
            if self.exclude:
                obj["bevy_hlod_exclude"] = True
            elif "bevy_hlod_exclude" in obj:
                del obj["bevy_hlod_exclude"]
        self.report(
            {"INFO"},
            f"已将 {len(targets)} 个物体设为 {'排除出 HLOD' if self.exclude else '允许参与 HLOD'}",
        )
        return {"FINISHED"}


class BEVY_OT_select_by_hlod_group(bpy.types.Operator):
    """按当前 HLOD 分组名称一键选中同组建筑与代理"""
    bl_idname = "bevy.select_by_hlod_group"
    bl_label = "选中同 HLOD 分组物体"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        grp = settings.hlod_group.strip()
        if not grp:
            self.report({"WARNING"}, "请先填写 HLOD 手动分组名称")
            return {"CANCELLED"}
        bpy.ops.object.select_all(action="DESELECT")
        matched = 0
        for obj in context.scene.objects:
            if obj.get("bevy_hlod_group") == grp:
                obj.select_set(True)
                matched += 1
        self.report({"INFO"}, f"已选中 HLOD 分组 '{grp}' 下的 {matched} 个物体")
        return {"FINISHED"}


class BEVY_OT_generate_hlod_proxy_draft(bpy.types.Operator):
    """非破坏性复制选中建筑网格并塌陷合并为手工 HLOD 远景代理草稿（自动打标 HLOD_PROXY）"""
    bl_idname = "bevy.generate_hlod_proxy_draft"
    bl_label = "生成手工 HLOD 代理草稿"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = [
            obj
            for obj in _collect_target_objects(context, settings.target_scope == "COLLECTION")
            if obj.type == "MESH"
            and obj.data
            and obj.get("bevy_tag") not in {"HLOD_PROXY", "GAME_SPAWN", "GAME_COLLIDER", "VIS_ROOM", "VIS_PORTAL"}
        ]
        if not targets:
            self.report({"WARNING"}, "请先选中至少一个要制作 HLOD 代理的静态建筑网格")
            return {"CANCELLED"}

        grp = settings.hlod_group.strip() or "hlod_group_01"
        settings.hlod_group = grp
        target_tris = max(200, int(settings.hlod_tris))

        col = bpy.data.collections.get("HLOD_Proxies")
        if col is None:
            col = bpy.data.collections.new("HLOD_Proxies")
            context.scene.collection.children.link(col)

        copies = []
        src_tris_total = 0
        for src in targets:
            src["bevy_hlod_group"] = grp
            if settings.hlod_dist > 0.0:
                src["bevy_hlod_dist"] = float(settings.hlod_dist)
            src_tris_total += _estimate_obj_tris(src)

            dup = src.copy()
            dup.data = src.data.copy()
            dup.matrix_world = src.matrix_world.copy()
            col.objects.link(dup)
            copies.append(dup)

        bpy.ops.object.select_all(action="DESELECT")
        for c in copies:
            c.select_set(True)
        context.view_layer.objects.active = copies[0]

        if len(copies) > 1:
            bpy.ops.object.join()
        proxy_obj = context.view_layer.objects.active
        proxy_obj.name = f"HLOD_Proxy_{grp}"
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

        cur_tris = _estimate_obj_tris(proxy_obj)
        if cur_tris > target_tris and cur_tris > 0:
            dec = proxy_obj.modifiers.new(name="HLOD_Decimate", type="DECIMATE")
            dec.decimate_type = "COLLAPSE"
            dec.ratio = max(0.01, min(1.0, float(target_tris) / float(cur_tris)))
            try:
                bpy.ops.object.modifier_apply(modifier=dec.name)
            except Exception as exc:
                print(f"[BevyPipeline] HLOD Decimate 应用失败，保留修改器: {exc}", flush=True)

        if settings.hlod_draft_bake_atlas and proxy_obj.data:
            try:
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
                bpy.ops.object.mode_set(mode="OBJECT")
            except Exception as exc:
                try:
                    bpy.ops.object.mode_set(mode="OBJECT")
                except Exception:
                    pass
                print(f"[BevyPipeline] HLOD Smart UV 展平跳过: {exc}", flush=True)

        proxy_obj["bevy_tag"] = "HLOD_PROXY"
        proxy_obj["bevy_hlod_group"] = grp
        if settings.hlod_dist > 0.0:
            proxy_obj["bevy_hlod_dist"] = float(settings.hlod_dist)
        proxy_obj["bevy_cast_shadow"] = False
        proxy_obj.color = (0.45, 0.30, 0.95, 1.0)

        final_tris = _estimate_obj_tris(proxy_obj)
        _ensure_solid_object_color_view(context)
        self.report(
            {"INFO"},
            f"已生成手工 HLOD 代理 '{proxy_obj.name}' ({src_tris_total:,} -> {final_tris:,} tris, 组={grp})",
        )
        return {"FINISHED"}


def _is_object_exportable(obj, visible_only: bool) -> bool:
    """判断物体在导出过滤下是否保留。"""
    if not visible_only:
        return True
    if obj.hide_render:
        return False
    try:
        return bool(obj.visible_get())
    except Exception:
        return not obj.hide_viewport


def _estimate_obj_tris(obj) -> int:
    """O(1) 估算物体三角面数（含 SUBSURF 倍率，无需触发 Python 逐面遍历）。"""
    if obj.type != "MESH" or not obj.data:
        return 0
    mesh = obj.data
    base_tris = max(0, len(mesh.loops) - 2 * len(mesh.polygons))
    mult = 1
    for mod in obj.modifiers:
        if mod.type == "SUBSURF" and (mod.show_render or mod.show_viewport):
            lvl = max(0, getattr(mod, "render_levels", getattr(mod, "levels", 0)))
            mult *= 4 ** min(lvl, 4)
    return base_tris * mult


def _material_has_gltf_risk(mat) -> bool:
    """检查材质是否包含 glTF 导出可能丢失的节点结构（如无有效 Principled BSDF 或纯程序节点）。"""
    if not mat:
        return False
    if not mat.use_nodes or not mat.node_tree:
        return False
    nodes = mat.node_tree.nodes
    has_principled = any(n.type == "BSDF_PRINCIPLED" for n in nodes)
    if not has_principled:
        return True
    has_procedural = any(
        n.type in {"TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "MIX_SHADER"}
        for n in nodes
    )
    has_image = any(n.type == "TEX_IMAGE" for n in nodes)
    return has_procedural and not has_image


def _mesh_has_degenerate_polys(mesh) -> bool:
    """用底层 C 数组快速检测网格是否存在零面积退化多边形。"""
    poly_count = len(mesh.polygons)
    if poly_count == 0:
        return False
    areas = array.array("f", [0.0]) * poly_count
    mesh.polygons.foreach_get("area", areas)
    return min(areas) <= 1e-8


def _obj_has_bad_scale(obj) -> bool:
    """检查物体是否存在零缩放、负缩放（镜像）、非均匀缩放或放大 Meshlet 量化误差的极端缩放。"""
    sx, sy, sz = obj.scale.x, obj.scale.y, obj.scale.z
    ax, ay, az = abs(sx), abs(sy), abs(sz)
    if min(ax, ay, az) < 1e-4:
        return True
    if (sx * sy * sz) < 0.0:
        return True
    max_s = max(ax, ay, az)
    min_s = min(ax, ay, az)
    if max(abs(sx - sy), abs(sy - sz), abs(sx - sz)) > 1e-3 * max(1.0, max_s):
        return True
    if max_s > 1.5 or min_s < 0.5:
        return True
    return False


def _collect_audit_issues(context, visible_only: bool, max_subsurf: int):
    """扫描当前场景并返回体检统计与按问题分类的物体集合。"""
    from mathutils import Vector

    issues = {
        "HEAVY_SUBSURF": [],
        "BAD_MATERIAL": [],
        "MISSING_UV": [],
        "BAD_SCALE": [],
        "DEGENERATE_MESH": [],
        "ZERO_OR_AREA_LIGHT": [],
        "ALPHA_BLEND": [],
        "HIGH_POLY_FOLIAGE": [],
        "POINTCLOUD_GN": [],
    }
    mesh_deg_cache = {}
    mat_risk_cache = {}
    unique_export_mats = set()
    heavy_list = []
    hidden_skipped = 0
    total_est_tris = 0
    foliage_est_tris = 0
    export_mesh_count = 0
    vis_room_count = 0
    vis_portal_count = 0
    hlod_proxy_count = 0
    hlod_groups = set()
    bbox_min = Vector((1e9, 1e9, 1e9))
    bbox_max = Vector((-1e9, -1e9, -1e9))
    has_bbox = False

    for obj in context.scene.objects:
        if not _is_object_exportable(obj, visible_only):
            hidden_skipped += 1
            continue

        tag = obj.get("bevy_tag", "")
        sg = str(obj.get("bevy_spawn_group", "")).upper()
        if tag == "VIS_ROOM" or (tag == "GAME_SPAWN" and sg == "VIS_ROOM"):
            vis_room_count += 1
        elif tag == "VIS_PORTAL" or (tag == "GAME_SPAWN" and sg == "VIS_PORTAL"):
            vis_portal_count += 1
        elif tag == "HLOD_PROXY":
            hlod_proxy_count += 1
        hg = str(obj.get("bevy_hlod_group", "")).strip()
        if hg:
            hlod_groups.add(hg)

        if obj.type == "POINTCLOUD" or (
            obj.type == "MESH"
            and obj.modifiers
            and any(m.type == "NODES" and (m.show_viewport or m.show_render) for m in obj.modifiers)
        ):
            issues["POINTCLOUD_GN"].append(obj)

        if obj.type == "LIGHT" and obj.data:
            if obj.data.type == "AREA" or obj.data.energy <= 0.01:
                issues["ZERO_OR_AREA_LIGHT"].append(obj)
            continue

        if obj.type != "MESH" or not obj.data:
            continue

        export_mesh_count += 1
        mesh = obj.data
        if len(mesh.vertices) > 0:
            has_bbox = True
            mw = obj.matrix_world
            for corner in obj.bound_box:
                wc = mw @ Vector(corner)
                bbox_min.x = min(bbox_min.x, wc.x)
                bbox_min.y = min(bbox_min.y, wc.y)
                bbox_min.z = min(bbox_min.z, wc.z)
                bbox_max.x = max(bbox_max.x, wc.x)
                bbox_max.y = max(bbox_max.y, wc.y)
                bbox_max.z = max(bbox_max.z, wc.z)
        est_tris = _estimate_obj_tris(obj)
        total_est_tris += est_tris
        heavy_list.append((est_tris, obj.name))

        # 1. 高倍细分修改器
        if any(
            m.type == "SUBSURF"
            and max(getattr(m, "levels", 0), getattr(m, "render_levels", 0)) > max_subsurf
            for m in obj.modifiers
        ):
            issues["HEAVY_SUBSURF"].append(obj)

        # 2. 缺失 UV
        if not mesh.uv_layers:
            issues["MISSING_UV"].append(obj)

        # 3. 异常缩放
        if _obj_has_bad_scale(obj):
            issues["BAD_SCALE"].append(obj)

        # 4. 零面积退化面（按 Mesh ID 缓存）
        m_ptr = mesh.as_pointer()
        if m_ptr not in mesh_deg_cache:
            mesh_deg_cache[m_ptr] = _mesh_has_degenerate_polys(mesh)
        if mesh_deg_cache[m_ptr]:
            issues["DEGENERATE_MESH"].append(obj)

        # 5. 非 glTF 兼容材质风险 & AlphaBlend 过绘陷阱检测
        obj_bad_mat = False
        obj_has_alpha_blend = False
        for slot in obj.material_slots:
            mat = slot.material
            if not mat:
                continue
            unique_export_mats.add(mat.name)
            mp = mat.as_pointer()
            if mp not in mat_risk_cache:
                mat_risk_cache[mp] = _material_has_gltf_risk(mat)
            if mat_risk_cache[mp]:
                obj_bad_mat = True
            if _mat_is_alpha_blend(mat):
                obj_has_alpha_blend = True
        if obj_bad_mat:
            issues["BAD_MATERIAL"].append(obj)
        if obj_has_alpha_blend:
            issues["ALPHA_BLEND"].append(obj)

        # 6. 高面数植物检测（提示先用离散叶片抽稀或关闭实时阴影）
        is_foliage_obj = (
            obj.get("bevy_tag") == "MESH3D_LOD"
            or any(kw in obj.name.lower() for kw in FOLIAGE_KEYWORDS)
        )
        if is_foliage_obj:
            foliage_est_tris += est_tris
        if is_foliage_obj and est_tris > 100_000:
            issues["HIGH_POLY_FOLIAGE"].append(obj)

    heavy_list.sort(key=lambda item: item[0], reverse=True)
    world_extent = (
        (
            max(0.0, bbox_max.x - bbox_min.x),
            max(0.0, bbox_max.y - bbox_min.y),
            max(0.0, bbox_max.z - bbox_min.z),
        )
        if has_bbox
        else (0.0, 0.0, 0.0)
    )
    return {
        "export_mesh_count": export_mesh_count,
        "hidden_skipped": hidden_skipped,
        "total_est_tris": total_est_tris,
        "foliage_est_tris": foliage_est_tris,
        "unique_mats": len(unique_export_mats),
        "vis_room_count": vis_room_count,
        "vis_portal_count": vis_portal_count,
        "hlod_group_count": len(hlod_groups),
        "hlod_proxy_count": hlod_proxy_count,
        "world_extent": world_extent,
        "heavy_top5": heavy_list[:5],
        "issues": issues,
    }


class BEVY_OT_audit_scene(bpy.types.Operator):
    """扫描场景潜在的非游戏资产陷阱，并在面板输出诊断报告"""
    bl_idname = "bevy.audit_scene"
    bl_label = "场景体检 (导出前诊断)"

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        report = _collect_audit_issues(
            context, settings.export_visible_only, settings.max_subsurf_level
        )
        issues = report["issues"]
        ex, ey, ez = report["world_extent"]
        max_dim = max(ex, ey, ez)
        scale_warn = (
            f" | [!] 微缩警告: 场景总跨度仅 {max_dim:.2f}m"
            if report["export_mesh_count"] > 0 and 0.0 < max_dim < 3.0
            else f" | 世界尺寸: {ex:.1f}x{ey:.1f}x{ez:.1f}m"
        )
        budget_alerts = []
        if report["unique_mats"] > 250:
            budget_alerts.append(f"材质超250({report['unique_mats']},需合并)")
        if report["foliage_est_tris"] > 250_000:
            budget_alerts.append(f"植物面数超250K({report['foliage_est_tris']:,})")
        if max_dim > 80.0 and report["vis_room_count"] == 0:
            budget_alerts.append("大场景未设VIS_ROOM/PORTAL")
        alert_str = " | ".join(budget_alerts) if budget_alerts else "通过8cx/16G预算红线"
        lines = [
            f"网格: {report['export_mesh_count']} (过滤隐藏 {report['hidden_skipped']}) | 面数: {report['total_est_tris']:,} | 材质: {report['unique_mats']}{scale_warn}",
            f"8cx/16G立项检查: {alert_str}",
            f"HLOD组: {report['hlod_group_count']} | 手工Proxy: {report['hlod_proxy_count']} | 室内盒/门洞: {report['vis_room_count']}/{report['vis_portal_count']} | 植物总面: {report['foliage_est_tris']:,}",
            f"高细分(>L{settings.max_subsurf_level}): {len(issues['HEAVY_SUBSURF'])} | 材质风险: {len(issues['BAD_MATERIAL'])} | AlphaBlend: {len(issues['ALPHA_BLEND'])} | 点云/GN: {len(issues['POINTCLOUD_GN'])}",
            f"缺UV: {len(issues['MISSING_UV'])} | 退化面: {len(issues['DEGENERATE_MESH'])} | 高面植物: {len(issues['HIGH_POLY_FOLIAGE'])} | 异常缩放: {len(issues['BAD_SCALE'])} | 问题灯: {len(issues['ZERO_OR_AREA_LIGHT'])}",
        ]
        settings.audit_summary = "\n".join(lines)
        if report["heavy_top5"]:
            top_str = ", ".join(f"{n}({t:,})" for t, n in report["heavy_top5"][:3])
            settings.audit_heavy_top = f"最重Top3: {top_str}"
        else:
            settings.audit_heavy_top = ""

        self.report({"INFO"}, "场景体检完成，详情已更新至面板诊断区")
        return {"FINISHED"}


class BEVY_OT_select_audit_issue(bpy.types.Operator):
    """在 3D 视口选中指定体检问题分类下的所有物体"""
    bl_idname = "bevy.select_audit_issue"
    bl_label = "选中该类问题物体"
    bl_options = {"REGISTER", "UNDO"}

    issue_kind: StringProperty()

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        report = _collect_audit_issues(
            context, settings.export_visible_only, settings.max_subsurf_level
        )
        matched = report["issues"].get(self.issue_kind, [])
        bpy.ops.object.select_all(action="DESELECT")
        for obj in matched:
            try:
                obj.select_set(True)
            except Exception:
                pass
        if matched:
            context.view_layer.objects.active = matched[0]
        self.report({"INFO"}, f"已选中 {len(matched)} 个 [{self.issue_kind}] 问题对象")
        return {"FINISHED"}


class BEVY_OT_clamp_subsurf(bpy.types.Operator):
    """一键将 SUBSURF 细分修改器级别压低至上限以下，防止千万面爆炸"""
    bl_idname = "bevy.clamp_subsurf"
    bl_label = "限制高倍细分修改器"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        limit = settings.max_subsurf_level
        targets = (
            list(context.selected_objects)
            if context.selected_objects
            else list(context.scene.objects)
        )
        clamped = 0
        for obj in targets:
            for mod in obj.modifiers:
                if mod.type == "SUBSURF":
                    changed = False
                    if mod.levels > limit:
                        mod.levels = limit
                        changed = True
                    if mod.render_levels > limit:
                        mod.render_levels = limit
                        changed = True
                    if changed:
                        clamped += 1
        self.report({"INFO"}, f"已将 {clamped} 个 SUBSURF 修改器限制为 <= {limit}")
        return {"FINISHED"}


class BEVY_OT_clean_topology(bpy.types.Operator):
    """用 bmesh 净化拓扑：清理零面积退化面、焊接重合点、删孤立点并按需补投影 UV"""
    bl_idname = "bevy.clean_topology"
    bl_label = "一键网格拓扑净化 (防退化崩+补UV)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            self.report({"WARNING"}, "未选中任何物体或激活集合为空（可全选或切换作用范围）")
            return {"CANCELLED"}

        processed_meshes = set()
        cleaned_meshes = 0
        skipped_clean_meshes = 0
        removed_deg_faces = 0
        removed_loose_verts = 0
        added_uvs = 0

        total_targets = len(targets)
        last_log = time.perf_counter()
        wm = context.window_manager
        wm.progress_begin(0, max(total_targets, 1))
        try:
            for t_idx, obj in enumerate(targets):
                if obj.type != "MESH" or not obj.data:
                    continue
                mesh = obj.data
                m_ptr = mesh.as_pointer()
                if m_ptr in processed_meshes:
                    continue
                processed_meshes.add(m_ptr)

                if total_targets >= 50:
                    now = time.perf_counter()
                    if now - last_log >= 0.5:
                        last_log = now
                        wm.progress_update(t_idx + 1)
                        print(
                            f"[BevyPipeline] 拓扑净化进度: {t_idx + 1}/{total_targets} (已处理 {cleaned_meshes}, 跳过 {skipped_clean_meshes})",
                            flush=True,
                        )

                # 快速跳过路径：未开启焊点、UV 已存在且 C 层检测无零面积退化面时，无需构造 bmesh
                if (
                    settings.merge_dist <= 0.0
                    and (not settings.auto_create_uv or len(mesh.uv_layers) > 0)
                    and not _mesh_has_degenerate_polys(mesh)
                ):
                    skipped_clean_meshes += 1
                    continue

                bm = bmesh.new()
                try:
                    bm.from_mesh(mesh)
                    # 1. 删除零面积退化面
                    deg_faces = [f for f in bm.faces if f.calc_area() <= 1e-8]
                    if deg_faces:
                        removed_deg_faces += len(deg_faces)
                        bmesh.ops.delete(bm, geom=deg_faces, context="FACES")

                    # 2. 焊接极近重合顶点
                    if settings.merge_dist > 0.0 and len(bm.verts) > 0:
                        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=settings.merge_dist)

                    # 3. 清理游离孤立顶点
                    loose_verts = [v for v in bm.verts if not v.link_faces]
                    if loose_verts:
                        removed_loose_verts += len(loose_verts)
                        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

                    # 4. 缺失 UV 时用纯 bmesh 三平面投影补全基础 UVMap（无需切 Edit 模式）
                    if settings.auto_create_uv and len(bm.loops.layers.uv) == 0 and len(bm.faces) > 0:
                        uv_layer = bm.loops.layers.uv.verify()
                        for face in bm.faces:
                            n = face.normal
                            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
                            for loop in face.loops:
                                co = loop.vert.co
                                if az >= ax and az >= ay:
                                    loop[uv_layer].uv = (co.x, co.y)
                                elif ay >= ax and ay >= az:
                                    loop[uv_layer].uv = (co.x, co.z)
                                else:
                                    loop[uv_layer].uv = (co.y, co.z)
                        added_uvs += 1

                    bm.to_mesh(mesh)
                    mesh.update()
                    cleaned_meshes += 1
                finally:
                    bm.free()
        finally:
            wm.progress_end()

        self.report(
            {"INFO"},
            f"拓扑净化完成：处理 {cleaned_meshes} 个 / 跳过健康网格 {skipped_clean_meshes} 个，清理退化面 {removed_deg_faces} 个，孤立点 {removed_loose_verts} 个，补全 UV {added_uvs} 个",
        )
        return {"FINISHED"}


def _flip_mesh_winding(mesh) -> None:
    """负缩放镜像后翻转面绕序（法线朝外），防止 Bevy 渲染出现里外反转。"""
    try:
        mesh.flip_normals()
        return
    except Exception:
        pass
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if bm.faces:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
            bm.normal_update()
            bm.to_mesh(mesh)
    finally:
        bm.free()


class BEVY_OT_apply_scale(bpy.types.Operator):
    """安全将物体缩放烘焙进网格几何：按相同缩放分组保留实例化复用，自动修复负缩放面朝向并保持子级世界位姿"""
    bl_idname = "bevy.apply_scale"
    bl_label = "一键应用缩放 (保实例化/修负缩放)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        if settings.target_scope == "COLLECTION":
            targets = _collect_target_objects(context, True)
        elif context.selected_objects:
            targets = list(context.selected_objects)
        else:
            targets = [
                o
                for o in context.scene.objects
                if _is_object_exportable(o, settings.export_visible_only)
            ]

        if not targets:
            self.report({"WARNING"}, "未找到可处理的物体")
            return {"CANCELLED"}

        # 统计整个工程中每个 Mesh 数据块的对象引用数，避免误改作用域外对象
        mesh_user_counts = defaultdict(int)
        for scene_obj in bpy.data.objects:
            if scene_obj.type == "MESH" and scene_obj.data:
                mesh_user_counts[scene_obj.data.as_pointer()] += 1

        # 按 (mesh_ptr) -> (quantized_scale) 分组，保证相同缩放的实例化对象继续共享同一 Mesh
        grouped_by_mesh = defaultdict(lambda: defaultdict(list))
        mesh_refs = {}
        already_unit = 0
        skipped_zero = 0
        skipped_rigged = 0
        skipped_shapekey = 0

        for obj in targets:
            if obj.type != "MESH" or not obj.data:
                continue
            sx, sy, sz = float(obj.scale.x), float(obj.scale.y), float(obj.scale.z)
            if max(abs(sx - 1.0), abs(sy - 1.0), abs(sz - 1.0)) <= 1e-4:
                already_unit += 1
                continue
            if min(abs(sx), abs(sy), abs(sz)) < 1e-6:
                skipped_zero += 1
                continue
            if any(m.type == "ARMATURE" for m in obj.modifiers):
                skipped_rigged += 1
                continue
            mesh = obj.data
            if getattr(mesh, "shape_keys", None) is not None:
                skipped_shapekey += 1
                continue

            m_ptr = mesh.as_pointer()
            mesh_refs[m_ptr] = mesh
            scale_key = (round(sx, 4), round(sy, 4), round(sz, 4))
            grouped_by_mesh[m_ptr][scale_key].append(obj)

        if not grouped_by_mesh:
            msg = (
                f"无需应用缩放（已是 1.0: {already_unit}"
                f", 跳过骨骼: {skipped_rigged}, 形态键: {skipped_shapekey}, 零缩放: {skipped_zero}）"
            )
            self.report({"INFO"}, msg)
            return {"FINISHED"}

        applied_objs = 0
        inplace_meshes = 0
        cloned_meshes = 0
        flipped_neg_meshes = 0

        for m_ptr, scale_groups in grouped_by_mesh.items():
            orig_mesh = mesh_refs[m_ptr]
            total_in_targets = sum(len(objs) for objs in scale_groups.values())
            total_users = mesh_user_counts.get(m_ptr, total_in_targets)
            can_reuse_original = total_users == total_in_targets

            # 引用数最多的一组优先原地修改原 Mesh，其余不同缩放组或存在外部引用时各自共享一份克隆
            sorted_groups = sorted(
                scale_groups.items(),
                key=lambda item: len(item[1]),
                reverse=True,
            )

            for idx, (_scale_key, objs) in enumerate(sorted_groups):
                sx, sy, sz = float(objs[0].scale.x), float(objs[0].scale.y), float(objs[0].scale.z)
                scale_mat = Matrix.Diagonal((sx, sy, sz, 1.0))

                if idx == 0 and can_reuse_original:
                    target_mesh = orig_mesh
                    inplace_meshes += 1
                else:
                    target_mesh = orig_mesh.copy()
                    cloned_meshes += 1

                target_mesh.transform(scale_mat)
                if sx * sy * sz < 0.0:
                    _flip_mesh_winding(target_mesh)
                    flipped_neg_meshes += 1
                target_mesh.update()

                for obj in objs:
                    if obj.data != target_mesh:
                        obj.data = target_mesh
                    for child in obj.children:
                        child.matrix_parent_inverse = scale_mat @ child.matrix_parent_inverse
                    obj.scale = (1.0, 1.0, 1.0)
                    applied_objs += 1

        context.view_layer.update()
        msg = (
            f"应用缩放完成: 处理 {applied_objs} 个物体 | 原地 Mesh {inplace_meshes}, 拆分组副本 {cloned_meshes}, 修复负缩放镜像 {flipped_neg_meshes}"
            f" | 跳过(骨骼 {skipped_rigged}/形态键 {skipped_shapekey}/零缩放 {skipped_zero}/已标准 {already_unit})"
        )
        print(f"[BevyPipeline] {msg}", flush=True)
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class BEVY_OT_decimate_discrete_leaves(bpy.types.Operator):
    """对选中植物的离散小叶片按空间分层随机抽稀并放大保留叶片，在大幅减面的同时保住树冠外形"""
    bl_idname = "bevy.decimate_discrete_leaves"
    bl_label = "离散叶片随机抽稀 (减面+放大保外形)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        targets = _collect_target_objects(context, settings.target_scope == "COLLECTION")
        if not targets:
            self.report({"WARNING"}, "请先在视口选中植物物体（如 IvySim_Leaves / Cypress_LF）")
            return {"CANCELLED"}

        keep_ratio = max(0.02, min(0.95, 1.0 - settings.leaf_remove_ratio))
        leaf_scale = settings.leaf_keep_scale
        max_faces = settings.leaf_max_island_faces
        rng = random.Random(settings.leaf_random_seed)

        processed_meshes = set()
        mesh_count = 0
        total_before_polys = 0
        total_after_polys = 0
        total_kept_islands = 0
        total_dropped_islands = 0
        total_large_preserved = 0

        total_targets = len(targets)
        last_log = time.perf_counter()
        wm = context.window_manager
        wm.progress_begin(0, max(total_targets, 1))
        try:
            for t_idx, obj in enumerate(targets):
                if obj.type != "MESH" or not obj.data:
                    continue
                mesh = obj.data
                m_ptr = mesh.as_pointer()
                if m_ptr in processed_meshes:
                    continue
                processed_meshes.add(m_ptr)

                if total_targets >= 5:
                    now = time.perf_counter()
                    if now - last_log >= 0.5:
                        last_log = now
                        wm.progress_update(t_idx + 1)
                        print(
                            f"[BevyPipeline] 叶片抽稀进度: {t_idx + 1}/{total_targets} (已处理 {mesh_count} 个 Mesh: {obj.name})",
                            flush=True,
                        )

                bm = bmesh.new()
                try:
                    bm.from_mesh(mesh)
                    bm.verts.ensure_lookup_table()
                    bm.verts.index_update()
                    bm.faces.index_update()

                    n_verts = len(bm.verts)
                    before_polys = len(bm.faces)
                    total_before_polys += before_polys
                    if n_verts == 0 or before_polys == 0:
                        total_after_polys += before_polys
                        continue

                    # 利用物体局部包围盒对角线计算空间体素尺度，用于分层抽稀防止树冠出现空洞塌陷
                    bb = obj.bound_box
                    xs = [p[0] for p in bb]
                    ys = [p[1] for p in bb]
                    zs = [p[2] for p in bb]
                    dx = max(xs) - min(xs)
                    dy = max(ys) - min(ys)
                    dz = max(zs) - min(zs)
                    diag = (dx * dx + dy * dy + dz * dz) ** 0.5
                    cell_size = max(diag / 24.0, 0.05)

                    all_verts = list(bm.verts)
                    visited = bytearray(n_verts)
                    voxel_buckets = defaultdict(list)

                    # 1. 遍历连通岛（每片独立小叶片作为一个连通岛；超过阈值的大树干自动跳过）
                    for start_idx in range(n_verts):
                        if visited[start_idx]:
                            continue
                        visited[start_idx] = 1
                        queue = deque([start_idx])
                        island_verts = [start_idx]
                        island_faces = set()
                        exceeded = False

                        while queue:
                            cur = queue.popleft()
                            v = all_verts[cur]
                            if not exceeded:
                                for f in v.link_faces:
                                    island_faces.add(f.index)
                                    if len(island_faces) > max_faces:
                                        exceeded = True
                                        island_faces.clear()
                                        island_verts.clear()
                                        break
                            for e in v.link_edges:
                                nb = e.other_vert(v).index
                                if not visited[nb]:
                                    visited[nb] = 1
                                    queue.append(nb)
                                    if not exceeded:
                                        island_verts.append(nb)

                        if exceeded:
                            total_large_preserved += 1
                            continue
                        if not island_faces:
                            continue

                        inv_n = 1.0 / len(island_verts)
                        cx = sum(all_verts[vi].co.x for vi in island_verts) * inv_n
                        cy = sum(all_verts[vi].co.y for vi in island_verts) * inv_n
                        cz = sum(all_verts[vi].co.z for vi in island_verts) * inv_n
                        cell_key = (
                            int(cx // cell_size),
                            int(cy // cell_size),
                            int(cz // cell_size),
                        )
                        voxel_buckets[cell_key].append((island_verts, cx, cy, cz))

                    # 2. 按空间体素内随机打乱 + 累加配额采样，既精准命中目标减面率又保持全局分布均匀
                    kept_islands = []
                    drop_vert_objs = []
                    accum = 0.5

                    for cell_key in sorted(voxel_buckets.keys()):
                        bucket = voxel_buckets[cell_key]
                        rng.shuffle(bucket)
                        for item in bucket:
                            accum += keep_ratio
                            if accum >= 1.0:
                                accum -= 1.0
                                kept_islands.append(item)
                            else:
                                for vi in item[0]:
                                    drop_vert_objs.append(all_verts[vi])
                                total_dropped_islands += 1

                    total_kept_islands += len(kept_islands)

                    # 3. 直接在局部坐标围绕叶片各自质心放大保留叶片，保住树冠覆盖面积与轮廓
                    if abs(leaf_scale - 1.0) > 1e-4:
                        for vert_indices, cx, cy, cz in kept_islands:
                            for vi in vert_indices:
                                co = all_verts[vi].co
                                co.x = cx + (co.x - cx) * leaf_scale
                                co.y = cy + (co.y - cy) * leaf_scale
                                co.z = cz + (co.z - cz) * leaf_scale

                    # 4. 一次性批量删除剔除叶片的顶点（自动级联清理关联边与面）
                    if drop_vert_objs:
                        bmesh.ops.delete(bm, geom=drop_vert_objs, context="VERTS")

                    total_after_polys += len(bm.faces)
                    bm.to_mesh(mesh)
                    mesh.update()
                    mesh_count += 1
                finally:
                    bm.free()
        finally:
            wm.progress_end()

        if mesh_count == 0:
            self.report({"WARNING"}, "选中对象中没有可处理的网格")
            return {"CANCELLED"}

        reduced_pct = (
            (1.0 - total_after_polys / total_before_polys) * 100.0
            if total_before_polys > 0
            else 0.0
        )
        self.report(
            {"INFO"},
            f"叶片抽稀完成 ({mesh_count} 个 Mesh): 面数 {total_before_polys:,} -> {total_after_polys:,} (减少 {reduced_pct:.1f}%) | 保留叶片 {total_kept_islands:,}, 剔除 {total_dropped_islands:,}, 跳过连续枝干 {total_large_preserved}",
        )
        return {"FINISHED"}


def _make_meshlet_opaque_material(mat, opaque_cache):
    """复制并强制将材质设为纯不透明（用于将 AlphaMask 树转为纯几何 Meshlet 树）。"""
    if not mat:
        return None
    ptr = mat.as_pointer()
    if ptr in opaque_cache:
        return opaque_cache[ptr]

    has_alpha = _mat_is_alpha_blend(mat)
    if not has_alpha and getattr(mat, "blend_method", "OPAQUE") in {"CLIP", "HASHED", "BLEND"}:
        has_alpha = True
    if not has_alpha and mat.use_nodes and mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                alpha_in = node.inputs.get("Alpha")
                if alpha_in and (alpha_in.is_linked or alpha_in.default_value < 0.99):
                    has_alpha = True
                    break

    if not has_alpha:
        opaque_cache[ptr] = mat
        return mat

    target_name = f"{mat.name}_MeshletOpaque"
    opaque_mat = bpy.data.materials.get(target_name)
    if opaque_mat is None:
        opaque_mat = mat.copy()
        opaque_mat.name = target_name
        if hasattr(opaque_mat, "blend_method"):
            opaque_mat.blend_method = "OPAQUE"
        if opaque_mat.use_nodes and opaque_mat.node_tree:
            nt = opaque_mat.node_tree
            for node in nt.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    alpha_in = node.inputs.get("Alpha")
                    if alpha_in:
                        for lk in list(alpha_in.links):
                            nt.links.remove(lk)
                        alpha_in.default_value = 1.0
    opaque_cache[ptr] = opaque_mat
    return opaque_mat


class BEVY_OT_rescale_scene(bpy.types.Operator):
    """按指定倍率整体缩放场景顶层根节点（修复 0.02x 微缩沙盘导致 makemeshlet 退化清洗删光网格的问题）"""
    bl_idname = "bevy.rescale_scene"
    bl_label = "整场景米制缩放 (防退化清空)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        factor = float(settings.scene_rescale_factor)
        if abs(factor - 1.0) < 1e-4:
            self.report({"WARNING"}, "缩放倍率为 1.0，无需修改")
            return {"CANCELLED"}

        roots = [o for o in context.scene.objects if o.parent is None]
        for obj in roots:
            obj.location = obj.location * factor
            obj.scale = obj.scale * factor

        context.view_layer.update()
        self.report(
            {"INFO"},
            f"已将 {len(roots)} 个顶层根节点整体缩放 {factor:.2f}x（父子关系保持不变，如需归 1 可继续点‘一键应用缩放’）",
        )
        return {"FINISHED"}


class BEVY_OT_bake_gn_meshlet_tree(bpy.types.Operator):
    """安全将 POINTCLOUD / GeometryNodes 植物抽稀并实体化为可导出、走 Meshlet 的静态网格（绝不直接爆内存 Realize）"""
    bl_idname = "bevy.bake_gn_meshlet_tree"
    bl_label = "点云/GN树安全抽稀转 Meshlet 网格"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        import bmesh
        import random
        from mathutils import Matrix, Vector

        settings = context.scene.bevy_pipeline_settings
        target_tris = max(10_000, int(settings.gn_tree_target_tris))
        scale_boost = max(1.0, float(settings.gn_tree_scale_boost))
        force_opaque = bool(settings.gn_tree_force_opaque)

        selected_gn = [
            o
            for o in context.selected_objects
            if o.type == "POINTCLOUD"
            or (o.type == "MESH" and any(m.type == "NODES" for m in o.modifiers))
        ]
        if selected_gn:
            target_names = {o.name for o in selected_gn}
        else:
            target_names = {
                o.name
                for o in context.scene.objects
                if o.type == "POINTCLOUD" and _is_object_exportable(o, True)
            }

        if not target_names:
            self.report({"WARNING"}, "未找到可见的 POINTCLOUD 或几何节点植物载体")
            return {"CANCELLED"}

        depsgraph = context.evaluated_depsgraph_get()
        proto_cache = {}
        grouped_instances = {n: [] for n in target_names}

        for inst in depsgraph.object_instances:
            if not inst.is_instance or not inst.parent:
                continue
            pname = inst.parent.name
            if pname not in grouped_instances:
                continue
            obj_eval = inst.object
            if obj_eval.type != "MESH" or not obj_eval.data:
                continue
            mesh_eval = obj_eval.data
            if len(mesh_eval.polygons) == 0:
                continue
            m_ptr = mesh_eval.as_pointer()
            if m_ptr not in proto_cache:
                verts = [v.co.copy() for v in mesh_eval.vertices]
                uv_layer = mesh_eval.uv_layers.active
                uv_data = uv_layer.data if uv_layer else None
                faces = []
                est_tris = 0
                for poly in mesh_eval.polygons:
                    v_indices = list(poly.vertices)
                    if len(v_indices) < 3:
                        continue
                    uvs = (
                        [tuple(uv_data[li].uv) for li in poly.loop_indices]
                        if uv_data is not None
                        else [(0.0, 0.0)] * len(v_indices)
                    )
                    faces.append((v_indices, poly.material_index, uvs))
                    est_tris += len(v_indices) - 2
                mats = [s.material for s in obj_eval.material_slots]
                if not mats and hasattr(mesh_eval, "materials"):
                    mats = list(mesh_eval.materials)
                proto_cache[m_ptr] = {
                    "verts": verts,
                    "faces": faces,
                    "mats": mats,
                    "tris": est_tris,
                }
            proto = proto_cache[m_ptr]
            if proto["tris"] <= 0:
                continue
            grouped_instances[pname].append((m_ptr, Matrix(inst.matrix_world), proto["tris"]))

        created_count = 0
        opaque_mat_cache = {}
        rng = random.Random(settings.leaf_random_seed)

        for pname in sorted(target_names):
            inst_list = grouped_instances.get(pname, [])
            parent_obj = bpy.data.objects.get(pname)
            if not parent_obj or not inst_list:
                continue

            total_src_tris = sum(item[2] for item in inst_list)
            keep_ratio = min(1.0, float(target_tris) / max(1, total_src_tris))

            if keep_ratio < 0.999:
                indices = list(range(len(inst_list)))
                rng.shuffle(indices)
                kept = []
                accum_tris = 0
                for idx in indices:
                    item = inst_list[idx]
                    if accum_tris + item[2] > target_tris and kept:
                        continue
                    kept.append(item)
                    accum_tris += item[2]
                    if accum_tris >= target_tris:
                        break
            else:
                kept = inst_list
                accum_tris = total_src_tris

            parent_loc = parent_obj.matrix_world.translation.copy()
            inv_anchor = Matrix.Translation(-parent_loc)
            boost_mat = Matrix.Scale(scale_boost, 4) if keep_ratio < 0.999 and scale_boost > 1.001 else Matrix.Identity(4)

            bm = bmesh.new()
            uv_lay = bm.loops.layers.uv.new("UVMap")
            out_materials = []
            mat_ptr_to_slot = {}

            def resolve_out_mat_idx(src_mats, src_mat_idx):
                mat = src_mats[src_mat_idx] if 0 <= src_mat_idx < len(src_mats) else None
                if force_opaque and mat is not None:
                    mat = _make_meshlet_opaque_material(mat, opaque_mat_cache)
                key = mat.as_pointer() if mat is not None else 0
                if key not in mat_ptr_to_slot:
                    mat_ptr_to_slot[key] = len(out_materials)
                    out_materials.append(mat)
                return mat_ptr_to_slot[key]

            try:
                for m_ptr, inst_mw, _ in kept:
                    proto = proto_cache[m_ptr]
                    xform = inv_anchor @ (inst_mw @ boost_mat)
                    bverts = [bm.verts.new(xform @ v_co) for v_co in proto["verts"]]
                    slot_map = [
                        resolve_out_mat_idx(proto["mats"], si)
                        for si in range(max(1, len(proto["mats"])))
                    ]
                    for v_indices, src_mi, uvs in proto["faces"]:
                        f_verts = [bverts[vi] for vi in v_indices]
                        try:
                            face = bm.faces.new(f_verts)
                        except ValueError:
                            continue
                        face.material_index = slot_map[src_mi] if src_mi < len(slot_map) else slot_map[0]
                        for loop, uv in zip(face.loops, uvs):
                            loop[uv_lay].uv = uv

                bmesh.ops.triangulate(bm, faces=bm.faces)
                mesh_name = f"{pname}_Meshlet"
                new_mesh = bpy.data.meshes.new(mesh_name)
                bm.to_mesh(new_mesh)
                for mat in out_materials:
                    new_mesh.materials.append(mat)
                new_mesh.update()
            finally:
                bm.free()

            new_obj = bpy.data.objects.new(mesh_name, new_mesh)
            new_obj.location = parent_loc
            new_obj.scale = (1.0, 1.0, 1.0)
            new_obj["bevy_tag"] = "MESHLET_STATIC"
            new_obj["bevy_chunk"] = settings.chunk_name
            new_obj["bevy_foliage"] = True
            new_obj["bevy_vlm_occluder_only"] = True

            if parent_obj.users_collection:
                for col in parent_obj.users_collection:
                    col.objects.link(new_obj)
            else:
                context.scene.collection.objects.link(new_obj)

            # 非破坏式隐藏原始 POINTCLOUD，保留完整节点图备份
            parent_obj.hide_viewport = True
            parent_obj.hide_render = True
            created_count += 1
            print(
                f"[BevyPipeline] GN/点云转 Meshlet 网格 '{new_obj.name}': 实例 {len(inst_list):,} -> {len(kept):,}, 面数 {total_src_tris:,} -> {len(new_mesh.polygons):,} tris (opaque={force_opaque})",
                flush=True,
            )

        if created_count == 0:
            self.report({"WARNING"}, "选中的点云/GN 节点没有产生可实例化的网格（或原型集合为空）")
            return {"CANCELLED"}

        self.report(
            {"INFO"},
            f"已成功转换 {created_count} 棵点云/GN 植物为 Meshlet 网格（原节点已隐藏备份）",
        )
        return {"FINISHED"}


def _quantize_float(val: float, step: float) -> float:
    if step <= 1e-6:
        return round(float(val), 4)
    return round(round(float(val) / step) * step, 4)


def _trace_socket_signature(socket, ignore_vertex_color: bool, max_depth: int = 5):
    """沿节点输入反向追踪贴图引用与非贴图程序节点，生成通道结构指纹。"""
    if not socket or not socket.is_linked:
        return ("UNLINKED",)

    images = []
    proc_tokens = []
    visited = set()
    stack = [(socket.links[0].from_node, 0)]

    while stack:
        node, depth = stack.pop()
        if not node or depth > max_depth:
            continue
        ptr = node.as_pointer()
        if ptr in visited:
            continue
        visited.add(ptr)

        ntype = node.type
        if ntype == "TEX_IMAGE":
            img = getattr(node, "image", None)
            if img:
                img_id = bpy.path.abspath(img.filepath) if img.filepath else img.name
                images.append(img_id or img.name)
            else:
                images.append("<EMPTY_IMAGE>")
            continue

        if ignore_vertex_color and ntype in {"VERTEX_COLOR", "ATTRIBUTE"}:
            continue

        if ntype in {"TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "TEX_BRICK", "VALTORGB"}:
            proc_tokens.append(f"{ntype}:{node.name}")

        for inp in node.inputs:
            if inp.is_linked:
                for lk in inp.links:
                    stack.append((lk.from_node, depth + 1))

    return ("LINKED", tuple(sorted(set(images))), tuple(sorted(set(proc_tokens))))


def _material_merge_signature(mat, scalar_tol: float, ignore_vertex_color: bool):
    """生成材质语义指纹：不同贴图/透明模式/双面设置绝不混淆，仅合并同贴图同质材质。"""
    if not mat or not mat.use_nodes or not mat.node_tree:
        return None

    principled = None
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            principled = node
            break
    if not principled:
        return None

    step = max(scalar_tol, 0.0)
    channel_names = (
        "Base Color",
        "Metallic",
        "Roughness",
        "Normal",
        "Alpha",
        "Emission Color",
        "Emission",
    )
    channels_sig = []
    for cname in channel_names:
        sock = principled.inputs.get(cname)
        if not sock:
            continue
        trace = _trace_socket_signature(sock, ignore_vertex_color)
        if trace == ("UNLINKED",):
            dv = sock.default_value
            if hasattr(dv, "__len__"):
                qval = tuple(_quantize_float(x, step) for x in dv)
            else:
                qval = _quantize_float(dv, step)
            channels_sig.append((cname, "VAL", qval))
        else:
            channels_sig.append((cname, trace))

    blend_method = getattr(mat, "blend_method", "OPAQUE")
    alpha_thresh = _quantize_float(getattr(mat, "alpha_threshold", 0.5), 0.05)
    backface_cull = bool(getattr(mat, "use_backface_culling", False))

    return (blend_method, alpha_thresh, backface_cull, tuple(channels_sig))


def _canonical_sort_key(mat):
    """优先保留无 `.001` 数字后缀且名字最短的材质作为合并后的主材质。"""
    name = mat.name
    has_numeric_suffix = len(name) > 4 and name[-4] == "." and name[-3:].isdigit()
    return (1 if has_numeric_suffix else 0, len(name), name)


class BEVY_OT_merge_similar_materials(bpy.types.Operator):
    """合并贴图与视觉参数相同的冗余/同质材质，降低 Meshlet 主 Pass 全屏 Draw 次数"""
    bl_idname = "bevy.merge_similar_materials"
    bl_label = "同质近似材质合并 (压低 Meshlet Draw)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.bevy_pipeline_settings
        tol = settings.mat_merge_scalar_tol
        ignore_vcol = settings.mat_merge_ignore_vertex_color

        # 1. 统计当前场景正在使用的唯一材质
        used_mats = {}
        for obj in context.scene.objects:
            for slot in obj.material_slots:
                if slot.material:
                    used_mats[slot.material.as_pointer()] = slot.material

        before_count = len(used_mats)
        if before_count < 2:
            self.report({"INFO"}, "场景材质数少于 2 个，无需合并")
            return {"FINISHED"}

        # 2. 按语义指纹分组
        groups = defaultdict(list)
        for mat in used_mats.values():
            sig = _material_merge_signature(mat, tol, ignore_vcol)
            if sig is not None:
                groups[sig].append(mat)

        # 3. 为每组选取主材质并建立重映射表
        remap = {}
        merged_groups = 0
        for sig, mats in groups.items():
            if len(mats) < 2:
                continue
            mats.sort(key=_canonical_sort_key)
            canonical = mats[0]
            c_ptr = canonical.as_pointer()
            for dup in mats[1:]:
                if dup.as_pointer() != c_ptr:
                    remap[dup.as_pointer()] = canonical
            merged_groups += 1

        if not remap:
            self.report(
                {"INFO"},
                f"检查了 {before_count} 个场景材质，未发现可合并的同质材质（可适当调大容差）",
            )
            return {"FINISHED"}

        # 4. 替换物体及 Mesh 数据块上的材质槽引用
        replaced_slots = 0
        for obj in context.scene.objects:
            for idx, slot in enumerate(obj.material_slots):
                m = slot.material
                if not m:
                    continue
                target = remap.get(m.as_pointer())
                if target:
                    if slot.link == "DATA" and obj.data and hasattr(obj.data, "materials"):
                        if idx < len(obj.data.materials):
                            obj.data.materials[idx] = target
                    else:
                        slot.material = target
                    replaced_slots += 1

        # 5. 清理已无任何引用的孤立冗余材质
        removed_orphan = 0
        for dup_ptr in list(remap.keys()):
            mat = used_mats.get(dup_ptr)
            if mat and mat.users == 0:
                bpy.data.materials.remove(mat)
                removed_orphan += 1

        # 重新统计合并后剩余场景材质数
        after_mats = set()
        for obj in context.scene.objects:
            for slot in obj.material_slots:
                if slot.material:
                    after_mats.add(slot.material.as_pointer())

        self.report(
            {"INFO"},
            f"同质材质合并完成：场景材质 {before_count} -> {len(after_mats)} 个（{merged_groups} 组，替换 {replaced_slots} 个槽位，删除孤立材质 {removed_orphan} 个）",
        )
        return {"FINISHED"}


class BEVY_OT_fix_zero_lights(bpy.types.Operator):
    """修复 FBX 导入后强度/功率为 0 的灯光（如 SUN 与壁灯点光源）"""
    bl_idname = "bevy.fix_zero_lights"
    bl_label = "一键修复零强度灯光 (SUN/点光源)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        fixed_sun = 0
        fixed_local = 0
        for obj in context.scene.objects:
            if obj.type != "LIGHT" or not obj.data:
                continue
            light = obj.data
            if light.energy > 0.01:
                continue
            name_lower = obj.name.lower()
            if light.type == "SUN":
                light.energy = 5.0
                fixed_sun += 1
            elif "hdri_sky" not in name_lower and light.type in {"POINT", "SPOT"}:
                light.energy = 120.0
                fixed_local += 1

        self.report(
            {"INFO"},
            f"零强度灯光修复完成：SUN {fixed_sun} 个 (Strength=5.0), Point/Spot {fixed_local} 个 (Power=120W)",
        )
        return {"FINISHED"}


def _find_world_env_texture_and_mapping(start_node):
    """沿着 World 节点树上游追踪，定位环境纹理节点 (ShaderNodeTexEnvironment) 与其 Mapping 旋转。"""
    visited = set()
    queue = deque([start_node])
    env_node = None
    while queue:
        node = queue.popleft()
        if node is None or node in visited:
            continue
        visited.add(node)
        if node.type == "TEX_ENVIRONMENT" and getattr(node, "image", None) is not None:
            env_node = node
            break
        for sock in node.inputs:
            if sock.is_linked:
                for link in sock.links:
                    queue.append(link.from_node)

    if env_node is None:
        return None, 0.0

    # 追踪 Vector 输入上的 Mapping / VectorRotate Z 轴旋转
    yaw_rad = 0.0
    vec_sock = env_node.inputs.get("Vector")
    if vec_sock and vec_sock.is_linked:
        vec_visited = set()
        vec_queue = deque([link.from_node for link in vec_sock.links])
        while vec_queue:
            vnode = vec_queue.popleft()
            if vnode is None or vnode in vec_visited:
                continue
            vec_visited.add(vnode)
            if vnode.type == "MAPPING":
                rot_sock = vnode.inputs.get("Rotation")
                if rot_sock and hasattr(rot_sock, "default_value"):
                    yaw_rad += -float(rot_sock.default_value[2])
            elif vnode.type == "VECTOR_ROTATE":
                angle_sock = vnode.inputs.get("Angle")
                if angle_sock and hasattr(angle_sock, "default_value"):
                    yaw_rad += -float(angle_sock.default_value)
            for sock in vnode.inputs:
                if sock.is_linked:
                    for link in sock.links:
                        vec_queue.append(link.from_node)

    return env_node, math.degrees(yaw_rad)


def _extract_world_hdri_config(scene, glb_filepath):
    """若场景 World 使用了 HDRI 环境贴图，则提取贴图路径、强度与旋转配置；否则返回 None。"""
    world = getattr(scene, "world", None)
    if world is None or not getattr(world, "use_nodes", False) or world.node_tree is None:
        return None

    nodes = world.node_tree.nodes
    out_node = next(
        (n for n in nodes if n.type == "OUTPUT_WORLD" and getattr(n, "is_active_output", False)),
        None,
    ) or next((n for n in nodes if n.type == "OUTPUT_WORLD"), None)
    if out_node is None:
        return None

    surf_sock = out_node.inputs.get("Surface")
    if surf_sock is None or not surf_sock.is_linked:
        return None

    bg_node = surf_sock.links[0].from_node
    if bg_node is None:
        return None

    # 兼容直接连接 Background 或经由 Mix Shader 连接到 World Output
    strength = 1.0
    bg_queue = deque([bg_node])
    bg_visited = set()
    chosen_bg = None
    while bg_queue:
        n = bg_queue.popleft()
        if n is None or n in bg_visited:
            continue
        bg_visited.add(n)
        if n.type in {"BACKGROUND", "EMISSION"}:
            chosen_bg = n
            break
        for sock in n.inputs:
            if sock.is_linked:
                for link in sock.links:
                    bg_queue.append(link.from_node)

    search_root = chosen_bg if chosen_bg is not None else bg_node
    if chosen_bg is not None:
        str_sock = chosen_bg.inputs.get("Strength")
        if str_sock is not None and hasattr(str_sock, "default_value"):
            strength = float(str_sock.default_value)

    env_node, yaw_degrees = _find_world_env_texture_and_mapping(search_root)
    if env_node is None or env_node.image is None:
        return None

    img = env_node.image
    abs_path = ""
    if getattr(img, "filepath", ""):
        abs_path = os.path.normpath(bpy.path.abspath(img.filepath, library=img.library))

    resolved_path = abs_path if abs_path and os.path.isfile(abs_path) else ""
    if not resolved_path and getattr(img, "packed_file", None) is not None:
        stem = os.path.splitext(os.path.basename(glb_filepath))[0]
        ext = os.path.splitext(abs_path or img.name)[1] or ".hdr"
        unpacked_path = os.path.join(os.path.dirname(glb_filepath), f"{stem}_world_hdri{ext}")
        with open(unpacked_path, "wb") as f:
            f.write(img.packed_file.data)
        resolved_path = os.path.normpath(unpacked_path)

    if not resolved_path:
        return None

    projection = "equirectangular" if getattr(env_node, "projection", "EQUIRECTANGULAR") == "EQUIRECTANGULAR" else "mirror_ball"
    return {
        "image": resolved_path,
        "strength": max(0.0, strength),
        "yaw_degrees": yaw_degrees,
        "projection": projection,
    }


def _extract_hook_item_name(args, kwargs) -> str:
    """从 io_scene_gltf2 UserExtension 回调参数中安全提取可读名称。"""
    for candidate in list(args) + list(kwargs.values()):
        if candidate is None:
            continue
        for attr in ("name", "filepath"):
            val = getattr(candidate, attr, None)
            if isinstance(val, str) and val:
                return val
        for sub_attr in ("blender_object", "blender_mesh", "blender_material", "blender_image"):
            sub = getattr(candidate, sub_attr, None)
            val = getattr(sub, "name", None) if sub is not None else None
            if isinstance(val, str) and val:
                return val
    return ""


def _sample_main_thread_location(main_tid: int) -> str:
    """从后台线程安全采样主线程当前调用栈位置（不访问 bpy 数据，仅用于心跳定位慢点）。"""
    if not main_tid:
        return ""
    try:
        frame = sys._current_frames().get(main_tid)
        if frame is None:
            return ""
        chosen = frame
        cur = frame
        for _ in range(12):
            if cur is None:
                break
            filename = cur.f_code.co_filename.replace("\\", "/")
            co_name = cur.f_code.co_name
            if not (filename.endswith("/bpy/ops.py") and co_name in {"__call__", "_op_call"}):
                chosen = cur
                break
            cur = cur.f_back
        norm_path = chosen.f_code.co_filename.replace("\\", "/")
        lineno = chosen.f_lineno
        co_name = chosen.f_code.co_name
        for marker in ("/addons_core/", "/addons/"):
            idx = norm_path.rfind(marker)
            if idx != -1:
                rel = norm_path[idx + len(marker):]
                addon_dir = rel.split("/", 1)[0]
                basename = os.path.basename(norm_path)
                return f"{addon_dir}/{basename}:{lineno}({co_name})"
        return f"{os.path.basename(norm_path)}:{lineno}({co_name})"
    except Exception:
        return ""


class _ExportProgressTracker:
    """线程安全的导出进度跟踪器 + 后台心跳线程（仅在导出期间激活，不接触 bpy 数据）。"""

    STAGE_LABELS = {
        "node": ("收集节点", "节点"),
        "mesh": ("导出网格", "网格"),
        "material": ("导出材质", "材质"),
        "image": ("编码贴图", "贴图"),
    }

    def __init__(self):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._main_tid = None
        self.active = False
        self.start_time = 0.0
        self.last_log_time = 0.0
        self.stage = "空闲"
        self.hook_triggered = False
        self.last_item = ""
        self.totals = {"node": 0, "mesh": 0, "material": 0, "image": 0}
        self.done = {"node": 0, "mesh": 0, "material": 0, "image": 0}

    def begin(
        self,
        total_nodes: int,
        total_meshes: int,
        total_mats: int,
        total_images: int,
        filepath: str,
        params_summary: str = "",
    ):
        self.finish()
        now = time.perf_counter()
        main_tid = threading.get_ident()
        with self._lock:
            self.active = True
            self._main_tid = main_tid
            self.start_time = now
            self.last_log_time = now
            self.stage = "准备导出 (glTF2 初始化)"
            self.hook_triggered = False
            self.last_item = ""
            self.totals = {
                "node": max(0, total_nodes),
                "mesh": max(0, total_meshes),
                "material": max(0, total_mats),
                "image": max(0, total_images),
            }
            self.done = {"node": 0, "mesh": 0, "material": 0, "image": 0}
            self._stop_event.clear()

        print("=" * 64, flush=True)
        print(f"[BevyPipeline] 开始导出 -> {filepath}", flush=True)
        print(
            f"[BevyPipeline] 预估规模: 节点 {total_nodes}, 唯一网格 {total_meshes}, 唯一材质 {total_mats}, 引用贴图 {total_images}",
            flush=True,
        )
        if params_summary:
            print(f"[BevyPipeline] 导出参数: {params_summary}", flush=True)
        print("[BevyPipeline] 若导出较大场景，Blender 界面可能短暂显示“未响应”，请在此控制台查看实时进度...", flush=True)
        self._thread = threading.Thread(target=self._heartbeat_loop, name="BevyGltfExportHeartbeat", daemon=True)
        self._thread.start()

    def _format_counters_locked(self) -> str:
        parts = []
        for k, (_, label) in self.STAGE_LABELS.items():
            t = self.totals[k]
            d = self.done[k]
            if t > 0 or d > 0:
                if t > 0:
                    parts.append(f"{label} {d}/{t}")
                else:
                    parts.append(f"{label} {d}")
        return " | ".join(parts) if parts else "准备中"

    def _heartbeat_loop(self):
        while not self._stop_event.wait(0.5):
            msg = None
            with self._lock:
                if not self.active:
                    break
                now = time.perf_counter()
                if now - self.last_log_time >= 2.0:
                    elapsed = now - self.start_time
                    counters = self._format_counters_locked()
                    tail = f" | 当前: {self.last_item}" if self.last_item else ""
                    stack_loc = _sample_main_thread_location(self._main_tid)
                    stack_part = f" | 栈: {stack_loc}" if stack_loc else ""
                    hook_note = (
                        " (尚未进入节点收集阶段，可能正在执行第三方 pre_export_hook 或以脚本直接运行)"
                        if (not self.hook_triggered and not stack_loc)
                        else ""
                    )
                    msg = f"[BevyPipeline] [心跳 {elapsed:.1f}s] 阶段: {self.stage} | {counters}{tail}{stack_part}{hook_note}"
                    self.last_log_time = now
            if msg:
                print(msg, flush=True)

    def update(self, kind: str, item_name: str = ""):
        msg = None
        with self._lock:
            if not self.active:
                return
            self.hook_triggered = True
            self.done[kind] = self.done.get(kind, 0) + 1
            d = self.done[kind]
            t = self.totals.get(kind, 0)
            stage_name, label = self.STAGE_LABELS.get(kind, (kind, kind))
            self.stage = stage_name
            if item_name:
                self.last_item = item_name
            now = time.perf_counter()
            should_print = (
                kind == "image"
                or d == 1
                or (t > 0 and d == t)
                or (now - self.last_log_time >= 0.25)
            )
            if should_print:
                elapsed = now - self.start_time
                pct = f" ({min(100.0, d * 100.0 / t):.1f}%)" if t > 0 else ""
                count_str = f"{d}/{t}" if t > 0 else f"{d}"
                item_str = f": {item_name}" if item_name else ""
                msg = f"[BevyPipeline] [{elapsed:6.1f}s] {stage_name} {count_str}{pct}{item_str}"
                self.last_log_time = now
        if msg:
            print(msg, flush=True)

    def set_stage(self, stage_name: str, force_print: bool = True):
        msg = None
        with self._lock:
            if not self.active:
                return
            self.hook_triggered = True
            self.stage = stage_name
            now = time.perf_counter()
            if force_print or (now - self.last_log_time >= 0.5):
                elapsed = now - self.start_time
                msg = f"[BevyPipeline] [{elapsed:6.1f}s] {stage_name}"
                self.last_log_time = now
        if msg:
            print(msg, flush=True)

    def log_external(self, text: str):
        msg = None
        with self._lock:
            if not self.active:
                return
            now = time.perf_counter()
            elapsed = now - self.start_time
            self.last_log_time = now
            msg = f"[BevyPipeline] [{elapsed:6.1f}s] [glTF2] {text}"
        if msg:
            print(msg, flush=True)

    def finish(self):
        thread = None
        with self._lock:
            self.active = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)


_EXPORT_PROGRESS = _ExportProgressTracker()


class glTF2ExportUserExtension:
    """Blender 官方 io_scene_gltf2 导出钩子：仅在点击本插件导出按钮期间向 CMD 上报细粒度进度。"""

    def __init__(self):
        self.properties = None

    def gather_node_hook(self, *args, **kwargs):
        if _EXPORT_PROGRESS.active:
            _EXPORT_PROGRESS.update("node", _extract_hook_item_name(args, kwargs))

    def gather_mesh_hook(self, *args, **kwargs):
        if _EXPORT_PROGRESS.active:
            _EXPORT_PROGRESS.update("mesh", _extract_hook_item_name(args, kwargs))

    def gather_material_hook(self, *args, **kwargs):
        if _EXPORT_PROGRESS.active:
            _EXPORT_PROGRESS.update("material", _extract_hook_item_name(args, kwargs))

    def gather_image_hook(self, *args, **kwargs):
        if _EXPORT_PROGRESS.active:
            _EXPORT_PROGRESS.update("image", _extract_hook_item_name(args, kwargs))

    def gather_scene_hook(self, *args, **kwargs):
        if _EXPORT_PROGRESS.active:
            _EXPORT_PROGRESS.set_stage("场景节点与属性装配完成，准备编码资源/写入文件...", force_print=True)

    def gather_gltf_hook(self, *args, **kwargs):
        if _EXPORT_PROGRESS.active:
            _EXPORT_PROGRESS.set_stage("所有几何/材质/贴图收集完毕，正在打包写入最终文件...", force_print=True)


class _GltfLogForwardHandler(logging.Handler):
    """兜底日志转发：即使以 Run Script 方式运行脚本，也能同步捕获 io_scene_gltf2 内部阶段日志。"""

    def emit(self, record):
        if not _EXPORT_PROGRESS.active:
            return
        try:
            text = self.format(record).strip()
            if text:
                _EXPORT_PROGRESS.log_external(text)
        except Exception:
            pass


class BEVY_OT_export_glb(bpy.types.Operator):
    """一键导出含 Custom Properties (extras) 和灯光的 GLB 文件"""
    bl_idname = "bevy.export_glb"
    bl_label = "导出 GLB (含角标与灯光)"

    def execute(self, context):
        t_start = time.perf_counter()
        settings = context.scene.bevy_pipeline_settings
        filepath = bpy.path.abspath(settings.export_path)
        if not filepath:
            self.report({"ERROR"}, "请先指定有效的导出路径")
            return {"CANCELLED"}

        export_fmt = settings.export_format
        lower_path = filepath.lower()
        if export_fmt == "GLTF_SEPARATE" and lower_path.endswith(".glb"):
            filepath = os.path.splitext(filepath)[0] + ".gltf"
        elif export_fmt == "GLB" and lower_path.endswith(".gltf"):
            filepath = os.path.splitext(filepath)[0] + ".glb"

        out_dir = os.path.dirname(filepath)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)

        # 导出前快速检查零强度灯、未应用修改器与未实体化 POINTCLOUD 提醒，并统计预计导出规模
        zero_lights = 0
        unapplied_mod_objs = 0
        pointcloud_gn_count = 0
        export_node_count = 0
        unique_mesh_ptrs = set()
        unique_mat_ptrs = set()
        unique_img_ptrs = set()
        for obj in context.scene.objects:
            if not _is_object_exportable(obj, settings.export_visible_only):
                continue
            export_node_count += 1
            if obj.type == "POINTCLOUD":
                pointcloud_gn_count += 1
            if (
                obj.type == "LIGHT"
                and obj.data
                and obj.data.energy <= 0.01
                and "hdri_sky" not in obj.name.lower()
            ):
                zero_lights += 1
            elif obj.type == "MESH" and obj.data:
                if not settings.export_apply_modifiers and any(
                    m.show_render or m.show_viewport for m in obj.modifiers
                ):
                    unapplied_mod_objs += 1
                unique_mesh_ptrs.add(obj.data.as_pointer())
                for slot in obj.material_slots:
                    mat = slot.material
                    if not mat:
                        continue
                    m_ptr = mat.as_pointer()
                    if m_ptr in unique_mat_ptrs:
                        continue
                    unique_mat_ptrs.add(m_ptr)
                    if mat.use_nodes and mat.node_tree:
                        for node in mat.node_tree.nodes:
                            if node.type == "TEX_IMAGE":
                                img = getattr(node, "image", None)
                                if img is not None:
                                    unique_img_ptrs.add(img.as_pointer())

        t_hdri0 = time.perf_counter()
        hdri_cfg = _extract_world_hdri_config(context.scene, filepath)
        t_hdri = time.perf_counter() - t_hdri0

        had_prev_prop = "bevy_world_hdri" in context.scene
        prev_prop_val = context.scene.get("bevy_world_hdri")
        if hdri_cfg is not None:
            context.scene["bevy_world_hdri"] = json.dumps(hdri_cfg, ensure_ascii=False)
        elif had_prev_prop:
            del context.scene["bevy_world_hdri"]

        export_kwargs = {
            "filepath": filepath,
            "export_format": export_fmt,
            "export_extras": True,      # 关键：将 bevy_* 自定义属性写入 glTF extras
            "export_lights": True,      # 导出 KHR_lights_punctual 灯光
            "export_yup": True,
            "export_apply": settings.export_apply_modifiers,
        }
        # 动态兼容不同 Blender 版本的可见性、贴图格式及静态极速导出开关
        try:
            rna_props = bpy.ops.export_scene.gltf.get_rna_type().properties
            if "use_visible" in rna_props:
                export_kwargs["use_visible"] = settings.export_visible_only
            if "use_renderable" in rna_props:
                export_kwargs["use_renderable"] = settings.export_visible_only
            if "export_image_format" in rna_props:
                valid_img_fmts = {item.identifier for item in rna_props["export_image_format"].enum_items}
                if settings.export_image_format in valid_img_fmts:
                    export_kwargs["export_image_format"] = settings.export_image_format
            if "export_image_quality" in rna_props:
                export_kwargs["export_image_quality"] = settings.export_image_quality
            if export_fmt == "GLTF_SEPARATE" and "export_keep_originals" in rna_props:
                export_kwargs["export_keep_originals"] = True
            if settings.export_static_fast:
                for bool_key in (
                    "export_animations",
                    "export_skins",
                    "export_morph",
                    "export_tangents",
                    "export_cameras",
                ):
                    if bool_key in rna_props:
                        export_kwargs[bool_key] = False
                if "export_vertex_color" in rna_props:
                    vc_items = {item.identifier for item in rna_props["export_vertex_color"].enum_items}
                    if "NONE" in vc_items:
                        export_kwargs["export_vertex_color"] = "NONE"
                elif "export_colors" in rna_props:
                    export_kwargs["export_colors"] = False
        except Exception:
            pass

        t_gltf0 = time.perf_counter()
        gltf_logger = logging.getLogger("io_scene_gltf2")
        prev_log_level = gltf_logger.level
        log_handler = _GltfLogForwardHandler()
        log_handler.setLevel(logging.INFO)
        gltf_logger.addHandler(log_handler)
        if gltf_logger.level == logging.NOTSET or gltf_logger.level > logging.INFO:
            gltf_logger.setLevel(logging.INFO)

        # 避免第三方插件 anvil-level-design 的 pre_export_hook 在导出瞬间执行 FULL_COPY + separate(LOOSE)
        anvil_props = getattr(context.scene, "level_design_props", None)
        anvil_bypassed = False
        prev_anvil_enabled = False
        if (
            anvil_props is not None
            and hasattr(anvil_props, "gltf_anvil_enabled")
            and bool(anvil_props.gltf_anvil_enabled)
        ):
            prev_anvil_enabled = True
            anvil_props.gltf_anvil_enabled = False
            anvil_bypassed = True
            print(
                "[BevyPipeline] 检测到 Anvil Level Design glTF 预处理钩子已开启，已在本轮 Bevy 导出期间临时绕过（避免 separate(LOOSE) 拆散网格并拖慢导出），导出后自动恢复。",
                flush=True,
            )

        params_summary = (
            f"format={export_kwargs.get('export_format')}, "
            f"img={export_kwargs.get('export_image_format', settings.export_image_format)}, "
            f"quality={export_kwargs.get('export_image_quality', settings.export_image_quality)}, "
            f"apply={export_kwargs.get('export_apply')}, "
            f"visible={export_kwargs.get('use_visible', settings.export_visible_only)}, "
            f"static_fast={settings.export_static_fast}, "
            f"anvil_bypass={anvil_bypassed}"
        )

        _EXPORT_PROGRESS.begin(
            export_node_count,
            len(unique_mesh_ptrs),
            len(unique_mat_ptrs),
            len(unique_img_ptrs),
            filepath,
            params_summary=params_summary,
        )
        try:
            bpy.ops.export_scene.gltf(**export_kwargs)
        finally:
            _EXPORT_PROGRESS.finish()
            if anvil_bypassed:
                try:
                    anvil_props.gltf_anvil_enabled = prev_anvil_enabled
                except Exception:
                    pass
            gltf_logger.removeHandler(log_handler)
            gltf_logger.setLevel(prev_log_level)
            if had_prev_prop:
                context.scene["bevy_world_hdri"] = prev_prop_val
            elif "bevy_world_hdri" in context.scene:
                del context.scene["bevy_world_hdri"]
        t_gltf = time.perf_counter() - t_gltf0

        sidecar_path = os.path.splitext(filepath)[0] + ".bevy_hdri.json"
        if hdri_cfg is not None:
            with open(sidecar_path, "w", encoding="utf-8") as f:
                json.dump(hdri_cfg, f, indent=2, ensure_ascii=False)
        elif os.path.isfile(sidecar_path):
            try:
                os.remove(sidecar_path)
            except OSError:
                pass

        t_total = time.perf_counter() - t_start
        size_mb = os.path.getsize(filepath) / (1024.0 * 1024.0) if os.path.isfile(filepath) else 0.0
        print(
            f"[BevyPipeline] 导出完成 ({export_fmt}, img={settings.export_image_format}, apply={settings.export_apply_modifiers}, fast={settings.export_static_fast}): "
            f"{filepath} ({size_mb:.2f} MB) | HDRI={t_hdri:.2f}s, glTF={t_gltf:.2f}s, 总耗时={t_total:.2f}s",
            flush=True,
        )
        print("=" * 64, flush=True)

        hdri_note = f"（含 World HDRI: {os.path.basename(hdri_cfg['image'])}）" if hdri_cfg else ""
        mod_note = (
            f"；提示: 有 {unapplied_mod_objs} 个物体含未应用修改器且未勾选应用修改器"
            if unapplied_mod_objs > 0
            else ""
        )
        pc_note = (
            f"；警告: 场景仍有 {pointcloud_gn_count} 个 POINTCLOUD 几何节点对象无法直接导出（请先转换）"
            if pointcloud_gn_count > 0
            else ""
        )
        if pointcloud_gn_count > 0:
            print(f"[BevyPipeline] [警告] {pc_note.lstrip('；')}", flush=True)
        if zero_lights > 0 or pointcloud_gn_count > 0:
            self.report(
                {"WARNING"},
                f"导出完成 ({t_total:.2f}s, {size_mb:.1f}MB): {filepath}{hdri_note}（零光 {zero_lights}{mod_note}{pc_note}）",
            )
        else:
            self.report(
                {"INFO"},
                f"导出成功 ({t_total:.2f}s, {size_mb:.1f}MB): {filepath}{hdri_note}{mod_note}",
            )
        return {"FINISHED"}


class BEVY_OT_toggle_console(bpy.types.Operator):
    """打开或隐藏 Blender 系统控制台 (CMD) 窗口，用于查看实时导出进度"""
    bl_idname = "bevy.toggle_console"
    bl_label = "打开/切换 CMD 控制台"

    def execute(self, context):
        try:
            bpy.ops.wm.console_toggle()
        except Exception as exc:
            self.report({"WARNING"}, f"当前平台不支持切换系统控制台（请在终端启动 Blender 查看日志）: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


# ==============================================================================
# 4. 3D 视口侧边栏 UI 面板
# ==============================================================================
class BEVY_PT_pipeline_panel(bpy.types.Panel):
    bl_label = "Bevy Pipeline Tagger"
    bl_idname = "BEVY_PT_pipeline_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Bevy Pipeline"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bevy_pipeline_settings

        # 显示当前活动物体的角标状态
        active = context.active_object
        status_box = layout.box()
        if active:
            cur_tag = active.get("bevy_tag", "未打标 (默认 MESHLET_STATIC)")
            cur_shadow = "开启" if active.get("bevy_cast_shadow", True) else "关闭 (NotShadowCaster)"
            cur_vlm_shadow = "参与 (静态)" if active.get("bevy_vlm_shadow", True) else "跳过 (动态植被)"
            cur_vlm_occ = "仅投影不铺砖" if active.get("bevy_vlm_occluder_only", False) else "正常铺砖"
            cur_foliage = "启用" if active.get("bevy_foliage", False) else "关闭"
            cur_tier = active.get("bevy_stream_tier", "Auto (按尺寸)")
            cur_cull = active.get("bevy_cull_dist", 0.0)
            cull_str = f"{cur_cull:.1f}m" if cur_cull and cur_cull > 0.0 else "默认"
            status_box.label(text=f"当前物体: {active.name}", icon="OBJECT_DATA")
            status_box.label(text=f"当前角标: {cur_tag}", icon="BOOKMARKS")
            status_box.label(text=f"流送层级: {cur_tier} (剔除: {cull_str})", icon="MOD_DECIM")
            status_box.label(text=f"实时阴影: {cur_shadow}", icon="LIGHT_SUN")
            status_box.label(text=f"VLM 烘焙阴影: {cur_vlm_shadow} | {cur_vlm_occ}", icon="SHADERFX")
            status_box.label(text=f"植物 Meshlet 简化: {cur_foliage}", icon="OUTLINER_OB_GREASEPENCIL")
            if "bevy_hlod_group" in active:
                hlod_d = active.get("bevy_hlod_dist", 0.0)
                status_box.label(
                    text=f"HLOD 组: {active['bevy_hlod_group']} (切换: {hlod_d:.0f}m)",
                    icon="MESH_ICOSPHERE",
                )
            elif active.get("bevy_hlod_exclude", False):
                status_box.label(text="HLOD: 已排除", icon="X")
            if "bevy_chunk" in active:
                status_box.label(text=f"Chunk: {active['bevy_chunk']}")
        else:
            status_box.label(text="未选中活动物体", icon="INFO")

        # 作用范围与参数区
        param_box = layout.box()
        param_box.label(text="打标参数设置", icon="PREFERENCES")
        param_box.prop(settings, "target_scope", expand=True)
        param_box.prop(settings, "chunk_name")
        param_box.prop(settings, "lod_ratios")
        param_box.prop(settings, "lod_dists")
        param_box.prop(settings, "cast_shadows")
        param_box.prop(settings, "spawn_group")

        # 动态渲染注册表中的所有角标按钮
        tag_box = layout.box()
        tag_box.label(text="一键批量打标（按颜色区分）", icon="COLOR")
        for tag_id, label, _desc, _color, _defaults in BEVY_TAG_REGISTRY:
            row = tag_box.row(align=True)
            op = row.operator("bevy.apply_tag", text=label)
            op.tag_id = tag_id
            sel_op = row.operator("bevy.select_by_tag", text="", icon="RESTRICT_SELECT_OFF")
            sel_op.tag_id = tag_id

        shadow_row = tag_box.row(align=True)
        op_sh_on = shadow_row.operator("bevy.set_cast_shadow", text="开启阴影")
        op_sh_on.enable_shadow = True
        op_sh_off = shadow_row.operator("bevy.set_cast_shadow", text="关闭阴影")
        op_sh_off.enable_shadow = False
        vlm_shadow_row = tag_box.row(align=True)
        op_vlm_on = vlm_shadow_row.operator("bevy.set_vlm_shadow", text="静态参与VLM影")
        op_vlm_on.enable_vlm_shadow = True
        op_vlm_off = vlm_shadow_row.operator("bevy.set_vlm_shadow", text="动态跳过VLM影")
        op_vlm_off.enable_vlm_shadow = False
        vlm_occ_row = tag_box.row(align=True)
        op_occ_on = vlm_occ_row.operator("bevy.set_vlm_occluder_only", text="VLM仅投射阴影")
        op_occ_on.occluder_only = True
        op_occ_off = vlm_occ_row.operator("bevy.set_vlm_occluder_only", text="VLM正常烘焙")
        op_occ_off.occluder_only = False
        fol_row = tag_box.row(align=True)
        op_fol_on = fol_row.operator("bevy.set_foliage_meshlet", text="标记植物Meshlet")
        op_fol_on.enable_foliage = True
        op_fol_off = fol_row.operator("bevy.set_foliage_meshlet", text="取消植物Meshlet")
        op_fol_off.enable_foliage = False
        tag_box.operator("bevy.disable_foliage_shadows", icon="OUTLINER_OB_FORCE_FIELD")
        tag_box.operator("bevy.clear_tag", icon="X")

        # 流送层级（远景建筑常驻 + 小件/植被激进短距剔除）
        tier_box = layout.box()
        tier_box.label(text="流送层级（远景建筑保护 / 短距剔除）", icon="WORLD_DATA")
        tier_box.prop(settings, "cull_dist")
        for tid, tlabel, _tdesc, _tcol in BEVY_STREAM_TIER_REGISTRY:
            row = tier_box.row(align=True)
            op = row.operator("bevy.set_stream_tier", text=tlabel)
            op.tier_id = tid
            sel_op = row.operator("bevy.select_by_stream_tier", text="", icon="RESTRICT_SELECT_OFF")
            sel_op.tier_id = tid
        tier_box.operator("bevy.auto_assign_stream_tiers", icon="AUTO")

        # 区块合并 HLOD（自动网格 + 手动分组 / 手工代理）
        hlod_box = layout.box()
        hlod_box.label(text="区块合并 HLOD（自动 / 手动代理）", icon="MESH_ICOSPHERE")
        hlod_box.prop(settings, "hlod_group")
        hlod_box.prop(settings, "hlod_dist")
        hlod_box.prop(settings, "hlod_tris")
        hlod_row = hlod_box.row(align=True)
        hlod_row.operator("bevy.set_hlod_group", icon="GROUP")
        hlod_row.operator("bevy.select_by_hlod_group", text="", icon="RESTRICT_SELECT_OFF")
        hlod_ex_row = hlod_box.row(align=True)
        op_ex_on = hlod_ex_row.operator("bevy.set_hlod_exclude", text="排除HLOD")
        op_ex_on.exclude = True
        op_ex_off = hlod_ex_row.operator("bevy.set_hlod_exclude", text="允许HLOD")
        op_ex_off.exclude = False
        hlod_box.prop(settings, "hlod_draft_bake_atlas")
        hlod_box.operator("bevy.generate_hlod_proxy_draft", icon="MOD_DECIM")

        # 场景体检与非游戏资产净化区
        audit_box = layout.box()
        audit_box.label(text="场景体检与拓扑净化", icon="VIEWZOOM")
        audit_box.operator("bevy.audit_scene", icon="INFO")
        if settings.audit_summary:
            for line in settings.audit_summary.split("\n"):
                audit_box.label(text=line)
            if settings.audit_heavy_top:
                audit_box.label(text=settings.audit_heavy_top)
            sel_row = audit_box.row(align=True)
            op = sel_row.operator("bevy.select_audit_issue", text="高细分")
            op.issue_kind = "HEAVY_SUBSURF"
            op = sel_row.operator("bevy.select_audit_issue", text="风险材质")
            op.issue_kind = "BAD_MATERIAL"
            op = sel_row.operator("bevy.select_audit_issue", text="退化面")
            op.issue_kind = "DEGENERATE_MESH"
            sel_row2 = audit_box.row(align=True)
            op = sel_row2.operator("bevy.select_audit_issue", text="缺UV")
            op.issue_kind = "MISSING_UV"
            op = sel_row2.operator("bevy.select_audit_issue", text="异常缩放")
            op.issue_kind = "BAD_SCALE"
            op = sel_row2.operator("bevy.select_audit_issue", text="问题灯")
            op.issue_kind = "ZERO_OR_AREA_LIGHT"
            sel_row3 = audit_box.row(align=True)
            op = sel_row3.operator("bevy.select_audit_issue", text="AlphaBlend")
            op.issue_kind = "ALPHA_BLEND"
            op = sel_row3.operator("bevy.select_audit_issue", text="高面植物")
            op.issue_kind = "HIGH_POLY_FOLIAGE"
            op = sel_row3.operator("bevy.select_audit_issue", text="点云/GN")
            op.issue_kind = "POINTCLOUD_GN"

        audit_box.prop(settings, "max_subsurf_level")
        audit_box.operator("bevy.clamp_subsurf", icon="MOD_SUBSURF")
        audit_box.prop(settings, "merge_dist")
        audit_box.prop(settings, "auto_create_uv")
        audit_box.operator("bevy.clean_topology", icon="MESH_DATA")
        rescale_row = audit_box.row(align=True)
        rescale_row.prop(settings, "scene_rescale_factor")
        rescale_row.operator("bevy.rescale_scene", text="整场景缩放", icon="OBJECT_ORIGIN")
        audit_box.operator("bevy.apply_scale", icon="FULLSCREEN_EXIT")

        # 植物离散叶片抽稀与点云/GN 植物转换区
        leaf_box = layout.box()
        leaf_box.label(text="植物离散叶片抽稀 / Meshlet 化", icon="OUTLINER_OB_POINTCLOUD")
        leaf_box.prop(settings, "leaf_remove_ratio")
        leaf_box.prop(settings, "leaf_keep_scale")
        leaf_box.prop(settings, "leaf_max_island_faces")
        leaf_box.prop(settings, "leaf_random_seed")
        leaf_box.operator("bevy.decimate_discrete_leaves", icon="MOD_DECIM")
        leaf_box.separator()
        leaf_box.prop(settings, "gn_tree_target_tris")
        leaf_box.prop(settings, "gn_tree_scale_boost")
        leaf_box.prop(settings, "gn_tree_force_opaque")
        leaf_box.operator("bevy.bake_gn_meshlet_tree", icon="MOD_BUILD")

        # FBX 清洗与 GLB 导出区
        util_box = layout.box()
        util_box.label(text="材质灯光修复与导出", icon="EXPORT")
        util_box.operator("bevy.fix_fbx_materials", icon="MATERIAL")
        util_box.prop(settings, "mat_merge_scalar_tol")
        util_box.prop(settings, "mat_merge_ignore_vertex_color")
        util_box.operator("bevy.merge_similar_materials", icon="NODE_MATERIAL")
        util_box.operator("bevy.fix_zero_lights", icon="LIGHT")
        util_box.prop(settings, "export_path")
        util_box.prop(settings, "export_format")
        util_box.prop(settings, "export_image_format")
        if settings.export_image_format in {"JPEG", "WEBP"}:
            util_box.prop(settings, "export_image_quality")
        util_box.prop(settings, "export_static_fast")
        util_box.prop(settings, "export_visible_only")
        util_box.prop(settings, "export_apply_modifiers")
        if bool(getattr(getattr(context.scene, "level_design_props", None), "gltf_anvil_enabled", False)):
            util_box.label(text="提示: 导出时将自动绕过 Anvil 拆网格钩子", icon="INFO")
        export_row = util_box.row(align=True)
        export_row.operator("bevy.export_glb", icon="FILE_3D")
        export_row.operator("bevy.toggle_console", text="", icon="CONSOLE")


CLASSES = (
    BevyPipelineSettings,
    BEVY_OT_apply_tag,
    BEVY_OT_clear_tag,
    BEVY_OT_select_by_tag,
    BEVY_OT_audit_scene,
    BEVY_OT_select_audit_issue,
    BEVY_OT_clamp_subsurf,
    BEVY_OT_clean_topology,
    BEVY_OT_apply_scale,
    BEVY_OT_rescale_scene,
    BEVY_OT_decimate_discrete_leaves,
    BEVY_OT_bake_gn_meshlet_tree,
    BEVY_OT_merge_similar_materials,
    BEVY_OT_fix_fbx_materials,
    BEVY_OT_set_cast_shadow,
    BEVY_OT_set_vlm_shadow,
    BEVY_OT_set_vlm_occluder_only,
    BEVY_OT_set_foliage_meshlet,
    BEVY_OT_disable_foliage_shadows,
    BEVY_OT_set_stream_tier,
    BEVY_OT_select_by_stream_tier,
    BEVY_OT_auto_assign_stream_tiers,
    BEVY_OT_set_hlod_group,
    BEVY_OT_set_hlod_exclude,
    BEVY_OT_select_by_hlod_group,
    BEVY_OT_generate_hlod_proxy_draft,
    BEVY_OT_fix_zero_lights,
    BEVY_OT_export_glb,
    BEVY_OT_toggle_console,
    BEVY_PT_pipeline_panel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.bevy_pipeline_settings = bpy.props.PointerProperty(type=BevyPipelineSettings)


def unregister():
    del bpy.types.Scene.bevy_pipeline_settings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
