# -*- coding: utf-8 -*-
"""
Nanite Foliage USD to Meshlet (Direct USD Importer & Scene Converter)

将 UE5 / Quixel Nanite Foliage USD 点云树直接以“枝条级共享实例 + 空间分块 Meshlet”
形式导入 Blender（彻底绕过数亿面进视口/depsgraph 导致的卡死与爆内存），支持：
  1. Direct USD Importer（主入口，基于 Blender 内置 OpenUSD pxr + numpy）：
     - 选中 .usd / .usdc / .usda / .usdz 即时预检（嵌套结构、原型数、原始总面数、单位）；
     - 自动修复 Quixel USD 常见的失效相对路径引用（如 ../../../../MegaPlant_Library/...）；
     - 自动处理 Y-up -> Z-up 与 metersPerUnit 米制归一化（杜绝微缩沙盘退化消融）；
     - 两级嵌套树 -> 仅烘焙 3~6 个一级枝条原型（支持二级叶簇离散叶岛抽稀 + 细针叶零开销展宽），
       外层保留共享 Mesh 实例，无缝对接 makemeshlet --auto-instance-min；
     - 扁平单级点云树 -> 抽稀 + 空间 N³ 簇切分；
     - 伴生树干与树冠自动分离打标：树干 MESHLET_STATIC，树冠自动转纯 Opaque 并写入
       bevy_foliage=True 与 bevy_vlm_occluder_only=True（仅向地面投射 VLM 树影，0 叶面砖块）。
  2. 旧版 Blender 兜底：若当前 Blender 环境缺少 pxr 模块，自动在隔离临时 Scene 中调用官方
     usd_import 转换后迁入主场景并销毁临时 Scene。
  3. 兼容保留：也支持对当前场景中已导入的 POINTCLOUD / GeometryNodes 植物执行原位转换。
"""

bl_info = {
    "name": "Nanite Foliage USD to Meshlet",
    "author": "ActionRenderer Pipeline",
    "version": (2, 0, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > Nanite Foliage & File > Import",
    "description": "直接从 Quixel/UE5 USD 导入并转换为枝条级共享实例 Meshlet 树（含防卡死预检与 VLM 阴影优化）",
    "category": "Import-Export",
}

from collections import deque
import math
import os
import random
import re
import tempfile
import time

import bmesh
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Euler, Matrix, Quaternion, Vector

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    HAS_PXR = True
except Exception:
    HAS_PXR = False


_PROTOTYPE_NAME_HINTS = ("prototype", "proto_")


# ==============================================================================
# 1. 通用工具与材质转换辅助
# ==============================================================================


def _is_gn_instancer_obj(obj) -> bool:
    if obj is None:
        return False
    if obj.type == "POINTCLOUD":
        return True
    if obj.type == "MESH" and any(m.type == "NODES" for m in obj.modifiers):
        return True
    return False


def _is_under_prototypes_hint(obj) -> bool:
    cur = obj
    while cur is not None:
        nl = cur.name.lower()
        if any(h in nl for h in _PROTOTYPE_NAME_HINTS):
            return True
        cur = cur.parent
    for col in getattr(obj, "users_collection", ()):
        if any(h in col.name.lower() for h in _PROTOTYPE_NAME_HINTS):
            return True
    return False


def _is_object_visible_for_scan(obj) -> bool:
    if obj.hide_render:
        return False
    try:
        return bool(obj.visible_get())
    except Exception:
        return not obj.hide_viewport


def _material_looks_like_foliage(mat, mat_name_hint: str = "") -> bool:
    nl = (getattr(mat, "name", "") or mat_name_hint or "").lower()
    if any(k in nl for k in ("twosided", "foliage", "leaf", "leaves", "needle", "frond", "flower", "petal", "blossom")):
        return True
    if mat is not None:
        if getattr(mat, "blend_method", "OPAQUE") in {"CLIP", "HASHED", "BLEND"}:
            return True
        if getattr(mat, "surface_render_method", None) == "BLENDED":
            return True
        if mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    a_in = node.inputs.get("Alpha")
                    if a_in is not None and (a_in.is_linked or a_in.default_value < 0.99):
                        return True
    return False


def _make_meshlet_opaque_material(mat, opaque_cache):
    """复制并转换材质为纯 Opaque（保留贴图/Normal/Roughness，消除 Alpha Clip/Blend 过绘）。"""
    if mat is None:
        return None
    ptr = mat.as_pointer()
    if ptr in opaque_cache:
        return opaque_cache[ptr]

    needs_copy = getattr(mat, "blend_method", "OPAQUE") in {"CLIP", "HASHED", "BLEND"}
    if not needs_copy and getattr(mat, "surface_render_method", None) == "BLENDED":
        needs_copy = True
    if not needs_copy and mat.use_nodes and mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                alpha_in = node.inputs.get("Alpha")
                if alpha_in and (alpha_in.is_linked or alpha_in.default_value < 0.99):
                    needs_copy = True
                    break

    if not needs_copy:
        opaque_cache[ptr] = mat
        return mat

    target_name = f"{mat.name}_NFM_Opaque"
    opaque_mat = bpy.data.materials.get(target_name)
    if opaque_mat is None:
        opaque_mat = mat.copy()
        opaque_mat.name = target_name
        if hasattr(opaque_mat, "blend_method"):
            opaque_mat.blend_method = "OPAQUE"
        if hasattr(opaque_mat, "surface_render_method"):
            try:
                opaque_mat.surface_render_method = "DITHERED"
            except Exception:
                pass
        if hasattr(opaque_mat, "use_backface_culling"):
            opaque_mat.use_backface_culling = False
        if opaque_mat.use_nodes and opaque_mat.node_tree:
            nt = opaque_mat.node_tree
            for node in nt.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    alpha_in = node.inputs.get("Alpha")
                    if alpha_in is not None:
                        for lk in list(alpha_in.links):
                            nt.links.remove(lk)
                        alpha_in.default_value = 1.0
    opaque_cache[ptr] = opaque_mat
    return opaque_mat


def _stamp_bevy_tags(obj, settings, is_foliage: bool, occ_only: bool):
    obj["bevy_tag"] = "MESHLET_STATIC"
    obj["bevy_chunk"] = settings.chunk_name
    obj["bevy_foliage"] = bool(is_foliage)
    obj["bevy_vlm_occluder_only"] = bool(occ_only)
    if not settings.vlm_shadow:
        obj["bevy_vlm_shadow"] = False
    elif "bevy_vlm_shadow" in obj:
        del obj["bevy_vlm_shadow"]
    if not settings.cast_shadows:
        obj["bevy_cast_shadow"] = False
    elif "bevy_cast_shadow" in obj:
        del obj["bevy_cast_shadow"]


def _widen_thin_islands_in_bmesh(bm, min_leaf_width_m: float, max_boost: float = 4.5):
    """
    将过细的离散针叶/小叶片岛围绕局部中心做零面数开销的等比展宽，
    防止 1~2mm 细针叶被 Meshlet 量化淘汰或引发严重的 2x2 Quad 过绘。
    """
    if min_leaf_width_m <= 1e-5 or len(bm.faces) == 0:
        return 0
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    visited_verts = set()
    widened = 0
    for start_v in bm.verts:
        if start_v.index in visited_verts:
            continue
        island_verts = []
        queue = deque([start_v])
        visited_verts.add(start_v.index)
        while queue:
            v = queue.popleft()
            island_verts.append(v)
            for edge in v.link_edges:
                other = edge.other_vert(v)
                if other.index not in visited_verts:
                    visited_verts.add(other.index)
                    queue.append(other)

        # 大型连续树枝/主干保持原尺度，不参与小叶片展宽
        if len(island_verts) < 3 or len(island_verts) > 64:
            continue

        bmin = Vector((math.inf, math.inf, math.inf))
        bmax = Vector((-math.inf, -math.inf, -math.inf))
        center = Vector((0.0, 0.0, 0.0))
        for v in island_verts:
            co = v.co
            bmin.x = min(bmin.x, co.x)
            bmin.y = min(bmin.y, co.y)
            bmin.z = min(bmin.z, co.z)
            bmax.x = max(bmax.x, co.x)
            bmax.y = max(bmax.y, co.y)
            bmax.z = max(bmax.z, co.z)
            center += co
        center /= float(len(island_verts))

        dims = sorted((bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z))
        char_width = dims[1]
        if char_width >= min_leaf_width_m or dims[2] < 1e-5:
            continue
        factor = min(max_boost, min_leaf_width_m / max(char_width, min_leaf_width_m / max_boost))
        if factor <= 1.02:
            continue
        for v in island_verts:
            v.co = center + (v.co - center) * factor
        widened += 1
    return widened


def _build_bmesh_from_instances(
    kept_instances,
    proto_cache,
    inv_anchor: Matrix,
    boost_scale: float,
    force_opaque: bool,
    opaque_mat_cache: dict,
    min_leaf_width_m: float,
    mesh_name: str,
):
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    out_materials = []
    mat_ptr_to_slot = {}
    boost_mat = Matrix.Scale(boost_scale, 4) if boost_scale > 1.001 else Matrix.Identity(4)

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
        for m_ptr, inst_mw, _tris, apply_boost in kept_instances:
            proto = proto_cache[m_ptr]
            local_mat = inv_anchor @ (inst_mw @ boost_mat if apply_boost else inst_mw)
            bverts = [bm.verts.new(local_mat @ v_co) for v_co in proto["verts"]]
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
                face.smooth = True
                for loop, uv in zip(face.loops, uvs):
                    loop[uv_lay].uv = uv

        bmesh.ops.triangulate(bm, faces=bm.faces)
        for f in bm.faces:
            f.smooth = True
        if min_leaf_width_m > 1e-5:
            _widen_thin_islands_in_bmesh(bm, min_leaf_width_m)

        new_mesh = bpy.data.meshes.new(mesh_name)
        bm.to_mesh(new_mesh)
        for mat in out_materials:
            new_mesh.materials.append(mat)
        new_mesh.update()
        return new_mesh
    finally:
        bm.free()


# ==============================================================================
# 2. Direct USD (OpenUSD pxr + numpy) 核心解析与导入引擎
# ==============================================================================


def _resolve_usd_ref_candidate(ref_str: str, base_dirs: list):
    if not ref_str:
        return None
    norm = ref_str.replace("\\", "/")
    if os.path.isabs(norm) and os.path.isfile(norm):
        return norm
    bname = os.path.basename(norm)
    for d in base_dirs:
        if not d:
            continue
        cand_rel = os.path.normpath(os.path.join(d, norm))
        if os.path.isfile(cand_rel):
            return cand_rel
        cand_flat = os.path.join(d, bname)
        if os.path.isfile(cand_flat):
            return cand_flat
    return None


def _open_usd_stage_with_repair(filepath: str):
    """
    在内存中打开 USD Stage 并自动修复 Quixel 常见的失效外部引用路径
    （例如 ../../../../MegaPlant_Library/_Assets/.../Tree_X_Foliage.usd 实际就在同目录），
    不修改磁盘原始文件。返回 (stage, keep_alive_layers, repaired_refs_count)。
    """
    abs_path = os.path.abspath(filepath)
    src_dir = os.path.dirname(abs_path)
    parent_dir = os.path.dirname(src_dir)
    base_dirs = [src_dir, parent_dir]

    src_layer = Sdf.Layer.FindOrOpen(abs_path)
    if src_layer is None:
        raise RuntimeError(f"无法打开 USD 文件: {abs_path}")

    anon_layer = Sdf.Layer.CreateAnonymous(os.path.basename(abs_path))
    anon_layer.TransferContent(src_layer)
    keep_alive = [anon_layer]
    repaired = 0

    def _repair_layer_refs(layer, layer_dir: str, is_anon: bool, depth: int = 0):
        nonlocal repaired
        if depth > 4 or layer is None:
            return
        for ref in list(layer.GetExternalReferences()):
            if not ref or ref.startswith("anon:"):
                continue
            ref_norm = ref.replace("\\", "/")
            if os.path.isabs(ref_norm) and os.path.isfile(ref_norm):
                resolved = os.path.normpath(ref_norm)
                was_broken = False
            else:
                cand_rel = os.path.normpath(os.path.join(layer_dir, ref_norm))
                if os.path.isfile(cand_rel):
                    resolved = cand_rel
                    was_broken = False
                else:
                    resolved = _resolve_usd_ref_candidate(ref_norm, [layer_dir, src_dir, parent_dir])
                    was_broken = bool(resolved)

            if not resolved or not os.path.isfile(resolved):
                continue

            if was_broken:
                repaired += 1

            sub_dir = os.path.dirname(resolved)
            sub_src = Sdf.Layer.FindOrOpen(resolved)
            target_ref = resolved
            if sub_src is not None and any(r and not r.startswith("anon:") for r in sub_src.GetExternalReferences()):
                sub_anon = Sdf.Layer.CreateAnonymous(os.path.basename(resolved))
                sub_anon.TransferContent(sub_src)
                keep_alive.append(sub_anon)
                _repair_layer_refs(sub_anon, sub_dir, True, depth + 1)
                target_ref = sub_anon.identifier

            if is_anon and target_ref != ref:
                layer.UpdateExternalReference(ref, target_ref)

    _repair_layer_refs(anon_layer, src_dir, True, 0)
    stage = Usd.Stage.Open(anon_layer)
    if stage is None:
        raise RuntimeError(f"Usd.Stage.Open 失败: {abs_path}")
    return stage, keep_alive, repaired


def _gf_mat4_to_blender(gf_mat) -> Matrix:
    """将 USD 行向量 Gf.Matrix4d 转为 Blender 列向量 mathutils.Matrix（转置）。"""
    return Matrix(
        (
            (float(gf_mat[0][0]), float(gf_mat[1][0]), float(gf_mat[2][0]), float(gf_mat[3][0])),
            (float(gf_mat[0][1]), float(gf_mat[1][1]), float(gf_mat[2][1]), float(gf_mat[3][1])),
            (float(gf_mat[0][2]), float(gf_mat[1][2]), float(gf_mat[2][2]), float(gf_mat[3][2])),
            (float(gf_mat[0][3]), float(gf_mat[1][3]), float(gf_mat[2][3]), float(gf_mat[3][3])),
        )
    )


def _compute_stage_to_blender_matrix(stage, settings) -> Matrix:
    up_axis = UsdGeom.GetStageUpAxis(stage)
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    unit_scale = mpu if settings.auto_metric_scale else 1.0
    total_scale = unit_scale * max(1e-4, float(settings.import_scale))
    rot_mat = Matrix.Rotation(math.radians(90.0), 4, "X") if up_axis == "Y" else Matrix.Identity(4)
    return rot_mat @ Matrix.Scale(total_scale, 4)


def _is_inside_instancer_prototypes(prim, stop_ancestor=None) -> bool:
    cur = prim.GetParent()
    while cur and cur.IsValid():
        if stop_ancestor is not None and cur == stop_ancestor:
            return False
        if cur.GetName() == "Prototypes":
            p = cur.GetParent()
            if p and p.IsValid() and p.GetTypeName() == "PointInstancer":
                return True
        cur = cur.GetParent()
    return False


def _has_nested_instancer_under(prim) -> bool:
    for p in Usd.PrimRange(prim):
        if p != prim and p.GetTypeName() == "PointInstancer":
            return True
    return False


def _collect_stage_top_structure(stage):
    """遍历激活节点，拆分出顶层树干 Mesh 与顶层 PointInstancer（自动忽略库定义与隐藏原型的重复定义）。"""
    trunk_meshes = []
    top_instancers = []
    materials = []

    for prim in stage.Traverse():
        tname = prim.GetTypeName()
        if tname == "Material":
            materials.append(prim)
        elif _is_inside_instancer_prototypes(prim):
            continue
        elif tname == "PointInstancer":
            top_instancers.append(prim)
        elif tname == "Mesh":
            trunk_meshes.append(prim)

    return trunk_meshes, top_instancers, materials


def _extract_usd_uv_primvar(mesh_prim):
    """安全查找并展开 USD Mesh 的主 UV 通道（兼容 faceVarying / vertex / uniform 与 indexed primvar）。"""
    pv_api = UsdGeom.PrimvarsAPI(mesh_prim)
    chosen = None
    for name in ("st", "UVMap", "uv", "uv0"):
        pv = pv_api.GetPrimvar(name)
        if pv and pv.HasValue():
            chosen = pv
            break
    if chosen is None:
        for pv in pv_api.GetPrimvars():
            if not pv.HasValue():
                continue
            tn = str(pv.GetTypeName())
            if "texCoord2" in tn or "float2" in tn:
                chosen = pv
                break
    if chosen is None:
        return None, None
    vals = chosen.ComputeFlattened()
    if vals is None or len(vals) == 0:
        return None, None
    interp = chosen.GetInterpolation()
    uvs_list = [(float(v[0]), float(v[1])) for v in vals]
    return uvs_list, interp


def _extract_usd_mesh_data(mesh_prim):
    """从 UsdGeom.Mesh 提取顶点、多边形、每面 UV 与每面绑定材质路径。"""
    mesh = UsdGeom.Mesh(mesh_prim)
    pts_attr = mesh.GetPointsAttr().Get()
    fvc_attr = mesh.GetFaceVertexCountsAttr().Get()
    fvi_attr = mesh.GetFaceVertexIndicesAttr().Get()
    if pts_attr is None or fvc_attr is None or fvi_attr is None:
        return None
    if len(pts_attr) == 0 or len(fvc_attr) == 0:
        return None

    verts = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in pts_attr]
    num_verts = len(verts)
    uv_vals, uv_interp = _extract_usd_uv_primvar(mesh_prim)

    orient_token = mesh.GetOrientationAttr().Get()
    is_left_handed = (orient_token == "leftHanded")

    direct_mat, _rel = UsdShade.MaterialBindingAPI(mesh_prim).ComputeBoundMaterial()
    default_mat_path = str(direct_mat.GetPath()) if (direct_mat and direct_mat.GetPrim().IsValid()) else None

    num_faces = len(fvc_attr)
    face_mat_paths = [default_mat_path] * num_faces
    for sub in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        sub_mat, _ = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()
        if sub_mat and sub_mat.GetPrim().IsValid():
            mp = str(sub_mat.GetPath())
            idx_arr = sub.GetIndicesAttr().Get()
            if idx_arr is not None:
                for fi in idx_arr:
                    fii = int(fi)
                    if 0 <= fii < num_faces:
                        face_mat_paths[fii] = mp

    faces = []
    used_mats = set()
    est_tris = 0
    cursor = 0
    for fi, raw_cnt in enumerate(fvc_attr):
        cnt = int(raw_cnt)
        if cnt < 3 or cursor + cnt > len(fvi_attr):
            cursor += max(0, cnt)
            continue

        loop_idxs = list(range(cursor, cursor + cnt))
        cursor += cnt
        if is_left_handed:
            loop_idxs.reverse()

        v_indices = [int(fvi_attr[li]) for li in loop_idxs]
        if any(vi < 0 or vi >= num_verts for vi in v_indices):
            continue

        if uv_vals is not None:
            if uv_interp == "faceVarying":
                uvs = [uv_vals[li] if li < len(uv_vals) else (0.0, 0.0) for li in loop_idxs]
            elif uv_interp in {"vertex", "varying"}:
                uvs = [uv_vals[vi] if vi < len(uv_vals) else (0.0, 0.0) for vi in v_indices]
            elif uv_interp == "uniform":
                u = uv_vals[fi] if fi < len(uv_vals) else (0.0, 0.0)
                uvs = [u] * cnt
            else:
                uvs = [uv_vals[0]] * cnt
        else:
            uvs = [(0.0, 0.0)] * cnt

        mp = face_mat_paths[fi]
        if mp:
            used_mats.add(mp)
        faces.append((v_indices, mp, uvs))
        est_tris += cnt - 2

    if not faces:
        return None

    return {
        "verts": verts,
        "faces": faces,
        "tris": est_tris,
        "used_mats": used_mats,
    }


def _find_connected_usd_texture_path(shader_input, base_dirs: list):
    if not shader_input:
        return None, None
    src = shader_input.GetConnectedSource()
    if not src:
        return None, None
    src_api = src[0]
    src_prim = src_api.GetPrim()
    if not src_prim or not src_prim.IsValid():
        return None, None
    sh = UsdShade.Shader(src_prim)
    sid = sh.GetIdAttr().Get()
    if sid and "UVTexture" in str(sid):
        file_in = sh.GetInput("file")
        if file_in:
            asset = file_in.Get()
            raw = getattr(asset, "resolvedPath", None) or getattr(asset, "path", None)
            if raw:
                resolved = _resolve_usd_ref_candidate(str(raw), base_dirs)
                if resolved:
                    return resolved, src[1]
    return None, None


def _harvest_materialx_via_shell(stage, mat_prims, filepath: str, context):
    """对非 UsdPreviewSurface（如 MaterialX）构造仅含 1 面片的极轻 USD 壳交由官方导入器还原材质。"""
    result = {}
    if not mat_prims:
        return result

    temp_scene = None
    prev_scene = context.window.scene
    temp_usda = None
    try:
        src_abs = os.path.abspath(filepath).replace("\\", "/")
        lines = [
            '#usda 1.0',
            '(',
            '    upAxis = "Y"',
            ')',
            f'def Xform "NFM_MatShell" (references = @{src_abs}@)',
            '{',
        ]
        # 只引用材质而不保留任何 PointInstancer：覆写原文件根下不需要的大网格不太可靠，
        # 因此仅挂接 MaterialX 材质路径（若可）并直接导入
        lines.append('}')
        # 若原文件仅是几个材质且不直接挂在超大树下，这里改为在临时场景跳过 PointInstancer 的方式不通用；
        # 因此仅当确实存在非 PreviewSurface 材质时尝试导入并即时提取材质引用。
        fd, temp_usda = tempfile.mkstemp(prefix="nfm_mat_shell_", suffix=".usda")
        os.close(fd)
        with open(temp_usda, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        existing_mats = {m.as_pointer(): m for m in bpy.data.materials}
        temp_scene = bpy.data.scenes.new("__NFM_MatShellScene")
        context.window.scene = temp_scene
        bpy.ops.wm.usd_import(filepath=temp_usda, import_materials=True, import_meshes=False)
        for m in bpy.data.materials:
            if m.as_pointer() not in existing_mats:
                result[m.name] = m
    except Exception as exc:
        print(f"[NaniteFoliageToMeshlet] MaterialX 材质壳导入跳过（将使用默认基础材质）: {exc}", flush=True)
    finally:
        try:
            context.window.scene = prev_scene
        except Exception:
            pass
        if temp_scene is not None:
            for obj in list(temp_scene.objects):
                try:
                    bpy.data.objects.remove(obj, do_unlink=True)
                except Exception:
                    pass
            try:
                bpy.data.scenes.remove(temp_scene)
            except Exception:
                pass
        if temp_usda and os.path.isfile(temp_usda):
            try:
                os.remove(temp_usda)
            except OSError:
                pass
    return result


def _build_usd_materials(stage, filepath: str, context, force_opaque_foliage: bool):
    """
    为 USD 阶段内的全部 Material 创建对应的 Blender 材质：
    - 标准 UsdPreviewSurface 直接原生构建（零导入开销、支持贴图与双面）；
    - 遇 MaterialX 等着色器自动走极轻材质壳辅助还原；
    返回 (normal_mat_map, foliage_mat_map) 映射：USD Material Path -> bpy.types.Material。
    """
    src_dir = os.path.dirname(os.path.abspath(filepath))
    base_dirs = [src_dir, os.path.join(src_dir, "textures"), os.path.dirname(src_dir)]

    normal_map = {}
    foliage_map = {}
    opaque_cache = {}
    img_cache = {}
    unhandled_prims = []

    def load_image_cached(tex_path: str, is_srgb: bool):
        key = (os.path.normpath(tex_path), is_srgb)
        if key in img_cache:
            return img_cache[key]
        img = bpy.data.images.load(tex_path, check_existing=True)
        try:
            img.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
        except Exception:
            pass
        img_cache[key] = img
        return img

    for prim in stage.Traverse():
        if prim.GetTypeName() != "Material":
            continue
        mat_path = str(prim.GetPath())
        mat_name = prim.GetName()
        usd_mat = UsdShade.Material(prim)
        surf_src = usd_mat.ComputeSurfaceSource()
        shader = surf_src[0] if surf_src and surf_src[0] else None

        if not shader or not shader.GetPrim().IsValid():
            unhandled_prims.append(prim)
            continue

        sid = str(shader.GetIdAttr().Get() or "")
        if sid and "UsdPreviewSurface" not in sid:
            unhandled_prims.append(prim)
            continue

        bmat_name = f"NFM_{mat_name}"
        bmat = bpy.data.materials.get(bmat_name)
        if bmat is None:
            bmat = bpy.data.materials.new(name=bmat_name)
            bmat.use_nodes = True
            nt = bmat.node_tree
            nt.nodes.clear()
            out_node = nt.nodes.new("ShaderNodeOutputMaterial")
            out_node.location = (300, 0)
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.location = (0, 0)
            nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

            # 基础颜色
            dc_in = shader.GetInput("diffuseColor")
            tex_p, _ = _find_connected_usd_texture_path(dc_in, base_dirs)
            if tex_p:
                tex_node = nt.nodes.new("ShaderNodeTexImage")
                tex_node.location = (-320, 220)
                tex_node.image = load_image_cached(tex_p, True)
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
            elif dc_in and dc_in.Get() is not None:
                c = dc_in.Get()
                bsdf.inputs["Base Color"].default_value = (float(c[0]), float(c[1]), float(c[2]), 1.0)

            # 粗糙度 / 金属度
            r_in = shader.GetInput("roughness")
            r_tex, _ = _find_connected_usd_texture_path(r_in, base_dirs)
            if r_tex:
                tex_node = nt.nodes.new("ShaderNodeTexImage")
                tex_node.location = (-320, -20)
                tex_node.image = load_image_cached(r_tex, False)
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Roughness"])
            elif r_in and r_in.Get() is not None and "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = float(r_in.Get())

            m_in = shader.GetInput("metallic")
            m_tex, _ = _find_connected_usd_texture_path(m_in, base_dirs)
            if m_tex:
                tex_node = nt.nodes.new("ShaderNodeTexImage")
                tex_node.location = (-320, -240)
                tex_node.image = load_image_cached(m_tex, False)
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Metallic"])
            elif m_in and m_in.Get() is not None and "Metallic" in bsdf.inputs:
                bsdf.inputs["Metallic"].default_value = float(m_in.Get())

            # 法线贴图
            n_in = shader.GetInput("normal")
            n_tex, _ = _find_connected_usd_texture_path(n_in, base_dirs)
            if n_tex and "Normal" in bsdf.inputs:
                tex_node = nt.nodes.new("ShaderNodeTexImage")
                tex_node.location = (-520, -420)
                tex_node.image = load_image_cached(n_tex, False)
                nmap = nt.nodes.new("ShaderNodeNormalMap")
                nmap.location = (-240, -420)
                nt.links.new(tex_node.outputs["Color"], nmap.inputs["Color"])
                nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

            # 透明 / Alpha Clip 检测
            op_in = shader.GetInput("opacity")
            op_thresh = shader.GetInput("opacityThreshold")
            op_tex, _ = _find_connected_usd_texture_path(op_in, base_dirs)
            if op_tex and "Alpha" in bsdf.inputs:
                tex_node = nt.nodes.new("ShaderNodeTexImage")
                tex_node.location = (-320, -640)
                tex_node.image = load_image_cached(op_tex, False)
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Alpha"])
                if hasattr(bmat, "blend_method"):
                    bmat.blend_method = "CLIP"
                if hasattr(bmat, "alpha_threshold") and op_thresh and op_thresh.Get() is not None:
                    bmat.alpha_threshold = float(op_thresh.Get())
            elif op_in and op_in.Get() is not None and float(op_in.Get()) < 0.99 and "Alpha" in bsdf.inputs:
                bsdf.inputs["Alpha"].default_value = float(op_in.Get())
                if hasattr(bmat, "blend_method"):
                    bmat.blend_method = "CLIP"

            if hasattr(bmat, "use_backface_culling"):
                bmat.use_backface_culling = not _material_looks_like_foliage(bmat, mat_name)

        normal_map[mat_path] = bmat
        if force_opaque_foliage and _material_looks_like_foliage(bmat, mat_name):
            foliage_map[mat_path] = _make_meshlet_opaque_material(bmat, opaque_cache)
        else:
            foliage_map[mat_path] = bmat

    if unhandled_prims:
        mx_mats = _harvest_materialx_via_shell(stage, unhandled_prims, filepath, context)
        for prim in unhandled_prims:
            mp = str(prim.GetPath())
            mname = prim.GetName()
            bmat = mx_mats.get(mname)
            if bmat is None:
                bmat = bpy.data.materials.get(f"NFM_{mname}") or bpy.data.materials.new(name=f"NFM_{mname}")
                bmat.use_nodes = True
            normal_map[mp] = bmat
            if force_opaque_foliage and _material_looks_like_foliage(bmat, mname):
                foliage_map[mp] = _make_meshlet_opaque_material(bmat, opaque_cache)
            else:
                foliage_map[mp] = bmat

    return normal_map, foliage_map


def _is_foliage_mat_path(mat_path: str) -> bool:
    if not mat_path:
        return True
    pl = mat_path.lower()
    if any(k in pl for k in ("tileable", "bark", "trunk", "wood", "stem")):
        return False
    return True


def _thin_l2_mesh_data(mesh_data: dict, target_tris: int, rng: random.Random):
    """
    对过密的二级叶簇原型（如松针 Branch_1 含 4,876 面且有 1,000+ 独立针叶岛）按连通叶岛均匀抽稀：
    保留木质枝干面片，对离散叶片岛做拓扑无损随机抽稀至 target_tris。
    """
    if mesh_data is None or mesh_data["tris"] <= target_tris:
        return mesh_data

    verts = mesh_data["verts"]
    faces = mesh_data["faces"]
    keep_wood = []
    foliage_faces = []
    wood_tris = 0

    for fi, (v_indices, mp, uvs) in enumerate(faces):
        t = len(v_indices) - 2
        if not _is_foliage_mat_path(mp):
            keep_wood.append((v_indices, mp, uvs))
            wood_tris += t
        else:
            foliage_faces.append((fi, v_indices, mp, uvs, t))

    if wood_tris >= target_tris and keep_wood:
        # 仅当木质部分本身超出预算时对木质也抽稀，否则全留木质
        foliage_budget = max(0, target_tris // 2)
    else:
        foliage_budget = max(1, target_tris - wood_tris)

    if not foliage_faces or foliage_budget <= 0:
        return {
            "verts": verts,
            "faces": keep_wood,
            "tris": wood_tris,
            "used_mats": mesh_data["used_mats"],
        }

    # 按共享顶点将离散叶片/松针划分为独立连通岛
    parent = list(range(len(verts)))

    def find_root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find_root(a), find_root(b)
        if ra != rb:
            parent[rb] = ra

    for _fi, v_indices, _mp, _uvs, _t in foliage_faces:
        v0 = v_indices[0]
        for vk in v_indices[1:]:
            union(v0, vk)

    islands = {}
    for _fi, v_indices, mp, uvs, t in foliage_faces:
        root = find_root(v_indices[0])
        entry = islands.get(root)
        if entry is None:
            islands[root] = [t, [(v_indices, mp, uvs)]]
        else:
            entry[0] += t
            entry[1].append((v_indices, mp, uvs))

    island_list = list(islands.values())
    if len(island_list) <= 1:
        # 单个连通块无法按岛拆分：按面步长抽稀
        step = max(2, int(math.ceil(sum(x[4] for x in foliage_faces) / max(1, foliage_budget))))
        kept_foliage = [(v_indices, mp, uvs) for i, (_fi, v_indices, mp, uvs, _t) in enumerate(foliage_faces) if i % step == 0]
    else:
        rng.shuffle(island_list)
        kept_foliage = []
        accum = 0
        for itris, ifaces in island_list:
            if accum + itris > foliage_budget and kept_foliage:
                continue
            kept_foliage.extend(ifaces)
            accum += itris
            if accum >= foliage_budget:
                break

    combined_faces = keep_wood + kept_foliage
    return {
        "verts": verts,
        "faces": combined_faces,
        "tris": sum(len(f[0]) - 2 for f in combined_faces),
        "used_mats": mesh_data["used_mats"],
    }


def _append_usd_mesh_to_bmesh(
    bm,
    uv_lay,
    mesh_data: dict,
    xform: Matrix,
    mat_map: dict,
    out_materials: list,
    mat_slot_cache: dict,
):
    if mesh_data is None:
        return 0

    def resolve_slot(mp):
        key = mp or "__NONE__"
        if key in mat_slot_cache:
            return mat_slot_cache[key]
        bmat = mat_map.get(mp) if mp else None
        slot = len(out_materials)
        out_materials.append(bmat)
        mat_slot_cache[key] = slot
        return slot

    verts = mesh_data["verts"]
    bverts = [bm.verts.new(xform @ co) for co in verts]
    added = 0
    for v_indices, mp, uvs in mesh_data["faces"]:
        f_verts = [bverts[vi] for vi in v_indices]
        try:
            face = bm.faces.new(f_verts)
        except ValueError:
            continue
        face.material_index = resolve_slot(mp)
        face.smooth = True
        for loop, uv in zip(face.loops, uvs):
            loop[uv_lay].uv = uv
        added += len(v_indices) - 2
    return added


def _build_blender_mesh_from_usd_data(mesh_data: dict, xform: Matrix, mat_map: dict, mesh_name: str):
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    out_materials = []
    mat_slot_cache = {}
    try:
        _append_usd_mesh_to_bmesh(bm, uv_lay, mesh_data, xform, mat_map, out_materials, mat_slot_cache)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        for f in bm.faces:
            f.smooth = True
        new_mesh = bpy.data.meshes.new(mesh_name)
        bm.to_mesh(new_mesh)
        for m in out_materials:
            new_mesh.materials.append(m)
        new_mesh.update()
        return new_mesh
    finally:
        bm.free()


def _collapse_stem_bmesh_if_heavy(bm, target_tris: int):
    """若枝干主木结构面数过高（如 Aspen Twig 含 5500 面），使用轻量坍塌保留木质结构给叶片留出预算。"""
    if target_tris <= 0 or len(bm.faces) <= target_tris:
        return
    ratio = max(0.15, float(target_tris) / float(len(bm.faces)))
    tmp_mesh = bpy.data.meshes.new("__NFM_TmpStemDecim")
    tmp_obj = None
    try:
        bm.to_mesh(tmp_mesh)
        tmp_obj = bpy.data.objects.new("__NFM_TmpStemDecimObj", tmp_mesh)
        mod = tmp_obj.modifiers.new(name="NFM_StemDecim", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        bpy.context.scene.collection.objects.link(tmp_obj)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = tmp_obj.evaluated_get(depsgraph)
        bm.clear()
        bm.from_mesh(eval_obj.data)
        bmesh.ops.triangulate(bm, faces=bm.faces)
    except Exception:
        pass
    finally:
        if tmp_obj is not None:
            try:
                bpy.data.objects.remove(tmp_obj, do_unlink=True)
            except Exception:
                pass
        try:
            bpy.data.meshes.remove(tmp_mesh)
        except Exception:
            pass


def _bake_usd_l1_prototype(
    stage,
    proto_prim,
    stage_to_blender: Matrix,
    mat_map: dict,
    mesh_data_cache: dict,
    proto_target_tris: int,
    leaf_scale_boost: float,
    min_leaf_width_m: float,
    rng: random.Random,
    mesh_name: str,
):
    """
    将 USD 一级枝条原型（可能含枝干 Mesh 与二级针叶/叶片 PointInstancer）
    直接合并、抽稀并烘焙为一个轻量 Blender Mesh（位于经过米制与 Z-up 校准后的局部空间）。
    """
    xcache = UsdGeom.XformCache()
    proto_world = xcache.GetLocalToWorldTransform(proto_prim)
    proto_world_inv = proto_world.GetInverse()

    stem_meshes = []
    l2_instancers = []

    for prim in Usd.PrimRange(proto_prim):
        if prim != proto_prim and _is_inside_instancer_prototypes(prim, stop_ancestor=proto_prim):
            # 只收集一级枝条直属子级，二级原型由 PointInstancer 单独索引
            continue
        tname = prim.GetTypeName()
        if tname == "PointInstancer":
            l2_instancers.append(prim)
        elif tname == "Mesh":
            # 排除二级 PointInstancer 下属的 Prototypes Mesh（由上方 continue 已拦截大多数）
            stem_meshes.append(prim)

    def get_cached_mesh(mprim):
        mp = str(mprim.GetPath())
        if mp not in mesh_data_cache:
            mesh_data_cache[mp] = _extract_usd_mesh_data(mprim)
        return mesh_data_cache[mp]

    # 1. 收集二级枝干/叶片实例
    l2_raw_items = []
    l2_proto_data = {}
    for pi2_prim in l2_instancers:
        pi2 = UsdGeom.PointInstancer(pi2_prim)
        proto_targets = pi2.GetPrototypesRel().GetTargets()
        pidx_attr = pi2.GetProtoIndicesAttr().Get()
        if not proto_targets or pidx_attr is None or len(pidx_attr) == 0:
            continue

        l2_xforms = pi2.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default())
        pi2_to_proto = xcache.GetLocalToWorldTransform(pi2_prim) * proto_world_inv

        # 为该 L2 Instancer 的每个原型收集其内部的 Mesh + 相对变换
        local_l2_slot_meshes = []
        for pt in proto_targets:
            sub_prim = stage.GetPrimAtPath(pt)
            if not sub_prim or not sub_prim.IsValid():
                local_l2_slot_meshes.append([])
                continue
            sub_w = xcache.GetLocalToWorldTransform(sub_prim)
            sub_inv = sub_w.GetInverse()
            sub_parts = []
            for cp in Usd.PrimRange(sub_prim):
                if cp.GetTypeName() == "Mesh":
                    md = get_cached_mesh(cp)
                    if md is not None:
                        rel_xf = xcache.GetLocalToWorldTransform(cp) * sub_inv
                        sub_parts.append((str(cp.GetPath()), md, _gf_mat4_to_blender(rel_xf)))
            local_l2_slot_meshes.append(sub_parts)

        for idx_i, raw_slot in enumerate(pidx_attr):
            if idx_i >= len(l2_xforms):
                break
            sidx = int(raw_slot)
            if sidx < 0 or sidx >= len(local_l2_slot_meshes) or not local_l2_slot_meshes[sidx]:
                continue
            # USD 行向量：M_total = l2_xforms[idx_i] * pi2_to_proto -> 列向量转置后自动变为 right-multiply顺序
            m_usd = l2_xforms[idx_i] * pi2_to_proto
            m_bl = _gf_mat4_to_blender(m_usd)
            key = (str(pi2_prim.GetPath()), sidx)
            l2_proto_data[key] = local_l2_slot_meshes[sidx]
            tris_sum = sum(part[1]["tris"] for part in local_l2_slot_meshes[sidx])
            l2_raw_items.append((key, m_bl, tris_sum))

    # 2. 构建枝干基础部分（如 Aspen Twig 枝干本身 5,500 面时适度折叠留出叶面预算）
    uv_lay = None
    out_materials = []
    mat_slot_cache = {}
    bm = bmesh.new()
    try:
        uv_lay = bm.loops.layers.uv.new("UVMap")
        stem_tris = 0
        for sm in stem_meshes:
            md = get_cached_mesh(sm)
            if md is None:
                continue
            rel_xf = xcache.GetLocalToWorldTransform(sm) * proto_world_inv
            # 先放到 Blender Z-up 米制局部坐标
            bl_xf = stage_to_blender @ _gf_mat4_to_blender(rel_xf)
            stem_tris += _append_usd_mesh_to_bmesh(bm, uv_lay, md, bl_xf, mat_map, out_materials, mat_slot_cache)

        bmesh.ops.triangulate(bm, faces=bm.faces)
        stem_trigger = max(4500, int(proto_target_tris * 1.5))
        if l2_raw_items and stem_tris > stem_trigger:
            stem_cap = max(3000, proto_target_tris)
            _collapse_stem_bmesh_if_heavy(bm, stem_cap)
            uv_lay = bm.loops.layers.uv.verify()
            stem_tris = len(bm.faces)

        raw_total_tris = stem_tris + sum(it[2] for it in l2_raw_items)
        leaf_budget = max(int(proto_target_tris * 0.75), proto_target_tris - min(stem_tris, proto_target_tris // 3))

        kept_l2_items = []
        thinned_l2_proto_cache = {}
        boost_scale = 1.0

        if l2_raw_items and leaf_budget > 0:
            avg_tuft_tris = max(1, sum(it[2] for it in l2_raw_items) // len(l2_raw_items))
            total_l2_tris = sum(it[2] for it in l2_raw_items)

            if total_l2_tris <= leaf_budget:
                kept_l2_items = l2_raw_items
            elif avg_tuft_tris <= max(180, leaf_budget // max(1, min(len(l2_raw_items), 16))):
                # 本身是轻型叶簇（如 Aspen 约 230 面）：保留足够数量达到 leaf_budget
                idxs = list(range(len(l2_raw_items)))
                rng.shuffle(idxs)
                accum = 0
                for idx in idxs:
                    it = l2_raw_items[idx]
                    if accum + it[2] > leaf_budget and kept_l2_items:
                        continue
                    kept_l2_items.append(it)
                    accum += it[2]
                    if accum >= leaf_budget:
                        break
                boost_scale = max(1.0, leaf_scale_boost)
            else:
                # 重型针叶簇（如 Aleppo Pine Branch_1 约 4,800 面）：
                # 保留约 12~20 处均匀叶簇位置 + 先把每个叶簇原型内部离散针叶岛抽稀！
                desired_count = min(len(l2_raw_items), max(10, min(20, leaf_budget // 180)))
                per_tuft_budget = max(120, leaf_budget // max(1, desired_count))
                idxs = list(range(len(l2_raw_items)))
                rng.shuffle(idxs)
                kept_l2_items = [l2_raw_items[i] for i in idxs[:desired_count]]
                boost_scale = max(1.0, leaf_scale_boost)

                for key, parts in l2_proto_data.items():
                    new_parts = []
                    per_part_budget = max(80, per_tuft_budget // max(1, len(parts)))
                    for mpath, md, rel_bl in parts:
                        thinned_md = _thin_l2_mesh_data(md, per_part_budget, rng)
                        new_parts.append((mpath, thinned_md, rel_bl))
                    thinned_l2_proto_cache[key] = new_parts

        # 构建二级叶簇到独立临时 bmesh 以便只对细针叶执行展宽（不误伤枝干）
        if kept_l2_items:
            leaf_bm = bmesh.new()
            leaf_uv = leaf_bm.loops.layers.uv.new("UVMap")
            boost_mat = Matrix.Scale(boost_scale, 4) if boost_scale > 1.001 else Matrix.Identity(4)
            try:
                for key, inst_bl, _t in kept_l2_items:
                    parts = thinned_l2_proto_cache.get(key) or l2_proto_data[key]
                    for _mpath, md, part_rel_bl in parts:
                        # 局部顺序：stage_to_blender @ inst_bl @ part_rel_bl @ boost_mat
                        full_bl = stage_to_blender @ inst_bl @ part_rel_bl @ boost_mat
                        _append_usd_mesh_to_bmesh(
                            leaf_bm,
                            leaf_uv,
                            md,
                            full_bl,
                            mat_map,
                            out_materials,
                            mat_slot_cache,
                        )
                bmesh.ops.triangulate(leaf_bm, faces=leaf_bm.faces)
                if min_leaf_width_m > 1e-5:
                    # 缩放量按米制后的尺度生效
                    _widen_thin_islands_in_bmesh(leaf_bm, min_leaf_width_m)

                # 合入主枝条 bmesh
                vert_map = {}
                for lv in leaf_bm.verts:
                    vert_map[lv.index] = bm.verts.new(lv.co)
                for lf in leaf_bm.faces:
                    nf_verts = [vert_map[v.index] for v in lf.verts]
                    try:
                        nf = bm.faces.new(nf_verts)
                    except ValueError:
                        continue
                    nf.material_index = lf.material_index
                    nf.smooth = True
                    for src_l, dst_l in zip(lf.loops, nf.loops):
                        dst_l[uv_lay].uv = src_l[leaf_uv].uv
            finally:
                leaf_bm.free()

        bmesh.ops.triangulate(bm, faces=bm.faces)
        for f in bm.faces:
            f.smooth = True
        baked_mesh = bpy.data.meshes.new(mesh_name)
        bm.to_mesh(baked_mesh)
        for m in out_materials:
            baked_mesh.materials.append(m)
        baked_mesh.update()
        return baked_mesh, raw_total_tris, len(baked_mesh.polygons)
    finally:
        bm.free()


def _peek_usd_stage(filepath: str) -> dict:
    stage, _keep_alive, repaired = _open_usd_stage_with_repair(filepath)
    up_axis = UsdGeom.GetStageUpAxis(stage)
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    trunk_meshes, top_instancers, materials = _collect_stage_top_structure(stage)

    xcache = UsdGeom.XformCache()
    trunk_height = 0.0
    trunk_faces = 0
    for tm in trunk_meshes:
        m = UsdGeom.Mesh(tm)
        pts = m.GetPointsAttr().Get()
        fvc = m.GetFaceVertexCountsAttr().Get()
        if fvc is not None:
            trunk_faces += len(fvc)
        if pts is not None and len(pts) > 0:
            xf = _gf_mat4_to_blender(xcache.GetLocalToWorldTransform(tm))
            rot = Matrix.Rotation(math.radians(90.0), 4, "X") if up_axis == "Y" else Matrix.Identity(4)
            mat = rot @ Matrix.Scale(mpu, 4) @ xf
            zs = [(mat @ Vector((float(p[0]), float(p[1]), float(p[2])))).z for p in pts[:: max(1, len(pts) // 200)]]
            if zs:
                trunk_height = max(trunk_height, max(zs) - min(zs))

    l1_inst_total = 0
    l1_protos_total = 0
    has_l2 = False
    est_raw_faces = trunk_faces

    for pi_prim in top_instancers:
        pi = UsdGeom.PointInstancer(pi_prim)
        pts = pi.GetPositionsAttr().Get()
        pidx = pi.GetProtoIndicesAttr().Get()
        protos = pi.GetPrototypesRel().GetTargets()
        l1_inst_total += len(pts) if pts is not None else 0
        l1_protos_total += len(protos)

        slot_face_est = []
        for pt in protos:
            pp = stage.GetPrimAtPath(pt)
            if not pp or not pp.IsValid():
                slot_face_est.append(0)
                continue
            pfaces = 0
            # 计算直属网格与子 PointInstancer 面数
            sub_pis = []
            for cp in Usd.PrimRange(pp):
                if cp != pp and _is_inside_instancer_prototypes(cp, stop_ancestor=pp):
                    continue
                if cp.GetTypeName() == "Mesh":
                    fvc = UsdGeom.Mesh(cp).GetFaceVertexCountsAttr().Get()
                    if fvc is not None:
                        pfaces += len(fvc)
                elif cp.GetTypeName() == "PointInstancer":
                    has_l2 = True
                    sub_pis.append(cp)
            for spi in sub_pis:
                spi_c = UsdGeom.PointInstancer(spi)
                spi_idxs = spi_c.GetProtoIndicesAttr().Get() or []
                spi_pts = spi_c.GetPrototypesRel().GetTargets()
                spi_slot_faces = []
                for spt in spi_pts:
                    spp = stage.GetPrimAtPath(spt)
                    sf = 0
                    if spp and spp.IsValid():
                        for scp in Usd.PrimRange(spp):
                            if scp.GetTypeName() == "Mesh":
                                fvc = UsdGeom.Mesh(scp).GetFaceVertexCountsAttr().Get()
                                if fvc is not None:
                                    sf += len(fvc)
                    spi_slot_faces.append(sf)
                for si in spi_idxs:
                    if 0 <= int(si) < len(spi_slot_faces):
                        pfaces += spi_slot_faces[int(si)]
            slot_face_est.append(pfaces)

        if pidx is not None:
            for si in pidx:
                if 0 <= int(si) < len(slot_face_est):
                    est_raw_faces += slot_face_est[int(si)]

    return {
        "filepath": filepath,
        "up_axis": up_axis,
        "meters_per_unit": mpu,
        "trunk_count": len(trunk_meshes),
        "trunk_faces": trunk_faces,
        "trunk_height_m": trunk_height,
        "instancer_count": len(top_instancers),
        "l1_instances": l1_inst_total,
        "l1_protos": l1_protos_total,
        "has_nested_l2": has_l2,
        "estimated_raw_faces": est_raw_faces,
        "materials_count": len(materials),
        "repaired_refs": repaired,
    }


def _import_usd_via_pxr(context, filepath: str, settings):
    """方案 A：直接从 OpenUSD 解析、自动校尺度与参考修复、按需抽稀构建 Meshlet 树进入场景。"""
    t0 = time.perf_counter()
    stage, _keep_alive, repaired = _open_usd_stage_with_repair(filepath)
    stage_to_blender = _compute_stage_to_blender_matrix(stage, settings)
    normal_mats, foliage_mats = _build_usd_materials(stage, filepath, context, settings.force_opaque)
    trunk_meshes, top_instancers, _mats = _collect_stage_top_structure(stage)

    stem = os.path.splitext(os.path.basename(filepath))[0]
    safe_stem = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_") or "USD_Tree"
    target_col = context.collection or context.scene.collection

    root_empty = bpy.data.objects.new(f"{safe_stem}_NFM_Tree", None)
    root_empty.empty_display_type = "PLAIN_AXES"
    root_empty.empty_display_size = 0.6
    if settings.place_at_cursor:
        root_empty.location = context.scene.cursor.location.copy()
    else:
        root_empty.location = Vector((0.0, 0.0, 0.0))
    target_col.objects.link(root_empty)

    xcache = UsdGeom.XformCache()
    mesh_data_cache = {}
    unique_mesh_tris = 0
    created_trunks = 0
    created_twigs = 0
    unique_proto_count = 0

    # 1. 导入主树干 Mesh
    for ti, tprim in enumerate(trunk_meshes):
        mp = str(tprim.GetPath())
        md = _extract_usd_mesh_data(tprim)
        mesh_data_cache[mp] = md
        if md is None:
            continue
        t_world = xcache.GetLocalToWorldTransform(tprim)
        bl_xform = stage_to_blender @ _gf_mat4_to_blender(t_world)
        tmesh_name = f"NFM_{safe_stem}_Trunk_{ti}"
        tmesh = _build_blender_mesh_from_usd_data(md, bl_xform, normal_mats, tmesh_name)
        tobj = bpy.data.objects.new(f"{safe_stem}_Trunk_{ti}", tmesh)
        tobj.parent = root_empty
        _stamp_bevy_tags(tobj, settings, is_foliage=False, occ_only=False)
        target_col.objects.link(tobj)
        created_trunks += 1
        unique_mesh_tris += len(tmesh.polygons)

    # 2. 导入顶层 PointInstancer 树冠
    for pi_idx, pi_prim in enumerate(top_instancers):
        pi = UsdGeom.PointInstancer(pi_prim)
        proto_targets = pi.GetPrototypesRel().GetTargets()
        pidx_attr = pi.GetProtoIndicesAttr().Get()
        if not proto_targets or pidx_attr is None or len(pidx_attr) == 0:
            continue

        l1_xforms = pi.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default())
        pi_world = xcache.GetLocalToWorldTransform(pi_prim)
        rng = random.Random(settings.random_seed + pi_idx * 97)

        proto_prims = [stage.GetPrimAtPath(pt) for pt in proto_targets]
        has_nested = any((p and p.IsValid() and _has_nested_instancer_under(p)) for p in proto_prims)
        use_branch_instancing = (
            settings.conversion_mode == "BRANCH_INSTANCES"
        ) or (
            settings.conversion_mode == "AUTO" and (has_nested or len(pidx_attr) <= settings.max_branch_instances)
        )

        if use_branch_instancing:
            slot_meshes = []
            for slot_i, pprim in enumerate(proto_prims):
                if not pprim or not pprim.IsValid():
                    slot_meshes.append(None)
                    continue
                pname_safe = re.sub(r"[^A-Za-z0-9_]+", "_", pprim.GetName()).strip("_") or f"P{slot_i}"
                proto_mesh_name = f"NFM_Proto_{safe_stem}_{pname_safe}_{slot_i}"
                existing = bpy.data.meshes.get(proto_mesh_name) if settings.reuse_existing_protos else None
                if existing is not None:
                    slot_meshes.append(existing)
                    continue

                baked_mesh, raw_t, out_t = _bake_usd_l1_prototype(
                    stage,
                    pprim,
                    stage_to_blender,
                    foliage_mats,
                    mesh_data_cache,
                    settings.proto_target_tris,
                    settings.leaf_scale_boost,
                    settings.min_leaf_width_m,
                    rng,
                    proto_mesh_name,
                )
                slot_meshes.append(baked_mesh)
                if baked_mesh is not None:
                    unique_proto_count += 1
                    unique_mesh_tris += out_t
                    print(
                        f"[NaniteFoliageImporter] 烘焙枝条原型 '{pprim.GetName()}': {raw_t:,} -> {out_t:,} tris",
                        flush=True,
                    )

            valid_insts = []
            # 注意：_bake_usd_l1_prototype 已经把原型几何左乘了 stage_to_blender，
            # 因此外层实例矩阵通过共轭变换 S * M_bl * S^{-1} 应用到已经位于 Blender Z-up 的原型上！
            s2b_inv = stage_to_blender.inverted_safe()
            for ii, raw_s in enumerate(pidx_attr):
                if ii >= len(l1_xforms):
                    break
                si = int(raw_s)
                if 0 <= si < len(slot_meshes) and slot_meshes[si] is not None:
                    m_usd = l1_xforms[ii] * pi_world
                    m_bl = stage_to_blender @ _gf_mat4_to_blender(m_usd) @ s2b_inv
                    valid_insts.append((si, m_bl))

            total_l1 = len(valid_insts)
            max_inst = max(1, int(settings.max_branch_instances))
            comp = 1.0
            if total_l1 > max_inst:
                sel = list(range(total_l1))
                rng.shuffle(sel)
                valid_insts = [valid_insts[k] for k in sel[:max_inst]]
                comp = min(1.5, math.sqrt(float(total_l1) / float(len(valid_insts))))

            comp_mat = Matrix.Scale(comp, 4) if comp > 1.001 else Matrix.Identity(4)
            for out_i, (si, m_bl) in enumerate(valid_insts):
                iobj = bpy.data.objects.new(f"{safe_stem}_Twig_{si}_{out_i:03d}", slot_meshes[si])
                iobj.parent = root_empty
                iobj.matrix_basis = m_bl @ comp_mat
                _stamp_bevy_tags(
                    iobj,
                    settings,
                    is_foliage=settings.bevy_foliage,
                    occ_only=settings.vlm_occluder_only,
                )
                target_col.objects.link(iobj)
                created_twigs += 1
        else:
            # 扁平高数量级单级点云或 MERGED_MESH 模式：展平并按网格/合并抽稀导出
            flat_proto_cache = {}
            flat_raw = []
            for slot_i, pprim in enumerate(proto_prims):
                if not pprim or not pprim.IsValid():
                    flat_proto_cache[slot_i] = None
                    continue
                pw = xcache.GetLocalToWorldTransform(pprim)
                pinv = pw.GetInverse()
                parts = []
                for cp in Usd.PrimRange(pprim):
                    if cp.GetTypeName() == "Mesh":
                        mp = str(cp.GetPath())
                        if mp not in mesh_data_cache:
                            mesh_data_cache[mp] = _extract_usd_mesh_data(cp)
                        md = mesh_data_cache[mp]
                        if md is not None:
                            rel_xf = _gf_mat4_to_blender(xcache.GetLocalToWorldTransform(cp) * pinv)
                            parts.append((md, rel_xf))
                flat_proto_cache[slot_i] = (parts, sum(p[0]["tris"] for p in parts))

            for ii, raw_s in enumerate(pidx_attr):
                if ii >= len(l1_xforms):
                    break
                si = int(raw_s)
                entry = flat_proto_cache.get(si)
                if entry and entry[0] and entry[1] > 0:
                    m_bl = stage_to_blender @ _gf_mat4_to_blender(l1_xforms[ii] * pi_world)
                    flat_raw.append((si, m_bl, entry[1]))

            if not flat_raw:
                continue

            total_src_tris = sum(x[2] for x in flat_raw)
            budget = max(10_000, int(settings.single_tree_target_tris))
            boost = 1.0
            if total_src_tris > budget:
                sel = list(range(len(flat_raw)))
                rng.shuffle(sel)
                kept = []
                accum = 0
                for k in sel:
                    it = flat_raw[k]
                    if accum + it[2] > budget and kept:
                        continue
                    kept.append(it)
                    accum += it[2]
                    if accum >= budget:
                        break
                boost = max(1.0, float(settings.leaf_scale_boost))
            else:
                kept = flat_raw

            grid_n = 1 if settings.conversion_mode == "MERGED_MESH" else max(1, int(settings.flat_cluster_grid))
            pmin = Vector((math.inf, math.inf, math.inf))
            pmax = Vector((-math.inf, -math.inf, -math.inf))
            for _si, mw, _t in kept:
                p = mw.translation
                pmin.x, pmin.y, pmin.z = min(pmin.x, p.x), min(pmin.y, p.y), min(pmin.z, p.z)
                pmax.x, pmax.y, pmax.z = max(pmax.x, p.x), max(pmax.y, p.y), max(pmax.z, p.z)
            span = Vector((max(1e-4, pmax.x - pmin.x), max(1e-4, pmax.y - pmin.y), max(1e-4, pmax.z - pmin.z)))

            cells = {}
            for item in kept:
                p = item[1].translation
                gx = 0 if grid_n <= 1 else min(grid_n - 1, max(0, int((p.x - pmin.x) / span.x * grid_n)))
                gy = 0 if grid_n <= 1 else min(grid_n - 1, max(0, int((p.y - pmin.y) / span.y * grid_n)))
                gz = 0 if grid_n <= 1 else min(grid_n - 1, max(0, int((p.z - pmin.z) / span.z * grid_n)))
                cells.setdefault((gx, gy, gz), []).append(item)

            boost_mat = Matrix.Scale(boost, 4) if boost > 1.001 else Matrix.Identity(4)
            for (gx, gy, gz), cell_items in sorted(cells.items()):
                center = (
                    Vector((0.0, 0.0, 0.0))
                    if grid_n <= 1
                    else sum((it[1].translation for it in cell_items), Vector((0.0, 0.0, 0.0))) / float(len(cell_items))
                )
                inv_cell = Matrix.Translation(-center)
                bm = bmesh.new()
                uv_lay = bm.loops.layers.uv.new("UVMap")
                out_mats = []
                mat_slot_cache = {}
                try:
                    for si, mw, _t in cell_items:
                        parts, _pt = flat_proto_cache[si]
                        for md, rel_bl in parts:
                            full_xf = inv_cell @ mw @ rel_bl @ boost_mat
                            _append_usd_mesh_to_bmesh(bm, uv_lay, md, full_xf, foliage_mats, out_mats, mat_slot_cache)
                    bmesh.ops.triangulate(bm, faces=bm.faces)
                    for f in bm.faces:
                        f.smooth = True
                    if settings.min_leaf_width_m > 1e-5:
                        _widen_thin_islands_in_bmesh(bm, settings.min_leaf_width_m)
                    cname = f"NFM_{safe_stem}_Canopy_{gx}{gy}{gz}"
                    cmesh = bpy.data.meshes.new(cname)
                    bm.to_mesh(cmesh)
                    for m in out_mats:
                        cmesh.materials.append(m)
                    cmesh.update()
                finally:
                    bm.free()

                cobj = bpy.data.objects.new(cname, cmesh)
                cobj.parent = root_empty
                cobj.location = center
                _stamp_bevy_tags(
                    cobj,
                    settings,
                    is_foliage=settings.bevy_foliage,
                    occ_only=settings.vlm_occluder_only,
                )
                target_col.objects.link(cobj)
                created_twigs += 1
                unique_mesh_tris += len(cmesh.polygons)

    elapsed = time.perf_counter() - t0
    return {
        "root": root_empty,
        "elapsed": elapsed,
        "repaired_refs": repaired,
        "trunks": created_trunks,
        "twig_instances": created_twigs,
        "unique_protos": unique_proto_count,
        "unique_mesh_tris": unique_mesh_tris,
    }


def _import_via_temp_scene_fallback(context, filepath: str, settings):
    """方案 C 兜底：无 pxr 的旧版 Blender 在临时隔离 Scene 内导入并转换后再迁入主场景。"""
    t0 = time.perf_counter()
    prev_scene = context.window.scene
    target_col = context.collection or prev_scene.collection
    cursor_loc = prev_scene.cursor.location.copy()
    temp_scene = bpy.data.scenes.new("__NFM_TempUsdImport")

    try:
        context.window.scene = temp_scene
        bpy.ops.wm.usd_import(filepath=filepath)
        temp_scene.nanite_foliage_settings.conversion_mode = settings.conversion_mode
        temp_scene.nanite_foliage_settings.proto_target_tris = settings.proto_target_tris
        temp_scene.nanite_foliage_settings.max_branch_instances = settings.max_branch_instances
        temp_scene.nanite_foliage_settings.single_tree_target_tris = settings.single_tree_target_tris
        temp_scene.nanite_foliage_settings.flat_cluster_grid = settings.flat_cluster_grid
        temp_scene.nanite_foliage_settings.leaf_scale_boost = settings.leaf_scale_boost
        temp_scene.nanite_foliage_settings.min_leaf_width_m = settings.min_leaf_width_m
        temp_scene.nanite_foliage_settings.force_opaque = settings.force_opaque
        temp_scene.nanite_foliage_settings.tag_trunk_meshlet = settings.tag_trunk_meshlet
        temp_scene.nanite_foliage_settings.bevy_foliage = settings.bevy_foliage
        temp_scene.nanite_foliage_settings.vlm_occluder_only = settings.vlm_occluder_only
        temp_scene.nanite_foliage_settings.vlm_shadow = settings.vlm_shadow
        temp_scene.nanite_foliage_settings.cast_shadows = settings.cast_shadows
        temp_scene.nanite_foliage_settings.chunk_name = settings.chunk_name
        temp_scene.nanite_foliage_settings.hide_source_usd = True
        temp_scene.nanite_foliage_settings.random_seed = settings.random_seed

        bpy.ops.nfm.convert_usd_trees()

        moved = []
        for obj in list(temp_scene.objects):
            if obj.get("nfm_hidden_source") or _is_gn_instancer_obj(obj) or _is_under_prototypes_hint(obj):
                continue
            if obj.get("bevy_tag") == "MESHLET_STATIC" or "_NFM_" in obj.name:
                target_col.objects.link(obj)
                moved.append(obj)

        for obj in moved:
            if obj.parent is None and settings.place_at_cursor:
                obj.location = obj.location + cursor_loc

        elapsed = time.perf_counter() - t0
        return {
            "root": moved[0] if moved else None,
            "elapsed": elapsed,
            "repaired_refs": 0,
            "trunks": sum(1 for o in moved if o.type == "MESH" and not o.get("bevy_foliage", False)),
            "twig_instances": sum(1 for o in moved if o.type == "MESH" and o.get("bevy_foliage", False)),
            "unique_protos": 0,
            "unique_mesh_tris": sum(len(o.data.polygons) for o in moved if o.type == "MESH" and o.data),
        }
    finally:
        try:
            context.window.scene = prev_scene
        except Exception:
            pass
        for obj in list(temp_scene.objects):
            try:
                bpy.data.objects.remove(obj, do_unlink=True)
            except Exception:
                pass
        try:
            bpy.data.scenes.remove(temp_scene)
        except Exception:
            pass


# ==============================================================================
# 3. 已导入场景内点云/GN 植物转换逻辑（兼容旧工程文件）
# ==============================================================================


def _collect_target_trees(context, require_visible_if_unselected: bool = True):
    selected = [o for o in context.selected_objects if _is_gn_instancer_obj(o)]
    if selected:
        return selected
    candidates = []
    for obj in context.scene.objects:
        if obj.type != "POINTCLOUD":
            continue
        if _is_under_prototypes_hint(obj):
            continue
        if require_visible_if_unselected and not _is_object_visible_for_scan(obj):
            continue
        candidates.append(obj)
    return candidates


def _iter_gn_nodes_recursive(node_tree, visited=None):
    if node_tree is None:
        return
    if visited is None:
        visited = set()
    ptr = node_tree.as_pointer()
    if ptr in visited:
        return
    visited.add(ptr)
    for node in node_tree.nodes:
        yield node, node_tree
        sub_tree = getattr(node, "node_tree", None)
        if sub_tree is not None:
            yield from _iter_gn_nodes_recursive(sub_tree, visited)


def _find_collection_from_gn_object(obj):
    found = []
    seen_ptrs = set()
    for mod in obj.modifiers:
        if mod.type != "NODES" or getattr(mod, "node_group", None) is None:
            continue
        try:
            for key in mod.keys():
                val = mod[key]
                if isinstance(val, bpy.types.Collection):
                    ptr = val.as_pointer()
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        found.append(val)
        except Exception:
            pass
        for node, _tree in _iter_gn_nodes_recursive(mod.node_group):
            if node.bl_idname == "GeometryNodeCollectionInfo":
                sock = node.inputs.get("Collection")
                col = getattr(sock, "default_value", None) if sock is not None else None
                if isinstance(col, bpy.types.Collection):
                    ptr = col.as_pointer()
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        found.append(col)
    return found


def _collect_subtree_objects(root_obj):
    result = []
    seen = set()
    queue = deque([root_obj])
    while queue:
        o = queue.popleft()
        if o is None:
            continue
        ptr = o.as_pointer()
        if ptr in seen:
            continue
        seen.add(ptr)
        result.append(o)
        for ch in o.children:
            queue.append(ch)
    return result


def _discover_level1_prototypes(tree_obj):
    cols = _find_collection_from_gn_object(tree_obj)
    if not cols:
        return [], None

    src_col = cols[0]
    entries = []
    if len(src_col.children) > 0:
        for sub_col in sorted(src_col.children, key=lambda c: c.name):
            objs = list(sub_col.all_objects)
            nested = any(_is_gn_instancer_obj(o) for o in objs)
            entries.append((sub_col.name, True, objs, nested))
        for direct_obj in sorted(src_col.objects, key=lambda o: o.name):
            objs = _collect_subtree_objects(direct_obj)
            nested = any(_is_gn_instancer_obj(o) for o in objs)
            entries.append((direct_obj.name, False, objs, nested))
    else:
        for direct_obj in sorted(src_col.objects, key=lambda o: o.name):
            objs = _collect_subtree_objects(direct_obj)
            nested = any(_is_gn_instancer_obj(o) for o in objs)
            entries.append((direct_obj.name, False, objs, nested))
    return entries, src_col


def _collect_layer_collections(layer_col, out_dict):
    out_dict[layer_col.collection.as_pointer()] = layer_col
    for ch in layer_col.children:
        _collect_layer_collections(ch, out_dict)


class _ScopedPrototypeVisibility:
    def __init__(self, context, collections, objects):
        self.context = context
        self.saved_cols = []
        self.saved_objs = []
        self.saved_lcs = []

        lc_map = {}
        _collect_layer_collections(context.view_layer.layer_collection, lc_map)

        seen_cols = set()
        for col in collections:
            if col is None:
                continue
            ptr = col.as_pointer()
            if ptr in seen_cols:
                continue
            seen_cols.add(ptr)
            self.saved_cols.append((col, col.hide_viewport, col.hide_render))
            col.hide_viewport = False
            col.hide_render = False
            lc = lc_map.get(ptr)
            if lc is not None:
                self.saved_lcs.append((lc, lc.exclude, lc.hide_viewport))
                lc.exclude = False
                lc.hide_viewport = False

        seen_objs = set()
        for obj in objects:
            if obj is None:
                continue
            ptr = obj.as_pointer()
            if ptr in seen_objs:
                continue
            seen_objs.add(ptr)
            self.saved_objs.append((obj, obj.hide_viewport, obj.hide_render))
            obj.hide_viewport = False
            obj.hide_render = False

    def __enter__(self):
        self.context.view_layer.update()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for obj, hv, hr in self.saved_objs:
            try:
                obj.hide_viewport = hv
                obj.hide_render = hr
            except Exception:
                pass
        for lc, ex, hv in self.saved_lcs:
            try:
                lc.exclude = ex
                lc.hide_viewport = hv
            except Exception:
                pass
        for col, hv, hr in self.saved_cols:
            try:
                col.hide_viewport = hv
                col.hide_render = hr
            except Exception:
                pass


def _extract_mesh_proto(mesh_eval, obj_eval):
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
    mats = [s.material for s in obj_eval.material_slots] if obj_eval is not None else []
    if not mats and hasattr(mesh_eval, "materials"):
        mats = list(mesh_eval.materials)
    return {
        "verts": verts,
        "faces": faces,
        "mats": mats,
        "tris": est_tris,
    }


def _bake_level1_twig_prototype(
    context,
    slot_name: str,
    slot_objs: list,
    proto_target_tris: int,
    leaf_scale_boost: float,
    min_leaf_width_m: float,
    force_opaque: bool,
    opaque_mat_cache: dict,
    rng: random.Random,
    mesh_name: str,
):
    if not slot_objs:
        return None, 0, 0

    anchor_obj = slot_objs[0]
    for o in slot_objs:
        if "twig" in o.name.lower() or "branch" in o.name.lower():
            if o.type in {"MESH", "EMPTY", "POINTCLOUD"}:
                anchor_obj = o
                break
    anchor_mw = anchor_obj.matrix_world.copy()
    inv_anchor = anchor_mw.inverted_safe()

    slot_obj_ptrs = {o.as_pointer() for o in slot_objs}
    all_cols = set()
    for o in slot_objs:
        for c in o.users_collection:
            all_cols.add(c)
        if _is_gn_instancer_obj(o):
            for pc_col in _find_collection_from_gn_object(o):
                all_cols.add(pc_col)

    extra_proto_objs = []
    for c in all_cols:
        extra_proto_objs.extend(c.all_objects)

    stem_items = []
    leaf_items = []
    proto_cache = {}

    with _ScopedPrototypeVisibility(context, all_cols, slot_objs + extra_proto_objs):
        depsgraph = context.evaluated_depsgraph_get()
        for inst in depsgraph.object_instances:
            obj_eval = inst.object
            if obj_eval.type != "MESH" or not obj_eval.data:
                continue
            orig_obj = getattr(obj_eval, "original", obj_eval)
            is_inst = bool(inst.is_instance)
            parent_orig = getattr(inst.parent, "original", inst.parent) if inst.parent else None

            belongs_stem = (not is_inst) and (orig_obj.as_pointer() in slot_obj_ptrs) and (not _is_gn_instancer_obj(orig_obj))
            belongs_leaf = is_inst and (parent_orig is not None) and (parent_orig.as_pointer() in slot_obj_ptrs)
            if not (belongs_stem or belongs_leaf):
                continue

            mesh_eval = obj_eval.data
            if len(mesh_eval.polygons) == 0:
                continue
            m_ptr = mesh_eval.as_pointer()
            if m_ptr not in proto_cache:
                proto_cache[m_ptr] = _extract_mesh_proto(mesh_eval, obj_eval)
            tris = proto_cache[m_ptr]["tris"]
            if tris <= 0:
                continue

            item = (m_ptr, Matrix(inst.matrix_world), tris, belongs_leaf)
            if belongs_stem:
                stem_items.append(item)
            else:
                leaf_items.append(item)

    if not stem_items and not leaf_items:
        return None, 0, 0

    stem_tris = sum(x[2] for x in stem_items)
    leaf_raw_tris = sum(x[2] for x in leaf_items)
    total_src_tris = stem_tris + leaf_raw_tris

    leaf_budget = max(0, proto_target_tris - stem_tris)
    kept_leaves = leaf_items
    effective_boost = 1.0
    if leaf_items and leaf_raw_tris > leaf_budget:
        if leaf_budget == 0:
            leaf_budget = max(1, proto_target_tris // 2)
        indices = list(range(len(leaf_items)))
        rng.shuffle(indices)
        kept_leaves = []
        accum = 0
        for idx in indices:
            it = leaf_items[idx]
            if accum + it[2] > leaf_budget and kept_leaves:
                continue
            kept_leaves.append(it)
            accum += it[2]
            if accum >= leaf_budget:
                break
        effective_boost = max(1.0, leaf_scale_boost)

    all_kept = stem_items + kept_leaves
    baked_mesh = _build_bmesh_from_instances(
        all_kept,
        proto_cache,
        inv_anchor,
        effective_boost,
        force_opaque,
        opaque_mat_cache,
        min_leaf_width_m,
        mesh_name,
    )
    return baked_mesh, total_src_tris, len(baked_mesh.polygons)


def _extract_l1_transforms_via_proxy(context, tree_obj, entries, src_col):
    if not entries or src_col is None:
        return None

    created_objs = []
    created_meshes = []
    created_cols = []
    cloned_trees = []
    proxy_obj = None

    try:
        dummy_root_col = bpy.data.collections.new(f"__NFM_DummyRoot_{tree_obj.name}")
        created_cols.append(dummy_root_col)
        context.scene.collection.children.link(dummy_root_col)

        mesh_ptr_to_slot = {}
        for slot_idx, (slot_name, is_col_slot, _objs, _nested) in enumerate(entries):
            pmesh = bpy.data.meshes.new(f"__NFM_ProxyMesh_{slot_idx}")
            pmesh.from_pydata([(0.0, 0.0, 0.0), (0.01, 0.0, 0.0), (0.0, 0.01, 0.0)], [], [(0, 1, 2)])
            pmesh.update()
            created_meshes.append(pmesh)
            mesh_ptr_to_slot[pmesh.as_pointer()] = slot_idx

            pobj = bpy.data.objects.new(slot_name, pmesh)
            created_objs.append(pobj)
            if is_col_slot:
                sub = bpy.data.collections.new(slot_name)
                created_cols.append(sub)
                dummy_root_col.children.link(sub)
                sub.objects.link(pobj)
            else:
                dummy_root_col.objects.link(pobj)

        proxy_obj = tree_obj.copy()
        if tree_obj.data is not None:
            proxy_obj.data = tree_obj.data.copy()
        proxy_obj.name = f"__NFM_EvalProxy_{tree_obj.name}"
        proxy_obj.matrix_world = tree_obj.matrix_world.copy()
        proxy_obj.hide_viewport = False
        proxy_obj.hide_render = False
        context.scene.collection.objects.link(proxy_obj)
        created_objs.append(proxy_obj)

        src_ptr = src_col.as_pointer()
        for mod in proxy_obj.modifiers:
            if mod.type != "NODES" or getattr(mod, "node_group", None) is None:
                continue
            ng_copy = mod.node_group.copy()
            cloned_trees.append(ng_copy)
            mod.node_group = ng_copy

            for key in list(mod.keys()):
                try:
                    val = mod[key]
                    if isinstance(val, bpy.types.Collection) and val.as_pointer() == src_ptr:
                        mod[key] = dummy_root_col
                except Exception:
                    pass

            for node, _tree in _iter_gn_nodes_recursive(ng_copy):
                if node.bl_idname == "GeometryNodeCollectionInfo":
                    sock = node.inputs.get("Collection")
                    if sock is not None:
                        for lk in list(sock.links):
                            _tree.links.remove(lk)
                        sock.default_value = dummy_root_col
                elif node.bl_idname == "GeometryNodeRealizeInstances":
                    node.mute = True

        context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
        results = []
        proxy_ptr = proxy_obj.as_pointer()
        for inst in depsgraph.object_instances:
            if not inst.is_instance or not inst.parent:
                continue
            parent_orig = getattr(inst.parent, "original", inst.parent)
            if parent_orig.as_pointer() != proxy_ptr:
                continue
            eval_data = getattr(inst.object, "data", None)
            if eval_data is None:
                continue
            eval_orig = getattr(eval_data, "original", eval_data)
            slot_idx = mesh_ptr_to_slot.get(eval_orig.as_pointer())
            if slot_idx is None:
                slot_idx = mesh_ptr_to_slot.get(eval_data.as_pointer())
            if slot_idx is not None:
                results.append((slot_idx, Matrix(inst.matrix_world)))
        return results
    except Exception as exc:
        print(f"[NaniteFoliageToMeshlet] 代理求值失败，将回退点云属性直读: {exc}", flush=True)
        return None
    finally:
        for obj in created_objs:
            data = obj.data if (obj == proxy_obj) else None
            try:
                bpy.data.objects.remove(obj, do_unlink=True)
            except Exception:
                pass
            if data is not None and isinstance(data, bpy.types.PointCloud):
                try:
                    if data.users == 0:
                        bpy.data.pointclouds.remove(data)
                except Exception:
                    pass
        for ng in cloned_trees:
            try:
                bpy.data.node_groups.remove(ng)
            except Exception:
                pass
        for m in created_meshes:
            try:
                bpy.data.meshes.remove(m)
            except Exception:
                pass
        for c in reversed(created_cols):
            try:
                bpy.data.collections.remove(c)
            except Exception:
                pass


def _extract_l1_transforms_from_pointcloud_attrs(tree_obj, num_slots: int):
    if tree_obj.type != "POINTCLOUD" or not tree_obj.data or not hasattr(tree_obj.data, "points"):
        return []
    pc = tree_obj.data
    n = len(pc.points)
    if n == 0:
        return []

    attrs = pc.attributes
    idx_attr = attrs.get("protoIndex") or attrs.get("proto_index") or attrs.get("instance_index")
    rot_attr = attrs.get("orient") or attrs.get("rotation")
    scale_attr = attrs.get("scale") or attrs.get("scales")
    parent_mw = tree_obj.matrix_world

    out = []
    for i in range(n):
        pos = pc.points[i].co
        slot_idx = int(idx_attr.data[i].value) % max(1, num_slots) if idx_attr else 0

        rot_mat = Matrix.Identity(4)
        if rot_attr is not None:
            dt = rot_attr.data_type
            if dt == "QUATERNION":
                q = rot_attr.data[i].value
                rot_mat = Quaternion((q[0], q[1], q[2], q[3])).to_matrix().to_4x4()
            elif dt in {"FLOAT_VECTOR", "FLOAT_COLOR"}:
                v = rot_attr.data[i].vector
                rot_mat = Euler((v[0], v[1], v[2]), "XYZ").to_matrix().to_4x4()

        s_mat = Matrix.Identity(4)
        if scale_attr is not None:
            if scale_attr.data_type in {"FLOAT_VECTOR", "FLOAT_COLOR"}:
                sv = scale_attr.data[i].vector
                s_mat = Matrix.Diagonal((sv[0], sv[1], sv[2], 1.0))
            else:
                sf = float(scale_attr.data[i].value)
                s_mat = Matrix.Scale(sf, 4)

        local_m = Matrix.Translation(pos) @ rot_mat @ s_mat
        out.append((slot_idx, parent_mw @ local_m))
    return out


def _link_object_like(context, new_obj, ref_obj, parent_empty=None):
    if parent_empty is not None:
        new_obj.parent = parent_empty
    if ref_obj is not None and ref_obj.users_collection:
        for col in ref_obj.users_collection:
            col.objects.link(new_obj)
    else:
        context.scene.collection.objects.link(new_obj)


def _find_companion_trunks(context, tree_obj):
    trunks = []
    base = re.sub(r"(_Instancer|_PointCloud|\.\d+$)", "", tree_obj.name, flags=re.IGNORECASE).lower()
    seen = set()

    if tree_obj.parent is not None:
        for ch in tree_obj.parent.children:
            if ch != tree_obj and ch.type == "MESH" and not _is_gn_instancer_obj(ch):
                if not _is_under_prototypes_hint(ch) and not ch.name.startswith("NFM_"):
                    seen.add(ch.as_pointer())
                    trunks.append(ch)
        if tree_obj.parent.type == "MESH" and not _is_gn_instancer_obj(tree_obj.parent):
            if tree_obj.parent.as_pointer() not in seen:
                seen.add(tree_obj.parent.as_pointer())
                trunks.append(tree_obj.parent)

    for obj in context.scene.objects:
        if obj.type != "MESH" or _is_gn_instancer_obj(obj):
            continue
        if obj.as_pointer() in seen or _is_under_prototypes_hint(obj) or obj.name.startswith("NFM_"):
            continue
        nl = obj.name.lower()
        if base and base in nl and ("trunk" in nl or "stem" in nl or "bark" in nl or nl == base):
            seen.add(obj.as_pointer())
            trunks.append(obj)
    return trunks


def _estimate_tree_world_height(context, tree_obj, trunks):
    min_z = math.inf
    max_z = -math.inf
    for tr in trunks:
        for corner in tr.bound_box:
            wz = (tr.matrix_world @ Vector(corner)).z
            min_z = min(min_z, wz)
            max_z = max(max_z, wz)
    if tree_obj.type == "POINTCLOUD" and tree_obj.data and hasattr(tree_obj.data, "points") and len(tree_obj.data.points) > 0:
        pts = tree_obj.data.points
        step = max(1, len(pts) // 256)
        mw = tree_obj.matrix_world
        for i in range(0, len(pts), step):
            wz = (mw @ pts[i].co).z
            min_z = min(min_z, wz)
            max_z = max(max_z, wz)
    if not math.isfinite(min_z) or not math.isfinite(max_z):
        return None
    return max(0.0, max_z - min_z)


# ==============================================================================
# 4. 属性组、Operators 与 N 面板 / File > Import UI
# ==============================================================================


class NaniteFoliageToMeshletSettings(bpy.types.PropertyGroup):
    usd_filepath: StringProperty(
        name="USD 文件路径",
        description="选择从 UE5 / Quixel Bridge 导出的 .usd / .usdc / .usda / .usdz 树资产",
        default="",
        subtype="FILE_PATH",
    )
    auto_metric_scale: BoolProperty(
        name="自动校正米制 (metersPerUnit)",
        description="自动读取 USD metersPerUnit 并换算为真实米制（同时按 upAxis 自动旋转至 Blender Z-up）",
        default=True,
    )
    import_scale: FloatProperty(
        name="额外导入缩放",
        description="在米制归一化基础上叠加的自定义缩放（默认 1.0）",
        default=1.0,
        min=0.001,
        max=100.0,
    )
    place_at_cursor: BoolProperty(
        name="放置到 3D 游标位置",
        description="将导入后的树木根节点放置在当前 3D 游标位置；取消则放在世界原点",
        default=True,
    )
    reuse_existing_protos: BoolProperty(
        name="同树种复用已有枝条原型 Mesh",
        description="多次导入相同 USD 树种时直接共享场景内已烘焙的枝条原型数据块",
        default=True,
    )
    conversion_mode: EnumProperty(
        name="转换模式",
        description="选择如何将 USD 点云树转换为可导出、支持 Meshlet 复用的几何结构",
        items=[
            ("AUTO", "自动 (枝条实例 / 分块)", "嵌套点云自动输出枝条级共享实例；扁平单叶树自动空间分块"),
            ("BRANCH_INSTANCES", "强制枝条共享实例", "将一级枝条烘焙为少数共享原型，外层保持实例化"),
            ("MERGED_MESH", "单网格合并树冠", "将整棵树冠直接抽稀合并为单个 Meshlet 静态网格"),
        ],
        default="AUTO",
    )
    preset: EnumProperty(
        name="树种预设",
        items=[
            ("CONIFER", "针叶松柏 (Pine)", "适合 2~3 亿面级松柏点云：重度枝条级实例 + 细针叶展宽"),
            ("BROADLEAF", "阔叶树 (Aspen/Oak)", "适合 500~1500 万面阔叶树：均衡密度 + 适度放大补偿"),
            ("CUSTOM", "自定义", "手动微调参数"),
        ],
        default="CONIFER",
    )
    proto_target_tris: IntProperty(
        name="单枝条原型上限面数",
        description="每个一级枝条原型最多保留的三角形面数（嵌套枝条模式生效）",
        default=4000,
        min=200,
        max=25000,
    )
    max_branch_instances: IntProperty(
        name="单树最大枝条实例数",
        description="每棵树最多保留的一级枝条实例数量（超出则按均匀空间抽稀并放大补偿）",
        default=320,
        min=16,
        max=2000,
    )
    single_tree_target_tris: IntProperty(
        name="单树合并上限面数",
        description="单级扁平树或“单网格合并”模式下的整树三角形上限",
        default=250000,
        min=10000,
        max=1500000,
    )
    flat_cluster_grid: IntProperty(
        name="扁平树空间分块 (N³)",
        description="扁平单级点云树在自动模式下按 N×N×N 切分为紧凑 AABB 簇，提升 Meshlet 剔除与 LOD 精度（1=不切分）",
        default=2,
        min=1,
        max=4,
    )
    leaf_scale_boost: FloatProperty(
        name="抽稀叶面放大补偿",
        description="当枝条或叶片被抽稀时，对保留几何执行的倍率放大，保证树冠遮蔽饱满度",
        default=1.45,
        min=1.0,
        max=4.0,
    )
    min_leaf_width_m: FloatProperty(
        name="最小叶宽防消融 (m)",
        description="对窄边小于该米制尺寸的细针叶执行零额外面数的局部展宽（避免 Meshlet 量化消失或亚像素 Quad 过绘；0 禁用）",
        default=0.015,
        min=0.0,
        max=0.15,
    )
    force_opaque: BoolProperty(
        name="叶片强制转为纯 Opaque (跑 Meshlet)",
        description="复制并断开 Alpha，确保树叶不走 AlphaMask/Mesh3d 而直走 Meshlet 硬件剔除",
        default=True,
    )
    tag_trunk_meshlet: BoolProperty(
        name="伴生树干自动标为 MESHLET_STATIC",
        description="自动检索同名或同父级树干 Mesh 并打上普通静态 Meshlet 角标",
        default=True,
    )
    bevy_foliage: BoolProperty(
        name="启用引擎植物 Meshlet 简化 (bevy_foliage)",
        description="写入 bevy_foliage=true，使 makemeshlet 对离散叶片开启空间邻近聚类与 sloppy 远景 LOD",
        default=True,
    )
    vlm_occluder_only: BoolProperty(
        name="VLM 仅投射阴影不铺砖 (occluder_only)",
        description="写入 bevy_vlm_occluder_only=true：几何树冠只向地面/建筑投射 VLM 树影，不浪费海量树叶 VLM 砖块",
        default=True,
    )
    vlm_shadow: BoolProperty(
        name="参与静态 VLM 烘焙 (bevy_vlm_shadow)",
        description="取消勾选将写入 bevy_vlm_shadow=false（适用于风吹摆动或可砍伐的动态树木）",
        default=True,
    )
    cast_shadows: BoolProperty(
        name="投射实时阴影 (bevy_cast_shadow)",
        description="是否开启 Meshlet 实时 ShadowMap 投射",
        default=True,
    )
    chunk_name: StringProperty(
        name="Chunk 分块名",
        default="main",
    )
    hide_source_usd: BoolProperty(
        name="转换后非破坏式隐藏原 USD 点云",
        default=True,
    )
    random_seed: IntProperty(
        name="随机种子",
        default=42,
        min=0,
    )
    scan_report: StringProperty(
        name="扫描/导入结果",
        default="",
    )


class NFM_OT_apply_preset(bpy.types.Operator):
    """一键应用针叶或阔叶树的推荐转换参数"""
    bl_idname = "nfm.apply_preset"
    bl_label = "应用树种预设"
    bl_options = {"REGISTER", "UNDO"}

    preset_id: StringProperty(default="CONIFER")

    def execute(self, context):
        s = context.scene.nanite_foliage_settings
        if self.preset_id == "CONIFER":
            s.preset = "CONIFER"
            s.conversion_mode = "AUTO"
            s.proto_target_tris = 3500
            s.max_branch_instances = 320
            s.single_tree_target_tris = 250000
            s.flat_cluster_grid = 2
            s.leaf_scale_boost = 1.65
            s.min_leaf_width_m = 0.018
            s.force_opaque = True
            s.bevy_foliage = True
            s.vlm_occluder_only = True
        elif self.preset_id == "BROADLEAF":
            s.preset = "BROADLEAF"
            s.conversion_mode = "AUTO"
            s.proto_target_tris = 4500
            s.max_branch_instances = 280
            s.single_tree_target_tris = 280000
            s.flat_cluster_grid = 2
            s.leaf_scale_boost = 1.35
            s.min_leaf_width_m = 0.0
            s.force_opaque = True
            s.bevy_foliage = True
            s.vlm_occluder_only = True
        self.report({"INFO"}, f"已应用预设: {self.preset_id}")
        return {"FINISHED"}


class NFM_OT_peek_usd_file(bpy.types.Operator):
    """无需导入 Blender 场景，0.3 秒内直接预检 USD 点云树层级、面数、单位与失效引用"""
    bl_idname = "nfm.peek_usd_file"
    bl_label = "预检 USD 文件 (不加载进视口)"

    def execute(self, context):
        s = context.scene.nanite_foliage_settings
        fpath = bpy.path.abspath(s.usd_filepath)
        if not fpath or not os.path.isfile(fpath):
            self.report({"ERROR"}, "请先选择有效的 .usd / .usdc / .usda / .usdz 文件")
            return {"CANCELLED"}
        if not HAS_PXR:
            s.scan_report = "当前 Blender Python 不含 pxr 模块；点击导入时将自动走临时隔离场景兼容通道。"
            self.report({"WARNING"}, s.scan_report)
            return {"FINISHED"}

        t0 = time.perf_counter()
        try:
            info = _peek_usd_stage(fpath)
        except Exception as exc:
            self.report({"ERROR"}, f"预检失败: {exc}")
            return {"CANCELLED"}
        dt = time.perf_counter() - t0

        kind = "两级嵌套枝条点云" if info["has_nested_l2"] else "单级原型点云"
        rep = [
            f"预检完成 ({dt:.2f}s): {os.path.basename(fpath)}",
            f"• 结构: {kind} | upAxis={info['up_axis']}, metersPerUnit={info['meters_per_unit']:.3f}",
            f"• 树干: {info['trunk_count']} 个 ({info['trunk_faces']:,} 面, 高度≈{info['trunk_height_m']:.2f}m)",
            f"• 一级枝条: {info['l1_instances']:,} 实例 / {info['l1_protos']} 原型 | 预估原始总面数 ≈ {info['estimated_raw_faces']:,}",
            f"• 材质: {info['materials_count']} 个"
            + (f" | 自动修复失效引用: {info['repaired_refs']} 处" if info["repaired_refs"] > 0 else ""),
        ]
        s.scan_report = "\n".join(rep)
        print("[NaniteFoliageImporter]\n" + s.scan_report, flush=True)
        self.report({"INFO"}, f"预检成功：原始 ≈ {info['estimated_raw_faces']:,} 面（{kind}）")
        return {"FINISHED"}


class NFM_OT_import_usd_tree(bpy.types.Operator):
    """直接从 USD 文件导入并抽稀/枝条实例化为 Meshlet 树（全程不进大点数视口卡死）"""
    bl_idname = "nfm.import_usd_tree"
    bl_label = "直接导入 USD 为 Meshlet 树"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(default="", options={"SKIP_SAVE"})

    def execute(self, context):
        s = context.scene.nanite_foliage_settings
        fpath = bpy.path.abspath(self.filepath or s.usd_filepath)
        if not fpath or not os.path.isfile(fpath):
            self.report({"ERROR"}, "请先选择有效的 .usd / .usdc / .usda / .usdz 文件")
            return {"CANCELLED"}

        s.usd_filepath = fpath
        try:
            if HAS_PXR:
                res = _import_usd_via_pxr(context, fpath, s)
            else:
                res = _import_via_temp_scene_fallback(context, fpath, s)
        except Exception as exc:
            self.report({"ERROR"}, f"导入 USD 树失败: {exc}")
            raise

        ref_note = f", 修复引用 {res['repaired_refs']}" if res["repaired_refs"] > 0 else ""
        msg = (
            f"导入完成 ({res['elapsed']:.2f}s): {os.path.basename(fpath)} -> "
            f"树干 {res['trunks']}, 枝条/簇实例 {res['twig_instances']} "
            f"(新烘焙原型 {res['unique_protos']}, 唯一几何 {res['unique_mesh_tris']:,} tris{ref_note})"
        )
        s.scan_report = msg
        print(f"[NaniteFoliageImporter] {msg}", flush=True)
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NFM_OT_import_usd_menu(bpy.types.Operator, ImportHelper):
    """从 File > Import 菜单直接打开文件浏览器导入 Nanite Foliage USD 为 Meshlet 树"""
    bl_idname = "import_scene.nanite_foliage_meshlet"
    bl_label = "Nanite Foliage USD -> Meshlet (.usd/.usdc/.usda/.usdz)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".usd"
    filter_glob: StringProperty(
        default="*.usd;*.usda;*.usdc;*.usdz",
        options={"HIDDEN"},
    )

    def execute(self, context):
        s = context.scene.nanite_foliage_settings
        s.usd_filepath = self.filepath
        return bpy.ops.nfm.import_usd_tree(filepath=self.filepath)


def _menu_func_import(self, context):
    self.layout.operator(
        NFM_OT_import_usd_menu.bl_idname,
        text="Nanite Foliage USD -> Meshlet (.usd/.usdc/.usdz)",
    )


class NFM_OT_scan_usd_trees(bpy.types.Operator):
    """只读扫描当前场景中已存在的 USD PointInstancer 树木结构与比例风险"""
    bl_idname = "nfm.scan_usd_trees"
    bl_label = "扫描场景内已有 POINTCLOUD 树"

    def execute(self, context):
        settings = context.scene.nanite_foliage_settings
        targets = _collect_target_trees(context, require_visible_if_unselected=True)
        if not targets:
            settings.scan_report = "当前场景未找到可见的 POINTCLOUD / GN 树（推荐使用上方直接导入 USD）"
            self.report({"WARNING"}, settings.scan_report)
            return {"CANCELLED"}

        lines = [f"场景内共发现 {len(targets)} 棵点云/GN 树："]
        miniature_warns = 0

        for tree_obj in sorted(targets, key=lambda o: o.name):
            entries, _src_col = _discover_level1_prototypes(tree_obj)
            has_nested = any(e[3] for e in entries)
            trunks = _find_companion_trunks(context, tree_obj)
            height = _estimate_tree_world_height(context, tree_obj, trunks)
            l1_points = len(tree_obj.data.points) if (tree_obj.type == "POINTCLOUD" and tree_obj.data and hasattr(tree_obj.data, "points")) else -1

            kind = "两级嵌套枝条" if has_nested else ("单级原型集合" if entries else "自定义GN散射")
            h_str = f"{height:.2f}m" if height is not None else "未知高度"
            warn_tag = ""
            if height is not None and height < 1.0:
                miniature_warns += 1
                warn_tag = " [⚠微缩比例<1m!]"

            l1_str = f"{l1_points:,}实例" if l1_points >= 0 else "动态点数"
            lines.append(
                f"• {tree_obj.name}: {kind}, 原型={len(entries)}, 一级={l1_str}, 伴生树干={len(trunks)}, 高度={h_str}{warn_tag}"
            )

        if miniature_warns > 0:
            lines.append(f"⚠ 有 {miniature_warns} 棵树高度不足 1m：请先使用 Bevy Pipeline 恢复米制缩放，否则叶片可能低于量化精度！")

        settings.scan_report = "\n".join(lines)
        print("[NaniteFoliageToMeshlet]\n" + settings.scan_report, flush=True)
        self.report({"INFO"}, f"扫描完成：{len(targets)} 棵树" + (f"（含 {miniature_warns} 个微缩警告）" if miniature_warns else ""))
        return {"FINISHED"}


class NFM_OT_restore_source_usd(bpy.types.Operator):
    """恢复显示此前转换时被隐藏的原始场景 USD 点云树对象"""
    bl_idname = "nfm.restore_source_usd"
    bl_label = "恢复隐藏的原始点云树"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        restored = 0
        for obj in context.scene.objects:
            if obj.get("nfm_hidden_source"):
                obj.hide_viewport = False
                obj.hide_render = False
                del obj["nfm_hidden_source"]
                restored += 1
        self.report({"INFO"}, f"已恢复显示 {restored} 个原始 USD 点云树对象")
        return {"FINISHED"}


class NFM_OT_smooth_nfm_trees(bpy.types.Operator):
    """为场景中已导入的树干/枝条/叶片网格开启平滑着色（Zero Overhead 消除近景多边形棱角）"""
    bl_idname = "nfm.smooth_nfm_trees"
    bl_label = "一键平滑已有树枝/叶片法线"
    bl_options = {"REGISTER", "UNDO"}

    @staticmethod
    def _is_nfm_tree_obj(obj) -> bool:
        if obj is None or obj.type != "MESH" or obj.data is None:
            return False
        if bool(obj.get("bevy_foliage")):
            return True
        nl = obj.name.lower()
        ml = obj.data.name.lower()
        if nl.startswith("nfm_") or "_nfm_" in nl or ml.startswith("nfm_"):
            return True
        if (obj.get("bevy_tag") == "MESHLET_STATIC") and any(
            k in nl for k in ("trunk", "twig", "canopy", "cluster", "branch", "leaf", "foliage")
        ):
            return True
        return False

    def execute(self, context):
        selected = list(context.selected_objects)
        candidates = []
        if selected:
            seen_ptrs = set()
            for sel in selected:
                for sub in _collect_subtree_objects(sel):
                    p = sub.as_pointer()
                    if p not in seen_ptrs:
                        seen_ptrs.add(p)
                        candidates.append(sub)
        else:
            candidates = list(context.scene.objects)

        meshes_seen = set()
        smoothed_meshes = 0
        smoothed_polys = 0
        for obj in candidates:
            if selected:
                if obj.type != "MESH" or obj.data is None:
                    continue
            elif not self._is_nfm_tree_obj(obj):
                continue

            mesh = obj.data
            mptr = mesh.as_pointer()
            if mptr in meshes_seen:
                continue
            meshes_seen.add(mptr)

            n_polys = len(mesh.polygons)
            if n_polys <= 0:
                continue
            mesh.polygons.foreach_set("use_smooth", [True] * n_polys)
            mesh.update()
            smoothed_meshes += 1
            smoothed_polys += n_polys

        if smoothed_meshes == 0:
            self.report({"WARNING"}, "未找到可平滑的 NFM 树木网格（可先选中树根或枝条后再试）")
            return {"CANCELLED"}

        msg = f"已平滑着色 {smoothed_meshes} 个树木 Mesh（共 {smoothed_polys:,} 个三角面）"
        context.scene.nanite_foliage_settings.scan_report = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class NFM_OT_convert_usd_trees(bpy.types.Operator):
    """安全将场景内已有的 USD PointInstancer 树转换为“枝条级共享实例”或“空间分块 Meshlet 树”"""
    bl_idname = "nfm.convert_usd_trees"
    bl_label = "转换场景内已有 POINTCLOUD 树"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        t0 = time.perf_counter()
        settings = context.scene.nanite_foliage_settings
        targets = _collect_target_trees(context, require_visible_if_unselected=True)
        if not targets:
            self.report({"WARNING"}, "未找到选中的或可见的 POINTCLOUD / GN 植物")
            return {"CANCELLED"}

        opaque_mat_cache = {}
        baked_proto_cache = {}
        converted_trees = 0
        total_out_instances = 0
        total_out_unique_tris = 0
        tagged_trunks = 0
        miniature_warn_count = 0

        wm = context.window_manager
        wm.progress_begin(0, len(targets))
        try:
            for ti, tree_obj in enumerate(sorted(targets, key=lambda o: o.name)):
                wm.progress_update(ti)
                trunks = _find_companion_trunks(context, tree_obj)
                tree_h = _estimate_tree_world_height(context, tree_obj, trunks)
                if tree_h is not None and tree_h < 1.0:
                    miniature_warn_count += 1
                    print(
                        f"[NaniteFoliageToMeshlet] [警告] '{tree_obj.name}' 世界高度仅 {tree_h:.3f}m（微缩沙盘比例），建议先恢复米制缩放再转 Meshlet！",
                        flush=True,
                    )

                entries, src_col = _discover_level1_prototypes(tree_obj)
                has_nested = any(e[3] for e in entries)
                rng = random.Random(settings.random_seed + ti * 131)

                use_branch_instancing = (
                    settings.conversion_mode == "BRANCH_INSTANCES" and len(entries) > 0
                ) or (
                    settings.conversion_mode == "AUTO" and has_nested and len(entries) > 0
                )

                created_for_tree = 0
                if use_branch_instancing:
                    slot_meshes = []
                    for slot_idx, (slot_name, _is_col, slot_objs, _nested) in enumerate(entries):
                        cache_key = (
                            src_col.as_pointer() if src_col else 0,
                            slot_name,
                            settings.proto_target_tris,
                            round(settings.leaf_scale_boost, 3),
                            round(settings.min_leaf_width_m, 4),
                            settings.force_opaque,
                        )
                        if cache_key in baked_proto_cache:
                            slot_meshes.append(baked_proto_cache[cache_key])
                        else:
                            mesh_name = f"NFM_Proto_{slot_name}_{slot_idx}"
                            baked_mesh, raw_t, out_t = _bake_level1_twig_prototype(
                                context,
                                slot_name,
                                slot_objs,
                                settings.proto_target_tris,
                                settings.leaf_scale_boost,
                                settings.min_leaf_width_m,
                                settings.force_opaque,
                                opaque_mat_cache,
                                rng,
                                mesh_name,
                            )
                            baked_proto_cache[cache_key] = (baked_mesh, out_t)
                            if baked_mesh is not None:
                                total_out_unique_tris += out_t
                            print(
                                f"[NaniteFoliageToMeshlet]   烘焙枝条原型 '{slot_name}': {raw_t:,} -> {out_t:,} tris",
                                flush=True,
                            )
                            slot_meshes.append((baked_mesh, out_t))

                    l1_transforms = _extract_l1_transforms_via_proxy(context, tree_obj, entries, src_col)
                    if l1_transforms is None or len(l1_transforms) == 0:
                        l1_transforms = _extract_l1_transforms_from_pointcloud_attrs(tree_obj, len(entries))

                    valid_transforms = [
                        (sidx, mw)
                        for sidx, mw in l1_transforms
                        if 0 <= sidx < len(slot_meshes) and slot_meshes[sidx][0] is not None
                    ]

                    if valid_transforms:
                        total_l1 = len(valid_transforms)
                        max_inst = max(1, int(settings.max_branch_instances))
                        branch_compensate = 1.0
                        if total_l1 > max_inst:
                            idxs = list(range(total_l1))
                            rng.shuffle(idxs)
                            valid_transforms = [valid_transforms[k] for k in idxs[:max_inst]]
                            branch_compensate = min(1.5, math.sqrt(float(total_l1) / float(len(valid_transforms))))

                        tree_root = bpy.data.objects.new(f"{tree_obj.name}_NFM_Tree", None)
                        tree_root.empty_display_type = "PLAIN_AXES"
                        tree_root.empty_display_size = 0.5
                        tree_root.location = tree_obj.matrix_world.translation.copy()
                        _link_object_like(context, tree_root, tree_obj, None)
                        inv_root = Matrix.Translation(-tree_root.location)
                        scale_comp_mat = Matrix.Scale(branch_compensate, 4)

                        for inst_i, (sidx, mw) in enumerate(valid_transforms):
                            bmesh_data, _out_t = slot_meshes[sidx]
                            inst_obj = bpy.data.objects.new(
                                f"{tree_obj.name}_Twig_{sidx}_{inst_i:03d}",
                                bmesh_data,
                            )
                            inst_obj.matrix_basis = inv_root @ (mw @ scale_comp_mat)
                            _stamp_bevy_tags(
                                inst_obj,
                                settings,
                                is_foliage=settings.bevy_foliage,
                                occ_only=settings.vlm_occluder_only,
                            )
                            _link_object_like(context, inst_obj, tree_obj, tree_root)
                            created_for_tree += 1
                            total_out_instances += 1

                if created_for_tree == 0:
                    depsgraph = context.evaluated_depsgraph_get()
                    proto_cache = {}
                    raw_insts = []
                    t_ptr = tree_obj.as_pointer()
                    for inst in depsgraph.object_instances:
                        if not inst.is_instance or not inst.parent:
                            continue
                        p_orig = getattr(inst.parent, "original", inst.parent)
                        if p_orig.as_pointer() != t_ptr:
                            continue
                        obj_eval = inst.object
                        if obj_eval.type != "MESH" or not obj_eval.data:
                            continue
                        mesh_eval = obj_eval.data
                        if len(mesh_eval.polygons) == 0:
                            continue
                        m_ptr = mesh_eval.as_pointer()
                        if m_ptr not in proto_cache:
                            proto_cache[m_ptr] = _extract_mesh_proto(mesh_eval, obj_eval)
                        tris = proto_cache[m_ptr]["tris"]
                        if tris <= 0:
                            continue
                        raw_insts.append((m_ptr, Matrix(inst.matrix_world), tris, True))

                    if not raw_insts:
                        continue

                    total_src_tris = sum(x[2] for x in raw_insts)
                    if settings.conversion_mode != "MERGED_MESH" and len(raw_insts) <= settings.max_branch_instances:
                        local_mesh_map = {}
                        tree_root = bpy.data.objects.new(f"{tree_obj.name}_NFM_Tree", None)
                        tree_root.empty_display_type = "PLAIN_AXES"
                        tree_root.location = tree_obj.matrix_world.translation.copy()
                        _link_object_like(context, tree_root, tree_obj, None)
                        inv_root = Matrix.Translation(-tree_root.location)

                        for idx_m, m_ptr in enumerate(proto_cache.keys()):
                            m_data = _build_bmesh_from_instances(
                                [(m_ptr, Matrix.Identity(4), proto_cache[m_ptr]["tris"], False)],
                                proto_cache,
                                Matrix.Identity(4),
                                1.0,
                                settings.force_opaque,
                                opaque_mat_cache,
                                settings.min_leaf_width_m,
                                f"NFM_FlatProto_{tree_obj.name}_{idx_m}",
                            )
                            local_mesh_map[m_ptr] = m_data
                            total_out_unique_tris += len(m_data.polygons)

                        for inst_i, (m_ptr, mw, _t, _) in enumerate(raw_insts):
                            inst_obj = bpy.data.objects.new(
                                f"{tree_obj.name}_Part_{inst_i:03d}",
                                local_mesh_map[m_ptr],
                            )
                            inst_obj.matrix_basis = inv_root @ mw
                            _stamp_bevy_tags(
                                inst_obj,
                                settings,
                                is_foliage=settings.bevy_foliage,
                                occ_only=settings.vlm_occluder_only,
                            )
                            _link_object_like(context, inst_obj, tree_obj, tree_root)
                            created_for_tree += 1
                            total_out_instances += 1
                    else:
                        budget = max(10_000, int(settings.single_tree_target_tris))
                        if total_src_tris > budget:
                            idxs = list(range(len(raw_insts)))
                            rng.shuffle(idxs)
                            kept = []
                            accum = 0
                            for idx in idxs:
                                it = raw_insts[idx]
                                if accum + it[2] > budget and kept:
                                    continue
                                kept.append(it)
                                accum += it[2]
                                if accum >= budget:
                                    break
                            boost = max(1.0, float(settings.leaf_scale_boost))
                        else:
                            kept = raw_insts
                            boost = 1.0

                        grid_n = 1 if settings.conversion_mode == "MERGED_MESH" else max(1, int(settings.flat_cluster_grid))
                        if grid_n <= 1:
                            anchor_loc = tree_obj.matrix_world.translation.copy()
                            canopy_mesh = _build_bmesh_from_instances(
                                kept,
                                proto_cache,
                                Matrix.Translation(-anchor_loc),
                                boost,
                                settings.force_opaque,
                                opaque_mat_cache,
                                settings.min_leaf_width_m,
                                f"{tree_obj.name}_NFM_Canopy",
                            )
                            canopy_obj = bpy.data.objects.new(f"{tree_obj.name}_NFM_Canopy", canopy_mesh)
                            canopy_obj.location = anchor_loc
                            _stamp_bevy_tags(
                                canopy_obj,
                                settings,
                                is_foliage=settings.bevy_foliage,
                                occ_only=settings.vlm_occluder_only,
                            )
                            _link_object_like(context, canopy_obj, tree_obj, None)
                            total_out_unique_tris += len(canopy_mesh.polygons)
                            created_for_tree += 1
                            total_out_instances += 1
                        else:
                            pmin = Vector((math.inf, math.inf, math.inf))
                            pmax = Vector((-math.inf, -math.inf, -math.inf))
                            for _mp, mw, _t, _b in kept:
                                pos = mw.translation
                                pmin.x, pmin.y, pmin.z = min(pmin.x, pos.x), min(pmin.y, pos.y), min(pmin.z, pos.z)
                                pmax.x, pmax.y, pmax.z = max(pmax.x, pos.x), max(pmax.y, pos.y), max(pmax.z, pos.z)
                            span = Vector((
                                max(1e-4, pmax.x - pmin.x),
                                max(1e-4, pmax.y - pmin.y),
                                max(1e-4, pmax.z - pmin.z),
                            ))
                            cells = {}
                            for item in kept:
                                pos = item[1].translation
                                gx = min(grid_n - 1, max(0, int((pos.x - pmin.x) / span.x * grid_n)))
                                gy = min(grid_n - 1, max(0, int((pos.y - pmin.y) / span.y * grid_n)))
                                gz = min(grid_n - 1, max(0, int((pos.z - pmin.z) / span.z * grid_n)))
                                cells.setdefault((gx, gy, gz), []).append(item)

                            tree_root = bpy.data.objects.new(f"{tree_obj.name}_NFM_Tree", None)
                            tree_root.empty_display_type = "PLAIN_AXES"
                            tree_root.location = tree_obj.matrix_world.translation.copy()
                            _link_object_like(context, tree_root, tree_obj, None)

                            for (gx, gy, gz), cell_items in sorted(cells.items()):
                                center = sum((it[1].translation for it in cell_items), Vector((0.0, 0.0, 0.0))) / float(len(cell_items))
                                c_mesh = _build_bmesh_from_instances(
                                    cell_items,
                                    proto_cache,
                                    Matrix.Translation(-center),
                                    boost,
                                    settings.force_opaque,
                                    opaque_mat_cache,
                                    settings.min_leaf_width_m,
                                    f"{tree_obj.name}_NFM_Cluster_{gx}{gy}{gz}",
                                )
                                c_obj = bpy.data.objects.new(f"{tree_obj.name}_Cluster_{gx}{gy}{gz}", c_mesh)
                                c_obj.location = center - tree_root.location
                                _stamp_bevy_tags(
                                    c_obj,
                                    settings,
                                    is_foliage=settings.bevy_foliage,
                                    occ_only=settings.vlm_occluder_only,
                                )
                                _link_object_like(context, c_obj, tree_obj, tree_root)
                                total_out_unique_tris += len(c_mesh.polygons)
                                created_for_tree += 1
                                total_out_instances += 1

                if created_for_tree == 0:
                    continue

                if settings.tag_trunk_meshlet:
                    for tr in trunks:
                        _stamp_bevy_tags(tr, settings, is_foliage=False, occ_only=False)
                        tagged_trunks += 1

                if settings.hide_source_usd:
                    tree_obj["nfm_hidden_source"] = True
                    tree_obj.hide_viewport = True
                    tree_obj.hide_render = True

                converted_trees += 1
        finally:
            wm.progress_end()

        if converted_trees == 0:
            self.report({"WARNING"}, "没有成功转换任何 USD 点云树（原型为空或未求值）")
            return {"CANCELLED"}

        elapsed = time.perf_counter() - t0
        warn_msg = f"（⚠ 其中 {miniature_warn_count} 棵高度<1m）" if miniature_warn_count > 0 else ""
        summary = (
            f"转换完成 ({elapsed:.2f}s): {converted_trees} 棵树 -> {total_out_instances} 个实例, "
            f"唯一几何 {total_out_unique_tris:,} tris, 树干打标 {tagged_trunks}{warn_msg}"
        )
        settings.scan_report = summary
        print(f"[NaniteFoliageToMeshlet] {summary}", flush=True)
        self.report({"WARNING" if miniature_warn_count else "INFO"}, summary)
        return {"FINISHED"}


class NFM_PT_panel(bpy.types.Panel):
    bl_label = "Nanite Foliage USD -> Meshlet"
    bl_idname = "NFM_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Nanite Foliage"

    def draw(self, context):
        layout = self.layout
        s = context.scene.nanite_foliage_settings

        imp_box = layout.box()
        imp_box.label(text="1. 直接导入 USD 点云树 (推荐)", icon="IMPORT")
        imp_box.prop(s, "usd_filepath")
        row = imp_box.row(align=True)
        row.operator("nfm.peek_usd_file", text="预检结构", icon="VIEWZOOM")
        op_imp = row.operator("nfm.import_usd_tree", text="导入为 Meshlet 树", icon="OUTLINER_OB_POINTCLOUD")
        op_imp.filepath = s.usd_filepath
        imp_box.prop(s, "auto_metric_scale")
        imp_box.prop(s, "import_scale")
        imp_box.prop(s, "place_at_cursor")
        imp_box.prop(s, "reuse_existing_protos")
        if s.scan_report:
            for line in s.scan_report.split("\n"):
                imp_box.label(text=line)

        cfg_box = layout.box()
        cfg_box.label(text="2. 树种预设与抽稀参数", icon="MOD_BUILD")
        prow = cfg_box.row(align=True)
        op1 = prow.operator("nfm.apply_preset", text="针叶松柏 (Pine)")
        op1.preset_id = "CONIFER"
        op2 = prow.operator("nfm.apply_preset", text="阔叶树 (Aspen)")
        op2.preset_id = "BROADLEAF"
        cfg_box.prop(s, "conversion_mode")
        cfg_box.prop(s, "proto_target_tris")
        cfg_box.prop(s, "max_branch_instances")
        cfg_box.prop(s, "single_tree_target_tris")
        cfg_box.prop(s, "flat_cluster_grid")
        cfg_box.prop(s, "leaf_scale_boost")
        cfg_box.prop(s, "min_leaf_width_m")
        cfg_box.prop(s, "force_opaque")
        cfg_box.prop(s, "random_seed")

        tag_box = layout.box()
        tag_box.label(text="3. Bevy Meshlet & VLM 导出属性", icon="BOOKMARKS")
        tag_box.prop(s, "chunk_name")
        tag_box.prop(s, "tag_trunk_meshlet")
        tag_box.prop(s, "bevy_foliage")
        tag_box.prop(s, "vlm_occluder_only")
        tag_box.prop(s, "vlm_shadow")
        tag_box.prop(s, "cast_shadows")

        scene_box = layout.box()
        scene_box.label(text="4. 已有场景内 POINTCLOUD 兼容转换", icon="FILE_REFRESH")
        scene_box.prop(s, "hide_source_usd")
        scene_box.operator("nfm.scan_usd_trees", icon="VIEWZOOM")
        scene_box.operator("nfm.convert_usd_trees", icon="MESH_DATA")
        scene_box.operator("nfm.smooth_nfm_trees", icon="MOD_SMOOTH")
        scene_box.operator("nfm.restore_source_usd", icon="HIDE_OFF")


CLASSES = (
    NaniteFoliageToMeshletSettings,
    NFM_OT_apply_preset,
    NFM_OT_peek_usd_file,
    NFM_OT_import_usd_tree,
    NFM_OT_import_usd_menu,
    NFM_OT_scan_usd_trees,
    NFM_OT_restore_source_usd,
    NFM_OT_smooth_nfm_trees,
    NFM_OT_convert_usd_trees,
    NFM_PT_panel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.nanite_foliage_settings = bpy.props.PointerProperty(
        type=NaniteFoliageToMeshletSettings
    )
    bpy.types.TOPBAR_MT_file_import.append(_menu_func_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu_func_import)
    del bpy.types.Scene.nanite_foliage_settings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
