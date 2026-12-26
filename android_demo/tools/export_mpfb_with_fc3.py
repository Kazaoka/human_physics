"""Export CC0 MPFB2 human body fused with FaceCapture #3 HighQuality face/ears/neck
+ Exact MuJoCo BIND_POS_VK alignment (eliminates +7.3cm chest/collar shrug!)
+ Natural AIST sloped shoulders (~26 deg), lengthened sleek neck, realistic 7.5-head ratio
+ Bespoke sculpted 3D Sho Hirano (平野紫耀) Center-Part Mash-Wolf hairstyle + satin-matte anisotropic PBR hair tile!

Preserves:
  - Exact 16-bone HPM1 layout and 1024x1024 HPT1 PBR atlas footprint (ZERO VRAM/APK bloat!)
  - Exact identity rest-pose skinning (inv_bind[bi] = translate(-BIND_POS_VK[bi])) -> 100% WYSIWYG on Android!

Outputs (overwrites assets only when --deploy is passed; default writes *_fc3 previews first!):
  - d:/human_physics/android_demo/tools/facecapture3_preview/fc3_{front,34,left,right,back,full}.png
  - d:/human_physics/android_demo/tools/facecapture3_preview/{atlas,normal,orm}_fc3_preview.png
  - d:/human_physics/android_demo/tools/mpfb_human_fc3.blend
"""
from __future__ import annotations

import argparse
from collections import deque
import heapq
import math
import os
from pathlib import Path
import struct
import bpy
import bmesh
from mathutils import Vector, Matrix
import numpy as np

OUT_MODELS = Path(r"d:\human_physics\android_demo\app\src\main\assets\models")
OUT_TOOLS = Path(r"d:\human_physics\android_demo\tools")
OUT_PREV = OUT_TOOLS / "facecapture3_preview"
OUT_PREV.mkdir(parents=True, exist_ok=True)

DATA_ROOT = Path(os.environ["APPDATA"]) / r"Blender Foundation\Blender\5.2\extensions\.user\blender_org\mpfb\data"
FC3_DIR = Path(r"\\TRUENAS\smb\FaceCapture\#3\HighQuality")

BIND_POS_VK = np.array([
    [ 0.000, 0.935, 0.000],  # 0 Pelvis
    [ 0.000, 1.035, 0.000],  # 1 Spine
    [ 0.000, 1.205, 0.000],  # 2 Chest
    [ 0.000, 1.475, 0.000],  # 3 Head
    [-0.195, 1.395, 0.000],  # 4 RUpperArm
    [-0.195, 1.095, 0.000],  # 5 RForearm
    [-0.195, 0.835, 0.000],  # 6 RHand
    [ 0.195, 1.395, 0.000],  # 7 LUpperArm
    [ 0.195, 1.095, 0.000],  # 8 LForearm
    [ 0.195, 0.835, 0.000],  # 9 LHand
    [-0.105, 0.895, 0.000],  # 10 RThigh
    [-0.105, 0.475, 0.000],  # 11 RShin
    [-0.105, 0.065, 0.000],  # 12 RFoot
    [ 0.105, 0.895, 0.000],  # 13 LThigh
    [ 0.105, 0.475, 0.000],  # 14 LShin
    [ 0.105, 0.065, 0.000],  # 15 LFoot
], dtype=np.float32)

HEAD_LIFT_Z = 0.015  # +1.5 cm clean neck elongation in Blender meters


def smoothstep(edge0, edge1, x):
    if np.isscalar(edge0) and np.isscalar(edge1) and edge1 < edge0:
        return 1.0 - smoothstep(edge1, edge0, x)
    denom = np.maximum(1e-6, edge1 - edge0)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def deform_neck_and_shoulders_bl(co: np.ndarray, is_suit: bool = False) -> np.ndarray:
    """Apply identical smooth AIST shoulder slope (~26 deg) + clean neck elongation
    to both Human skin and Suit mesh so ZERO back/collar skin poke-through occurs!
    """
    out = co.copy()
    x, y, z = out[:, 0], out[:, 1], out[:, 2]
    ax = np.abs(x)

    # 1) Natural shoulder & trapezius slope drop (smooth bell over Z=[0.38..0.61]):
    w_sh_z = smoothstep(0.38, 0.50, z) * (1.0 - smoothstep(0.57, 0.635, z))
    sh_lat = smoothstep(0.045, 0.195, ax)
    dz_sh = -w_sh_z * (0.013 + 0.014 * sh_lat)
    w_arm = smoothstep(0.145, 0.195, ax) * smoothstep(0.28, 0.48, z) * (1.0 - smoothstep(0.55, 0.62, z))
    dz_arm = -0.013 * w_arm * (1.0 - w_sh_z)

    # 2) Clean visible neck elongation: lift head/upper-neck smoothly by +HEAD_LIFT_Z (+1.5cm)
    w_head = smoothstep(0.575, 0.635, z)
    dz_head = HEAD_LIFT_Z * w_head

    # 3) Gentle neck slimming (identically on skin & suit!)
    w_neck_slim = smoothstep(0.555, 0.590, z) * (1.0 - smoothstep(0.635, 0.670, z)) * (1.0 - smoothstep(0.065, 0.105, ax))
    out[:, 0] = x * (1.0 - 0.08 * w_neck_slim)

    # 4) Subtle front-only collar neckline opening (applied equally in front; pull underlying torso skin slightly inward so suit ALWAYS stays outside skin!)
    w_col_z = smoothstep(0.49, 0.56, z) * (1.0 - smoothstep(0.60, 0.64, z))
    w_col_x = 1.0 - smoothstep(0.055, 0.115, ax)
    w_front = smoothstep(-0.015, -0.065, y)
    dz_collar = -w_col_z * w_col_x * w_front * 0.014 if is_suit else 0.0

    # Pull torso/shoulder/upper-back skin slightly inward beneath the shirt (ZERO back/collar poke-through!)
    if not is_suit:
        under_shirt_front = (1.0 - smoothstep(0.535, 0.568, z)) * smoothstep(0.15, 0.35, z)
        under_shirt_back = (1.0 - smoothstep(0.562, 0.592, z)) * smoothstep(0.35, 0.48, z) * smoothstep(-0.01, 0.04, y)
        u_sh = np.maximum(under_shirt_front, under_shirt_back)
        out[:, 0] *= (1.0 - 0.038 * u_sh)
        out[:, 1] = y - 0.009 * u_sh * np.sign(y + 0.015)
        out[:, 2] -= 0.005 * under_shirt_back

    out[:, 2] = out[:, 2] + dz_sh + dz_arm + dz_head + dz_collar
    return out


def bl_to_vk(v) -> np.ndarray:
    return np.array([v[0], v[2], -v[1]], dtype=np.float32)


def map_vgroup_to_bone(name: str) -> int:
    n = name.lower()
    if n.endswith("_r"):
        if any(k in n for k in ("hand", "index", "middle", "ring", "pinky", "thumb")): return 6
        if "lowerarm" in n: return 5
        if "upperarm" in n: return 4
        if any(k in n for k in ("foot", "ball")): return 12
        if "calf" in n: return 11
        if "thigh" in n: return 10
        if "clavicle" in n: return 2
    if n.endswith("_l"):
        if any(k in n for k in ("hand", "index", "middle", "ring", "pinky", "thumb")): return 9
        if "lowerarm" in n: return 8
        if "upperarm" in n: return 7
        if any(k in n for k in ("foot", "ball")): return 15
        if "calf" in n: return 14
        if "thigh" in n: return 13
        if "clavicle" in n: return 2
    if n in ("neck_01", "head"): return 3
    if n in ("spine_02", "spine_03"): return 2
    if n == "spine_01": return 1
    if n in ("pelvis", "root"): return 0
    return -1


def load_image_rgba(path: Path, out_w: int, out_h: int) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    sw, sh = img.size[0], img.size[1]
    pix = np.array(img.pixels[:], dtype=np.float32).reshape((sh, sw, 4))
    bpy.data.images.remove(img)
    pix = np.flipud(pix)
    if sw != out_w or sh != out_h:
        ys = np.linspace(0, sh - 1, out_h, dtype=np.float32)
        xs = np.linspace(0, sw - 1, out_w, dtype=np.float32)
        y0 = np.floor(ys).astype(np.int32)
        x0 = np.floor(xs).astype(np.int32)
        y1 = np.minimum(y0 + 1, sh - 1)
        x1 = np.minimum(x0 + 1, sw - 1)
        wy = (ys - y0)[:, None, None]
        wx = (xs - x0)[None, :, None]
        out = ((pix[y0[:, None], x0[None, :]] * (1 - wx) + pix[y0[:, None], x1[None, :]] * wx) * (1 - wy) +
               (pix[y1[:, None], x0[None, :]] * (1 - wx) + pix[y1[:, None], x1[None, :]] * wx) * wy)
    else:
        out = pix
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def save_preview_png(arr_u8: np.ndarray, path: Path) -> None:
    h, w = arr_u8.shape[0], arr_u8.shape[1]
    prev = bpy.data.images.new(path.stem, width=w, height=h, alpha=True)
    prev.colorspace_settings.name = "Non-Color"
    prev.pixels[:] = (np.flipud(arr_u8).astype(np.float32) / 255.0).ravel().tolist()
    prev.filepath_raw = str(path)
    prev.file_format = "PNG"
    prev.save()
    bpy.data.images.remove(prev)


def box_blur_2d(field: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0: return field
    k = 2 * radius + 1
    p = np.pad(field, ((0, 0), (radius, radius)), mode="edge")
    cs = np.concatenate([np.zeros((field.shape[0], 1), dtype=np.float32), np.cumsum(p, axis=1)], axis=1)
    tmp = (cs[:, k:] - cs[:, :-k]) / float(k)
    p2 = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    cs2 = np.concatenate([np.zeros((1, field.shape[1]), dtype=np.float32), np.cumsum(p2, axis=0)], axis=0)
    return (cs2[k:, :] - cs2[:-k, :]) / float(k)


def height_to_normal_u8(height: np.ndarray, strength: float) -> np.ndarray:
    h_pad = np.pad(height, 1, mode="edge")
    dh_dx = ((h_pad[:-2, 2:] + 2.0 * h_pad[1:-1, 2:] + h_pad[2:, 2:]) -
             (h_pad[:-2, :-2] + 2.0 * h_pad[1:-1, :-2] + h_pad[2:, :-2])) * 0.125
    dh_dr = ((h_pad[2:, :-2] + 2.0 * h_pad[2:, 1:-1] + h_pad[2:, 2:]) -
             (h_pad[:-2, :-2] + 2.0 * h_pad[:-2, 1:-1] + h_pad[:-2, 2:])) * 0.125
    nx = -dh_dx * strength
    ny = dh_dr * strength
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty((height.shape[0], height.shape[1], 4), dtype=np.uint8)
    out[..., 0] = np.clip((nx * inv_len * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip((ny * inv_len * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out[..., 2] = np.clip((nz * inv_len * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = 255
    return out


def generate_sho_hirano_hair_textures(w: int = 512, h: int = 1024):
    """High-res Salon Jet-Black Hair with Natural Golden-Yellow Mesh Highlights (黒地に黄色のメッシュ):
      3-column atlas layout (ZERO bumblebee stripes!):
        - Strip 0 u in [0.00, 0.34]: Opaque silky jet-black base shell (with 2 subtle fine golden baby-lights)
        - Strip 1 u in [0.34, 0.67]: Alpha-feathered sleek JET-BLACK hair card (used by ~75% of strands)
        - Strip 2 u in [0.67, 1.00]: Alpha-feathered GOLDEN-YELLOW MESH highlight card (used by ~25% accent strands!)
    UV convention: row 0 = root (Blender v=1), row h-1 = tip (Blender v=0).
    """
    rng = np.random.default_rng(21423)
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    # Local u_loc in [0, 1] inside each of the 3 strips
    s0 = (u < 0.34)
    s1 = (u >= 0.34) & (u < 0.67)
    s2 = (u >= 0.67)
    u_loc = np.where(s0, u / 0.34, np.where(s1, (u - 0.34) / 0.33, (u - 0.67) / 0.33))

    # Fine silky vertical hair fibers (periodic integer harmonics on u_loc -> 100% seamless!)
    strand = np.zeros((h, w), dtype=np.float32)
    for freq, amp, wav in ((18.0, 0.34, 0.007), (40.0, 0.28, 0.005), (84.0, 0.22, 0.0035), (160.0, 0.16, 0.002)):
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        u_w = u_loc + wav * np.sin(v * 6.28318 * (1.0 + freq * 0.008) + ph)
        strand += amp * np.sin(u_w * 2.0 * math.pi * freq + ph)
    strand = np.clip(0.50 + 0.34 * strand, 0.0, 1.0)

    # Asymmetric multi-strand salon yellow-gold mesh (1 primary + 2 fine baby-lights -> organic, NOT twin stripes!)
    u_flow = u_loc + 0.012 * np.sin(v * 4.5 + 0.6) + 0.005 * np.cos(v * 9.0 - 0.3)
    mesh_w = np.zeros((h, w), dtype=np.float32)
    for uc, hw, st in ((0.35, 0.082, 0.96), (0.56, 0.044, 0.84), (0.69, 0.030, 0.72)):
        du_c = np.abs(u_flow - uc)
        rib = (1.0 - smoothstep(hw * 0.30, hw * 1.25, du_c)) * st * (0.72 + 0.42 * strand)
        mesh_w = np.where(s2, np.maximum(mesh_w, rib), mesh_w)
    root_melt = smoothstep(0.06, 0.24, v)
    mesh_w = np.clip(mesh_w * root_melt, 0.0, 1.0)

    # Deep silky Japanese jet-black base + warm salon golden-yellow mesh
    root_dark = 0.66 + 0.34 * smoothstep(0.0, 0.24, v)
    sheen_band = 0.14 * np.exp(-((v - 0.36) / 0.18) ** 2) * (0.45 + 0.55 * strand)
    black_base = np.array([21.0, 22.0, 26.0], dtype=np.float32)
    yellow_mesh = np.array([238.0, 198.0, 52.0], dtype=np.float32)
    black_rgb = black_base[None, None, :] * (root_dark * (0.76 + 0.56 * strand))[..., None] + sheen_band[..., None] * 18.0
    yellow_rgb = yellow_mesh[None, None, :] * ((0.80 + 0.32 * strand) * (0.86 + 0.18 * smoothstep(0.15, 0.85, v)))[..., None] + sheen_band[..., None] * 16.0
    rgb_f = black_rgb * (1.0 - mesh_w[..., None]) + yellow_rgb * mesh_w[..., None]

    albedo = np.empty((h, w, 4), dtype=np.uint8)
    albedo[..., :3] = np.clip(rgb_f + 0.5, 10.0, 250.0).astype(np.uint8)

    # Alpha: Strip 0 (base shell) fully opaque; Strips 1 & 2 (cards) soft silky tapered tips!
    card_edge = np.maximum(0.0, np.sin(u_loc * math.pi)) ** 0.44
    card_len = 0.78 + 0.20 * (
        0.5 + 0.34 * np.sin(u_loc * math.pi * 7.0 + 0.5)
        + 0.16 * np.cos(u_loc * math.pi * 15.0 - 0.4)
    ) + 0.05 * (strand - 0.5)
    tip_alpha = 1.0 - smoothstep(card_len - 0.28, card_len + 0.02, v)
    strand_gap = np.clip(0.86 + 0.44 * strand - 0.38 * smoothstep(0.68, 0.99, v), 0.0, 1.0)
    wisp_alpha = np.clip(card_edge * tip_alpha * strand_gap * 1.30, 0.0, 1.0)
    alpha_f = np.where(s0, 1.0, wisp_alpha)
    albedo[..., 3] = np.clip(alpha_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

    normal = height_to_normal_u8(0.80 * strand, strength=1.5)

    ao_f = np.clip(0.56 + 0.42 * (root_dark * (0.50 + 0.50 * strand)), 0.50, 0.98)
    rough_f = np.clip(0.54 - 0.10 * strand - 0.05 * np.exp(-((v - 0.36) / 0.20) ** 2) + 0.04 * mesh_w, 0.40, 0.62)
    orm = np.empty((h, w, 4), dtype=np.uint8)
    orm[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
    orm[..., 1] = np.clip(rough_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
    orm[..., 2] = 0
    orm[..., 3] = 255
    return albedo, normal, orm


def build_sho_hirano_hair(eye_mid: np.ndarray, fc_co: np.ndarray, h_co: np.ndarray, hair_prev_png: Path,
                          r_ear_bl: np.ndarray | None = None, l_ear_bl: np.ndarray | None = None):
    """Build a natural, stylish Sho Hirano 6:4 Center-Part hairstyle matching both reference photos:
      - Sleek anatomical cranium with airy crown/root lift (NO swim-cap flatness, NO mushroom helmet!)
      - Tasteful narrow inverted-V 6:4 forehead part with long flowing ( ) curtain bangs sweeping across temples/cheeks
      - Ears cleanly visible with soft strands sweeping around/behind the ear into a natural tapered nape
      - 75% sleek jet-black strands + 25% accent golden-yellow mesh highlight strands!
    """
    ex, ey, ez = float(eye_mid[0]), float(eye_mid[1]), float(eye_mid[2])
    skull_m = (h_co[:, 2] > ez + 0.005) & (h_co[:, 2] < ez + 0.14)
    sk_pts = h_co[skull_m]
    skull_y_front = float(np.percentile(sk_pts[:, 1], 0.3))
    skull_y_back = float(np.percentile(sk_pts[:, 1], 99.7))
    skull_z_top = float(np.percentile(sk_pts[:, 2], 99.5))
    skull_x_half = float(np.percentile(np.abs(sk_pts[:, 0]), 98.0))
    neck_m = (h_co[:, 2] > ez - 0.13) & (h_co[:, 2] < ez - 0.05) & (np.abs(h_co[:, 0]) < 0.06)
    neck_y_back = float(np.percentile(h_co[neck_m, 1], 98.0)) if neck_m.any() else (skull_y_back - 0.030)
    print(f"MPFB skull bounds: x_half={skull_x_half:.3f} y_front={skull_y_front:+.3f} y_back={skull_y_back:+.3f} z_top={skull_z_top:+.3f} neck_y_back={neck_y_back:+.3f}")

    # Anchor hair STRICTLY to true MPFB skull front & back (fixes ~23-34mm backward wig shift vs sideburns!)
    # Shift center forward (-7mm from old -0.0375 -> -0.0442) with snug front/back radii hugging real cranium!
    cx = ex
    cy = 0.5 * (skull_y_front + skull_y_back)
    cz = ez + 0.020
    rx = max(0.074, skull_x_half + 0.007)
    ry_front = (cy - skull_y_front) + 0.004   # shell + lift sits ~+7..10mm cleanly outside forehead!
    ry_back  = (skull_y_back - cy) - 0.001    # smooth snug occiput clearance (ZERO +23mm bulge, ZERO kink!)
    rz = max(0.088, (skull_z_top - cz) + 0.007)
    part_az = 0.14  # natural 6:4 off-center part

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def skull_surface(az: float, el: float, lift: float = 0.0) -> np.ndarray:
        """Natural human cranium hugging the true MPFB skull & occiput smoothly into the nape."""
        ce, se = math.cos(el), math.sin(el)
        sa, ca = math.sin(az), math.cos(az)
        ry_dir = ry_front if ca >= 0.0 else ry_back
        crown_mod = 0.97 if se > 0.62 else 1.0
        r_x = rx * (1.0 + 0.01 * max(0.0, ce)) + lift
        r_y = ry_dir + lift
        r_z = rz * crown_mod + lift
        if el < -0.10:
            t_lo = min(1.0, (-0.10 - el) / 0.90)
            r_x *= (1.0 - 0.28 * (t_lo ** 1.10))
            if ca < 0.0:
                r_y *= (1.0 - 0.34 * (t_lo ** 1.15))
        p = np.array([cx + r_x * ce * sa, cy - r_y * ce * ca, cz + r_z * se], dtype=np.float32)
        if ca < -0.15 and el < 0.35:
            # Smooth C1 minimum clearance (no hard kink/star crease on back of head!)
            t_nk = smoothstep(ez - 0.020, ez - 0.075, p[2])
            min_y_back = (skull_y_back + 0.002) * (1.0 - t_nk) + (neck_y_back + 0.006) * t_nk
            back_w = smoothstep(-0.15, -0.60, ca) * smoothstep(0.35, -0.05, el)
            tgt_y = cy + (min_y_back - cy) * math.sqrt(max(0.08, 1.0 - min(0.92, (p[0] / (rx + 0.016)) ** 2)))
            p[1] = max(p[1], p[1] * (1.0 - back_w) + tgt_y * back_w)
        return p

    # ------------------------------------------------------------------
    # MESH A: Sleek Continuous Jet-Black Hair Shell (72 az x 26 el)
    # ------------------------------------------------------------------
    n_az = 72
    n_el = 26
    az_grid = np.linspace(-math.pi, math.pi, n_az, endpoint=False)

    def bottom_edge_el(az: float) -> float:
        d_part = math.atan2(math.sin(az - part_az), math.cos(az - part_az))
        ap = abs(d_part)
        aa = abs(az)
        feather = 0.006 * math.sin(az * 11.0 + 0.4) + 0.004 * math.cos(az * 19.0 - 0.7)

        # Tuck inner base shell cleanly ABOVE the parted V-gap (ZERO black zigzag band across forehead!)
        if ap < 0.44:
            u = ap / 0.44
            return 0.60 - 0.36 * (u ** 1.08) + 0.02 * feather
        elif aa < 1.08:
            # Natural temple hairline sweeping forward smoothly to join 3D sideburn root
            u = (aa - 0.44) / 0.64
            return 0.24 - 0.38 * u + 0.08 * feather
        elif aa < 1.54:
            # Clean ear-revealing arch (shows FC3 ears just like Photos 1 & 2!)
            u = (aa - 1.08) / 0.46
            ear_arch = 0.08 * math.sin(u * math.pi)
            return -0.16 - 0.18 * u + ear_arch + 0.18 * feather
        elif aa < 2.04:
            # Smooth behind-ear descent covering rear hairline into nape
            u = (aa - 1.54) / 0.50
            return -0.34 - 0.54 * smoothstep(0.0, 1.0, u) + 0.18 * feather
        else:
            # Sleek tapered wolf nape covering back-of-neck hairline cleanly!
            u = (aa - 2.04) / (math.pi - 2.04)
            return -0.88 - 0.16 * smoothstep(0.0, 1.0, u) + 0.18 * feather

    # Base shell stays STRICTLY SLEEK & INNER (lift 0.001..0.004m) so Tier-1 & Tier-2 cards NEVER Z-fight!
    p_crown = skull_surface(math.pi, 1.50, lift=0.0025)
    crown_v = bm.verts.new(tuple(p_crown.tolist()))
    rings_outer = []

    for ri in range(1, n_el + 1):
        frac = float(ri) / float(n_el)
        ring = []
        for az_f in az_grid:
            az = float(az_f)
            d_part = math.atan2(math.sin(az - part_az), math.cos(az - part_az))
            el_bot = bottom_edge_el(az)
            f_curve = frac ** 0.94
            el = 1.48 * (1.0 - f_curve) + el_bot * f_curve
            aa = abs(az)

            part_w = smoothstep(0.14, 0.42, frac)
            part_groove = 0.0  # keep inner shell strictly outside upper forehead (ZERO part-apex pinhole!)
            part_banks = (math.exp(-((abs(d_part) - 0.26) / 0.26) ** 2) * max(0.0, math.cos(d_part))
                          * part_w * math.sin(min(1.0, frac * 1.20) * math.pi))
            top_air = 0.0012 * max(0.0, math.sin(el)) * (1.0 - 0.50 * frac)
            occiput_round = 0.0
            base_vol = 0.0033 * (1.0 - 0.48 * (frac ** 1.8)) + 0.0015 * math.sin(frac * math.pi)
            lift = base_vol + top_air + 0.0025 * part_banks + occiput_round

            p = skull_surface(az, el, lift=lift)

            if aa > 1.75 and frac > 0.72:
                t_n = (frac - 0.72) / 0.28
                p[1] -= 0.004 * (t_n ** 1.5)

            ring.append(bm.verts.new(tuple(p.tolist())))
        rings_outer.append(ring)

    inner_rim = []
    for j in range(n_az):
        p_out = np.array(rings_outer[-1][j].co, dtype=np.float32)
        p_in = p_out + np.array([(cx - p_out[0]) * 0.14, (cy - p_out[1]) * 0.14, 0.002], dtype=np.float32)
        inner_rim.append(bm.verts.new(tuple(p_in.tolist())))

    # Base shell maps to OPAQUE STRIP 0 (u in [0.004, 0.336], 3 seamless tiles around head!)
    tiles_around = 3.0
    for j in range(n_az):
        jn = (j + 1) % n_az
        f = bm.faces.new((crown_v, rings_outer[0][jn], rings_outer[0][j]))
        f.smooth = True
        t0 = (float(j) * tiles_around / float(n_az)) % 1.0
        t1 = t0 + tiles_around / float(n_az)
        u0 = 0.004 + t0 * 0.330
        u1 = 0.004 + min(1.0, t1) * 0.330
        for loop, uv in zip(f.loops, ((0.5 * (u0 + u1), 0.995), (u1, 0.96), (u0, 0.96))):
            loop[uv_layer].uv = uv

    for ri in range(n_el - 1):
        v0 = 1.0 - float(ri) / float(n_el); v1 = 1.0 - float(ri + 1) / float(n_el)
        for j in range(n_az):
            jn = (j + 1) % n_az
            f = bm.faces.new((rings_outer[ri][j], rings_outer[ri][jn], rings_outer[ri + 1][jn], rings_outer[ri + 1][j]))
            f.smooth = True
            t0 = (float(j) * tiles_around / float(n_az)) % 1.0
            t1 = t0 + tiles_around / float(n_az)
            u0 = 0.004 + t0 * 0.330
            u1 = 0.334 if t1 > 1.0 else (0.004 + t1 * 0.330)
            for loop, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                loop[uv_layer].uv = uv

    for j in range(n_az):
        jn = (j + 1) % n_az
        f = bm.faces.new((rings_outer[-1][j], rings_outer[-1][jn], inner_rim[jn], inner_rim[j]))
        f.smooth = True
        for loop in f.loops:
            loop[uv_layer].uv = (0.03, 0.06)

    # ------------------------------------------------------------------
    # MESH B: Flowing Alpha-Feathered Hair Cards
    #   is_highlight=False -> Strip 1 (u in [0.35, 0.66]) Sleek Jet Black
    #   is_highlight=True  -> Strip 2 (u in [0.68, 0.99]) Golden-Yellow Mesh!
    # ------------------------------------------------------------------
    def add_flat_wisp(pts: list[np.ndarray], widths: list[float], arch_th: float = 0.0014, is_highlight: bool = False, v_start: float = 1.0):
        n = len(pts)
        w_rings = []
        for i in range(n):
            p = pts[i]
            tang = (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == n - 1 else (pts[i + 1] - pts[i - 1]))
            tang = tang / max(1e-6, float(np.linalg.norm(tang)))
            rad = np.array([(p[0] - cx) / rx, (p[1] - cy) / ry_back, (p[2] - cz) / rz], dtype=np.float32)
            rad = rad - np.dot(rad, tang) * tang
            out_n = rad / max(1e-6, float(np.linalg.norm(rad)))
            side = np.cross(tang, out_n)
            side = side / max(1e-6, float(np.linalg.norm(side)))
            out_n = np.cross(side, tang)
            hw = widths[i] * 0.5
            th = arch_th * (1.0 - 0.80 * float(i) / float(n - 1))
            vl = bm.verts.new(tuple((p - side * hw).tolist()))
            vm = bm.verts.new(tuple((p + out_n * th).tolist()))
            vr = bm.verts.new(tuple((p + side * hw).tolist()))
            w_rings.append((vl, vm, vr))
        u_l, u_r = (0.685, 0.990) if is_highlight else (0.350, 0.660)
        u_m = 0.5 * (u_l + u_r)
        for i in range(n - 1):
            v0 = v_start * (1.0 - float(i) / float(n - 1)); v1 = v_start * (1.0 - float(i + 1) / float(n - 1))
            for a, b, ua, ub in ((0, 1, u_l, u_m), (1, 2, u_m, u_r)):
                try:
                    f = bm.faces.new((w_rings[i][a], w_rings[i][b], w_rings[i + 1][b], w_rings[i + 1][a]))
                    f.smooth = True
                    for loop, uv in zip(f.loops, ((ua, v0), (ub, v0), (ub, v1), (ua, v1))):
                        loop[uv_layer].uv = uv
                except ValueError:
                    pass

    # 28 flowing 2-tier Sho Hirano 6:4 curtain bang cards (strict radial tier separation -> ZERO Z-fighting!)
    for tier_idx, (tier_lift, w_mul, len_mul) in enumerate(((0.0080, 1.08, 1.00), (0.0120, 0.90, 1.10))):
        bang_defs = (
            # (side, az_off, len_el, sw_az, w0, hl_on_top_tier)
            (+1, 0.05, 1.22, +0.62, 0.028, True),  (-1, 0.05, 1.24, -0.64, 0.028, False),
            (+1, 0.15, 1.28, +0.68, 0.032, False), (-1, 0.15, 1.30, -0.68, 0.032, True),
            (+1, 0.27, 1.32, +0.66, 0.034, False), (-1, 0.27, 1.32, -0.66, 0.034, False),
            (+1, 0.41, 1.34, +0.58, 0.036, True),  (-1, 0.41, 1.34, -0.58, 0.036, False),
            (+1, 0.57, 1.32, +0.48, 0.036, False), (-1, 0.57, 1.32, -0.48, 0.036, True),
            (+1, 0.74, 1.28, +0.36, 0.036, False), (-1, 0.74, 1.28, -0.36, 0.036, False),
            (+1, 0.92, 1.24, +0.26, 0.034, False), (-1, 0.92, 1.24, -0.26, 0.034, False),
        )
        for side, az_off, len_el, sw_az, w0, hl in bang_defs:
            is_hl = bool(hl and tier_idx == 1)
            pts, ws = [], []
            for k in range(11):
                t = float(k) / 10.0
                az = part_az + side * az_off + sw_az * (t ** 0.78)
                root_arch = 0.07 * math.sin(min(1.0, t * 2.1) * math.pi) * (1.0 - t)
                el = 1.16 + root_arch - ((len_el + 0.18) * len_mul) * (t ** 1.04)
                lift = tier_lift * (1.0 - 0.18 * t) + 0.004 * math.sin(t * math.pi) + (0.0028 if is_hl else 0.0)
                p = skull_surface(az, el, lift=lift)
                p[1] -= 0.0025 * math.sin(t * math.pi)
                p[0] += side * 0.002 * math.sin(t * math.pi)
                pts.append(p); ws.append(w0 * w_mul * (1.0 - 0.30 * (t ** 1.5)))
            add_flat_wisp(pts, ws, arch_th=0.0012, is_highlight=is_hl)

    # 20 sleek side & behind-ear strands (strict tier lift + smoothly draped neck contour!)
    for side in (-1, +1):
        side_defs = (
            (0.92, 1.42, 1.72, +0.24, 0.0090, False, 0.000), (1.14, 1.40, 1.80, +0.20, 0.0125, True,  0.000),
            (1.38, 1.38, 1.86, +0.16, 0.0090, False, 0.022), (1.64, 1.36, 1.94, +0.12, 0.0090, False, 0.044),
            (1.88, 1.34, 2.02, +0.09, 0.0125, True,  0.064), (2.12, 1.32, 2.08, +0.06, 0.0090, False, 0.076),
            (2.38, 1.30, 2.12, +0.04, 0.0090, False, 0.082), (2.64, 1.28, 2.14, +0.02, 0.0090, False, 0.086),
            (2.88, 1.26, 2.16, +0.01, 0.0090, False, 0.088), (3.06, 1.24, 2.16, +0.00, 0.0090, False, 0.090),
        )
        for az0, el0, sp_el, dr, lift_b, hl, extra_drop in side_defs:
            pts, ws = [], []
            n_k = 12 if extra_drop > 0.01 else 10
            for k in range(n_k):
                t = float(k) / float(n_k - 1)
                az = side * (az0 + dr * t)
                if extra_drop > 0.01 and t > 0.56:
                    u_d = (t - 0.56) / 0.44
                    el_base = el0 - sp_el * 0.56 - (sp_el * 0.30) * u_d
                    p = skull_surface(az, el_base, lift=lift_b * (1.0 - 0.22 * t) + 0.002 * math.sin(t * math.pi) + (0.0028 if hl else 0.0))
                    p[2] -= extra_drop * (u_d ** 1.05)
                    # Drape smoothly inward to hug the real S-curve of the neck (eliminates hanging vertical back curtain!)
                    back_w = smoothstep(1.90, 2.50, abs(az))
                    rad_back = math.sqrt(max(0.15, 1.0 - min(0.85, (p[0] / (rx + 0.020)) ** 2)))
                    nape_y_tgt = neck_y_back * rad_back + 0.012 + (0.003 if hl else 0.0) + 0.007 * (u_d ** 1.8)
                    drape_w = smoothstep(0.05, 0.85, u_d) * back_w
                    p[1] = p[1] * (1.0 - drape_w) + nape_y_tgt * drape_w
                    p[0] *= (1.0 + 0.025 * (u_d ** 1.4))
                else:
                    el = el0 - sp_el * t
                    p = skull_surface(az, el, lift=lift_b * (1.0 - 0.25 * t) + 0.002 * math.sin(t * math.pi) + (0.0028 if hl else 0.0))
                pts.append(p); ws.append(0.036 * (1.0 - 0.30 * (t ** 1.5)))
            add_flat_wisp(pts, ws, arch_th=0.0011, is_highlight=hl)

    # 30 sleek occiput-to-nape +8cm lengthened neo-wolf wisps (smooth S-curve hugging neck -> ZERO hanging gap!)
    for tier_idx, (el_start, el_span, lift_top, w_base, drop_m) in enumerate((
        (0.46, 1.50, 0.0080, 0.042, 0.082),
        (0.86, 1.82, 0.0118, 0.036, 0.088),
    )):
        cnt = 16 if tier_idx == 0 else 14
        for i in range(cnt):
            fx = (float(i) / float(cnt - 1) - 0.5) * 2.04
            az = math.pi + fx * 0.96 + (0.04 if tier_idx == 1 else 0.0)
            is_hl = (tier_idx == 1) and (i in (2, 5, 8, 11))
            side_taper = 1.0 - 0.30 * (abs(fx) ** 1.4)
            loc_drop = drop_m * side_taper
            pts, ws = [], []
            for k in range(12):
                t = float(k) / 11.0
                if t <= 0.56:
                    el = el_start - el_span * t
                    lift = lift_top * (1.0 - 0.22 * t) + 0.0020 * math.sin(t * math.pi) + (0.0028 if is_hl else 0.0)
                    p = skull_surface(az, el, lift=lift)
                else:
                    u_d = (t - 0.56) / 0.44
                    el = el_start - el_span * (0.56 + 0.24 * u_d)
                    lift = lift_top * (1.0 - 0.25 * t) + 0.0020 * math.sin(t * math.pi) + (0.0028 if is_hl else 0.0)
                    p = skull_surface(az, el, lift=lift)
                    p[2] -= loc_drop * (u_d ** 1.02)
                    rad_back = math.sqrt(max(0.15, 1.0 - min(0.85, (p[0] / (rx + 0.020)) ** 2)))
                    nape_y_tgt = neck_y_back * rad_back + 0.012 + (0.0035 if tier_idx == 1 else 0.0) + (0.0025 if is_hl else 0.0) + 0.008 * (u_d ** 1.8)
                    drape_w = smoothstep(0.05, 0.85, u_d)
                    p[1] = p[1] * (1.0 - drape_w) + nape_y_tgt * drape_w
                    p[0] *= (1.0 + 0.025 * (u_d ** 1.4))
                pts.append(p); ws.append(w_base * (1.0 - 0.36 * (t ** 1.5)))
            add_flat_wisp(pts, ws, arch_th=0.0011, is_highlight=is_hl)

    # Position-matched layered 3D Sideburn (もみあげ) meshes overlapping the exact measured FC3 texture sideburns!
    # Measured FC3 pre-ear dark sideburn span: z in [0.655..0.742], y in [-0.096..-0.060] (strictly in front of ear pinna!)
    for side, ear_pt in ((-1, r_ear_bl), (+1, l_ear_bl)):
        if ear_pt is None:
            continue
        ex_e, ey_e, ez_e = float(ear_pt[0]), float(ear_pt[1]), float(ear_pt[2])
        ear_front_y = ey_e - 0.015  # stay cleanly anterior to the white ear helix/tragus!
        sb_mask = (
            (np.sign(fc_co[:, 0]) == side)
            & (fc_co[:, 1] > -0.106)
            & (fc_co[:, 1] < ear_front_y + 0.006)
            & (fc_co[:, 2] > 0.650)
            & (fc_co[:, 2] < 0.748)
        )
        # 9 silky layered tapered jet-black wisps following the natural curved FC3 sideburn contour!
        # (dy_from_ear_front, z_top, z_bot, w_root, x_lift, is_outer_tier)
        sb_defs = (
            # Rear pre-tragus locks (cleanly in front of ear edge, tapering softly to earlobe base)
            (+0.000, 0.758, 0.662, 0.012, 0.0014, False),
            (-0.005, 0.760, 0.658, 0.014, 0.0018, True),
            # Dense core sideburn locks directly overlapping FC3 texture sideburn mass
            (-0.011, 0.762, 0.658, 0.015, 0.0020, False),
            (-0.017, 0.764, 0.662, 0.015, 0.0021, True),
            (-0.023, 0.765, 0.670, 0.014, 0.0019, False),
            # Soft wispy anterior temple-to-cheek transition strands matching FC3 feathery front curve
            (-0.029, 0.766, 0.682, 0.013, 0.0017, True),
            (-0.035, 0.766, 0.695, 0.012, 0.0016, False),
            (-0.041, 0.765, 0.708, 0.012, 0.0015, True),
            (-0.046, 0.763, 0.720, 0.011, 0.0013, False),
        )
        for dy_sb, z_top_sb, z_bot_sb, w_sb, x_lift, is_outer in sb_defs:
            pts, ws = [], []
            n_k = 10
            for k in range(n_k):
                t = float(k) / float(n_k - 1)
                z_p = z_top_sb * (1.0 - t) + z_bot_sb * t
                # Gentle natural forward curve toward cheek/jaw tip
                y_p = float(np.clip(ear_front_y + dy_sb - 0.003 * (t ** 1.4), -0.104, ear_front_y + 0.004))
                near_fc = fc_co[
                    sb_mask
                    & (np.abs(fc_co[:, 2] - z_p) < 0.012)
                    & (np.abs(fc_co[:, 1] - y_p) < 0.012)
                ]
                if len(near_fc) >= 3:
                    x_surf = float(np.percentile(np.abs(near_fc[:, 0]), 75))
                elif z_p > 0.738:
                    near_hi = fc_co[sb_mask & (fc_co[:, 2] > 0.720) & (np.abs(fc_co[:, 1] - y_p) < 0.016)]
                    x_surf = float(np.percentile(np.abs(near_hi[:, 0]), 70)) if len(near_hi) >= 3 else 0.072
                    x_surf -= 0.003 * (1.0 - t)
                else:
                    x_surf = max(0.064, abs(ex_e) - 0.008)
                lift_t = x_lift * math.sin(min(1.0, t * 1.18) * math.pi * 0.85) + (0.0006 if is_outer else 0.0)
                if t < 0.14:
                    lift_t *= (t / 0.14)
                x_p = side * (x_surf + lift_t)
                pts.append(np.array([x_p, y_p, z_p], dtype=np.float32))
                ws.append(w_sb * (1.0 - 0.60 * (t ** 1.35)))
            add_flat_wisp(pts, ws, arch_th=0.0006, is_highlight=False, v_start=0.94)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    hair_me = bpy.data.meshes.new("ShoHirano_Hair")
    bm.to_mesh(hair_me)
    bm.free()
    hair_me.polygons.foreach_set("use_smooth", [True] * len(hair_me.polygons))
    hair_me.update()

    hair_obj = bpy.data.objects.new("ShoHirano_Hair", hair_me)
    bpy.context.collection.objects.link(hair_obj)

    h_mat = bpy.data.materials.new("ShoHair_Mat")
    h_mat.use_nodes = True
    nt = h_mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    htex = nt.nodes.new("ShaderNodeTexImage")
    htex.image = bpy.data.images.load(str(hair_prev_png), check_existing=False)
    nt.links.new(htex.outputs["Color"], bsdf.inputs["Base Color"])
    # Blender 5.2 alpha cutout matching WebGL2/Vulkan (alpha < 0.35 discard) — eliminates stochastic HASHED stippling!
    if "Alpha" in bsdf.inputs:
        aclip = nt.nodes.new("ShaderNodeMath")
        aclip.operation = "GREATER_THAN"
        aclip.inputs[1].default_value = 0.35
        nt.links.new(htex.outputs["Alpha"], aclip.inputs[0])
        nt.links.new(aclip.outputs["Value"], bsdf.inputs["Alpha"])
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.68
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.28
    if hasattr(h_mat, "surface_render_method"):
        h_mat.surface_render_method = "DITHERED"
    hair_obj.data.materials.clear()
    hair_obj.data.materials.append(h_mat)

    print(f"Built sleek Sho Hirano Center-Part Mash-Wolf hair: verts={len(hair_me.vertices)} polys={len(hair_me.polygons)}")
    ha_chk = np.empty(len(hair_me.vertices) * 3, dtype=np.float32)
    hair_me.vertices.foreach_get("co", ha_chk); ha_chk = ha_chk.reshape(-1, 3)
    for z_chk in (0.68, 0.72, 0.75, 0.77, 0.79, 0.81):
        mh_c = np.abs(h_co[:, 2] - z_chk) < 0.010
        ma_c = np.abs(ha_chk[:, 2] - z_chk) < 0.010
        if mh_c.any() and ma_c.any():
            print(f"  hair_chk z={z_chk:.2f}: MPFB y=[{h_co[mh_c,1].min():+.4f},{h_co[mh_c,1].max():+.4f}] HAIR y=[{ha_chk[ma_c,1].min():+.4f},{ha_chk[ma_c,1].max():+.4f}]")
    return hair_obj


def compute_fc3_alignment_and_crop(fc_obj, albedo_u8: np.ndarray):
    """Align FC3 (raw cm, tilted) cleanly into MPFB2 head space (m, +X left, -Y front, +Z up),
    and crop out the black hairnet cap + red/white shirt scrap + extreme wispy back hair.
    """
    me = fc_obj.data
    n_v = len(me.vertices)
    co = np.empty(n_v * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    ah, aw = albedo_u8.shape[0], albedo_u8.shape[1]
    uv_d = me.uv_layers.active.data
    uv_v = np.zeros((n_v, 2), dtype=np.float32)
    seen = np.zeros(n_v, dtype=np.bool_)
    for p in me.polygons:
        for li, vi in zip(p.loop_indices, p.vertices):
            if not seen[vi]:
                uv_v[vi] = uv_d[li].uv
                seen[vi] = True

    px = np.clip((uv_v[:, 0] * (aw - 1)).astype(np.int32), 0, aw - 1)
    py = np.clip(((1.0 - uv_v[:, 1]) * (ah - 1)).astype(np.int32), 0, ah - 1)
    rgb = albedo_u8[py, px, :3].astype(np.float32) / 255.0
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]

    def landmark(tx, ty, rad=18):
        u0 = tx / 1024.0; v0 = 1.0 - ty / 1024.0
        d2 = (uv_v[:, 0] - u0) ** 2 + (uv_v[:, 1] - v0) ** 2
        m = d2 < (rad / 1024.0) ** 2
        return co[m].mean(axis=0)

    r_ear = landmark(198, 225, 22)
    l_ear = landmark(902, 725, 22)

    def pupil(tx, ty, rad=24):
        u0 = tx / 1024.0; v0 = 1.0 - ty / 1024.0
        d2 = (uv_v[:, 0] - u0) ** 2 + (uv_v[:, 1] - v0) ** 2
        # Isolate true dark neutral iris circle (rejects skin & warm lashes/brows!)
        rb = rgb[:, 0] - rgb[:, 2]
        m = (d2 < (rad / 1024.0) ** 2) & (lum < 0.34) & (rb < 0.13)
        if m.sum() < 15:
            m = (d2 < (rad / 1024.0) ** 2) & (lum < 0.28)
        if m.sum() < 10:
            m = d2 < (12 / 1024.0) ** 2
        return co[m].mean(axis=0), uv_v[m].mean(axis=0)

    # Exact measured iris centroids in diffuse_albedo_1k.png: R=(567,311), L=(721,415)
    r_eye, r_eye_uv = pupil(567, 311, 22)
    l_eye, l_eye_uv = pupil(721, 415, 22)
    print(f"FC3 iris uv(1024px): R=({r_eye_uv[0]*1024:.1f},{(1-r_eye_uv[1])*1024:.1f}) L=({l_eye_uv[0]*1024:.1f},{(1-l_eye_uv[1])*1024:.1f})")
    mouth = landmark(525, 478, 16)
    fore_m = landmark(668, 302, 14)

    x_ax = l_eye - r_eye
    ear_x = l_ear - r_ear
    ear_x /= np.linalg.norm(ear_x)
    x_ax = x_ax / np.linalg.norm(x_ax)
    x_ax = 0.70 * x_ax + 0.30 * ear_x
    x_ax /= np.linalg.norm(x_ax)

    eye_mid = 0.5 * (r_eye + l_eye)
    z_raw = (fore_m - mouth)
    z_raw = z_raw - np.dot(z_raw, x_ax) * x_ax
    z_ax = z_raw / np.linalg.norm(z_raw)
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= np.linalg.norm(y_ax)

    nose = landmark(565, 425, 16)
    if np.dot(nose - eye_mid, y_ax) > 0:
        z_ax = -z_ax
        y_ax = np.cross(z_ax, x_ax)
        y_ax /= np.linalg.norm(y_ax)
    R_raw_to_head = np.stack([x_ax, y_ax, z_ax], axis=0)
    print(f"FC3 det(R)={np.linalg.det(R_raw_to_head):+.4f} eye_sep={np.linalg.norm(l_eye-r_eye):.3f}cm ear_sep={np.linalg.norm(l_ear-r_ear):.3f}cm")

    p1 = np.array([452.0, 148.0], dtype=np.float32)
    p2 = np.array([882.0, 456.0], dtype=np.float32)
    dv_line = p2 - p1
    dn_in = np.array([-dv_line[1], dv_line[0]], dtype=np.float32)
    if dn_in[1] < 0: dn_in = -dn_in
    dn_in /= np.linalg.norm(dn_in)
    albedo_f = albedo_u8[..., :3].astype(np.float32) / 255.0
    lum_2d = 0.299 * albedo_f[..., 0] + 0.587 * albedo_f[..., 1] + 0.114 * albedo_f[..., 2]
    band_pts = []
    for t in np.linspace(0.18, 0.82, 13):
        base = p1 + t * dv_line
        dark_pos = []
        for s in np.linspace(-30.0, 30.0, 61):
            pt = base + s * dn_in
            ix = int(np.clip(round(pt[0]), 0, aw - 1))
            iy = int(np.clip(round(pt[1]), 0, ah - 1))
            if lum_2d[iy, ix] < 0.14:
                dark_pos.append(s)
        if dark_pos:
            band_pts.append(base + (max(dark_pos) + 5.0) * dn_in)
    if len(band_pts) >= 5:
        bp = np.array(band_pts)
        mean_b = bp.mean(axis=0)
        _, _, vt = np.linalg.svd(bp - mean_b)
        t_dir = vt[0]
        n_in = np.array([-t_dir[1], t_dir[0]], dtype=np.float32)
        if np.dot(n_in, dn_in) < 0: n_in = -n_in
    else:
        mean_b = 0.5 * (p1 + p2) + 8.0 * dn_in
        n_in = dn_in

    local_cm = (co - eye_mid[None, :]) @ R_raw_to_head.T
    uv_tl = np.stack([uv_v[:, 0] * 1024.0, (1.0 - uv_v[:, 1]) * 1024.0], axis=-1)
    signed_fore = (uv_tl - mean_b[None, :]) @ n_in
    in_brow_eye = (local_cm[:, 2] > -2.5) & (local_cm[:, 2] < 2.2) & (np.abs(local_cm[:, 0]) < 6.5) & (local_cm[:, 1] < 3.0)
    neck_cut_z = -13.4
    is_shirt_uv = (uv_tl[:, 0] < 360.0) & (uv_tl[:, 1] > 700.0)
    is_skin_or_ear = (rgb[:, 0] > 0.14) & (rgb[:, 0] > rgb[:, 2] * 1.12)
    is_back_wisp = (local_cm[:, 1] > 9.8) & (local_cm[:, 2] < 3.0) & (lum < 0.11)
    # Keep FULL FC3 ears & natural sideburn base (do NOT carve raw jagged temple notch in front of ears!)
    is_temple_hair = (np.abs(local_cm[:, 0]) > 7.4) & (local_cm[:, 1] > 5.5) & (local_cm[:, 2] > 1.8) & (lum < 0.055) & (~is_skin_or_ear)
    is_neck_back_dark = (local_cm[:, 2] < -4.0) & (local_cm[:, 1] > 7.2) & (lum < 0.09)
    # Keep ~8mm more real FC3 forehead skin above eyebrows (still strictly below hairnet!) and FULL jawline/ears,
    # while trimming dangling lower-side-neck triangle tabs cleanly along the natural jawline!
    side_neck_z = neck_cut_z + 2.2 * smoothstep(3.2, 8.2, local_cm[:, 1])
    keep_v = (
        ((signed_fore > 2.5) | ((np.abs(local_cm[:, 0]) > 6.8) & (local_cm[:, 2] < 1.6) & is_skin_or_ear & (lum > 0.10)))
        & (local_cm[:, 2] > side_neck_z)
        & (~is_shirt_uv)
        & (~is_back_wisp)
        & (~is_temple_hair)
        & (~is_neck_back_dark)
        & (lum > 0.030)
    )
    keep_v &= ~((signed_fore < 14.0) & (lum < 0.22) & (~in_brow_eye) & (local_cm[:, 2] > 1.4))
    keep_v &= ~((local_cm[:, 1] > 10.6) & (local_cm[:, 2] < 2.5))

    keep_polys = [pi for pi, p in enumerate(me.polygons) if all(keep_v[vi] for vi in p.vertices)]
    adj = {}
    for pi in keep_polys:
        for vi in me.polygons[pi].vertices:
            adj.setdefault(vi, []).append(pi)
    vis = set(); best_comp = []
    for pi in keep_polys:
        if pi in vis: continue
        comp = []; q = deque([pi]); vis.add(pi)
        while q:
            cur = q.popleft(); comp.append(cur)
            for vi in me.polygons[cur].vertices:
                for nb in adj.get(vi, ()):
                    if nb not in vis:
                        vis.add(nb); q.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp
    print(f"FC3 crop: {len(me.polygons)} -> {len(keep_polys)} -> {len(best_comp)} largest component tris")

    used_verts = set(); uv_pts = []
    for pi in best_comp:
        p = me.polygons[pi]
        for li, vi in zip(p.loop_indices, p.vertices):
            used_verts.add(vi); uv_pts.append(uv_d[li].uv)
    uv_pts = np.array(uv_pts, dtype=np.float32)
    uv_min = np.clip(uv_pts.min(axis=0) - 0.008, 0.0, 1.0)
    uv_max = np.clip(uv_pts.max(axis=0) + 0.008, 0.0, 1.0)

    r_eye_loc = (r_eye - eye_mid) @ R_raw_to_head.T
    l_eye_loc = (l_eye - eye_mid) @ R_raw_to_head.T
    r_ear_loc = (r_ear - eye_mid) @ R_raw_to_head.T
    l_ear_loc = (l_ear - eye_mid) @ R_raw_to_head.T
    uv_list = sorted(used_verts)
    skin_samp = rgb[uv_list]; loc_samp = local_cm[uv_list]
    ch_m = (np.abs(loc_samp[:, 0]) > 2.0) & (np.abs(loc_samp[:, 0]) < 5.5) & (loc_samp[:, 2] > -5.5) & (loc_samp[:, 2] < -1.5)
    fc_skin_rgb = skin_samp[ch_m].mean(axis=0) if ch_m.any() else np.array([0.69, 0.45, 0.34], np.float32)
    return dict(
        co_local_cm=local_cm, keep_polys=best_comp, uv_min=uv_min, uv_max=uv_max,
        r_eye_uv=r_eye_uv, l_eye_uv=l_eye_uv, r_eye_loc=r_eye_loc, l_eye_loc=l_eye_loc,
        r_ear_loc=r_ear_loc, l_ear_loc=l_ear_loc,
        fc_skin_rgb=fc_skin_rgb, neck_cut_z=neck_cut_z, albedo_u8=albedo_u8,
    )


def compute_fc3_boundary_feather_maps(
    fc_obj,
    fc_co: np.ndarray,
    uv_min: np.ndarray,
    uv_max: np.ndarray,
    mpfb_eye_mid: np.ndarray,
    r_ear_bl: np.ndarray | None,
    l_ear_bl: np.ndarray | None,
    grid_res: int = 512,
):
    """Compute exact 3D geodesic millimeter distances from:
      - skin boundaries (えら/jaw/neck/forehead/outer-rear-ear rim) -> 10..20mm smooth feather to MPFB skin color
      - sideburn/temple hair boundaries (もみあげ) -> 10..20mm smooth feather to jet-black hair color
    Strictly protects visible ear pinna/helix folds and core facial features!
    Returns (dist_skin_mm, dist_sb_mm, in_ear_pinna, in_sb_zone, in_mesh) at grid_res x grid_res (row 0 = top!).
    """
    me = fc_obj.data
    n_v = len(me.vertices)
    uv_src = me.uv_layers["UVMap"].data
    uv_crop = np.zeros((n_v, 2), dtype=np.float32)
    seen = np.zeros(n_v, dtype=np.bool_)
    du_inv = 1.0 / max(1e-5, float(uv_max[0] - uv_min[0]))
    dv_inv = 1.0 / max(1e-5, float(uv_max[1] - uv_min[1]))

    edge_count = {}
    adj = [[] for _ in range(n_v)]
    tris = []
    for p in me.polygons:
        vs = list(p.vertices)
        for li, vi in zip(p.loop_indices, vs):
            if not seen[vi]:
                bu, bv = uv_src[li].uv
                uv_crop[vi, 0] = float(np.clip((bu - uv_min[0]) * du_inv, 0.0, 1.0))
                uv_crop[vi, 1] = float(np.clip((bv - uv_min[1]) * dv_inv, 0.0, 1.0))
                seen[vi] = True
        for ii in range(len(vs)):
            a, b = int(vs[ii]), int(vs[(ii + 1) % len(vs)])
            ek = (a, b) if a < b else (b, a)
            edge_count[ek] = edge_count.get(ek, 0) + 1
        if len(vs) == 3:
            tris.append((vs[0], vs[1], vs[2]))
    for (a, b) in edge_count:
        d_mm = float(np.linalg.norm(fc_co[a] - fc_co[b])) * 1000.0
        adj[a].append((b, d_mm))
        adj[b].append((a, d_mm))

    bnd_v = np.zeros(n_v, dtype=np.bool_)
    for (a, b), c in edge_count.items():
        if c == 1:
            bnd_v[a] = True
            bnd_v[b] = True

    ez = float(mpfb_eye_mid[2])
    ear_y_ref = float(0.5 * (r_ear_bl[1] + l_ear_bl[1])) if (r_ear_bl is not None and l_ear_bl is not None) else -0.050
    ear_front_y = ear_y_ref - 0.014

    # Ear pinna protection (visible curved ear helix/concha/earlobe — keep crisp 3D shading!)
    is_ear_pinna = (
        (np.abs(fc_co[:, 0]) > 0.073)
        & (fc_co[:, 1] > ear_front_y - 0.002)
        & (fc_co[:, 2] > ez - 0.062)
        & (fc_co[:, 2] < ez + 0.004)
    )
    # Pre-ear sideburn hair strip zone (strictly above earlobe bottom to keep cheek & earlobe clean!)
    in_sb_zone = (
        (np.abs(fc_co[:, 0]) > 0.055)
        & (fc_co[:, 1] > ear_front_y - 0.038)
        & (fc_co[:, 1] < ear_front_y + 0.008)
        & (fc_co[:, 2] > ez - 0.060)
        & (fc_co[:, 2] < ez + 0.022)
        & (~is_ear_pinna)
    )
    # Exclude central nose/eyes/mouth interior holes (e.g. nostril edge!) from EVER becoming boundary feather seeds!
    in_face_holes_prot = (np.abs(fc_co[:, 0]) < 0.038) & (fc_co[:, 2] > ez - 0.072) & (fc_co[:, 2] < ez + 0.004)
    # Classify outer boundary vertices: skin boundary (えら/jaw/neck/forehead/behind-ear) vs sideburn/temple hair boundary
    sb_bnd_seeds = np.nonzero(bnd_v & in_sb_zone & (fc_co[:, 2] > ez - 0.036) & (fc_co[:, 1] > ear_front_y - 0.034))[0]
    skin_bnd_seeds = np.nonzero(
        bnd_v & (~in_face_holes_prot) & (
            (fc_co[:, 2] < ez - 0.048)      # eh/jaw/under-chin/neck rim
            | (fc_co[:, 2] > ez + 0.004)    # upper forehead rim
            | ((fc_co[:, 1] > ear_front_y + 0.012) & (~is_ear_pinna))  # behind-ear/neck rim
        )
    )[0]

    def dijkstra_mm(seeds):
        dist = np.full(n_v, 999.0, dtype=np.float32)
        hq = []
        for s in seeds:
            si = int(s)
            dist[si] = 0.0
            hq.append((0.0, si))
        heapq.heapify(hq)
        while hq:
            d, u = heapq.heappop(hq)
            if d > dist[u] or d > 42.0:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(hq, (nd, v))
        return dist

    v_d_skin = dijkstra_mm(skin_bnd_seeds)
    v_d_sb = dijkstra_mm(sb_bnd_seeds)
    # Also seed sideburn zone directly at temple top rim (z > ez+0.006, |x| > 0.050) for smooth hair-color feather!
    print(f"FC3 geodesic seeds: skin_bnd={len(skin_bnd_seeds)} sb_bnd={len(sb_bnd_seeds)} ear_pinna={int(is_ear_pinna.sum())} sb_zone={int(in_sb_zone.sum())}")

    # Fast pure-numpy barycentric rasterizer onto grid_res x grid_res (row 0 = top, matches atlas array!)
    G = int(grid_res)
    d_skin_g = np.full((G, G), 999.0, dtype=np.float32)
    d_sb_g = np.full((G, G), 999.0, dtype=np.float32)
    ear_g = np.zeros((G, G), dtype=np.float32)
    sbz_g = np.zeros((G, G), dtype=np.float32)
    in_m = np.zeros((G, G), dtype=np.float32)

    uv_px = np.empty_like(uv_crop)
    uv_px[:, 0] = uv_crop[:, 0] * float(G - 1)
    uv_px[:, 1] = (1.0 - uv_crop[:, 1]) * float(G - 1)
    ear_f = is_ear_pinna.astype(np.float32)
    sbz_f = in_sb_zone.astype(np.float32)

    for a, b, c in tris:
        x0, y0 = uv_px[a, 0], uv_px[a, 1]
        x1, y1 = uv_px[b, 0], uv_px[b, 1]
        x2, y2 = uv_px[c, 0], uv_px[c, 1]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-5:
            continue
        ix0 = max(0, int(math.floor(min(x0, x1, x2))))
        ix1 = min(G - 1, int(math.ceil(max(x0, x1, x2))))
        iy0 = max(0, int(math.floor(min(y0, y1, y2))))
        iy1 = min(G - 1, int(math.ceil(max(y0, y1, y2))))
        if ix1 < ix0 or iy1 < iy0:
            continue
        xs = np.arange(ix0, ix1 + 1, dtype=np.float32)[None, :]
        ys = np.arange(iy0, iy1 + 1, dtype=np.float32)[:, None]
        inv_d = 1.0 / denom
        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) * inv_d
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) * inv_d
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not mask.any():
            continue
        sub_m = in_m[iy0:iy1 + 1, ix0:ix1 + 1]
        sub_m[mask] = 1.0
        ds = d_skin_g[iy0:iy1 + 1, ix0:ix1 + 1]
        ds[mask] = (w0 * v_d_skin[a] + w1 * v_d_skin[b] + w2 * v_d_skin[c])[mask]
        db = d_sb_g[iy0:iy1 + 1, ix0:ix1 + 1]
        db[mask] = (w0 * v_d_sb[a] + w1 * v_d_sb[b] + w2 * v_d_sb[c])[mask]
        eg = ear_g[iy0:iy1 + 1, ix0:ix1 + 1]
        eg[mask] = (w0 * ear_f[a] + w1 * ear_f[b] + w2 * ear_f[c])[mask]
        sg = sbz_g[iy0:iy1 + 1, ix0:ix1 + 1]
        sg[mask] = (w0 * sbz_f[a] + w1 * sbz_f[b] + w2 * sbz_f[c])[mask]

    # Normalized-convolution fill across empty margins so UV borders & mipmaps seamlessly match boundary class!
    def fill_invalid(arr: np.ndarray, valid_m: np.ndarray, rad: int = 8) -> np.ndarray:
        out = arr.copy()
        cur_w = valid_m.copy()
        for _ in range(3):
            w_b = box_blur_2d(cur_w, rad)
            v_b = box_blur_2d(out * cur_w, rad)
            fill_m = (cur_w < 0.5) & (w_b > 1e-4)
            out = np.where(fill_m, v_b / np.maximum(w_b, 1e-4), out)
            cur_w = np.where(fill_m, 1.0, cur_w)
        return out

    d_skin_g = fill_invalid(d_skin_g, in_m, rad=10)
    d_sb_g = fill_invalid(d_sb_g, in_m, rad=10)
    ear_g = fill_invalid(ear_g, in_m, rad=4)
    sbz_g = fill_invalid(sbz_g, in_m, rad=6)
    return d_skin_g, d_sb_g, ear_g, sbz_g, in_m


def build_pbr_atlases_fc3(fc_info: dict, uv_min: np.ndarray, uv_max: np.ndarray, atlas_res: int = 2048,
                          fc_obj=None, fc_co: np.ndarray | None = None, mpfb_eye_mid: np.ndarray | None = None,
                          r_ear_bl: np.ndarray | None = None, l_ear_bl: np.ndarray | None = None):
    """Pack high-res PBR atlases (default 2048x2048: 1024 face, 1024 suit/jeans, 512 shoes, 512x1024 alpha-feathered hair!)."""
    res = int(atlas_res)
    sc = res / 1024.0
    atlas = np.zeros((res, res, 4), dtype=np.uint8); atlas[..., 3] = 255
    normal_atlas = np.empty((res, res, 4), dtype=np.uint8)
    normal_atlas[..., 0] = 128; normal_atlas[..., 1] = 128; normal_atlas[..., 2] = 255; normal_atlas[..., 3] = 255
    orm_atlas = np.empty((res, res, 4), dtype=np.uint8)
    orm_atlas[..., 0] = 255; orm_atlas[..., 1] = 160; orm_atlas[..., 2] = 0; orm_atlas[..., 3] = 255

    # Process fc_face BEFORE skin so MPFB neck/forehead/hands match the EXACT de-lighted FC3 face color!
    rects = {
        "fc_face": (res // 2,   res // 2,   res,          res),
        "skin":    (0,          0,          res // 2,     res // 2),
        "suit":    (res // 2,   0,          res,          res // 2),
        "shoes":   (0,          res // 2,   res // 4,     (res * 3) // 4),
        "hair":    (res // 4,   res // 2,   res // 2,     res),
    }
    paths = {
        "skin":  DATA_ROOT / r"skins\young_asian_male\young_lightskinned_male_diffuse3.png",
        "suit":  DATA_ROOT / r"clothes\male_casualsuit02\male_casualsuit02_diffuse.png",
        "shoes": DATA_ROOT / r"clothes\shoes02\shoes02_diffuse.png",
    }

    uv_rects = {}
    fc_skin = fc_info["fc_skin_rgb"]
    fc_delit_ref = np.clip(fc_skin * np.array([1.07, 1.12, 1.15], np.float32), 0.15, 0.95)
    for key, (x0, y0, x1, y1) in rects.items():
        w, h = x1 - x0, y1 - y0
        if key == "hair":
            arr, n_hair, orm_tile = generate_sho_hirano_hair_textures(w, h)
            normal_atlas[y0:y1, x0:x1] = n_hair
            orm_atlas[y0:y1, x0:x1] = orm_tile
        elif key == "fc_face":
            src_2k = load_image_rgba(FC3_DIR / "diffuse_albedo.png", 2048, 2048)
            sh, sw = src_2k.shape[0], src_2k.shape[1]
            r0 = int(np.clip(round((1.0 - uv_max[1]) * sh), 0, sh - 2))
            r1 = int(np.clip(round((1.0 - uv_min[1]) * sh), r0 + 2, sh))
            c0 = int(np.clip(round(uv_min[0] * sw), 0, sw - 2))
            c1 = int(np.clip(round(uv_max[0] * sw), c0 + 2, sw))
            crop = src_2k[r0:r1, c0:c1, :3].astype(np.float32)
            ys = np.linspace(0, crop.shape[0] - 1, h, dtype=np.float32)
            xs = np.linspace(0, crop.shape[1] - 1, w, dtype=np.float32)
            yy0 = np.floor(ys).astype(np.int32); xx0 = np.floor(xs).astype(np.int32)
            yy1 = np.minimum(yy0 + 1, crop.shape[0] - 1); xx1 = np.minimum(xx0 + 1, crop.shape[1] - 1)
            wy = (ys - yy0)[:, None, None]; wx = (xs - xx0)[None, :, None]
            rs = ((crop[yy0[:, None], xx0[None, :]] * (1 - wx) + crop[yy0[:, None], xx1[None, :]] * wx) * (1 - wy) +
                  (crop[yy1[:, None], xx0[None, :]] * (1 - wx) + crop[yy1[:, None], xx1[None, :]] * wx) * wy)
            lum_c = 0.299 * rs[..., 0] + 0.587 * rs[..., 1] + 0.114 * rs[..., 2]
            bg_mask = lum_c < 10.0
            rs[..., 0] *= 1.07; rs[..., 1] *= 1.12; rs[..., 2] *= 1.15
            rs = np.clip(rs, 0.0, 255.0)
            rs[bg_mask] = np.clip(fc_skin * np.array([1.07, 1.12, 1.15]) * 255.0 * 0.96, 0, 255)
            arr = np.empty((h, w, 4), dtype=np.uint8)
            arr[..., :3] = np.clip(rs + 0.5, 0, 255).astype(np.uint8); arr[..., 3] = 255

            raw_rf, raw_gf, raw_bf = arr[..., 0].astype(np.float32), arr[..., 1].astype(np.float32), arr[..., 2].astype(np.float32)
            raw_lum = (0.299 * raw_rf + 0.587 * raw_gf + 0.114 * raw_bf) / 255.0
            hp = raw_lum - box_blur_2d(raw_lum, max(3, int(round(3 * sc))))
            normal_atlas[y0:y1, x0:x1] = height_to_normal_u8(hp * np.where(bg_mask, 0.0, 1.0), strength=1.5)

            ao_f = np.clip(0.84 + 0.16 * np.clip((raw_lum - 0.25) / 0.45, 0.0, 1.0), 0.80, 1.0)
            yy, xx = np.mgrid[0:h, 0:w]
            r_eu = (fc_info["r_eye_uv"][0] - uv_min[0]) / max(1e-5, (uv_max[0] - uv_min[0])) * w
            r_ev = ((1.0 - fc_info["r_eye_uv"][1]) - (1.0 - uv_max[1])) / max(1e-5, ((1.0 - uv_min[1]) - (1.0 - uv_max[1]))) * h
            l_eu = (fc_info["l_eye_uv"][0] - uv_min[0]) / max(1e-5, (uv_max[0] - uv_min[0])) * w
            l_ev = ((1.0 - fc_info["l_eye_uv"][1]) - (1.0 - uv_max[1])) / max(1e-5, ((1.0 - uv_min[1]) - (1.0 - uv_max[1]))) * h
            eye_mid_uv = np.array([0.5 * (r_eu + l_eu), 0.5 * (r_ev + l_ev)], dtype=np.float32)
            ed_vec = np.array([l_eu - r_eu, l_ev - r_ev], dtype=np.float32)
            ed_len = float(np.linalg.norm(ed_vec)) + 1e-5
            e_right = ed_vec / ed_len
            e_down = np.array([-e_right[1], e_right[0]], dtype=np.float32)
            if e_down[1] < 0: e_down = -e_down
            mouth_uv = eye_mid_uv + e_down * (ed_len * 0.78)
            nose_uv = eye_mid_uv + e_down * (ed_len * 0.48)
            in_mouth_box = (np.hypot(xx - mouth_uv[0], yy - mouth_uv[1]) < ed_len * 0.23)
            is_lip = in_mouth_box & (raw_rf > raw_gf * 1.56) & (raw_rf > raw_bf * 1.62) & (raw_lum < 0.48) & (~bg_mask)

            # --- Intrinsic Low-Frequency Photometric De-Lighting (removes baked directional shading on jaw/neck/ears!) ---
            # 1) Protect eyes, brows, mouth/lips, nostrils, and dark sideburn hair so they stay crisp & don't skew shading fit
            eye_r_prot = 24.0 * (w / 512.0)
            in_eyes_prot = (np.hypot(xx - r_eu, yy - r_ev) < eye_r_prot) | (np.hypot(xx - l_eu, yy - l_ev) < eye_r_prot)
            brow_r_u = r_eu - e_down[0] * (ed_len * 0.21); brow_r_v = r_ev - e_down[1] * (ed_len * 0.21)
            brow_l_u = l_eu - e_down[0] * (ed_len * 0.21); brow_l_v = l_ev - e_down[1] * (ed_len * 0.21)
            in_brows_prot = (np.hypot(xx - brow_r_u, yy - brow_r_v) < eye_r_prot * 1.18) | (np.hypot(xx - brow_l_u, yy - brow_l_v) < eye_r_prot * 1.18)
            nostril_uv = eye_mid_uv + e_down * (ed_len * 0.56)
            in_nostrils_prot = (np.hypot(xx - nostril_uv[0], yy - nostril_uv[1]) < ed_len * 0.14) & (raw_lum < 0.34)
            is_dark_hair_px = (raw_lum < 0.20) | ((raw_lum < 0.28) & (raw_rf < raw_bf * 1.35))
            # Valid skin mask for estimating smooth baked illumination field
            skin_for_illum = (~bg_mask) & (~in_eyes_prot) & (~in_brows_prot) & (~in_mouth_box) & (~in_nostrils_prot) & (~is_dark_hair_px) & (raw_rf > raw_bf * 1.15)
            # Measure clean well-lit front-cheek/forehead reference skin color
            ch_r = eye_mid_uv - e_right * (ed_len * 0.55) + e_down * (ed_len * 0.42)
            ch_l = eye_mid_uv + e_right * (ed_len * 0.55) + e_down * (ed_len * 0.42)
            fore_p = eye_mid_uv - e_down * (ed_len * 0.26)
            ref_mask = skin_for_illum & (
                (np.hypot(xx - ch_r[0], yy - ch_r[1]) < ed_len * 0.26)
                | (np.hypot(xx - ch_l[0], yy - ch_l[1]) < ed_len * 0.26)
                | (np.hypot(xx - fore_p[0], yy - fore_p[1]) < ed_len * 0.18)
            )
            if ref_mask.sum() > 200:
                ref_rgb = np.array([
                    float(np.median(rs[ref_mask, 0])),
                    float(np.median(rs[ref_mask, 1])),
                    float(np.median(rs[ref_mask, 2])),
                ], dtype=np.float32)
            else:
                ref_rgb = np.clip(fc_skin * np.array([1.07, 1.12, 1.15], np.float32) * 255.0, 40.0, 235.0)
            # 2-pass normalized convolution (tighter radius ~3.5% accurately removes narrow jawline/ear shadow!)
            rad_il = max(14, int(round(36 * (w / 1024.0))))
            w_il = box_blur_2d(box_blur_2d(skin_for_illum.astype(np.float32), rad_il), rad_il)
            c_low = np.empty_like(rs)
            for c_i in range(3):
                num_c = box_blur_2d(box_blur_2d(rs[..., c_i] * skin_for_illum.astype(np.float32), rad_il), rad_il)
                est_c = num_c / np.maximum(w_il, 1e-4)
                c_low[..., c_i] = np.where(w_il > 0.04, est_c, ref_rgb[c_i])
            # Soft protection mask: full de-lighting on skin/jaw/neck/ears, zero inside eyes/lips/nostrils/dark hair
            prot_hard = (in_eyes_prot | in_brows_prot | in_mouth_box | in_nostrils_prot | is_dark_hair_px | bg_mask).astype(np.float32)
            de_w = np.clip(1.0 - box_blur_2d(prot_hard, max(4, int(round(7 * (w / 1024.0))))), 0.0, 1.0)
            # Per-channel de-lighting with higher Blue ceiling (2.65) removes BOTH luminance shadow AND yellow-brown jaw stain!
            gain = np.clip(ref_rgb[None, None, :] / np.maximum(c_low, 24.0), 0.78, 2.65)
            rs_delit = np.clip(rs * (1.0 + (de_w * 0.94)[..., None] * (gain - 1.0)), 0.0, 255.0)
            # 2nd-pass warm-brown shadow chromaticity neutralization (fixes residual yellow-orange cast under jaw/ears!)
            ref_rb = float(ref_rgb[0] / max(ref_rgb[2], 1.0))
            ref_gb = float(ref_rgb[1] / max(ref_rgb[2], 1.0))
            lum_d = 0.299 * rs_delit[..., 0] + 0.587 * rs_delit[..., 1] + 0.114 * rs_delit[..., 2]
            ref_lum_v = float(0.299 * ref_rgb[0] + 0.587 * ref_rgb[1] + 0.114 * ref_rgb[2])
            cur_rb = rs_delit[..., 0] / np.maximum(rs_delit[..., 2], 18.0)
            cur_gb = rs_delit[..., 1] / np.maximum(rs_delit[..., 2], 18.0)
            warm_excess = np.clip((cur_rb - ref_rb * 1.08) / 0.55, 0.0, 1.0) * de_w
            tgt_chrom = ref_rgb[None, None, :] * (lum_d / max(ref_lum_v, 1.0))[..., None]
            rs_delit = np.clip(rs_delit * (1.0 - 0.85 * warm_excess[..., None]) + tgt_chrom * (0.85 * warm_excess[..., None]), 0.0, 255.0)
            rs_delit[bg_mask] = np.clip(ref_rgb * 0.99, 0.0, 255.0)
            # Save exact de-lighted skin target for MPFB neck/forehead/hands matching!
            fc_delit_ref = np.clip(ref_rgb / 255.0, 0.15, 0.95)
            print(f"FC3 de-light ref_rgb={np.round(ref_rgb, 1)} (MPFB neck/hands target)")

            # --- 10..20mm 3D Geodesic Boundary Feathering: えら/jaw/neck/forehead -> skin color, もみあげ -> hair color! ---
            w_skin_fade_full = np.zeros((h, w), dtype=np.float32)
            w_hair_fade_full = np.zeros((h, w), dtype=np.float32)
            if fc_obj is not None and fc_co is not None and mpfb_eye_mid is not None:
                d_sk_g, d_sb_g, ear_g, sbz_g, inm_g = compute_fc3_boundary_feather_maps(
                    fc_obj, fc_co, uv_min, uv_max, mpfb_eye_mid, r_ear_bl, l_ear_bl, grid_res=512
                )
                def upsample_2d(src: np.ndarray) -> np.ndarray:
                    ys_u = np.linspace(0, src.shape[0] - 1, h, dtype=np.float32)
                    xs_u = np.linspace(0, src.shape[1] - 1, w, dtype=np.float32)
                    y0u = np.floor(ys_u).astype(np.int32); x0u = np.floor(xs_u).astype(np.int32)
                    y1u = np.minimum(y0u + 1, src.shape[0] - 1); x1u = np.minimum(x0u + 1, src.shape[1] - 1)
                    wyu = (ys_u - y0u)[:, None]; wxu = (xs_u - x0u)[None, :]
                    return ((src[y0u[:, None], x0u[None, :]] * (1 - wxu) + src[y0u[:, None], x1u[None, :]] * wxu) * (1 - wyu) +
                            (src[y1u[:, None], x0u[None, :]] * (1 - wxu) + src[y1u[:, None], x1u[None, :]] * wxu) * wyu)
                d_sk = upsample_2d(d_sk_g)
                d_sb = upsample_2d(d_sb_g)
                ear_m = np.clip(upsample_2d(ear_g), 0.0, 1.0)
                sbz_m = np.clip(upsample_2d(sbz_g), 0.0, 1.0)
                inm_f = np.clip(upsample_2d(inm_g), 0.0, 1.0)

                # Soften ear protection edge so ear pinna keeps full detail while eh/jaw gets creamy 18mm skin feather!
                ear_prot = np.clip(box_blur_2d(ear_m, max(4, int(round(6 * (w / 1024.0))))), 0.0, 1.0)
                # 1) えら / jaw / under-chin / behind-ear: full 18mm feather; upper forehead: 10mm feather (keeps eyebrows 100% crisp!)
                # Measure forehead side (above eyebrows in face-UV coordinates)
                dist_above_eyes = -((xx - eye_mid_uv[0]) * e_down[0] + (yy - eye_mid_uv[1]) * e_down[1])
                is_fore_uv = smoothstep(ed_len * 0.10, ed_len * 0.28, dist_above_eyes)
                fade_w_18 = 1.0 - smoothstep(1.0, 18.0, d_sk)
                fade_w_10 = 1.0 - smoothstep(0.0, 10.0, d_sk)
                w_skin_fade_full = (fade_w_18 * (1.0 - is_fore_uv) + fade_w_10 * is_fore_uv) * (1.0 - 0.85 * ear_prot)
                # Keep core eyes/brows/mouth/nostrils 100% untouched (soft feathered edge around brows!)
                feat_prot = np.clip(box_blur_2d((in_eyes_prot | in_brows_prot | in_mouth_box | in_nostrils_prot).astype(np.float32), max(3, int(round(5 * (w / 1024.0))))) * 1.4, 0.0, 1.0)
                w_skin_fade_full *= (1.0 - feat_prot)

                # 2) もみあげ / sideburn region: 16mm feather toward exact ShoHirano jet-black hair color [21, 22, 26]!
                hair_black = np.array([21.0, 22.0, 26.0], dtype=np.float32)
                lum_dl = (0.299 * rs_delit[..., 0] + 0.587 * rs_delit[..., 1] + 0.114 * rs_delit[..., 2]) / 255.0
                # Dark scan sideburn hairs ONLY (tight lum_dl < 0.28 keeps earlobe/cheek skin clean, zero black blotch!)
                sb_hair_px = sbz_m * np.clip((0.28 - lum_dl) / 0.12, 0.0, 1.0) * (1.0 - ear_prot)
                # 16mm geodesic feather from true upper/outer sideburn boundary into jet-black hair color
                sb_bnd_fade = (1.0 - smoothstep(0.0, 16.0, d_sb)) * np.clip(sbz_m * 1.15, 0.0, 1.0) * (1.0 - ear_prot)
                # Softly feather sideburn transition without darkening front cheek skin or earlobe
                sb_soft = np.clip(box_blur_2d(np.maximum(sb_hair_px, sb_bnd_fade), max(5, int(round(10 * (w / 1024.0))))), 0.0, 1.0)
                w_hair_fade_full = np.clip(np.maximum(sb_bnd_fade * 0.96, np.maximum(sb_hair_px * 0.88, sb_soft * sbz_m * 0.62)), 0.0, 1.0)
                w_hair_fade_full *= (1.0 - 0.96 * ear_prot)

                # Apply skin feather FIRST (eh/jaw/neck/forehead -> ref_rgb), then sideburn feather (もみあげ -> jet-black hair)!
                # In outside-mesh margins, blend smoothly to hair_black near sideburn and ref_rgb near skin!
                w_sk_eff = w_skin_fade_full * (1.0 - w_hair_fade_full * 0.85)
                rs_delit = rs_delit * (1.0 - w_sk_eff[..., None]) + ref_rgb[None, None, :] * w_sk_eff[..., None]
                rs_delit = rs_delit * (1.0 - w_hair_fade_full[..., None]) + hair_black[None, None, :] * w_hair_fade_full[..., None]

                # Fill outside-mesh texels seamlessly with boundary-appropriate target (zero pink/dark mip bleed!)
                out_hair_w = np.clip(1.0 - smoothstep(0.0, 18.0, d_sb), 0.0, 1.0) * sbz_m * (1.0 - ear_prot)
                bg_tgt = ref_rgb[None, None, :] * (1.0 - out_hair_w[..., None]) + hair_black[None, None, :] * out_hair_w[..., None]
                m_bg_fill = (bg_mask | (inm_f < 0.05))[..., None]
                rs_delit = np.where(m_bg_fill, bg_tgt, rs_delit)

                # Soften grainy scan normals smoothly across the 18mm boundary feather zone -> invisible join!
                n_tile = normal_atlas[y0:y1, x0:x1].astype(np.float32)
                w_n_soft = np.clip(np.maximum(w_sk_eff, w_hair_fade_full), 0.0, 1.0)[..., None]
                n_flat = np.array([128.0, 128.0, 255.0, 255.0], dtype=np.float32)
                normal_atlas[y0:y1, x0:x1] = np.clip(n_tile * (1.0 - 0.88 * w_n_soft) + n_flat * (0.88 * w_n_soft) + 0.5, 0, 255).astype(np.uint8)

                # Save diagnostic feather overlay (R=18mm skin feather, B=16mm hair feather, G=protected ear)
                dbg = np.empty((h, w, 4), dtype=np.uint8)
                dbg[..., 0] = np.clip(rs_delit[..., 0] * 0.45 + w_sk_eff * 255.0 * 0.55, 0, 255).astype(np.uint8)
                dbg[..., 1] = np.clip(rs_delit[..., 1] * 0.45 + ear_prot * 255.0 * 0.55, 0, 255).astype(np.uint8)
                dbg[..., 2] = np.clip(rs_delit[..., 2] * 0.45 + w_hair_fade_full * 255.0 * 0.55, 0, 255).astype(np.uint8)
                dbg[..., 3] = 255
                save_preview_png(dbg, OUT_PREV / "fc3_feather_debug.png")
                print(f"FC3 18mm skin feather px={(w_sk_eff>0.05).sum()} | 16mm sideburn hair feather px={(w_hair_fade_full>0.05).sum()}")

            arr[..., :3] = np.clip(rs_delit + 0.5, 0, 255).astype(np.uint8)
            raw_rf, raw_gf, raw_bf = arr[..., 0].astype(np.float32), arr[..., 1].astype(np.float32), arr[..., 2].astype(np.float32)
            raw_lum = (0.299 * raw_rf + 0.587 * raw_gf + 0.114 * raw_bf) / 255.0

            # Natural satin-matte skin (NO sweaty/oily cheek blobs!), subtle T-zone glow on nose tip!
            rough = np.clip(0.68 - 0.07 * np.clip((raw_lum - 0.42) / 0.35, 0.0, 1.0) + 0.14 * hp, 0.56, 0.74)
            # Match MPFB skin roughness (0.66) across boundary feather so specular sheen dissolves invisibly!
            rough = rough * (1.0 - w_skin_fade_full) + 0.66 * w_skin_fade_full
            rough = rough * (1.0 - w_hair_fade_full) + 0.58 * w_hair_fade_full
            nose_w = np.exp(-(((xx - nose_uv[0]) ** 2 + (yy - nose_uv[1]) ** 2) / ((ed_len * 0.20) ** 2)))
            rough -= 0.08 * nose_w
            rough = np.where(is_lip, 0.48, rough)
            # Crisp relaxed straight-ahead eyes:
            # 1) Subtle outward relaxation (~0.9px/512px) strictly within sclera slit to undo close-rig lens convergence
            # 2) Neutralize milky flash ring inside pupil -> natural dark-espresso Japanese iris + tiny warm catchlight!
            iris_r = 9.2 * (w / 512.0)
            sclera_r = 16.5 * (w / 512.0)
            shift_px = 0.9 * (w / 512.0)
            arr_f = arr[..., :3].astype(np.float32)
            for eye_idx, (eu, ev) in enumerate(((r_eu, r_ev), (l_eu, l_ev))):
                # R_eye shifts -e_right (away from nose), L_eye shifts +e_right (away from nose)
                sgn = -1.0 if eye_idx == 0 else +1.0
                dx_e = xx - eu
                dy_e = yy - ev
                ed = np.hypot(dx_e, dy_e)
                # Smooth localized warp strictly inside eye socket (eyelids stay 100% pinned!)
                w_warp = np.exp(-((ed / (iris_r * 1.10)) ** 2))
                src_x = np.clip(xx - sgn * shift_px * e_right[0] * w_warp, 0.0, float(w - 1))
                src_y = np.clip(yy - sgn * shift_px * e_right[1] * w_warp, 0.0, float(h - 1))
                bx0 = max(0, int(eu - sclera_r * 1.2)); bx1 = min(w, int(eu + sclera_r * 1.2) + 1)
                by0 = max(0, int(ev - sclera_r * 1.2)); by1 = min(h, int(ev + sclera_r * 1.2) + 1)
                sx = src_x[by0:by1, bx0:bx1]; sy = src_y[by0:by1, bx0:bx1]
                x0i = np.floor(sx).astype(np.int32); y0i = np.floor(sy).astype(np.int32)
                x1i = np.minimum(x0i + 1, w - 1); y1i = np.minimum(y0i + 1, h - 1)
                fx = (sx - x0i)[..., None]; fy = (sy - y0i)[..., None]
                warped = ((arr_f[y0i, x0i] * (1.0 - fx) + arr_f[y0i, x1i] * fx) * (1.0 - fy) +
                          (arr_f[y1i, x0i] * (1.0 - fx) + arr_f[y1i, x1i] * fx) * fy)
                b_lum = (0.299 * arr_f[by0:by1, bx0:bx1, 0] + 0.587 * arr_f[by0:by1, bx0:bx1, 1] + 0.114 * arr_f[by0:by1, bx0:bx1, 2]) / 255.0
                b_rb = arr_f[by0:by1, bx0:bx1, 0] - arr_f[by0:by1, bx0:bx1, 2]
                b_ed = ed[by0:by1, bx0:bx1]
                eye_open = ((b_lum > 0.50) & (b_rb < 32.0)) | ((b_lum < 0.42) & (b_rb < 34.0) & (b_ed < iris_r * 1.12))
                wm = np.where(eye_open & (b_ed < sclera_r * 1.05), w_warp[by0:by1, bx0:bx1], 0.0)[..., None]
                arr_f[by0:by1, bx0:bx1] = arr_f[by0:by1, bx0:bx1] * (1.0 - wm) + warped * wm
                eu2 = eu + sgn * shift_px * e_right[0]
                ev2 = ev + sgn * shift_px * e_right[1]
                ed2 = np.hypot(xx - eu2, yy - ev2)
                cur_lum = (0.299 * arr_f[..., 0] + 0.587 * arr_f[..., 1] + 0.114 * arr_f[..., 2]) / 255.0
                cur_rb = arr_f[..., 0] - arr_f[..., 2]
                in_sclera = (ed2 < sclera_r) & (cur_lum > 0.56) & (arr_f[..., 0] < arr_f[..., 2] * 1.24)
                # Include cloudy bluish-grey flash center (low R-B, lum up to 0.52) strictly inside iris circle!
                in_iris = (ed2 < iris_r * 0.96) & (cur_lum < 0.48) & (cur_rb < 36.0)
                in_pupil = (ed2 < iris_r * 0.48) & (cur_lum < 0.52) & (cur_rb < 26.0)
                rough = np.where(in_sclera, 0.24, rough)
                rough = np.where(in_iris, 0.14, rough)
                # Natural deep-espresso Japanese iris + crisp dark pupil (zero milky cornea glare!)
                iris_rgb = np.array([42.0, 29.0, 22.0], dtype=np.float32)
                pupil_rgb = np.array([10.0, 9.0, 9.0], dtype=np.float32)
                w_ir = np.where(in_iris, np.clip(1.0 - (ed2 / (iris_r * 1.00)) ** 2, 0.0, 1.0) * 0.80, 0.0)[..., None]
                w_pu = np.where(in_pupil, np.clip(1.0 - (ed2 / (iris_r * 0.56)) ** 2, 0.0, 1.0) * 0.95, 0.0)[..., None]
                arr_f = arr_f * (1.0 - w_ir) + iris_rgb * w_ir
                arr_f = arr_f * (1.0 - w_pu) + pupil_rgb * w_pu
                # Tiny crisp warm studio catchlight dot (top-right of each pupil)
                cl_u = eu2 + 2.0 * (w / 512.0) * (e_right[0] - 0.8 * e_down[0])
                cl_v = ev2 + 2.0 * (w / 512.0) * (e_right[1] - 0.8 * e_down[1])
                cl_w = np.exp(-(((xx - cl_u) ** 2 + (yy - cl_v) ** 2) / ((0.95 * w / 512.0) ** 2))) * np.where(in_iris, 0.72, 0.0)
                arr_f = arr_f * (1.0 - cl_w[..., None]) + 245.0 * cl_w[..., None]
                n_tile = normal_atlas[y0:y1, x0:x1]
                n_tile[in_iris | in_sclera, 0] = 128
                n_tile[in_iris | in_sclera, 1] = 128
                n_tile[in_iris | in_sclera, 2] = 255
            arr[..., :3] = np.clip(arr_f + 0.5, 0, 255).astype(np.uint8)
            orm_tile = np.empty((h, w, 4), dtype=np.uint8)
            orm_tile[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 1] = np.clip(np.clip(rough, 0.05, 0.90) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 2] = 0; orm_tile[..., 3] = 255
            orm_atlas[y0:y1, x0:x1] = orm_tile
        else:
            arr = load_image_rgba(paths[key], w, h)
            raw_rf, raw_gf, raw_bf = arr[..., 0].astype(np.float32), arr[..., 1].astype(np.float32), arr[..., 2].astype(np.float32)
            raw_lum = (0.299 * raw_rf + 0.587 * raw_gf + 0.114 * raw_bf) / 255.0
            if key == "skin":
                arr[..., 3] = 255
                yy_s, xx_s = np.mgrid[0:h, 0:w]
                # 1) Measure clean MPFB neck/torso/hand skin mean (exclude dark scalp buzzcut stubble & pink mouth/soles!)
                in_head_uv = (xx_s > int(w * 0.62)) & (yy_s > int(h * 0.15)) & (yy_s < int(h * 0.87))
                m_clean_sk = (~in_head_uv) & (raw_rf > 140.0) & (raw_rf > raw_bf * 1.15) & (raw_gf > 95.0)
                if m_clean_sk.any():
                    mp_mean = np.array([raw_rf[m_clean_sk].mean(), raw_gf[m_clean_sk].mean(), raw_bf[m_clean_sk].mean()], np.float32) / 255.0
                else:
                    mp_mean = np.array([0.80, 0.54, 0.43], np.float32)
                # 2) Cleanly erase ALL baked buzzcut stubble & mottled fringe on MPFB scalp/behind-ear/back-neck UV island!
                #    Keep MPFB lower neck/torso/hands authentic, make head/scalp/behind-ear/forehead 100% spotless skin!
                in_mpfb_face_ctr = (xx_s > int(w * 0.81)) & (yy_s > int(h * 0.40)) & (yy_s < int(h * 0.60))
                is_scalp_stubble = in_head_uv & (~in_mpfb_face_ctr)
                stub_w = np.clip(box_blur_2d(is_scalp_stubble.astype(np.float32), max(6, int(round(10 * sc)))), 0.0, 1.0)
                rng_sk = np.random.default_rng(9941)
                pore_n = rng_sk.normal(0.0, 2.2, (h, w)).astype(np.float32)
                sk_rf = raw_rf * (1.0 - stub_w) + (mp_mean[0] * 255.0 + pore_n) * stub_w
                sk_gf = raw_gf * (1.0 - stub_w) + (mp_mean[1] * 255.0 + pore_n * 0.85) * stub_w
                sk_bf = raw_bf * (1.0 - stub_w) + (mp_mean[2] * 255.0 + pore_n * 0.75) * stub_w
                # 3) Match ALL MPFB skin (neck, forehead, hands, wrists) directly to de-lighted FC3 face color!
                ratio = np.clip(fc_delit_ref / np.maximum(mp_mean, 0.15), 0.70, 1.35)
                arr[..., 0] = np.clip(sk_rf * ratio[0] + 0.5, 0, 255).astype(np.uint8)
                arr[..., 1] = np.clip(sk_gf * ratio[1] + 0.5, 0, 255).astype(np.uint8)
                arr[..., 2] = np.clip(sk_bf * ratio[2] + 0.5, 0, 255).astype(np.uint8)
                raw_lum = (0.299 * arr[..., 0].astype(np.float32) + 0.587 * arr[..., 1].astype(np.float32) + 0.114 * arr[..., 2].astype(np.float32)) / 255.0
                hp = raw_lum - box_blur_2d(raw_lum, max(4, int(round(4 * sc))))
                normal_atlas[y0:y1, x0:x1] = height_to_normal_u8(hp, strength=1.2)
                orm_tile = np.empty((h, w, 4), dtype=np.uint8)
                orm_tile[..., 0] = np.clip(np.clip(0.84 + 0.16 * np.clip((raw_lum - 0.30) / 0.50, 0.0, 1.0), 0.80, 1.0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 1] = np.clip(np.clip(0.66 - 0.08 * np.clip((raw_lum - 0.45) / 0.40, 0.0, 1.0) + 0.14 * hp, 0.56, 0.74) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 2] = 0; orm_tile[..., 3] = 255
                orm_atlas[y0:y1, x0:x1] = orm_tile
            elif key == "suit":
                arr[..., 3] = 255
                yy, xx = np.mgrid[0:h, 0:w]
                in_torso = (yy < int(h * 0.42)) & (xx < int(w * 0.72))
                in_sleeves = ((xx >= int(w * 0.70)) & (yy < int(h * 0.42))) | (xx >= int(w * 0.75))
                in_jeans = (yy >= int(h * 0.42)) & (xx < int(w * 0.75))
                is_shirt = in_torso | in_sleeves
                # Cleanly erase MakeHuman orange stripes AND white/dark circular back logo!
                rng_c = np.random.default_rng(7711)
                src_gray = (0.299 * raw_rf + 0.587 * raw_gf + 0.114 * raw_bf)
                is_orange_decal = is_shirt & ((raw_rf - raw_bf) > 14.0) & (raw_rf > 70.0)
                is_blue = is_shirt & (raw_bf > raw_rf * 1.15) & (raw_bf > 55.0)
                # Compute spotless heather-knit baseline from clean mid-torso shirt pixels
                clean_mid = is_shirt & (yy > int(h * 0.25)) & (yy < int(h * 0.39)) & (xx < int(w * 0.68)) & (~is_orange_decal) & (~is_blue)
                base_knit_lum = float(np.median(src_gray[clean_mid])) if clean_mid.any() else 160.0
                base_knit_std = float(np.clip(np.std(src_gray[clean_mid]), 2.5, 5.2)) if clean_mid.any() else 4.0
                # Erase the ENTIRE MakeHuman back logo emblem smoothly (zero faint circle ghost!)
                in_logo_box = (xx > int(w * 0.46)) & (xx < int(w * 0.66)) & (yy > int(h * 0.09)) & (yy < int(h * 0.265))
                is_logo_mark = in_logo_box & (np.abs(src_gray - base_knit_lum) > 4.5)
                decal_raw = (is_orange_decal | is_logo_mark).astype(np.float32)
                decal_m = box_blur_2d(decal_raw, max(2, int(round(2.5 * sc)))) > 0.05
                cotton_fill = base_knit_lum + rng_c.normal(0.0, base_knit_std, (h, w)).astype(np.float32)
                # Match upper yoke/collar blue luminance EXACTLY to shirt body (eliminates bright shoulder band!)
                shirt_lum = np.clip(src_gray * 1.10, 148.0, 236.0)
                blue_vals = src_gray[is_blue]
                blue_med = float(np.median(blue_vals)) if len(blue_vals) > 0 else base_knit_lum
                blue_gain = float(np.clip(base_knit_lum / max(blue_med, 40.0), 0.75, 2.20))
                shirt_lum = np.where(is_blue, np.clip(src_gray * blue_gain * 1.10, 148.0, 212.0), shirt_lum)
                shirt_lum = np.where(decal_m, np.clip(cotton_fill * 1.10, 152.0, 224.0), shirt_lum)
                # Subtle clean ribbed crewneck edge slightly deeper than body knit
                is_collar = is_blue & (yy < int(h * 0.075)) & (xx < int(w * 0.72))
                decal = decal_m

                arr[is_shirt, 0] = np.clip(shirt_lum[is_shirt], 0, 255).astype(np.uint8)
                arr[is_shirt, 1] = np.clip(shirt_lum[is_shirt], 0, 255).astype(np.uint8)
                arr[is_shirt, 2] = np.clip(shirt_lum[is_shirt], 0, 255).astype(np.uint8)

                n_suit = load_image_rgba(DATA_ROOT / r"clothes\male_casualsuit02\male_casualsuit02_normal.png", w, h)
                nf = n_suit[..., :3].astype(np.float32) / 127.5 - 1.0
                # Soften raised logo emboss normal & enhance denim weave
                n_mul = np.where(in_jeans, 1.35, 0.90)[..., None]
                nf[..., 0] = np.where(decal, 0.0, nf[..., 0] * n_mul[..., 0])
                nf[..., 1] = np.where(decal, 0.0, nf[..., 1] * n_mul[..., 0])
                nl = np.sqrt(np.sum(nf * nf, axis=-1, keepdims=True) + 1e-8)
                n_suit[..., :3] = np.clip((nf / nl * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                n_suit[..., 3] = 255
                normal_atlas[y0:y1, x0:x1] = n_suit

                ao_suit = load_image_rgba(DATA_ROOT / r"clothes\male_casualsuit02\male_casualsuit02_ao.png", w, h)
                ao_f = 0.34 + 0.66 * (ao_suit[..., 0].astype(np.float32) / 255.0)
                hp = raw_lum - box_blur_2d(raw_lum, 3)
                # Matte cotton knit (0.84..0.94), matte ribbed collar (0.88..0.94, ZERO shiny vinyl!), denim (0.82..0.94)
                rough = np.where(in_jeans, 0.90 - 0.12 * raw_lum + 0.22 * hp, 0.88 - 0.08 * raw_lum + 0.14 * hp)
                rough = np.where(is_collar, 0.91, rough)
                orm_tile = np.empty((h, w, 4), dtype=np.uint8)
                orm_tile[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 1] = np.clip(np.clip(rough, 0.72, 0.96) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 2] = 0; orm_tile[..., 3] = 255
                orm_atlas[y0:y1, x0:x1] = orm_tile
            elif key == "shoes":
                arr[..., 3] = 255
                micro_h = 0.65 * raw_lum + 0.35 * (raw_lum - box_blur_2d(raw_lum, 4) + 0.5)
                normal_atlas[y0:y1, x0:x1] = height_to_normal_u8(micro_h, strength=2.6)
                yy, xx = np.mgrid[0:h, 0:w]
                is_sole = (yy < int(h * 0.36)) | (raw_lum > 0.52)
                ao_f = np.clip(0.52 + 0.48 * np.clip(raw_lum * 2.0, 0.0, 1.0), 0.48, 1.0)
                rough = np.where(is_sole, 0.78 + 0.12 * (1.0 - raw_lum), 0.42 + 0.18 * (1.0 - np.clip(raw_lum * 2.2, 0.0, 1.0)))
                metal = np.where((raw_lum > 0.62) & (~is_sole), 0.25, 0.02)
                orm_tile = np.empty((h, w, 4), dtype=np.uint8)
                orm_tile[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 1] = np.clip(np.clip(rough, 0.32, 0.92) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 2] = np.clip(metal * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 3] = 255
                orm_atlas[y0:y1, x0:x1] = orm_tile

        atlas[y0:y1, x0:x1] = arr
        pad = 2.0 / float(res)
        uv_rects[key] = (x0 / float(res) + pad, y0 / float(res) + pad, x1 / float(res) - pad, y1 / float(res) - pad)

    save_preview_png(atlas, OUT_PREV / "atlas_fc3_preview.png")
    save_preview_png(normal_atlas, OUT_PREV / "normal_fc3_preview.png")
    save_preview_png(orm_atlas, OUT_PREV / "orm_fc3_preview.png")
    return atlas, normal_atlas, orm_atlas, uv_rects


def render_angles(cam_target: Vector, prefix: str, out_dir: Path) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 32
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.render.film_transparent = False
    if scene.world is None:
        scene.world = bpy.data.worlds.new("PrevWorld")
    scene.world.use_nodes = True
    wbg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if wbg is not None:
        wbg.inputs["Color"].default_value = (0.14, 0.17, 0.23, 1.0)
        wbg.inputs["Strength"].default_value = 0.85
    # Add clean 3-point preview lights if absent
    if not any(o.type == "LIGHT" for o in bpy.data.objects):
        for nm, loc, energy, size, col in (
            ("PrevKey",  (1.2, -1.6, 1.8), 110.0, 1.2, (1.0, 0.96, 0.90)),
            ("PrevFill", (-1.5, -1.2, 1.1), 45.0, 1.6, (0.78, 0.87, 1.0)),
            ("PrevRim",  (-0.3,  1.6, 1.6), 65.0, 1.0, (0.85, 0.92, 1.0)),
        ):
            ld = bpy.data.lights.new(nm, type="AREA")
            ld.energy = energy; ld.size = size; ld.color = col
            lo = bpy.data.objects.new(nm, ld)
            lo.location = loc
            lo.rotation_euler = (cam_target - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo)
    cam_obj = scene.camera
    if cam_obj is None:
        cd = bpy.data.cameras.new("PrevCam")
        cam_obj = bpy.data.objects.new("PrevCam", cd)
        bpy.context.collection.objects.link(cam_obj)
        scene.camera = cam_obj
    views = [
        ("front",   cam_target + Vector((0.0, -0.58, 0.00)),  42.0),
        ("34",      cam_target + Vector((0.40, -0.44, 0.02)), 42.0),
        ("right",   cam_target + Vector((-0.58, 0.0, 0.00)),  42.0),
        ("left",    cam_target + Vector((0.58, 0.0, 0.00)),   42.0),
        ("back",    cam_target + Vector((0.0, 0.58, 0.02)),   42.0),
        ("back34",  cam_target + Vector((0.40, 0.44, 0.06)),  42.0),
        ("top34",      cam_target + Vector((0.36, -0.34, 0.34)), 42.0),
        ("close_fore", cam_target + Vector((0.18, -0.32, 0.14)), 52.0),
        ("close_left", cam_target + Vector((0.34, -0.14, 0.00)), 56.0),
        ("close_right", cam_target + Vector((-0.34, -0.14, 0.00)), 56.0),
        ("full",       Vector((0.85, -2.55, 0.14)),              36.0),
    ]
    for nm, loc, lens in views:
        cam_obj.data.lens = lens
        cam_obj.location = loc
        tgt = Vector((0.0, 0.0, 0.04)) if nm == "full" else cam_target
        cam_obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_dir / f"{prefix}_{nm}.png")
        bpy.ops.render.render(write_still=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy", action="store_true", help="Write final HPM1/HPT1 binaries to app/src/main/assets/models/")
    ap.add_argument("--res", type=int, default=1024, help="Atlas resolution (1024 or 2048)")
    # Exact anatomical fit matched to MPFB skull/chin/nose (fixes +2.3cm too high & +1.3cm too forward!)
    ap.add_argument("--scale-mul", type=float, default=1.06)
    ap.add_argument("--y-shift", type=float, default=+0.002)
    ap.add_argument("--z-shift", type=float, default=-0.010)
    import sys
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)

    # 1. Load FaceCapture #3 1K preview for exact alignment & crop detection
    fc_albedo_1k = load_image_rgba(OUT_PREV / "diffuse_albedo_1k.png", 1024, 1024)

    # 2. Load posed MPFB2 base blend (untouched backup!)
    bpy.ops.wm.open_mainfile(filepath=str(OUT_TOOLS / "mpfb_human_base.blend"))
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    human = next(o for o in bpy.data.objects if o.type == "MESH" and o.name == "Human")
    suit  = bpy.data.objects["Human.male_casualsuit02"]
    shoes = bpy.data.objects["Human.shoes02"]
    old_hair = bpy.data.objects["Human.short02"]
    eyes  = bpy.data.objects["Human.low-poly"]
    brows = bpy.data.objects["Human.eyebrow002"]

    # Hide old clunky short02 hair, MPFB eyes & eyebrows
    old_hair.hide_render = True; old_hair.hide_viewport = True
    eyes.hide_render = True; eyes.hide_viewport = True
    brows.hide_render = True; brows.hide_viewport = True

    # Measure MPFB2 exact eye center from evaluated low-poly eye mesh (plus HEAD_LIFT_Z elongation!)
    dg = bpy.context.evaluated_depsgraph_get()
    ev_eye = eyes.evaluated_get(dg); me_eye = ev_eye.to_mesh()
    eco = np.array([list(eyes.matrix_world @ v.co) for v in me_eye.vertices], dtype=np.float32)
    ev_eye.to_mesh_clear()
    mpfb_l_eye = eco[eco[:, 0] > 0].mean(axis=0)
    mpfb_r_eye = eco[eco[:, 0] < 0].mean(axis=0)
    mpfb_eye_mid = 0.5 * (mpfb_l_eye + mpfb_r_eye)
    mpfb_eye_mid[2] += HEAD_LIFT_Z
    mpfb_eye_sep = float(np.linalg.norm(mpfb_l_eye - mpfb_r_eye))
    print(f"MPFB eyes (lifted +{HEAD_LIFT_Z*100:.1f}cm): sep={mpfb_eye_sep:.4f}m mid={np.round(mpfb_eye_mid,4)}")

    # 3. Import FaceCapture #3 HighQuality OBJ & align cleanly at realistic 7.5-head scale
    bpy.ops.wm.obj_import(filepath=str(FC3_DIR / "mesh_uv.obj"))
    fc_raw = next(o for o in bpy.context.selected_objects if o.type == "MESH")
    fc_info = compute_fc3_alignment_and_crop(fc_raw, fc_albedo_1k)

    fc_eye_sep_cm = float(np.linalg.norm(fc_info["l_eye_loc"] - fc_info["r_eye_loc"]))
    scale_fc = (mpfb_eye_sep / max(1.0, fc_eye_sep_cm)) * args.scale_mul
    fc_target_eye = mpfb_eye_mid + np.array([0.0, -0.008 + args.y_shift, 0.002 + args.z_shift], dtype=np.float32)
    print(f"FC3 scale={scale_fc:.5f} (scale_mul={args.scale_mul:.2f}) target_eye={np.round(fc_target_eye,4)}")

    src_me = fc_raw.data
    keep_polys = fc_info["keep_polys"]
    uv_src = src_me.uv_layers.active.data
    loc_cm = fc_info["co_local_cm"]
    vert_remap = {}; new_verts = []; new_faces = []; new_uvs = []
    for pi in keep_polys:
        p = src_me.polygons[pi]
        fv = []; fuv = []
        for li, vi in zip(p.loop_indices, p.vertices):
            ni = vert_remap.get(vi)
            if ni is None:
                ni = len(new_verts); vert_remap[vi] = ni
                lv = loc_cm[vi].copy()
                # Smoothly tuck bottom 2.5cm of FC3 lower neck gently into slimmed MPFB neck cylinder (keeps FULL chin!)
                if lv[2] < -11.4:
                    t_tuck = min(1.0, (-11.4 - lv[2]) / 2.2)
                    lv[0] *= (1.0 - 0.10 * t_tuck)
                    lv[1] = lv[1] + 0.35 * t_tuck
                p_bl = fc_target_eye + lv * scale_fc
                new_verts.append((float(p_bl[0]), float(p_bl[1]), float(p_bl[2])))
            fv.append(ni); fuv.append(tuple(uv_src[li].uv))
        new_faces.append(tuple(fv)); new_uvs.extend(fuv)

    fc_me = bpy.data.meshes.new("FC3_Face")
    fc_me.from_pydata(new_verts, [], new_faces)
    fc_me.polygons.foreach_set("use_smooth", [True] * len(fc_me.polygons))
    uv_new = fc_me.uv_layers.new(name="UVMap")
    uv_new.data.foreach_set("uv", np.array(new_uvs, dtype=np.float32).ravel())
    fc_me.update()
    fc_obj = bpy.data.objects.new("FC3_Face", fc_me)
    bpy.context.collection.objects.link(fc_obj)
    bpy.data.objects.remove(fc_raw, do_unlink=True)
    bpy.data.meshes.remove(src_me)

    dec = fc_obj.modifiers.new("DecFC", "DECIMATE")
    dec.ratio = min(1.0, 8200.0 / max(1.0, len(fc_me.polygons)))
    dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = fc_obj
    bpy.ops.object.modifier_apply(modifier="DecFC")
    print(f"FC3 decimated: verts={len(fc_obj.data.vertices)} tris={len(fc_obj.data.polygons)}")

    # 4. Deform Human_Trimmed & Suit_Sculpted FIRST (flush forehead + sloped shoulders + ZERO double-ear!),
    #    then finalize FC3_Face shrink-wrap & boundary normals, THEN build 2K PBR atlases with exact 3D geodesic feathering!
    uv_min, uv_max = fc_info["uv_min"], fc_info["uv_max"]
    ar = args.res
    fc_prev_png = OUT_PREV / "fc_face_matched_tile.png"
    sk_prev_png = OUT_PREV / "mpfb_skin_matched_tile.png"
    suit_prev_png = OUT_PREV / "suit_cleaned_tile.png"
    hair_prev_png = OUT_PREV / "sho_hair_tile.png"

    # Anchor FC3 preview UV (PrevUV) to cropped UV coords before material creation
    fc_prev_uv = fc_obj.data.uv_layers.new(name="PrevUV")
    fc_orig_uv = fc_obj.data.uv_layers["UVMap"].data
    fc_puv_buf = []
    for p in fc_obj.data.polygons:
        for li in p.loop_indices:
            bu, bv = fc_orig_uv[li].uv
            tu = float(np.clip((bu - uv_min[0]) / max(1e-5, uv_max[0] - uv_min[0]), 0.0, 1.0))
            tv = float(np.clip((bv - uv_min[1]) / max(1e-5, uv_max[1] - uv_min[1]), 0.0, 1.0))
            fc_puv_buf.extend((tu, tv))
    fc_prev_uv.data.foreach_set("uv", np.array(fc_puv_buf, dtype=np.float32))
    fc_prev_uv.active_render = True
    fc_obj.data.uv_layers.active = fc_obj.data.uv_layers["UVMap"]

    # 5. Build deformed Human_Trimmed & Suit_Sculpted with natural sloped shoulders + lengthened neck + FLUSH forehead!
    bpy.context.view_layer.update()
    dg2 = bpy.context.evaluated_depsgraph_get()
    fc_co = np.empty(len(fc_obj.data.vertices) * 3, dtype=np.float32)
    fc_obj.data.vertices.foreach_get("co", fc_co)
    fc_co = fc_co.reshape(-1, 3)

    # 5a) Human skin (pose-evaluated + sloped shoulders + lifted head + MPFB front-face/BOTH-ears trimmed cleanly!)
    ev_h = human.evaluated_get(dg2)
    me_h = ev_h.to_mesh()
    me_h.transform(human.matrix_world)
    h_co = np.empty(len(me_h.vertices) * 3, dtype=np.float32)
    me_h.vertices.foreach_get("co", h_co)
    h_co = deform_neck_and_shoulders_bl(h_co.reshape(-1, 3), is_suit=False)

    # Tuck MPFB's protruding ears completely inside the solid skull (100% hides pale ghost ears, ZERO holes!)
    w_ear_z = smoothstep(mpfb_eye_mid[2] - 0.068, mpfb_eye_mid[2] - 0.044, h_co[:, 2]) * (1.0 - smoothstep(mpfb_eye_mid[2] + 0.028, mpfb_eye_mid[2] + 0.050, h_co[:, 2]))
    w_ear_y = smoothstep(-0.072, -0.042, h_co[:, 1]) * (1.0 - smoothstep(0.038, 0.066, h_co[:, 1]))
    w_ear_x = smoothstep(0.054, 0.068, np.abs(h_co[:, 0]))
    w_ear = w_ear_z * w_ear_y * w_ear_x
    h_co[:, 0] = h_co[:, 0] * (1.0 - w_ear) + np.sign(h_co[:, 0]) * (0.048 * w_ear)

    # Tuck ONLY front MPFB chin/jaw/mouth/eyes/nose strictly BELOW the eyebrows (ZERO pinch on forehead!)
    ez_m = float(mpfb_eye_mid[2])
    w_chin = (smoothstep(ez_m - 0.165, ez_m - 0.125, h_co[:, 2])
              * (1.0 - smoothstep(ez_m - 0.035, ez_m - 0.005, h_co[:, 2]))
              * (1.0 - smoothstep(-0.045, -0.008, h_co[:, 1])))
    h_co[:, 0] *= (1.0 - 0.14 * w_chin)
    h_co[:, 1] += 0.018 * w_chin
    h_co[:, 2] += 0.010 * w_chin
    w_face = (smoothstep(ez_m - 0.045, ez_m - 0.016, h_co[:, 2])
              * (1.0 - smoothstep(ez_m - 0.010, ez_m + 0.006, h_co[:, 2]))
              * (1.0 - smoothstep(-0.060, -0.025, h_co[:, 1])))
    h_co[:, 0] *= (1.0 - 0.10 * w_face)
    h_co[:, 1] += 0.014 * w_face

    # Match UNPINCHED MPFB outer forehead (min/p5 Y, NOT median!) smoothly onto FC3 upper forehead rim!
    # Unpinched MPFB outer forehead=-0.145 vs FC3 rim=-0.139 -> gentle +5.5mm at center tapering to +1.8mm at temples!
    fc_fh = fc_co[(fc_co[:, 2] > ez_m + 0.010) & (fc_co[:, 2] < ez_m + 0.020) & (np.abs(fc_co[:, 0]) < 0.030) & (fc_co[:, 1] < -0.11)]
    mp_fh = h_co[(h_co[:, 2] > ez_m + 0.012) & (h_co[:, 2] < ez_m + 0.024) & (np.abs(h_co[:, 0]) < 0.030) & (h_co[:, 1] < -0.12)]
    if len(fc_fh) >= 5 and len(mp_fh) >= 5:
        fh_dy = float(np.clip(np.percentile(fc_fh[:, 1], 10) - np.percentile(mp_fh[:, 1], 10) + 0.0005, 0.002, 0.012))
    else:
        fh_dy = 0.0060
    # Smooth C1 dome offset across entire brow-to-crown forehead (zero overhang, zero dent, zero bulge!)
    w_fore_z = smoothstep(ez_m + 0.000, ez_m + 0.016, h_co[:, 2]) * (1.0 - smoothstep(ez_m + 0.056, ez_m + 0.102, h_co[:, 2]))
    w_fore_x = 1.0 - 0.68 * smoothstep(0.028, 0.062, np.abs(h_co[:, 0]))
    w_fore_y = 1.0 - smoothstep(-0.105, -0.045, h_co[:, 1])
    h_co[:, 1] += fh_dy * w_fore_z * w_fore_x * w_fore_y
    print(f"Flush forehead alignment: outer p10 fh_dy={fh_dy*1000:+.2f}mm (was blind +21.0mm dent / 0.0mm bulge!)")
    # Also log exact post-align forehead outer Y comparison for verification
    for z_chk in (0.736, 0.744, 0.752, 0.760, 0.768):
        mf_c = (np.abs(fc_co[:, 0]) < 0.030) & (np.abs(fc_co[:, 2] - z_chk) < 0.005) & (fc_co[:, 1] < -0.10)
        mh_c = (np.abs(h_co[:, 0]) < 0.030) & (np.abs(h_co[:, 2] - z_chk) < 0.005) & (h_co[:, 1] < -0.10)
        fy_s = f"{np.percentile(fc_co[mf_c, 1], 5):+.4f}" if mf_c.any() else "NONE"
        hy_s = f"{np.percentile(h_co[mh_c, 1], 5):+.4f}" if mh_c.any() else "NONE"
        print(f"  fh_chk z={z_chk:.3f}: FC3={fy_s} MPFB={hy_s}")

    # Shrink-wrap FC3's lower neck skirt (< -10.8cm), rear-ear rim, & upper forehead cut rim flush onto MPFB skull/neck
    edge_count = {}
    for p in fc_obj.data.polygons:
        vs = p.vertices
        for ii in range(len(vs)):
            a, b = int(vs[ii]), int(vs[(ii + 1) % len(vs)])
            ek = (a, b) if a < b else (b, a)
            edge_count[ek] = edge_count.get(ek, 0) + 1
    bnd_verts = set()
    for (a, b), c in edge_count.items():
        if c == 1:
            bnd_verts.add(a); bnd_verts.add(b)
    fc_blended_normals = None
    if bnd_verts:
        b_pts = fc_co[sorted(bnd_verts)]
        snap_mask = ((b_pts[:, 2] < ez_m - 0.088) | (b_pts[:, 1] > -0.015) | (b_pts[:, 2] > ez_m + 0.010))
        b_snap_src = b_pts[snap_mask]
        neck_ref = h_co[(h_co[:, 2] > ez_m - 0.21) & (h_co[:, 2] < ez_m + 0.09)]
        # Build smooth MPFB vertex normals for lighting-seamless boundary normal transfer!
        mp_vnorm = np.zeros_like(h_co)
        for p in me_h.polygons:
            vs = p.vertices
            if len(vs) >= 3:
                p0, p1, p2 = h_co[vs[0]], h_co[vs[1]], h_co[vs[2]]
                fn = np.cross(p1 - p0, p2 - p0)
                for vi in vs:
                    mp_vnorm[vi] += fn
        mp_vnorm /= np.maximum(np.linalg.norm(mp_vnorm, axis=1, keepdims=True), 1e-8)
        neck_ref_idx = np.nonzero((h_co[:, 2] > ez_m - 0.21) & (h_co[:, 2] < ez_m + 0.09))[0]
        neck_ref_n = mp_vnorm[neck_ref_idx]

        if len(b_snap_src) > 0 and len(neck_ref) > 0:
            d_to_bnd = np.full(len(fc_co), 1e9, dtype=np.float32)
            for s0 in range(0, len(fc_co), 512):
                blk = fc_co[s0:s0+512, None, :] - b_snap_src[None, :, :]
                d_to_bnd[s0:s0+512] = np.sqrt(np.min(np.sum(blk * blk, axis=-1), axis=1))
            w_zone = ((1.0 - smoothstep(0.001, 0.018, d_to_bnd))
                      * np.maximum.reduce([
                          1.0 - smoothstep(ez_m - 0.108, ez_m - 0.072, fc_co[:, 2]),
                          smoothstep(-0.025, 0.005, fc_co[:, 1]),
                          smoothstep(ez_m + 0.008, ez_m + 0.016, fc_co[:, 2]),
                      ]))
            prot = (np.abs(fc_co[:, 0]) < 0.044) & (fc_co[:, 1] < -0.042) & (fc_co[:, 2] > ez_m - 0.112) & (fc_co[:, 2] < ez_m + 0.008)
            w_zone = np.where(prot, 0.0, w_zone)
            snap_idx = np.nonzero(w_zone > 0.02)[0]
            for s0 in range(0, len(snap_idx), 256):
                ii = snap_idx[s0:s0+256]
                blk = fc_co[ii, None, :] - neck_ref[None, :, :]
                nn_i = np.argmin(np.sum(blk * blk, axis=-1), axis=1)
                tgt = neck_ref[nn_i]
                rad = tgt - np.array([0.0, 0.0, tgt[:, 2].mean() if len(tgt) else 0.0], dtype=np.float32)
                rad[:, 2] = 0.0
                rl = np.sqrt(np.sum(rad * rad, axis=1, keepdims=True) + 1e-10)
                is_low_edge = (fc_co[ii, 2] < ez_m - 0.102)[:, None]
                is_fore_edge = (fc_co[ii, 2] > ez_m + 0.008)[:, None]
                # Tuck jagged 0mm cut-rim cleanly 1.1mm underneath color-matched MPFB neck/skull (ZERO visible triangle edge!)
                offset_m = np.where(is_fore_edge, -0.0005, np.where(is_low_edge, -0.0011, 0.0002))
                tgt_out = tgt + (rad / rl) * offset_m
                delta = tgt_out - fc_co[ii]
                dlen = np.sqrt(np.sum(delta * delta, axis=1, keepdims=True) + 1e-10)
                max_pull = np.where(is_fore_edge, 0.008, 0.014)
                delta = delta * np.minimum(1.0, max_pull / dlen)
                ww = (w_zone[ii] * 0.90)[:, None]
                fc_co[ii] = fc_co[ii] + delta * ww
            # Smooth crumpled lower jaw/eh boundary triangles (4 gentle Laplacian passes strictly outside core face!)
            fc_adj = [[] for _ in range(len(fc_co))]
            for (ea, eb) in edge_count:
                fc_adj[ea].append(eb)
                fc_adj[eb].append(ea)
            sm_mask = (d_to_bnd < 0.015) & (fc_co[:, 2] < ez_m - 0.048) & (~prot)
            sm_idx = np.nonzero(sm_mask)[0]
            for _ in range(4):
                fc_new = fc_co.copy()
                for vi in sm_idx:
                    nbs = fc_adj[vi]
                    if nbs:
                        fc_new[vi] = 0.55 * fc_co[vi] + 0.45 * fc_co[nbs].mean(axis=0)
                fc_co = fc_new
            fc_obj.data.vertices.foreach_set("co", fc_co.ravel())
            fc_obj.data.update()
            # Blend FC3 boundary vertex normals (forehead & jaw/eh rims) smoothly toward MPFB normals!
            fc_nrm = np.empty(len(fc_co) * 3, dtype=np.float32)
            fc_obj.data.vertices.foreach_get("normal", fc_nrm)
            fc_nrm = fc_nrm.reshape(-1, 3)
            w_nrm = (1.0 - smoothstep(0.0, 0.016, d_to_bnd)) * np.maximum(
                1.0 - smoothstep(ez_m - 0.105, ez_m - 0.056, fc_co[:, 2]),
                smoothstep(ez_m + 0.006, ez_m + 0.014, fc_co[:, 2]),
            )
            w_nrm = np.where(prot, 0.0, w_nrm)
            n_idx = np.nonzero(w_nrm > 0.04)[0]
            for s0 in range(0, len(n_idx), 256):
                ii = n_idx[s0:s0+256]
                blk = fc_co[ii, None, :] - neck_ref[None, :, :]
                nn_i = np.argmin(np.sum(blk * blk, axis=-1), axis=1)
                tn = neck_ref_n[nn_i]
                wn = (w_nrm[ii] * 0.90)[:, None]
                bl = fc_nrm[ii] * (1.0 - wn) + tn * wn
                bl /= np.maximum(np.linalg.norm(bl, axis=1, keepdims=True), 1e-8)
                fc_nrm[ii] = bl
            fc_blended_normals = fc_nrm
            if hasattr(fc_obj.data, "normals_split_custom_set_from_vertices"):
                fc_obj.data.normals_split_custom_set_from_vertices(fc_nrm.tolist())
            print(f"FC3 neck/forehead shrink-wrap applied to {len(snap_idx)} verts (bnd={len(b_snap_src)}, norm_blend={len(n_idx)})")

    # Compute FC3 ear world positions right after shrink-wrap for atlas feathering & 3D sideburn placement!
    r_ear_bl = fc_target_eye + fc_info["r_ear_loc"] * scale_fc
    l_ear_bl = fc_target_eye + fc_info["l_ear_loc"] * scale_fc

    # NOW build high-res 2K PBR atlases with exact 3D geodesic 18mm skin / 16mm sideburn-hair feathering!
    atlas, normal_atlas, orm_atlas, uv_rects = build_pbr_atlases_fc3(
        fc_info, uv_min, uv_max, atlas_res=args.res,
        fc_obj=fc_obj, fc_co=fc_co, mpfb_eye_mid=mpfb_eye_mid,
        r_ear_bl=r_ear_bl, l_ear_bl=l_ear_bl,
    )
    save_preview_png(atlas[ar//2:ar, ar//2:ar], fc_prev_png)
    save_preview_png(atlas[0:ar//2, 0:ar//2], sk_prev_png)
    save_preview_png(atlas[0:ar//2, ar//2:ar], suit_prev_png)
    save_preview_png(atlas[ar//2:ar, ar//4:ar//2], hair_prev_png)

    fc_mat = bpy.data.materials.new("FC3_Mat")
    fc_mat.use_nodes = True
    nt = fc_mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(fc_prev_png), check_existing=False)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if "Roughness" in bsdf.inputs: bsdf.inputs["Roughness"].default_value = 0.62
    if "Specular IOR Level" in bsdf.inputs: bsdf.inputs["Specular IOR Level"].default_value = 0.30
    fc_obj.data.materials.clear()
    fc_obj.data.materials.append(fc_mat)

    # Keep MPFB forehead & skull 100% watertight (ZERO skull-interior gap above FC3!) — only trim deep central eye/nose pocket!
    keep_h_faces = []
    for p in me_h.polygons:
        c = h_co[list(p.vertices)].mean(axis=0)
        in_fc_front = (c[2] > mpfb_eye_mid[2] - 0.072 and c[2] < mpfb_eye_mid[2] + 0.008 and c[1] < -0.070 and abs(c[0]) < 0.058)
        if in_fc_front:
            continue
        keep_h_faces.append(p.index)

    human_trim_me = bpy.data.meshes.new("Human_Trimmed")
    human_trim_me.from_pydata(h_co.tolist(), [], [tuple(me_h.polygons[i].vertices) for i in keep_h_faces])
    human_trim_me.polygons.foreach_set("use_smooth", [True] * len(human_trim_me.polygons))
    if me_h.uv_layers.active:
        src_uv = me_h.uv_layers.active.data
        dst_uv = human_trim_me.uv_layers.new(name="UVMap")
        uv_arr = []
        for fi in keep_h_faces:
            for li in me_h.polygons[fi].loop_indices:
                u, v = src_uv[li].uv
                uv_arr.extend((u, v))
        dst_uv.data.foreach_set("uv", np.array(uv_arr, dtype=np.float32))
    human_trim_me.update()
    human_trim = bpy.data.objects.new("Human_Trimmed", human_trim_me)
    for vg in human.vertex_groups:
        human_trim.vertex_groups.new(name=vg.name)
    for v in me_h.vertices:
        for g in v.groups:
            human_trim.vertex_groups[g.group].add([v.index], g.weight, "REPLACE")
    sk_mat = bpy.data.materials.new("Skin_Matched_Mat")
    sk_mat.use_nodes = True
    snt = sk_mat.node_tree
    sbsdf = next((n for n in snt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    stex = snt.nodes.new("ShaderNodeTexImage")
    stex.image = bpy.data.images.load(str(sk_prev_png), check_existing=False)
    snt.links.new(stex.outputs["Color"], sbsdf.inputs["Base Color"])
    if "Roughness" in sbsdf.inputs: sbsdf.inputs["Roughness"].default_value = 0.62
    if "Specular IOR Level" in sbsdf.inputs: sbsdf.inputs["Specular IOR Level"].default_value = 0.30
    human_trim.data.materials.clear()
    human_trim.data.materials.append(sk_mat)
    bpy.context.collection.objects.link(human_trim)
    human.hide_render = True; human.hide_viewport = True
    ev_h.to_mesh_clear()

    # 5b) Suit sculpted with identical sloped shoulders + lowered collar opening!
    ev_s = suit.evaluated_get(dg2)
    me_s = ev_s.to_mesh()
    me_s.transform(suit.matrix_world)
    s_co = np.empty(len(me_s.vertices) * 3, dtype=np.float32)
    me_s.vertices.foreach_get("co", s_co)
    s_co = deform_neck_and_shoulders_bl(s_co.reshape(-1, 3), is_suit=True)
    suit_sc_me = bpy.data.meshes.new("Suit_Sculpted")
    suit_sc_me.from_pydata(s_co.tolist(), [], [tuple(p.vertices) for p in me_s.polygons])
    suit_sc_me.polygons.foreach_set("use_smooth", [True] * len(suit_sc_me.polygons))
    if me_s.uv_layers.active:
        src_uv = me_s.uv_layers.active.data
        dst_uv = suit_sc_me.uv_layers.new(name="UVMap")
        uv_buf = np.empty(len(src_uv) * 2, dtype=np.float32)
        src_uv.foreach_get("uv", uv_buf)
        dst_uv.data.foreach_set("uv", uv_buf)
    suit_sc_me.update()
    suit_sc = bpy.data.objects.new("Suit_Sculpted", suit_sc_me)
    for vg in suit.vertex_groups:
        suit_sc.vertex_groups.new(name=vg.name)
    for v in me_s.vertices:
        for g in v.groups:
            suit_sc.vertex_groups[g.group].add([v.index], g.weight, "REPLACE")
    suit_prev_mat = bpy.data.materials.new("Suit_Cleaned_Mat")
    suit_prev_mat.use_nodes = True
    ut = suit_prev_mat.node_tree
    ubsdf = next((n for n in ut.nodes if n.type == "BSDF_PRINCIPLED"), None)
    utex = ut.nodes.new("ShaderNodeTexImage")
    utex.image = bpy.data.images.load(str(suit_prev_png), check_existing=False)
    ut.links.new(utex.outputs["Color"], ubsdf.inputs["Base Color"])
    if "Roughness" in ubsdf.inputs: ubsdf.inputs["Roughness"].default_value = 0.88
    if "Specular IOR Level" in ubsdf.inputs: ubsdf.inputs["Specular IOR Level"].default_value = 0.15
    suit_sc.data.materials.clear()
    suit_sc.data.materials.append(suit_prev_mat)
    bpy.context.collection.objects.link(suit_sc)
    suit.hide_render = True; suit.hide_viewport = True
    ev_s.to_mesh_clear()

    # Measure resulting shoulder slope & neck exposure!
    col_z = float(s_co[(np.abs(s_co[:, 0]) < 0.075) & (s_co[:, 2] > 0.45), 2].max())
    sh_in_z = float(s_co[(np.abs(s_co[:, 0] - 0.08) < 0.015) & (s_co[:, 2] > 0.40), 2].max())
    sh_out_z = float(s_co[(np.abs(s_co[:, 0] - 0.19) < 0.015) & (s_co[:, 2] > 0.40), 2].max())
    slope_deg = math.degrees(math.atan2(sh_in_z - sh_out_z, 0.11))
    chin_z = float(np.percentile(fc_co[np.abs(fc_co[:, 0]) < 0.03, 2], 18))
    print(f"Sculpted silhouette: collarZ={col_z:+.3f} sh_inZ={sh_in_z:+.3f} sh_outZ={sh_out_z:+.3f} slope={slope_deg:.1f}deg chinZ={chin_z:+.3f}")

    # 6. Build bespoke 3D Sho Hirano Center-Part +8cm Wolf-Nape hairstyle + position-matched sideburns!
    hair_anchor = mpfb_eye_mid + np.array([0.0, -0.002, -0.006], dtype=np.float32)
    r_ear_bl = fc_target_eye + fc_info["r_ear_loc"] * scale_fc
    l_ear_bl = fc_target_eye + fc_info["l_ear_loc"] * scale_fc
    sho_hair = build_sho_hirano_hair(hair_anchor, fc_co, h_co, hair_prev_png, r_ear_bl=r_ear_bl, l_ear_bl=l_ear_bl)

    # Save blend & render 6 diagnostic angles!
    blend_out = OUT_TOOLS / "mpfb_human_fc3.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    cam_tgt = Vector((0.0, -0.04, float(mpfb_eye_mid[2] - 0.025)))
    render_angles(cam_tgt, "fc3", OUT_PREV)
    print(f"Rendered 6 previews to {OUT_PREV}")

    if not args.deploy:
        print("Preview-only run complete (pass --deploy to write HPM1/HPT1 binaries).")
        return

    # === DEPLOY: Build final HPM1 + HPT1 binaries with EXACT BIND_POS_VK alignment! ===
    bpy.context.view_layer.update()
    dg3 = bpy.context.evaluated_depsgraph_get()
    mw_rig = rig.matrix_world
    def pb_vk(name: str) -> np.ndarray:
        return bl_to_vk(mw_rig @ rig.pose.bones[name].head)

    ev_sh = shoes.evaluated_get(dg3); me_sh = ev_sh.to_mesh()
    min_y = min(bl_to_vk(shoes.matrix_world @ v.co)[1] for v in me_sh.vertices)
    ev_sh.to_mesh_clear()
    rig_min_y = min(pb_vk("foot_l")[1], pb_vk("foot_r")[1]) - 0.065
    rig_to_mesh_y = min_y - rig_min_y
    mpfb_hip_y = 0.5 * (pb_vk("thigh_l")[1] + pb_vk("thigh_r")[1]) + rig_to_mesh_y
    scale_u = 0.895 / max(0.5, mpfb_hip_y - min_y)
    pelv_vk_raw = pb_vk("pelvis")
    offset_xz = np.array([-pelv_vk_raw[0], 0.0, -pelv_vk_raw[2]], dtype=np.float32)

    def xform_vk(v_bl) -> np.ndarray:
        p = bl_to_vk(v_bl)
        return np.array([(p[0] + offset_xz[0]) * scale_u, (p[1] - min_y) * scale_u, (p[2] + offset_xz[2]) * scale_u], dtype=np.float32)

    # CRITICAL v2.14.0 FIX: inv_bind[bi] = translate(-BIND_POS_VK[bi]) -> EXACT IDENTITY rest-pose skinning!
    # Eliminates the +7.3cm spine_03 chest-into-neck shrug & +3.1cm shoulder lift on Android!
    inv_bind = np.zeros((16, 16), dtype=np.float32)
    for bi in range(16):
        m = np.eye(4, dtype=np.float32)
        m[3, 0:3] = -BIND_POS_VK[bi]
        inv_bind[bi] = m.ravel()

    parts = [
        (human_trim, "skin",    0.85, 0.62, 0.55, False, False, False),
        (fc_obj,     "fc_face", 1.00, 0.60, 0.58, False, True,  False),
        (suit_sc,    "suit",    1.00, 0.86, 0.00, True,  False, False),
        (shoes,      "shoes",   1.00, 0.52, 0.00, False, False, False),
        (sho_hair,   "hair",    1.00, 0.54, 0.00, False, False, True),
    ]
    verts_out = []
    indices_out = []

    for obj, tile_key, ratio, rough, sss_val, is_suit, is_fc, is_hair in parts:
        ev = obj.evaluated_get(dg3)
        me = ev.to_mesh()
        me.transform(obj.matrix_world)
        tmp_obj = None; tmp_me = None; use_me = me
        if ratio < 0.99:
            tmp_me = bpy.data.meshes.new(f"tmp_me_{tile_key}")
            v_cos = np.empty(len(me.vertices) * 3, dtype=np.float32)
            me.vertices.foreach_get("co", v_cos)
            tmp_me.from_pydata(v_cos.reshape(-1, 3).tolist(), [], [tuple(p.vertices) for p in me.polygons])
            tmp_me.polygons.foreach_set("use_smooth", [True] * len(tmp_me.polygons))
            if me.uv_layers.active is not None:
                src_uv = me.uv_layers.active.data
                dst_uv_l = tmp_me.uv_layers.new(name="UVMap")
                uv_buf = np.empty(len(src_uv) * 2, dtype=np.float32)
                src_uv.foreach_get("uv", uv_buf)
                dst_uv_l.data.foreach_set("uv", uv_buf)
            tmp_me.update()
            tmp_obj = bpy.data.objects.new(f"tmp_{tile_key}", tmp_me)
            for vg in obj.vertex_groups:
                tmp_obj.vertex_groups.new(name=vg.name)
            for v in me.vertices:
                for g in v.groups:
                    tmp_obj.vertex_groups[g.group].add([v.index], g.weight, "REPLACE")
            bpy.context.collection.objects.link(tmp_obj)
            mod = tmp_obj.modifiers.new("Dec", "DECIMATE")
            mod.ratio = ratio; mod.use_collapse_triangulate = True
            dg_t = bpy.context.evaluated_depsgraph_get()
            ev_t = tmp_obj.evaluated_get(dg_t)
            use_me = ev_t.to_mesh()
            vg_names = [vg.name for vg in tmp_obj.vertex_groups]
        else:
            vg_names = [vg.name for vg in obj.vertex_groups]

        use_me.calc_loop_triangles()
        uv_layer = use_me.uv_layers.active.data if use_me.uv_layers.active else None
        u0, v0, u1, v1 = uv_rects[tile_key]
        vg_to_bone = [map_vgroup_to_bone(nm) for nm in vg_names]

        v_joints = []; v_weights = []
        for v in use_me.vertices:
            if is_fc:
                z_bl = v.co.z
                t_neck = max(0.0, min(1.0, (0.625 - z_bl) / 0.055))
                if t_neck > 0.02:
                    v_joints.append([3, 2, 0, 0])
                    v_weights.append([1.0 - t_neck * 0.45, t_neck * 0.45, 0.0, 0.0])
                else:
                    v_joints.append([3, 0, 0, 0])
                    v_weights.append([1.0, 0.0, 0.0, 0.0])
                continue
            if is_hair:
                # 100% Head bone on scalp/bangs/crown; smooth Head/Chest blend on +8cm wolf-nape collar tips!
                z_bl = v.co.z
                t_nape = max(0.0, min(1.0, (0.645 - z_bl) / 0.085))
                if t_nape > 0.05:
                    v_joints.append([3, 2, 0, 0])
                    v_weights.append([1.0 - 0.36 * t_nape, 0.36 * t_nape, 0.0, 0.0])
                else:
                    v_joints.append([3, 0, 0, 0])
                    v_weights.append([1.0, 0.0, 0.0, 0.0])
                continue
            bw = {}
            for g in v.groups:
                tb = vg_to_bone[g.group] if g.group < len(vg_to_bone) else -1
                if tb >= 0 and g.weight > 1e-4:
                    bw[tb] = bw.get(tb, 0.0) + float(g.weight)
            if not bw:
                pv = xform_vk(v.co)
                bw[int(np.argmin(np.linalg.norm(BIND_POS_VK - pv[None, :], axis=1)))] = 1.0
            items = sorted(bw.items(), key=lambda x: -x[1])[:4]
            js = [it[0] for it in items] + [0] * (4 - len(items))
            ws = [it[1] for it in items] + [0.0] * (4 - len(items))
            wsum = sum(ws)
            ws = [w / wsum for w in ws] if wsum > 1e-6 else [1.0, 0.0, 0.0, 0.0]
            v_joints.append(js); v_weights.append(ws)

        vert_map = {}
        part_v = 0; part_t = 0
        for tri in use_me.loop_triangles:
            tri_idx = []
            for li, vi in zip(tri.loops, tri.vertices):
                if uv_layer is not None:
                    bu, bv = uv_layer[li].uv
                    if is_fc:
                        bu = float(np.clip((bu - uv_min[0]) / max(1e-5, uv_max[0] - uv_min[0]), 0.0, 1.0))
                        bv = float(np.clip((bv - uv_min[1]) / max(1e-5, uv_max[1] - uv_min[1]), 0.0, 1.0))
                    else:
                        bu = float(np.clip(bu, 0.0, 1.0)) if is_hair else (bu % 1.0 if bu != 1.0 else 1.0)
                        bv = float(np.clip(bv, 0.0, 1.0)) if is_hair else (bv % 1.0 if bv != 1.0 else 1.0)
                    tu = u0 + bu * (u1 - u0)
                    tv = v0 + (1.0 - bv) * (v1 - v0)
                else:
                    tu, tv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                k = (vi, int(round(tu * 4096)), int(round(tv * 4096)))
                idx = vert_map.get(k)
                if idx is None:
                    v = use_me.vertices[vi]
                    pv = xform_vk(v.co)
                    n_src = fc_blended_normals[vi] if (is_fc and fc_blended_normals is not None and vi < len(fc_blended_normals)) else v.normal
                    nv = bl_to_vk(n_src)
                    nl = float(np.linalg.norm(nv))
                    nv = nv / nl if nl > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
                    v_sss = sss_val
                    if is_suit and uv_layer is not None:
                        bu_s, bv_s = uv_layer[li].uv
                        bu_s = bu_s % 1.0 if bu_s != 1.0 else 1.0
                        bv_s = bv_s % 1.0 if bv_s != 1.0 else 1.0
                        if (bv_s > 0.58 and bu_s < 0.72) or (bu_s >= 0.75) or (bu_s >= 0.70 and bv_s > 0.58):
                            v_sss = -1.0
                    idx = len(verts_out)
                    vert_map[k] = idx
                    verts_out.append((
                        float(pv[0]), float(pv[1]), float(pv[2]),
                        float(nv[0]), float(nv[1]), float(nv[2]),
                        1.0, 1.0, 1.0, float(rough),
                        int(v_joints[vi][0]), int(v_joints[vi][1]), int(v_joints[vi][2]), int(v_joints[vi][3]),
                        float(v_weights[vi][0]), float(v_weights[vi][1]), float(v_weights[vi][2]), float(v_weights[vi][3]),
                        float(v_sss), float(tu), float(tv),
                    ))
                    part_v += 1
                tri_idx.append(idx)
            indices_out.extend(tri_idx); part_t += 1

        part_start_i = len(indices_out) - part_t * 3
        max_edge = 0.0
        for ti in range(part_start_i, len(indices_out), 3):
            a, b, c = indices_out[ti], indices_out[ti + 1], indices_out[ti + 2]
            pa = np.array(verts_out[a][:3], np.float32)
            pb = np.array(verts_out[b][:3], np.float32)
            pc = np.array(verts_out[c][:3], np.float32)
            max_edge = max(max_edge, float(max(np.linalg.norm(pa - pb), np.linalg.norm(pb - pc), np.linalg.norm(pc - pa))))
        print(f"  packed {tile_key:9s}: verts={part_v:5d} tris={part_t:5d} max_edge={max_edge:.4f}m")
        if max_edge > 0.16:
            raise RuntimeError(f"Part '{tile_key}' exploded edge {max_edge:.3f}m!")
        if tmp_obj is not None:
            ev_t.to_mesh_clear()
            bpy.data.objects.remove(tmp_obj, do_unlink=True)
            bpy.data.meshes.remove(tmp_me)
        ev.to_mesh_clear()

    mesh_path = OUT_MODELS / "human_mesh.bin"
    with mesh_path.open("wb") as f:
        f.write(b"HPM1")
        f.write(struct.pack("<II", len(verts_out), len(indices_out)))
        f.write(inv_bind.tobytes())
        for v in verts_out:
            f.write(struct.pack("<10f4I7f", *v))
        f.write(struct.pack(f"<{len(indices_out)}I", *indices_out))

    def write_hpt1(path: Path, data_u8: np.ndarray) -> None:
        with path.open("wb") as f:
            f.write(b"HPT1")
            f.write(struct.pack("<II", data_u8.shape[1], data_u8.shape[0]))
            f.write(data_u8.tobytes())

    write_hpt1(OUT_MODELS / "human_atlas.bin", atlas)
    write_hpt1(OUT_MODELS / "human_normal.bin", normal_atlas)
    write_hpt1(OUT_MODELS / "human_orm.bin", orm_atlas)
    print(f"DEPLOYED! verts={len(verts_out)} tris={len(indices_out)//3} mesh={mesh_path.stat().st_size:,} B")


if __name__ == "__main__":
    main()
