"""Export CC0 MPFB2 human body fused with FaceCapture #3 HighQuality face/ears/neck.

Preserves:
  - Exact MPFB2 posed I-pose, rig pivots, clothing, shoes, short02 hair, and 16-bone HPM1 layout
  - Exact 1024x1024 HPT1 PBR atlas footprint (ZERO VRAM/APK bloat!) by reclaiming unused eyes/eyebrows
    tiles and tightly cropping FC3 UV bounds into a dedicated 512x512 high-density face tile!

Outputs (overwrites assets only when --deploy is passed; default writes *_fc3 previews first!):
  - d:/human_physics/android_demo/tools/facecapture3_preview/fc3_front.png
  - d:/human_physics/android_demo/tools/facecapture3_preview/fc3_closeup.png
  - d:/human_physics/android_demo/tools/facecapture3_preview/fc3_left.png
  - d:/human_physics/android_demo/tools/facecapture3_preview/fc3_right.png
  - d:/human_physics/android_demo/tools/facecapture3_preview/fc3_back.png
  - d:/human_physics/android_demo/tools/facecapture3_preview/fc3_34.png
  - d:/human_physics/android_demo/tools/facecapture3_preview/atlas_fc3_preview.png
  - d:/human_physics/android_demo/tools/mpfb_human_fc3.blend
"""
from __future__ import annotations

import argparse
from collections import deque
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
    pix = np.flipud(pix)  # Blender row 0 bottom -> top-left row 0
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


def compute_fc3_alignment_and_crop(fc_obj, albedo_u8: np.ndarray):
    """Align FC3 (raw cm, tilted) cleanly into MPFB2 head space (m, +X left, -Y front, +Z up),
    and crop out the black hairnet cap + red/white shirt scrap + extreme wispy back hair.
    """
    me = fc_obj.data
    n_v = len(me.vertices)
    co = np.empty(n_v * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    # Extract per-vertex UV (top-left pixel lookup into albedo_u8)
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

    # Exact landmark lookup in diffuse_albedo_1k top-left coords!
    def landmark(tx, ty, rad=18):
        u0 = tx / 1024.0
        v0 = 1.0 - ty / 1024.0
        d2 = (uv_v[:, 0] - u0) ** 2 + (uv_v[:, 1] - v0) ** 2
        m = d2 < (rad / 1024.0) ** 2
        return co[m].mean(axis=0)

    r_ear = landmark(198, 225, 22)
    l_ear = landmark(902, 725, 22)
    # Refine pupils precisely by dark iris centroid inside each eye window!
    def pupil(tx, ty, rad=26):
        u0 = tx / 1024.0; v0 = 1.0 - ty / 1024.0
        d2 = (uv_v[:, 0] - u0) ** 2 + (uv_v[:, 1] - v0) ** 2
        m = (d2 < (rad / 1024.0) ** 2) & (lum < 0.22)
        if m.sum() < 10:
            m = d2 < (14 / 1024.0) ** 2
        return co[m].mean(axis=0), uv_v[m].mean(axis=0)

    r_eye, r_eye_uv = pupil(545, 300, 30)
    l_eye, l_eye_uv = pupil(708, 412, 30)
    mouth = landmark(525, 478, 16)
    fore_m = landmark(668, 302, 14)

    # Exact orthonormal head frame: +X = left (r_eye -> l_eye), +Z = up (mouth -> forehead), +Y = back (-Y = nose front!)
    x_ax = l_eye - r_eye
    # Blend slightly with ear-to-ear horizontal to suppress slight eye gaze asymmetry (keep mostly eyes!)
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

    # Verify handedness & nose direction: nose must point along -Y!
    nose = landmark(565, 425, 16)
    if np.dot(nose - eye_mid, y_ax) > 0:
        z_ax = -z_ax
        y_ax = np.cross(z_ax, x_ax)
        y_ax /= np.linalg.norm(y_ax)
    R_raw_to_head = np.stack([x_ax, y_ax, z_ax], axis=0)  # det = +1!
    print(f"FC3 det(R)={np.linalg.det(R_raw_to_head):+.4f} eye_sep={np.linalg.norm(l_eye-r_eye):.3f}cm ear_sep={np.linalg.norm(l_ear-r_ear):.3f}cm")

    # Detect exact black hairnet line in 2D top-left UV space!
    # Look at diffuse_albedo_1k.png: the dark elastic band is a super crisp diagonal line from ~(455,138) to ~(888,452)!
    # Notice: normal vector pointing INTO forehead/face (down-left) in top-left UV coords!
    p1 = np.array([452.0, 148.0], dtype=np.float32)  # slightly BELOW elastic band on subject's right temple
    p2 = np.array([882.0, 456.0], dtype=np.float32)  # slightly BELOW elastic band on subject's left temple
    # Refine along 9 vertical probes perpendicularly across the line to lock onto the exact dark band bottom!
    dv_line = p2 - p1
    dn_in = np.array([-dv_line[1], dv_line[0]], dtype=np.float32) # points down-left (into face)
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
            # Take the INWARD (max s) edge of the dark band + 4px safety margin into clean forehead skin!
            band_pts.append(base + (max(dark_pos) + 5.0) * dn_in)
    if len(band_pts) >= 5:
        bp = np.array(band_pts)
        # Fit straight line in UV space: ax*u + ay*v + c >= 0 -> keep!
        mean_b = bp.mean(axis=0)
        uu, ss, vt = np.linalg.svd(bp - mean_b)
        t_dir = vt[0]
        n_in = np.array([-t_dir[1], t_dir[0]], dtype=np.float32)
        if np.dot(n_in, dn_in) < 0: n_in = -n_in
        print(f"FC3 hairnet band refined ({len(band_pts)} pts): mean_tl=({mean_b[0]:.1f},{mean_b[1]:.1f}) n_in=({n_in[0]:+.3f},{n_in[1]:+.3f})")
    else:
        mean_b = 0.5 * (p1 + p2) + 8.0 * dn_in
        n_in = dn_in
        print("FC3 hairnet band fallback line used!")

    # Transform vertices into local head frame (cm, centered at eye_mid)
    local_cm = (co - eye_mid[None, :]) @ R_raw_to_head.T

    # Build vertex keep mask:
    #  1. Strictly BELOW the hairnet elastic band in 2D top-left UV space (with slight curve tolerance near temples)
    uv_tl = np.stack([uv_v[:, 0] * 1024.0, (1.0 - uv_v[:, 1]) * 1024.0], axis=-1)
    signed_fore = (uv_tl - mean_b[None, :]) @ n_in
    #  2. Also remove dark black hairnet / black background texels near upper edge (keep eyebrows/eyes/dark hair near ears!)
    in_brow_eye = (local_cm[:, 2] > -2.5) & (local_cm[:, 2] < 2.2) & (np.abs(local_cm[:, 0]) < 6.5) & (local_cm[:, 1] < 3.0)
    # 3. Remove hanging shirt/collar scrap cleanly at neck bottom (in head frame Z and UV bottom-left corner!)
    neck_cut_z = -12.6
    is_shirt_uv = (uv_tl[:, 0] < 360.0) & (uv_tl[:, 1] > 700.0)
    # 4. Clean geometric crop (NO noisy lum<0.25 polka-dot holes on shaded jaw/neck/ears!):
    # Keeps 100% solid cheek, jaw, neck, and BOTH ears, while dropping only true black hairnet/back-hair!
    is_skin_or_ear = (rgb[:, 0] > 0.14) & (rgb[:, 0] > rgb[:, 2] * 1.12)
    is_back_wisp = (local_cm[:, 1] > 9.8) & (local_cm[:, 2] < 3.0) & (lum < 0.11)
    is_temple_hair = (np.abs(local_cm[:, 0]) > 6.2) & (local_cm[:, 1] > 3.5) & (local_cm[:, 2] > 0.5) & (lum < 0.08) & (~is_skin_or_ear)
    is_neck_back_dark = (local_cm[:, 2] < -4.0) & (local_cm[:, 1] > 7.2) & (lum < 0.09)
    # 5. Pull crop slightly into clean skin just below dark elastic band (top edge)
    keep_v = (
        ((signed_fore > 2.5) | ((np.abs(local_cm[:, 0]) > 6.8) & (local_cm[:, 2] < 1.6) & is_skin_or_ear & (lum > 0.10)))
        & (local_cm[:, 2] > neck_cut_z)
        & (~is_shirt_uv)
        & (~is_back_wisp)
        & (~is_temple_hair)
        & (~is_neck_back_dark)
        & (lum > 0.030)
    )
    # Remove any isolated dark temple hairnet fragments sticking up near the top band
    keep_v &= ~((signed_fore < 22.0) & (lum < 0.12) & (~in_brow_eye) & (local_cm[:, 2] > 1.2))
    # Remove extreme back-ear rim behind ear back-plane so ear sits cleanly on MPFB head without dark halo
    keep_v &= ~((local_cm[:, 1] > 10.6) & (local_cm[:, 2] < 2.5))

    # Extract largest connected component of polygons so ZERO floating crumbs survive!
    keep_polys = []
    for pi, p in enumerate(me.polygons):
        if all(keep_v[vi] for vi in p.vertices):
            keep_polys.append(pi)
    adj = {}
    for pi in keep_polys:
        for vi in me.polygons[pi].vertices:
            adj.setdefault(vi, []).append(pi)
    vis = set()
    best_comp = []
    for pi in keep_polys:
        if pi in vis: continue
        comp = []
        q = deque([pi])
        vis.add(pi)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for vi in me.polygons[cur].vertices:
                for nb in adj.get(vi, ()):
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp
    print(f"FC3 crop: {len(me.polygons)} -> {len(keep_polys)} masked -> {len(best_comp)} largest component tris")

    # Compute exact tight UV crop box of kept polygons (for maximum crispness in 512x512 atlas tile!)
    used_verts = set()
    uv_pts = []
    for pi in best_comp:
        p = me.polygons[pi]
        for li, vi in zip(p.loop_indices, p.vertices):
            used_verts.add(vi)
            uv_pts.append(uv_d[li].uv)
    uv_pts = np.array(uv_pts, dtype=np.float32)
    uv_min = np.clip(uv_pts.min(axis=0) - 0.008, 0.0, 1.0)
    uv_max = np.clip(uv_pts.max(axis=0) + 0.008, 0.0, 1.0)
    print(f"FC3 tight UV box: u=[{uv_min[0]:.3f},{uv_max[0]:.3f}] v=[{uv_min[1]:.3f},{uv_max[1]:.3f}]")

    # Record eye pupil centers in local cm for exact MPFB alignment & glossy cornea ORM masking!
    r_eye_loc = (r_eye - eye_mid) @ R_raw_to_head.T
    l_eye_loc = (l_eye - eye_mid) @ R_raw_to_head.T
    print(f"FC3 eye pupils local_cm: R={np.round(r_eye_loc,2)} L={np.round(l_eye_loc,2)}")
    uv_list = sorted(used_verts)
    skin_samp = rgb[uv_list]
    loc_samp = local_cm[uv_list]
    ch_m = (np.abs(loc_samp[:, 0]) > 2.0) & (np.abs(loc_samp[:, 0]) < 5.5) & (loc_samp[:, 2] > -5.5) & (loc_samp[:, 2] < -1.5)
    fc_skin_rgb = skin_samp[ch_m].mean(axis=0) if ch_m.any() else np.array([0.69, 0.45, 0.34], np.float32)
    print(f"FC3 cheek raw sRGB = {np.round(fc_skin_rgb, 3)}")

    return dict(
        co_local_cm=local_cm,
        keep_polys=best_comp,
        uv_min=uv_min,
        uv_max=uv_max,
        r_eye_uv=r_eye_uv,
        l_eye_uv=l_eye_uv,
        r_eye_loc=r_eye_loc,
        l_eye_loc=l_eye_loc,
        fc_skin_rgb=fc_skin_rgb,
        neck_cut_z=neck_cut_z,
        albedo_u8=albedo_u8,
    )


def build_pbr_atlases_fc3(fc_info: dict, uv_min: np.ndarray, uv_max: np.ndarray):
    """Pack 1024x1024 PBR atlases with ZERO extra VRAM/APK bloat:
       - skin  (hands/neck/cranium): (0,   0,   512, 512)  [color-matched to FC3 cheek/neck!]
       - suit  (shirt + jeans):      (512, 0,   1024,512)
       - shoes:                      (0,   512, 256, 768)
       - hair  (short02):            (256, 512, 512, 1024)
       - fc_face (cropped FC3 8K!):  (512, 512, 1024,1024) [HUGE 512x512 crisp face tile!]
    """
    atlas = np.zeros((1024, 1024, 4), dtype=np.uint8)
    atlas[..., 3] = 255
    normal_atlas = np.empty((1024, 1024, 4), dtype=np.uint8)
    normal_atlas[..., 0] = 128; normal_atlas[..., 1] = 128; normal_atlas[..., 2] = 255; normal_atlas[..., 3] = 255
    orm_atlas = np.empty((1024, 1024, 4), dtype=np.uint8)
    orm_atlas[..., 0] = 255; orm_atlas[..., 1] = 160; orm_atlas[..., 2] = 0; orm_atlas[..., 3] = 255

    rects = {
        "skin":    (0,   0,   512, 512),
        "suit":    (512, 0,   1024,512),
        "shoes":   (0,   512, 256, 768),
        "hair":    (256, 512, 512, 1024),
        "fc_face": (512, 512, 1024,1024),
    }
    paths = {
        "skin":  DATA_ROOT / r"skins\young_asian_male\young_lightskinned_male_diffuse3.png",
        "suit":  DATA_ROOT / r"clothes\male_casualsuit02\male_casualsuit02_diffuse.png",
        "shoes": DATA_ROOT / r"clothes\shoes02\shoes02_diffuse.png",
        "hair":  DATA_ROOT / r"hair\short02\short02_diffuse.png",
    }

    uv_rects = {}
    fc_skin = fc_info["fc_skin_rgb"]
    for key, (x0, y0, x1, y1) in rects.items():
        w, h = x1 - x0, y1 - y0
        if key == "fc_face":
            # Load full 4096 or 8192 diffuse_albedo? Wait: crop directly from 2048 resample for ultra-crisp 512 face!
            src_2k = load_image_rgba(FC3_DIR / "diffuse_albedo.png", 2048, 2048)
            sh, sw = src_2k.shape[0], src_2k.shape[1]
            # Top-left slice bounds from UV [uv_min..uv_max] (v=1 is row 0!)
            r0 = int(np.clip(round((1.0 - uv_max[1]) * sh), 0, sh - 2))
            r1 = int(np.clip(round((1.0 - uv_min[1]) * sh), r0 + 2, sh))
            c0 = int(np.clip(round(uv_min[0] * sw), 0, sw - 2))
            c1 = int(np.clip(round(uv_max[0] * sw), c0 + 2, sw))
            crop = src_2k[r0:r1, c0:c1, :3].astype(np.float32)
            # Resample crop bilinearly to (512, 512)
            ys = np.linspace(0, crop.shape[0] - 1, h, dtype=np.float32)
            xs = np.linspace(0, crop.shape[1] - 1, w, dtype=np.float32)
            yy0 = np.floor(ys).astype(np.int32); xx0 = np.floor(xs).astype(np.int32)
            yy1 = np.minimum(yy0 + 1, crop.shape[0] - 1); xx1 = np.minimum(xx0 + 1, crop.shape[1] - 1)
            wy = (ys - yy0)[:, None, None]; wx = (xs - xx0)[None, :, None]
            rs = ((crop[yy0[:, None], xx0[None, :]] * (1 - wx) + crop[yy0[:, None], xx1[None, :]] * wx) * (1 - wy) +
                  (crop[yy1[:, None], xx0[None, :]] * (1 - wx) + crop[yy1[:, None], xx1[None, :]] * wx) * wy)
            # Slight edge dilation over pure-black texels so mipmaps NEVER bleed black fringes into ears/neck!
            lum_c = 0.299 * rs[..., 0] + 0.587 * rs[..., 1] + 0.114 * rs[..., 2]
            bg_mask = lum_c < 10.0
            # Gently brighten & balance FC3 delight albedo for natural PBR studio look matching body skin!
            rs[..., 0] *= 1.07
            rs[..., 1] *= 1.12
            rs[..., 2] *= 1.15
            rs = np.clip(rs, 0.0, 255.0)
            rs[bg_mask] = np.clip(fc_skin * np.array([1.07, 1.12, 1.15]) * 255.0 * 0.92, 0, 255)
            arr = np.empty((h, w, 4), dtype=np.uint8)
            arr[..., :3] = np.clip(rs + 0.5, 0, 255).astype(np.uint8)
            arr[..., 3] = 255

            # High-pass micro-pore normal map for photorealistic skin relief!
            raw_rf = arr[..., 0].astype(np.float32)
            raw_gf = arr[..., 1].astype(np.float32)
            raw_bf = arr[..., 2].astype(np.float32)
            raw_lum = (0.299 * raw_rf + 0.587 * raw_gf + 0.114 * raw_bf) / 255.0
            hp = raw_lum - box_blur_2d(raw_lum, 3)
            # Suppress normal bump on eyes & dark hairline edges
            normal_atlas[y0:y1, x0:x1] = height_to_normal_u8(hp * np.where(bg_mask, 0.0, 1.0), strength=1.7)

            # ORM: pores AO, matte-natural skin roughness ~0.48-0.58, subtle lips ~0.34, wet glossy eyes ~0.07!
            # NOTE: restrict glossy lip mask strictly to the mouth (raw_rf >> raw_gf/bf inside face) so cheeks stay matte!
            ao_f = np.clip(0.80 + 0.20 * np.clip((raw_lum - 0.25) / 0.45, 0.0, 1.0), 0.78, 1.0)
            yy, xx = np.mgrid[0:h, 0:w]
            # Mouth sits in center-low of cropped FC3 face tile (~0.45..0.55 of eye->neck span)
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
            mouth_uv = eye_mid_uv + e_down * (ed_len * 0.96)
            in_mouth_box = (np.hypot(xx - mouth_uv[0], yy - mouth_uv[1]) < ed_len * 0.42)
            is_lip = in_mouth_box & (raw_rf > raw_gf * 1.48) & (raw_rf > raw_bf * 1.55) & (raw_lum < 0.52) & (~bg_mask)
            rough = np.clip(0.58 - 0.10 * np.clip((raw_lum - 0.42) / 0.35, 0.0, 1.0) + 0.12 * hp, 0.48, 0.64)
            rough = np.where(is_lip, 0.34, rough)
            # Glossy wet cornea catchlight mask around detected R & L pupil centers!
            for eu, ev in ((r_eu, r_ev), (l_eu, l_ev)):
                ed = np.hypot(xx - eu, yy - ev)
                in_cornea = (ed < 22.0) & ((raw_lum < 0.24) | ((raw_lum > 0.55) & (raw_rf < raw_bf * 1.28)))
                rough = np.where(in_cornea, 0.07, rough)
                # Flatten normal on wet cornea
                n_tile = normal_atlas[y0:y1, x0:x1]
                n_tile[in_cornea, 0] = 128; n_tile[in_cornea, 1] = 128; n_tile[in_cornea, 2] = 255
            orm_tile = np.empty((h, w, 4), dtype=np.uint8)
            orm_tile[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 1] = np.clip(rough * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 2] = 0
            orm_tile[..., 3] = 255
            orm_atlas[y0:y1, x0:x1] = orm_tile
        else:
            arr = load_image_rgba(paths[key], w, h)
            raw_rf = arr[..., 0].astype(np.float32)
            raw_gf = arr[..., 1].astype(np.float32)
            raw_bf = arr[..., 2].astype(np.float32)
            raw_lum = (0.299 * raw_rf + 0.587 * raw_gf + 0.114 * raw_bf) / 255.0
            if key == "hair":
                low_a = arr[..., 3] < 24
                arr[low_a, :3] = np.array([34, 28, 25], dtype=np.uint8)
                # Slightly darken MPFB hair to match Japanese black-brown hair of FaceCapture #3!
                arr[..., :3] = np.clip(arr[..., :3].astype(np.float32) * 0.56 + 0.5, 0, 255).astype(np.uint8)
                n_hair = load_image_rgba(DATA_ROOT / r"hair\short02\short02_normal.png", w, h)
                n_hair[..., 3] = 255
                normal_atlas[y0:y1, x0:x1] = n_hair
                orm_tile = np.empty((h, w, 4), dtype=np.uint8)
                orm_tile[..., 0] = np.clip((0.58 + 0.42 * np.clip(raw_lum * 2.2, 0.0, 1.0)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 1] = np.clip(np.clip(0.68 - 0.20 * np.clip(raw_lum * 2.4, 0.0, 1.0), 0.46, 0.74) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 2] = 0; orm_tile[..., 3] = 255
                orm_atlas[y0:y1, x0:x1] = orm_tile
            elif key == "skin":
                arr[..., 3] = 255
                # Color-match MPFB skin (hands, neck back, forearms) seamlessly to brightened FaceCapture #3 tone!
                fc_target = np.clip(fc_skin * np.array([1.07, 1.12, 1.15], np.float32), 0.15, 0.95)
                m_sk = (raw_rf > 110.0) & (raw_rf > raw_bf * 1.15)
                if m_sk.any():
                    mp_mean = np.array([raw_rf[m_sk].mean(), raw_gf[m_sk].mean(), raw_bf[m_sk].mean()], np.float32) / 255.0
                    ratio = np.clip(fc_target / np.maximum(mp_mean, 0.15), 0.65, 1.20)
                    print(f"Skin match MPFB {np.round(mp_mean,3)} -> FC3* {np.round(fc_target,3)} ratio={np.round(ratio,3)}")
                    arr[..., 0] = np.clip(raw_rf * ratio[0] + 0.5, 0, 255).astype(np.uint8)
                    arr[..., 1] = np.clip(raw_gf * ratio[1] + 0.5, 0, 255).astype(np.uint8)
                    arr[..., 2] = np.clip(raw_bf * ratio[2] + 0.5, 0, 255).astype(np.uint8)
                hp = raw_lum - box_blur_2d(raw_lum, 4)
                normal_atlas[y0:y1, x0:x1] = height_to_normal_u8(hp, strength=1.4)
                orm_tile = np.empty((h, w, 4), dtype=np.uint8)
                orm_tile[..., 0] = np.clip(np.clip(0.78 + 0.22 * np.clip((raw_lum - 0.30) / 0.50, 0.0, 1.0), 0.75, 1.0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 1] = np.clip(np.clip(0.56 - 0.14 * np.clip((raw_lum - 0.45) / 0.40, 0.0, 1.0) + 0.18 * hp, 0.44, 0.62) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 2] = 0; orm_tile[..., 3] = 255
                orm_atlas[y0:y1, x0:x1] = orm_tile
            elif key == "suit":
                arr[..., 3] = 255
                yy, xx = np.mgrid[0:h, 0:w]
                in_torso = (yy < int(h * 0.42)) & (xx < int(w * 0.72))
                in_sleeves = ((xx >= int(w * 0.70)) & (yy < int(h * 0.42))) | (xx >= int(w * 0.75))
                is_blue = (in_torso | in_sleeves) & (raw_bf > raw_rf * 1.18) & (raw_bf > 60.0)
                lum = np.clip((0.299 * raw_rf + 0.587 * raw_gf + 0.114 * raw_bf) * 2.45, 55.0, 248.0)
                arr[is_blue, 0] = lum[is_blue].astype(np.uint8)
                arr[is_blue, 1] = lum[is_blue].astype(np.uint8)
                arr[is_blue, 2] = lum[is_blue].astype(np.uint8)
                n_suit = load_image_rgba(DATA_ROOT / r"clothes\male_casualsuit02\male_casualsuit02_normal.png", w, h)
                nf = n_suit[..., :3].astype(np.float32) / 127.5 - 1.0
                nf[..., 0] *= 1.15; nf[..., 1] *= 1.15
                nl = np.sqrt(np.sum(nf * nf, axis=-1, keepdims=True) + 1e-8)
                n_suit[..., :3] = np.clip((nf / nl * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                n_suit[..., 3] = 255
                normal_atlas[y0:y1, x0:x1] = n_suit
                ao_suit = load_image_rgba(DATA_ROOT / r"clothes\male_casualsuit02\male_casualsuit02_ao.png", w, h)
                ao_f = 0.30 + 0.70 * (ao_suit[..., 0].astype(np.float32) / 255.0)
                hp = raw_lum - box_blur_2d(raw_lum, 3)
                in_jeans = (yy >= int(h * 0.42)) & (xx < int(w * 0.75))
                is_trim = (raw_rf > raw_bf * 1.35) & (raw_rf > 110.0) & (~in_jeans)
                rough = np.where(in_jeans, 0.88 - 0.14 * raw_lum + 0.25 * hp, 0.84 - 0.10 * raw_lum + 0.25 * hp)
                rough = np.where(is_trim, 0.44 - 0.06 * raw_lum, rough)
                orm_tile = np.empty((h, w, 4), dtype=np.uint8)
                orm_tile[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 1] = np.clip(np.clip(rough, 0.35, 0.96) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 2] = 0; orm_tile[..., 3] = 255
                orm_atlas[y0:y1, x0:x1] = orm_tile
            elif key == "shoes":
                arr[..., 3] = 255
                micro_h = 0.65 * raw_lum + 0.35 * (raw_lum - box_blur_2d(raw_lum, 4) + 0.5)
                normal_atlas[y0:y1, x0:x1] = height_to_normal_u8(micro_h, strength=2.4)
                yy, xx = np.mgrid[0:h, 0:w]
                is_sole = (yy < int(h * 0.36)) | (raw_lum > 0.52)
                ao_f = np.clip(0.52 + 0.48 * np.clip(raw_lum * 2.0, 0.0, 1.0), 0.48, 1.0)
                rough = np.where(is_sole, 0.76 + 0.12 * (1.0 - raw_lum), 0.40 + 0.18 * (1.0 - np.clip(raw_lum * 2.2, 0.0, 1.0)))
                metal = np.where((raw_lum > 0.62) & (~is_sole), 0.25, 0.02)
                orm_tile = np.empty((h, w, 4), dtype=np.uint8)
                orm_tile[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 1] = np.clip(np.clip(rough, 0.32, 0.92) * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 2] = np.clip(metal * 255.0 + 0.5, 0, 255).astype(np.uint8)
                orm_tile[..., 3] = 255
                orm_atlas[y0:y1, x0:x1] = orm_tile

        atlas[y0:y1, x0:x1] = arr
        pad = 1.5 / 1024.0
        uv_rects[key] = (x0 / 1024.0 + pad, y0 / 1024.0 + pad, x1 / 1024.0 - pad, y1 / 1024.0 - pad)

    save_preview_png(atlas, OUT_PREV / "atlas_fc3_preview.png")
    save_preview_png(normal_atlas, OUT_PREV / "normal_fc3_preview.png")
    save_preview_png(orm_atlas, OUT_PREV / "orm_fc3_preview.png")
    return atlas, normal_atlas, orm_atlas, uv_rects


def render_angles(cam_target: Vector, prefix: str, out_dir: Path) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.color_type = "TEXTURE"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.show_backface_culling = False
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.render.film_transparent = False
    cam_obj = scene.camera
    if cam_obj is None:
        cd = bpy.data.cameras.new("PrevCam")
        cam_obj = bpy.data.objects.new("PrevCam", cd)
        bpy.context.collection.objects.link(cam_obj)
        scene.camera = cam_obj
    views = [
        ("front",   cam_target + Vector((0.0, -0.52, 0.01)),  38.0),
        ("34",      cam_target + Vector((0.36, -0.40, 0.03)), 38.0),
        ("right",   cam_target + Vector((-0.52, 0.0, 0.01)),  38.0),
        ("left",    cam_target + Vector((0.52, 0.0, 0.01)),   38.0),
        ("back",    cam_target + Vector((0.0, 0.52, 0.03)),   38.0),
        ("full",    Vector((0.95, -2.55, 0.12)),              35.0),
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
    ap.add_argument("--scale-mul", type=float, default=1.14)
    ap.add_argument("--y-shift", type=float, default=-0.008)
    ap.add_argument("--z-shift", type=float, default=0.002)
    ap.add_argument("--hair-z", type=float, default=-0.015)
    ap.add_argument("--hair-y", type=float, default=0.008)
    ap.add_argument("--hair-sx", type=float, default=1.02)
    ap.add_argument("--hair-sy", type=float, default=1.11)
    ap.add_argument("--hair-sz", type=float, default=1.15)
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
    hair  = bpy.data.objects["Human.short02"]
    eyes  = bpy.data.objects["Human.low-poly"]
    brows = bpy.data.objects["Human.eyebrow002"]

    # Measure MPFB2 exact eye center from evaluated low-poly eye mesh
    dg = bpy.context.evaluated_depsgraph_get()
    ev_eye = eyes.evaluated_get(dg); me_eye = ev_eye.to_mesh()
    eco = np.array([list(eyes.matrix_world @ v.co) for v in me_eye.vertices], dtype=np.float32)
    ev_eye.to_mesh_clear()
    mpfb_l_eye = eco[eco[:, 0] > 0].mean(axis=0)
    mpfb_r_eye = eco[eco[:, 0] < 0].mean(axis=0)
    mpfb_eye_mid = 0.5 * (mpfb_l_eye + mpfb_r_eye)
    mpfb_eye_sep = float(np.linalg.norm(mpfb_l_eye - mpfb_r_eye))
    print(f"MPFB eyes: R={np.round(mpfb_r_eye,4)} L={np.round(mpfb_l_eye,4)} sep={mpfb_eye_sep:.4f}m mid={np.round(mpfb_eye_mid,4)}")

    # 3. Import FaceCapture #3 HighQuality OBJ
    bpy.ops.wm.obj_import(filepath=str(FC3_DIR / "mesh_uv.obj"))
    fc_raw = next(o for o in bpy.context.selected_objects if o.type == "MESH")
    fc_info = compute_fc3_alignment_and_crop(fc_raw, fc_albedo_1k)

    # Compute exact uniform scale matching MPFB eye separation (plus slight 1.04 cheek fullness factor if helpful)
    fc_eye_sep_cm = float(np.linalg.norm(fc_info["l_eye_loc"] - fc_info["r_eye_loc"]))
    # Natural realistic human eye separation is ~6.3-6.5cm; blend eye sep & cm scale
    scale_fc = (mpfb_eye_sep / max(1.0, fc_eye_sep_cm)) * args.scale_mul
    # Place FC3 eye midpoint slightly forward (-Y) so FC3 face wraps cleanly OUTSIDE MPFB's underlying head surface!
    fc_target_eye = mpfb_eye_mid + np.array([0.0, -0.011 + args.y_shift, 0.004 + args.z_shift], dtype=np.float32)
    print(f"FC3 scale={scale_fc:.5f} (eye_sep {fc_eye_sep_cm:.2f}cm -> {mpfb_eye_sep*100:.2f}cm) target_eye={np.round(fc_target_eye,4)}")

    # 4. Build clean cropped, aligned FC3 mesh object!
    src_me = fc_raw.data
    keep_polys = fc_info["keep_polys"]
    uv_src = src_me.uv_layers.active.data
    loc_cm = fc_info["co_local_cm"]
    vert_remap = {}
    new_verts = []
    new_faces = []
    new_uvs = []
    for pi in keep_polys:
        p = src_me.polygons[pi]
        fv = []
        fuv = []
        for li, vi in zip(p.loop_indices, p.vertices):
            ni = vert_remap.get(vi)
            if ni is None:
                ni = len(new_verts)
                vert_remap[vi] = ni
                lv = loc_cm[vi].copy()
                # Gently tuck the bottom 2.5 cm of the FC3 neck (z < -9.5 cm) inward toward neck axis so it merges cleanly!
                if lv[2] < -9.5:
                    t_tuck = min(1.0, (-9.5 - lv[2]) / 3.1)
                    lv[0] *= (1.0 - 0.14 * t_tuck)
                    lv[1] = lv[1] + 0.65 * t_tuck
                p_bl = fc_target_eye + lv * scale_fc
                new_verts.append((float(p_bl[0]), float(p_bl[1]), float(p_bl[2])))
            fv.append(ni)
            fuv.append(tuple(uv_src[li].uv))
        new_faces.append(tuple(fv))
        new_uvs.extend(fuv)

    fc_me = bpy.data.meshes.new("FC3_Face")
    fc_me.from_pydata(new_verts, [], new_faces)
    fc_me.polygons.foreach_set("use_smooth", [True] * len(fc_me.polygons))
    uv_new = fc_me.uv_layers.new(name="UVMap")
    uv_new.data.foreach_set("uv", np.array(new_uvs, dtype=np.float32).ravel())
    fc_me.update()
    fc_obj = bpy.data.objects.new("FC3_Face", fc_me)
    bpy.context.collection.objects.link(fc_obj)

    # Remove giant raw imported OBJ to keep blend lightweight
    bpy.data.objects.remove(fc_raw, do_unlink=True)
    bpy.data.meshes.remove(src_me)

    # Decimate FC3 smoothly from ~150k tris down to ~4,200 tris (crisp ears, nose, lips, eyes!)
    dec = fc_obj.modifiers.new("DecFC", "DECIMATE")
    dec.ratio = min(1.0, 4400.0 / max(1.0, len(fc_me.polygons)))
    dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = fc_obj
    bpy.ops.object.modifier_apply(modifier="DecFC")
    print(f"FC3 decimated: verts={len(fc_obj.data.vertices)} tris={len(fc_obj.data.polygons)}")

    # 5. Hide MPFB eyes & eyebrows (FC3 already has ultra-realistic scanned eyes & eyebrows!)
    eyes.hide_render = True; eyes.hide_viewport = True
    brows.hide_render = True; brows.hide_viewport = True

    # Fit short02 hair smoothly around head center (0, -0.052, 0.722):
    # - Covers forehead crop seam naturally with wispy bangs (above eyebrows!)
    # - Scales outward slightly so ZERO back-of-head bald spot pokes through!
    # Tuck front-edge hair bangs slightly down onto forehead while keeping crown high & clear of scalp!
    hc = Vector((0.0, -0.052, 0.722))
    hair_me_ev = hair.data
    for v in hair_me_ev.vertices:
        p = v.co - hc
        bang_drop = -0.011 * max(0.0, min(1.0, (-p.y - 0.04) / 0.06)) * max(0.0, 1.0 - max(0.0, p.z - 0.04) / 0.06)
        v.co = hc + Vector((p.x * args.hair_sx, p.y * args.hair_sy + args.hair_y, p.z * args.hair_sz + args.hair_z + bang_drop))
    hair_me_ev.update()
    # Darken hair preview texture slightly to match final HPT1 Japanese black-brown hair!
    for mat in hair.data.materials:
        if mat and mat.node_tree:
            for n in mat.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    n.inputs["Base Color"].default_value = (0.04, 0.032, 0.028, 1.0)
                    if "Roughness" in n.inputs: n.inputs["Roughness"].default_value = 0.62

    # 6. Build 1024x1024 PBR atlases (with dedicated crisp 512x512 fc_face tile!)
    uv_min, uv_max = fc_info["uv_min"], fc_info["uv_max"]
    atlas, normal_atlas, orm_atlas, uv_rects = build_pbr_atlases_fc3(fc_info, uv_min, uv_max)

    # Save standalone color-matched FC3 face tile & MPFB skin tile for accurate Workbench preview!
    fc_prev_png = OUT_PREV / "fc_face_matched_tile.png"
    save_preview_png(atlas[512:1024, 512:1024], fc_prev_png)
    sk_prev_png = OUT_PREV / "mpfb_skin_matched_tile.png"
    save_preview_png(atlas[0:512, 0:512], sk_prev_png)

    # Assign exact matched textures to FC3_Face and Human_Trimmed for true-color Workbench preview!
    fc_mat = bpy.data.materials.new("FC3_Mat")
    fc_mat.use_nodes = True
    nt = fc_mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    tex = nt.nodes.new("ShaderNodeTexImage")
    img_fc = bpy.data.images.load(str(FC3_DIR / "diffuse_albedo.png"), check_existing=False)
    tex.image = img_fc
    # Brighten preview slightly via Hue/Sat/Value to match final exported fc_face tile
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Value"].default_value = 1.12
    nt.links.new(tex.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    if "Roughness" in bsdf.inputs: bsdf.inputs["Roughness"].default_value = 0.56
    fc_obj.data.materials.clear()
    fc_obj.data.materials.append(fc_mat)

    # Build a clean shape-key-free evaluated copy of MPFB Human, and ONLY trim MPFB's front face/ears
    # triangles that sit INSIDE FC3's covered region (so back-of-head, scalp, neck-base seamlessly tuck behind FC3!)
    bpy.context.view_layer.update()
    dg2 = bpy.context.evaluated_depsgraph_get()

    # Record FC3 covered Z range and back-of-ear Y bound for MPFB trimming
    fc_co = np.empty(len(fc_obj.data.vertices) * 3, dtype=np.float32)
    fc_obj.data.vertices.foreach_get("co", fc_co)
    fc_co = fc_co.reshape(-1, 3)
    fc_z_lo = float(np.percentile(fc_co[:, 2], 1.5))
    fc_z_hi = float(np.percentile(fc_co[:, 2], 98.5))
    print(f"FC3 placed world bounds: x=[{fc_co[:,0].min():+.3f},{fc_co[:,0].max():+.3f}] y=[{fc_co[:,1].min():+.3f},{fc_co[:,1].max():+.3f}] z=[{fc_z_lo:+.3f},{fc_z_hi:+.3f}]")

    # Apply pose to MPFB human copy & trim front face/ear triangles inside FC3 coverage
    ev_h = human.evaluated_get(dg2)
    me_h = ev_h.to_mesh()
    me_h.transform(human.matrix_world)
    h_co = np.empty(len(me_h.vertices) * 3, dtype=np.float32)
    me_h.vertices.foreach_get("co", h_co)
    h_co = h_co.reshape(-1, 3)
    # Remove MPFB's protruding front face (nose/eyes/brow/lips) and ears, AND shrink MPFB's
    # overlapped jaw/cheek vertices slightly inward (6-8mm) so ZERO z-fighting speckle occurs
    # while MPFB's full neck & cranium stay 100% solid (ZERO white behind-ear gap!).
    keep_h_faces = []
    for p in me_h.polygons:
        c = h_co[list(p.vertices)].mean(axis=0)
        in_fc_front = (c[2] > 0.655 and c[2] < 0.742 and c[1] < -0.068 and abs(c[0]) < 0.088)
        in_mpfb_ear = (c[2] > mpfb_eye_mid[2] - 0.042 and c[2] < mpfb_eye_mid[2] + 0.025 and abs(c[0]) > 0.073 and c[1] < -0.015)
        if in_fc_front or in_mpfb_ear:
            continue
        keep_h_faces.append(p.index)
    # Tuck underlying MPFB jaw/cheek vertices slightly inward behind FC3 shell (no Z-fighting!)
    tuck_m = (h_co[:, 2] > 0.625) & (h_co[:, 2] < 0.748) & (h_co[:, 1] < -0.015)
    h_co[tuck_m, 0] *= 0.90
    h_co[tuck_m, 1] += 0.008

    # Also slightly sink the MPFB back-of-head shell if any triangle pokes right behind FC3's outer border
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
    # Apply exact color-matched skin PNG to Human_Trimmed preview material!
    sk_mat = bpy.data.materials.new("Skin_Matched_Mat")
    sk_mat.use_nodes = True
    snt = sk_mat.node_tree
    sbsdf = next((n for n in snt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if sbsdf is None:
        sbsdf = snt.nodes.new("ShaderNodeBsdfPrincipled")
        sout = next((n for n in snt.nodes if n.type == "OUTPUT_MATERIAL"), None) or snt.nodes.new("ShaderNodeOutputMaterial")
        snt.links.new(sbsdf.outputs["BSDF"], sout.inputs["Surface"])
    stex = snt.nodes.new("ShaderNodeTexImage")
    stex.image = bpy.data.images.load(str(sk_prev_png), check_existing=False)
    snt.links.new(stex.outputs["Color"], sbsdf.inputs["Base Color"])
    if "Roughness" in sbsdf.inputs: sbsdf.inputs["Roughness"].default_value = 0.56
    human_trim.data.materials.clear()
    human_trim.data.materials.append(sk_mat)
    bpy.context.collection.objects.link(human_trim)
    human.hide_render = True; human.hide_viewport = True
    ev_h.to_mesh_clear()

    # Save blend & render 6 diagnostic angles!
    blend_out = OUT_TOOLS / "mpfb_human_fc3.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    cam_tgt = Vector((0.0, -0.05, float(mpfb_eye_mid[2] - 0.015)))
    render_angles(cam_tgt, "fc3", OUT_PREV)
    print(f"Rendered 6 previews to {OUT_PREV}")

    if not args.deploy:
        print("Preview-only run complete (pass --deploy to write HPM1/HPT1 binaries).")
        return

    # === DEPLOY: Build final HPM1 + HPT1 binaries ===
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

    mpfb_joint_names = [
        "pelvis", "spine_01", "spine_03", "neck_01",
        "upperarm_r", "lowerarm_r", "hand_r",
        "upperarm_l", "lowerarm_l", "hand_l",
        "thigh_r", "calf_r", "foot_r",
        "thigh_l", "calf_l", "foot_l",
    ]
    inv_bind = np.zeros((16, 16), dtype=np.float32)
    for bi, jn in enumerate(mpfb_joint_names):
        raw_j = pb_vk(jn)
        jp = np.array([
            (raw_j[0] + offset_xz[0]) * scale_u,
            (raw_j[1] + rig_to_mesh_y - min_y) * scale_u,
            (raw_j[2] + offset_xz[2]) * scale_u,
        ], dtype=np.float32)
        m = np.eye(4, dtype=np.float32)
        m[3, 0:3] = -jp
        inv_bind[bi] = m.ravel()

    parts = [
        (human_trim, "skin",    0.45, 0.48, 0.55, False, False),
        (fc_obj,     "fc_face", 1.00, 0.48, 0.55, False, True),
        (suit,       "suit",    1.00, 0.72, 0.00, True,  False),
        (shoes,      "shoes",   0.75, 0.52, 0.00, False, False),
        (hair,       "hair",    0.75, 0.74, 0.00, False, False),
    ]
    verts_out = []
    indices_out = []

    for obj, tile_key, ratio, rough, sss_val, is_suit, is_fc in parts:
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
                # Head bone 3 (100%), blending smoothly to chest bone 2 at lower neck!
                z_bl = v.co.z
                t_neck = max(0.0, min(1.0, (0.618 - z_bl) / 0.055))
                if t_neck > 0.02:
                    v_joints.append([3, 2, 0, 0])
                    v_weights.append([1.0 - t_neck * 0.45, t_neck * 0.45, 0.0, 0.0])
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
                        # Remap tight FC3 UV crop [uv_min..uv_max] -> [0..1] inside 512x512 fc_face tile!
                        bu = float(np.clip((bu - uv_min[0]) / max(1e-5, uv_max[0] - uv_min[0]), 0.0, 1.0))
                        bv = float(np.clip((bv - uv_min[1]) / max(1e-5, uv_max[1] - uv_min[1]), 0.0, 1.0))
                    else:
                        bu = bu % 1.0 if bu != 1.0 else 1.0
                        bv = bv % 1.0 if bv != 1.0 else 1.0
                    tu = u0 + bu * (u1 - u0)
                    tv = v0 + (1.0 - bv) * (v1 - v0)
                else:
                    tu, tv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                k = (vi, int(round(tu * 4096)), int(round(tv * 4096)))
                idx = vert_map.get(k)
                if idx is None:
                    v = use_me.vertices[vi]
                    pv = xform_vk(v.co)
                    nv = bl_to_vk(v.normal)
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
