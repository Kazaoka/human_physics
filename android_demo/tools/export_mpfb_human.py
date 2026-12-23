"""Export a realistic CC0 MPFB2 / MakeHuman human model for PHYSHUMAN (Android Vulkan).

Outputs:
  - d:/human_physics/android_demo/tools/mpfb_human_base.blend     (editable in Blender 5.2 LTS)
  - d:/human_physics/android_demo/tools/mpfb_preview.png          (front-3/4 visual check)
  - d:/human_physics/android_demo/tools/atlas_preview.png         (1024x1024 texture atlas check)
  - d:/human_physics/android_demo/tools/normal_preview.png        (1024x1024 tangent normal check)
  - d:/human_physics/android_demo/tools/orm_preview.png           (1024x1024 ORM: R=AO G=Rough B=Metal)
  - d:/human_physics/android_demo/app/src/main/assets/models/human_mesh.bin   (HPM1 binary)
  - d:/human_physics/android_demo/app/src/main/assets/models/human_atlas.bin  (HPT1 RGBA8 SRGB albedo)
  - d:/human_physics/android_demo/app/src/main/assets/models/human_normal.bin (HPT1 RGBA8 UNORM normal)
  - d:/human_physics/android_demo/app/src/main/assets/models/human_orm.bin    (HPT1 RGBA8 UNORM ORM)

Run:
  "C:/Program Files/Blender Foundation/Blender 5.2/blender.exe" --background --python ^
      d:/human_physics/android_demo/tools/export_mpfb_human.py
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import addon_utils
import bpy
from mathutils import Vector, Matrix, Quaternion
import numpy as np

OUT_MODELS = Path(r"d:\human_physics\android_demo\app\src\main\assets\models")
OUT_TOOLS = Path(r"d:\human_physics\android_demo\tools")
OUT_MODELS.mkdir(parents=True, exist_ok=True)
OUT_TOOLS.mkdir(parents=True, exist_ok=True)

DATA_ROOT = Path(os.environ["APPDATA"]) / r"Blender Foundation\Blender\5.2\extensions\.user\blender_org\mpfb\data"

# PHYSHUMAN exact neutral bind pose (Vulkan Y-up: +X left, +Y up, +Z front)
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

# Blender (Z-up, +X left, -Y front) -> Vulkan (Y-up, +X left, +Z front), det = +1
def bl_to_vk(v) -> np.ndarray:
    return np.array([v[0], v[2], -v[1]], dtype=np.float32)


def map_vgroup_to_bone(name: str) -> int:
    """Map MPFB 'game_engine' rig vertex group names onto PHYSHUMAN's 16 bones (0..15)."""
    n = name.lower()
    if n.endswith("_r"):
        if any(k in n for k in ("hand", "index", "middle", "ring", "pinky", "thumb")):
            return 6
        if "lowerarm" in n:
            return 5
        if "upperarm" in n:
            return 4
        if any(k in n for k in ("foot", "ball")):
            return 12
        if "calf" in n:
            return 11
        if "thigh" in n:
            return 10
        if "clavicle" in n:
            return 2
    if n.endswith("_l"):
        if any(k in n for k in ("hand", "index", "middle", "ring", "pinky", "thumb")):
            return 9
        if "lowerarm" in n:
            return 8
        if "upperarm" in n:
            return 7
        if any(k in n for k in ("foot", "ball")):
            return 15
        if "calf" in n:
            return 14
        if "thigh" in n:
            return 13
        if "clavicle" in n:
            return 2
    if n in ("neck_01", "head"):
        return 3
    if n in ("spine_02", "spine_03"):
        return 2
    if n == "spine_01":
        return 1
    if n in ("pelvis", "root"):
        return 0
    return -1


def load_image_rgba(path: Path, out_w: int, out_h: int) -> np.ndarray:
    """Load PNG via Blender image API and resize cleanly with bilinear numpy sampling."""
    img = bpy.data.images.load(str(path), check_existing=False)
    sw, sh = img.size[0], img.size[1]
    pix = np.array(img.pixels[:], dtype=np.float32).reshape((sh, sw, 4))
    bpy.data.images.remove(img)
    # Flip vertically: Blender row 0 is bottom -> top-left image row 0!
    pix = np.flipud(pix)
    # Bilinear resample to (out_h, out_w)
    ys = np.linspace(0, sh - 1, out_h, dtype=np.float32)
    xs = np.linspace(0, sw - 1, out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    c00 = pix[y0[:, None], x0[None, :]]
    c01 = pix[y0[:, None], x1[None, :]]
    c10 = pix[y1[:, None], x0[None, :]]
    c11 = pix[y1[:, None], x1[None, :]]
    out = (c00 * (1 - wx) + c01 * wx) * (1 - wy) + (c10 * (1 - wx) + c11 * wx) * wy
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def save_preview_png(arr_u8: np.ndarray, path: Path) -> None:
    h, w = arr_u8.shape[0], arr_u8.shape[1]
    prev = bpy.data.images.new(path.stem, width=w, height=h, alpha=True)
    prev.pixels[:] = (np.flipud(arr_u8).astype(np.float32) / 255.0).ravel().tolist()
    prev.filepath_raw = str(path)
    prev.file_format = "PNG"
    prev.save()
    bpy.data.images.remove(prev)


def box_blur_2d(field: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable box blur using numpy cumulative sums (no scipy/cv2)."""
    if radius <= 0:
        return field
    k = 2 * radius + 1
    p = np.pad(field, ((0, 0), (radius, radius)), mode="edge")
    cs = np.concatenate([np.zeros((field.shape[0], 1), dtype=np.float32), np.cumsum(p, axis=1)], axis=1)
    tmp = (cs[:, k:] - cs[:, :-k]) / float(k)
    p2 = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    cs2 = np.concatenate([np.zeros((1, field.shape[1]), dtype=np.float32), np.cumsum(p2, axis=0)], axis=0)
    return (cs2[k:, :] - cs2[:-k, :]) / float(k)


def height_to_normal_u8(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert top-left-origin heightmap [0..1] to OpenGL tangent-space normal map (+X right, +Y up, +Z out)."""
    h_pad = np.pad(height, 1, mode="edge")
    # Sobel derivatives (col = +X right, row = +v down = -Y_opengl up)
    dh_dx = ((h_pad[:-2, 2:] + 2.0 * h_pad[1:-1, 2:] + h_pad[2:, 2:]) -
             (h_pad[:-2, :-2] + 2.0 * h_pad[1:-1, :-2] + h_pad[2:, :-2])) * 0.125
    dh_dr = ((h_pad[2:, :-2] + 2.0 * h_pad[2:, 1:-1] + h_pad[2:, 2:]) -
             (h_pad[:-2, :-2] + 2.0 * h_pad[:-2, 1:-1] + h_pad[:-2, 2:])) * 0.125
    nx = -dh_dx * strength
    ny = dh_dr * strength   # +dr is down, so higher height below tilts normal UP (+Y_opengl)
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty((height.shape[0], height.shape[1], 4), dtype=np.uint8)
    out[..., 0] = np.clip((nx * inv_len * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip((ny * inv_len * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out[..., 2] = np.clip((nz * inv_len * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = 255
    return out


def build_pbr_atlases() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, tuple[float, float, float, float]]]:
    """Pack MakeHuman CC0 Albedo (SRGB), Normal (UNORM OpenGL), and ORM (R=AO, G=Rough, B=Metal) 1024x1024 atlases."""
    atlas = np.zeros((1024, 1024, 4), dtype=np.uint8)
    atlas[..., 3] = 255
    normal_atlas = np.empty((1024, 1024, 4), dtype=np.uint8)
    normal_atlas[..., 0] = 128
    normal_atlas[..., 1] = 128
    normal_atlas[..., 2] = 255
    normal_atlas[..., 3] = 255
    orm_atlas = np.empty((1024, 1024, 4), dtype=np.uint8)
    orm_atlas[..., 0] = 255  # AO
    orm_atlas[..., 1] = 160  # Roughness
    orm_atlas[..., 2] = 0    # Metallic
    orm_atlas[..., 3] = 255

    # Tile rects in top-left normalized (u0, v0, u1, v1)
    tiles = {
        "skin":     (DATA_ROOT / r"skins\young_asian_male\young_lightskinned_male_diffuse3.png", (0, 0, 512, 512)),
        "suit":     (DATA_ROOT / r"clothes\male_casualsuit02\male_casualsuit02_diffuse.png",     (512, 0, 1024, 512)),
        "shoes":    (DATA_ROOT / r"clothes\shoes02\shoes02_diffuse.png",                         (0, 512, 512, 1024)),
        "hair":     (DATA_ROOT / r"hair\short02\short02_diffuse.png",                            (512, 512, 768, 1024)),
        "eyes":     (DATA_ROOT / r"eyes\materials\brown_eye.png",                                (768, 512, 1024, 768)),
        "eyebrows": (DATA_ROOT / r"eyebrows\eyebrow002\eyebrow002.png",                          (768, 768, 1024, 1024)),
    }
    uv_rects = {}
    for key, (img_path, (x0, y0, x1, y1)) in tiles.items():
        w, h = x1 - x0, y1 - y0
        arr = load_image_rgba(img_path, w, h)
        # Keep raw RGB/lum copy before desaturating shirt for PBR map synthesis
        raw_rf = arr[..., 0].astype(np.float32)
        raw_gf = arr[..., 1].astype(np.float32)
        raw_bf = arr[..., 2].astype(np.float32)
        raw_lum = (0.299 * raw_rf + 0.587 * raw_gf + 0.114 * raw_bf) / 255.0

        # Keep real alpha channel for hair & eyebrows so pbr_skin.frag alpha-cutout renders wispy strands over skin!
        # Replace RGB of fully transparent texels with mean hair/brow color to avoid dark bilinear fringes.
        if key == "hair":
            bg = np.array([75, 60, 49], dtype=np.uint8)
            low_a = arr[..., 3] < 24
            arr[low_a, :3] = bg
        elif key == "eyebrows":
            bg = np.array([56, 44, 36], dtype=np.uint8)
            low_a = arr[..., 3] < 24
            arr[low_a, :3] = bg
        else:
            arr[..., 3] = 255

        # Convert ONLY the blue T-shirt fabric in male_casualsuit02 into neutral light fabric so
        # per-agent shirtColor produces 6 vivid realistic jersey colors while preserving denim jeans!
        if key == "suit":
            yy, xx = np.mgrid[0:h, 0:w]
            in_torso = (yy < int(h * 0.42)) & (xx < int(w * 0.72))
            in_sleeves = ((xx >= int(w * 0.70)) & (yy < int(h * 0.42))) | (xx >= int(w * 0.75))
            is_blue_cloth = (in_torso | in_sleeves) & (raw_bf > raw_rf * 1.18) & (raw_bf > 60.0)
            lum = np.clip((0.299 * raw_rf + 0.587 * raw_gf + 0.114 * raw_bf) * 2.45, 55.0, 248.0)
            arr[is_blue_cloth, 0] = lum[is_blue_cloth].astype(np.uint8)
            arr[is_blue_cloth, 1] = lum[is_blue_cloth].astype(np.uint8)
            arr[is_blue_cloth, 2] = lum[is_blue_cloth].astype(np.uint8)

            # Real 4K MakeHuman Normal Map + 2K AO Map!
            n_suit = load_image_rgba(DATA_ROOT / r"clothes\male_casualsuit02\male_casualsuit02_normal.png", w, h)
            n_suit[..., 3] = 255
            # Slight normal gain (1.15) keeps fabric weave & jeans seams crisp at 512x512
            nf = n_suit[..., :3].astype(np.float32) / 127.5 - 1.0
            nf[..., 0] *= 1.15
            nf[..., 1] *= 1.15
            nl = np.sqrt(np.sum(nf * nf, axis=-1, keepdims=True) + 1e-8)
            n_suit[..., :3] = np.clip((nf / nl * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            normal_atlas[y0:y1, x0:x1] = n_suit

            ao_suit = load_image_rgba(DATA_ROOT / r"clothes\male_casualsuit02\male_casualsuit02_ao.png", w, h)
            ao_f = 0.30 + 0.70 * (ao_suit[..., 0].astype(np.float32) / 255.0)
            # Fine weave micro-variation for fabric roughness
            hp = raw_lum - box_blur_2d(raw_lum, 3)
            in_jeans = (yy >= int(h * 0.42)) & (xx < int(w * 0.75))
            is_orange_trim = (raw_rf > raw_bf * 1.35) & (raw_rf > 110.0) & (~in_jeans)
            rough = np.where(in_jeans, 0.88 - 0.14 * raw_lum + 0.25 * hp, 0.84 - 0.10 * raw_lum + 0.25 * hp)
            rough = np.where(is_orange_trim, 0.44 - 0.06 * raw_lum, rough)
            orm_tile = np.empty((h, w, 4), dtype=np.uint8)
            orm_tile[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 1] = np.clip(np.clip(rough, 0.35, 0.96) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 2] = 0
            orm_tile[..., 3] = 255
            orm_atlas[y0:y1, x0:x1] = orm_tile

        elif key == "hair":
            # Real 2K MakeHuman Hair Normal Map!
            n_hair = load_image_rgba(DATA_ROOT / r"hair\short02\short02_normal.png", w, h)
            n_hair[..., 3] = 255
            normal_atlas[y0:y1, x0:x1] = n_hair
            ao_f = np.clip(0.58 + 0.42 * np.clip(raw_lum * 2.2, 0.0, 1.0), 0.55, 1.0)
            rough = np.clip(0.68 - 0.20 * np.clip(raw_lum * 2.4, 0.0, 1.0), 0.46, 0.74)
            orm_tile = np.empty((h, w, 4), dtype=np.uint8)
            orm_tile[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 1] = np.clip(rough * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 2] = 0
            orm_tile[..., 3] = 255
            orm_atlas[y0:y1, x0:x1] = orm_tile

        elif key == "shoes":
            # Height-derived micro-normal captures laces, stitching, leather seams & rubber tread
            micro_h = 0.65 * raw_lum + 0.35 * (raw_lum - box_blur_2d(raw_lum, 6) + 0.5)
            normal_atlas[y0:y1, x0:x1] = height_to_normal_u8(micro_h, strength=2.6)
            yy, xx = np.mgrid[0:h, 0:w]
            # Top band (~v < 0.36) is rubber outsole tread; lower region is stitched athletic leather upper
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

        elif key == "skin":
            # Subtle high-pass pore/lip/skin relief so lighting shadows don't turn into false bumps
            hp = raw_lum - box_blur_2d(raw_lum, 4)
            normal_atlas[y0:y1, x0:x1] = height_to_normal_u8(hp, strength=1.4)
            ao_f = np.clip(0.78 + 0.22 * np.clip((raw_lum - 0.30) / 0.50, 0.0, 1.0), 0.75, 1.0)
            # Detect red/pink lip region for gentle moist sheen (~0.30); skin sits naturally at 0.44-0.58
            is_lip = (raw_rf > raw_gf * 1.38) & (raw_rf > raw_bf * 1.42) & (raw_rf > 110.0)
            rough = np.clip(0.56 - 0.14 * np.clip((raw_lum - 0.45) / 0.40, 0.0, 1.0) + 0.18 * hp, 0.42, 0.62)
            rough = np.where(is_lip, 0.30, rough)
            orm_tile = np.empty((h, w, 4), dtype=np.uint8)
            orm_tile[..., 0] = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 1] = np.clip(rough * 255.0 + 0.5, 0, 255).astype(np.uint8)
            orm_tile[..., 2] = 0
            orm_tile[..., 3] = 255
            orm_atlas[y0:y1, x0:x1] = orm_tile

        elif key == "eyes":
            # Flat cornea normal + wet glossy roughness (0.06) for lifelike eye catchlights!
            orm_tile = np.empty((h, w, 4), dtype=np.uint8)
            orm_tile[..., 0] = 250
            orm_tile[..., 1] = int(round(0.06 * 255.0))
            orm_tile[..., 2] = 0
            orm_tile[..., 3] = 255
            orm_atlas[y0:y1, x0:x1] = orm_tile

        elif key == "eyebrows":
            orm_tile = np.empty((h, w, 4), dtype=np.uint8)
            orm_tile[..., 0] = 225
            orm_tile[..., 1] = int(round(0.76 * 255.0))
            orm_tile[..., 2] = 0
            orm_tile[..., 3] = 255
            orm_atlas[y0:y1, x0:x1] = orm_tile

        atlas[y0:y1, x0:x1] = arr
        # Inset by 1.5 texels to prevent bilinear bleeding across tile borders
        pad_u = 1.5 / 1024.0
        pad_v = 1.5 / 1024.0
        uv_rects[key] = (x0 / 1024.0 + pad_u, y0 / 1024.0 + pad_v, x1 / 1024.0 - pad_u, y1 / 1024.0 - pad_v)

    save_preview_png(atlas, OUT_TOOLS / "atlas_preview.png")
    save_preview_png(normal_atlas, OUT_TOOLS / "normal_preview.png")
    save_preview_png(orm_atlas, OUT_TOOLS / "orm_preview.png")
    return atlas, normal_atlas, orm_atlas, uv_rects


def align_bone_dir(rig_obj, bone_name: str, target_dir_arm: Vector) -> None:
    """Rotate a connected 'game_engine' bone purely via rotation_quaternion so head->tail matches target_dir_arm."""
    bpy.context.view_layer.update()
    pb = rig_obj.pose.bones.get(bone_name)
    if pb is None:
        return
    cur_dir = (pb.tail - pb.head)
    if cur_dir.length < 1e-5:
        return
    cur_dir.normalize()
    tgt = target_dir_arm.normalized()
    q_arm = cur_dir.rotation_difference(tgt)
    pb.rotation_mode = "QUATERNION"
    r_cur = pb.matrix.to_3x3().normalized()
    r_basis_cur = pb.rotation_quaternion.to_matrix()
    r_fixed = r_cur @ r_basis_cur.transposed()
    r_new_arm = q_arm.to_matrix() @ r_cur
    pb.rotation_quaternion = (r_fixed.transposed() @ r_new_arm).to_quaternion()
    bpy.context.view_layer.update()
    after_dir = (pb.tail - pb.head).normalized()
    print(f"    align {bone_name:12s}: dot={after_dir.dot(tgt):.4f} len={(pb.tail-pb.head).length:.3f} head_z={pb.head.z:.3f} dir=({after_dir.x:+.2f},{after_dir.y:+.2f},{after_dir.z:+.2f})")


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.read_userpref()
    if "bl_ext.blender_org.mpfb" not in bpy.context.preferences.addons:
        addon_utils.enable("bl_ext.blender_org.mpfb", default_set=True, persistent=False)

    from bl_ext.blender_org.mpfb.services.humanservice import HumanService

    print("=== 1. Building MPFB realistic athletic human ===")
    macro = {
        "gender": 0.85,
        "age": 0.48,
        "muscle": 0.58,
        "weight": 0.46,
        "height": 0.52,
        "proportions": 0.52,
        "cupsize": 0.0,
        "firmness": 0.5,
        "race": {"asian": 0.70, "caucasian": 0.25, "african": 0.05},
    }
    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=False,
        extra_vertex_groups=True,
        feet_on_ground=False,  # MUST be False so MPFB2 rig bones match mesh origin exactly (we ground feet to y=0 on export!)
        scale=0.1,
        macro_detail_dict=macro,
    )
    rig = HumanService.add_builtin_rig(human, "game_engine", import_weights=True)

    # Set skin + equip realistic CC0 MakeHuman assets
    HumanService.set_character_skin(
        str(DATA_ROOT / r"skins\young_asian_male\young_asian_male.mhmat"),
        human,
        skin_type="ENHANCED_SSS",
    )
    equipped = {}
    asset_specs = [
        ("eyes",     r"eyes\low-poly\low-poly.mhclo",                       "Eyes",     0),
        ("eyebrows", r"eyebrows\eyebrow002\eyebrow002.mhclo",               "Eyebrows", 0),
        ("hair",     r"hair\short02\short02.mhclo",                         "Hair",     0),
        ("suit",     r"clothes\male_casualsuit02\male_casualsuit02.mhclo",  "Clothes",  0),
        ("shoes",    r"clothes\shoes02\shoes02.mhclo",                      "Clothes",  0),
    ]
    for key, rel, atype, subdiv in asset_specs:
        obj = HumanService.add_mhclo_asset(
            str(DATA_ROOT / rel),
            human,
            asset_type=atype,
            subdiv_levels=subdiv,
            material_type="MAKESKIN",
            set_up_rigging=True,
            interpolate_weights=True,
            import_subrig=False,
            import_weights=True,
        )
        equipped[key] = obj
        print(f"  equipped {key}: {obj.name} verts={len(obj.data.vertices)} tris={sum(len(p.vertices)-2 for p in obj.data.polygons)}")

    # === 2. Pose MakeHuman A-pose into exact PHYSHUMAN straight I-pose ===
    print("=== 2. Posing 'game_engine' arms & legs into clean I-pose ===")
    bpy.context.view_layer.update()
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    # Arms straight down along -Z (with ~8 deg clearance so hands never clip thighs!)
    align_bone_dir(rig, "upperarm_l", Vector(( 0.14,  0.00, -1.0)))
    align_bone_dir(rig, "lowerarm_l", Vector(( 0.03, -0.05, -1.0)))
    align_bone_dir(rig, "upperarm_r", Vector((-0.14,  0.00, -1.0)))
    align_bone_dir(rig, "lowerarm_r", Vector((-0.03, -0.05, -1.0)))
    # Straight legs matching phc_humanoid.xml
    align_bone_dir(rig, "thigh_l",    Vector(( 0.01,  0.00, -1.0)))
    align_bone_dir(rig, "calf_l",     Vector(( 0.00,  0.01, -1.0)))
    align_bone_dir(rig, "thigh_r",    Vector((-0.01,  0.00, -1.0)))
    align_bone_dir(rig, "calf_r",     Vector(( 0.00,  0.01, -1.0)))
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Save editable .blend file for inspection/tweaking in Blender 5.2 LTS
    blend_path = OUT_TOOLS / "mpfb_human_base.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved editable blend: {blend_path}")

    # Render quick preview PNG from front-3/4 view (using Workbench for speed & clarity!)
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (1.35, -3.10, 0.35)
    direction = Vector((0.0, 0.0, 0.05)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj
    bpy.context.scene.render.engine = "BLENDER_WORKBENCH"
    bpy.context.scene.display.shading.color_type = "TEXTURE"
    bpy.context.scene.display.shading.light = "STUDIO"
    bpy.context.scene.render.resolution_x = 768
    bpy.context.scene.render.resolution_y = 1024
    bpy.context.scene.render.filepath = str(OUT_TOOLS / "mpfb_preview.png")
    bpy.ops.render.render(write_still=True)

    # === 3. Build 1024x1024 RGBA8 PBR atlases (Albedo SRGB, Normal UNORM, ORM UNORM) ===
    print("=== 3. Building 1024x1024 RGBA8 PBR atlases (Albedo + Normal + ORM) ===")
    atlas, normal_atlas, orm_atlas, uv_rects = build_pbr_atlases()

    # Measure posed MPFB bone heights to match PHYSHUMAN scale & grounding
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mw_rig = rig.matrix_world
    def pb_vk(name: str) -> np.ndarray:
        return bl_to_vk(mw_rig @ rig.pose.bones[name].head)

    # Note: 'game_engine' bones are centered around pelvis (foot_z ~ -0.75, head_z ~ +0.85),
    # while the posed shoe/body mesh sits on the floor (z ~ 0..1.67)!
    # Compute exact rig->mesh Z shift by aligning evaluated ankle heights to shoe bottom!
    shoe_eval = equipped["shoes"].evaluated_get(depsgraph)
    shoe_me = shoe_eval.to_mesh()
    min_y = min(bl_to_vk(equipped["shoes"].matrix_world @ v.co)[1] for v in shoe_me.vertices)
    shoe_eval.to_mesh_clear()

    human_eval = human.evaluated_get(depsgraph)
    human_me = human_eval.to_mesh()
    max_y = max(bl_to_vk(human.matrix_world @ v.co)[1] for v in human_me.vertices)
    human_eval.to_mesh_clear()

    rig_min_y = min(pb_vk("foot_l")[1], pb_vk("foot_r")[1]) - 0.065  # sole ~6.5 cm below ankle
    rig_to_mesh_y = min_y - rig_min_y
    mpfb_hip_y = 0.5 * (pb_vk("thigh_l")[1] + pb_vk("thigh_r")[1]) + rig_to_mesh_y
    print(f"  mesh_y=[{min_y:.3f}, {max_y:.3f}] rig_min_y={rig_min_y:.3f} rig_to_mesh_y={rig_to_mesh_y:.3f} hip_y={mpfb_hip_y:.3f}")

    # Scale uniformly so posed hip-to-floor matches PHYSHUMAN's 0.895m!
    scale_u = 0.895 / max(0.5, mpfb_hip_y - min_y)
    if scale_u > 1.35 or scale_u < 0.70:
        raise RuntimeError(f"Unexpected scale_u={scale_u:.3f} (hip_y={mpfb_hip_y:.3f}, min_y={min_y:.3f}) — check pose!")
    pelv_vk_raw = pb_vk("pelvis")
    offset_xz = np.array([-pelv_vk_raw[0], 0.0, -pelv_vk_raw[2]], dtype=np.float32)

    def xform_vk(v_bl) -> np.ndarray:
        p = bl_to_vk(v_bl)
        return np.array([(p[0] + offset_xz[0]) * scale_u, (p[1] - min_y) * scale_u, (p[2] + offset_xz[2]) * scale_u], dtype=np.float32)

    # Export invBind from aligned 'game_engine' joint pivots (prevents ANY joint cracks!)
    mpfb_joint_names = [
        "pelvis", "spine_01", "spine_03", "neck_01",
        "upperarm_r", "lowerarm_r", "hand_r",
        "upperarm_l", "lowerarm_l", "hand_l",
        "thigh_r", "calf_r", "foot_r",
        "thigh_l", "calf_l", "foot_l",
    ]
    inv_bind = np.zeros((16, 16), dtype=np.float32)
    print(f"=== Scale factor = {scale_u:.4f}, min_y = {min_y:.4f} ===")
    for bi, jn in enumerate(mpfb_joint_names):
        raw_j = pb_vk(jn)
        jp = np.array([
            (raw_j[0] + offset_xz[0]) * scale_u,
            (raw_j[1] + rig_to_mesh_y - min_y) * scale_u,
            (raw_j[2] + offset_xz[2]) * scale_u,
        ], dtype=np.float32)
        bp = BIND_POS_VK[bi]
        print(f"  bone[{bi:2d}] {jn:12s}: mpfb=({jp[0]:+.3f},{jp[1]:+.3f},{jp[2]:+.3f})  bind=({bp[0]:+.3f},{bp[1]:+.3f},{bp[2]:+.3f})")
        m = np.eye(4, dtype=np.float32)
        m[3, 0:3] = -jp  # column-major translation!
        inv_bind[bi] = m.ravel()

    # === 4. Extract, decimate, map weights & pack vertices ===
    print("=== 4. Extracting & decimating posed meshes ===")
    # Part config: (obj, tile_key, decimate_ratio, rough, sss, is_suit)
    parts = [
        (human,               "skin",     0.45, 0.48,  0.55, False),
        (equipped["suit"],    "suit",     1.00, 0.72,  0.00, True),
        (equipped["shoes"],   "shoes",    0.75, 0.52,  0.00, False),
        (equipped["hair"],    "hair",     0.75, 0.74,  0.00, False),
        (equipped["eyes"],    "eyes",     1.00, 0.14,  0.00, False),
        (equipped["eyebrows"],"eyebrows", 1.00, 0.78,  0.00, False),
    ]

    verts_out = []  # each tuple: 17 floats/uints packed later
    indices_out = []

    for obj, tile_key, ratio, rough, sss_val, is_suit in parts:
        # Evaluate posed mesh (apply armature + hide mask cleanly)
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.transform(obj.matrix_world)

        # Temporarily spawn a copy to run clean decimation if ratio < 0.99
        tmp_obj = None
        use_me = me
        if ratio < 0.99:
            # Build a clean shape-key-free mesh from evaluated geometry BEFORE DECIMATE!
            # (In Blender 5.2, running DECIMATE on a mesh carrying MPFB2 shape keys explodes vertices to >1.8m!)
            tmp_me = bpy.data.meshes.new(f"tmp_me_{tile_key}")
            v_cos = np.empty(len(me.vertices) * 3, dtype=np.float32)
            me.vertices.foreach_get("co", v_cos)
            faces = [tuple(p.vertices) for p in me.polygons]
            tmp_me.from_pydata(v_cos.reshape(-1, 3).tolist(), [], faces)
            tmp_me.polygons.foreach_set("use_smooth", [True] * len(tmp_me.polygons))
            if me.uv_layers.active is not None:
                src_uv = me.uv_layers.active.data
                dst_uv_layer = tmp_me.uv_layers.new(name="UVMap")
                if len(dst_uv_layer.data) != len(src_uv):
                    raise RuntimeError(f"UV loop mismatch on {tile_key}: {len(dst_uv_layer.data)} vs {len(src_uv)}")
                uv_buf = np.empty(len(src_uv) * 2, dtype=np.float32)
                src_uv.foreach_get("uv", uv_buf)
                dst_uv_layer.data.foreach_set("uv", uv_buf)
            tmp_me.update()
            tmp_obj = bpy.data.objects.new(f"tmp_{tile_key}", tmp_me)
            # Transfer vertex groups for weight preservation!
            for vg in obj.vertex_groups:
                tmp_obj.vertex_groups.new(name=vg.name)
            for v in me.vertices:
                for g in v.groups:
                    tmp_obj.vertex_groups[g.group].add([v.index], g.weight, "REPLACE")
            bpy.context.collection.objects.link(tmp_obj)
            mod = tmp_obj.modifiers.new("Dec", "DECIMATE")
            mod.ratio = ratio
            mod.use_collapse_triangulate = True
            dg2 = bpy.context.evaluated_depsgraph_get()
            ev2 = tmp_obj.evaluated_get(dg2)
            use_me = ev2.to_mesh()
            vg_names = [vg.name for vg in tmp_obj.vertex_groups]
        else:
            vg_names = [vg.name for vg in obj.vertex_groups]

        # Ensure loop triangulation & smooth normals
        use_me.calc_loop_triangles()
        uv_layer = use_me.uv_layers.active.data if use_me.uv_layers.active else None
        u0, v0, u1, v1 = uv_rects[tile_key]

        # Map vertex-group index -> target 16 bone
        vg_to_bone = [map_vgroup_to_bone(nm) for nm in vg_names]

        # Precompute per-vertex top-4 bone weights
        v_joints = []
        v_weights = []
        for v in use_me.vertices:
            bw = {}
            for g in v.groups:
                tb = vg_to_bone[g.group] if g.group < len(vg_to_bone) else -1
                if tb >= 0 and g.weight > 1e-4:
                    bw[tb] = bw.get(tb, 0.0) + float(g.weight)
            if not bw:
                # Fallback nearest bone in Vulkan space
                pv = xform_vk(v.co)
                tb = int(np.argmin(np.linalg.norm(BIND_POS_VK - pv[None, :], axis=1)))
                bw[tb] = 1.0
            items = sorted(bw.items(), key=lambda x: -x[1])[:4]
            js = [it[0] for it in items] + [0] * (4 - len(items))
            ws = [it[1] for it in items] + [0.0] * (4 - len(items))
            wsum = sum(ws)
            ws = [w / wsum for w in ws] if wsum > 1e-6 else [1.0, 0.0, 0.0, 0.0]
            v_joints.append(js)
            v_weights.append(ws)

        # Deduplicate (vert_idx, q_u, q_v) so UV seams stay crisp without blowing up vertex count!
        vert_map = {}
        part_v = 0
        part_t = 0
        for tri in use_me.loop_triangles:
            tri_idx = []
            for li, vi in zip(tri.loops, tri.vertices):
                if uv_layer is not None:
                    bu, bv = uv_layer[li].uv
                    # Wrap into [0,1] then map into top-left atlas tile (flip V!)
                    bu = bu % 1.0 if bu != 1.0 else 1.0
                    bv = bv % 1.0 if bv != 1.0 else 1.0
                    tu = u0 + bu * (u1 - u0)
                    tv = v0 + (1.0 - bv) * (v1 - v0)
                else:
                    tu, tv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                key = (vi, int(round(tu * 4096)), int(round(tv * 4096)))
                idx = vert_map.get(key)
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
                        # Match exact desaturated shirt + sleeve UV region (Blender bv=0 is bottom!)
                        if (bv_s > 0.58 and bu_s < 0.72) or (bu_s >= 0.75) or (bu_s >= 0.70 and bv_s > 0.58):
                            v_sss = -1.0  # shader tints shirt region with per-agent archetype color!
                    idx = len(verts_out)
                    vert_map[key] = idx
                    verts_out.append((
                        float(pv[0]), float(pv[1]), float(pv[2]),
                        float(nv[0]), float(nv[1]), float(nv[2]),
                        1.0, 1.0, 1.0, float(rough),
                        int(v_joints[vi][0]), int(v_joints[vi][1]), int(v_joints[vi][2]), int(v_joints[vi][3]),
                        float(v_weights[vi][0]), float(v_weights[vi][1]), float(v_weights[vi][2]), float(v_weights[vi][3]),
                        float(v_sss),
                        float(tu), float(tv),
                    ))
                    part_v += 1
                tri_idx.append(idx)
            # Keep right-handed CCW winding (det Blender->Vulkan = +1 preserves orientation!)
            indices_out.extend(tri_idx)
            part_t += 1

        # Sanity check: reject any exploded triangle caused by shape keys / decimation / index corruption
        part_start_i = len(indices_out) - part_t * 3
        max_edge = 0.0
        for ti in range(part_start_i, len(indices_out), 3):
            a, b, c = indices_out[ti], indices_out[ti + 1], indices_out[ti + 2]
            pa = np.array(verts_out[a][:3], dtype=np.float32)
            pb = np.array(verts_out[b][:3], dtype=np.float32)
            pc = np.array(verts_out[c][:3], dtype=np.float32)
            me_len = float(max(np.linalg.norm(pa - pb), np.linalg.norm(pb - pc), np.linalg.norm(pc - pa)))
            if me_len > max_edge:
                max_edge = me_len
        print(f"  packed {tile_key:9s}: verts={part_v:5d} tris={part_t:5d} max_edge={max_edge:.4f}m")
        if max_edge > 0.16:
            raise RuntimeError(f"Part '{tile_key}' has exploded triangle edge {max_edge:.3f}m (>0.16m)!")
        if tmp_obj is not None:
            ev2.to_mesh_clear()
            bpy.data.objects.remove(tmp_obj, do_unlink=True)
            bpy.data.meshes.remove(tmp_me)
        ev.to_mesh_clear()

    # === 5. Write HPM1 mesh binary & HPT1 atlas binary ===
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

    atlas_path = OUT_MODELS / "human_atlas.bin"
    normal_path = OUT_MODELS / "human_normal.bin"
    orm_path = OUT_MODELS / "human_orm.bin"
    write_hpt1(atlas_path, atlas)
    write_hpt1(normal_path, normal_atlas)
    write_hpt1(orm_path, orm_atlas)

    print(f"DONE! verts={len(verts_out)} tris={len(indices_out)//3}")
    print(f"  {mesh_path}:   {mesh_path.stat().st_size:,} bytes")
    print(f"  {atlas_path}:  {atlas_path.stat().st_size:,} bytes")
    print(f"  {normal_path}: {normal_path.stat().st_size:,} bytes")
    print(f"  {orm_path}:    {orm_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
