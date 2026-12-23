"""Unified Specialist Trainer for Tracks 3, 4, 5 (impact / recovery / stop, 149D AMPW, GPU Warp).

Modes:
  --mode impact:   Warm-starts stumble_spine_r6. Fixes fh_arch=2.06s -> <0.8s & ws_tp=15.1d -> <12d
                   while keeping 24/24 360-deg survival & clean hard stops.
  --mode recovery: Warm-starts omnipush_r1 on FRESH + legacy GETTING_UP exit states (60% exits,
                   25% 360-deg kicks, 15% walk-stop). Fixes max|ch|=36.0d / end|ch|=9.9d & 24/32 kicks.
  --mode stop:     Warm-starts stop_policy (v140). Fixes 8/16 (50%) nudge survival -> 15-16/16
                   while keeping calm walk-to-stop (<=1.05m, <=0.05 m/s, <=10d chest pitch).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import time

import mujoco
import numpy as np
import torch
import warp as wp

from eval_amp import load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_stumble_spine_gpu import SpineStumbleEnv

SCRATCH_DIR = Path(r"C:\Users\hkaza\.gemini\antigravity\brain\0602217d-9f96-43e6-8920-0b1d4c25c45b\scratch")
if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))


class SpecialistEnv(SpineStumbleEnv):
    def __init__(self, mode: str, xml_path: Path, clips_bin: Path, getup_exits_npz: Path,
                 nworld: int, device: torch.device, kick_max: float = 1.55, exit_frac: float = 0.60) -> None:
        self.mode = mode
        self.exit_frac = float(exit_frac)
        super().__init__(xml_path, clips_bin, getup_exits_npz, nworld, device, kick_max=kick_max)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "env_kind"):
            return
        k = int(idx.numel())
        u = torch.rand(k, device=self.device)
        if self.mode == "recovery":
            kind = torch.where(u < self.exit_frac, 0, torch.where(u < self.exit_frac + 0.22, 1, 2)).to(torch.int32)
        elif self.mode == "stop":
            # 55% walk->stop, 45% gentle/moderate 360-deg nudges (0.30..1.05 m/s)
            kind = torch.where(u < 0.55, 2, 1).to(torch.int32)
        else:
            kind = torch.where(u < 0.25, 0, torch.where(u < 0.72, 1, 2)).to(torch.int32)
        self.env_kind[idx] = kind

        m0 = kind == 0
        if m0.any():
            i0 = idx[m0]; k0 = int(i0.numel())
            pick = torch.randint(0, self.n_ex, (k0,), device=self.device)
            self.qpos[i0] = self.ex_qpos[pick]
            self.qvel[i0] = self.ex_qvel[pick]
            self.qpos[i0, 7:40] += torch.randn((k0, 33), device=self.device) * 0.04
            self.qvel[i0, 0:2] += torch.randn((k0, 2), device=self.device) * 0.14
            ch, sh = extract_heading_batch(self.qpos[i0, 3:7])
            self.target_yaw[i0] = torch.atan2(sh, ch)
            self.target_speed[i0] = 0.0
            self.push_timer[i0] = torch.randint(100, 240, (k0,), dtype=torch.int32, device=self.device)

        m1 = kind == 1
        if m1.any():
            i1 = idx[m1]; k1 = int(i1.numel())
            yaw0 = torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi
            lean = (-0.18 + 0.32 * torch.rand(k1, device=self.device)) if self.mode == "stop" else (-0.28 + 0.44 * torch.rand(k1, device=self.device))
            cy, sy = torch.cos(0.5 * yaw0), torch.sin(0.5 * yaw0)
            cp, sp = torch.cos(0.5 * lean), torch.sin(0.5 * lean)
            self.qpos[i1, 0] = 0.0; self.qpos[i1, 1] = 0.0; self.qpos[i1, 2] = 0.92
            self.qpos[i1, 3] = cy * cp; self.qpos[i1, 4] = -sy * sp
            self.qpos[i1, 5] = cy * sp; self.qpos[i1, 6] = sy * cp
            self.qpos[i1, 7:40] = 0.0
            self.qvel[i1] = 0.0
            uk = torch.rand(k1, device=self.device)
            rel = torch.where(
                uk < 0.55,
                math.pi + (torch.rand(k1, device=self.device) * 2.4 - 1.2),
                torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi,
            )
            kmax = 1.05 if self.mode == "stop" else self.kick_max
            kmin = 0.25 if self.mode == "stop" else 0.35
            mag = (kmin + (kmax - kmin) * torch.rand(k1, device=self.device)) * (torch.rand(k1, device=self.device) < 0.90).float()
            ang = yaw0 + rel
            self.qvel[i1, 0] = mag * torch.cos(ang)
            self.qvel[i1, 1] = mag * torch.sin(ang)
            self.target_yaw[i1] = yaw0
            self.target_speed[i1] = 0.0
            self.push_timer[i1] = torch.randint(60, 150, (k1,), dtype=torch.int32, device=self.device)

        m2 = kind == 2
        if m2.any():
            i2 = idx[m2]; k2 = int(i2.numel())
            yaw0 = torch.rand(k2, device=self.device) * (2.0 * math.pi) - math.pi
            self.qpos[i2, 0] = 0.0; self.qpos[i2, 1] = 0.0; self.qpos[i2, 2] = 0.92
            self.qpos[i2, 3] = torch.cos(0.5 * yaw0); self.qpos[i2, 4] = 0.0
            self.qpos[i2, 5] = 0.0; self.qpos[i2, 6] = torch.sin(0.5 * yaw0)
            self.qpos[i2, 7:40] = 0.0
            self.qpos[i2, 7 + 19] = -0.18; self.qpos[i2, 7 + 26] = 0.18; self.qpos[i2, 7 + 22] = 0.15
            self.qvel[i2] = 0.0
            w_spd = (0.55 + 1.30 * torch.rand(k2, device=self.device)) if self.mode == "stop" else (0.65 + 1.15 * torch.rand(k2, device=self.device))
            self.qvel[i2, 0] = torch.cos(yaw0) * w_spd
            self.qvel[i2, 1] = torch.sin(yaw0) * w_spd
            self.target_yaw[i2] = yaw0
            self.target_speed[i2] = 0.0
            self.push_timer[i2] = torch.randint(90, 190, (k2,), dtype=torch.int32, device=self.device)

        self.prev_act[idx] = 0.0
        self.filt_act[idx] = 0.0
        self.ctrl[idx] = 0.0
        self.xfrc[idx] = 0.0
        self.push_active[idx] = 0
        wp.capture_launch(self.fwd_graph)


def chest_pitch_deg(d: mujoco.MjData, chest_bid: int) -> float:
    xm = d.xmat[chest_bid].reshape(3, 3)
    hl = math.hypot(xm[0, 0], xm[1, 0])
    ch = xm[0, 0] / hl if hl > 1e-6 else 1.0
    sh = xm[1, 0] / hl if hl > 1e-6 else 0.0
    return math.degrees(math.asin(max(-1.0, min(1.0, xm[0, 2] * ch + xm[1, 2] * sh))))


def eval_impact(pol_bin: Path) -> dict:
    import benchmark_app_v162 as B
    m = B.M
    cand = B.BinPolicy(str(pol_bin))
    walk_pol = B.BinPolicy(r"d:\human_physics\android_demo\app\src\main\assets\policies\amp_policy.bin")
    chest_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest"))

    surv = 0
    for mag in (0.75, 1.15, 1.45):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.918; d.qpos[3]=1.0
            d.qvel[0] = mag*math.cos(r); d.qvel[1] = mag*math.sin(r); mujoco.mj_forward(m, d)
            pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32); fell = False
            for _ in range(180):
                mt = B.get_metrics(d)
                if mt["upZ"] < 0.48 or mt["pz"] < 0.48: fell = True; break
                pa[:] = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.0))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
            if not fell: surv += 1

    def run_case(mode, mag=0.90, secs=6.0):
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.918; d.qpos[3]=1.0; mujoco.mj_forward(m, d)
        pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
        if mode == "walk_stop":
            for _ in range(100):
                pa[:] = walk_pol.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.90))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
        elif mode == "rear_hit":
            d.qvel[0] = mag
        elif mode == "front_hit":
            d.qvel[0] = -mag
        x0 = float(d.qpos[0]); hspds = []; stop_t = secs; max_tp = -99.0; min_tp = 99.0; arch = 0.0
        for s in range(int(secs/0.02)):
            mt = B.get_metrics(d); tp = chest_pitch_deg(d, chest_bid)
            max_tp = max(max_tp, tp); min_tp = min(min_tp, tp)
            if tp < -8.0: arch += 0.02
            if s >= 50: hspds.append(mt["hSpd"])
            if stop_t == secs and s > 15 and mt["hSpd"] < 0.25 and abs(mt["eFwd_raw"]) <= 0.08 and mt["fLat"] <= 0.32 and mt["fFwd"] <= 0.22:
                stop_t = (s+1)*0.02
            pa[:] = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.0))
            for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
        return dict(dist=round(float(d.qpos[0])-x0, 2), end_h=round(float(np.mean(hspds[-50:])), 2), stop_t=round(stop_t, 2),
                    max_tp=round(max_tp, 1), min_tp=round(min_tp, 1), end_tp=round(abs(chest_pitch_deg(d, chest_bid)), 1), arch=round(arch, 2))

    ws = run_case("walk_stop"); rh = run_case("rear_hit"); fh = run_case("front_hit")
    return dict(surv=surv, ws_dist=ws["dist"], ws_end_h=ws["end_h"], ws_stop=ws["stop_t"], ws_tp=ws["max_tp"],
                rh_dist=rh["dist"], rh_end_h=rh["end_h"], rh_stop=rh["stop_t"],
                fh_min_tp=fh["min_tp"], fh_end_tp=fh["end_tp"], fh_arch=fh["arch"], fh_end_h=fh["end_h"], fh_stop=fh["stop_t"])


def eval_recovery(pol_bin: Path, exits_npz: Path) -> dict:
    import benchmark_app_v162 as B
    m = B.M
    cand = B.BinPolicy(str(pol_bin))
    chest_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest"))
    ex = np.load(str(exits_npz))
    qps, qvs = ex["qpos"], ex["qvel"]
    idxs = np.linspace(0, len(qps) - 1, min(24, len(qps)), dtype=int)
    ex_surv = 0; max_chs = []; end_chs = []; settles = []
    for i in idxs:
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
        d.qpos[:] = qps[i]; d.qvel[:] = qvs[i]; mujoco.mj_forward(m, d)
        pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
        fell = False; mch = 0.0; st_t = 4.0
        mt0 = B.get_metrics(d); yaw = mt0["yaw"]
        for s in range(200):
            mt = B.get_metrics(d)
            if mt["upZ"] < 0.48 or mt["pz"] < 0.48: fell = True; break
            cp = abs(chest_pitch_deg(d, chest_bid)); mch = max(mch, cp)
            if st_t == 4.0 and s > 10 and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and abs(mt["eFwd_raw"]) <= 0.08 and mt["fLat"] <= 0.32 and mt["fFwd"] <= 0.22:
                st_t = (s+1)*0.02
            pa[:] = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, yaw, 0.0))
            for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
        if not fell:
            ex_surv += 1; max_chs.append(mch); end_chs.append(abs(chest_pitch_deg(d, chest_bid))); settles.append(st_t)

    kick_surv = 0
    for mag in (0.75, 1.05, 1.40, 1.75):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.918; d.qpos[3]=1.0
            d.qvel[0] = mag*math.cos(r); d.qvel[1] = mag*math.sin(r); mujoco.mj_forward(m, d)
            pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32); fell = False
            for _ in range(180):
                mt = B.get_metrics(d)
                if mt["upZ"] < 0.48 or mt["pz"] < 0.48: fell = True; break
                pa[:] = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.0))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
            if not fell: kick_surv += 1

    return dict(
        ex_surv=ex_surv, ex_n=len(idxs),
        max_ch=round(float(np.mean(max_chs)) if max_chs else 90.0, 1),
        end_ch=round(float(np.mean(end_chs)) if end_chs else 90.0, 1),
        settle_med=round(float(np.median(settles)) if settles else 4.0, 2),
        kick_surv=kick_surv,
    )


def eval_stop_clean(pol_bin: Path) -> dict:
    import benchmark_app_v162 as B
    m = B.M
    cand = B.BinPolicy(str(pol_bin))
    walk_pol = B.BinPolicy(r"d:\human_physics\android_demo\app\src\main\assets\policies\amp_policy.bin")
    chest_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest"))

    d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.918; d.qpos[3]=1.0; mujoco.mj_forward(m, d)
    pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
    for _ in range(100):
        pa[:] = walk_pol.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.90))
        for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
    x0 = float(d.qpos[0]); hspds = []; stop_t = 5.0; max_tp = -99.0; fell_ws = False
    for s in range(250):
        mt = B.get_metrics(d); max_tp = max(max_tp, chest_pitch_deg(d, chest_bid))
        if mt["upZ"] < 0.48 or mt["pz"] < 0.48: fell_ws = True; break
        if s >= 50: hspds.append(mt["hSpd"])
        if stop_t == 5.0 and s > 15 and mt["hSpd"] < 0.25 and abs(mt["eFwd_raw"]) <= 0.08 and mt["fLat"] <= 0.32 and mt["fFwd"] <= 0.22:
            stop_t = (s+1)*0.02
        pa[:] = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.0))
        for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
    ws_dist = round(float(d.qpos[0]) - x0, 2)
    ws_end_h = round(float(np.mean(hspds[-50:])) if hspds else 9.9, 2)

    nudge_surv = 0
    for mag in (0.40, 0.70):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d2 = mujoco.MjData(m); mujoco.mj_resetData(m, d2); d2.qpos[2]=0.918; d2.qpos[3]=1.0
            d2.qvel[0] = mag*math.cos(r); d2.qvel[1] = mag*math.sin(r); mujoco.mj_forward(m, d2)
            pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32); fell = False
            for _ in range(180):
                mt = B.get_metrics(d2)
                if mt["upZ"] < 0.48 or mt["pz"] < 0.48: fell = True; break
                pa[:] = cand.forward(B.build_amp_obs(m, d2, B.SITE_IDS, pa, 0.0, 0.0))
                for _ in range(4): fa += 0.125*(pa-fa); d2.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d2)
            if not fell: nudge_surv += 1

    return dict(nudge_surv=nudge_surv, ws_fell=fell_ws, ws_dist=ws_dist, ws_end_h=ws_end_h,
                ws_stop=round(stop_t, 2), ws_tp=round(max_tp, 1))


def score_mode(mode: str, ev: dict) -> tuple:
    if mode == "impact":
        stops = int(ev["ws_end_h"] < 0.16 and ev["rh_end_h"] < 0.16 and ev["fh_end_h"] < 0.16)
        fast_exit = int(ev["ws_stop"] < 1.8 and ev["rh_stop"] < 1.6)
        upright = int(ev["fh_min_tp"] > -20.0 and ev["fh_end_tp"] < 10.0 and ev["ws_tp"] < 14.5)
        return (int(ev["surv"] >= 24), stops, fast_exit, upright, -ev["fh_arch"], -ev["ws_tp"], -ev["ws_stop"])
    elif mode == "recovery":
        settle_ok = int(ev["settle_med"] < 1.8)
        return (int(ev["ex_surv"] >= ev["ex_n"]), int(ev["kick_surv"] >= 28), settle_ok, ev["kick_surv"], -ev["max_ch"], -ev["end_ch"], -ev["settle_med"])
    else:
        calm = int((not ev["ws_fell"]) and ev["ws_end_h"] <= 0.06 and ev["ws_dist"] <= 1.15 and ev["ws_tp"] <= 12.5)
        return (int(ev["nudge_surv"] >= 14), calm, ev["nudge_surv"], -ev["ws_tp"], -ev["ws_end_h"], -ev["ws_dist"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["impact", "recovery", "stop"], required=True)
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--getup-exits", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=65_000_000)
    ap.add_argument("--lr", type=float, default=2.6e-5)
    ap.add_argument("--spine-w", type=float, default=0.32)
    ap.add_argument("--stop-w", type=float, default=0.34)
    ap.add_argument("--amp-w", type=float, default=0.05)
    ap.add_argument("--sym-w", type=float, default=0.28)
    ap.add_argument("--arch-pen", type=float, default=0.45)
    ap.add_argument("--fwd-pen", type=float, default=0.0)
    ap.add_argument("--gather-w", type=float, default=0.0)
    ap.add_argument("--exit-frac", type=float, default=0.60)
    ap.add_argument("--max-minutes", type=float, default=70.0)
    ap.add_argument("--eval-every", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda")
    xml_path = Path(r"d:\human_physics\phc_motion_sim\models\phc_humanoid.xml")
    clips_bin = Path(r"d:\human_physics\phc_motion_sim\data\phc_clips.bin")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = SpecialistEnv(args.mode, xml_path, clips_bin, args.getup_exits, args.nworld, device, kick_max=1.55, exit_frac=args.exit_frac)
    model = AmpActorCritic().to(device)
    disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device=device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    obs_p, obs_s = build_obs_mirror_maps(device)
    act_p, act_s = build_act_mirror_maps(device)

    pol = load_ampw(args.init_bin)
    orig_mean = pol["obs_mean"].astype(np.float32).copy()
    orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device))
        model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device))
        model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device))
        model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.55)
        obs_norm.mean.copy_(torch.from_numpy(orig_mean).to(device))
        inv = torch.from_numpy(orig_inv).to(device).clamp(min=1e-4)
        obs_norm.var.copy_((1.0 / inv).pow(2))
        obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        sd = model.state_dict()
        w0 = sd["actor_fc0.weight"].detach().cpu().numpy().astype(np.float32)
        b0 = sd["actor_fc0.bias"].detach().cpu().numpy().astype(np.float32)
        w1 = sd["actor_fc1.weight"].detach().cpu().numpy().astype(np.float32)
        b1 = sd["actor_fc1.bias"].detach().cpu().numpy().astype(np.float32)
        w2 = sd["actor_out.weight"].detach().cpu().numpy().astype(np.float32)
        b2 = sd["actor_out.bias"].detach().cpu().numpy().astype(np.float32)
        header = struct.pack("<4sIIII", b"AMPW", OBS_DIM, w0.shape[0], w1.shape[0], ACT_DIM)
        with path.open("wb") as f:
            f.write(header)
            for arr in (orig_mean, orig_inv, w0, b0, w1, b1, w2, b2):
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    def do_eval(p: Path) -> dict:
        if args.mode == "impact":
            return eval_impact(p)
        elif args.mode == "recovery":
            return eval_recovery(p, args.getup_exits)
        return eval_stop_clean(p)

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_critic = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_actor = torch.optim.Adam(actor_params, lr=args.lr)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=1.0e-4)

    base_ev = do_eval(args.init_bin)
    best_ev = base_ev; best_score = score_mode(args.mode, base_ev)
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASELINE [{args.mode}] ({args.init_bin.name}): {base_ev} ===", flush=True)

    T = 24; N = args.nworld
    total_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup_iters = 1 if args.smoke else 25
    eval_every = 2 if args.smoke else args.eval_every
    env.reset_mask(torch.ones(N, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0
    evals_since_best = 0

    for it in range(1, total_iters + 1):
        if time.perf_counter() >= deadline:
            print(f"  [TIME-CAP] Reached {args.max_minutes:.1f} min at it={it}/{total_iters}", flush=True)
            break
        obs_buf = torch.zeros((T, N, OBS_DIM), device=device)
        act_buf = torch.zeros((T, N, ACT_DIM), device=device)
        logp_buf = torch.zeros((T, N), device=device)
        val_buf = torch.zeros((T, N), device=device)
        rew_buf = torch.zeros((T, N), device=device)
        done_buf = torch.zeros((T, N), device=device)
        pol_trans_list = []; last_stats = {}

        for t in range(T):
            obs_raw, _ = env.get_obs_and_amp()
            obs_n = obs_norm.normalize(obs_raw)
            with torch.no_grad():
                mean = model.actor_mean(obs_n)
                std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample(); logp = dist.log_prob(act).sum(dim=-1)
                val = model.critic(obs_n).squeeze(-1)

            cur_amp, r_base, done, stats = env.step_spine(act, spine_w=args.spine_w)
            vxy = torch.hypot(env.qvel[:, 0], env.qvel[:, 1])
            ab_y = env.qpos[:, env.ab_y_qa]; ch_y = env.qpos[:, env.ch_y_qa]
            # Extra anti-limbo-arch + anti-forward-hunch + explicit FSM foot-gather reward!
            arch_pen = args.arch_pen * torch.clamp(-(ab_y + ch_y) - 0.14, min=0.0).pow(2)
            fwd_pen = args.fwd_pen * torch.clamp((ab_y + ch_y) - 0.13, min=0.0).pow(2)
            r_gather = torch.zeros_like(vxy)
            if args.gather_w > 0.0:
                ch_, sh_ = extract_heading_batch(env.qpos[:, 3:7])
                rf_ = env.site_xpos[:, env.rf_sid, :]; lf_ = env.site_xpos[:, env.lf_sid, :]
                dfx_ = rf_[:, 0] - lf_[:, 0]; dfy_ = rf_[:, 1] - lf_[:, 1]
                fl_ = (-dfx_ * sh_ + dfy_ * ch_).abs(); ff_ = (dfx_ * ch_ + dfy_ * sh_).abs()
                cdx_ = env.qpos[:, 0] - 0.5 * (rf_[:, 0] + lf_[:, 0])
                cdy_ = env.qpos[:, 1] - 0.5 * (rf_[:, 1] + lf_[:, 1])
                ef_ = cdx_ * ch_ + cdy_ * sh_; el_ = -cdx_ * sh_ + cdy_ * ch_
                r_gather = args.gather_w * (
                    torch.exp(-25.0 * (fl_ - 0.24).clamp(min=0.0).pow(2))
                    * torch.exp(-30.0 * (ff_ - 0.12).clamp(min=0.0).pow(2))
                    * torch.exp(-50.0 * (ef_.pow(2) + el_.pow(2)))
                )
            r_stop_boost = args.stop_w * torch.exp(-9.0 * vxy.pow(2)) - 0.18 * vxy.clamp(max=2.5)
            r_task = r_base + r_stop_boost + r_gather - arch_pen - fwd_pen

            pol_tr = torch.cat([prev_amp, cur_amp], dim=-1)
            pol_trans_list.append(pol_tr)
            with torch.no_grad():
                d_score = disc(pol_tr).squeeze(-1)
                r_amp = torch.clamp(1.0 - 0.25 * (d_score - 1.0).pow(2), min=0.0)
            rew = (1.0 - args.amp_w) * r_task + args.amp_w * r_amp
            last_stats = stats
            obs_buf[t] = obs_n; act_buf[t] = act; logp_buf[t] = logp
            val_buf[t] = val; rew_buf[t] = rew; done_buf[t] = done.float()
            prev_amp = cur_amp.detach()
            if done.any():
                env.reset_mask(done)
                _, reset_amp = env.get_obs_and_amp()
                prev_amp[done] = reset_amp[done]

        pol_batch = torch.cat(pol_trans_list, dim=0)
        bs_d = min(2048, pol_batch.shape[0])
        idx_d = torch.randint(0, pol_batch.shape[0], (bs_d,), device=device)
        idx_r = torch.randint(0, real_trans.shape[0], (bs_d,), device=device)
        r_b = real_trans[idx_r].clone().requires_grad_(True)
        p_b = pol_batch[idx_d].detach()
        d_real = disc(r_b); d_fake = disc(p_b)
        grad_r = torch.autograd.grad(d_real.sum(), r_b, create_graph=True)[0]
        d_loss = 0.5 * ((d_real - 1.0).pow(2).mean() + (d_fake + 1.0).pow(2).mean()) + 5.0 * grad_r.pow(2).sum(dim=-1).mean()
        opt_disc.zero_grad(set_to_none=True); d_loss.backward(); opt_disc.step()

        with torch.no_grad():
            obs_last, _ = env.get_obs_and_amp()
            next_val = model.critic(obs_norm.normalize(obs_last)).squeeze(-1)
            adv_buf = torch.zeros_like(rew_buf); last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                mask = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.99 * next_val * mask - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * mask * last_gae
                adv_buf[t] = last_gae; next_val = val_buf[t]
            ret_buf = adv_buf + val_buf

        obs_f = obs_buf.reshape(-1, OBS_DIM); act_f = act_buf.reshape(-1, ACT_DIM)
        logp_f = logp_buf.reshape(-1); adv_f = adv_buf.reshape(-1)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-6); ret_f = ret_buf.reshape(-1)
        idx_all = torch.randperm(obs_f.shape[0], device=device)
        for _ in range(4):
            for start in range(0, obs_f.shape[0], 4096):
                mb = idx_all[start : start + 4096]; ob = obs_f[mb]
                vf_loss = 0.5 * (model.critic(ob).squeeze(-1) - ret_f[mb]).pow(2).mean()
                if it <= warmup_iters:
                    opt_critic.zero_grad(set_to_none=True); vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_critic.step()
                else:
                    mu = model.actor_mean(ob)
                    mu_m = model.actor_mean(ob[:, obs_p] * obs_s)[:, act_p] * act_s
                    sym_loss = (mu - mu_m).pow(2).mean()
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                    dist = torch.distributions.Normal(mu, std)
                    new_lp = dist.log_prob(act_f[mb]).sum(dim=-1)
                    ratio = torch.exp((new_lp - logp_f[mb]).clamp(-10.0, 10.0))
                    pg_loss = torch.maximum(-adv_f[mb] * ratio, -adv_f[mb] * ratio.clamp(0.85, 1.15)).mean()
                    loss = pg_loss + vf_loss + args.sym_w * sym_loss
                    opt_critic.zero_grad(set_to_none=True); opt_actor.zero_grad(set_to_none=True)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step(); opt_actor.step()

        if it % 40 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            print(f"  [{args.mode.upper()}] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) spine={last_stats['spine_deg']:4.1f}d set={last_stats['settled']*100:4.1f}% fall={last_stats['fall']*100:.2f}% v={last_stats['vxy']:.2f} {sps/1e3:.1f}k/s", flush=True)

        if (args.smoke and it == total_iters) or (it > warmup_iters and (it % eval_every == 0 or it == total_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = do_eval(cand)
            sc = score_mode(args.mode, ev)
            mark = ""
            if sc > best_score:
                best_score = sc; best_ev = ev; evals_since_best = 0
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mark = "  <-- NEW BEST!!"
            else:
                evals_since_best += 1
            print(f"  >> EVAL [{args.mode}] it={it:4d}: {ev}{mark}", flush=True)
            if not args.smoke and evals_since_best >= 10:
                print(f"  [EARLY-STOP] No improvement for {evals_since_best} evals.", flush=True)
                break

    print(f"=== DONE [{args.mode}] | BEST: {best_ev} -> {args.out_dir / 'amp_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
