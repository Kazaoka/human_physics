"""GPU-Native Unified Settle + 360-deg Recovery + Quiet-Stand Trainer (MuJoCo Warp 4.1).

Warm-starts directly from omnipush_r1 (recovery_policy.bin) and targets the EXACT
3 measured failure distributions from the 62-trial PHYSHUMAN v1.6.2 benchmark:
  1. 35% real GETTING_UP exit states (data/getup_exit_states.npz, wide split fL=0.67-0.79m)
  2. 40% standing + backward/lateral leans (6-18 deg) & 360-deg velocity pushes (0.3-1.4 m/s)
  3. 25% walking -> calm stop (0.9-1.8 m/s -> cmdSpd=0.0) & walking 360-deg pushes

Explicitly rewards COM centered safely ahead of heel midpoint (eF_raw target +0.020 m),
narrow shoulder-width feet (fLat <= 0.28 m, fFwd <= 0.12 m), upright posture, and calm hSpd -> 0.
Evaluates the candidate directly on the 62-trial app benchmark (Suites A/B/C/D) every 100 iters.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import sys
import time

import mujoco
import numpy as np
import torch
import warp as wp

from eval_amp import ACT_SCALE, KEYPOINT_SITES, _quat_to_mat, build_obs, infer_ampw, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps

# Add scratch dir so we can score candidates on the EXACT 62-trial app benchmark!
SCRATCH_DIR = Path(r"C:\Users\hkaza\.gemini\antigravity\brain\0602217d-9f96-43e6-8920-0b1d4c25c45b\scratch")
if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))


class UnifiedSettleEnv(GpuAmpEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, getup_exits_npz: Path, nworld: int, device: torch.device) -> None:
        super().__init__(xml_path, clips_bin, nworld, device)
        ex = np.load(str(getup_exits_npz))
        self.ex_qpos = torch.from_numpy(ex["qpos"]).to(device)
        self.ex_qvel = torch.from_numpy(ex["qvel"]).to(device)
        self.n_ex = int(self.ex_qpos.shape[0])

        self.env_kind = torch.zeros(self.N, dtype=torch.int32, device=device)  # 0=getup_exit, 1=stand_push, 2=walk_stop
        self.push_timer = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.push_active = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.push_vec = torch.zeros((self.N, 2), dtype=torch.float32, device=device)

        # Find pelvis body and foot site IDs in the MuJoCo model
        _m_ref = mujoco.MjModel.from_xml_path(str(xml_path))
        self.pelvis_bid = mujoco.mj_name2id(_m_ref, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.rf_sid = mujoco.mj_name2id(_m_ref, mujoco.mjtObj.mjOBJ_SITE, "r_foot_site")
        self.lf_sid = mujoco.mj_name2id(_m_ref, mujoco.mjtObj.mjOBJ_SITE, "l_foot_site")

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "env_kind"):
            return
        k = int(idx.numel())
        u = torch.rand(k, device=self.device)
        kind = torch.where(u < 0.35, 0, torch.where(u < 0.75, 1, 2)).to(torch.int32)
        self.env_kind[idx] = kind

        # 0) Real GETTING_UP exit states (wide split stance!)
        m0 = kind == 0
        if m0.any():
            i0 = idx[m0]
            k0 = int(i0.numel())
            pick = torch.randint(0, self.n_ex, (k0,), device=self.device)
            self.qpos[i0] = self.ex_qpos[pick]
            self.qvel[i0] = self.ex_qvel[pick]
            # Small random jitter for generalization
            self.qpos[i0, 7:40] += torch.randn((k0, 33), device=self.device) * 0.04
            self.qvel[i0, 0:2] += torch.randn((k0, 2), device=self.device) * 0.12
            ch, sh = extract_heading_batch(self.qpos[i0, 3:7])
            self.target_yaw[i0] = torch.atan2(sh, ch)
            self.target_speed[i0] = 0.0
            self.push_timer[i0] = torch.randint(90, 220, (k0,), dtype=torch.int32, device=self.device)

        # 1) Standing + backward/lateral lean or velocity nudge
        m1 = kind == 1
        if m1.any():
            i1 = idx[m1]
            k1 = int(i1.numel())
            yaw0 = torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi
            # Lean pitch (-0.30..+0.20 rad, biased backward!)
            lean = -0.32 + 0.50 * torch.rand(k1, device=self.device)
            cy, sy = torch.cos(0.5 * yaw0), torch.sin(0.5 * yaw0)
            cp, sp = torch.cos(0.5 * lean), torch.sin(0.5 * lean)
            self.qpos[i1, 0] = 0.0; self.qpos[i1, 1] = 0.0; self.qpos[i1, 2] = 0.92
            # q = q_yaw(z) * q_pitch(y)
            self.qpos[i1, 3] = cy * cp
            self.qpos[i1, 4] = -sy * sp
            self.qpos[i1, 5] = cy * sp
            self.qpos[i1, 6] = sy * cp
            self.qpos[i1, 7:40] = 0.0
            self.qvel[i1] = 0.0
            # Immediate velocity kick in 60% of standing resets (oversample backward!)
            uk = torch.rand(k1, device=self.device)
            rel = torch.where(
                uk < 0.55,
                math.pi + (torch.rand(k1, device=self.device) * 2.0 - 1.0),
                torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi,
            )
            mag = (0.30 + 1.05 * torch.rand(k1, device=self.device)) * (torch.rand(k1, device=self.device) < 0.70).float()
            ang = yaw0 + rel
            self.qvel[i1, 0] = mag * torch.cos(ang)
            self.qvel[i1, 1] = mag * torch.sin(ang)
            self.target_yaw[i1] = yaw0
            self.target_speed[i1] = 0.0
            self.push_timer[i1] = torch.randint(35, 110, (k1,), dtype=torch.int32, device=self.device)

        # 2) Walking -> calm stop (cmdSpd = 0.0)
        m2 = kind == 2
        if m2.any():
            i2 = idx[m2]
            k2 = int(i2.numel())
            yaw0 = torch.rand(k2, device=self.device) * (2.0 * math.pi) - math.pi
            self.qpos[i2, 0] = 0.0; self.qpos[i2, 1] = 0.0; self.qpos[i2, 2] = 0.92
            self.qpos[i2, 3] = torch.cos(0.5 * yaw0)
            self.qpos[i2, 4] = 0.0; self.qpos[i2, 5] = 0.0
            self.qpos[i2, 6] = torch.sin(0.5 * yaw0)
            self.qpos[i2, 7:40] = 0.0
            self.qpos[i2, 7 + 19] = -0.18
            self.qpos[i2, 7 + 26] =  0.18
            self.qpos[i2, 7 + 22] =  0.15
            self.qvel[i2] = 0.0
            w_spd = 0.65 + 1.25 * torch.rand(k2, device=self.device)
            self.qvel[i2, 0] = torch.cos(yaw0) * w_spd
            self.qvel[i2, 1] = torch.sin(yaw0) * w_spd
            self.target_yaw[i2] = yaw0
            self.target_speed[i2] = 0.0
            self.push_timer[i2] = torch.randint(70, 150, (k2,), dtype=torch.int32, device=self.device)

        self.prev_act[idx] = 0.0
        self.filt_act[idx] = 0.0
        self.ctrl[idx] = 0.0
        self.xfrc[idx] = 0.0
        self.push_active[idx] = 0
        wp.capture_launch(self.fwd_graph)

    @torch.no_grad()
    def _trigger_push(self, idx: torch.Tensor) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device)
        rel_ang = torch.where(
            u < 0.55,
            math.pi + (torch.rand(k, device=self.device) * 2.1 - 1.05),
            torch.rand(k, device=self.device) * (2.0 * math.pi) - math.pi,
        )
        ang = cyaw + rel_ang
        force = 140.0 + 260.0 * torch.rand(k, device=self.device)
        self.push_vec[idx, 0] = force * torch.cos(ang)
        self.push_vec[idx, 1] = force * torch.sin(ang)
        self.push_active[idx] = torch.randint(5, 8, (k,), dtype=torch.int32, device=self.device)
        self.push_timer[idx] = torch.randint(90, 180, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def step_settle(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(actions, -1.0, 1.0)
        self.prev_act = act.clone()

        self.push_timer -= 1
        trig = (self.push_timer <= 0) & (self.push_active <= 0)
        if trig.any():
            self._trigger_push(torch.nonzero(trig, as_tuple=False).squeeze(-1))

        active_m = self.push_active > 0
        self.xfrc.zero_()
        if active_m.any():
            self.xfrc[active_m, 1, 0] = self.push_vec[active_m, 0]
            self.xfrc[active_m, 1, 1] = self.push_vec[active_m, 1]
            self.push_active[active_m] -= 1

        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.add_(0.125 * (act - self.filt_act))
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)

        ppos = self.qpos[:, 0:3]
        pquat = self.qpos[:, 3:7]
        R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]
        pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat)
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])

        # Exact heading-frame COM-to-foot-midpoint error + stance width
        rf = self.site_xpos[:, self.rf_sid, :]
        lf = self.site_xpos[:, self.lf_sid, :]
        mid_x = 0.5 * (rf[:, 0] + lf[:, 0])
        mid_y = 0.5 * (rf[:, 1] + lf[:, 1])
        com_dx = ppos[:, 0] - mid_x
        com_dy = ppos[:, 1] - mid_y
        e_fwd_raw = com_dx * ch + com_dy * sh
        e_lat = -com_dx * sh + com_dy * ch
        dfx = rf[:, 0] - lf[:, 0]
        dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs()
        f_fwd = ( dfx * ch + dfy * sh).abs()

        # Target COM slightly forward of heel-ball midpoint (+0.020 m) to maximize heel margin!
        r_upright = torch.exp(-6.0 * (1.0 - up_z).clamp(min=0.0))
        r_height = torch.exp(-16.0 * (pz - 0.90).clamp(max=0.0).pow(2))
        r_com = torch.exp(-40.0 * (e_fwd_raw - 0.020).pow(2)) * torch.exp(-40.0 * e_lat.pow(2))
        r_narrow = torch.exp(-12.0 * (f_lat - 0.24).clamp(min=0.0).pow(2)) * torch.exp(-16.0 * (f_fwd - 0.08).clamp(min=0.0).pow(2))
        r_stop = 0.5 * torch.exp(-2.0 * vxy.pow(2)) + 0.5 * torch.exp(-10.0 * vxy.pow(2))
        eff = (self.act_force.abs() / self.max_force.unsqueeze(0)).mean(dim=-1)
        r_eff = torch.exp(-2.2 * eff)
        r_calm = torch.exp(-0.003 * self.qacc[:, 6:39].pow(2).mean(dim=-1))

        r_task = (
            0.28 * r_upright +
            0.14 * r_height +
            0.18 * r_com +
            0.14 * r_narrow +
            0.16 * r_stop +
            0.05 * r_eff +
            0.05 * r_calm
        )

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        r_task = r_task - 2.5 * fell.float()
        done = fell | (self.ep_steps >= 260)

        _, amp_feat = self.get_obs_and_amp()
        stats = {
            "fall": float(fell.float().mean().item()),
            "getup_fall": float(fell[self.env_kind == 0].float().mean().item()) if (self.env_kind == 0).any() else 0.0,
            "stand_fall": float(fell[self.env_kind == 1].float().mean().item()) if (self.env_kind == 1).any() else 0.0,
            "walk_fall":  float(fell[self.env_kind == 2].float().mean().item()) if (self.env_kind == 2).any() else 0.0,
            "eF": float(e_fwd_raw.mean().item()),
            "fL": float(f_lat.mean().item()),
            "fF": float(f_fwd.mean().item()),
            "rew": float(r_task.mean().item()),
        }
        return amp_feat, r_task, done, stats


def eval_app_62(pol_bin: Path) -> dict:
    """Evaluate candidate policy directly as REC_POL in the EXACT 62-trial app benchmark!"""
    import benchmark_app_v162 as B
    import ablation_v163 as AB
    old_rec = B.REC_POL
    B.REC_POL = B.BinPolicy(str(pol_bin))
    cfg = dict(always_rec_from_idle=True, keep_hard_until_idle=True, ef_bias=0.025)
    try:
        poses = {
            "supine":      lambda d: (d.qpos.__setitem__(2, 0.16), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -math.pi/2))),
            "prone":       lambda d: (d.qpos.__setitem__(2, 0.16), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  math.pi/2))),
            "left_side":   lambda d: (d.qpos.__setitem__(2, 0.18), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([1,0,0],  math.pi/2))),
            "right_side":  lambda d: (d.qpos.__setitem__(2, 0.18), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([1,0,0], -math.pi/2))),
            "seated_back": lambda d: (d.qpos.__setitem__(2, 0.22), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -0.9)), d.qpos.__setitem__(7+19, -1.2), d.qpos.__setitem__(7+26, -1.2)),
            "kneel_fwd":   lambda d: (d.qpos.__setitem__(2, 0.50), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  0.4)), d.qpos.__setitem__(7+22, 1.5), d.qpos.__setitem__(7+29, 1.5)),
        }
        a_ok = 0; a_rf = 0; a_settle = []
        for pname, pfn in poses.items():
            for yaw in [0.0, math.pi/2, math.pi, -math.pi/2]:
                def ip(d, fn=pfn, y=yaw):
                    fn(d); d.qpos[3:7] = B.quat_mul(B.quat_from_axis_angle([0,0,1], y), d.qpos[3:7])
                rf, pp, st, gd, fds = AB.run_trial_cfg(ip, cfg, secs=14.0, init_behavior="FALLEN", init_in_getup=True)
                a_rf += rf
                if rf == 0 and st is not None: a_ok += 1
                if st is not None and gd is not None: a_settle.append(st - gd)

        b_cases = [
            lambda d: None,
            lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -0.10)),
            lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -0.21)),
            lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  0.10)),
            lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  0.21)),
            lambda d: d.qvel.__setitem__(0, -0.30),
            lambda d: d.qvel.__setitem__(0, -0.50),
            lambda d: d.qvel.__setitem__(0,  0.50),
            lambda d: d.qvel.__setitem__(1,  0.40),
            lambda d: d.qvel.__setitem__(1,  0.60),
        ]
        b_ok = sum(1 for fn in b_cases if AB.run_trial_cfg(fn, cfg, secs=10.0, init_behavior="IDLE")[0] == 0)

        c_cases = [
            ((25,0), 0.90, 3.0, 1.0), ((25,0), 0.90, 6.0, 1.0), ((25,0), 1.30, 3.0, 1.0), ((25,0), 1.80, 3.0, 1.0),
            ((3,3), 0.90, 99.0, 1.0), ((3,-3), 0.90, 99.0, 1.0), ((0,3), 0.90, 99.0, 1.0), ((0,-3), 0.90, 99.0, 1.0),
            ((-2,2), 0.90, 99.0, 1.0), ((-2,-2), 0.90, 99.0, 1.0), ((-3,0.3), 0.90, 99.0, 1.0), ((25,0), 0.90, 3.0, 0.05),
        ]
        c_ok = 0; c_pp = 0
        for wg, spd, st_at, fric in c_cases:
            rf, pp, st, gd, fds = AB.run_trial_cfg(lambda d: None, cfg, secs=12.0, friction=fric, stop_at=st_at, walk_goal=wg, walk_spd=spd, init_behavior="WANDER")
            c_pp += pp
            if rf == 0 and st is not None: c_ok += 1

        d_ok = 0; d_rf = 0
        for mag in [0.75, 1.15]:
            for deg in [0, 45, 90, 135, 180, 225, 270, 315]:
                rad = math.radians(deg)
                rf, pp, st, gd, fds = AB.run_trial_cfg(lambda d: None, cfg, secs=10.0, kick_t=0.5, kick_v=(mag*math.cos(rad), mag*math.sin(rad)), init_behavior="IDLE")
                d_rf += rf
                if rf == 0 and st is not None: d_ok += 1

        total = a_ok + b_ok + c_ok + d_ok
        med_s = float(np.median(a_settle)) if a_settle else 99.0
        return dict(total=total, a_ok=a_ok, a_rf=a_rf, med_s=med_s, b_ok=b_ok, c_ok=c_ok, c_pp=c_pp, d_ok=d_ok, d_rf=d_rf)
    finally:
        B.REC_POL = old_rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-bin", type=Path, default=Path(r"d:\human_physics\android_demo\app\src\main\assets\policies\recovery_policy.bin"))
    parser.add_argument("--getup-exits", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\checkpoints\unified_settle_r1"))
    parser.add_argument("--nworld", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--total-steps", type=int, default=28_000_000)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--amp-w", type=float, default=0.18)
    parser.add_argument("--sym-w", type=float, default=0.15)
    args = parser.parse_args()

    device = torch.device("cuda")
    xml_path = Path(r"d:\human_physics\phc_motion_sim\models\phc_humanoid.xml")
    clips_bin = Path(r"d:\human_physics\phc_motion_sim\data\phc_clips.bin")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = UnifiedSettleEnv(xml_path, clips_bin, args.getup_exits, args.nworld, device)
    model = AmpActorCritic().to(device)
    disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device=device)

    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    obs_p, obs_s = build_obs_mirror_maps(device)
    act_p, act_s = build_act_mirror_maps(device)

    pol = load_ampw(args.init_bin)
    orig_obs_mean = pol["obs_mean"].copy()
    orig_obs_inv_std = pol["obs_inv_std"].copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device))
        model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device))
        model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device))
        model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.60)
        obs_norm.mean.copy_(torch.from_numpy(orig_obs_mean).to(device))
        inv = torch.from_numpy(orig_obs_inv_std).to(device).clamp(min=1e-4)
        obs_norm.var.copy_((1.0 / inv).pow(2))
        obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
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
            for arr in (orig_obs_mean, orig_obs_inv_std, w0, b0, w1, b1, w2, b2):
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_critic = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_actor = torch.optim.Adam(actor_params, lr=args.lr)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=1.2e-4)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()

    base_ev = eval_app_62(args.init_bin)
    best_score = (base_ev["total"], -base_ev["a_rf"], -base_ev["d_rf"], -base_ev["med_s"])
    export_exact(args.out_dir / "amp_policy_best.bin")
    print(f"=== BASELINE 62-APP: TOTAL={base_ev['total']}/62 [A={base_ev['a_ok']}/24(rf={base_ev['a_rf']},med={base_ev['med_s']:.2f}s) B={base_ev['b_ok']}/10 C={base_ev['c_ok']}/12(pp={base_ev['c_pp']}) D={base_ev['d_ok']}/16(rf={base_ev['d_rf']})] ===", flush=True)

    T = args.rollout_steps; N = args.nworld
    total_iters = max(1, args.total_steps // (T * N))
    warmup_iters = 30
    t0 = time.perf_counter()

    for it in range(1, total_iters + 1):
        obs_buf = torch.zeros((T, N, OBS_DIM), device=device)
        act_buf = torch.zeros((T, N, ACT_DIM), device=device)
        logp_buf = torch.zeros((T, N), device=device)
        val_buf = torch.zeros((T, N), device=device)
        rew_buf = torch.zeros((T, N), device=device)
        done_buf = torch.zeros((T, N), device=device)
        pol_trans_list = []
        last_stats = {}

        for t in range(T):
            obs_raw, _ = env.get_obs_and_amp()
            obs_n = obs_norm.normalize(obs_raw)
            with torch.no_grad():
                mean = model.actor_mean(obs_n)
                std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = model.critic(obs_n).squeeze(-1)
            cur_amp, r_task, done, stats = env.step_settle(act)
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
        idx_d = torch.randint(0, pol_batch.shape[0], (2048,), device=device)
        idx_r = torch.randint(0, real_trans.shape[0], (2048,), device=device)
        r_b = real_trans[idx_r].clone().requires_grad_(True)
        p_b = pol_batch[idx_d].detach()
        d_real = disc(r_b); d_fake = disc(p_b)
        grad_r = torch.autograd.grad(d_real.sum(), r_b, create_graph=True)[0]
        d_loss = 0.5 * ((d_real - 1.0).pow(2).mean() + (d_fake + 1.0).pow(2).mean()) + 5.0 * grad_r.pow(2).sum(dim=-1).mean()
        opt_disc.zero_grad(set_to_none=True); d_loss.backward(); opt_disc.step()

        with torch.no_grad():
            obs_last, _ = env.get_obs_and_amp()
            next_val = model.critic(obs_norm.normalize(obs_last)).squeeze(-1)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                mask = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.99 * next_val * mask - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * mask * last_gae
                adv_buf[t] = last_gae
                next_val = val_buf[t]
            ret_buf = adv_buf + val_buf

        obs_f = obs_buf.reshape(-1, OBS_DIM); act_f = act_buf.reshape(-1, ACT_DIM)
        logp_f = logp_buf.reshape(-1); adv_f = adv_buf.reshape(-1)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-6)
        ret_f = ret_buf.reshape(-1)

        bs = 4096
        idx_all = torch.randperm(obs_f.shape[0], device=device)
        for _ in range(4):
            for start in range(0, obs_f.shape[0], bs):
                mb = idx_all[start : start + bs]
                ob = obs_f[mb]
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
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step(); opt_actor.step()

        if it % 20 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            ph = "WARM" if it <= warmup_iters else "SETT"
            print(
                f"  [{ph}] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) "
                f"rew={last_stats['rew']:.3f} fall={last_stats['fall']*100:.2f}% "
                f"(g={last_stats['getup_fall']*100:.1f}%,s={last_stats['stand_fall']*100:.1f}%,w={last_stats['walk_fall']*100:.1f}%) "
                f"eF={last_stats['eF']:+.3f} fL={last_stats['fL']:.2f} fF={last_stats['fF']:.2f} {sps/1e3:.1f}k/s",
                flush=True,
            )

        if it > warmup_iters and (it % 100 == 0 or it == total_iters):
            cand = args.out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = eval_app_62(cand)
            score = (ev["total"], -ev["a_rf"], -ev["d_rf"], -ev["med_s"])
            mark = ""
            if score > best_score:
                best_score = score
                export_exact(args.out_dir / "amp_policy_best.bin")
                mark = "  <-- NEW BEST!!"
            print(
                f"  >> EVAL it={it}: TOTAL={ev['total']}/62 (best={best_score[0]}/62) "
                f"[A={ev['a_ok']}/24(rf={ev['a_rf']},med={ev['med_s']:.2f}s) B={ev['b_ok']}/10 C={ev['c_ok']}/12(pp={ev['c_pp']}) D={ev['d_ok']}/16(rf={ev['d_rf']})]{mark}",
                flush=True,
            )

    print(f"=== DONE | best={best_score[0]}/62 -> {args.out_dir / 'amp_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
