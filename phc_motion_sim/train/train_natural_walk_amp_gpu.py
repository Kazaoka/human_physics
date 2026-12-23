"""First-Principles Natural Human Walking Trainer (CMU LSGAN-AMP + Inverted-Pendulum Stride Law).

Redesigns slow/normal human walking from core biomechanical mechanisms instead of patching symptoms:
  1. Real CMU Walking AMP Discriminator (clips 6, 7, 8: 07_01, 07_02, 08_01 + mirror twins)
     Restores authentic whole-body human gait: arm-trunk counter-rotation, heel-toe rocker,
     pelvis obliquity, and smooth energy-conserving rhythm.
  2. Grieve / Inman Stride-Length & Cadence Law (measured at every real foot strike):
       L_target(v) = 0.36 + 0.27 * v   (0.55m @ 0.7 m/s, 0.60m @ 0.9 m/s, 0.71m @ 1.3 m/s)
       T_target(v) = L_target(v) / v   (0.55-0.78 s/step -> kills frantic 4.8/s pattering!)
  3. Inverted-Pendulum Heel Strike:
       Rewards extended knee (<15 deg) at initial contact so the foot reaches well ahead of COM.
  4. Exact L/R Sagittal Mirror-Equivariance Loss inside PPO (zero zombie limping!).

Head stabilization and energy efficiency emerge NATURALLY from the whole-body walking mechanism.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from eval_amp import ACT_SCALE, KEYPOINT_SITES, _quat_to_mat, build_obs, infer_ampw, load_ampw
from train_amp import (
    ACT_DIM,
    AMP_DIM,
    OBS_DIM,
    AmpActorCritic,
    AmpDiscriminator,
    RunningNorm,
    build_real_amp_transitions,
)
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps


class NaturalWalkAmpEnv(GpuAmpEnv):
    """CMU-AMP + Inverted-Pendulum Stride-Length/Cadence walking environment."""

    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device) -> None:
        super().__init__(xml_path, clips_bin, nworld, device)
        # Override RSI pool to pure CMU walking clips (6, 7, 8)
        self.ref_qpos, self.ref_qvel = self._load_rsi_pool(clips_bin, 6, 8, device)
        # Foot-strike tracking buffers for Grieve stride-length & cadence reward
        self.prev_r_down = torch.zeros(self.N, dtype=torch.bool, device=device)
        self.prev_l_down = torch.zeros(self.N, dtype=torch.bool, device=device)
        self.last_strike_pos = torch.zeros((self.N, 2), dtype=torch.float32, device=device)
        self.last_strike_time = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.has_strike = torch.zeros(self.N, dtype=torch.bool, device=device)
        self.sim_time = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.last_step_len = torch.full((self.N,), 0.60, dtype=torch.float32, device=device)
        self.last_step_dur = torch.full((self.N,), 0.60, dtype=torch.float32, device=device)
        self.last_hs_knee = torch.zeros(self.N, dtype=torch.float32, device=device)

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        # True natural human walking speed band (0.70 - 1.45 m/s) + gentle turns
        spd = 0.70 + 0.75 * torch.rand(k, device=self.device)
        yaw_off = torch.where(
            torch.rand(k, device=self.device) < 0.75,
            torch.rand(k, device=self.device) * 0.6 - 0.3,
            torch.rand(k, device=self.device) * 2.2 - 1.1,
        )
        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + yaw_off
        self.steps_to_retarget[idx] = torch.randint(120, 240, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "prev_r_down"):
            return
        self.prev_r_down[idx] = False
        self.prev_l_down[idx] = False
        self.has_strike[idx] = False
        self.sim_time[idx] = 0.0
        self.last_strike_time[idx] = 0.0
        self.last_step_len[idx] = 0.60
        self.last_step_dur[idx] = 0.60
        self.last_hs_knee[idx] = 0.15

    @torch.no_grad()
    def step_natural(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(actions, -1.0, 1.0)
        self.prev_act = act.clone()
        self.sim_time += 0.02

        for _ in range(PHYSICS_SUBSTEPS):
            # In-place updates keep CUDA-graph-mapped Warp d.ctrl buffer synchronized!
            self.filt_act.add_(0.125 * (act - self.filt_act))
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)

        ppos = self.qpos[:, 0:3]
        pquat = self.qpos[:, 3:7]
        R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]
        pz = ppos[:, 2]

        ch, sh = extract_heading_batch(pquat)
        cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(self.target_yaw - cur_yaw), torch.cos(self.target_yaw - cur_yaw))

        vfwd = self.qvel[:, 0] * ch + self.qvel[:, 1] * sh
        vlat = -self.qvel[:, 0] * sh + self.qvel[:, 1] * ch
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])

        sp = self.site_xpos[:, self.site_ids, :]
        rf = sp[:, 7, :]
        lf = sp[:, 9, :]
        r_down = rf[:, 2] < 0.030
        l_down = lf[:, 2] < 0.030
        r_strike = r_down & (~self.prev_r_down)
        l_strike = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down
        self.prev_l_down = l_down

        # Measure real Grieve step length, step duration, and heel-strike knee angle at each contact!
        r_knee = self.qpos[:, 7 + 22]
        l_knee = self.qpos[:, 7 + 29]
        strike_mask = r_strike | l_strike
        step_bonus = torch.zeros(self.N, device=self.device)
        if strike_mask.any():
            foot_xy = torch.where(r_strike.unsqueeze(-1), rf[:, 0:2], lf[:, 0:2])
            kn_at_hs = torch.where(r_strike, r_knee, l_knee)
            valid = strike_mask & self.has_strike
            if valid.any():
                s_len = torch.hypot(
                    foot_xy[valid, 0] - self.last_strike_pos[valid, 0],
                    foot_xy[valid, 1] - self.last_strike_pos[valid, 1],
                )
                s_dur = (self.sim_time[valid] - self.last_strike_time[valid]).clamp(min=0.05, max=2.0)
                self.last_step_len[valid] = s_len
                self.last_step_dur[valid] = s_dur
                self.last_hs_knee[valid] = kn_at_hs[valid]

                # Grieve / Inman target step length & cadence law!
                v_v = self.target_speed[valid]
                l_tgt = 0.36 + 0.27 * v_v          # 0.55m @ 0.7, 0.60m @ 0.9, 0.71m @ 1.3
                t_tgt = l_tgt / v_v.clamp(min=0.5) # 0.78s @ 0.7, 0.67s @ 0.9, 0.55s @ 1.3
                r_slen = torch.exp(-16.0 * (s_len - l_tgt).pow(2))
                r_sdur = torch.exp(-10.0 * (s_dur - t_tgt).pow(2))
                # Inverted-pendulum extended-knee heel strike (<12 deg / 0.21 rad)
                r_hs = torch.exp(-14.0 * (kn_at_hs[valid] - 0.10).clamp(min=0.0).pow(2))
                step_bonus[valid] = 0.45 * r_slen + 0.35 * r_sdur + 0.20 * r_hs

            self.last_strike_pos[strike_mask] = foot_xy[strike_mask]
            self.last_strike_time[strike_mask] = self.sim_time[strike_mask]
            self.has_strike[strike_mask] = True

        # Continuous Grieve stride reward (smooth dense gradient between strikes!)
        l_tgt_all = 0.36 + 0.27 * self.target_speed
        t_tgt_all = l_tgt_all / self.target_speed.clamp(min=0.5)
        r_stride_cont = (
            0.55 * torch.exp(-10.0 * (self.last_step_len - l_tgt_all).pow(2))
            + 0.30 * torch.exp(-6.0 * (self.last_step_dur - t_tgt_all).pow(2))
            + 0.15 * torch.exp(-10.0 * (self.last_hs_knee - 0.12).clamp(min=0.0).pow(2))
        )

        # Speed & heading tracking
        spd_err = (vxy - self.target_speed).abs()
        r_spd = 0.5 * torch.exp(-0.9 * spd_err.pow(2)) + 0.5 * torch.exp(-4.5 * spd_err.pow(2))
        r_dir = 0.5 * torch.exp(-0.9 * dyaw.pow(2)) + 0.5 * torch.exp(-3.5 * dyaw.pow(2))
        r_upright = torch.exp(-5.0 * (1.0 - up_z).clamp(min=0.0))

        # Modest effort & head calm (emergent polish, NOT fighting the gait!)
        eff = (self.act_force.abs() / self.max_force.unsqueeze(0)).mean(dim=-1)
        r_eff = torch.exp(-2.2 * eff)
        neck_y = self.qpos[:, 7 + 7]
        neck_x = self.qpos[:, 7 + 8]
        r_head_calm = torch.exp(-6.0 * (neck_y.pow(2) + neck_x.pow(2)))

        # Task reward (combined with CMU-AMP Discriminator style reward in main loop!)
        r_task = (
            0.30 * r_spd
            + 0.14 * r_dir
            + 0.28 * r_stride_cont
            + 0.10 * r_upright
            + 0.10 * r_eff
            + 0.08 * r_head_calm
            + 0.85 * step_bonus
        )

        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any():
            self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.50) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 450)

        _, amp_feat = self.get_obs_and_amp()
        stats = {
            "step_len": float(self.last_step_len.mean().item()),
            "step_dur": float(self.last_step_dur.mean().item()),
            "hs_kn_deg": float(np.degrees(self.last_hs_knee.mean().item())),
            "spd_err": float(spd_err.mean().item()),
            "fall": float(fell.float().mean().item()),
        }
        return amp_feat, r_task, done, stats


def eval_gait_suite(xml_path: Path, pol_bin: Path) -> dict:
    """Strict whole-gait benchmark matching real human biomechanics (0.7, 0.9, 1.1, 1.3 m/s)."""
    pol = load_ampw(pol_bin)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    head_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "head")
    mass = float(np.sum(m.body_mass[1:]))

    falls = 0
    sl_errs, cad_errs, hs_kns, h_tilts, cots, spd_errs = [], [], [], [], [], []
    detail = {}
    for spd in [0.7, 0.9, 1.1, 1.3]:
        l_tgt = 0.36 + 0.27 * spd
        c_tgt = spd / l_tgt
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.93
        d.qvel[0] = min(0.85, spd)
        d.qpos[7 + 19] = -0.08
        d.qpos[7 + 26] = 0.08
        d.qpos[7 + 22] = 0.10
        mujoco.mj_forward(m, d)
        prev_act = np.zeros(ACT_DIM)
        filt_act = np.zeros(ACT_DIM)
        prev_r_d = prev_l_d = False
        strikes, sls, hsks, hts, cs, vs = [], [], [], [], [], []
        fell = False
        for st in range(600):
            t = st * 0.02
            obs = build_obs(d, sids, prev_act, 1.0, 1.0, 1.0, 0.0, spd)
            act = np.clip(infer_ampw(pol, obs), -1.0, 1.0)
            prev_act = act
            for _ in range(4):
                filt_act += 0.125 * (act - filt_act)
                d.ctrl[:] = filt_act * ACT_SCALE
                mujoco.mj_step(m, d)
            rm = _quat_to_mat(d.qpos[3:7])
            if d.qpos[2] < 0.45 or rm[2, 2] < 0.45:
                fell = True
                break
            if st < 100:
                continue
            v = float(np.hypot(d.qvel[0], d.qvel[1]))
            vs.append(v)
            hmat = d.xmat[head_bid].reshape(3, 3)
            hts.append(float(np.degrees(np.arccos(np.clip(hmat[2, 2], -1.0, 1.0)))))
            pwr = float(np.sum(np.abs(d.actuator_force * d.qvel[6:39])))
            cs.append(pwr / max(mass * 9.81 * max(v, 0.2), 1.0))
            rf, lf = d.site_xpos[sids[7]].copy(), d.site_xpos[sids[9]].copy()
            r_d, l_d = rf[2] < 0.028, lf[2] < 0.028
            if r_d and not prev_r_d:
                if strikes:
                    sls.append(float(np.hypot(rf[0] - strikes[-1][0], rf[1] - strikes[-1][1])))
                strikes.append(rf.copy())
                hsks.append(float(np.degrees(d.qpos[7 + 22])))
            if l_d and not prev_l_d:
                if strikes:
                    sls.append(float(np.hypot(lf[0] - strikes[-1][0], lf[1] - strikes[-1][1])))
                strikes.append(lf.copy())
                hsks.append(float(np.degrees(d.qpos[7 + 29])))
            prev_r_d, prev_l_d = r_d, l_d
        if fell:
            falls += 1
        mv = float(np.mean(vs)) if vs else 0.0
        msl = float(np.mean(sls)) if sls else 0.0
        cad = len(strikes) / 10.0 if strikes else 0.0
        mhsk = float(np.mean(hsks)) if hsks else 60.0
        mht = float(np.mean(hts)) if hts else 30.0
        mc = float(np.mean(cs)) if cs else 9.9
        detail[f"{spd:.1f}"] = (fell, mv, msl, l_tgt, cad, c_tgt, mhsk, mht, mc)
        sl_errs.append(abs(msl - l_tgt))
        cad_errs.append(abs(cad - c_tgt))
        hs_kns.append(mhsk)
        h_tilts.append(mht)
        cots.append(mc)
        spd_errs.append(abs(mv - spd))

    score = (
        6.0 * float(np.mean(sl_errs))     # step length matching real human Grieve law!
        + 1.0 * float(np.mean(cad_errs))  # cadence matching real human rhythm!
        + 0.03 * float(np.mean(hs_kns))   # extended-knee heel strike!
        + 0.025 * float(np.mean(h_tilts)) # emergent level head!
        + 0.40 * float(np.mean(cots))     # emergent energy efficiency!
        + 1.5 * float(np.mean(spd_errs))
        + 6.0 * falls
    )
    return dict(
        score=score,
        falls=falls,
        sl_err=float(np.mean(sl_errs)),
        cad_err=float(np.mean(cad_errs)),
        hs_kn=float(np.mean(hs_kns)),
        head_tilt=float(np.mean(h_tilts)),
        cot=float(np.mean(cots)),
        spd_err=float(np.mean(spd_errs)),
        detail=detail,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--total-steps", type=int, default=50_000_000)
    ap.add_argument("--rollout-steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--amp-w", type=float, default=0.38)
    ap.add_argument("--sym-w", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=909)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"
    clips_bin = root / "data" / "phc_clips.bin"

    obs_p, obs_s = build_obs_mirror_maps(device)
    act_p, act_s = build_act_mirror_maps(device)

    # Real CMU human walking transitions (clips 6, 7, 8 ONLY: 07_01, 07_02, 08_01)
    real_trans_np = build_real_amp_transitions(clips_bin, 6, 8, clean=True)
    real_trans = torch.from_numpy(real_trans_np).to(device)
    print(f"Loaded {real_trans.shape[0]} REAL CMU walking AMP transitions (dim={real_trans.shape[1]})", flush=True)

    env = NaturalWalkAmpEnv(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device)
    disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin)
    orig_obs_mean = pol["obs_mean"].astype(np.float32).copy()
    orig_obs_inv_std = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device))
        model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device))
        model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device))
        model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.6)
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
    opt_disc = torch.optim.Adam(disc.parameters(), lr=1.5e-4)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()

    base_ev = eval_gait_suite(xml_path, args.init_bin)
    best_score = base_ev["score"]
    export_exact(args.out_dir / "amp_policy_best.bin")
    print(
        f"=== BASELINE (v1.3.7 r84_eq) score={best_score:.4f} falls={base_ev['falls']} "
        f"sl_err={base_ev['sl_err']:.3f}m cad_err={base_ev['cad_err']:.2f}/s "
        f"HS_kn={base_ev['hs_kn']:.1f}deg hTilt={base_ev['head_tilt']:.1f}deg COT={base_ev['cot']:.2f} ===",
        flush=True,
    )
    for k, (fell, mv, msl, lt, cad, ct, mhsk, mht, mc) in base_ev["detail"].items():
        print(f"    spd={k}: v={mv:.2f} step={msl:.3f}m(tgt {lt:.2f}) cad={cad:.2f}/s(tgt {ct:.2f}) HS_kn={mhsk:.1f} hT={mht:.1f} COT={mc:.2f}", flush=True)

    T = args.rollout_steps
    N = args.nworld
    total_iters = max(1, args.total_steps // (T * N))
    warmup_iters = 40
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

            cur_amp, r_task, done, stats = env.step_natural(act)
            pol_tr = torch.cat([prev_amp, cur_amp], dim=-1)
            pol_trans_list.append(pol_tr)
            with torch.no_grad():
                d_score = disc(pol_tr).squeeze(-1)
                r_amp = torch.clamp(1.0 - 0.25 * (d_score - 1.0).pow(2), min=0.0)
            rew = (1.0 - args.amp_w) * r_task + args.amp_w * r_amp

            last_stats = stats
            obs_buf[t] = obs_n
            act_buf[t] = act
            logp_buf[t] = logp
            val_buf[t] = val
            rew_buf[t] = rew
            done_buf[t] = done.float()
            prev_amp = cur_amp.detach()
            if done.any():
                env.reset_mask(done)
                _, reset_amp = env.get_obs_and_amp()
                prev_amp[done] = reset_amp[done]

        # Train LSGAN AMP Discriminator on real CMU walk clips vs policy transitions
        pol_batch = torch.cat(pol_trans_list, dim=0)
        idx_d = torch.randint(0, pol_batch.shape[0], (2048,), device=device)
        idx_r = torch.randint(0, real_trans.shape[0], (2048,), device=device)
        r_b = real_trans[idx_r].clone().requires_grad_(True)
        p_b = pol_batch[idx_d].detach()
        d_real = disc(r_b)
        d_fake = disc(p_b)
        loss_real = (d_real - 1.0).pow(2).mean()
        loss_fake = (d_fake + 1.0).pow(2).mean()
        grad_r = torch.autograd.grad(d_real.sum(), r_b, create_graph=True)[0]
        loss_gp = 5.0 * grad_r.pow(2).sum(dim=-1).mean()
        d_loss = 0.5 * (loss_real + loss_fake) + loss_gp
        opt_disc.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_disc.step()

        # GAE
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

        obs_f = obs_buf.reshape(-1, OBS_DIM)
        act_f = act_buf.reshape(-1, ACT_DIM)
        logp_f = logp_buf.reshape(-1)
        adv_f = adv_buf.reshape(-1)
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
                    opt_critic.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
                    opt_critic.step()
                else:
                    mu = model.actor_mean(ob)
                    mu_m = model.actor_mean(ob[:, obs_p] * obs_s)[:, act_p] * act_s
                    sym_loss = (mu - mu_m).pow(2).mean()
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                    dist = torch.distributions.Normal(mu, std)
                    new_lp = dist.log_prob(act_f[mb]).sum(dim=-1)
                    ratio = torch.exp((new_lp - logp_f[mb]).clamp(-10.0, 10.0))
                    pg1 = -adv_f[mb] * ratio
                    pg2 = -adv_f[mb] * ratio.clamp(0.85, 1.15)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    loss = pg_loss + vf_loss + args.sym_w * sym_loss
                    opt_critic.zero_grad(set_to_none=True)
                    opt_actor.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step()
                    opt_actor.step()

        if it % 20 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            ph = "WARM" if it <= warmup_iters else "AMP "
            print(
                f"  [{ph}] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) "
                f"step={last_stats['step_len']:.3f}m dur={last_stats['step_dur']:.2f}s "
                f"HS_kn={last_stats['hs_kn_deg']:.1f} err={last_stats['spd_err']:.2f} "
                f"fall={last_stats['fall']*100:.2f}% {sps/1e3:.1f}k/s",
                flush=True,
            )

        if it > warmup_iters and (it % 140 == 0 or it == total_iters):
            cand = args.out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = eval_gait_suite(xml_path, cand)
            mark = ""
            if ev["falls"] == 0 and ev["score"] < best_score:
                best_score = ev["score"]
                export_exact(args.out_dir / "amp_policy_best.bin")
                mark = "  <-- NEW BEST!!"
            print(
                f"  >> EVAL it={it}: score={ev['score']:.4f} (best={best_score:.4f}) "
                f"falls={ev['falls']} sl_err={ev['sl_err']:.3f}m cad_err={ev['cad_err']:.2f}/s "
                f"HS_kn={ev['hs_kn']:.1f}deg hTilt={ev['head_tilt']:.1f}deg COT={ev['cot']:.2f}{mark}",
                flush=True,
            )
            for k, (fell, mv, msl, lt, cad, ct, mhsk, mht, mc) in ev["detail"].items():
                print(f"       spd={k}: fell={fell} v={mv:.2f} step={msl:.3f}m({lt:.2f}) cad={cad:.2f}/s({ct:.2f}) HS={mhsk:.1f} hT={mht:.1f} COT={mc:.2f}", flush=True)

    export_exact(args.out_dir / "amp_policy.bin")
    print(f"=== DONE | best_score={best_score:.4f} -> {args.out_dir / 'amp_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
