"""Pure-FP32 BC-Warmstarted Single-Step Wide->Narrow RL Fine-Tuner (narrow_v3, 149D AMPW, GPU Warp).

Starts directly inside the verified textbook 1-step weight-shift -> lift -> plant -> 50/50 basin
from narrow_bc.bin, warms up the critic for 25 iters, then refines with low-std FP32 PPO:
  - ZERO floor-drag reward: closing progress ONLY rewarded while swing foot is airborne (~sw_d)!
  - ZERO premature wide-freeze penalty during Phase 1 weight shift!
  - Strong stance-foot anchor (slip < 4cm), swing lift clearance (~8-10cm), 1-step budget,
    50/50 bilateral XCoM settle, upright trunk, relaxed hanging arms, and exact L/R mirror symmetry!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
import warp as wp

from eval_amp import load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, RunningNorm
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_narrow_1step_gpu import NarrowOneStepEnv, eval_narrow_1step


class NarrowOneStepV3Env(NarrowOneStepEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, bank_npz: Path, nworld: int,
                 device: torch.device, h_scale: float = 1.0, w_scale: float = 1.0) -> None:
        self.prev_span_err = torch.zeros(nworld, dtype=torch.float32, device=device)
        super().__init__(xml_path, clips_bin, bank_npz, nworld, device, h_scale=h_scale, w_scale=w_scale)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "bk_qpos") or not hasattr(self, "env_kind"):
            return
        rf = self.site_xpos[idx, self.rf_sid, :]; lf = self.site_xpos[idx, self.lf_sid, :]
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        dfx = rf[:, 0] - lf[:, 0]; dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs() * self.inv_h
        f_fwd = (dfx * ch + dfy * sh).abs() * self.inv_h
        tgt_w = 0.23 * self.lat_scale * self.inv_h
        self.prev_span_err[idx] = torch.hypot((f_lat - tgt_w).clamp(min=0.0), f_fwd)

    @torch.no_grad()
    def step_narrow(self, actions: torch.Tensor):
        act = torch.clamp(actions, -1.0, 1.0)
        act_rate_sq = (act - self.prev_act).pow(2).mean(dim=-1)
        self.prev_act = act.clone()
        self.xfrc.zero_()
        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.add_(0.125 * (act - self.filt_act))
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)

        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]; R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]; pz = ppos[:, 2] * self.inv_h
        ch, sh = extract_heading_batch(pquat)
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1]) * self.inv_h
        v_fwd = (self.qvel[:, 0] * ch + self.qvel[:, 1] * sh) * self.inv_h
        v_lat = (-self.qvel[:, 0] * sh + self.qvel[:, 1] * ch) * self.inv_h
        aspd = torch.hypot(self.qvel[:, 3], self.qvel[:, 4])
        p_tilt = R[:, 0, 2] * ch + R[:, 1, 2] * sh
        r_tilt = -R[:, 0, 2] * sh + R[:, 1, 2] * ch

        rf = self.site_xpos[:, self.rf_sid, :]; lf = self.site_xpos[:, self.lf_sid, :]
        rf_vxy = torch.hypot(rf[:, 0] - self.prev_rf_xy[:, 0], rf[:, 1] - self.prev_rf_xy[:, 1]) * (50.0 * self.inv_h)
        lf_vxy = torch.hypot(lf[:, 0] - self.prev_lf_xy[:, 0], lf[:, 1] - self.prev_lf_xy[:, 1]) * (50.0 * self.inv_h)
        self.prev_rf_xy.copy_(rf[:, 0:2]); self.prev_lf_xy.copy_(lf[:, 0:2])

        l_st = self.stance_side > 0
        st_p = torch.where(l_st.unsqueeze(-1), lf, rf)
        sw_p = torch.where(l_st.unsqueeze(-1), rf, lf)
        st_vxy = torch.where(l_st, lf_vxy, rf_vxy)
        sw_vxy = torch.where(l_st, rf_vxy, lf_vxy)
        st_z = st_p[:, 2] * self.inv_h
        sw_z = sw_p[:, 2] * self.inv_h

        st_d = st_z < 0.030; sw_d = sw_z < 0.030
        new_st_td = st_d & (~self.prev_st_d)
        new_sw_td = sw_d & (~self.prev_sw_d)
        self.prev_st_d = st_d; self.prev_sw_d = sw_d
        self.n_st_steps += new_st_td.float()
        self.n_sw_steps += new_sw_td.float()
        self.sw_lifted_peak = torch.maximum(self.sw_lifted_peak, sw_z)

        d_st_slip = torch.hypot(st_p[:, 0] - self.st_init_xy[:, 0], st_p[:, 1] - self.st_init_xy[:, 1]) * self.inv_h
        dfx = rf[:, 0] - lf[:, 0]; dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs() * self.inv_h
        f_fwd = (dfx * ch + dfy * sh).abs() * self.inv_h
        cdx = ppos[:, 0] - 0.5 * (rf[:, 0] + lf[:, 0]); cdy = ppos[:, 1] - 0.5 * (rf[:, 1] + lf[:, 1])
        e_fwd = (cdx * ch + cdy * sh) * self.inv_h
        e_lat = (-cdx * sh + cdy * ch) * self.inv_h
        xcom_f = e_fwd + v_fwd / 3.16
        xcom_l = e_lat + v_lat / 3.16
        d_com_st = torch.hypot(ppos[:, 0] - st_p[:, 0], ppos[:, 1] - st_p[:, 1]) * self.inv_h

        tgt_w = 0.23 * self.lat_scale * self.inv_h
        span_err = torch.hypot((f_lat - tgt_w).clamp(min=0.0), f_fwd)
        progress = (self.prev_span_err - span_err).clamp(-0.08, 0.14)
        self.prev_span_err = span_err

        is_narrow = (f_lat <= 0.30 * self.lat_scale * self.inv_h) & (f_lat >= 0.14) & (f_fwd <= 0.14)
        # CRITICAL ANTI-DRAG GATE: a wide stance ONLY unlocks closed_ever after an actual airborne lift (>= 3.6cm)!
        lifted_close = is_narrow & sw_d & (self.sw_lifted_peak >= 0.036)
        self.closed_ever = self.closed_ever | (~self.was_wide) | lifted_close
        closing_f = (~self.closed_ever).float()
        closed_f = self.closed_ever.float()

        ab_y = self.qpos[:, self.ab_y_qa]; ch_y = self.qpos[:, self.ch_y_qa]
        ab_x = self.qpos[:, self.ab_x_qa]; ch_x = self.qpos[:, self.ch_x_qa]
        rsy, rsx, rsz, rel, lsy, lsx, lsz, lel = [self.qpos[:, qa] for qa in self.arm_qa]
        world_ch_p = p_tilt + ab_y + ch_y
        world_ch_r = r_tilt + ab_x + ch_x

        # Phase 1: Unilateral weight shift onto planted stance foot (small shaping only — NO survival farming!)
        r_shift = closing_f * 0.45 * torch.exp(-26.0 * (d_com_st - 0.03).clamp(min=0.0).pow(2))

        # Phase 2: AIRBORNE-ONLY closing progress + lifted swing arc! Zero reward for floor dragging!
        shifted_w = torch.clamp((0.20 - d_com_st) / 0.12, 0.0, 1.0)
        r_lift_arc = closing_f * shifted_w * 0.85 * torch.exp(-80.0 * (sw_z - 0.085).pow(2))
        r_progress = closing_f * (~sw_d).float() * 16.0 * progress
        r_close = closed_f * 1.10 * torch.exp(-18.0 * (f_lat - tgt_w).pow(2) - 22.0 * f_fwd.pow(2)) - 0.85 * torch.clamp(0.14 - f_lat, min=0.0)
        # Heavy time-pressure penalty while still wide so freezing wide is strictly negative!
        pen_still_wide = closing_f * (0.25 + 1.25 * (self.ep_steps >= 35).float() * span_err.clamp(max=0.45))
        pen_sw_scrape = 1.15 * sw_d.float() * torch.clamp(sw_vxy - 0.09, min=0.0, max=1.5)

        # Planted stance foot anchor: NEVER lift or slide the planted stance foot!
        pen_st_slip = (
            5.5 * torch.clamp(d_st_slip - 0.024, min=0.0, max=0.50)
            + 2.4 * (~st_d).float()
            + 0.90 * torch.clamp(st_vxy - 0.08, min=0.0, max=1.5)
        )
        # Strict 1-step budget: ZERO stance steps, at most 1 swing step!
        pen_extra_steps = (
            2.4 * new_sw_td.float() * torch.clamp(self.n_sw_steps - 1.0, min=0.0, max=4.0)
            + 3.2 * new_st_td.float()
            + 0.80 * closed_f * (~sw_d).float()
        )

        # Phase 3: MASSIVE treasure chest UNLOCKED ONLY AFTER CLEAN LIFTED 1-STEP CLOSE!
        r_bilat = closed_f * (
            1.60 * torch.exp(-52.0 * (e_fwd.pow(2) + e_lat.pow(2))) * torch.exp(-12.0 * vxy.pow(2))
            + 0.75 * torch.exp(-42.0 * (xcom_f.pow(2) + xcom_l.pow(2)))
        )
        settled = (
            self.closed_ever & is_narrow & sw_d & st_d & (up_z > 0.90) & (pz > 0.82) & (vxy < 0.18) & (aspd < 0.85) &
            (xcom_f.abs() <= 0.070) & (xcom_l.abs() <= 0.070) & (d_st_slip <= 0.078) &
            (world_ch_p.abs() < 0.18) & (world_ch_r.abs() < 0.18)
        ).float()
        clean_1step_bonus = (
            self.was_wide & self.closed_ever & is_narrow & sw_d & st_d & (self.sw_lifted_peak >= 0.042) &
            (self.n_sw_steps <= 1.0) & (self.n_st_steps == 0.0) & (d_st_slip <= 0.078)
        ).float()

        yaw_cur = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(yaw_cur - self.target_yaw), torch.cos(yaw_cur - self.target_yaw))
        r_yaw = closed_f * 0.30 * torch.exp(-8.0 * dyaw.pow(2))
        r_spine = closed_f * 0.40 * torch.exp(-12.0 * (world_ch_p.pow(2) + world_ch_r.pow(2)))
        pen_spine = 0.65 * (torch.clamp(world_ch_p.abs() - 0.20, min=0.0).pow(2) + torch.clamp(world_ch_r.abs() - 0.22, min=0.0).pow(2))
        r_arms = closed_f * (0.30 * torch.exp(-5.0 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))
                  + 0.25 * torch.exp(-8.0 * ((rsx + 0.10).pow(2) + (lsx - 0.10).pow(2)))
                  + 0.25 * torch.exp(-14.0 * (rsz.pow(2) + lsz.pow(2)))
                  + 0.25 * torch.exp(-7.0 * ((rel + 0.20).pow(2) + (lel + 0.20).pow(2))))
        rh = self.site_xpos[:, self.rh_sid_l, :]; lh = self.site_xpos[:, self.lh_sid_l, :]
        hd = torch.norm(rh - lh, dim=-1) * self.inv_h
        pen_arms = 0.32 * (torch.clamp(rsz.abs() - 0.22, min=0.0) + torch.clamp(lsz.abs() - 0.22, min=0.0) + torch.clamp(0.28 - hd, min=0.0))
        r_calm = closed_f * 0.20 * torch.exp(-0.0020 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 1.5 * act_rate_sq)
        r_up = closed_f * (0.25 * torch.exp(-7.0 * (1.0 - up_z).clamp(min=0.0)) + 0.20 * torch.exp(-24.0 * (pz - 0.91).pow(2)))

        r_raw = (
            r_shift + r_lift_arc + r_progress + r_close + r_bilat + r_yaw + r_spine + 0.35 * r_arms + r_calm + r_up
            + 1.80 * settled + 1.85 * clean_1step_bonus
            - pen_still_wide - pen_sw_scrape - pen_st_slip - pen_extra_steps - pen_spine - pen_arms
        )
        self.ep_steps += 1
        fell = (up_z < 0.48) | (pz < 0.50) | (~torch.isfinite(pz))
        # CRITICAL ANTI-SURVIVAL-FARMING: failing to close via a lifted step within 1.50s terminates with -6.0!
        wide_timeout = self.was_wide & (~self.closed_ever) & (self.ep_steps >= 75)
        done = fell | wide_timeout | (self.ep_steps >= 120)
        r_total = torch.where(fell | wide_timeout, torch.full_like(r_raw, -6.0), torch.clamp(r_raw, min=-0.80))
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_total, done, dict(
            slip=float(d_st_slip.mean().item() * 100.0),
            peak=float(self.sw_lifted_peak.mean().item() * 100.0),
            sw_s=float(self.n_sw_steps.mean().item()),
            st_s=float(self.n_st_steps.mean().item()),
            set=float(settled.mean().item() * 100.0),
            c1=float(clean_1step_bonus.mean().item() * 100.0),
            fall=float(fell.float().mean().item()),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=str, default="phc_humanoid.xml")
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--bank-npz", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\wide_stance_bank_v2140.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=40_000_000)
    ap.add_argument("--warmup-iters", type=int, default=25)
    ap.add_argument("--lr", type=float, default=3.2e-5)
    ap.add_argument("--min-lr", type=float, default=6.0e-6)
    ap.add_argument("--sym-w", type=float, default=1.5)
    ap.add_argument("--init-log-std", type=float, default=-2.35)
    ap.add_argument("--max-minutes", type=float, default=4.5)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--seed", type=int, default=21441)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path(__file__).resolve().parent / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_scale = 0.92 if "stocky" in args.xml else (1.10 if "tall" in args.xml else 1.00)
    w_scale = 1.18 if "stocky" in args.xml else (0.88 if "tall" in args.xml else 1.00)

    env = NarrowOneStepV3Env(root / "models" / args.xml, root / "data" / "phc_clips.bin", args.bank_npz, args.nworld, device, h_scale=h_scale, w_scale=w_scale)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    obs_perm, obs_sign = build_obs_mirror_maps(device)
    obs_sign[148] = -1.0
    act_perm, act_sign = build_act_mirror_maps(device)

    w = load_ampw(args.init_bin)
    orig_mean = w["obs_mean"].astype(np.float32).copy(); orig_inv = w["obs_inv_std"].astype(np.float32).copy()
    orig_mean[148] = 0.0; orig_inv[148] = 1.0
    with torch.no_grad():
        ac.actor_fc0.weight.copy_(torch.tensor(w["w0"], device=device)); ac.actor_fc0.bias.copy_(torch.tensor(w["b0"], device=device))
        ac.actor_fc1.weight.copy_(torch.tensor(w["w1"], device=device)); ac.actor_fc1.bias.copy_(torch.tensor(w["b1"], device=device))
        ac.actor_out.weight.copy_(torch.tensor(w["w2"], device=device)); ac.actor_out.bias.copy_(torch.tensor(w["b2"], device=device))
        ac.log_std.fill_(args.init_log_std)
        obs_norm.mean.copy_(torch.tensor(orig_mean, device=device))
        obs_norm.var.copy_(torch.tensor(1.0 / np.maximum(orig_inv, 1e-4) ** 2, device=device))
        obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        sd = ac.state_dict()
        arrs = [orig_mean, orig_inv] + [sd[k].detach().cpu().numpy().astype(np.float32) for k in ("actor_fc0.weight", "actor_fc0.bias", "actor_fc1.weight", "actor_fc1.bias", "actor_out.weight", "actor_out.bias")]
        with path.open("wb") as f:
            f.write(struct.pack("<4sIIII", b"AMPW", OBS_DIM, arrs[2].shape[0], arrs[4].shape[0], ACT_DIM))
            for a in arrs: f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())

    export_exact(out_dir / "tmp_init.bin")
    base_ev = eval_narrow_1step(out_dir / "tmp_init.bin")
    print(f"BASE ({args.xml}) {json.dumps(base_ev)}", flush=True)
    best_sc = base_ev["score"]
    export_exact(out_dir / "narrow_policy_best.bin")
    (out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")

    actor_params = [p for n, p in ac.named_parameters() if "actor" in n or "log_std" in n]
    critic_params = [p for n, p in ac.named_parameters() if "critic" in n]
    opt_actor = torch.optim.Adam(actor_params, lr=args.lr)
    opt_critic = torch.optim.Adam(critic_params, lr=4.0e-4)

    T_roll = 20; nworld = args.nworld; batch_sz = T_roll * nworld; mb_sz = 4096
    max_iters = max(1, args.total_steps // batch_sz)
    env.reset_mask(torch.ones(nworld, dtype=torch.bool, device=device))
    t0 = time.time(); global_steps = 0

    for it in range(1, max_iters + 1):
        if (time.time() - t0) / 60.0 >= args.max_minutes: break
        obs_buf = torch.empty((T_roll, nworld, OBS_DIM), dtype=torch.float32, device=device)
        act_buf = torch.empty((T_roll, nworld, ACT_DIM), dtype=torch.float32, device=device)
        logp_buf = torch.empty((T_roll, nworld), dtype=torch.float32, device=device)
        val_buf = torch.empty((T_roll, nworld), dtype=torch.float32, device=device)
        rew_buf = torch.empty((T_roll, nworld), dtype=torch.float32, device=device)
        done_buf = torch.empty((T_roll, nworld), dtype=torch.float32, device=device)
        s_acc = dict(slip=0.0, peak=0.0, sw_s=0.0, st_s=0.0, set=0.0, c1=0.0, fall=0.0)

        frac = min(1.0, (time.time() - t0) / (args.max_minutes * 60.0))
        warming = (it <= args.warmup_iters)
        std_now = 0.055 if warming else (0.050 + 0.5 * (0.105 - 0.050) * (1.0 + np.cos(np.pi * frac)))
        with torch.no_grad():
            ac.log_std.fill_(float(np.log(std_now)))
            std = torch.exp(torch.clamp(ac.log_std, -3.5, 0.2))
            for t in range(T_roll):
                obs, _ = env.get_obs_and_amp()
                obs_n = obs_norm.normalize(obs)
                mean = ac.actor_mean(obs_n)
                val = ac.critic(obs_n).squeeze(-1)
                act = mean if warming else (mean + std * torch.randn_like(mean))
                logp = (-0.5 * ((act - mean) / std).pow(2) - torch.log(std) - 0.91893853).sum(dim=-1)
                obs_buf[t] = obs; act_buf[t] = act; logp_buf[t] = logp; val_buf[t] = val
                _, rew, done, info = env.step_narrow(act)
                rew_buf[t] = rew; done_buf[t] = done.float()
                for k, v in info.items(): s_acc[k] += v
                if done.any(): env.reset_mask(done)

            obs_last, _ = env.get_obs_and_amp()
            last_val = ac.critic(obs_norm.normalize(obs_last)).squeeze(-1)
            adv = torch.zeros_like(rew_buf); gae = torch.zeros(nworld, device=device)
            for t in reversed(range(T_roll)):
                nv = last_val if t == T_roll - 1 else val_buf[t + 1]
                nt = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.99 * nv * nt - val_buf[t]
                gae = delta + 0.99 * 0.95 * nt * gae
                adv[t] = gae
            ret = adv + val_buf

        global_steps += batch_sz
        cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt_actor.param_groups: pg["lr"] = cur_lr

        b_obs = obs_buf.reshape(-1, OBS_DIM); b_obs_n = obs_norm.normalize(b_obs)
        b_act = act_buf.reshape(-1, ACT_DIM); b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1); b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        # Pure FP32 PPO update
        for _ in range(4):
            perm = torch.randperm(batch_sz, device=device)
            for s in range(0, batch_sz, mb_sz):
                idx = perm[s:s + mb_sz]
                val = ac.critic(b_obs_n[idx]).squeeze(-1)
                v_loss = 0.5 * (val - b_ret[idx]).pow(2).mean()
                opt_critic.zero_grad(set_to_none=True); v_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_critic.step()
                if not warming:
                    mean = ac.actor_mean(b_obs_n[idx])
                    std = torch.exp(torch.clamp(ac.log_std, -3.5, 0.2))
                    logp = (-0.5 * ((b_act[idx] - mean) / std).pow(2) - torch.log(std) - 0.91893853).sum(dim=-1)
                    ratio = torch.exp(torch.clamp(logp - b_logp[idx], -4.0, 4.0))
                    a_i = b_adv[idx]
                    p_loss = -torch.min(ratio * a_i, torch.clamp(ratio, 0.85, 1.15) * a_i).mean()
                    sym_loss = torch.tensor(0.0, device=device)
                    if args.sym_w > 0.0:
                        m_obs_n = obs_norm.normalize(b_obs[idx][:, obs_perm] * obs_sign)
                        m_mean = ac.actor_mean(m_obs_n)
                        sym_loss = (m_mean - (mean[:, act_perm] * act_sign)).pow(2).mean()
                    loss_a = p_loss + args.sym_w * sym_loss
                    opt_actor.zero_grad(set_to_none=True); loss_a.backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, 0.5)
                    opt_actor.step()

        if it % args.eval_every == 0:
            tmp = out_dir / "tmp_eval.bin"; export_exact(tmp)
            ev = eval_narrow_1step(tmp)
            tag = ""
            if ev["score"] < best_sc:
                best_sc = ev["score"]
                export_exact(out_dir / "narrow_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                tag = " *BEST*"
            print(
                f"[it={it:4d} {global_steps/1e6:4.1f}M {(time.time()-t0)/60:4.1f}m "
                f"slip={s_acc['slip']/T_roll:4.1f}cm pk={s_acc['peak']/T_roll:4.1f}cm "
                f"sw={s_acc['sw_s']/T_roll:.2f} st={s_acc['st_s']/T_roll:.2f} c1={s_acc['c1']/T_roll:4.1f}%] "
                f"sc={ev['score']:.2f} ss20={ev['ss20']:2d}/20 ss8={ev['ss8']}/8 "
                f"slip={ev['slip_cm']:4.1f}cm pk={ev['peak_cm']:4.1f}cm mv={ev['mv']:.2f} t={ev['t']:.2f}s f={ev['falls']}{tag}",
                flush=True,
            )

    export_exact(out_dir / "narrow_policy_last.bin")
    print(f"DONE ({args.xml}): best_score={best_sc:.2f} -> {out_dir / 'narrow_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
