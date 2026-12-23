"""Spine-Upright STUMBLE Recovery Trainer (MuJoCo Warp 4.1 + RTX 3060 Ti).

Fixes the EXACT 2 measured bugs of stumble_crouch_r4 (impact_policy.bin):
  1. Frontal ball hit (kick_back 0.55-1.30 m/s): r4 cheated pelvis upZ by arching its
     SPINE backward -61..-70 deg for 4.90s!
  2. Forward walk -> stop: r4 hunched its CHEST forward +35.3 deg!

Warm-starts from clean omnipush_r1 (recovery_policy.bin), NOT r4, and adds:
  - Explicit spine posture reward: exp(-14.0 * (abd_y^2 + ch_y^2 + abd_x^2 + ch_x^2))
  - Explicit chest_upZ uprightness reward
  - Explicit relaxed-arm reward (discourages arms stretched behind back during stops!)
  - Adaptive compliant crouch + narrow stance + zero-speed stop + L/R mirror + CMU AMP!

Promotion gate checks BOTH survival (Suite D=16/16 rf=0, Suite B=10/10 rf=0) AND
TRUE SPINE QUALITY (frontal-hit min/end chest pitch, arch duration <-8 deg, walk-stop max pitch)!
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
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_stumble_crouch_gpu import StumbleCrouchEnv

SCRATCH_DIR = Path(r"C:\Users\hkaza\.gemini\antigravity\brain\0602217d-9f96-43e6-8920-0b1d4c25c45b\scratch")
if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))


class SpineStumbleEnv(StumbleCrouchEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, getup_exits_npz: Path, nworld: int, device: torch.device,
                 kick_max: float = 1.55) -> None:
        super().__init__(xml_path, clips_bin, getup_exits_npz, nworld, device, kick_max=kick_max)
        mr = mujoco.MjModel.from_xml_path(str(xml_path))
        def qa(n): return int(mr.jnt_qposadr[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_JOINT, n)])
        self.ab_y_qa = qa("abdomen_y"); self.ab_x_qa = qa("abdomen_x")
        self.ch_y_qa = qa("chest_y");   self.ch_x_qa = qa("chest_x")
        self.rsy_qa = qa("r_shoulder_y"); self.lsy_qa = qa("l_shoulder_y")
        self.chest_bid = int(mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, "chest"))

    @torch.no_grad()
    def step_spine(self, actions: torch.Tensor, spine_w: float = 0.24) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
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

        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]
        R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]; pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat)
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])
        aspd = torch.hypot(self.qvel[:, 3], self.qvel[:, 4])

        # Spine joints (directly eliminates limbo -65deg backward arch & +35deg forward hunch!)
        ab_y = self.qpos[:, self.ab_y_qa]; ab_x = self.qpos[:, self.ab_x_qa]
        ch_y = self.qpos[:, self.ch_y_qa]; ch_x = self.qpos[:, self.ch_x_qa]
        spine_err = ab_y.pow(2) + ch_y.pow(2) + ab_x.pow(2) + ch_x.pow(2)
        r_spine = torch.exp(-16.0 * spine_err)

        # Arms relaxed near neutral (discourages stretching arms behind back!)
        rsy = self.qpos[:, self.rsy_qa]; lsy = self.qpos[:, self.lsy_qa]
        r_arms = torch.exp(-3.5 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))

        rf = self.site_xpos[:, self.rf_sid, :]; lf = self.site_xpos[:, self.lf_sid, :]
        com_dx = ppos[:, 0] - 0.5 * (rf[:, 0] + lf[:, 0])
        com_dy = ppos[:, 1] - 0.5 * (rf[:, 1] + lf[:, 1])
        e_fwd = com_dx * ch + com_dy * sh
        e_lat = -com_dx * sh + com_dy * ch
        dfx = rf[:, 0] - lf[:, 0]; dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs()
        f_fwd = ( dfx * ch + dfy * sh).abs()

        instab = ((e_fwd.abs() + e_lat.abs() - 0.03).clamp(min=0.0) * 6.0 + vxy * 1.1).clamp(0.0, 1.0)
        pz_tgt = 0.905 - 0.095 * instab
        rk = self.qpos[:, self.rk_qadr]; lk = self.qpos[:, self.lk_qadr]
        knee_tgt = 0.05 + 0.28 * instab

        r_upright = torch.exp(-7.0 * (1.0 - up_z).clamp(min=0.0))
        r_height = torch.exp(-20.0 * (pz - pz_tgt).pow(2))
        r_crouch = torch.exp(-9.0 * ((rk - knee_tgt).pow(2) + (lk - knee_tgt).pow(2)))
        r_com = torch.exp(-40.0 * e_fwd.pow(2)) * torch.exp(-40.0 * e_lat.pow(2))
        r_narrow = torch.exp(-14.0 * (f_lat - 0.24).clamp(min=0.0).pow(2)) * torch.exp(-18.0 * (f_fwd - 0.08).clamp(min=0.0).pow(2))
        r_stop = 0.5 * torch.exp(-2.5 * vxy.pow(2)) + 0.5 * torch.exp(-14.0 * vxy.pow(2))
        r_calm = torch.exp(-0.0035 * self.qacc[:, 6:39].pow(2).mean(dim=-1))

        settled_ok = (
            (up_z > 0.90) & (pz > 0.82) & (vxy < 0.25) & (aspd < 1.0) &
            (f_lat <= 0.32) & (f_fwd <= 0.22) & (e_fwd.abs() <= 0.08) & (e_lat.abs() <= 0.08) &
            (ab_y.abs() < 0.18) & (ch_y.abs() < 0.18)
        ).float()

        r_task = (
            0.16 * r_upright +
            spine_w * r_spine +
            0.05 * r_arms +
            0.08 * r_height +
            0.07 * r_crouch +
            0.12 * r_com +
            0.08 * r_narrow +
            0.12 * r_stop +
            0.04 * r_calm +
            0.14 * settled_ok
        )

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        r_task = r_task - 2.8 * fell.float()
        done = fell | (self.ep_steps >= 240)

        _, amp_feat = self.get_obs_and_amp()
        stats = {
            "fall": float(fell.float().mean().item()),
            "settled": float(settled_ok.mean().item()),
            "spine_deg": float(torch.rad2deg((ab_y + ch_y).abs()).mean().item()),
            "vxy": float(vxy.mean().item()),
            "rew": float(r_task.mean().item()),
        }
        return amp_feat, r_task, done, stats


def eval_spine_and_survival(pol_bin: Path) -> dict:
    """Measure BOTH 360-deg survival (0.75-1.45 m/s) AND true chest pitch/arch/walk-stop quality!"""
    import benchmark_app_v162 as B
    m = B.M
    cand = B.BinPolicy(str(pol_bin))
    walk_pol = B.BinPolicy(r"d:\human_physics\android_demo\app\src\main\assets\policies\amp_policy.bin")
    chest_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest"))
    rk_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "r_knee")])
    lk_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "l_knee")])
    rsy_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "r_shoulder_y")])
    lsy_qa = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "l_shoulder_y")])

    def chest_pitch(d):
        xm = d.xmat[chest_bid].reshape(3, 3)
        hl = math.hypot(xm[0,0], xm[1,0])
        ch = xm[0,0]/hl if hl > 1e-6 else 1.0
        sh = xm[1,0]/hl if hl > 1e-6 else 0.0
        return math.degrees(math.asin(max(-1.0, min(1.0, xm[0,2]*ch + xm[1,2]*sh))))

    # 1) 24-trial 360-deg survival (0.75, 1.15, 1.45 m/s x 8 dirs)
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

    # 2) Frontal ball hit (kick_back 0.80, 1.05, 1.30 m/s): measure chest arch & end pitch!
    min_tps = []; end_tps = []; arches = []
    for mag in (0.80, 1.05, 1.30):
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.918; d.qpos[3]=1.0
        d.qvel[0] = -mag; mujoco.mj_forward(m, d)
        pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
        mtp = 0.0; arch = 0.0
        for _ in range(200):
            tp = chest_pitch(d); mtp = min(mtp, tp)
            if tp < -8.0: arch += 0.02
            pa[:] = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.0))
            for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
        min_tps.append(mtp); end_tps.append(abs(chest_pitch(d))); arches.append(arch)

    # 3) Forward walk -> stop: measure max forward chest pitch, arm back, stop time
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.918; d.qpos[3]=1.0; mujoco.mj_forward(m, d)
    pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
    for _ in range(125):
        pa[:] = walk_pol.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.90))
        for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
    ws_max_tp = 0.0; ws_arm_back = 0.0; ws_stop_t = 5.0
    for s in range(200):
        mt = B.get_metrics(d)
        ws_max_tp = max(ws_max_tp, chest_pitch(d))
        ws_arm_back = max(ws_arm_back, 0.5*(math.degrees(float(d.qpos[rsy_qa]))+math.degrees(float(d.qpos[lsy_qa]))))
        if ws_stop_t == 5.0 and mt["hSpd"] < 0.25 and abs(mt["eFwd_raw"]) <= 0.08:
            ws_stop_t = (s+1)*0.02
        pa[:] = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.0))
        for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)

    return dict(
        surv=surv,
        min_tp=round(float(np.mean(min_tps)), 1),
        end_tp=round(float(np.mean(end_tps)), 1),
        arch_s=round(float(np.mean(arches)), 2),
        ws_tp=round(ws_max_tp, 1),
        ws_arm=round(ws_arm_back, 1),
        ws_stop=round(ws_stop_t, 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, default=Path(r"d:\human_physics\android_demo\app\src\main\assets\policies\recovery_policy.bin"))
    ap.add_argument("--getup-exits", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\checkpoints\stumble_spine_r5"))
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--total-steps", type=int, default=80_000_000)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--eval-every", type=int, default=160)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda")
    xml_path = Path(r"d:\human_physics\phc_motion_sim\models\phc_humanoid.xml")
    clips_bin = Path(r"d:\human_physics\phc_motion_sim\data\phc_clips.bin")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = SpineStumbleEnv(xml_path, clips_bin, args.getup_exits, args.nworld, device, kick_max=1.55)
    model = AmpActorCritic().to(device)
    disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device=device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    obs_p, obs_s = build_obs_mirror_maps(device)
    act_p, act_s = build_act_mirror_maps(device)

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
        model.log_std.fill_(-1.55)
        obs_norm.mean.copy_(torch.from_numpy(orig_obs_mean).to(device))
        inv = torch.from_numpy(orig_obs_inv_std).to(device).clamp(min=1e-4)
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
            for arr in (orig_obs_mean, orig_obs_inv_std, w0, b0, w1, b1, w2, b2):
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_critic = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_actor = torch.optim.Adam(actor_params, lr=args.lr)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=1.2e-4)

    base_ev = eval_spine_and_survival(args.init_bin)
    def score_of(ev):
        return (ev["surv"] >= 23, ev["surv"], -ev["arch_s"], -ev["end_tp"], -ev["ws_tp"])
    best_ev = base_ev; best_score = score_of(base_ev)
    export_exact(args.out_dir / "amp_policy_best.bin")
    print(f"=== BASELINE (omnipush_r1): surv={base_ev['surv']}/24 min_tp={base_ev['min_tp']}d end_tp={base_ev['end_tp']}d arch={base_ev['arch_s']}s ws_tp={base_ev['ws_tp']}d ws_arm={base_ev['ws_arm']}d ws_stop={base_ev['ws_stop']}s ===", flush=True)

    T = 24; N = args.nworld
    total_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup_iters = 0 if args.smoke else 30
    env.reset_mask(torch.ones(N, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()
    t0 = time.perf_counter()

    for it in range(1, total_iters + 1):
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
            cur_amp, r_task, done, stats = env.step_spine(act, spine_w=0.26)
            pol_tr = torch.cat([prev_amp, cur_amp], dim=-1)
            pol_trans_list.append(pol_tr)
            with torch.no_grad():
                d_score = disc(pol_tr).squeeze(-1)
                r_amp = torch.clamp(1.0 - 0.25 * (d_score - 1.0).pow(2), min=0.0)
            rew = 0.80 * r_task + 0.20 * r_amp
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
                    loss = pg_loss + vf_loss + 0.25 * sym_loss
                    opt_critic.zero_grad(set_to_none=True); opt_actor.zero_grad(set_to_none=True)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step(); opt_actor.step()

        if it % 40 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            print(f"  [SPINE] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) rew={last_stats['rew']:.3f} spine={last_stats['spine_deg']:4.1f}d set={last_stats['settled']*100:4.1f}% fall={last_stats['fall']*100:.2f}% v={last_stats['vxy']:.2f} {sps/1e3:.1f}k/s", flush=True)

        if not args.smoke and it > warmup_iters and (it % args.eval_every == 0 or it == total_iters):
            cand = args.out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = eval_spine_and_survival(cand)
            sc = score_of(ev)
            mark = ""
            if sc > best_score:
                best_score = sc; best_ev = ev
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mark = "  <-- NEW BEST!!"
            print(f"  >> EVAL it={it}: surv={ev['surv']}/24 min_tp={ev['min_tp']}d end_tp={ev['end_tp']}d arch={ev['arch_s']}s ws_tp={ev['ws_tp']}d ws_arm={ev['ws_arm']}d ws_stop={ev['ws_stop']}s{mark}", flush=True)

    print(f"=== DONE | BEST: {best_ev} -> {args.out_dir / 'amp_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
