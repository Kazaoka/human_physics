"""GPU-Native Passive-Pendulum Low-Energy Slow-Walk Trainer (MuJoCo Warp 4.1 + RTX 3060 Ti).

Directly implements human passive dynamic walking / ballistic swing biomechanics:
  - Minimizes Mechanical Cost of Transport: COT = sum(|tau * qvel|) / (m * g * v)
  - Relaxed hanging arms (15-28 deg elbow bend instead of tense 82 deg!)
  - Passive low-torque arm swing (gravity pendulum driven by torso counter-rotation)
  - Easy low-clearance swing knee (~48-60 deg instead of high 83 deg marching!)
  - Passive low-torque mid-swing knee & hip
  - Accurate slow-walk speed tracking (0.55 - 1.45 m/s) + smooth turns + narrow stance

Warm-starts directly from v1.3.8 amp_policy.bin with critic-only warmup and exact
bit-faithful AMPW export. Evaluates full biomechanics metrics every 8M steps and
saves ONLY strictly better zero-fall checkpoints!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import warp as wp

from eval_amp import ACT_SCALE, KEYPOINT_SITES, _quat_to_mat, build_obs, infer_ampw, load_ampw
from train_amp import ACT_DIM, OBS_DIM, AmpActorCritic, RunningNorm
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch


class PassiveSlowWalkEnv(GpuAmpEnv):
    """Low-energy passive-pendulum slow walking environment."""

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        # 70% relaxed slow walk (0.55 - 1.10 m/s), 15% turn-stroll, 15% normal walk (1.20 - 1.55 m/s)
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        yaw_off = torch.empty(k, device=self.device)

        m_slow = u < 0.70
        m_turn = (u >= 0.70) & (u < 0.85)
        m_norm = u >= 0.85

        if m_slow.any():
            n = int(m_slow.sum())
            spd[m_slow] = 0.55 + 0.55 * torch.rand(n, device=self.device)
            yaw_off[m_slow] = (torch.rand(n, device=self.device) * 0.9 - 0.45)
        if m_turn.any():
            n = int(m_turn.sum())
            spd[m_turn] = 0.65 + 0.45 * torch.rand(n, device=self.device)
            sgn = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
            yaw_off[m_turn] = sgn * (0.6 + 1.2 * torch.rand(n, device=self.device))
        if m_norm.any():
            n = int(m_norm.sum())
            spd[m_norm] = 1.20 + 0.35 * torch.rand(n, device=self.device)
            yaw_off[m_norm] = (torch.rand(n, device=self.device) * 1.1 - 0.55)

        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + yaw_off
        self.steps_to_retarget[idx] = torch.randint(110, 220, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        k = int(idx.numel())
        yaw0 = torch.rand(k, device=self.device) * (2.0 * np.pi) - np.pi
        self.qpos[idx, 0] = 0.0
        self.qpos[idx, 1] = 0.0
        self.qpos[idx, 2] = 0.93
        self.qpos[idx, 3] = torch.cos(0.5 * yaw0)
        self.qpos[idx, 4] = 0.0
        self.qpos[idx, 5] = 0.0
        self.qpos[idx, 6] = torch.sin(0.5 * yaw0)
        self.qpos[idx, 7:40] = 0.0
        # Relaxed initial posture (low elbow bend, mild stride offset)
        self.qpos[idx, 7 + 12] = -0.25
        self.qpos[idx, 7 + 17] = -0.25
        self.qpos[idx, 7 + 19] = -0.07
        self.qpos[idx, 7 + 26] =  0.07
        self.qpos[idx, 7 + 22] =  0.08
        self.qvel[idx] = 0.0
        init_spd = torch.minimum(self.target_speed[idx], torch.full_like(self.target_speed[idx], 0.85))
        self.qvel[idx, 0] = torch.cos(yaw0) * init_spd
        self.qvel[idx, 1] = torch.sin(yaw0) * init_spd
        self.prev_act[idx] = 0.0
        self.filt_act[idx] = 0.0
        self.ctrl[idx] = 0.0
        wp.capture_launch(self.fwd_graph)
        self._sample_goals(idx, initial=True)

    @torch.no_grad()
    def step_passive(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(actions, -1.0, 1.0)
        self.prev_act = act.clone()

        # Accumulate mechanical power across physics substeps for true COT
        n_env = self.qpos.shape[0]
        pwr_accum = torch.zeros(n_env, device=self.device)
        arm_tau_accum = torch.zeros(n_env, device=self.device)
        for _ in range(PHYSICS_SUBSTEPS):
            # MUST update in-place so the CUDA-graph-mapped Warp d.ctrl buffer receives actions!
            self.filt_act.add_(0.125 * (act - self.filt_act))
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)
            tau = self.act_force
            qd = self.qvel[:, 6:39]
            pwr_accum += (tau * qd).abs().sum(dim=-1)
            arm_tau_accum += tau[:, [9, 10, 12, 14, 15, 17]].abs().mean(dim=-1)

        pwr_mean = pwr_accum / PHYSICS_SUBSTEPS
        arm_tau_mean = arm_tau_accum / PHYSICS_SUBSTEPS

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

        # Joints
        r_sh_y = self.qpos[:, 7 + 9]
        l_sh_y = self.qpos[:, 7 + 14]
        r_sh_x = self.qpos[:, 7 + 10]
        l_sh_x = self.qpos[:, 7 + 15]
        r_elb = self.qpos[:, 7 + 12].abs()
        l_elb = self.qpos[:, 7 + 17].abs()
        r_knee = self.qpos[:, 7 + 22]
        l_knee = self.qpos[:, 7 + 29]
        r_hip_x = self.qpos[:, 7 + 20]
        l_hip_x = self.qpos[:, 7 + 27]

        # 1. Mechanical Cost of Transport (core energy-saving pendulum objective!)
        # Real human slow walk COT ~ 0.35-0.45; v1.3.8 was 0.91-1.62!
        cot = pwr_mean / (62.13 * 9.81 * vxy.clamp(min=0.35))
        r_cot = 0.5 * torch.exp(-0.9 * cot) + 0.5 * torch.exp(-2.6 * cot)

        # 2. Relaxed hanging arms + passive pendulum swing (no tense 82 deg elbows!)
        is_slow = self.target_speed < 1.20
        elb_tgt = torch.where(is_slow, 0.34, 0.65)  # ~19 deg relaxed bend when strolling!
        elb_ex = (r_elb - elb_tgt).clamp(min=0.0) + (l_elb - elb_tgt).clamp(min=0.0)
        r_elbow_relax = 0.5 * torch.exp(-2.0 * elb_ex.pow(2)) + 0.5 * torch.exp(-9.0 * elb_ex.pow(2))

        # Keep shoulders hanging loosely near sides (no chicken-wing flare)
        sh_flare = (r_sh_x.abs() - 0.16).clamp(min=0.0) + (l_sh_x.abs() - 0.16).clamp(min=0.0)
        sh_swing_ex = (r_sh_y.abs() - 0.32).clamp(min=0.0) + (l_sh_y.abs() - 0.32).clamp(min=0.0)
        r_arm_passive = (
            0.55 * torch.exp(-0.18 * arm_tau_mean)
            + 0.25 * torch.exp(-5.0 * sh_flare.pow(2))
            + 0.20 * torch.exp(-3.5 * sh_swing_ex.pow(2))
        )

        # 3. Easy ballistic low knee lift (penalize marching knees > 58 deg / 1.01 rad at slow speed!)
        max_kn = torch.maximum(r_knee, l_knee)
        kn_ex = torch.where(is_slow, (max_kn - 0.98).clamp(min=0.0), (max_kn - 1.22).clamp(min=0.0))
        r_low_knee = torch.exp(-5.5 * kn_ex.pow(2))

        # 4. Natural narrow hip abduction (avoid wide waddle!)
        hip_w = (r_hip_x.abs() - 0.10).clamp(min=0.0) + (l_hip_x.abs() - 0.10).clamp(min=0.0)
        r_narrow_hip = torch.exp(-8.0 * hip_w.pow(2))

        # 5. Speed & heading tracking (multi-scale, non-saturating)
        spd_err = (vxy - self.target_speed).abs()
        fwd_err = (vfwd - self.target_speed * torch.cos(dyaw).clamp(min=0.0)).abs()
        r_spd = 0.35 * torch.exp(-0.8 * spd_err.pow(2)) + 0.35 * torch.exp(-4.8 * spd_err.pow(2)) + 0.30 * torch.exp(-3.5 * fwd_err.pow(2))
        r_dir = 0.5 * torch.exp(-0.8 * dyaw.pow(2)) + 0.5 * torch.exp(-3.5 * dyaw.pow(2))
        r_lat_v = torch.exp(-3.0 * vlat.pow(2))

        # 6. Upright calm posture & smooth accelerations
        r_upright = torch.exp(-5.0 * (1.0 - up_z).clamp(min=0.0))
        r_height = torch.exp(-18.0 * (pz - 0.92).pow(2))
        r_calm = torch.exp(-0.0030 * self.qacc[:, 6:39].pow(2).mean(dim=-1))

        rew = (
            0.22 * r_spd
            + 0.10 * r_dir
            + 0.04 * r_lat_v
            + 0.18 * r_cot          # HUGE energy-efficiency / passive-pendulum driver!
            + 0.12 * r_elbow_relax  # relaxed ~19 deg elbows!
            + 0.10 * r_arm_passive  # low-torque pendulum arms!
            + 0.08 * r_low_knee     # low effortless knee lift (~56 deg max)!
            + 0.04 * r_narrow_hip   # shoulder-width relaxed stride
            + 0.06 * r_upright
            + 0.03 * r_height
            + 0.03 * r_calm
        )

        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any():
            self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.50) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 450)

        stats = {
            "rew": float(rew.mean().item()),
            "cot": float(cot[is_slow].mean().item()) if is_slow.any() else 0.0,
            "elb_deg": float(np.degrees(0.5 * (r_elb[is_slow] + l_elb[is_slow]).mean().item())) if is_slow.any() else 0.0,
            "kn_pk": float(np.degrees(max_kn[is_slow].mean().item())) if is_slow.any() else 0.0,
            "arm_tau": float(arm_tau_mean[is_slow].mean().item()) if is_slow.any() else 0.0,
            "spd_err": float(spd_err.mean().item()),
            "fall": float(fell.float().mean().item()),
        }
        return rew, done, stats


def eval_passive(xml_path: Path, pol_bin: Path) -> dict:
    """Comprehensive PC MuJoCo benchmark measuring COT, elbow tension, knee lift, arm passivity & falls."""
    pol = load_ampw(pol_bin)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    mass = float(np.sum(m.body_mass[1:]))

    falls = 0
    cots, elbs, kns, spds_err, arm_pass_all, sh_rngs = [], [], [], [], [], []
    detail = {}
    for spd in [0.6, 0.8, 1.0, 1.4]:
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.93
        d.qvel[0] = min(0.8, spd)
        d.qpos[7 + 12] = -0.25
        d.qpos[7 + 17] = -0.25
        d.qpos[7 + 19] = -0.07
        d.qpos[7 + 26] = 0.07
        d.qpos[7 + 22] = 0.08
        mujoco.mj_forward(m, d)
        prev_act = np.zeros(ACT_DIM)
        filt_act = np.zeros(ACT_DIM)
        fell = False
        vs, cs, es, ks, ap, shh = [], [], [], [], [], []
        for st in range(500):
            obs = build_obs(d, sids, prev_act, 1.0, 1.0, 1.0, 0.0, spd)
            act = np.clip(infer_ampw(pol, obs), -1.0, 1.0)
            prev_act = act
            for _ in range(4):
                filt_act += 0.125 * (act - filt_act)
                d.ctrl[:] = filt_act * ACT_SCALE
                mujoco.mj_step(m, d)
            rm = _quat_to_mat(d.qpos[3:7])
            if st > 100:
                v = float(np.hypot(d.qvel[0], d.qvel[1]))
                vs.append(v)
                tau = d.actuator_force
                pwr = float(np.sum(np.abs(tau * d.qvel[6:39])))
                cs.append(pwr / max(mass * 9.81 * max(v, 0.2), 1.0))
                es.append(float(np.degrees(0.5 * (abs(d.qpos[7 + 12]) + abs(d.qpos[7 + 17])))))
                ap.append(float(np.mean(np.abs(tau[[9, 10, 12, 14, 15, 17]]) < 6.0)))
                shh.append(float(np.degrees(d.qpos[7 + 9])))
                rz, lz = d.site_xpos[sids[7]][2], d.site_xpos[sids[9]][2]
                if rz > lz + 0.03:
                    ks.append(float(np.degrees(d.qpos[7 + 22])))
                elif lz > rz + 0.03:
                    ks.append(float(np.degrees(d.qpos[7 + 29])))
            if d.qpos[2] < 0.45 or rm[2, 2] < 0.45:
                fell = True
                break
        if fell:
            falls += 1
        mv = float(np.mean(vs)) if vs else 0.0
        mc = float(np.mean(cs)) if cs else 9.9
        me = float(np.mean(es)) if es else 90.0
        mk = float(np.percentile(ks, 90)) if ks else 90.0
        ma = float(np.mean(ap)) if ap else 0.0
        sr = float(np.percentile(shh, 95) - np.percentile(shh, 5)) if shh else 90.0
        detail[f"{spd:.1f}"] = (fell, mv, mc, me, mk, ma, sr)
        spds_err.append(abs(mv - spd))
        if spd <= 1.0:
            cots.append(mc)
            elbs.append(me)
            kns.append(mk)
            arm_pass_all.append(ma)
            sh_rngs.append(sr)

    # Lower score = strictly better (natural, effortless, accurate, zero falls!)
    score = (
        1.00 * float(np.mean(cots))
        + 0.015 * float(np.mean(elbs))
        + 0.012 * float(np.mean(kns))
        + 1.60 * float(np.mean(spds_err))
        - 0.60 * float(np.mean(arm_pass_all))
        + 5.0 * falls
    )
    return dict(
        score=score,
        falls=falls,
        cot=float(np.mean(cots)),
        elb=float(np.mean(elbs)),
        knee_pk=float(np.mean(kns)),
        arm_pass=float(np.mean(arm_pass_all)),
        shld_rng=float(np.mean(sh_rngs)),
        spd_err=float(np.mean(spds_err)),
        detail=detail,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--total-steps", type=int, default=40_000_000)
    ap.add_argument("--rollout-steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--seed", type=int, default=501)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"
    clips_bin = root / "data" / "phc_clips.bin"

    env = PassiveSlowWalkEnv(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device)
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
        model.log_std.fill_(-1.55)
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
    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device))

    base_ev = eval_passive(xml_path, args.init_bin)
    best_score = base_ev["score"]
    export_exact(args.out_dir / "amp_policy_best.bin")
    print(
        f"=== BASELINE score={best_score:.4f} falls={base_ev['falls']} "
        f"COT={base_ev['cot']:.2f} elb={base_ev['elb']:.1f}deg kn_pk={base_ev['knee_pk']:.1f}deg "
        f"arm_pass={base_ev['arm_pass']*100:.1f}% shld={base_ev['shld_rng']:.1f}deg spd_err={base_ev['spd_err']:.3f} ===",
        flush=True,
    )

    T = args.rollout_steps
    N = args.nworld
    total_iters = max(1, args.total_steps // (T * N))
    warmup_iters = 35
    t0 = time.perf_counter()

    for it in range(1, total_iters + 1):
        obs_buf = torch.zeros((T, N, OBS_DIM), device=device)
        act_buf = torch.zeros((T, N, ACT_DIM), device=device)
        logp_buf = torch.zeros((T, N), device=device)
        val_buf = torch.zeros((T, N), device=device)
        rew_buf = torch.zeros((T, N), device=device)
        done_buf = torch.zeros((T, N), device=device)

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

            rew, done, stats = env.step_passive(act)
            last_stats = stats
            obs_buf[t] = obs_n
            act_buf[t] = act
            logp_buf[t] = logp
            val_buf[t] = val
            rew_buf[t] = rew
            done_buf[t] = done.float()
            if done.any():
                env.reset_mask(done)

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
                vf_loss = 0.5 * (model.critic(obs_f[mb]).squeeze(-1) - ret_f[mb]).pow(2).mean()
                if it <= warmup_iters:
                    opt_critic.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
                    opt_critic.step()
                else:
                    mean = model.actor_mean(obs_f[mb])
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                    dist = torch.distributions.Normal(mean, std)
                    new_lp = dist.log_prob(act_f[mb]).sum(dim=-1)
                    ratio = torch.exp((new_lp - logp_f[mb]).clamp(-10.0, 10.0))
                    pg1 = -adv_f[mb] * ratio
                    pg2 = -adv_f[mb] * ratio.clamp(0.85, 1.15)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    loss = pg_loss + vf_loss
                    opt_critic.zero_grad(set_to_none=True)
                    opt_actor.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step()
                    opt_actor.step()

        if it % 20 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            ph = "WARM" if it <= warmup_iters else "FT  "
            print(
                f"  [{ph}] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) "
                f"rew={last_stats['rew']:.3f} COT={last_stats['cot']:.2f} elb={last_stats['elb_deg']:.1f} "
                f"kn={last_stats['kn_pk']:.1f} atau={last_stats['arm_tau']:.1f} "
                f"err={last_stats['spd_err']:.2f} fall={last_stats['fall']*100:.2f}% {sps/1e3:.1f}k/s",
                flush=True,
            )

        if it > warmup_iters and (it % 120 == 0 or it == total_iters):
            cand = args.out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = eval_passive(xml_path, cand)
            mark = ""
            if ev["falls"] == 0 and ev["score"] < best_score:
                best_score = ev["score"]
                export_exact(args.out_dir / "amp_policy_best.bin")
                mark = "  <-- NEW BEST!!"
            print(
                f"  >> EVAL it={it}: score={ev['score']:.4f} (best={best_score:.4f}) "
                f"falls={ev['falls']} COT={ev['cot']:.2f} elb={ev['elb']:.1f}deg kn_pk={ev['knee_pk']:.1f}deg "
                f"arm_pass={ev['arm_pass']*100:.1f}% shld={ev['shld_rng']:.1f}deg err={ev['spd_err']:.3f}{mark}",
                flush=True,
            )
            for k, (fell, mv, mc, me, mk, ma, sr) in ev["detail"].items():
                print(
                    f"       spd={k}: fell={fell} v={mv:.2f} COT={mc:.2f} elb={me:.1f}deg kn={mk:.1f}deg ap={ma*100:.0f}% sh={sr:.1f}deg",
                    flush=True,
                )

    export_exact(args.out_dir / "amp_policy.bin")
    print(f"=== DONE | best_score={best_score:.4f} -> {args.out_dir / 'amp_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
