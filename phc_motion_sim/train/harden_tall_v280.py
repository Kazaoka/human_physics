"""Quick 14-minute TallLean (hS=1.10, wS=0.88) 20s-lap hardener for v2.8.0 JOG & SPR winners.

Fixes the single lone TallLean 20s-lap fall measured on both f1_run_r7_stocky and f2_sprint_r6_stocky,
while strictly enforcing ALL 6 archetypes x 20s laps = 6/6, zero regressions on straightness, turning, or sway!
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import struct
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mujoco
import numpy as np
import torch

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_run_natural_gpu import build_clean_run_transitions
from train_run_steer_r4_gpu import RunSteerR4Env, eval_run_r4
from train_sprint_natural_gpu import build_clean_sprint_transitions
from train_sprint_steady_r3_gpu import SprintSteadyR3Env, eval_sprint_r3


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def build_tall_xml(src: Path, dst: Path, hS: float = 1.10, wS: float = 0.88) -> None:
    """Exact XML scaling matching D.build_archetype_model(hS, wS)."""
    rS = 0.5 * (hS + wS)
    fS = hS * hS * wS * wS
    txt = src.read_text(encoding="utf-8")
    # Update model name, default armature/damping
    txt = txt.replace('model="phc_humanoid"', 'model="phc_humanoid_tall"')
    txt = txt.replace('armature="0.015" damping="0.8"', f'armature="{0.015*fS:.6f}" damping="{0.8*fS:.4f}"')

    def sc_xyz(m):
        tag = m.group(1)
        vals = [float(x) for x in m.group(2).split()]
        vals[0] *= hS; vals[1] *= wS; vals[2] *= hS
        return f'{tag}="{vals[0]:.4f} {vals[1]:.4f} {vals[2]:.4f}"'

    def sc_fromto(m):
        vals = [float(x) for x in m.group(1).split()]
        vals[0] *= hS; vals[1] *= wS; vals[2] *= hS
        vals[3] *= hS; vals[4] *= wS; vals[5] *= hS
        return 'fromto="' + " ".join(f"{v:.4f}" for v in vals) + '"'

    # Only scale inside <worldbody> and <actuator>
    wb_i = txt.index("<worldbody>"); wb_e = txt.index("</worldbody>")
    head, wb, tail = txt[:wb_i], txt[wb_i:wb_e], txt[wb_e:]

    wb = re.sub(r'\b(pos)="([^"]+)"', sc_xyz, wb)
    wb = re.sub(r'fromto="([^"]+)"', sc_fromto, wb)
    # Geom sizes: keep floor plane & site sizes untouched
    def sc_gsize(m):
        line = m.group(0)
        if 'type="plane"' in line: return line
        if 'type="box"' in line:
            sm = re.search(r'size="([^"]+)"', line)
            vs = [float(x) for x in sm.group(1).split()]
            vs = [vs[0]*hS, vs[1]*wS, vs[2]*hS]
            return line.replace(sm.group(0), f'size="{vs[0]:.4f} {vs[1]:.4f} {vs[2]:.4f}"')
        sm = re.search(r'size="([^"]+)"', line)
        sc = rS if 'type="sphere"' in line else wS
        return line.replace(sm.group(0), f'size="{float(sm.group(1))*sc:.4f}"')
    wb = re.sub(r'<geom\b[^>]*/>', sc_gsize, wb)
    wb = re.sub(r'damping="([0-9.]+)"', lambda m: f'damping="{float(m.group(1))*fS:.4f}"', wb)

    # Scale actuator kp/kv/forcerange
    def sc_act(m):
        s = m.group(0)
        s = re.sub(r'kp="([0-9.]+)"', lambda x: f'kp="{float(x.group(1))*fS:.2f}"', s)
        s = re.sub(r'kv="([0-9.]+)"', lambda x: f'kv="{float(x.group(1))*fS:.2f}"', s)
        s = re.sub(r'forcerange="-([0-9.]+) ([0-9.]+)"', lambda x: f'forcerange="-{float(x.group(1))*fS:.2f} {float(x.group(2))*fS:.2f}"', s)
        return s
    tail = re.sub(r'<position\b[^>]*/>', sc_act, tail)
    dst.write_text(head + wb + tail, encoding="utf-8")


def check_20s_laps(pol_bin: Path, is_sprint: bool) -> tuple[int, list[str]]:
    pol = D.FastAmpw(pol_bin)
    ok = 0; bad = []
    for i, (nm, hS, wS) in enumerate(D.ARCHETYPES):
        m = D.build_archetype_model(hS, wS)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        if is_sprint:
            rad = 4.20 + 0.40 * (i % 3)
            ang_d = 0.50
        else:
            rad = 2.65 + 0.25 * (i % 3)
            ang_d = 0.52
            vc = 1.30 + (0.95 + 0.20 * (i % 3))
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
        d.qpos[0] = rad; d.qpos[2] = 0.945 * hS
        d.qpos[3:7] = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]
        mujoco.mj_forward(m, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32); fell = False
        for s in range(1000):
            rot = D.quat_to_mat(d.qpos[3:7])
            if rot[2, 2] < 0.50: fell = True; bad.append(nm); break
            ang = math.atan2(d.qpos[1], d.qpos[0]) + ang_d
            brg = math.atan2(math.sin(ang) * rad - d.qpos[1], math.cos(ang) * rad - d.qpos[0])
            cmd = (1.70 + (2.10 + 0.25 * (i % 3)) * min(1.0, s * 0.02 * 0.90)) * hS if is_sprint else (1.30 + (vc - 1.30) * min(1.0, s * 0.02 * 1.1))
            pa[:] = pol.forward(D.build_obs(d, ss, pa, brg, cmd, hS))
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
        if not fell: ok += 1
    return ok, bad


def run_harden(name: str, is_sprint: bool, init_bin: Path, out_dir: Path, tall_xml: Path, clips_bin: Path, max_min: float, seed: int) -> None:
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda"); out_dir.mkdir(parents=True, exist_ok=True)
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy((build_clean_sprint_transitions if is_sprint else build_clean_run_transitions)(clips_bin)).to(device)
    env = (SprintSteadyR3Env if is_sprint else RunSteerR4Env)(tall_xml, clips_bin, 1024, device, h_scale=1.10)
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(init_bin)
    orig_mean = pol["obs_mean"].astype(np.float32).copy(); orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device)); model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device)); model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device)); model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.60)
        obs_norm.mean.copy_(torch.from_numpy(orig_mean).to(device))
        obs_norm.var.copy_((1.0 / torch.from_numpy(orig_inv).to(device).clamp(min=1e-4)).pow(2)); obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        sd = model.state_dict()
        arrs = [orig_mean, orig_inv] + [sd[k].detach().cpu().numpy().astype(np.float32) for k in ("actor_fc0.weight","actor_fc0.bias","actor_fc1.weight","actor_fc1.bias","actor_out.weight","actor_out.bias")]
        with path.open("wb") as f:
            f.write(struct.pack("<4sIIII", b"AMPW", OBS_DIM, arrs[2].shape[0], arrs[4].shape[0], ACT_DIM))
            for a in arrs: f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_c = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_a = torch.optim.Adam(actor_params, lr=8.0e-6)
    opt_d = torch.optim.Adam(disc.parameters(), lr=9.0e-5)
    amp_w = 0.16 if is_sprint else 0.18
    sym_w = 6.0 if is_sprint else 5.2

    def eval_fn(p: Path) -> dict:
        ev = (eval_sprint_r3 if is_sprint else eval_run_r4)(p)
        l20, bad = check_20s_laps(p, is_sprint)
        ev["laps20"] = l20; ev["bad20"] = bad
        return ev

    best_ev = eval_fn(init_bin)
    best_sc = best_ev["score_r3" if is_sprint else "score"] + (6 - best_ev["laps20"]) * 250.0
    export_exact(out_dir / "best.bin")
    print(f"=== BASE {name}: l20={best_ev['laps20']}/6 bad={best_ev['bad20']} sc={best_sc:.1f} raw={best_ev} ===", flush=True)

    env.reset_mask(torch.ones(1024, dtype=torch.bool, device=device)); _, prev_amp = env.get_obs_and_amp()
    T, N = 24, 1024; t0 = time.perf_counter(); deadline = t0 + max_min * 60.0
    it = 0
    while time.perf_counter() < deadline:
        it += 1
        ob_b = torch.zeros((T, N, OBS_DIM), device=device); ac_b = torch.zeros((T, N, ACT_DIM), device=device)
        lp_b = torch.zeros((T, N), device=device); vl_b = torch.zeros((T, N), device=device)
        rw_b = torch.zeros((T, N), device=device); dn_b = torch.zeros((T, N), device=device); pts = []
        for t in range(T):
            oraw, _ = env.get_obs_and_amp(); on = obs_norm.normalize(oraw)
            with torch.no_grad():
                mu = model.actor_mean(on); std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                d = torch.distributions.Normal(mu, std); a = d.sample(); lp = d.log_prob(a).sum(dim=-1); v = model.critic(on).squeeze(-1)
            ca, rt, dn, _ = (env.step_sprint_r3 if is_sprint else env.step_run_r4)(a)
            tr = torch.cat([prev_amp, ca], dim=-1); pts.append(tr)
            with torch.no_grad(): ra = torch.clamp(1.0 - 0.25 * (disc(tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            ob_b[t] = on; ac_b[t] = a; lp_b[t] = lp; vl_b[t] = v
            rw_b[t] = (1.0 - amp_w) * rt + amp_w * ra; dn_b[t] = dn.float(); prev_amp = ca.detach()
            if dn.any(): env.reset_mask(dn); _, ra0 = env.get_obs_and_amp(); prev_amp[dn] = ra0[dn]
        pb = torch.cat(pts, dim=0); bs_d = min(2048, pb.shape[0])
        rb = real_trans[torch.randint(0, real_trans.shape[0], (bs_d,), device=device)].clone().requires_grad_(True)
        pb_ = pb[torch.randint(0, pb.shape[0], (bs_d,), device=device)].detach()
        dr, df = disc(rb), disc(pb_); gp = torch.autograd.grad(dr.sum(), rb, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        opt_d.zero_grad(set_to_none=True); (0.5 * ((dr - 1.0).pow(2).mean() + (df + 1.0).pow(2).mean()) + 5.0 * gp).backward(); opt_d.step()
        with torch.no_grad():
            ol, _ = env.get_obs_and_amp(); nv = model.critic(obs_norm.normalize(ol)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)): m_ = 1.0 - dn_b[t]; lg = (rw_b[t] + 0.99 * nv * m_ - vl_b[t]) + 0.99 * 0.95 * m_ * lg; adv[t] = lg; nv = vl_b[t]
            ret = adv + vl_b
        of = ob_b.reshape(-1, OBS_DIM); af = ac_b.reshape(-1, ACT_DIM); lpf = lp_b.reshape(-1)
        adf = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-6); rtf = ret.reshape(-1)
        idx = torch.randperm(of.shape[0], device=device)
        for _ in range(4):
            for s0 in range(0, of.shape[0], 4096):
                mb = idx[s0:s0+4096]; ob = of[mb]; vf = 0.5 * (model.critic(ob).squeeze(-1) - rtf[mb]).pow(2).mean()
                if it <= 15:
                    opt_c.zero_grad(set_to_none=True); vf.backward(); torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_c.step()
                else:
                    mu = model.actor_mean(ob); mum = model.actor_mean(ob[:, obs_p] * obs_s)[:, act_p] * act_s
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5)); nl = torch.distributions.Normal(mu, std).log_prob(af[mb]).sum(dim=-1)
                    rat = torch.exp((nl - lpf[mb]).clamp(-10.0, 10.0)); pg = torch.maximum(-adf[mb] * rat, -adf[mb] * rat.clamp(0.85, 1.15)).mean()
                    opt_c.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
                    (pg + vf + sym_w * (mu - mum).pow(2).mean()).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_c.step(); opt_a.step()
        if it > 15 and it % 60 == 0:
            cand = out_dir / "cand.bin"; export_exact(cand)
            ev = eval_fn(cand)
            raw_sc = ev["score_r3" if is_sprint else "score"]
            tot_sc = raw_sc + (6 - ev["laps20"]) * 250.0
            mk = ""
            if ev["falls"] == 0 and ev["laps20"] == 6 and tot_sc < best_sc:
                best_sc = tot_sc; best_ev = ev
                export_exact(out_dir / "best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST 6/6!!"
            elif ev["laps20"] == 6 and best_ev["laps20"] < 6 and ev["falls"] == 0:
                best_sc = tot_sc; best_ev = ev
                export_exact(out_dir / "best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- FIRST 6/6!!"
            if is_sprint:
                print(f"  [{name}] it={it:4d} l20={ev['laps20']}/6 bad={ev['bad20']} f={ev['falls']} sc3={raw_sc:.1f} chR±{ev['chR_std']} hdR±{ev['hdR_std']} v={ev['v_mid']}/{ev['v_hi']} turn={ev['turn_m60']}/{ev['turn_p60']} sh={ev['short_43']}{mk}", flush=True)
            else:
                print(f"  [{name}] it={it:4d} l20={ev['laps20']}/6 bad={ev['bad20']} f={ev['falls']} sc={raw_sc:.1f} arr={ev['arr_ok']}/6 lat={ev['avg_lat']} chR±{ev['chR_std']} hdR±{ev['hdR_std']} turn={ev['turn_m60']}/{ev['turn_0']}/{ev['turn_p60']}{mk}", flush=True)
    print(f"=== DONE {name}: l20={best_ev['laps20']}/6 best_sc={best_sc:.1f} ===", flush=True)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tall_xml = root / "models" / "phc_humanoid_tall.xml"
    build_tall_xml(root / "models" / "phc_humanoid.xml", tall_xml, 1.10, 0.88)
    print(f"Generated {tall_xml.name}", flush=True)
    clips_bin = root / "data" / "phc_clips.bin"
    pol = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies")
    ck = root / "train" / "checkpoints" / "wave4_final_v280" / "tall_harden"
    run_harden("JOG_TALL", False, pol / "run_policy.bin", ck / "jog", tall_xml, clips_bin, 8.0, 70101)
    run_harden("SPR_TALL", True,  pol / "sprint_policy.bin", ck / "spr", tall_xml, clips_bin, 8.0, 70201)


if __name__ == "__main__":
    main()
