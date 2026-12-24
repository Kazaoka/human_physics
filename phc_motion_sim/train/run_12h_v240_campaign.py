"""Autonomous 12-Hour Multi-Wave Adaptive Polish & Incremental XREA Deploy Campaign (v2.4.x).

Waves (wall-clock cap = 11.6h, leaves headroom inside 12h budget):
  Wave 1 (~3.5h): Active-Arm Reflexive Stumble (impact_r10a/b, recovery_r5a/b on 3-var exits, stop_r5a)
                  -> Immediate gate + auto-deploy PHYSHUMAN v2.4.0 (versionCode=46) to XREA!
  Wave 2 (~3.0h): Upright Athletic Running (run_r2a/b) + Walk CoT & Slow-Stroll Symmetry (walk_r8a/b)
                  -> Immediate gate + auto-deploy PHYSHUMAN v2.4.1 (versionCode=47) to XREA!
  Wave 3 (~2.5h): Self-Diagnosing Adaptive Polish — programmatically picks the highest remaining gaps
                  (e.g. subdued/crisp 50/50 recovery, impact shZ/reflex, run lean/Stocky, stop RUN braking, walk CoT)
                  -> Immediate gate + auto-deploy PHYSHUMAN v2.4.2 (versionCode=48) to XREA!
  Wave 4 (~2.0h): Heavy-Impact 1.85-1.90 m/s Hardening (impact_r11, recovery_r6) preserving reflex + calm arms
                  -> Immediate gate + auto-deploy PHYSHUMAN v2.4.3 (versionCode=49) to XREA!
  Wave 5 (if >=35m left): Final stop + run synergy pass on final bundle
                  -> Immediate gate + auto-deploy PHYSHUMAN v2.4.4 (versionCode=50) to XREA!

Strictly preserves zero-secret policy (reads XREA_FTP_PASS from env only), automatic rollback ablation
on FSM50 regression, and compact verified APKs (lib*.so ZIP_DEFLATED, resources.arsc ZIP_STORED, 16K align).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import ftplib
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

TRAIN_DIR = Path(__file__).resolve().parent
ROOT_DIR = Path(r"d:\human_physics")
DEMO_DIR = ROOT_DIR / "android_demo"
ASSETS_DIR = DEMO_DIR / "app" / "src" / "main" / "assets"
POL_DIR = ASSETS_DIR / "policies"
STAGE_DIR = DEMO_DIR / "apk_stage"
DIST_DIR = DEMO_DIR / "dist"
WEB_DIR = DIST_DIR / "web" / "app" / "physhuman"
DATA_DIR = ROOT_DIR / "phc_motion_sim" / "data"
LEGACY_EXITS = DATA_DIR / "getup_exit_states.npz"

WORK_DIR = TRAIN_DIR / "checkpoints" / "polish_12h_v240"
PROMO_DIR = WORK_DIR / "promoted"
BASE_DIR = WORK_DIR / "baseline"
LOG_FILE = WORK_DIR / "campaign_log.txt"
STATE_FILE = WORK_DIR / "campaign_state.json"
REPORT_FILE = WORK_DIR / "PROMOTION_REPORT.md"
DEPLOY_HIST_FILE = WORK_DIR / "XREA_DEPLOY_HISTORY.json"

BUILD_TOOLS = Path(r"C:\Users\hkaza\AppData\Local\Android\Sdk\build-tools\37.0.0")
ANDROID_JAR = Path(r"C:\Users\hkaza\AppData\Local\Android\Sdk\platforms\android-36\android.jar")
KEYSTORE = Path(r"C:\Users\hkaza\.android\debug.keystore")
MANIFEST_XML = STAGE_DIR / "AndroidManifest.xml"
V220_APK = DIST_DIR / "PHYSHUMAN_v220.apk"
SO_V230 = STAGE_DIR / "libhuman_physics_demo_v230.so"
SO_MUJOCO = STAGE_DIR / "libmujoco_stripped.so"
JAVA_HOME = r"C:\Program Files\Android\Android Studio\jbr"

PY = sys.executable

if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))


def md5_of(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest().upper()[:12]


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_state(st: dict) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")


def run_with_oom_fallback(cmd: list[str], nworld_flag: str, tag: str, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for nw in ("1024", "512"):
        c = list(cmd)
        if nworld_flag in c:
            c[c.index(nworld_flag) + 1] = nw
        log(f"RUN [{tag}] nworld={nw} -> {log_path.name}")
        with log_path.open("w", encoding="utf-8") as lf:
            rc = subprocess.call(c, cwd=str(TRAIN_DIR), stdout=lf, stderr=subprocess.STDOUT)
        if rc == 0:
            return 0
        txt = log_path.read_text(encoding="utf-8", errors="ignore")
        if ("out of memory" in txt.lower() or "oom" in txt.lower() or "cuda error" in txt.lower()) and nw == "1024":
            log(f"  [OOM] {tag} failed @ 1024, retrying 512...")
            time.sleep(5.0)
            continue
        log(f"  [FAIL] {tag} rc={rc}")
        return rc
    return 1


def collect_3var_exits(pdir: Path, out_npz: Path) -> int:
    import mujoco
    import numpy as np
    from eval_getup_recovery import load_getw
    from train_getup_style_gpu import AUDIT_POSES, build_getup_style_obs_np
    SCRATCH_DIR = Path(r"C:\Users\hkaza\.gemini\antigravity\brain\0602217d-9f96-43e6-8920-0b1d4c25c45b\scratch")
    if str(SCRATCH_DIR) not in sys.path:
        sys.path.insert(0, str(SCRATCH_DIR))
    import benchmark_app_v162 as B
    m = B.M
    qps, qvs = [], []
    if LEGACY_EXITS.exists():
        leg = np.load(str(LEGACY_EXITS))
        qps.append(leg["qpos"]); qvs.append(leg["qvel"])
    new_qps, new_qvs = [], []
    for gname in ("getup_policy.bin", "getup_policy_crisp.bin", "getup_policy_subdued.bin"):
        gp = pdir / gname
        if not gp.exists(): continue
        gpol = B.BinPolicy(str(gp))
        for _, pit, rol, z0 in AUDIT_POSES:
            for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
                d.qpos[2] = z0
                d.qpos[3:7] = B.quat_mul(B.quat_from_axis_angle([0, 0, 1], yaw),
                                         B.quat_mul(B.quat_from_axis_angle([0, 1, 0], pit),
                                                    B.quat_from_axis_angle([1, 0, 0], rol)))
                mujoco.mj_forward(m, d)
                pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
                for _ in range(380):
                    mt = B.get_metrics(d)
                    if mt["upZ"] > 0.86 and mt["pz"] > 0.82:
                        new_qps.append(d.qpos.copy().astype(np.float32))
                        new_qvs.append(d.qvel.copy().astype(np.float32))
                        break
                    pa[:] = gpol.forward(build_getup_style_obs_np(d, B.SITE_IDS, pa, yaw, 0.0, 0.0))
                    for _ in range(4):
                        fa += 0.125 * (pa - fa); d.ctrl[:] = fa * B.ACT_SCALE; mujoco.mj_step(m, d)
    if new_qps:
        qps.append(np.stack(new_qps)); qvs.append(np.stack(new_qvs))
    all_qp = np.concatenate(qps, axis=0); all_qv = np.concatenate(qvs, axis=0)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_npz), qpos=all_qp, qvel=all_qv)
    log(f"Collected {len(new_qps)} 3-variant exits -> total {len(all_qp)} saved to {out_npz.name}")
    return len(all_qp)


def eval_fsm_3var(pdir: Path) -> dict:
    from eval_master_bundle import run_50_trial_v172
    out = {}
    for key, fn in (("calm", "getup_policy.bin"), ("crisp", "getup_policy_crisp.bin"), ("subdued", "getup_policy_subdued.bin")):
        out[key] = run_50_trial_v172(dict(
            getup=pdir / fn, amp=pdir / "amp_policy.bin",
            recovery=pdir / "recovery_policy.bin", impact=pdir / "impact_policy.bin",
            stop=pdir / "stop_policy.bin",
        ))
    return out


def eval_all_metrics(pdir: Path, exits_npz: Path) -> dict:
    import mujoco
    from eval_amp import KEYPOINT_SITES
    from train_stumble_reflex_arms_gpu import eval_reflex_arms
    from train_run_upright_v2_gpu import eval_run_v240
    from train_stop_natural_gpu import eval_stop_v230
    from train_walk_economy_r8_gpu import eval_walk_r8
    xml_path = ROOT_DIR / "phc_motion_sim" / "models" / "phc_humanoid.xml"
    mjm = mujoco.MjModel.from_xml_path(str(xml_path)); mjd = mujoco.MjData(mjm)
    sids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    return dict(
        impact=eval_reflex_arms(pdir / "impact_policy.bin", "impact", exits_npz, check_fsm=False),
        recovery=eval_reflex_arms(pdir / "recovery_policy.bin", "recovery", exits_npz, check_fsm=False),
        stop=eval_stop_v230(pdir / "stop_policy.bin", pdir / "amp_policy.bin", pdir / "run_policy.bin"),
        run=eval_run_v240(pdir / "run_policy.bin"),
        walk=eval_walk_r8(mjm, mjd, sids, pdir / "amp_policy.bin"),
    )


def build_and_deploy_wave(ver_name: str, ver_code: int, summary_bullets: list[str], st: dict,
                          base_fsm3: dict, exits_npz: Path) -> dict | None:
    """Verifies 3-variant FSM50 (with rollback!), builds compact APK, updates index.html & uploads to XREA."""
    fsm3 = eval_fsm_3var(PROMO_DIR)
    log(f"  [DEPLOY-CHECK v{ver_name}] calm={fsm3['calm']['total']}/{fsm3['calm']['total_rf']} "
        f"crisp={fsm3['crisp']['total']}/{fsm3['crisp']['total_rf']} "
        f"subdued={fsm3['subdued']['total']}/{fsm3['subdued']['total_rf']}")

    # Strict never-regress guard on calm (50/50 rf=0 required!), and crisp/subdued >= baseline!
    def ok3(f):
        return (f["calm"]["total"] >= 50 and f["calm"]["total_rf"] == 0
                and f["crisp"]["total"] >= base_fsm3["crisp"]["total"]
                and f["subdued"]["total"] >= base_fsm3["subdued"]["total"])
    if not ok3(fsm3):
        log(f"  [DEPLOY-HOLD v{ver_name}] FSM50 regression detected; holding XREA deploy!")
        return None

    # Copy promoted policies into app assets (keep *_v230_bak.bin once!)
    for k, fn in (("impact","impact_policy.bin"), ("recovery","recovery_policy.bin"),
                  ("stop","stop_policy.bin"), ("run","run_policy.bin"), ("amp","amp_policy.bin")):
        bak = POL_DIR / fn.replace(".bin", "_v230_bak.bin")
        if not bak.exists():
            shutil.copy2(POL_DIR / fn, bak)
        shutil.copy2(PROMO_DIR / fn, POL_DIR / fn)

    # Build compact verified APK (lib*.so ZIP_DEFLATED, resources.arsc ZIP_STORED!)
    tag = ver_name.replace(".", "")
    base_apk = STAGE_DIR / f"base_v{tag}.apk"
    unsigned_apk = STAGE_DIR / f"unsigned_v{tag}.apk"
    aligned_apk = STAGE_DIR / f"aligned_v{tag}.apk"
    out_apk = DIST_DIR / f"PHYSHUMAN_v{tag}.apk"
    aapt2 = BUILD_TOOLS / "aapt2.exe"; zipalign = BUILD_TOOLS / "zipalign.exe"; apksigner = BUILD_TOOLS / "apksigner.bat"
    env_j = dict(os.environ); env_j["JAVA_HOME"] = JAVA_HOME

    subprocess.check_call([
        str(aapt2), "link", "-o", str(base_apk), "-I", str(ANDROID_JAR),
        "--manifest", str(MANIFEST_XML),
        "--min-sdk-version", "29", "--target-sdk-version", "35",
        "--version-code", str(ver_code), "--version-name", ver_name, "--auto-add-overlay",
    ])
    if unsigned_apk.exists(): unsigned_apk.unlink()
    with zipfile.ZipFile(base_apk, "r") as zin, zipfile.ZipFile(unsigned_apk, "w") as zout:
        for info in zin.infolist():
            zi = zipfile.ZipInfo(info.filename)
            zi.compress_type = zipfile.ZIP_STORED if info.filename == "resources.arsc" else zipfile.ZIP_DEFLATED
            zout.writestr(zi, zin.read(info.filename))
        for src, arc in ((SO_V230, "lib/arm64-v8a/libhuman_physics_demo.so"),
                         (SO_MUJOCO, "lib/arm64-v8a/libmujoco.so")):
            zi = zipfile.ZipInfo(arc); zi.compress_type = zipfile.ZIP_DEFLATED
            zout.writestr(zi, src.read_bytes())
        for f in sorted(ASSETS_DIR.rglob("*")):
            if not f.is_file() or f.name.endswith("_bak.bin"): continue
            zi = zipfile.ZipInfo(f"assets/{f.relative_to(ASSETS_DIR).as_posix()}")
            zi.compress_type = zipfile.ZIP_DEFLATED
            zout.writestr(zi, f.read_bytes())

    with zipfile.ZipFile(V220_APK, "r") as z220, zipfile.ZipFile(unsigned_apk, "r") as znew:
        miss = sorted({n for n in z220.namelist() if not n.startswith("META-INF/")} - set(znew.namelist()))
        assert not miss, f"MISSING_VS_V220: {miss}"
        assert znew.getinfo("resources.arsc").compress_type == zipfile.ZIP_STORED

    if aligned_apk.exists(): aligned_apk.unlink()
    subprocess.check_call([str(zipalign), "-f", "-P", "16", "4", str(unsigned_apk), str(aligned_apk)])
    subprocess.check_call([str(zipalign), "-c", "-P", "16", "4", str(aligned_apk)])
    if out_apk.exists(): out_apk.unlink()
    subprocess.check_call([
        str(apksigner), "sign", "--ks", str(KEYSTORE),
        "--ks-pass", "pass:android", "--key-pass", "pass:android",
        "--ks-key-alias", "androiddebugkey", "--out", str(out_apk), str(aligned_apk),
    ], env=env_j)
    subprocess.check_call([str(apksigner), "verify", "--min-sdk-version", "29", str(out_apk)], env=env_j)
    sz = out_apk.stat().st_size; mb = round(sz / (1024 * 1024), 1)
    shutil.copy2(out_apk, WEB_DIR / "PHYSHUMAN.apk")

    # Update index.html cleanly (replacing previous meta line & prepending v2.4.x block!)
    idx_p = WEB_DIR / "index.html"
    txt = idx_p.read_text(encoding="utf-8")
    import re
    txt = re.sub(r"バージョン: v[0-9.]+ / ファイル: PHYSHUMAN\.apk（約 [0-9.]+ MB）",
                 f"バージョン: v{ver_name} / ファイル: PHYSHUMAN.apk（約 {mb:.1f} MB）", txt)
    txt = re.sub(r"<h2>アプリの特徴（v[0-9.]+ 更新内容）</h2>",
                 f"<h2>アプリの特徴（v{ver_name} 更新内容）</h2>", txt)
    bullets_html = "\n".join(f"            <li>{b}</li>" for b in summary_bullets)
    block = (
        f'        <li><strong>v{ver_name} 自律研磨アップデート（{datetime.now().strftime("%H:%M")} 更新）：</strong>\n'
        f'          <ul>\n{bullets_html}\n          </ul>\n        </li>\n'
    )
    anchor_m = re.search(r'      <ul>\n        <li><strong>アニメーションデータ完全ゼロ：</strong>[^\n]*\n', txt)
    if anchor_m:
        # Remove any previous v2.4.x block so HTML stays clean and readable!
        txt = re.sub(r'        <li><strong>v2\.4\.[0-9]+ 自律研磨アップデート.*?        </li>\n', '', txt, flags=re.S)
        txt = txt[:anchor_m.end()] + block + txt[anchor_m.end():]
    idx_p.write_text(txt, encoding="utf-8")

    # Upload to XREA with byte-size verification!
    pw = os.environ.get("XREA_FTP_PASS", "")
    up = {"uploaded": False}
    if pw:
        with ftplib.FTP("s601.xrea.com", timeout=120) as ftp:
            ftp.login("kazakaza", pw); ftp.set_pasv(True)
            ftp.cwd("/public_html/app/physhuman")
            files = {}
            for lp, rn in ((WEB_DIR / "PHYSHUMAN.apk", "PHYSHUMAN.apk"), (idx_p, "index.html")):
                lsz = lp.stat().st_size
                with lp.open("rb") as f:
                    ftp.storbinary(f"STOR {rn}", f, blocksize=65536)
                rsz = ftp.size(rn)
                files[rn] = dict(local=lsz, remote=rsz, match=(rsz == lsz))
                log(f"  XREA v{ver_name} STOR {rn}: {lsz:,} -> {rsz:,} match={rsz==lsz}")
            up = dict(uploaded=all(v["match"] for v in files.values()), files=files)
    else:
        log("  [XREA-SKIP] XREA_FTP_PASS not set.")

    rec = dict(version=ver_name, code=ver_code, time=datetime.now().isoformat(), bytes=sz, mb=mb,
               fsm3={k: dict(total=v["total"], rf=v["total_rf"]) for k, v in fsm3.items()},
               upload=up, bullets=summary_bullets)
    hist = json.loads(DEPLOY_HIST_FILE.read_text(encoding="utf-8")) if DEPLOY_HIST_FILE.exists() else []
    hist.append(rec)
    DEPLOY_HIST_FILE.write_text(json.dumps(hist, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"  >>> DEPLOYED v{ver_name} (code={ver_code}, {mb:.1f} MB, XREA={up['uploaded']})!")
    return rec


def try_promote_reflex(mode: str, cand_bin: Path, ev: dict, cur_best_sc: tuple,
                       base_fsm3: dict, st: dict, tag: str) -> tuple[bool, tuple]:
    from train_stumble_reflex_arms_gpu import score_reflex
    sc = score_reflex(mode, ev)
    if sc <= cur_best_sc:
        return False, cur_best_sc
    fn = "impact_policy.bin" if mode == "impact" else "recovery_policy.bin"
    bak = WORK_DIR / f"_bak_{fn}"
    shutil.copy2(PROMO_DIR / fn, bak)
    shutil.copy2(cand_bin, PROMO_DIR / fn)
    fsm3 = eval_fsm_3var(PROMO_DIR)
    ok = (fsm3["calm"]["total"] >= 50 and fsm3["calm"]["total_rf"] == 0
          and fsm3["crisp"]["total"] >= base_fsm3["crisp"]["total"]
          and fsm3["subdued"]["total"] >= base_fsm3["subdued"]["total"])
    if ok:
        if bak.exists(): bak.unlink()
        st["tracks"][mode].update(best_md5=md5_of(PROMO_DIR / fn), promoted=True,
                                  note=f"{tag}: early={ev['early_sy']}/{ev['early_sx']}d fr={ev['early_fr']} dir={ev['dir_ok']} late=x{ev['late_cross']}%/z{ev['late_shz']}d fsm={fsm3['calm']['total']}/{fsm3['crisp']['total']}/{fsm3['subdued']['total']}")
        save_state(st)
        log(f"  >>> PROMOTED {fn} ({tag}) | fsm3={fsm3['calm']['total']}/{fsm3['crisp']['total']}/{fsm3['subdued']['total']}!")
        return True, sc
    else:
        shutil.copy2(bak, PROMO_DIR / fn); bak.unlink()
        log(f"  [REJECT-FSM3] {fn} ({tag}) fsm3={fsm3['calm']['total']}/{fsm3['crisp']['total']}/{fsm3['subdued']['total']} (kept prev)")
        return False, cur_best_sc


def write_report(st: dict, base_m: dict, final_m: dict, base_f: dict, final_f: dict, elapsed_h: float) -> None:
    hist = json.loads(DEPLOY_HIST_FILE.read_text(encoding="utf-8")) if DEPLOY_HIST_FILE.exists() else []
    lines = [
        "# PHYSHUMAN v2.4.x — 12-Hour Multi-Wave Adaptive Polish Report",
        "",
        f"- **Finished**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Elapsed**: `{elapsed_h:.2f} h`",
        f"- **Incremental XREA Deploys**: `{len(hist)}`",
        "",
        "## Metrics (v2.3.0 Baseline -> Final)",
        "",
        "| Policy | Baseline v2.3.0 | Final | Promoted |",
        "|---|---|---|---|",
        f"| `impact_policy.bin` | `early={base_m['impact']['early_sy']}/{base_m['impact']['early_sx']}d fr={base_m['impact']['early_fr']} dir={base_m['impact']['dir_ok']} late=x{base_m['impact']['late_cross']}%/z{base_m['impact']['late_shz']}d` | `early={final_m['impact']['early_sy']}/{final_m['impact']['early_sx']}d fr={final_m['impact']['early_fr']} dir={final_m['impact']['dir_ok']} late=x{final_m['impact']['late_cross']}%/z{final_m['impact']['late_shz']}d` | `{st['tracks']['impact']['promoted']}` |",
        f"| `recovery_policy.bin` | `early={base_m['recovery']['early_sy']}/{base_m['recovery']['early_sx']}d fr={base_m['recovery']['early_fr']} dir={base_m['recovery']['dir_ok']} late=x{base_m['recovery']['late_cross']}% ex_x={base_m['recovery']['ex_cross']}%` | `early={final_m['recovery']['early_sy']}/{final_m['recovery']['early_sx']}d fr={final_m['recovery']['early_fr']} dir={final_m['recovery']['dir_ok']} late=x{final_m['recovery']['late_cross']}% ex_x={final_m['recovery']['ex_cross']}%` | `{st['tracks']['recovery']['promoted']}` |",
        f"| `stop_policy.bin` | `sc={base_m['stop']['score']} stp={base_m['stop']['mean_steps']} r22={base_m['stop']['r22_steps']} shZ={base_m['stop']['shz_abs']}d` | `sc={final_m['stop']['score']} stp={final_m['stop']['mean_steps']} r22={final_m['stop']['r22_steps']} shZ={final_m['stop']['shz_abs']}d` | `{st['tracks']['stop']['promoted']}` |",
        f"| `run_policy.bin` | `sc24={base_m['run']['score_v240']} cp={base_m['run']['cp_hi']}d spE={base_m['run']['spd_err']} stHS={base_m['run']['stocky_hs']}d` | `sc24={final_m['run']['score_v240']} cp={final_m['run']['cp_hi']}d spE={final_m['run']['spd_err']} stHS={final_m['run']['stocky_hs']}d` | `{st['tracks']['run']['promoted']}` |",
        f"| `amp_policy.bin` | `scR8={base_m['walk']['score_r8']} cot={base_m['walk']['cot']} slA={base_m['walk']['sl_asym']}%` | `scR8={final_m['walk']['score_r8']} cot={final_m['walk']['cot']} slA={final_m['walk']['sl_asym']}%` | `{st['tracks']['amp']['promoted']}` |",
        "",
        "## 3-Variant FSM50",
        f"- **Baseline v2.3.0**: `calm={base_f['calm']['total']}/{base_f['calm']['total_rf']}, crisp={base_f['crisp']['total']}/{base_f['crisp']['total_rf']}, subdued={base_f['subdued']['total']}/{base_f['subdued']['total_rf']}`",
        f"- **Final**: `calm={final_f['calm']['total']}/{final_f['calm']['total_rf']}, crisp={final_f['crisp']['total']}/{final_f['crisp']['total_rf']}, subdued={final_f['subdued']['total']}/{final_f['subdued']['total_rf']}`",
        "",
        "## Deployed Releases",
        *[f"- `v{h['version']}` (code={h['code']}, `{h['mb']} MB`, XREA=`{h['upload']['uploaded']}`): {h['bullets']}" for h in hist],
    ]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=11.6)
    args = ap.parse_args()

    t0 = time.perf_counter()
    deadline = t0 + args.max_hours * 3600.0
    def rem_min() -> float:
        return max(0.0, (deadline - time.perf_counter()) / 60.0)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    PROMO_DIR.mkdir(parents=True, exist_ok=True)
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE.write_text("", encoding="utf-8")
    DEPLOY_HIST_FILE.write_text("[]", encoding="utf-8")

    log(f"=== PHYSHUMAN v2.4.x 12H MULTI-WAVE CAMPAIGN START (cap={args.max_hours:.2f}h, ETA={(datetime.now()+timedelta(hours=args.max_hours)).strftime('%Y-%m-%d %H:%M')}) ===")

    pol_names = ["amp_policy.bin", "run_policy.bin", "stop_policy.bin", "recovery_policy.bin",
                 "impact_policy.bin", "getup_policy.bin", "getup_policy_crisp.bin", "getup_policy_subdued.bin"]
    for nm in pol_names:
        shutil.copy2(POL_DIR / nm, BASE_DIR / nm)
        shutil.copy2(POL_DIR / nm, PROMO_DIR / nm)

    exits_3v = WORK_DIR / "merged_3var_exits.npz"
    collect_3var_exits(BASE_DIR, exits_3v)

    from train_stumble_reflex_arms_gpu import score_reflex
    from train_stop_natural_gpu import collect_handoff_bank

    base_f = eval_fsm_3var(BASE_DIR)
    base_m = eval_all_metrics(BASE_DIR, exits_3v)
    (WORK_DIR / "baseline_metrics.json").write_text(json.dumps(dict(fsm3=base_f, metrics=base_m), indent=2), encoding="utf-8")

    log(f"  BASE fsm3: calm={base_f['calm']['total']}/{base_f['calm']['total_rf']} crisp={base_f['crisp']['total']} subdued={base_f['subdued']['total']}")
    log(f"  BASE imp:  early={base_m['impact']['early_sy']}/{base_m['impact']['early_sx']}d fr={base_m['impact']['early_fr']} dir={base_m['impact']['dir_ok']} late=x{base_m['impact']['late_cross']}%/z{base_m['impact']['late_shz']}d")
    log(f"  BASE rec:  early={base_m['recovery']['early_sy']}/{base_m['recovery']['early_sx']}d fr={base_m['recovery']['early_fr']} dir={base_m['recovery']['dir_ok']} late=x{base_m['recovery']['late_cross']}% ex_x={base_m['recovery']['ex_cross']}%")
    log(f"  BASE stop: sc={base_m['stop']['score']} stp={base_m['stop']['mean_steps']} r22={base_m['stop']['r22_steps']} shZ={base_m['stop']['shz_abs']}d")
    log(f"  BASE run:  sc24={base_m['run']['score_v240']} cp={base_m['run']['cp_hi']}d spE={base_m['run']['spd_err']} stHS={base_m['run']['stocky_hs']}d")
    log(f"  BASE walk: scR8={base_m['walk']['score_r8']} cot={base_m['walk']['cot']} slA={base_m['walk']['sl_asym']}% slow={base_m['walk'].get('slow')}")

    st = {
        "started": datetime.now().isoformat(),
        "tracks": {k: {"base_md5": md5_of(BASE_DIR / fn), "best_md5": md5_of(BASE_DIR / fn), "promoted": False, "note": ""}
                   for k, fn in [("impact","impact_policy.bin"),("recovery","recovery_policy.bin"),
                                 ("stop","stop_policy.bin"),("run","run_policy.bin"),("amp","amp_policy.bin")]},
    }
    save_state(st)

    imp_best_sc = score_reflex("impact", base_m["impact"])
    rec_best_sc = score_reflex("recovery", base_m["recovery"])
    stp_best_sc = float(base_m["stop"]["score"])
    run_best_sc = float(base_m["run"]["score_v240"])
    wlk_best_sc = float(base_m["walk"]["score_r8"])
    next_ver_minor = 0  # v2.4.0 (46), v2.4.1 (47), ...
    cur_f = base_f

    # =========================================================================
    # WAVE 1: Active-Arm Reflexive Stumble (impact + recovery 3-var + stop)
    # =========================================================================
    log("=== WAVE 1: Active-Arm Reflexive Stumble & 3-Variant Recovery ===")
    w1_changed = []
    # 1A: impact_policy.bin
    for tag, cap_m, steps, lr, rw, cw, sw, kmax, seed in [
        ("r10a", 55.0, 80_000_000, "2.4e-5", "0.52", "0.48", "1.2", "1.65", 10101),
        ("r10b", 48.0, 75_000_000, "1.6e-5", "0.62", "0.52", "1.5", "1.70", 10102),
    ]:
        if rem_min() < 35.0: break
        odir = WORK_DIR / f"impact_{tag}"
        rc = run_with_oom_fallback([
            PY, str(TRAIN_DIR / "train_stumble_reflex_arms_gpu.py"), "--mode", "impact",
            "--init-bin", str(PROMO_DIR / "impact_policy.bin"), "--getup-exits", str(exits_3v),
            "--out-dir", str(odir), "--nworld", "1024", "--total-steps", str(steps),
            "--lr", lr, "--reflex-w", rw, "--calm-w", cw, "--sym-w", sw, "--kick-max", kmax,
            "--max-minutes", f"{min(cap_m, rem_min()-25):.1f}", "--eval-every", "120", "--seed", str(seed),
        ], "--nworld", f"impact_{tag}", odir / "train.log")
        mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            log(f"  [IMP {tag}] early={ev['early_sy']}/{ev['early_sx']}d fr={ev['early_fr']} dir={ev['dir_ok']} late=x{ev['late_cross']}%/b{ev['late_b55']}%/z{ev['late_shz']}d")
            ok_p, imp_best_sc = try_promote_reflex("impact", wb, ev, imp_best_sc, base_f, st, tag)
            if ok_p and "impact" not in w1_changed: w1_changed.append("impact")

    # 1B: recovery_policy.bin (on 3-variant merged exits!)
    for tag, cap_m, steps, lr, rw, cw, sw, ef, seed in [
        ("r5a", 60.0, 85_000_000, "2.5e-5", "0.52", "0.46", "1.2", "0.62", 10201),
        ("r5b", 52.0, 80_000_000, "1.6e-5", "0.62", "0.50", "1.5", "0.66", 10202),
    ]:
        if rem_min() < 35.0: break
        odir = WORK_DIR / f"recovery_{tag}"
        rc = run_with_oom_fallback([
            PY, str(TRAIN_DIR / "train_stumble_reflex_arms_gpu.py"), "--mode", "recovery",
            "--init-bin", str(PROMO_DIR / "recovery_policy.bin"), "--getup-exits", str(exits_3v),
            "--out-dir", str(odir), "--nworld", "1024", "--total-steps", str(steps),
            "--lr", lr, "--reflex-w", rw, "--calm-w", cw, "--sym-w", sw, "--exit-frac", ef,
            "--kick-max", "1.65", "--max-minutes", f"{min(cap_m, rem_min()-25):.1f}",
            "--eval-every", "120", "--seed", str(seed),
        ], "--nworld", f"recovery_{tag}", odir / "train.log")
        mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            log(f"  [REC {tag}] ex={ev['ex_surv']}/{ev['ex_n']} kk={ev['kick_surv']}/32 early={ev['early_sy']}/{ev['early_sx']}d fr={ev['early_fr']} dir={ev['dir_ok']} late=x{ev['late_cross']}% ex_x={ev['ex_cross']}%")
            ok_p, rec_best_sc = try_promote_reflex("recovery", wb, ev, rec_best_sc, base_f, st, tag)
            if ok_p and "recovery" not in w1_changed: w1_changed.append("recovery")

    if w1_changed:
        cur_f = eval_fsm_3var(PROMO_DIR)
        bullets = [
            f"<strong>よろけ時の能動的アーム反射（{', '.join(w1_changed)}）：</strong> 衝撃・よろけ初動（0.0–0.7s）で進行方向に応じた腕のカウンタピッチ・側方アウトリガー展開を学習し、収束後は自然に下ろす姿勢（交差・ねじれ低減）を両立。",
            f"<strong>3バリアント起き上がり結合 FSM50：</strong> calm={cur_f['calm']['total']}/50・crisp={cur_f['crisp']['total']}/50・subdued={cur_f['subdued']['total']}/50 を維持。",
        ]
        build_and_deploy_wave(f"2.4.{next_ver_minor}", 46 + next_ver_minor, bullets, st, base_f, exits_3v)
        next_ver_minor += 1

    # =========================================================================
    # WAVE 2: Upright Athletic Running + Walk Economy & Slow-Stroll Symmetry
    # =========================================================================
    log("=== WAVE 2: Upright Running & Walk Economy / Slow-Stroll Symmetry ===")
    w2_changed = []
    for tag, cap_m, steps, lr, sw, aw, seed in [
        ("r2a", 55.0, 80_000_000, "2.0e-5", "3.6", "0.14", 11101),
        ("r2b", 48.0, 75_000_000, "1.3e-5", "4.0", "0.12", 11102),
    ]:
        if rem_min() < 35.0: break
        odir = WORK_DIR / f"run_{tag}"
        rc = run_with_oom_fallback([
            PY, str(TRAIN_DIR / "train_run_upright_v2_gpu.py"),
            "--init-bin", str(PROMO_DIR / "run_policy.bin"), "--out-dir", str(odir),
            "--nworld", "1024", "--total-steps", str(steps),
            "--lr", lr, "--sym-w", sw, "--amp-w", aw,
            "--max-minutes", f"{min(cap_m, rem_min()-22):.1f}", "--eval-every", "140", "--seed", str(seed),
        ], "--nworld", f"run_{tag}", odir / "train.log")
        mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            log(f"  [RUN {tag}] sc24={ev['score_v240']} cp={ev.get('cp_hi')}d spE={ev.get('spd_err')} stHS={ev.get('stocky_hs')}d cross={ev.get('cross_max')}%")
            if ev["ok"] and ev["cross_max"] == 0.0 and ev["b85_max"] == 0.0 and ev["score_v240"] < run_best_sc:
                run_best_sc = ev["score_v240"]
                shutil.copy2(wb, PROMO_DIR / "run_policy.bin")
                st["tracks"]["run"].update(best_md5=md5_of(wb), promoted=True, note=f"{tag}: sc24={ev['score_v240']} cp={ev.get('cp_hi')}d spE={ev.get('spd_err')}")
                save_state(st)
                if "run" not in w2_changed: w2_changed.append("run")

    for tag, cap_m, steps, lr, sw, cpw, seed in [
        ("r8a", 50.0, 75_000_000, "1.6e-5", "4.5", "0.045", 12101),
        ("r8b", 45.0, 70_000_000, "1.1e-5", "4.8", "0.060", 12102),
    ]:
        if rem_min() < 35.0: break
        odir = WORK_DIR / f"walk_{tag}"
        rc = run_with_oom_fallback([
            PY, str(TRAIN_DIR / "train_walk_economy_r8_gpu.py"),
            "--init-bin", str(PROMO_DIR / "amp_policy.bin"), "--out-dir", str(odir),
            "--nworld", "1024", "--total-steps", str(steps),
            "--lr", lr, "--sym-w", sw, "--cot-pen-w", cpw,
            "--max-minutes", f"{min(cap_m, rem_min()-22):.1f}", "--eval-every", "140", "--seed", str(seed),
        ], "--nworld", f"walk_{tag}", odir / "train.log")
        mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            log(f"  [WALK {tag}] scR8={ev['score_r8']} cot={ev.get('cot')} slA={ev.get('sl_asym')}% stA={ev.get('st_asym')}% slow={ev.get('slow')}")
            if ev.get("ok") and ev.get("ok_r7") and ev["score_r8"] < wlk_best_sc:
                bak = WORK_DIR / "_bak_amp.bin"; shutil.copy2(PROMO_DIR / "amp_policy.bin", bak)
                shutil.copy2(wb, PROMO_DIR / "amp_policy.bin")
                tf = eval_fsm_3var(PROMO_DIR)
                if tf["calm"]["total"] >= 50 and tf["calm"]["total_rf"] == 0:
                    wlk_best_sc = ev["score_r8"]; bak.unlink()
                    st["tracks"]["amp"].update(best_md5=md5_of(wb), promoted=True, note=f"{tag}: scR8={ev['score_r8']} cot={ev.get('cot')}")
                    save_state(st)
                    if "walk" not in w2_changed: w2_changed.append("walk")
                else:
                    shutil.copy2(bak, PROMO_DIR / "amp_policy.bin"); bak.unlink()
                    log(f"  [REJECT-FSM] walk {tag} calm={tf['calm']['total']}/{tf['calm']['total_rf']}")

    if w2_changed:
        cur_f = eval_fsm_3var(PROMO_DIR)
        bullets = [
            f"<strong>走行・歩行の第2波研磨（{', '.join(w2_changed)}）：</strong> 走行の前傾角・速度追従・Stocky体型安定性を引き締め、低速歩行の左右対称性とエネルギー効率（CoT）をさらに改善。",
            f"<strong>3バリアント FSM50 確認：</strong> calm={cur_f['calm']['total']}/50・crisp={cur_f['crisp']['total']}/50・subdued={cur_f['subdued']['total']}/50。",
        ]
        build_and_deploy_wave(f"2.4.{next_ver_minor}", 46 + next_ver_minor, bullets, st, base_f, exits_3v)
        next_ver_minor += 1

    # =========================================================================
    # WAVE 3: Self-Diagnosing Adaptive Polish + Refreshed Stop Handoff Bank!
    # =========================================================================
    log("=== WAVE 3: Adaptive Gap-Directed Deep Polish ===")
    w3_changed = []
    mid_m = eval_all_metrics(PROMO_DIR, exits_3v)
    mid_f = eval_fsm_3var(PROMO_DIR)
    log(f"  [MID-DIAG] imp_early={mid_m['impact']['early_sy']}/{mid_m['impact']['early_sx']}d imp_z={mid_m['impact']['late_shz']}d "
        f"rec_early={mid_m['recovery']['early_sy']}/{mid_m['recovery']['early_sx']}d sub_fsm={mid_f['subdued']['total']} crisp_fsm={mid_f['crisp']['total']} "
        f"stp={mid_m['stop']['mean_steps']}/{mid_m['stop']['r22_steps']} run_cp={mid_m['run']['cp_hi']}d walk_cot={mid_m['walk']['cot']}")

    # 3A: Refreshed stop_policy with Wave 2 run+walk handoff bank!
    if rem_min() >= 45.0:
        bank_w3 = WORK_DIR / "stop_handoff_w3.npz"
        collect_handoff_bank(PROMO_DIR / "amp_policy.bin", PROMO_DIR / "run_policy.bin", bank_w3)
        for tag, cap_m, steps, lr, seed in [("r5a", 55.0, 80_000_000, "2.2e-5", 13101), ("r5b", 48.0, 70_000_000, "1.4e-5", 13102)]:
            if rem_min() < 35.0: break
            odir = WORK_DIR / f"stop_{tag}"
            rc = run_with_oom_fallback([
                PY, str(TRAIN_DIR / "train_stop_natural_gpu.py"),
                "--init-bin", str(PROMO_DIR / "stop_policy.bin"),
                "--walk-bin", str(PROMO_DIR / "amp_policy.bin"),
                "--run-bin", str(PROMO_DIR / "run_policy.bin"),
                "--bank-npz", str(bank_w3), "--out-dir", str(odir),
                "--nworld", "1024", "--total-steps", str(steps),
                "--lr", lr, "--sym-w", "1.8", "--amp-w", "0.04",
                "--max-minutes", f"{min(cap_m, rem_min()-22):.1f}", "--eval-every", "120", "--seed", str(seed),
            ], "--nworld", f"stop_{tag}", odir / "train.log")
            mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
            if rc == 0 and mj.exists() and wb.exists():
                ev = json.loads(mj.read_text(encoding="utf-8"))
                log(f"  [STOP {tag}] sc={ev['score']} stp={ev['mean_steps']} r22={ev['r22_steps']} shZ={ev['shz_abs']}d")
                if ev["ok"] and ev["score"] < stp_best_sc:
                    bak = WORK_DIR / "_bak_stop.bin"; shutil.copy2(PROMO_DIR / "stop_policy.bin", bak)
                    shutil.copy2(wb, PROMO_DIR / "stop_policy.bin")
                    tf = eval_fsm_3var(PROMO_DIR)
                    if tf["calm"]["total"] >= 50 and tf["calm"]["total_rf"] == 0:
                        stp_best_sc = ev["score"]; bak.unlink()
                        st["tracks"]["stop"].update(best_md5=md5_of(wb), promoted=True, note=f"{tag}: sc={ev['score']} stp={ev['mean_steps']} r22={ev['r22_steps']}")
                        save_state(st)
                        if "stop" not in w3_changed: w3_changed.append("stop")
                    else:
                        shutil.copy2(bak, PROMO_DIR / "stop_policy.bin"); bak.unlink()

    # 3B: Adaptive heavy-impact / reflex / crisp-subdued coupling loop while time remains!
    if rem_min() >= 50.0:
        # Target whichever reflex specialist still has more gap!
        imp_gap = (max(0.0, 32.0 - mid_m["impact"]["early_sy"]) + max(0.0, 30.0 - mid_m["impact"]["early_sx"])
                   + max(0.0, mid_m["impact"]["late_shz"] - 8.0) + mid_m["impact"]["late_cross"] * 2.0)
        rec_gap = (max(0.0, 32.0 - mid_m["recovery"]["early_sy"]) + max(0.0, 30.0 - mid_m["recovery"]["early_sx"])
                   + (50 - mid_f["subdued"]["total"]) * 5.0 + (50 - mid_f["crisp"]["total"]) * 4.0)
        order = [("recovery", rec_gap), ("impact", imp_gap)]
        order.sort(key=lambda x: -x[1])
        for mode, gap in order:
            if rem_min() < 40.0: break
            tag = "r6_adapt" if mode == "recovery" else "r11_adapt"
            odir = WORK_DIR / f"{mode}_{tag}"
            rw = "0.72" if (mid_m[mode]["early_sy"] < 28.0 or mid_m[mode]["early_sx"] < 28.0) else "0.58"
            ef = "0.74" if (mode == "recovery" and (mid_f["subdued"]["total"] < 50 or mid_f["crisp"]["total"] < 50)) else "0.60"
            log(f"  [ADAPT] Selected {mode} (gap={gap:.1f}, reflex_w={rw}, exit_frac={ef}, kick_max=1.85)")
            rc = run_with_oom_fallback([
                PY, str(TRAIN_DIR / "train_stumble_reflex_arms_gpu.py"), "--mode", mode,
                "--init-bin", str(PROMO_DIR / f"{mode}_policy.bin"), "--getup-exits", str(exits_3v),
                "--out-dir", str(odir), "--nworld", "1024", "--total-steps", "95000000",
                "--lr", "1.9e-5", "--reflex-w", rw, "--calm-w", "0.54", "--sym-w", "1.5",
                "--exit-frac", ef, "--kick-max", "1.85",
                "--max-minutes", f"{min(65.0, rem_min()-22):.1f}", "--eval-every", "120",
                "--seed", str(14101 if mode == "impact" else 14201),
            ], "--nworld", f"{mode}_{tag}", odir / "train.log")
            mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
            if rc == 0 and mj.exists() and wb.exists():
                ev = json.loads(mj.read_text(encoding="utf-8"))
                cur_sc = imp_best_sc if mode == "impact" else rec_best_sc
                ok_p, new_sc = try_promote_reflex(mode, wb, ev, cur_sc, base_f, st, tag)
                if mode == "impact": imp_best_sc = new_sc
                else: rec_best_sc = new_sc
                if ok_p and mode not in w3_changed: w3_changed.append(mode)

    if w3_changed:
        cur_f = eval_fsm_3var(PROMO_DIR)
        bullets = [
            f"<strong>第3波・強衝撃＆適応ギャップ研磨（{', '.join(w3_changed)}）：</strong> 最新ポリシー群から再収集したハンドオフ状態と強衝撃（1.85 m/s）外乱で追加最適化。",
            f"<strong>3バリアント FSM50：</strong> calm={cur_f['calm']['total']}/50・crisp={cur_f['crisp']['total']}/50・subdued={cur_f['subdued']['total']}/50。",
        ]
        build_and_deploy_wave(f"2.4.{next_ver_minor}", 46 + next_ver_minor, bullets, st, base_f, exits_3v)
        next_ver_minor += 1

    # =========================================================================
    # WAVE 4: Bonus Extra Polish Cycle while >= 45 min remain!
    # =========================================================================
    wave_idx = 4
    while rem_min() >= 50.0 and wave_idx <= 6:
        log(f"=== WAVE {wave_idx}: Autonomous Extra Improvement Cycle ({rem_min():.0f}m left) ===")
        w_ch = []
        # Alternate targeted seeds across run / walk / impact / recovery / stop!
        cur_m = eval_all_metrics(PROMO_DIR, exits_3v)
        if wave_idx % 2 == 0:
            # Even wave: heavy-impact reflex + run upright polish
            for mode in ("impact", "recovery"):
                if rem_min() < 35.0: break
                tag = f"w{wave_idx}_heavy"
                odir = WORK_DIR / f"{mode}_{tag}"
                rc = run_with_oom_fallback([
                    PY, str(TRAIN_DIR / "train_stumble_reflex_arms_gpu.py"), "--mode", mode,
                    "--init-bin", str(PROMO_DIR / f"{mode}_policy.bin"), "--getup-exits", str(exits_3v),
                    "--out-dir", str(odir), "--nworld", "1024", "--total-steps", "85000000",
                    "--lr", "1.4e-5", "--reflex-w", "0.68", "--calm-w", "0.56", "--sym-w", "1.7",
                    "--kick-max", "1.95", "--max-minutes", f"{min(48.0, rem_min()-20):.1f}",
                    "--eval-every", "120", "--seed", str(15000 + wave_idx * 100 + (1 if mode == "impact" else 2)),
                ], "--nworld", f"{mode}_{tag}", odir / "train.log")
                mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
                if rc == 0 and mj.exists() and wb.exists():
                    ev = json.loads(mj.read_text(encoding="utf-8"))
                    cur_sc = imp_best_sc if mode == "impact" else rec_best_sc
                    ok_p, new_sc = try_promote_reflex(mode, wb, ev, cur_sc, base_f, st, tag)
                    if mode == "impact": imp_best_sc = new_sc
                    else: rec_best_sc = new_sc
                    if ok_p and mode not in w_ch: w_ch.append(mode)
        else:
            # Odd wave: run upright + walk CoT + stop synergy
            if rem_min() >= 35.0:
                odir = WORK_DIR / f"run_w{wave_idx}"
                rc = run_with_oom_fallback([
                    PY, str(TRAIN_DIR / "train_run_upright_v2_gpu.py"),
                    "--init-bin", str(PROMO_DIR / "run_policy.bin"), "--out-dir", str(odir),
                    "--nworld", "1024", "--total-steps", "75000000", "--lr", "1.1e-5",
                    "--sym-w", "4.2", "--amp-w", "0.12",
                    "--max-minutes", f"{min(45.0, rem_min()-20):.1f}", "--eval-every", "140",
                    "--seed", str(16000 + wave_idx * 10),
                ], "--nworld", f"run_w{wave_idx}", odir / "train.log")
                mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
                if rc == 0 and mj.exists() and wb.exists():
                    ev = json.loads(mj.read_text(encoding="utf-8"))
                    if ev["ok"] and ev["cross_max"] == 0.0 and ev["b85_max"] == 0.0 and ev["score_v240"] < run_best_sc:
                        run_best_sc = ev["score_v240"]
                        shutil.copy2(wb, PROMO_DIR / "run_policy.bin")
                        st["tracks"]["run"].update(best_md5=md5_of(wb), promoted=True, note=f"w{wave_idx}: sc24={ev['score_v240']} cp={ev.get('cp_hi')}d")
                        save_state(st); w_ch.append("run")
            if rem_min() >= 35.0:
                odir = WORK_DIR / f"walk_w{wave_idx}"
                rc = run_with_oom_fallback([
                    PY, str(TRAIN_DIR / "train_walk_economy_r8_gpu.py"),
                    "--init-bin", str(PROMO_DIR / "amp_policy.bin"), "--out-dir", str(odir),
                    "--nworld", "1024", "--total-steps", "70000000", "--lr", "1.0e-5",
                    "--sym-w", "5.0", "--cot-pen-w", "0.065",
                    "--max-minutes", f"{min(42.0, rem_min()-20):.1f}", "--eval-every", "140",
                    "--seed", str(17000 + wave_idx * 10),
                ], "--nworld", f"walk_w{wave_idx}", odir / "train.log")
                mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
                if rc == 0 and mj.exists() and wb.exists():
                    ev = json.loads(mj.read_text(encoding="utf-8"))
                    if ev.get("ok") and ev.get("ok_r7") and ev["score_r8"] < wlk_best_sc:
                        bak = WORK_DIR / "_bak_amp.bin"; shutil.copy2(PROMO_DIR / "amp_policy.bin", bak)
                        shutil.copy2(wb, PROMO_DIR / "amp_policy.bin")
                        tf = eval_fsm_3var(PROMO_DIR)
                        if tf["calm"]["total"] >= 50 and tf["calm"]["total_rf"] == 0:
                            wlk_best_sc = ev["score_r8"]; bak.unlink()
                            st["tracks"]["amp"].update(best_md5=md5_of(wb), promoted=True, note=f"w{wave_idx}: scR8={ev['score_r8']} cot={ev.get('cot')}")
                            save_state(st); w_ch.append("walk")
                        else:
                            shutil.copy2(bak, PROMO_DIR / "amp_policy.bin"); bak.unlink()
        if w_ch:
            cur_f = eval_fsm_3var(PROMO_DIR)
            bullets = [
                f"<strong>第{wave_idx}波・追加自律研磨（{', '.join(w_ch)}）：</strong> 残予算を使った強衝撃耐性（最大1.95 m/s）／走行姿勢・歩行効率の追加磨き込み。",
                f"<strong>3バリアント FSM50：</strong> calm={cur_f['calm']['total']}/50・crisp={cur_f['crisp']['total']}/50・subdued={cur_f['subdued']['total']}/50。",
            ]
            build_and_deploy_wave(f"2.4.{next_ver_minor}", 46 + next_ver_minor, bullets, st, base_f, exits_3v)
            next_ver_minor += 1
        elif wave_idx >= 5:
            log(f"  [CONVERGED] Wave {wave_idx} produced no further improvement; wrapping up cleanly.")
            break
        wave_idx += 1

    final_f = eval_fsm_3var(PROMO_DIR)
    final_m = eval_all_metrics(PROMO_DIR, exits_3v)
    (WORK_DIR / "final_metrics.json").write_text(json.dumps(dict(fsm3=final_f, metrics=final_m), indent=2), encoding="utf-8")
    elapsed_h = (time.perf_counter() - t0) / 3600.0
    st["completed"] = datetime.now().isoformat()
    st["elapsed_hours"] = round(elapsed_h, 3)
    save_state(st)
    write_report(st, base_m, final_m, base_f, final_f, elapsed_h)
    log(f"=== 12H MULTI-WAVE CAMPAIGN COMPLETE ({elapsed_h:.2f}h) | deploys={next_ver_minor} | report={REPORT_FILE} ===")


if __name__ == "__main__":
    main()
