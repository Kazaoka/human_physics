@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP VOR-Gaze Hybrid v37 (HeadYaw 4-7d, heelOnly 0-2%%, Run qacc 170, 7/7 Morph PASS)
echo Launching Phase 2+ Autonomous AMP VOR-Gaze Hybrid v37 3D Viewer (Locked Forward Gaze, 3-Point Plantar Rocker, Natural Forward Lean, 7/7 Morph PASS)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_gaze_v37_eq\amp_policy.bin --viewer --loop
