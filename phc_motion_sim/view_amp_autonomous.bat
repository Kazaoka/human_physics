@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP Equivariant v24 (L/R Asym 0.4%%, Stance 1.02, qacc=77, 7/7 Morph PASS)
echo Launching Phase 2+ Autonomous AMP Equivariant v24 3D Viewer (Walk Asym 0.4%% / Slip 0.18m/s / qacc 77, 7/7 Morph PASS, ZERO Mocap Tracing)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_sym_v24_eq\amp_policy.bin --viewer --loop
