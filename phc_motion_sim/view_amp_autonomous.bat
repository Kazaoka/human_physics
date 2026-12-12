@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP Upright v15 (GPU-Trained, -16.6%% Lateral Lean, 7/7 Morph PASS)
echo Launching Phase 2+ Autonomous AMP Upright v15 3D Viewer (7/7 Morph PASS, sat=0.0-0.5%%, ZERO Mocap Tracing)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_upright_v15\amp_policy.bin --viewer --loop
