@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP Upright v16 (Tall Upright Walk +0.3deg Pitch, 7/7 Morph PASS)
echo Launching Phase 2+ Autonomous AMP Upright v16 3D Viewer (Walk Pitch +0.3deg / pz=0.91m, 7/7 Morph PASS, ZERO Mocap Tracing)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_upright_v16\amp_policy.bin --viewer --loop
