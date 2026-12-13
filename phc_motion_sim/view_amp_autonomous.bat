@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP Foot-Rocker Hybrid v31 (heelOnly 3.5-6.3%%, ChestPitch +2.7..+9.8d, 7/7 Morph, 8/8 220N Push)
echo Launching Phase 2+ Autonomous AMP Foot-Rocker Hybrid v31 3D Viewer (Full-Sole Plantar Rocker, Natural Forward Lean, 7/7 Morph PASS, 8/8 220N Push PASS)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_rocker_v31_eq\amp_policy.bin --viewer --loop
