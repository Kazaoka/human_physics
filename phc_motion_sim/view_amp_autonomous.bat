@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP v45 Hybrid (Pareto-gate ACCEPT: soft_total 20.76, -56.8%% vs v31, ZERO ALERT regions, 7/7 Morph, 8/8 Push)
echo Launching Phase 2+ Autonomous AMP v45 Hybrid 3D Viewer (Pareto-gate Champion: Locked Gaze, Narrow 11cm StepW, 95mm SwingClear, 8/8 Push)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_v45_hybrid\amp_policy.bin --viewer --loop
