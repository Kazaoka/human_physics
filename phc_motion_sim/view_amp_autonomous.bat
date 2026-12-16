@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP ES v51 (Pareto-gate ACCEPT: soft_total 10.46, -49.6%% vs v45, ZERO ALERT, L/R Asym 0.2-2.1%%, 7/7 Morph, 8/8 Push)
echo Launching Phase 2+ Autonomous AMP ES v51 3D Viewer (Pareto-gate Champion: Exact CMU Twist/StepW, L/R Asym ^<2.1%%, 8/8 Push)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_es_v51\amp_policy.bin --viewer --loop
