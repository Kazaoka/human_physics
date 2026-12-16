@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP ES v54 (Pareto-gate ACCEPT: soft_total 4.88, -89.8%% vs v31, ZERO ALERT, L/R Asym 0.1-1.4%%, 7/7 Morph, 8/8 Push)
echo Launching Phase 2+ Autonomous AMP ES v54 3D Viewer (Pareto-gate Champion: Exact CMU StepW/Twist/Pitch, L/R Asym ^<1.4%%, 8/8 Push)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_es_v54\amp_policy.bin --viewer --loop
