@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP Foot-Rocker Hybrid v31 (Pareto-gate champion: 7/7 Morph, 8/8 220N Push)
echo Launching Phase 2+ Autonomous AMP Foot-Rocker Hybrid v31 3D Viewer (current Pareto-gate champion)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_rocker_v31_eq\amp_policy.bin --viewer --loop
