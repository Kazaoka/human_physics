@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP v42 Hybrid (Pareto-gate ACCEPT: +29.6%% gain, HeadYaw 2.5-6.3d, 7/7 Morph, 8/8 Push)
echo Launching Phase 2+ Autonomous AMP v42 Hybrid 3D Viewer (Pareto-gate Champion: Locked Forward Gaze, Natural Swing/Arm/Foot-Rocker, 8/8 Push)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_v42_hybrid\amp_policy.bin --viewer --loop
