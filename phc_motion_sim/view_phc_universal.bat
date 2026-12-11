@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Universal v7 3D Viewer (Single 768x512 Policy Across ALL 21 Clips: Walk, Run, Baseball, Ballet, Salsa)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_universal_v7\phc_policy.bin --category all --viewer --loop
