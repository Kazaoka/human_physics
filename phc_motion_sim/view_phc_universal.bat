@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Universal v8 3D Viewer (Single 768x512 Policy: 15/21 PASS Across Walk, Run, Sprint, Baseball, Ballet, Modern)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_universal_v8\phc_policy.bin --category all --viewer --loop
