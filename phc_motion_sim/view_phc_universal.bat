@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Universal v10 3D Viewer (Single 768x512 Policy: 16/21 PASS Across Walk, Run, Sprint, Baseball, Ballet, Full 18.6s Salsa, Modern)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_universal_v10\phc_policy.bin --category all --viewer --loop
