@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Universal v11 3D Viewer (Single 768x512 Policy: 16/21 PASS, 47.5mm lMPJPE, 0.0%% sat on all Sports+Dance)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_universal_v11\phc_policy.bin --category all --viewer --loop
