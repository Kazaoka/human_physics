@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Locomotion v9 3D Viewer (29.1mm mean lMPJPE, 10.4mm Natural Walk, 6.6m/s Sprint, sat=0.0%%)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_locomotion_v9\phc_policy.bin --category locomotion --viewer --loop
