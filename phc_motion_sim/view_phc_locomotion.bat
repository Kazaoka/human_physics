@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Locomotion v10 3D Viewer (28.9mm mean lMPJPE, 10.6mm Natural Walk, 6.6m/s Sprint, sat=0.0%%)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_locomotion_v10\phc_policy.bin --category locomotion --viewer --loop
