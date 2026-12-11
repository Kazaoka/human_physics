@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC Locomotion v11 3D Viewer (71.2mm gMPJPE, 10.8mm/0.5deg Natural Walk, 92.7mm 6.6m/s Sprint, sat=0.0%%)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_locomotion_v11\phc_policy.bin --category locomotion --viewer --loop
