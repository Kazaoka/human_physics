@echo off
cd /d "%~dp0"
echo Launching Pure-Physics PHC v8 3D Viewer (Zero-Tremor Locomotion: 29.9mm Mean lMPJPE, Walk 11.6mm)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_locomotion_v8\phc_policy.bin --category locomotion --viewer --loop
