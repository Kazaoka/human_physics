@echo off
cd /d "%~dp0"
echo Launching Phase 2 Autonomous AMP 3D Viewer (ZERO Mocap Tracing: Free Walk, Turn, Run)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_locomotion_v4\amp_policy.bin --viewer --loop
