@echo off
cd /d "%~dp0"
echo Launching Phase 2+ Autonomous AMP Pro v9 3D Viewer (10/10 Terrain+Slope+180N Push PASS, v_err=0.57-0.73m/s, ZERO Mocap Tracing)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_pro_v9\amp_policy.bin --viewer --loop
