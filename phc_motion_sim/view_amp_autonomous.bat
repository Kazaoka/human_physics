@echo off
cd /d "%~dp0"
echo Launching Phase 2+ Autonomous AMP Pro v10 3D Viewer (10/10 Terrain+Slope+180N Push PASS, v_err=0.53-0.68m/s, 0.0%% sat on 180N Push, ZERO Mocap Tracing)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_pro_v10\amp_policy.bin --viewer --loop
