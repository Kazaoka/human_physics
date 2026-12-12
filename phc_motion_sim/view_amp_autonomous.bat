@echo off
cd /d "%~dp0"
echo Launching Phase 2+ Autonomous AMP Resilient v13 3D Viewer (Fixed Floor Contact! v_err=0.49-0.61m/s, yaw=7.3deg, ZERO Mocap Tracing)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_resilient_v13\amp_policy.bin --viewer --loop
