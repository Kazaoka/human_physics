@echo off
cd /d "%~dp0"
echo Launching Phase 2+ Autonomous AMP Resilient v12 3D Viewer (v_err=0.50-0.71m/s, yaw=7.7deg, 150N Foot-Trip + 300N-520N Shove Proof, ZERO Mocap Tracing)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_resilient_v12\amp_policy.bin --viewer --loop
