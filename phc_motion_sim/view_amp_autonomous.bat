@echo off
cd /d "%~dp0"
echo Launching Phase 2+ Autonomous AMP Resilient v11 3D Viewer (150N Foot-Trip + 300N Shove + 10/10 Terrain PASS, ZERO Mocap Tracing)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_resilient_v11\amp_policy.bin --viewer --loop
