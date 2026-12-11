@echo off
cd /d "%~dp0"
echo Launching Phase 4 Multi-Player Cooperative Team Sports Arena (Layer 4 Team -> Layer 3 Role -> Layer 2 Obstacles -> Layer 1 2x 33-DOF Pure-Physics Muscles)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_team_sports.py --bin train\checkpoints\amp_terrain_v6\amp_policy.bin --viewer --loop
