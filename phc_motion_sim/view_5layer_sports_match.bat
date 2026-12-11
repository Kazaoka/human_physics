@echo off
cd /d "%~dp0"
echo Launching Phase 5 Full 5-Layer 2v1 Pure-Physics Sports Match (3 Athletes x 33-DOF = 99 Active Joints, Live Rules)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_full_5layer_match.py --bin train\checkpoints\amp_terrain_v6\amp_policy.bin --viewer --loop
