@echo off
cd /d "%~dp0"
echo Launching Phase 3 Hierarchical Sports Athlete Arena (Layer 3 Situation -> Layer 2 Planner -> Layer 1 Pure-Physics Muscles)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_sports_hierarchy.py --bin train\checkpoints\amp_locomotion_v4\amp_policy.bin --viewer --loop
