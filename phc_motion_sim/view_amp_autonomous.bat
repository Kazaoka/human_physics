@echo off
cd /d "%~dp0"
title Phase 2+ Autonomous AMP r15 (Clinical Gait Champion: soft_total 6.84 -74.4%%, Limp 2.2%%, IC Knee 18.4d/10.1d/10.0d, 7/7 Morph, 8/8 Push)
echo Launching Phase 2+ Autonomous AMP r15 3D Viewer (Clinical Gait Champion: Limp 2.2%%, IC Knee Diff 0.4-1.1d, 0 Falls, 7/7 Morph, 8/8 Push)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_auto_r15\amp_policy.bin --viewer --loop
