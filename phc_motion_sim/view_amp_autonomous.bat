@echo off
cd /d "%~dp0"
title Phase 2+ Exact-Equivariant Straight-Knee AMP (amp_auto_r84_eq: soft=18.43, Walk IC_Knee=21.6d, AnkleDF=3.9d, legCyc=0.20d, 7/7 Morph, 8/8 Push)
echo Launching amp_auto_r84_eq 3D Viewer (Exact-Equivariant Straight-Knee Walk/Jog/Run/Turn, 0 Falls, 7/7 Morph, 8/8 Push)...
..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_amp.py --bin train\checkpoints\amp_auto_r84_eq\amp_policy.bin --viewer --loop
