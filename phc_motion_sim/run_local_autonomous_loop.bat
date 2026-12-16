@echo off
cd /d "%~dp0"
title Local Autonomous Multi-Stage Training Loop (Zero AI Credits, CPU+GPU)
echo ============================================================================
echo  LOCAL AUTONOMOUS MULTI-STAGE TRAINING LOOP (ZERO AI CREDITS!)
echo  - Automatically runs Get-Up (2-Stage) + Walk/Jog/Run (AMP) improvement rounds
echo  - Evaluates every candidate with strict anti-compass Pareto Gates
echo  - Automatically promotes winners and branches strategy if ES stalls
echo  - Writes full handover report to: d:\human_physics\docs\AUTONOMOUS_RUN_LOG.md
echo ============================================================================
"d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe" "d:\human_physics\phc_motion_sim\train\run_local_autonomous_loop.py" --rounds 30 --max-hours 10.0 --workers 14
pause
