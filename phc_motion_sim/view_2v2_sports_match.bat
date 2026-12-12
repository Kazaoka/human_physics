@echo off
title Phase 5+ Full 5-Layer 2v2 Pure-Physics Sports Match (132 DOF + Live Hand-Assisted Get-Up!)
echo ===========================================================================
echo  PHASE 5+: FULL 5-LAYER 2v2 PURE-PHYSICS SPORTS MATCH (132 ACTIVE JOINTS!)
echo  Blue Team: B1 (Petite Agile 1.60m) + B2 (Tall Athletic 1.92m)  [-^> +X Goal]
echo  Red Team:  R1 (Heavy Power 98kg)   + R2 (Standard Wing 1.78m)  [-^> -X Goal]
echo  NEW: Live Fall -^> Hand-Assisted Get-Up (getup_pure_v5) -^> Resume Sprint!
echo  100%% Pure MuJoCo Physics (ZERO Mocap Tracing, ZERO External Root Forces)
echo ===========================================================================
"d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe" "d:\human_physics\phc_motion_sim\train\eval_2v2_sports_match.py" --viewer
pause
