@echo off
title Live Multi-Skill Pure-Physics Baseball: AMP Fielding -> PHC Throw!
echo ============================================================================
echo  LIVE MULTI-SKILL PURE-PHYSICS BASEBALL (AMP FIELDING -^> PHC THROW!)
echo  1. Autonomous AMP sprints & intercepts a real rolling MuJoCo baseball
echo  2. Seamless transition into Pure-Physics PHC Baseball Throw (sat=0.0%%)
echo  3. Ball released physically from hand velocity toward First Base (+12m)!
echo ============================================================================
"d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe" "d:\human_physics\phc_motion_sim\train\eval_baseball_live_play.py" --viewer
pause
