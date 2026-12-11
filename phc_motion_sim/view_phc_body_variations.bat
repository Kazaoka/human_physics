@echo off
cd /d "%~dp0"
echo === Pure-Physics PHC v5: Body & Strength Variation Showcase ===
echo Select a human body profile to watch with the SAME neural policy:
echo   1) Petite   (1.60m, 55kg, 0.80x muscle strength)
echo   2) TallLean (1.96m, 78kg, 0.95x muscle strength)
echo   3) HeavyPow (1.85m, 98kg, 1.25x muscle strength)
echo   4) LowStr   (1.78m, 74kg, 0.75x muscle strength)
set /p choice="Enter 1-4 (default 1): "
if "%choice%"=="2" (
    ..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_locomotion_v11\phc_policy.bin --category locomotion --height-scale 1.10 --mass-scale 1.05 --strength-scale 0.95 --viewer --loop
) else if "%choice%"=="3" (
    ..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_locomotion_v11\phc_policy.bin --category locomotion --height-scale 1.04 --mass-scale 1.32 --strength-scale 1.25 --viewer --loop
) else if "%choice%"=="4" (
    ..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_locomotion_v11\phc_policy.bin --category locomotion --height-scale 1.00 --mass-scale 1.00 --strength-scale 0.75 --viewer --loop
) else (
    ..\baseball_physics_sim\.venv\Scripts\python.exe train\eval_phc.py --bin train\checkpoints\phc_locomotion_v11\phc_policy.bin --category locomotion --height-scale 0.90 --mass-scale 0.75 --strength-scale 0.80 --viewer --loop
)
