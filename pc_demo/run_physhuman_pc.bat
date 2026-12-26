@echo off
setlocal
set "EXE=%~dp0build\Release\physhuman_pc.exe"
if not exist "%EXE%" (
    echo [ERROR] Not built yet: "%EXE%"
    echo Build with:
    echo   cmake -S "%~dp0." -B "%~dp0build" -G "Visual Studio 17 2022" -A x64
    echo   cmake --build "%~dp0build" --config Release
    pause
    exit /b 1
)
start "" "%EXE%" %*
exit /b 0
