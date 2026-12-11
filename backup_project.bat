@echo off
setlocal EnableExtensions
chcp 65001 >nul

REM ============================================================================
REM  「左手で触りたいおじさん」 (human_physics) 制作環境バックアップスクリプト
REM  ・ダブルクリック、またはコマンドプロンプトからそのまま実行できます。
REM  ・build/ (ビルド中間ファイル), dist/ (インストーラー), backups/, *.log 等を
REM    自動的に除外し、ソース・設定・Web・リソース一式を zip にまとめます。
REM  ・出力先: F:\human_physics\backups\human_physics_v<VERSION>_<日時>.zip
REM    (第1引数で任意の出力zipパスまたは出力先フォルダを指定することも可能です)
REM ============================================================================

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"

set "CUSTOM_OUT=%~1"
set "NO_PAUSE=0"
if /I "%~1"=="--no-pause" (
    set "CUSTOM_OUT="
    set "NO_PAUSE=1"
)
if /I "%~2"=="--no-pause" set "NO_PAUSE=1"

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ^
    "$ErrorActionPreference = 'Stop';" ^
    "$root = [System.IO.Path]::GetFullPath('%PROJECT_ROOT%');" ^
    "$verFile = Join-Path $root 'VERSION';" ^
    "$ver = if (Test-Path $verFile) { (Get-Content $verFile -Raw).Trim() } else { 'unknown' };" ^
    "$stamp = Get-Date -Format 'yyyyMMdd_HHmmss';" ^
    "$customOut = '%CUSTOM_OUT%';" ^
    "if ([string]::IsNullOrWhiteSpace($customOut)) {" ^
    "    $outDir = Join-Path $root 'backups';" ^
    "    if (-not (Test-Path $outDir)) { New-Item -ItemType Directory -Path $outDir | Out-Null };" ^
    "    $zipPath = Join-Path $outDir ('human_physics_v' + $ver + '_' + $stamp + '.zip');" ^
    "} elseif (Test-Path $customOut -PathType Container) {" ^
    "    $zipPath = Join-Path ([System.IO.Path]::GetFullPath($customOut)) ('human_physics_v' + $ver + '_' + $stamp + '.zip');" ^
    "} else {" ^
    "    $zipPath = [System.IO.Path]::GetFullPath($customOut);" ^
    "    $parent = Split-Path -Parent $zipPath;" ^
    "    if ($parent -and -not (Test-Path $parent)) { New-Item -ItemType Directory -Path $parent | Out-Null };" ^
    "};" ^
    "$excludeDirs = @('build', 'dist', 'backups', 'out', 'CMakeFiles', '.vs', '.git', '.copilot');" ^
    "$excludeExts = @('.log', '.tmp', '.obj', '.pdb', '.ilk', '.idb', '.ipdb', '.iobj', '.tlog', '.lastbuildstate', '.user', '.suo', '.zip');" ^
    "Add-Type -AssemblyName System.IO.Compression;" ^
    "Add-Type -AssemblyName System.IO.Compression.FileSystem;" ^
    "if (Test-Path $zipPath) { Remove-Item -LiteralPath $zipPath -Force };" ^
    "$files = Get-ChildItem -LiteralPath $root -Recurse -File -Force | Where-Object {" ^
    "    $full = $_.FullName;" ^
    "    if ($full -eq $zipPath) { return $false };" ^
    "    $rel = $full.Substring($root.Length).TrimStart('\', '/');" ^
    "    $parts = $rel -split '[\\/]';" ^
    "    if ($parts.Length -gt 1) {" ^
    "        for ($i = 0; $i -lt $parts.Length - 1; $i++) {" ^
    "            if ($excludeDirs -contains $parts[$i]) { return $false }" ^
    "        }" ^
    "    };" ^
    "    if ($excludeExts -contains $_.Extension.ToLowerInvariant()) { return $false };" ^
    "    return $true;" ^
    "};" ^
    "$zip = [System.IO.Compression.ZipFile]::Open($zipPath, [System.IO.Compression.ZipArchiveMode]::Create);" ^
    "try {" ^
    "    foreach ($f in $files) {" ^
    "        $rel = $f.FullName.Substring($root.Length).TrimStart('\', '/') -replace '\\', '/';" ^
    "        $entryName = 'human_physics/' + $rel;" ^
    "        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $f.FullName, $entryName, [System.IO.Compression.CompressionLevel]::Optimal) | Out-Null;" ^
    "    }" ^
    "} finally {" ^
    "    $zip.Dispose();" ^
    "};" ^
    "$zipInfo = Get-Item -LiteralPath $zipPath;" ^
    "$sizeKB = [Math]::Round($zipInfo.Length / 1KB, 1);" ^
    "Write-Host '';" ^
    "Write-Host '============================================================' -ForegroundColor Cyan;" ^
    "Write-Host '  バックアップアーカイブの作成が完了しました！' -ForegroundColor Green;" ^
    "Write-Host '============================================================' -ForegroundColor Cyan;" ^
    "Write-Host ('  バージョン   : v' + $ver);" ^
    "Write-Host ('  収録ファイル : ' + $files.Count + ' 個');" ^
    "Write-Host ('  圧縮サイズ   : ' + $sizeKB + ' KB');" ^
    "Write-Host ('  出力ファイル : ' + $zipPath) -ForegroundColor Yellow;" ^
    "Write-Host '============================================================' -ForegroundColor Cyan;"

if errorlevel 1 (
    echo.
    echo [エラー] バックアップの作成に失敗しました。
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

if "%NO_PAUSE%"=="0" (
    echo.
    pause
)
exit /b 0
