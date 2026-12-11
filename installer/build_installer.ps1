# Builds the Release server, runs the test suite, and produces a versioned Windows installer.
#
# Usage (from any directory):
#   powershell -ExecutionPolicy Bypass -File F:\human_physics\installer\build_installer.ps1
#   powershell -ExecutionPolicy Bypass -File ...\build_installer.ps1 -Bump minor
#   powershell -ExecutionPolicy Bypass -File ...\build_installer.ps1 -Bump none    (rebuild same version)
#
# The version lives in <project>\VERSION (x.y.z). Each run increments it before building,
# and restores the previous value if the build or installer step fails.

param(
    [ValidateSet('major', 'minor', 'patch', 'none')]
    [string]$Bump = 'patch'
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$versionFile = Join-Path $projectRoot 'VERSION'
$buildDir = Join-Path $projectRoot 'build'
$issScript = Join-Path $PSScriptRoot 'HumanPhysicsSimulator.iss'
$distDir = Join-Path $projectRoot 'dist'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

$buildExePath = [System.IO.Path]::GetFullPath((Join-Path $buildDir 'Release\human_physics_server.exe'))
$lockedBuildProc = Get-Process -Name 'human_physics_server' -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -and ([System.IO.Path]::GetFullPath($_.Path) -ieq $buildExePath) }
if ($lockedBuildProc) {
    throw "Build executable '$buildExePath' is running. Stop it before building."
}

$oldVersion = (Get-Content -LiteralPath $versionFile -Raw).Trim()
if ($oldVersion -notmatch '^(\d+)\.(\d+)\.(\d+)$') {
    throw "VERSION must contain x.y.z, found: '$oldVersion'"
}
$major = [int]$Matches[1]
$minor = [int]$Matches[2]
$patch = [int]$Matches[3]

switch ($Bump) {
    'major' { $major++; $minor = 0; $patch = 0 }
    'minor' { $minor++; $patch = 0 }
    'patch' { $patch++ }
    'none' { }
}
$newVersion = "$major.$minor.$patch"

$iscc = @(
    $env:ISCC_PATH,
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    'C:\Program Files (x86)\Inno Setup 6\ISCC.exe',
    'C:\Program Files\Inno Setup 6\ISCC.exe'
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
if (-not $iscc) {
    throw 'Inno Setup 6 (ISCC.exe) was not found. Install it: winget install -e --id JRSoftware.InnoSetup'
}

Write-Output "Version: $oldVersion -> $newVersion (bump: $Bump)"

try {
    if ($newVersion -ne $oldVersion) {
        [System.IO.File]::WriteAllText($versionFile, "$newVersion`n", $utf8NoBom)
    }

    & cmake -S $projectRoot -B $buildDir
    if ($LASTEXITCODE -ne 0) { throw "cmake configure failed (exit $LASTEXITCODE)" }

    & cmake --build $buildDir --config Release
    if ($LASTEXITCODE -ne 0) { throw "cmake build failed (exit $LASTEXITCODE)" }

    & ctest --test-dir $buildDir -C Release --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw "tests failed (exit $LASTEXITCODE)" }

    & $iscc "/DAppVersion=$newVersion" $issScript
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compile failed (exit $LASTEXITCODE)" }
} catch {
    if ($newVersion -ne $oldVersion) {
        [System.IO.File]::WriteAllText($versionFile, "$oldVersion`n", $utf8NoBom)
        Write-Output "Restored VERSION to $oldVersion after failure."
    }
    throw
}

$installer = Join-Path $distDir "HumanPhysicsSimulator-Setup-$newVersion.exe"
if (-not (Test-Path -LiteralPath $installer)) {
    throw "Expected installer not found: $installer"
}
Write-Output "Installer created: $installer"
