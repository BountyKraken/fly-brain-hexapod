# Builds FlyBrain.exe in the repo root: a double-click launcher that runs
# `flybrain run` (the live webcam brain) with this repo's .venv.
#
#   powershell -ExecutionPolicy Bypass -File tools\build_launcher.ps1
#
# Uses the C# compiler that ships with Windows (.NET Framework 4.x), so no SDK
# or download is needed. The exe is gitignored; rebuild it after a fresh clone.
# Only tools\launcher\FlyBrain.cs or the icon changing needs a rebuild: the
# launcher runs the code in src\ as it is, so Python changes are picked up.
#
# -Out puts the exe elsewhere; tools\build_portable.py uses it for the standalone
# app, which is this same launcher with the app appended.

param([string]$Out)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$candidates = @(
    (Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'),
    (Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe')
)
$csc = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $csc) {
    throw 'csc.exe from .NET Framework 4 was not found under ' + $env:WINDIR
}

$src = Join-Path $PSScriptRoot 'launcher\FlyBrain.cs'
$icon = Join-Path $PSScriptRoot 'launcher\flybrain.ico'
$out = if ($Out) { $Out } else { Join-Path $repo 'FlyBrain.exe' }

& $csc /nologo /target:exe /optimize+ /platform:anycpu "/win32icon:$icon" "/out:$out" $src
if ($LASTEXITCODE -ne 0) {
    throw "csc failed with exit code $LASTEXITCODE"
}
Write-Host "built $out"
