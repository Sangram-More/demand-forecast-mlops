# Weekly cycle on Windows: one new week of actuals, then retrain if the monitor asked for it.
# Usage: .\scripts\run_weekly_retrain.ps1 [-Force] [-Fast]
param([switch]$Force, [switch]$Fast)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$argsList = @("scripts/retrain.py", "--append-weeks", "1")
if ($Force) { $argsList += "--force" }
if ($Fast) { $argsList += "--fast" }
python @argsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
