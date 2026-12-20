<#
.SYNOPSIS
    One-click Windows updater for audio2text (git pull + uv sync).
#>

$ErrorActionPreference = "Stop"

try {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    Set-Location $RepoRoot

    Write-Host "[1/2] Pulling latest changes from GitHub..." -ForegroundColor Cyan
    git pull --ff-only
    if ($LASTEXITCODE -ne 0) {
        throw "git pull failed (check local changes or network connection)."
    }

    Write-Host "[2/2] Syncing dependencies..." -ForegroundColor Cyan
    uv sync --python 3.12 --all-extras
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync failed with exit code $LASTEXITCODE."
    }

    Write-Host "Update complete!" -ForegroundColor Green
}
catch {
    Write-Host "[Error] Update failed: $_" -ForegroundColor Red
    exit 1
}
