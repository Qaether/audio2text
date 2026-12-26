<#
.SYNOPSIS
    Build a standalone Windows executable for audio2text using PyInstaller.
.DESCRIPTION
    Default: builds a fast-starting folder bundle (dist\audio2text\audio2text.exe)
    plus a shareable archive (dist\audio2text-windows-x64.zip).
    Pass -OneFile to build a single standalone dist\audio2text.exe instead.
.EXAMPLE
    .\scripts\build_windows.ps1
    .\scripts\build_windows.ps1 -OneFile
#>

param(
    [switch]$OneFile
)

$ErrorActionPreference = "Stop"

try {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    Set-Location $RepoRoot

    $modeLabel = if ($OneFile) { "onefile" } else { "onedir" }
    Write-Host "[1/3] Building audio2text Windows executable ($modeLabel)..." -ForegroundColor Cyan

    $env:AUDIO2TEXT_ONEFILE = if ($OneFile) { "1" } else { "0" }

    uv run --no-sync --with pyinstaller pyinstaller --noconfirm --clean audio2text.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE."
    }

    if ($OneFile) {
        $ExePath = Join-Path $RepoRoot "dist\audio2text.exe"
        if (-not (Test-Path $ExePath)) {
            throw "Expected executable not found: $ExePath"
        }
        $SizeMb = [math]::Round((Get-Item $ExePath).Length / 1MB, 1)
        Write-Host "[3/3] Built single-file executable: $ExePath ($SizeMb MB)" -ForegroundColor Green
    } else {
        $DistDir = Join-Path $RepoRoot "dist\audio2text"
        $ExePath = Join-Path $DistDir "audio2text.exe"
        if (-not (Test-Path $ExePath)) {
            throw "Expected executable not found: $ExePath"
        }
        Write-Host "[2/3] Packaging portable ZIP archive..." -ForegroundColor Cyan
        $ZipPath = Join-Path $RepoRoot "dist\audio2text-windows-x64.zip"
        if (Test-Path $ZipPath) {
            Remove-Item $ZipPath -Force
        }
        Compress-Archive -Path $DistDir -DestinationPath $ZipPath -CompressionLevel Optimal
        $ZipMb = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
        Write-Host "[3/3] Build complete!" -ForegroundColor Green
        Write-Host "  -> Executable: $ExePath" -ForegroundColor Green
        Write-Host "  -> Portable ZIP: $ZipPath ($ZipMb MB)" -ForegroundColor Green
    }
}
catch {
    Write-Host "[Error] Build failed: $_" -ForegroundColor Red
    exit 1
}
finally {
    Remove-Item Env:AUDIO2TEXT_ONEFILE -ErrorAction SilentlyContinue
}
