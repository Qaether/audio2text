<#
.SYNOPSIS
    One-click Windows installer and Desktop shortcut creator for audio2text.
.DESCRIPTION
    1) Installs uv automatically if not found
    2) Syncs Python 3.12 virtual environment and all extras (Phases 1-3)
    3) Copies .env.example to .env.local if .env.local does not exist
    4) Creates console-free Desktop shortcuts:
       - audio2text.lnk (Full Desktop App)
       - audio2text Mini Captions.lnk (Always-on-top live captions)
#>

$ErrorActionPreference = "Stop"

try {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    Set-Location $RepoRoot
    Write-Host "[1/4] Repository root: $RepoRoot" -ForegroundColor Cyan

    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host "[1/4] uv not found. Installing uv..." -ForegroundColor Yellow
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw "uv was installed but is not yet on PATH. Reopen PowerShell and re-run."
        }
    }

    Write-Host "[2/4] Syncing Python 3.12 environment and dependencies..." -ForegroundColor Cyan
    uv sync --python 3.12 --all-extras
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync failed with exit code $LASTEXITCODE."
    }

    $EnvLocal = Join-Path $RepoRoot ".env.local"
    $EnvExample = Join-Path $RepoRoot ".env.example"
    if (-not (Test-Path $EnvLocal) -and (Test-Path $EnvExample)) {
        Copy-Item $EnvExample $EnvLocal
        Write-Host "[3/4] Created .env.local. Add your OPENAI_API_KEY there to enable OpenAI cloud models." -ForegroundColor Yellow
    } else {
        Write-Host "[3/4] Keeping existing .env.local configuration." -ForegroundColor Green
    }

    Write-Host "[4/4] Creating Desktop shortcuts..." -ForegroundColor Cyan
    $DesktopDir = [Environment]::GetFolderPath("Desktop")
    $VbsPath = Join-Path $RepoRoot "scripts\launch_windows.vbs"
    if (-not (Test-Path $VbsPath)) {
        throw "Launcher script not found: $VbsPath"
    }

    $WshShell = New-Object -ComObject WScript.Shell

    $Shortcuts = @(
        @{
            Name = "audio2text.lnk"
            Args = "//nologo `"$VbsPath`" app"
            Desc = "audio2text Real-Time Meeting Translation & Notes"
            Icon = "$env:SystemRoot\System32\shell32.dll,168"
        },
        @{
            Name = "audio2text Mini Captions.lnk"
            Args = "//nologo `"$VbsPath`" overlay"
            Desc = "audio2text Always-on-Top Live Caption Overlay"
            Icon = "$env:SystemRoot\System32\shell32.dll,24"
        }
    )

    foreach ($Item in $Shortcuts) {
        $LinkPath = Join-Path $DesktopDir $Item.Name
        $Shortcut = $WshShell.CreateShortcut($LinkPath)
        $Shortcut.TargetPath = "$env:SystemRoot\System32\wscript.exe"
        $Shortcut.Arguments = $Item.Args
        $Shortcut.WorkingDirectory = $RepoRoot
        $Shortcut.Description = $Item.Desc
        $Shortcut.IconLocation = $Item.Icon
        $Shortcut.Save()
        Write-Host "  -> Created: $LinkPath" -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "Setup complete! Double-click 'audio2text' on your Desktop to launch." -ForegroundColor Green
}
catch {
    Write-Host "[Error] Installation failed: $_" -ForegroundColor Red
    exit 1
}
