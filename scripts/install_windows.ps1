<#
.SYNOPSIS
    audio2text Windows 원클릭 설치 및 바탕화면 바로가기 생성 스크립트
.DESCRIPTION
    1) uv 자동 설치(미설치 시)
    2) Python 3.12 가상환경 및 전체 의존성(Phase 1~3) 설치
    3) .env.local 미존재 시 .env.example 복사
    4) 검은 콘솔 창 없이 더블클릭 실행되는 바탕화면 바로가기 2종 생성
       - audio2text (데스크톱 앱)
       - audio2text 자막 미니창 (항상 위 오버레이)
#>

$ErrorActionPreference = "Stop"

try {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    Set-Location $RepoRoot
    Write-Host "[1/4] 프로젝트 경로 확인: $RepoRoot" -ForegroundColor Cyan

    # 1. uv 설치 확인 및 자동 설치
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host "[1/4] uv가 설치되어 있지 않아 자동 설치합니다..." -ForegroundColor Yellow
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw "uv 설치 후에도 명령을 찾을 수 없습니다. PowerShell을 다시 열고 재실행해 주세요."
        }
    }

    # 2. Python 3.12 환경 및 의존성 동기화
    Write-Host "[2/4] Python 3.12 가상환경 및 패키지를 동기화합니다..." -ForegroundColor Cyan
    uv sync --python 3.12 --all-extras
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync 실행에 실패했습니다 (종료 코드: $LASTEXITCODE)."
    }

    # 3. .env.local 준비 (기존 파일은 덮어쓰지 않음)
    $EnvLocal = Join-Path $RepoRoot ".env.local"
    $EnvExample = Join-Path $RepoRoot ".env.example"
    if (-not (Test-Path $EnvLocal) -and (Test-Path $EnvExample)) {
        Copy-Item $EnvExample $EnvLocal
        Write-Host "[3/4] .env.local 파일을 생성했습니다. OpenAI 사용 시 OPENAI_API_KEY를 입력해 주세요." -ForegroundColor Yellow
    } else {
        Write-Host "[3/4] 기존 .env.local 설정을 유지합니다." -ForegroundColor Green
    }

    # 4. 바탕화면 바로가기 생성
    Write-Host "[4/4] 바탕화면 바로가기를 생성합니다..." -ForegroundColor Cyan
    $DesktopDir = [Environment]::GetFolderPath("Desktop")
    $VbsPath = Join-Path $RepoRoot "scripts\launch_windows.vbs"
    if (-not (Test-Path $VbsPath)) {
        throw "런처 스크립트를 찾을 수 없습니다: $VbsPath"
    }

    $WshShell = New-Object -ComObject WScript.Shell

    $Shortcuts = @(
        @{
            Name = "audio2text.lnk"
            Args = "//nologo `"$VbsPath`" app"
            Desc = "audio2text 실시간 회의 번역 및 미팅 메모 앱"
            Icon = "$env:SystemRoot\System32\shell32.dll,168"
        },
        @{
            Name = "audio2text 자막 미니창.lnk"
            Args = "//nologo `"$VbsPath`" overlay"
            Desc = "audio2text 항상 위(Always-on-top) 실시간 자막 미니창"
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
        Write-Host "  -> 생성 완료: $LinkPath" -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "설치가 완료되었습니다! 바탕화면의 'audio2text' 아이콘을 더블클릭해 바로 실행하세요." -ForegroundColor Green
}
catch {
    Write-Host "[오류] 설치 중 문제가 발생했습니다: $_" -ForegroundColor Red
    exit 1
}
