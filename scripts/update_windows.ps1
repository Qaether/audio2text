<#
.SYNOPSIS
    audio2text Windows 원클릭 업데이트 스크립트 (git pull + uv sync)
#>

$ErrorActionPreference = "Stop"

try {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    Set-Location $RepoRoot

    Write-Host "[1/2] GitHub에서 최신 코드를 받아옵니다..." -ForegroundColor Cyan
    git pull --ff-only
    if ($LASTEXITCODE -ne 0) {
        throw "git pull 실패 (로컬 변경 사항이 있거나 네트워크 오류가 있습니다)."
    }

    Write-Host "[2/2] 의존성을 최신 상태로 동기화합니다..." -ForegroundColor Cyan
    uv sync --python 3.12 --all-extras
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync 실패 (종료 코드: $LASTEXITCODE)."
    }

    Write-Host "업데이트가 완료되었습니다!" -ForegroundColor Green
}
catch {
    Write-Host "[오류] 업데이트 중 문제가 발생했습니다: $_" -ForegroundColor Red
    exit 1
}
