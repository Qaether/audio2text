"""audio2text 도메인 예외 계층.

외부 라이브러리(av, faster-whisper, openai, httpx, sounddevice 등)에서 발생하는
모든 예외는 이 모듈의 도메인 예외로 감싸 호출자에게 일관된 원인을 전달합니다.
"""

from __future__ import annotations


class Audio2TextError(Exception):
    """audio2text 패키지의 최상위 기본 예외."""


class ConfigError(Audio2TextError):
    """잘못된 설정 값, 유효하지 않은 언어 코드, 필수 설정 누락 시 발생."""


class AudioLoadError(Audio2TextError):
    """오디오 파일 미존재, 지원 불가 포맷, 손상된 스트림, 디코딩 실패 시 발생."""


class AudioChunkError(Audio2TextError):
    """긴 오디오 분할(청킹) 또는 임시 청크 파일 생성 실패 시 발생."""


class ProviderError(Audio2TextError):
    """STT 또는 AI 프로바이더 공통 오류."""


class ProviderNotAvailableError(ProviderError):
    """API 키 미설정, 네트워크 연결 불가, 선택적 의존성 미설치 등 실행 불가 상태."""


class ProviderExecutionError(ProviderError):
    """프로바이더 추론, API 호출, 타임아웃, 응답 파싱 실패 등 런타임 오류."""


class OfflineFallbackError(ProviderError):
    """하이브리드 모드에서 기본 프로바이더와 폴백 프로바이더가 모두 실패했을 때 발생."""

    def __init__(
        self,
        message: str,
        primary_error: Exception | None = None,
        fallback_error: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.primary_error = primary_error
        self.fallback_error = fallback_error


class ExportError(Audio2TextError):
    """출력 포맷(TXT/SRT/VTT/JSON/MD) 변환 또는 파일 저장 실패 시 발생."""


class AudioCaptureError(Audio2TextError):
    """실시간 마이크 또는 시스템 오디오(루프백) 캡처 실패 시 발생."""


class TranslationError(Audio2TextError):
    """텍스트 번역 프로바이더 실행 또는 응답 처리 실패 시 발생."""


class SummarizationError(Audio2TextError):
    """미팅 메모(요약) 생성 프로바이더 실행 또는 응답 처리 실패 시 발생."""


class WebServerError(Audio2TextError):
    """로컬 웹 UI 서버 또는 데스크톱 래퍼 실행 실패 시 발생."""
