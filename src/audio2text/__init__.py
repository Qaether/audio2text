"""audio2text 공개 패키지 인터페이스.

각 하위 모듈(`audio`, `providers`, `formatters`, `realtime`, `translator`,
`summarizer`, `web`, `desktop`)은 독립적으로 import해 단독 사용할 수 있습니다.
"""

from audio2text.config import (
    DEFAULT_SOURCE_LANGUAGE_PRESETS,
    DEFAULT_TARGET_LANGUAGE,
    TranscribeConfig,
    validate_language_code,
)
from audio2text.exceptions import (
    Audio2TextError,
    AudioCaptureError,
    AudioChunkError,
    AudioLoadError,
    ConfigError,
    ExportError,
    OfflineFallbackError,
    ProviderError,
    ProviderExecutionError,
    ProviderNotAvailableError,
    SummarizationError,
    TranslationError,
    WebServerError,
)
from audio2text.models import AudioChunk, AudioInfo, TranscriptResult, TranscriptSegment
from audio2text.pipeline import Transcriber
from audio2text.settings_store import AppSettings, SettingsStore, get_model_presets

__version__ = "0.1.0"

__all__ = [
    "AppSettings",
    "Audio2TextError",
    "AudioCaptureError",
    "AudioChunk",
    "AudioChunkError",
    "AudioInfo",
    "AudioLoadError",
    "ConfigError",
    "DEFAULT_SOURCE_LANGUAGE_PRESETS",
    "DEFAULT_TARGET_LANGUAGE",
    "ExportError",
    "OfflineFallbackError",
    "ProviderError",
    "ProviderExecutionError",
    "ProviderNotAvailableError",
    "SettingsStore",
    "SummarizationError",
    "TranscribeConfig",
    "Transcriber",
    "TranscriptResult",
    "TranscriptSegment",
    "TranslationError",
    "WebServerError",
    "__version__",
    "get_model_presets",
    "validate_language_code",
]
