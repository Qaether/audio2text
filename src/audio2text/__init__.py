"""Public package interface for audio2text.

Every subpackage (`audio`, `providers`, `formatters`, `realtime`, `translator`,
`summarizer`, `settings_store`, `web`, `desktop`) can be imported and used standalone.
"""

from audio2text.config import (
    DEFAULT_SOURCE_LANGUAGE_PRESETS,
    DEFAULT_TARGET_LANGUAGE,
    DEFAULT_TARGET_LANGUAGE_PRESETS,
    LANGUAGE_LABELS,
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
    "DEFAULT_TARGET_LANGUAGE_PRESETS",
    "ExportError",
    "LANGUAGE_LABELS",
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
