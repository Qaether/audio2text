"""Public package interface for audio2text.

Every subpackage (`audio`, `providers`, `formatters`, `realtime`, `translator`,
`summarizer`, `diarization`, `history`, `settings_store`, `web`, `desktop`) can be imported and used standalone.
"""

from audio2text.config import (
    DEFAULT_SOURCE_LANGUAGE_PRESETS,
    DEFAULT_TARGET_LANGUAGE,
    DEFAULT_TARGET_LANGUAGE_PRESETS,
    LANGUAGE_LABELS,
    TranscribeConfig,
    validate_language_code,
)
from audio2text.diarization import (
    AcousticDiarizer,
    DiarizationResult,
    DiarizerProvider,
    HybridDiarizerProvider,
    PyannoteDiarizer,
    SpeakerTurn,
    align_speakers,
    create_diarizer,
)
from audio2text.exceptions import (
    Audio2TextError,
    AudioCaptureError,
    AudioChunkError,
    AudioLoadError,
    ConfigError,
    DiarizationError,
    ExportError,
    HistoryError,
    OfflineFallbackError,
    ProviderError,
    ProviderExecutionError,
    ProviderNotAvailableError,
    SummarizationError,
    TranslationError,
    WebServerError,
)
from audio2text.history import HistoryStore, MeetingRecord, MeetingRecordSummary
from audio2text.models import AudioChunk, AudioInfo, TranscriptResult, TranscriptSegment
from audio2text.pipeline import Transcriber
from audio2text.settings_store import AppSettings, SettingsStore, get_model_presets

__version__ = "0.1.0"

__all__ = [
    "AcousticDiarizer",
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
    "DiarizationError",
    "DiarizationResult",
    "DiarizerProvider",
    "ExportError",
    "HistoryError",
    "HistoryStore",
    "HybridDiarizerProvider",
    "LANGUAGE_LABELS",
    "MeetingRecord",
    "MeetingRecordSummary",
    "OfflineFallbackError",
    "ProviderError",
    "ProviderExecutionError",
    "ProviderNotAvailableError",
    "PyannoteDiarizer",
    "SettingsStore",
    "SpeakerTurn",
    "SummarizationError",
    "TranscribeConfig",
    "Transcriber",
    "TranscriptResult",
    "TranscriptSegment",
    "TranslationError",
    "WebServerError",
    "__version__",
    "align_speakers",
    "create_diarizer",
    "get_model_presets",
    "validate_language_code",
]
