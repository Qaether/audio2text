"""Standalone multi-speaker diarization plugin module."""

from audio2text.diarization.acoustic import AcousticDiarizer
from audio2text.diarization.base import DiarizerProvider, align_speakers
from audio2text.diarization.hybrid import HybridDiarizerProvider, create_diarizer
from audio2text.diarization.models import DiarizationResult, SpeakerTurn
from audio2text.diarization.pyannote_diarizer import DEFAULT_PYANNOTE_MODEL, PyannoteDiarizer

__all__ = [
    "AcousticDiarizer",
    "DEFAULT_PYANNOTE_MODEL",
    "DiarizationResult",
    "DiarizerProvider",
    "HybridDiarizerProvider",
    "PyannoteDiarizer",
    "SpeakerTurn",
    "align_speakers",
    "create_diarizer",
]
