"""Zero-dependency offline acoustic speaker diarization using pure NumPy.

Extracts voice-signature features (Log-Mel filterbank MFCCs, spectral centroid,
and autocorrelation pitch statistics) per speech segment and clusters speakers
via cosine-distance agglomerative clustering.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from audio2text.audio.loader import AudioLoader
from audio2text.diarization.base import DiarizerProvider, _canonicalize_speaker_labels
from audio2text.diarization.models import DiarizationResult, SpeakerTurn
from audio2text.exceptions import AudioLoadError, DiarizationError
from audio2text.models import TranscriptSegment

_SAMPLE_RATE = 16000
_N_FFT = 512
_HOP_LENGTH = 160  # 10ms at 16kHz
_WIN_LENGTH = 400  # 25ms at 16kHz
_N_MELS = 24
_N_MFCC = 13


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _build_mel_filterbank(
    sample_rate: int = _SAMPLE_RATE,
    n_fft: int = _N_FFT,
    n_mels: int = _N_MELS,
    fmin: float = 80.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    """Create a triangular mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    n_bins = n_fft // 2 + 1
    mel_points = np.linspace(float(_hz_to_mel(fmin)), float(_hz_to_mel(fmax)), n_mels + 2)
    hz_points = np.asarray(_mel_to_hz(mel_points), dtype=np.float64)
    bin_indices = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bin_indices[m - 1], bin_indices[m], bin_indices[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
        if left == center == right:
            fb[m - 1, center] = 1.0
    return fb


def _build_dct_matrix(n_mfcc: int = _N_MFCC, n_mels: int = _N_MELS) -> np.ndarray:
    """Type-II orthogonal DCT matrix of shape (n_mfcc, n_mels)."""
    k = np.arange(n_mfcc)[:, None]
    n = np.arange(n_mels)[None, :]
    dct = np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * n_mels))
    dct[0] *= np.sqrt(1.0 / n_mels)
    dct[1:] *= np.sqrt(2.0 / n_mels)
    return dct


_MEL_FB = _build_mel_filterbank()
_DCT_MAT = _build_dct_matrix()
_FREQ_BINS = np.fft.rfftfreq(_N_FFT, d=1.0 / _SAMPLE_RATE)


def _estimate_pitch_hz(frame: np.ndarray, sample_rate: int = _SAMPLE_RATE) -> float:
    """Estimate frame fundamental frequency in [70 Hz, 500 Hz] via normalized autocorrelation."""
    energy = float(np.dot(frame, frame))
    if energy < 1e-6:
        return 0.0
    corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
    min_lag = max(1, int(sample_rate / 500.0))
    max_lag = min(len(corr) - 1, int(sample_rate / 70.0))
    if max_lag <= min_lag:
        return 0.0
    segment = corr[min_lag:max_lag]
    peak_idx = int(np.argmax(segment))
    peak_val = float(segment[peak_idx])
    if peak_val / energy < 0.25:
        return 0.0
    return float(sample_rate / (min_lag + peak_idx))


def _extract_voice_embedding(samples: np.ndarray, sample_rate: int = _SAMPLE_RATE) -> np.ndarray:
    """Extract a fixed-length L2-normalized acoustic voice embedding from 16kHz mono PCM."""
    if samples.size < _WIN_LENGTH:
        padded = np.zeros(_WIN_LENGTH, dtype=np.float64)
        padded[: samples.size] = samples
        audio = padded
    else:
        audio = samples.astype(np.float64, copy=False)

    # Pre-emphasis filter highlights vocal tract formants
    emphasized = np.empty_like(audio)
    emphasized[0] = audio[0]
    emphasized[1:] = audio[1:] - 0.97 * audio[:-1]

    n_frames = max(1, 1 + (len(emphasized) - _WIN_LENGTH) // _HOP_LENGTH)
    window = np.hanning(_WIN_LENGTH)

    frames = np.zeros((n_frames, _WIN_LENGTH), dtype=np.float64)
    for idx in range(n_frames):
        start = idx * _HOP_LENGTH
        frames[idx] = emphasized[start : start + _WIN_LENGTH] * window

    # Power spectrum -> Mel energies -> Log -> MFCC
    mag_spec = np.abs(np.fft.rfft(frames, n=_N_FFT, axis=1))
    power_spec = (mag_spec**2) / _N_FFT
    mel_energies = np.maximum(power_spec @ _MEL_FB.T, 1e-10)
    log_mel = np.log(mel_energies)
    mfcc = log_mel @ _DCT_MAT.T  # (n_frames, n_mfcc)

    # Filter out near-silent frames when computing voice statistics
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    rms_thresh = max(1e-4, float(np.percentile(frame_rms, 30)) * 0.5)
    active_mask = frame_rms >= rms_thresh
    if not np.any(active_mask):
        active_mask = np.ones(n_frames, dtype=bool)

    active_mfcc = mfcc[active_mask]
    active_mag = mag_spec[active_mask]

    # Exclude c0 (pure loudness) from speaker identity so volume differences don't split speakers
    mfcc_body = active_mfcc[:, 1:]
    mfcc_mean = np.mean(mfcc_body, axis=0)
    mfcc_std = np.std(mfcc_body, axis=0)

    # Spectral centroid (normalized to [0, 1])
    mag_sum = np.maximum(np.sum(active_mag, axis=1), 1e-10)
    centroids = (active_mag @ _FREQ_BINS) / mag_sum / (sample_rate * 0.5)
    centroid_mean = float(np.mean(centroids))
    centroid_std = float(np.std(centroids))

    # Pitch statistics on a subsample of active frames (fast on CPU)
    active_indices = np.flatnonzero(active_mask)
    step = max(1, len(active_indices) // 30)
    pitches = [
        p
        for p in (_estimate_pitch_hz(audio[i * _HOP_LENGTH : i * _HOP_LENGTH + _WIN_LENGTH], sample_rate) for i in active_indices[::step])
        if p > 0.0
    ]
    pitch_med = float(np.median(pitches)) / 300.0 if pitches else 0.0
    pitch_std = float(np.std(pitches)) / 100.0 if len(pitches) > 1 else 0.0

    # Emphasize spectral/pitch cues alongside MFCC profile
    vec = np.concatenate(
        [
            mfcc_mean,
            mfcc_std * 0.5,
            np.array([centroid_mean * 4.0, centroid_std * 2.0, pitch_med * 4.0, pitch_std * 1.5], dtype=np.float64),
        ]
    )
    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec = vec / norm
    return vec


def _cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance matrix in [0, 2] for L2-normalized rows."""
    sim = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return dist


def _agglomerative_cluster(
    dist_matrix: np.ndarray,
    *,
    num_speakers: int | None,
    min_speakers: int,
    max_speakers: int,
    distance_threshold: float,
) -> list[int]:
    """Average-linkage agglomerative clustering on a cosine distance matrix."""
    n = dist_matrix.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [0]

    target_min = max(1, min(min_speakers, n))
    target_max = max(target_min, min(max_speakers, n))
    if num_speakers is not None:
        target_k = max(1, min(num_speakers, n))
    else:
        target_k = None

    clusters: list[list[int]] = [[i] for i in range(n)]

    while len(clusters) > 1:
        if target_k is not None and len(clusters) <= target_k:
            break

        best_i, best_j = 0, 1
        best_dist = float("inf")
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                sub = dist_matrix[np.ix_(clusters[i], clusters[j])]
                d = float(np.mean(sub))
                if d < best_dist:
                    best_dist = d
                    best_i, best_j = i, j

        if target_k is None:
            # Stop automatically if within [target_min, target_max] and closest clusters are clearly distinct
            if len(clusters) <= target_max and best_dist > distance_threshold:
                break
            if len(clusters) <= target_min:
                break

        clusters[best_i].extend(clusters[best_j])
        del clusters[best_j]

    labels = [0] * n
    for cluster_idx, members in enumerate(clusters):
        for m in members:
            labels[m] = cluster_idx
    return labels


def _detect_speech_windows(
    samples: np.ndarray,
    sample_rate: int = _SAMPLE_RATE,
    frame_ms: float = 30.0,
    min_speech_seconds: float = 0.4,
    min_silence_seconds: float = 0.4,
    max_window_seconds: float = 10.0,
) -> list[tuple[float, float]]:
    """Simple energy-based speech segmentation when no transcript segments are provided."""
    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return []

    framed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed.astype(np.float64) ** 2, axis=1))
    peak = float(np.max(rms))
    if peak < 1e-4:
        return []
    thresh = max(0.01, peak * 0.12)

    min_silence_frames = max(1, int(min_silence_seconds * 1000.0 / frame_ms))
    windows: list[tuple[float, float]] = []
    in_speech = False
    start_f = 0
    silence_count = 0

    for i, val in enumerate(rms):
        if val >= thresh:
            if not in_speech:
                in_speech = True
                start_f = i
            silence_count = 0
        elif in_speech:
            silence_count += 1
            if silence_count >= min_silence_frames:
                end_f = i - silence_count + 1
                s_sec = start_f * frame_ms / 1000.0
                e_sec = end_f * frame_ms / 1000.0
                if e_sec - s_sec >= min_speech_seconds:
                    windows.append((s_sec, e_sec))
                in_speech = False
                silence_count = 0

    if in_speech:
        s_sec = start_f * frame_ms / 1000.0
        e_sec = n_frames * frame_ms / 1000.0
        if e_sec - s_sec >= min_speech_seconds:
            windows.append((s_sec, e_sec))

    # Split overly long windows so multi-speaker turns inside one continuous region can be separated
    chunked: list[tuple[float, float]] = []
    for s, e in windows:
        cur = s
        while cur < e:
            nxt = min(e, cur + max_window_seconds)
            if nxt - cur >= min_speech_seconds or not chunked:
                chunked.append((cur, nxt))
            cur = nxt
    return chunked


class AcousticDiarizer(DiarizerProvider):
    """Offline, zero-extra-dependency speaker diarizer based on acoustic voice clustering."""

    def __init__(
        self,
        *,
        distance_threshold: float = 0.22,
        speaker_prefix: str = "Speaker",
    ) -> None:
        if not (0.0 < distance_threshold < 2.0):
            raise DiarizationError(f"distance_threshold must be in (0, 2): {distance_threshold}")
        self._distance_threshold = distance_threshold
        self._speaker_prefix = speaker_prefix

    @property
    def name(self) -> str:
        return "local:acoustic"

    @property
    def model_name(self) -> str:
        return "mfcc-agglomerative-v1"

    def is_available(self) -> bool:
        return True

    def diarize_file(
        self,
        audio_path: str | Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int = 1,
        max_speakers: int = 6,
        segments: list[TranscriptSegment] | None = None,
    ) -> DiarizationResult:
        if num_speakers is not None and num_speakers < 1:
            raise DiarizationError(f"num_speakers must be >= 1: {num_speakers}")
        if min_speakers < 1 or max_speakers < min_speakers:
            raise DiarizationError(
                f"Invalid speaker bounds: min_speakers={min_speakers}, max_speakers={max_speakers}"
            )

        try:
            samples, info = AudioLoader(target_sample_rate=_SAMPLE_RATE).load_pcm(audio_path)
            sr = info.sample_rate
        except AudioLoadError as exc:
            raise DiarizationError(f"Failed to load audio for diarization: {exc}") from exc
        except Exception as exc:
            raise DiarizationError(f"Unexpected error loading audio for diarization: {exc}") from exc

        total_duration = len(samples) / float(sr)
        if total_duration <= 0.0:
            raise DiarizationError("Audio contains no samples for diarization.")

        if segments:
            windows = [
                (max(0.0, seg.start), min(total_duration, max(seg.start + 0.05, seg.end)))
                for seg in segments
            ]
        else:
            windows = _detect_speech_windows(samples, sample_rate=sr)

        if not windows:
            return DiarizationResult(
                turns=[],
                num_speakers=0,
                provider=self.name,
                model=self.model_name,
            )

        embeddings: list[np.ndarray] = []
        for start_s, end_s in windows:
            s_idx = max(0, min(len(samples) - 1, int(start_s * sr)))
            e_idx = max(s_idx + 1, min(len(samples), int(end_s * sr)))
            embeddings.append(_extract_voice_embedding(samples[s_idx:e_idx], sample_rate=sr))

        emb_matrix = np.vstack(embeddings)
        dist_matrix = _cosine_distance_matrix(emb_matrix)
        labels = _agglomerative_cluster(
            dist_matrix,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            distance_threshold=self._distance_threshold,
        )

        raw_turns = [
            SpeakerTurn(start=w[0], end=w[1], speaker=f"cluster_{lbl}")
            for w, lbl in zip(windows, labels, strict=True)
        ]
        turns = _canonicalize_speaker_labels(raw_turns, prefix=self._speaker_prefix)
        return DiarizationResult(
            turns=turns,
            provider=self.name,
            model=self.model_name,
        )
