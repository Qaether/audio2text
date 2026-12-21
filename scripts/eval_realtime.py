"""Quantitative end-to-end evaluation harness for audio2text.

Evaluates all scenarios in `.audio2text_eval_samples/manifest.json` across:
  1. Batch file STT (CER / WER) + Acoustic Diarization (speaker count accuracy)
  2. Real-time 1x live streaming (OpenAIRealtimeTranscriber -> OpenAITranslator ->
     adaptive segmentation / Refined merges -> OpenAISummarizer meeting notes)

Outputs a concise scorecard table and writes `.audio2text_eval_samples/latest_eval_report.json`.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from audio2text.audio.loader import AudioLoader
from audio2text.diarization import AcousticDiarizer
from audio2text.providers import create_stt_provider
from audio2text.realtime.base import SyntheticCaptureBackend
from audio2text.realtime.models import RealtimeAudioChunk
from audio2text.settings_store import SettingsStore
from audio2text.web.session import MeetingSessionManager

SAMPLES_DIR = Path(".audio2text_eval_samples")
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"
REPORT_PATH = SAMPLES_DIR / "latest_eval_report.json"

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize_for_metrics(text: str) -> str:
    cleaned = _PUNCT_RE.sub("", text.lower())
    return " ".join(cleaned.split())


def _levenshtein(seq_a: list[str], seq_b: list[str]) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len(seq_b)
        for j, b in enumerate(seq_b, start=1):
            cost = 0 if a == b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    ref_chars = list(_normalize_for_metrics(reference).replace(" ", ""))
    hyp_chars = list(_normalize_for_metrics(hypothesis).replace(" ", ""))
    if not ref_chars:
        return 0.0
    return round(100.0 * _levenshtein(ref_chars, hyp_chars) / len(ref_chars), 2)


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = _normalize_for_metrics(reference).split()
    hyp_words = _normalize_for_metrics(hypothesis).split()
    if not ref_words:
        return 0.0
    return round(100.0 * _levenshtein(ref_words, hyp_words) / len(ref_words), 2)


def evaluate_scenario(entry: dict[str, Any]) -> dict[str, Any]:
    sid = entry["id"]
    wav_path = Path(entry["wav_path"])
    lang = entry["language"]
    target_lang = entry["target_language"]
    num_speakers = int(entry["num_speakers"])
    gt_text = entry["ground_truth_text"]

    pcm, info = AudioLoader(target_sample_rate=24000).load_pcm(wav_path)
    sr = info.sample_rate
    duration_s = len(pcm) / float(sr)

    # 1) Batch STT + Diarization
    cfg = SettingsStore().load().to_transcribe_config(language=lang, target_language=target_lang)
    t_b0 = time.perf_counter()
    batch_res = create_stt_provider(cfg).transcribe_file(wav_path, language=lang)
    batch_elapsed = round(time.perf_counter() - t_b0, 2)
    batch_cer = compute_cer(gt_text, batch_res.text)
    batch_wer = compute_wer(gt_text, batch_res.text)

    dia_res = AcousticDiarizer().diarize_file(
        wav_path,
        num_speakers=num_speakers if num_speakers > 1 else None,
        min_speakers=1,
        max_speakers=max(2, num_speakers),
    )

    # 2) Live 1x Realtime Replay
    frame_size = int(sr * 0.10)
    chunks = [
        RealtimeAudioChunk(
            samples=pcm[i : i + frame_size],
            sample_rate=sr,
            timestamp=i / float(sr),
            channel="remote",
        )
        for i in range(0, len(pcm), frame_size)
    ]

    with tempfile.TemporaryDirectory() as td:
        store = SettingsStore(storage_path=Path(td) / "settings.json")
        events: list[tuple[float, str, dict[str, Any]]] = []
        seg_times: dict[int, float] = {}
        tr_latencies: list[float] = []
        t_start = time.perf_counter()

        def capture_factory(source: str, **kw: object) -> SyntheticCaptureBackend:
            del source, kw
            return SyntheticCaptureBackend(
                chunks=chunks,
                sample_rate=sr,
                channel="remote",
                interval_seconds=0.10,
            )

        mgr = MeetingSessionManager(settings_store=store, capture_factory=capture_factory)

        def spy_bc(payload: dict[str, Any]) -> None:
            dt = time.perf_counter() - t_start
            tp = str(payload.get("type", ""))
            events.append((round(dt, 2), tp, payload))
            data = payload.get("data") or {}
            if tp == "segment":
                seg_times[data["id"]] = dt
            elif tp == "translation":
                eid = data["id"]
                if eid in seg_times:
                    tr_latencies.append(dt - seg_times[eid])

        mgr._broadcast = spy_bc  # type: ignore[method-assign]

        mgr.start_meeting(
            source="loopback",
            language=lang,
            target_language=target_lang,
            speaker_count=num_speakers,
            title=entry["title"],
        )
        time.sleep(duration_s + 3.0)
        final = mgr.stop_meeting(generate_memo=True)

    partials = [e for e in events if e[1] == "partial"]
    segs = [e for e in events if e[1] == "segment"]
    refines = [e for e in events if e[1] == "refine"]
    errs = [e for e in events if e[1] == "error"]
    live_text = (final.get("transcript") or {}).get("text", "")
    translated_lines = [
        str(e.get("translated_text") or "")
        for e in (final.get("entries") or [])
        if e.get("translated_text")
    ]

    live_cer = compute_cer(gt_text, live_text)
    live_wer = compute_wer(gt_text, live_text)
    avg_tr_lat = round(sum(tr_latencies) / len(tr_latencies), 2) if tr_latencies else 0.0
    ttfp = partials[0][0] if partials else None

    result = {
        "id": sid,
        "language": lang,
        "target_language": target_lang,
        "num_speakers": num_speakers,
        "duration_s": round(duration_s, 1),
        "batch_time_s": batch_elapsed,
        "batch_cer_pct": batch_cer,
        "batch_wer_pct": batch_wer,
        "diarization_detected_speakers": dia_res.num_speakers,
        "live_cer_pct": live_cer,
        "live_wer_pct": live_wer,
        "live_ttfp_s": ttfp,
        "live_avg_tr_lat_s": avg_tr_lat,
        "live_segments": len(segs),
        "live_refines": len(refines),
        "live_errors": len(errs),
        "memo_ok": bool(final.get("memo") and not final.get("memo_error")),
        "ground_truth": gt_text,
        "live_transcript": live_text,
        "live_translation_sample": " ".join(translated_lines),
        "error_messages": [e[2].get("message") for e in errs],
    }
    print(
        f"[{sid}] Batch CER={batch_cer}% WER={batch_wer}% | "
        f"Live CER={live_cer}% WER={live_wer}% TTFP={ttfp}s TR_lat={avg_tr_lat}s "
        f"segs={len(segs)} refines={len(refines)} errs={len(errs)} "
        f"dia={dia_res.num_speakers}/{num_speakers} memo={result['memo_ok']}"
    )
    return result


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise SystemExit(f"Manifest not found: {MANIFEST_PATH}. Run scripts/generate_eval_samples.py first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for entry in manifest["samples"]:
        results.append(evaluate_scenario(entry))

    REPORT_PATH.write_text(
        json.dumps({"results": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved full evaluation report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
