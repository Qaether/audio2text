"""Generate 4 golden audio + ground-truth script samples for quantitative evaluation.

Creates in `.audio2text_eval_samples/` (excluded from Git):
  1. en_1spk_speech.wav / .txt      — English 1-speaker presentation
  2. en_2spk_dialogue.wav / .txt    — English 2-speaker meeting conversation
  3. ko_1spk_speech.wav / .txt      — Korean 1-speaker presentation
  4. ko_2spk_dialogue.wav / .txt    — Korean 2-speaker meeting conversation
  + manifest.json with exact ground-truth text and speaker turns.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from audio2text.audio.loader import AudioLoader
from audio2text.config import load_env_values

SAMPLE_RATE = 24000
OUTPUT_DIR = Path(".audio2text_eval_samples")

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "en_1spk_speech",
        "title": "English 1-Speaker Speech",
        "language": "en",
        "target_language": "ko",
        "num_speakers": 1,
        "turns": [
            {
                "speaker": "Speaker 1",
                "voice": "alloy",
                "pause_after": 0.4,
                "text": (
                    "Good afternoon everyone. Today I want to share our Q3 engineering update "
                    "and the roadmap for our new real-time translation platform."
                ),
            },
            {
                "speaker": "Speaker 1",
                "voice": "alloy",
                "pause_after": 0.5,
                "text": (
                    "Over the past six weeks, we reduced streaming latency by forty percent "
                    "while keeping transcription accuracy above ninety five percent across seven languages."
                ),
            },
            {
                "speaker": "Speaker 1",
                "voice": "alloy",
                "pause_after": 0.2,
                "text": (
                    "Next month we will roll out automatic meeting notes and speaker diarization "
                    "for all Windows and macOS desktop users."
                ),
            },
        ],
    },
    {
        "id": "en_2spk_dialogue",
        "title": "English 2-Speaker Meeting Dialogue",
        "language": "en",
        "target_language": "ko",
        "num_speakers": 2,
        "turns": [
            {
                "speaker": "Speaker 1",
                "voice": "alloy",
                "pause_after": 0.45,
                "text": "Hi David, did you finish reviewing the server deployment checklist for Friday?",
            },
            {
                "speaker": "Speaker 2",
                "voice": "onyx",
                "pause_after": 0.45,
                "text": "Yes, I checked everything this morning. The database migration is ready, and latency looks solid.",
            },
            {
                "speaker": "Speaker 1",
                "voice": "alloy",
                "pause_after": 0.45,
                "text": "Great. Let's confirm the launch for Friday at ten AM, and can you share the release notes by Thursday?",
            },
            {
                "speaker": "Speaker 2",
                "voice": "onyx",
                "pause_after": 0.2,
                "text": "Sure, I will prepare the release notes and send them to the whole team tomorrow afternoon.",
            },
        ],
    },
    {
        "id": "ko_1spk_speech",
        "title": "Korean 1-Speaker Speech",
        "language": "ko",
        "target_language": "en",
        "num_speakers": 1,
        "turns": [
            {
                "speaker": "Speaker 1",
                "voice": "nova",
                "pause_after": 0.4,
                "text": (
                    "안녕하세요 여러분. 오늘은 3분기 제품 개발 현황과 "
                    "실시간 다국어 회의 번역 시스템의 향후 계획을 공유드리겠습니다."
                ),
            },
            {
                "speaker": "Speaker 1",
                "voice": "nova",
                "pause_after": 0.5,
                "text": (
                    "지난 두 달 동안 오디오 처리 구조를 개선해서 응답 지연을 크게 줄였고, "
                    "한국어와 영어는 물론 일본어와 중국어 번역 품질도 안정화했습니다."
                ),
            },
            {
                "speaker": "Speaker 1",
                "voice": "nova",
                "pause_after": 0.2,
                "text": (
                    "다음 주부터는 회의 종료 후 자동 회의록 생성과 화자 분리 기능을 "
                    "전사 팀원들에게 순차적으로 배포할 예정입니다."
                ),
            },
        ],
    },
    {
        "id": "ko_2spk_dialogue",
        "title": "Korean 2-Speaker Meeting Dialogue",
        "language": "ko",
        "target_language": "en",
        "num_speakers": 2,
        "turns": [
            {
                "speaker": "Speaker 1",
                "voice": "nova",
                "pause_after": 0.45,
                "text": "김 팀장님, 이번 주 금요일에 예정된 고객사 데모 준비는 잘 되고 있나요?",
            },
            {
                "speaker": "Speaker 2",
                "voice": "onyx",
                "pause_after": 0.45,
                "text": "네, 실시간 자막 화면과 회의록 저장 기능까지 모두 점검을 마쳤고 속도도 안정적입니다.",
            },
            {
                "speaker": "Speaker 1",
                "voice": "nova",
                "pause_after": 0.45,
                "text": "좋습니다. 그럼 데모 일정은 금요일 오전 10시로 확정하고, 발표 자료는 목요일까지 공유 부탁드립니다.",
            },
            {
                "speaker": "Speaker 2",
                "voice": "onyx",
                "pause_after": 0.2,
                "text": "알겠습니다. 제가 내일 오후까지 최종 발표 자료를 정리해서 팀 채널에 올려두겠습니다.",
            },
        ],
    },
]


def _synthesize_pcm24(client: OpenAI, text: str, voice: str) -> np.ndarray:
    """Synthesize clean 24 kHz mono float32 PCM using OpenAI TTS."""
    resp = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text,
        response_format="pcm",
    )
    raw_bytes = resp.read()
    pcm16 = np.frombuffer(raw_bytes, dtype="<i2")
    return (pcm16.astype(np.float32) / 32768.0).reshape(-1)


def main() -> None:
    env = load_env_values()
    api_key = env.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required in .env.local or environment variables.")

    client = OpenAI(api_key=api_key, timeout=60.0)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []
    lead_silence = np.zeros(int(SAMPLE_RATE * 0.3), dtype=np.float32)

    for scenario in SCENARIOS:
        sid = scenario["id"]
        audio_parts: list[np.ndarray] = [lead_silence]
        cursor = len(lead_silence) / float(SAMPLE_RATE)
        turn_records: list[dict[str, Any]] = []
        script_lines: list[str] = []

        for turn in scenario["turns"]:
            pcm = _synthesize_pcm24(client, turn["text"], turn["voice"])
            dur = len(pcm) / float(SAMPLE_RATE)
            turn_records.append(
                {
                    "speaker": turn["speaker"],
                    "voice": turn["voice"],
                    "start": round(cursor, 3),
                    "end": round(cursor + dur, 3),
                    "text": turn["text"],
                }
            )
            script_lines.append(f"[{turn['speaker']}] {turn['text']}")
            audio_parts.append(pcm)
            cursor += dur

            pause_s = float(turn.get("pause_after", 0.3))
            if pause_s > 0:
                pause_arr = np.zeros(int(SAMPLE_RATE * pause_s), dtype=np.float32)
                audio_parts.append(pause_arr)
                cursor += pause_s

        full_pcm = np.concatenate(audio_parts, axis=0)
        wav_path = OUTPUT_DIR / f"{sid}.wav"
        txt_path = OUTPUT_DIR / f"{sid}.txt"
        AudioLoader.write_wav(full_pcm, wav_path, sample_rate=SAMPLE_RATE)
        txt_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")

        full_text = " ".join(t["text"] for t in scenario["turns"])
        manifest_entries.append(
            {
                "id": sid,
                "title": scenario["title"],
                "language": scenario["language"],
                "target_language": scenario["target_language"],
                "num_speakers": scenario["num_speakers"],
                "duration_seconds": round(len(full_pcm) / float(SAMPLE_RATE), 2),
                "wav_path": str(wav_path),
                "script_path": str(txt_path),
                "ground_truth_text": full_text,
                "turns": turn_records,
            }
        )
        print(f"Generated: {wav_path} ({len(full_pcm) / SAMPLE_RATE:.1f}s) + {txt_path}")

    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps({"sample_rate": SAMPLE_RATE, "samples": manifest_entries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
