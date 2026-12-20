"""독립 미팅 메모 생성 모듈 전용 데이터 계약."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audio2text.exceptions import ExportError


@dataclass(slots=True)
class ActionItem:
    """회의에서 도출된 실행 과제(Action Item)."""

    task: str
    owner: str | None = None
    due: str | None = None

    def __post_init__(self) -> None:
        self.task = self.task.strip()
        if self.owner is not None:
            self.owner = self.owner.strip() or None
        if self.due is not None:
            self.due = self.due.strip() or None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "owner": self.owner,
            "due": self.due,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionItem:
        return cls(
            task=str(data.get("task", "")),
            owner=data.get("owner"),
            due=data.get("due"),
        )


@dataclass(slots=True)
class MeetingMemo:
    """구조화된 미팅 메모 결과 모델."""

    title: str
    summary: str
    key_points: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    action_items: list[ActionItem] = field(default_factory=list)
    language: str = "ko"
    provider: str = ""
    model: str = ""
    duration: float = 0.0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    )

    def to_markdown(self) -> str:
        """미팅 메모를 읽기 쉬운 마크다운 문서로 렌더링합니다."""
        mins, secs = divmod(int(round(max(self.duration, 0.0))), 60)
        lines: list[str] = [
            f"# {self.title}",
            "",
            f"- **생성 시각:** {self.created_at}",
            f"- **회의 길이:** {mins}분 {secs}초",
            f"- **언어:** `{self.language}`",
            f"- **생성 엔진:** `{self.provider}` ({self.model})",
            "",
            "## 핵심 요약",
            "",
            self.summary.strip() or "요약 내용이 없습니다.",
            "",
            "## 주요 논의 사항",
            "",
        ]
        if self.key_points:
            for point in self.key_points:
                lines.append(f"- {point}")
        else:
            lines.append("- 기록된 주요 논의 사항이 없습니다.")

        lines.extend(["", "## 결정 사항", ""])
        if self.decisions:
            for decision in self.decisions:
                lines.append(f"- {decision}")
        else:
            lines.append("- 명시적인 결정 사항이 없습니다.")

        lines.extend(["", "## 액션 아이템", ""])
        if self.action_items:
            for item in self.action_items:
                meta_parts: list[str] = []
                if item.owner:
                    meta_parts.append(f"담당: {item.owner}")
                if item.due:
                    meta_parts.append(f"기한: {item.due}")
                meta = f" ({', '.join(meta_parts)})" if meta_parts else ""
                lines.append(f"- [ ] {item.task}{meta}")
        else:
            lines.append("- 도출된 액션 아이템이 없습니다.")

        lines.append("")
        return "\n".join(lines)

    def save_markdown(self, path: str | Path) -> Path:
        """마크다운 미팅 메모를 파일로 저장합니다."""
        dest = Path(path)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(self.to_markdown(), encoding="utf-8")
            return dest
        except OSError as exc:
            raise ExportError(f"미팅 메모 저장에 실패했습니다({dest}): {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "summary": self.summary,
            "key_points": list(self.key_points),
            "decisions": list(self.decisions),
            "action_items": [item.to_dict() for item in self.action_items],
            "language": self.language,
            "provider": self.provider,
            "model": self.model,
            "duration": self.duration,
            "created_at": self.created_at,
            "markdown": self.to_markdown(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeetingMemo:
        return cls(
            title=str(data.get("title", "미팅 메모")),
            summary=str(data.get("summary", "")),
            key_points=[str(x) for x in data.get("key_points", [])],
            decisions=[str(x) for x in data.get("decisions", [])],
            action_items=[ActionItem.from_dict(x) for x in data.get("action_items", [])],
            language=str(data.get("language", "ko")),
            provider=str(data.get("provider", "")),
            model=str(data.get("model", "")),
            duration=float(data.get("duration", 0.0)),
            created_at=str(data.get("created_at", "")),
        )
