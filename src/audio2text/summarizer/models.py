"""Data contracts for the standalone meeting notes summarizer module."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audio2text.exceptions import ExportError


@dataclass(slots=True)
class ActionItem:
    """An action item extracted from a meeting."""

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
    """Structured meeting notes result."""

    title: str
    summary: str
    key_points: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    action_items: list[ActionItem] = field(default_factory=list)
    language: str = "ko"
    provider: str = ""
    model: str = ""
    template: str = "standard"
    duration: float = 0.0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    )

    def to_markdown(self) -> str:
        """Render structured meeting notes as Markdown."""
        mins, secs = divmod(int(round(max(self.duration, 0.0))), 60)
        lines: list[str] = [
            f"# {self.title}",
            "",
            f"- **Created:** {self.created_at}",
            f"- **Duration:** {mins}m {secs}s",
            f"- **Language:** `{self.language}`",
            f"- **Template:** `{self.template or 'standard'}`",
            f"- **Engine:** `{self.provider}` ({self.model})",
            "",
            "## Summary",
            "",
            self.summary.strip() or "No summary available.",
            "",
            "## Key Points",
            "",
        ]
        if self.key_points:
            for point in self.key_points:
                lines.append(f"- {point}")
        else:
            lines.append("- No key points recorded.")

        lines.extend(["", "## Decisions", ""])
        if self.decisions:
            for decision in self.decisions:
                lines.append(f"- {decision}")
        else:
            lines.append("- No explicit decisions recorded.")

        lines.extend(["", "## Action Items", ""])
        if self.action_items:
            for item in self.action_items:
                meta_parts: list[str] = []
                if item.owner:
                    meta_parts.append(f"Owner: {item.owner}")
                if item.due:
                    meta_parts.append(f"Due: {item.due}")
                meta = f" ({', '.join(meta_parts)})" if meta_parts else ""
                lines.append(f"- [ ] {item.task}{meta}")
        else:
            lines.append("- No action items identified.")

        lines.append("")
        return "\n".join(lines)

    def save_markdown(self, path: str | Path) -> Path:
        """Save Markdown meeting notes to a file."""
        dest = Path(path)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(self.to_markdown(), encoding="utf-8")
            return dest
        except OSError as exc:
            raise ExportError(f"Failed to save meeting notes ({dest}): {exc}") from exc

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
            "template": self.template,
            "duration": self.duration,
            "created_at": self.created_at,
            "markdown": self.to_markdown(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeetingMemo:
        return cls(
            title=str(data.get("title", "Meeting Notes")),
            summary=str(data.get("summary", "")),
            key_points=[str(x) for x in data.get("key_points", [])],
            decisions=[str(x) for x in data.get("decisions", [])],
            action_items=[ActionItem.from_dict(x) for x in data.get("action_items", [])],
            language=str(data.get("language", "ko")),
            provider=str(data.get("provider", "")),
            model=str(data.get("model", "")),
            template=str(data.get("template", "standard") or "standard"),
            duration=float(data.get("duration", 0.0)),
            created_at=str(data.get("created_at", "")),
        )
