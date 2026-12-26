"""Extensible meeting notes templates for structured summarization."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_NOTE_TEMPLATE_ID = "standard"


@dataclass(frozen=True, slots=True)
class NoteTemplate:
    """Describes a meeting notes template and its LLM structuring instruction."""

    id: str
    label: str
    description: str
    instruction: str

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
        }


DEFAULT_NOTE_TEMPLATES: tuple[NoteTemplate, ...] = (
    NoteTemplate(
        id="standard",
        label="Standard Meeting",
        description="Balanced executive summary, key discussion points, decisions, and action items.",
        instruction=(
            "Use a balanced executive meeting notes structure: concise overall summary, "
            "main discussion points, explicit decisions reached, and concrete action items with owners and due dates."
        ),
    ),
    NoteTemplate(
        id="daily_standup",
        label="Daily Standup",
        description="Yesterday's progress, today's plan, and blockers/dependencies.",
        instruction=(
            "Format the notes for a Daily Standup: summarize team status in 'summary'; "
            "list completed updates, today's planned work, and blockers clearly in 'key_points' "
            "(prefixing items with Progress:, Today:, or Blocker: as appropriate); "
            "capture unblock decisions in 'decisions'; and list follow-ups in 'action_items'."
        ),
    ),
    NoteTemplate(
        id="project_sync",
        label="Project Sync",
        description="Milestones, timeline changes, risks, owners, and next deliverables.",
        instruction=(
            "Format the notes for a Project Sync: summarize overall project health and timeline in 'summary'; "
            "highlight milestones, schedule changes, and risks/dependencies in 'key_points'; "
            "record scope or schedule approvals in 'decisions'; and capture deliverables with owners and deadlines in 'action_items'."
        ),
    ),
    NoteTemplate(
        id="client_call",
        label="Client / Sales Call",
        description="Client needs, requirements, objections, commitments, and follow-up steps.",
        instruction=(
            "Format the notes for a Client / Sales Call: summarize client context and call outcome in 'summary'; "
            "capture client requirements, pain points, budget/timeline signals, and objections in 'key_points'; "
            "record agreed commitments or commercial terms in 'decisions'; and list clear next steps in 'action_items'."
        ),
    ),
    NoteTemplate(
        id="lecture",
        label="Lecture / Study",
        description="Core concepts, structured takeaways, examples, and review items.",
        instruction=(
            "Format the notes for a Lecture or Study Session: write a clear conceptual overview in 'summary'; "
            "break down core concepts, frameworks, definitions, and notable examples in 'key_points'; "
            "capture key conclusions or takeaways in 'decisions'; and list study/review tasks or questions to explore in 'action_items'."
        ),
    ),
)

_TEMPLATE_BY_ID: dict[str, NoteTemplate] = {t.id: t for t in DEFAULT_NOTE_TEMPLATES}


def resolve_note_template(template: str | None) -> NoteTemplate:
    """Resolve a template ID or custom style instruction into a NoteTemplate."""
    cleaned = (template or "").strip()
    if not cleaned:
        return _TEMPLATE_BY_ID[DEFAULT_NOTE_TEMPLATE_ID]
    lower = cleaned.lower()
    if lower in _TEMPLATE_BY_ID:
        return _TEMPLATE_BY_ID[lower]
    return NoteTemplate(
        id=cleaned,
        label=cleaned,
        description="Custom meeting notes template.",
        instruction=f"Tailor the meeting notes specifically for this template/style: {cleaned}.",
    )


def list_note_templates() -> list[dict[str, str]]:
    """Return serializable metadata for all built-in note templates."""
    return [tmpl.to_dict() for tmpl in DEFAULT_NOTE_TEMPLATES]
