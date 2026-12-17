from dataclasses import dataclass, field
from typing import Any

VALID_AGENT_STATUSES = ("complete", "needs_input", "handoff", "failed")


@dataclass
class AgentResult:
    """Structured outcome returned by an agent execution step or stage."""

    status: str
    output: str = ""
    reason: str = ""
    target_stage: str | None = None
    target_agent: str | None = None
    questions: list[str] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_AGENT_STATUSES:
            raise ValueError(
                f"Invalid AgentResult status '{self.status}'. "
                f"Expected one of: {', '.join(VALID_AGENT_STATUSES)}"
            )
        if self.status == "handoff" and not (self.target_stage or self.target_agent):
            raise ValueError(
                "AgentResult with status='handoff' must specify 'target_stage' or 'target_agent'."
            )
        if self.status == "needs_input" and not (self.questions or self.reason):
            raise ValueError(
                "AgentResult with status='needs_input' must specify 'questions' or 'reason'."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "output": self.output,
            "reason": self.reason,
            "target_stage": self.target_stage,
            "target_agent": self.target_agent,
            "questions": list(self.questions),
            "tool_trace": list(self.tool_trace),
            "metadata": dict(self.metadata),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentResult":
        return cls(
            status=data["status"],
            output=data.get("output", ""),
            reason=data.get("reason", ""),
            target_stage=data.get("target_stage"),
            target_agent=data.get("target_agent"),
            questions=list(data.get("questions") or []),
            tool_trace=list(data.get("tool_trace") or []),
            metadata=dict(data.get("metadata") or {}),
            error=data.get("error"),
        )
