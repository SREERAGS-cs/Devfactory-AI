from dataclasses import dataclass, field
from datetime import datetime

STAGE_ORDER = [
    "requirements",
    "design",
    "coding",
    "testing",
    "debugging",
    "documentation",
]

APPROVAL_GATES = {"requirements", "design"}
CONTINUATION_STAGES = {"coding", "testing", "debugging", "documentation"}

REVIEW_TITLES = {
    "requirements": "Requirements Review (SRS)",
    "design": "Design & Architecture Review",
    "coding": "Implementation Review",
    "testing": "Testing Review",
    "debugging": "Debugging Review",
    "documentation": "Documentation Review",
}

STAGE_TITLES = {
    "requirements": "Software Requirements Specification (SRS)",
    "design": "Architecture & Software Design",
    "coding": "Application Source Code",
    "testing": "Test Suite & Verification Plan",
    "debugging": "Debugging & Quality Audit",
    "documentation": "Project Documentation",
}


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def default_extracted_info():
    return {
        "functional_requirements": [],
        "non_functional_requirements": [],
        "user_roles": [],
        "features": [],
        "technology_preferences": [],
        "constraints": [],
        "expected_outcomes": [],
    }


def default_stage_statuses():
    return {stage: "waiting" for stage in STAGE_ORDER}


@dataclass
class ProjectContext:
    initial_prompt: str
    extracted_info: dict = field(default_factory=default_extracted_info)
    clarifications: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)
    approved_decisions: list = field(default_factory=list)
    stage_outputs: dict = field(default_factory=dict)
    created_files: list = field(default_factory=list)
    stage_approvals: dict = field(default_factory=dict)
    stage_statuses: dict = field(default_factory=default_stage_statuses)
    clarified_stages: list = field(default_factory=list)
    reviewed_stages: list = field(default_factory=list)
    pending_clarification: dict | None = None
    pending_approval: dict | None = None
    pending_review: str | None = None
    modification_requests: dict = field(default_factory=dict)
    current_stage: str = "requirements"
    last_completed_stage: str | None = None
    workflow_status: str = "running"

    def merge_extracted_info(self, new_info: dict | None):
        if not isinstance(new_info, dict):
            return
        for key in default_extracted_info():
            incoming = new_info.get(key)
            if isinstance(incoming, list):
                existing = self.extracted_info.setdefault(key, [])
                for item in incoming:
                    text = str(item).strip()
                    if text and text not in existing:
                        existing.append(text)

    def add_assumptions(self, new_assumptions: list | None):
        if not isinstance(new_assumptions, list):
            return
        for item in new_assumptions:
            text = str(item).strip()
            if text and text not in self.assumptions:
                self.assumptions.append(text)

    def record_clarification(self, stage: str, questions: list, answer: str):
        self.clarifications.append(
            {
                "stage": stage,
                "questions": questions,
                "answer": answer.strip(),
                "timestamp": _now_str(),
            }
        )
        if stage not in self.clarified_stages:
            self.clarified_stages.append(stage)
        self.pending_clarification = None

    def approve_stage(self, stage: str):
        self.stage_approvals[stage] = "approved"
        self.stage_statuses[stage] = "completed"
        if stage not in self.reviewed_stages:
            self.reviewed_stages.append(stage)
        title = STAGE_TITLES.get(stage, stage.title())
        decision = f"{title} approved by user at {_now_str()}."
        if decision not in self.approved_decisions:
            self.approved_decisions.append(decision)
        self.pending_approval = None

    def acknowledge_stage_review(self, stage: str):
        if stage not in self.reviewed_stages:
            self.reviewed_stages.append(stage)
        self.pending_review = None

    def request_stage_modification(self, stage: str, feedback: str):
        self.stage_approvals[stage] = "changes_requested"
        self.modification_requests[stage] = feedback.strip()
        self.clarifications.append(
            {
                "stage": stage,
                "questions": [f"Requested modification to {STAGE_TITLES.get(stage, stage)}"],
                "answer": feedback.strip(),
                "timestamp": _now_str(),
            }
        )
        self.stage_statuses[stage] = "waiting"
        if stage in self.reviewed_stages:
            self.reviewed_stages.remove(stage)
        self.pending_approval = None
        self.pending_review = None

    def prepare_resume(self):
        """Reset interrupted/failed stage to waiting so orchestrator retries from that exact stage."""
        for stage in STAGE_ORDER:
            if self.stage_statuses.get(stage) in ("interrupted", "failed"):
                self.stage_statuses[stage] = "waiting"
                self.current_stage = stage
                break
        self.workflow_status = "running"

    def get_resume_summary(self) -> dict:
        completed = [
            STAGE_TITLES.get(s, s.title()).split(" (")[0]
            for s in STAGE_ORDER
            if self.stage_statuses.get(s) == "completed"
        ]
        resume_stage = None
        resume_state = "waiting"
        for s in STAGE_ORDER:
            st_val = self.stage_statuses.get(s, "waiting")
            if st_val != "completed":
                resume_stage = s
                resume_state = st_val
                break
        return {
            "completed_stages": completed,
            "resume_stage": resume_stage,
            "resume_state": resume_state,
        }

    def build_agent_context(self, stage_key: str) -> dict:
        ctx = {
            "initial_user_prompt": self.initial_prompt,
            "extracted_project_info": self.extracted_info,
            "user_clarifications": [
                {"stage": c["stage"], "questions": c["questions"], "answer": c["answer"]}
                for c in self.clarifications
            ],
            "assumptions_and_defaults": self.assumptions,
            "approved_decisions": self.approved_decisions,
        }

        if self.modification_requests.get(stage_key):
            ctx["requested_modifications"] = self.modification_requests[stage_key]

        if stage_key == "design" and "requirements" in self.stage_outputs:
            ctx["approved_requirements"] = self.stage_outputs["requirements"]
        elif stage_key == "coding":
            if "requirements" in self.stage_outputs:
                ctx["requirements"] = self.stage_outputs["requirements"][:3000]
            if "design" in self.stage_outputs:
                ctx["design"] = self.stage_outputs["design"][:3000]
        elif stage_key == "testing":
            if "requirements" in self.stage_outputs:
                ctx["approved_requirements"] = self.stage_outputs["requirements"][:1500]
            if "coding" in self.stage_outputs:
                ctx["code"] = self.stage_outputs["coding"][:3000]
        elif stage_key == "debugging":
            if "coding" in self.stage_outputs:
                ctx["code"] = self.stage_outputs["coding"]
            if "testing" in self.stage_outputs:
                ctx["testing"] = self.stage_outputs["testing"]
        elif stage_key == "documentation":
            for k in ("requirements", "design", "coding", "testing", "debugging"):
                if k in self.stage_outputs:
                    out_key = "code" if k == "coding" else k
                    ctx[out_key] = self.stage_outputs[k][:1000]

        return ctx

    def to_dict(self) -> dict:
        return {
            "initial_prompt": self.initial_prompt,
            "extracted_info": self.extracted_info,
            "clarifications": self.clarifications,
            "assumptions": self.assumptions,
            "approved_decisions": self.approved_decisions,
            "stage_outputs": self.stage_outputs,
            "created_files": self.created_files,
            "stage_approvals": self.stage_approvals,
            "stage_statuses": self.stage_statuses,
            "clarified_stages": self.clarified_stages,
            "reviewed_stages": self.reviewed_stages,
            "pending_clarification": self.pending_clarification,
            "pending_approval": self.pending_approval,
            "pending_review": self.pending_review,
            "modification_requests": self.modification_requests,
            "current_stage": self.current_stage,
            "last_completed_stage": self.last_completed_stage,
            "workflow_status": self.workflow_status,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ProjectContext":
        return cls(
            initial_prompt=data.get("initial_prompt", ""),
            extracted_info=data.get("extracted_info") or default_extracted_info(),
            clarifications=data.get("clarifications") or [],
            assumptions=data.get("assumptions") or [],
            approved_decisions=data.get("approved_decisions") or [],
            stage_outputs=data.get("stage_outputs") or {},
            created_files=data.get("created_files") or [],
            stage_approvals=data.get("stage_approvals") or {},
            stage_statuses=data.get("stage_statuses") or default_stage_statuses(),
            clarified_stages=data.get("clarified_stages") or [],
            reviewed_stages=data.get("reviewed_stages") or [],
            pending_clarification=data.get("pending_clarification"),
            pending_approval=data.get("pending_approval"),
            pending_review=data.get("pending_review"),
            modification_requests=data.get("modification_requests") or {},
            current_stage=data.get("current_stage", "requirements"),
            last_completed_stage=data.get("last_completed_stage"),
            workflow_status=data.get("workflow_status", "running"),
        )
