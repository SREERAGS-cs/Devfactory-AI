from datetime import datetime
import json
from pathlib import Path
import re
import time
import traceback

from backend.agents.requirements_agent import RequirementsAgent
from backend.agents.design_agent import DesignAgent
from backend.agents.coding_agent import CodingAgent
from backend.agents.testing_agent import TestingAgent
from backend.agents.debugging_agent import DebuggingAgent
from backend.agents.documentation_agent import DocumentationAgent
from backend.orchestrator.project_context import (
    APPROVAL_GATES,
    STAGE_ORDER,
    STAGE_TITLES,
    ProjectContext,
)
from backend.services.llm_service import LLMAPIError, LLMTimeoutError, generate_response
from backend.tools.code_extractor import _redact_secrets, extract_and_save_files


class CodeExtractionError(ValueError):
    """Raised when generated code cannot be extracted or saved to the workspace."""


def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

STAGE_CLARIFICATION_GUIDANCE = {
    "requirements": "Clarify only essential business rules, core user roles, or primary functional scope if genuinely missing or ambiguous.",
    "design": "Clarify only major architecture, database, or technology stack decisions if not already specified or clearly inferable from requirements.",
    "coding": "Clarify only implementation-specific uncertainties that cannot be resolved from the approved requirements and design.",
    "testing": "Clarify expected behavior only if it cannot be determined from approved requirements and generated code.",
    "debugging": "Ask for user input only if a defect or ambiguity cannot be resolved from the available code and test results.",
    "documentation": "Request missing project-specific details only when required and not present in the codebase or context.",
}


def _log_status_event(stage_key, prev_status, new_status, session_id=None):
    sid_txt = f"[session={session_id}] " if session_id is not None else ""
    print(
        f"[{_ts()}] [STATUS EVENT] {sid_txt}{stage_key.title()}: "
        f"{str(prev_status).upper()} -> {str(new_status).upper()}",
        flush=True,
    )


def _parse_json_object(raw_text):
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return json.loads(cleaned)


class SoftwareFactory:

    def __init__(self, workspace_path=None):
        self.workspace_path = workspace_path
        self.last_created_files = []
        self.requirements_agent = RequirementsAgent()
        self.design_agent = DesignAgent()
        self.coding_agent = CodingAgent()
        self.testing_agent = TestingAgent()
        self.debugging_agent = DebuggingAgent()
        self.documentation_agent = DocumentationAgent()

    def _run_stage(self, stage_key, fn, status_callback=None):
        if status_callback:
            status_callback(stage_key, "running", None)
        try:
            output = fn()
        except Exception as exc:
            if status_callback:
                status_callback(stage_key, "failed", str(exc))
            raise
        if status_callback:
            status_callback(stage_key, "completed", output)
        return output

    def _assess_stage_readiness(self, stage_key: str, project_context: ProjectContext) -> dict:
        system_prompt = (
            "You are a senior Principal Software Engineer performing adaptive context analysis "
            "before executing an SDLC stage.\n"
            "Return ONLY valid JSON with this exact schema:\n"
            "{\n"
            '  "extracted_info": {\n'
            '    "functional_requirements": [],\n'
            '    "non_functional_requirements": [],\n'
            '    "user_roles": [],\n'
            '    "features": [],\n'
            '    "technology_preferences": [],\n'
            '    "constraints": [],\n'
            '    "expected_outcomes": []\n'
            "  },\n"
            '  "sufficient": true,\n'
            '  "questions": [],\n'
            '  "assumptions": [],\n'
            '  "reason": ""\n'
            "}\n\n"
            "CRITICAL RULES:\n"
            "1. Analyze everything already provided in initial_user_prompt, extracted_project_info, "
            "user_clarifications, approved_decisions, and prior_stage_outputs.\n"
            "2. NEVER ask for information that is already stated OR can be clearly inferred.\n"
            "3. NEVER repeat a question already answered in user_clarifications.\n"
            "4. If sufficient information is available to proceed responsibly, set sufficient=true and questions=[].\n"
            "5. For non-critical details, make a sensible engineering default, list it in assumptions, and keep sufficient=true.\n"
            "6. Only set sufficient=false and include 1 to 3 concise, high-impact questions if missing info "
            "materially changes functionality, architecture, or implementation."
        )

        payload = {
            "current_stage": stage_key,
            "stage_guidance": STAGE_CLARIFICATION_GUIDANCE.get(stage_key, ""),
            "initial_user_prompt": project_context.initial_prompt,
            "extracted_project_info": project_context.extracted_info,
            "user_clarifications": project_context.clarifications,
            "assumptions": project_context.assumptions,
            "approved_decisions": project_context.approved_decisions,
            "prior_stage_outputs": {
                k: v[:1800] for k, v in project_context.stage_outputs.items()
            },
        }

        print(f"[{_ts()}] [Orchestrator] Assessing readiness for '{stage_key}'...", flush=True)
        start = time.perf_counter()
        try:
            raw = generate_response(system_prompt, json.dumps(payload, indent=2), timeout=30)
            elapsed = time.perf_counter() - start
            print(
                f"[{_ts()}] [Orchestrator] Readiness assessment for '{stage_key}' finished in {elapsed:.2f}s.",
                flush=True,
            )
            parsed = _parse_json_object(raw)
            if not isinstance(parsed, dict):
                return {"sufficient": True, "questions": [], "assumptions": [], "reason": ""}
            return {
                "extracted_info": parsed.get("extracted_info"),
                "sufficient": bool(parsed.get("sufficient", True)),
                "questions": [str(q).strip() for q in (parsed.get("questions") or []) if str(q).strip()][:3],
                "assumptions": [str(a).strip() for a in (parsed.get("assumptions") or []) if str(a).strip()],
                "reason": str(parsed.get("reason") or "").strip(),
            }
        except Exception as exc:
            elapsed = time.perf_counter() - start
            print(
                f"[{_ts()}] [Orchestrator] Readiness assessment for '{stage_key}' skipped after {elapsed:.2f}s: {exc}",
                flush=True,
            )
            return {"sufficient": True, "questions": [], "assumptions": [], "reason": ""}

    def _execute_stage_agent(
        self,
        stage_key: str,
        project_context: ProjectContext,
        progress_callback=None,
        session_id=None,
    ) -> str:
        if progress_callback:
            progress_callback(f"Preparing {stage_key} context")
        ctx = project_context.build_agent_context(stage_key)

        if stage_key == "requirements":
            task = (
                "Analyze the project context and produce a clear, complete Software Requirements Specification (SRS). "
                "Incorporate all user clarifications, approved decisions, and explicitly note any engineering assumptions."
            )
            return self.requirements_agent.run(task, context=ctx, progress_callback=progress_callback)

        if stage_key == "design":
            task = (
                "Create the software architecture and technical design based on the approved requirements "
                "and shared project context."
            )
            return self.design_agent.run(task, context=ctx, progress_callback=progress_callback)

        if stage_key == "coding":
            ws_abs = str(Path(self.workspace_path).resolve()) if self.workspace_path else str(Path("workspace").resolve())
            print(
                f"[{_ts()}] [CODING TRACE 1/9] Before CodingAgent.run() "
                f"(session={session_id}, workspace={ws_abs})",
                flush=True,
            )
            code_output = self.coding_agent.run(
                "Generate the application source code based on the approved requirements and design.",
                context=ctx,
                progress_callback=progress_callback,
            )
            print(
                f"[{_ts()}] [CODING TRACE 2/9] After CodingAgent.run() returned",
                flush=True,
            )
            safe_preview = _redact_secrets((code_output or "")[:1500])
            print(
                f"[{_ts()}] [CODING TRACE 3/9] Raw response length={len(code_output or '')} chars. "
                f"Preview (first 1500 chars):\n{safe_preview}",
                flush=True,
            )

            # Preserve raw output immediately so partial results survive extraction errors
            project_context.stage_outputs["coding"] = code_output

            if progress_callback:
                progress_callback("Extracting and saving source files")
            print(
                f"[{_ts()}] [CODING TRACE 4/9] Before extract_and_save_files() (workspace={ws_abs})",
                flush=True,
            )
            print(
                f"[{_ts()}] [CODING TRACE 6/9] Before saving files to workspace={ws_abs}",
                flush=True,
            )

            try:
                created_files = extract_and_save_files(
                    code_output,
                    workspace_path=self.workspace_path,
                )
            except Exception as exc:
                print(
                    f"[{_ts()}] [Orchestrator] Code extraction/save failed: {exc}",
                    flush=True,
                )
                traceback.print_exc()
                raise CodeExtractionError(f"Code extraction failed: {exc}") from exc

            extracted_names = [
                item.replace("File created successfully: ", "").strip()
                for item in created_files
            ]
            saved_abs_paths = [str((Path(ws_abs) / name).resolve()) for name in extracted_names]
            print(
                f"[{_ts()}] [CODING TRACE 5/9] After extraction: {len(extracted_names)} files -> {extracted_names}",
                flush=True,
            )
            print(
                f"[{_ts()}] [CODING TRACE 7/9] After saving: absolute paths -> {saved_abs_paths}",
                flush=True,
            )

            self.last_created_files = created_files
            project_context.created_files = created_files
            return code_output

        if stage_key == "testing":
            return self.testing_agent.run(
                "Analyze the approved requirements and generated code and create essential test cases.",
                context=ctx,
                progress_callback=progress_callback,
            )

        if stage_key == "debugging":
            return self.debugging_agent.run(
                "Analyze the code and testing results for bugs.",
                context=ctx,
                progress_callback=progress_callback,
            )

        if stage_key == "documentation":
            return self.documentation_agent.run(
                "Generate concise project documentation.",
                context=ctx,
                progress_callback=progress_callback,
            )

        raise ValueError(f"Unknown stage: {stage_key}")

    def run_until_pause(self, project_context: ProjectContext, status_callback=None, session_id=None) -> str:
        """Execute stages sequentially until completion, a clarification pause, or an approval gate."""
        for stage_key in STAGE_ORDER:
            project_context.current_stage = stage_key
            stage_status = project_context.stage_statuses.get(stage_key, "waiting")

            if stage_status == "completed":
                project_context.last_completed_stage = stage_key
                if stage_key in APPROVAL_GATES and project_context.stage_approvals.get(stage_key) != "approved":
                    project_context.workflow_status = "awaiting_approval"
                    project_context.pending_approval = {
                        "stage": stage_key,
                        "title": STAGE_TITLES.get(stage_key, stage_key.title()),
                        "deliverable": project_context.stage_outputs.get(stage_key, ""),
                    }
                    if status_callback:
                        status_callback(stage_key, "completed", project_context.stage_outputs.get(stage_key, ""))
                    return "awaiting_approval"
                if stage_key not in project_context.reviewed_stages:
                    project_context.workflow_status = "stage_review"
                    project_context.pending_review = stage_key
                    if status_callback:
                        status_callback(stage_key, "completed", project_context.stage_outputs.get(stage_key, ""))
                    return "stage_review"
                continue

            # Adaptive clarification check (only once per stage unless user requests modifications)
            if stage_key not in project_context.clarified_stages:
                assessment = self._assess_stage_readiness(stage_key, project_context)
                project_context.merge_extracted_info(assessment.get("extracted_info"))
                project_context.add_assumptions(assessment.get("assumptions"))

                if not assessment.get("sufficient", True) and assessment.get("questions"):
                    prev_st = project_context.stage_statuses.get(stage_key, "waiting")
                    project_context.stage_statuses[stage_key] = "needs_input"
                    project_context.workflow_status = "needs_input"
                    _log_status_event(stage_key, prev_st, "needs_input", session_id=session_id)
                    project_context.pending_clarification = {
                        "stage": stage_key,
                        "questions": assessment["questions"],
                        "assumptions": assessment.get("assumptions", []),
                        "reason": assessment.get("reason", ""),
                    }
                    if status_callback:
                        status_callback(stage_key, "needs_input", project_context.pending_clarification)
                    return "needs_input"
                else:
                    if stage_key not in project_context.clarified_stages:
                        project_context.clarified_stages.append(stage_key)

            stage_start = time.perf_counter()
            stage_label = stage_key.title()
            prev_st = project_context.stage_statuses.get(stage_key, "waiting")
            project_context.stage_statuses[stage_key] = "running"
            project_context.workflow_status = "running"
            print(f"[ORCHESTRATOR] {stage_label} execution started", flush=True)
            _log_status_event(stage_key, prev_st, "running", session_id=session_id)

            def _emit_phase(phase_msg):
                if status_callback and project_context.stage_statuses.get(stage_key) == "running":
                    elapsed = round(time.perf_counter() - stage_start, 1)
                    status_callback(
                        stage_key,
                        "running",
                        {"message": phase_msg, "elapsed": elapsed},
                    )

            _emit_phase(f"Starting {stage_key} stage")
            try:
                output = self._execute_stage_agent(
                    stage_key,
                    project_context,
                    progress_callback=_emit_phase,
                    session_id=session_id,
                )
            except LLMTimeoutError as exc:
                project_context.stage_statuses[stage_key] = "failed"
                project_context.workflow_status = "failed"
                _log_status_event(stage_key, "running", "failed", session_id=session_id)
                if status_callback:
                    status_callback(stage_key, "failed", f"Timeout: {exc}")
                raise
            except LLMAPIError as exc:
                project_context.stage_statuses[stage_key] = "failed"
                project_context.workflow_status = "failed"
                _log_status_event(stage_key, "running", "failed", session_id=session_id)
                if status_callback:
                    status_callback(stage_key, "failed", f"API Error: {exc}")
                raise
            except CodeExtractionError as exc:
                project_context.stage_statuses[stage_key] = "failed"
                project_context.workflow_status = "failed"
                _log_status_event(stage_key, "running", "failed", session_id=session_id)
                if status_callback:
                    status_callback(stage_key, "failed", f"Extraction Error: {exc}")
                raise
            except Exception as exc:
                project_context.stage_statuses[stage_key] = "failed"
                project_context.workflow_status = "failed"
                _log_status_event(stage_key, "running", "failed", session_id=session_id)
                if status_callback:
                    status_callback(stage_key, "failed", str(exc))
                raise

            print(f"[ORCHESTRATOR] {stage_label} function returned successfully", flush=True)
            project_context.stage_outputs[stage_key] = output
            project_context.last_completed_stage = stage_key
            project_context.stage_statuses[stage_key] = "completed"
            _log_status_event(stage_key, "running", "completed", session_id=session_id)

            if stage_key in APPROVAL_GATES:
                project_context.stage_approvals[stage_key] = "pending"
                project_context.workflow_status = "awaiting_approval"
                project_context.pending_approval = {
                    "stage": stage_key,
                    "title": STAGE_TITLES.get(stage_key, stage_key.title()),
                    "deliverable": output,
                }
                if status_callback:
                    print(f"[ORCHESTRATOR] Sending {stage_label} COMPLETED callback", flush=True)
                    status_callback(stage_key, "completed", output)
                return "awaiting_approval"

            project_context.workflow_status = "stage_review"
            project_context.pending_review = stage_key
            if status_callback:
                print(f"[{_ts()}] [CODING TRACE 8/9] Before Sending {stage_label} COMPLETED callback", flush=True)
                print(f"[ORCHESTRATOR] Sending {stage_label} COMPLETED callback", flush=True)
                status_callback(stage_key, "completed", output)
                print(f"[{_ts()}] [CODING TRACE 9/9] After {stage_label} COMPLETED callback returned", flush=True)
            return "stage_review"

        project_context.current_stage = "completed"
        project_context.workflow_status = "completed"
        return "completed"

    def build_software(self, project_idea, status_callback=None):

        results = {}

        print("\n===== DEVFACTORY AI STARTED =====")

        # 1. Requirements Analysis
        results["requirements"] = self._run_stage(
            "requirements",
            lambda: self.requirements_agent.run(project_idea),
            status_callback,
        )

        # 2. Software Design
        results["design"] = self._run_stage(
            "design",
            lambda: self.design_agent.run(
                "Create the software design.",
                context={
                    "requirements": results["requirements"]
                },
            ),
            status_callback,
        )

        # 3. Code Generation & Workspace Extraction
        def _run_coding_and_save():
            code_output = self.coding_agent.run(
                "Generate the application source code.",
                context={
                    "requirements": results["requirements"][:2500],
                    "design": results["design"][:2500],
                },
            )
            results["created_files"] = extract_and_save_files(
                code_output,
                workspace_path=self.workspace_path,
            )
            self.last_created_files = results["created_files"]
            return code_output

        results["code"] = self._run_stage(
            "coding",
            _run_coding_and_save,
            status_callback,
        )

        print("\n===== FILES CREATED =====")
        for file in results["created_files"]:
            print(file)

        # 4. Testing
        results["testing"] = self._run_stage(
            "testing",
            lambda: self.testing_agent.run(
                "Analyze the generated code and create essential test cases.",
                context={
                    "code": results["code"][:3000]
                },
            ),
            status_callback,
        )

        # 5. Debugging
        results["debugging"] = self._run_stage(
            "debugging",
            lambda: self.debugging_agent.run(
                "Analyze the code and testing results for bugs.",
                context={
                    "code": results["code"],
                    "testing": results["testing"],
                },
            ),
            status_callback,
        )

        # 6. Documentation
        results["documentation"] = self._run_stage(
            "documentation",
            lambda: self.documentation_agent.run(
                "Generate concise project documentation.",
                context={
                    "requirements": results["requirements"][:1000],
                    "design": results["design"][:1000],
                    "code": results["code"][:1000],
                    "testing": results["testing"][:1000],
                    "debugging": results["debugging"][:1000],
                },
            ),
            status_callback,
        )

        print("\n===== DEVFACTORY AI COMPLETED =====")

        return results
