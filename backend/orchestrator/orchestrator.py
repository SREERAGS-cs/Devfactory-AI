from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time
import traceback

from backend.agents.agent_result import AgentResult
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
from backend.services.knowledge_graph import KnowledgeGraph
from backend.services.llm_service import LLMAPIError, LLMTimeoutError, generate_response
from backend.services.repository_discovery import discover_relevant_files
from backend.services.request_classifier import classify_user_request
from backend.tools.code_extractor import _redact_secrets, extract_and_save_files


class CodeExtractionError(ValueError):
    """Raised when generated code cannot be extracted or saved to the workspace."""


class RoutingError(ValueError):
    """Raised when an agent requests an invalid or unauthorized stage transition."""


AGENT_NAME_TO_STAGE = {
    "Requirements Agent": "requirements",
    "Design Agent": "design",
    "Coding Agent": "coding",
    "Testing Agent": "testing",
    "Debugging Agent": "debugging",
    "Documentation Agent": "documentation",
}

STAGE_TO_AGENT_NAME = {v: k for k, v in AGENT_NAME_TO_STAGE.items()}

ALLOWED_HANDOFF_TRANSITIONS = {
    "coding": {"testing"},
    "testing": {"debugging", "documentation"},
    "debugging": {"testing", "coding"},
}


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

    def __init__(
        self,
        workspace_path=None,
        *,
        agentic_mode: bool = False,
        max_total_transitions: int = 20,
        max_correction_cycles: int = 3,
        max_stage_executions: int = 4,
        max_execution_seconds: float = 600.0,
    ):
        self.workspace_path = workspace_path
        self.agentic_mode = agentic_mode
        self.max_total_transitions = max_total_transitions
        self.max_correction_cycles = max_correction_cycles
        self.max_stage_executions = max_stage_executions
        self.max_execution_seconds = max_execution_seconds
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

        clar_data = project_context.summarize_clarifications()
        prev_idx = STAGE_ORDER.index(stage_key) - 1 if stage_key in STAGE_ORDER else -1
        relevant_prior = {}
        if prev_idx >= 0:
            prev_key = STAGE_ORDER[prev_idx]
            if prev_key in project_context.stage_outputs:
                relevant_prior[prev_key] = ProjectContext._compact_text(
                    project_context.stage_outputs[prev_key], 1200
                )

        payload = {
            "current_stage": stage_key,
            "stage_guidance": STAGE_CLARIFICATION_GUIDANCE.get(stage_key, ""),
            "initial_user_prompt": ProjectContext._compact_text(project_context.initial_prompt, 1000),
            "extracted_project_info": project_context.extracted_info if stage_key == "requirements" else {},
            "user_clarifications": clar_data["recent"],
            "earlier_clarifications_summary": clar_data["summary"],
            "assumptions": project_context.assumptions[-8:],
            "approved_decisions": project_context.approved_decisions[-4:],
            "prior_stage_outputs": relevant_prior,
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

    def _prepare_coding_discovery(self, feature_query: str, progress_callback=None) -> tuple[dict, set[str]]:
        ws_abs = str(Path(self.workspace_path).resolve()) if self.workspace_path else str(Path("workspace").resolve())
        ws_obj = Path(ws_abs)
        if ws_obj.exists() and not ws_obj.is_dir():
            raise ValueError(f"Workspace path is not a directory: {ws_abs}")

        if progress_callback:
            progress_callback("Scanning repository for relevant files")
        print(f"[{_ts()}] [DISCOVERY] Scanning workspace: {ws_abs}", flush=True)

        discovery_report = discover_relevant_files(ws_abs, feature_query=feature_query)
        print(
            f"[{_ts()}] [DISCOVERY] Inspected {discovery_report['analyzed_files_count']} files "
            f"(scanned={discovery_report['total_files_scanned']}); "
            f"relevant={len(discovery_report['relevant_files'])}; "
            f"strategy={discovery_report['strategy']}",
            flush=True,
        )
        for rf in discovery_report["relevant_files"]:
            print(
                f"[{_ts()}] [DISCOVERY]   -> {rf['path']} (score={rf['score']}): {', '.join(rf['reasons'])}",
                flush=True,
            )
        if progress_callback:
            progress_callback(
                f"Inspected {discovery_report['analyzed_files_count']} files • "
                f"{len(discovery_report['relevant_files'])} relevant ({discovery_report['strategy']})"
            )

        incomplete_files = {
            rf["path"]
            for rf in discovery_report.get("relevant_files", [])
            if not rf.get("is_complete", False)
        }
        return discovery_report, incomplete_files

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
            feature_query = "\n".join(
                part for part in (
                    project_context.initial_prompt,
                    ProjectContext._compact_text(project_context.stage_outputs.get("requirements", ""), 600),
                ) if part
            )
            discovery_report, incomplete_files = self._prepare_coding_discovery(
                feature_query,
                progress_callback=progress_callback,
            )
            project_context.discovery_report = discovery_report

            # Rebuild coding context with repository discovery results
            ctx = project_context.build_agent_context("coding")

            print(
                f"[{_ts()}] [CODING TRACE 1/9] Before CodingAgent.run() "
                f"(session={session_id}, workspace={ws_abs})",
                flush=True,
            )
            code_output = self.coding_agent.run(
                "Generate or modify application source code based on the approved requirements, design, and repository discovery context.",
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

            existing_before = {
                str(p.relative_to(Path(ws_abs))).replace("\\", "/")
                for p in Path(ws_abs).rglob("*")
                if p.is_file()
            } if Path(ws_abs).exists() else set()

            try:
                created_files = extract_and_save_files(
                    code_output,
                    workspace_path=self.workspace_path,
                    incomplete_files=incomplete_files,
                    discovery_report=discovery_report,
                )
            except Exception as exc:
                print(
                    f"[{_ts()}] [Orchestrator] Code extraction/save failed: {exc}",
                    flush=True,
                )
                traceback.print_exc()
                raise CodeExtractionError(f"Code extraction failed: {exc}") from exc

            extracted_names = [
                item.replace("File created successfully: ", "")
                .replace("File modified successfully: ", "")
                .strip()
                for item in created_files
            ]
            modified_list = [n for n in extracted_names if n in existing_before]
            new_list = [n for n in extracted_names if n not in existing_before]
            if project_context.discovery_report is not None:
                project_context.discovery_report["applied_changes"] = {
                    "modified": modified_list,
                    "created": new_list,
                }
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

    def _workspace_available(self) -> bool:
        if not self.workspace_path:
            return False
        p = Path(self.workspace_path)
        return p.exists() and p.is_dir()

    @staticmethod
    def resolve_stage_or_agent(stage_or_agent: str) -> str:
        raw = (stage_or_agent or "").strip()
        low = raw.lower()
        if low in STAGE_ORDER:
            return low
        for agent_name, stage_key in AGENT_NAME_TO_STAGE.items():
            if low == agent_name.lower() or low == agent_name.replace(" ", "").lower():
                return stage_key
        raise RoutingError(f"Unknown stage or agent: {stage_or_agent!r}")

    def _execute_stage_agent_result(
        self,
        stage_key: str,
        project_context: ProjectContext,
        progress_callback=None,
        session_id=None,
        *,
        force_agentic: bool = False,
        task_override: str | None = None,
    ) -> AgentResult:
        if not (self.agentic_mode or force_agentic):
            out = self._execute_stage_agent(
                stage_key,
                project_context,
                progress_callback=progress_callback,
                session_id=session_id,
            )
            if isinstance(out, AgentResult):
                return out
            return AgentResult(status="complete", output=str(out or ""))

        ws_available = self._workspace_available()
        ws_abs = str(Path(self.workspace_path).resolve()) if self.workspace_path else str(Path("workspace").resolve())

        if stage_key == "requirements":
            kg_ctx = self._safe_get_kg_context("requirements", project_context)
            ctx = project_context.build_agent_context(
                "requirements",
                workspace_available=ws_available,
                knowledge_graph_context=kg_ctx,
            )
            task = task_override or (
                "Analyze the project context and produce a clear, complete Software Requirements Specification (SRS)."
            )
            return self.requirements_agent.run_agentic_requirements(
                task,
                context=ctx,
                workspace_path=ws_abs,
                progress_callback=progress_callback,
            )

        if stage_key == "design":
            kg_ctx = self._safe_get_kg_context("design", project_context)
            ctx = project_context.build_agent_context(
                "design",
                workspace_available=ws_available,
                knowledge_graph_context=kg_ctx,
            )
            task = task_override or (
                "Create the software architecture and technical design based on available requirements and workspace context."
            )
            return self.design_agent.run_agentic_design(
                task,
                context=ctx,
                workspace_path=ws_abs,
                progress_callback=progress_callback,
            )

        if stage_key == "coding":
            feature_query = "\n".join(
                part for part in (
                    task_override or project_context.initial_prompt,
                    ProjectContext._compact_text(project_context.stage_outputs.get("requirements", ""), 600),
                ) if part
            )
            discovery_report, _ = self._prepare_coding_discovery(
                feature_query,
                progress_callback=progress_callback,
            )
            project_context.discovery_report = discovery_report
            coding_focus = [
                rf["path"]
                for rf in (discovery_report or {}).get("relevant_files", [])
                if rf.get("path")
            ]
            kg_ctx = self._safe_get_kg_context("coding", project_context, focus_files=coding_focus)
            ctx = project_context.build_agent_context(
                "coding",
                workspace_available=ws_available,
                knowledge_graph_context=kg_ctx,
            )
            task = task_override or (
                "Generate or modify application source code based on requirements, design, and repository context."
            )
            res = self.coding_agent.run_agentic_coding(
                task,
                context=ctx,
                workspace_path=ws_abs,
                progress_callback=progress_callback,
            )
            created = []
            for tr in res.tool_trace:
                if tr.get("tool_name") == "apply_code_output" and tr.get("ok"):
                    created.append(tr.get("output_preview", ""))
            if created:
                self.last_created_files = created
                project_context.created_files = created
            return res

        if stage_key == "testing":
            kg_ctx = self._safe_get_kg_context("testing", project_context)
            ctx = project_context.build_agent_context(
                "testing",
                workspace_available=ws_available,
                knowledge_graph_context=kg_ctx,
            )
            task = task_override or (
                "Inspect available code/workspace and execute or design tests to verify correctness."
            )
            return self.testing_agent.run_agentic_testing(
                task,
                context=ctx,
                workspace_path=ws_abs,
                progress_callback=progress_callback,
            )

        if stage_key == "debugging":
            kg_ctx = self._safe_get_kg_context("debugging", project_context)
            ctx = project_context.build_agent_context(
                "debugging",
                workspace_available=ws_available,
                knowledge_graph_context=kg_ctx,
            )
            task = task_override or (
                "Inspect failing code/tests in the workspace, apply safe targeted fixes, and verify with run_tests."
            )
            return self.debugging_agent.run_agentic_debugging(
                task,
                context=ctx,
                workspace_path=ws_abs,
                progress_callback=progress_callback,
            )

        if stage_key == "documentation":
            kg_ctx = self._safe_get_kg_context("documentation", project_context)
            ctx = project_context.build_agent_context(
                "documentation",
                workspace_available=ws_available,
                knowledge_graph_context=kg_ctx,
            )
            task = task_override or (
                "Inspect available project context and workspace files to generate concise, accurate documentation."
            )
            return self.documentation_agent.run_agentic_documentation(
                task,
                context=ctx,
                workspace_path=ws_abs,
                progress_callback=progress_callback,
            )

        raise ValueError(f"Unknown stage: {stage_key}")

    def run_agent_task(
        self,
        stage_or_agent: str,
        task: str,
        project_context: ProjectContext | None = None,
        status_callback=None,
    ) -> AgentResult:
        """
        Independently invoke a single agent/stage on a specific task without running
        the full SDLC pipeline or automatically executing handoff targets.
        """
        stage_key = self.resolve_stage_or_agent(stage_or_agent)
        ctx = project_context if project_context is not None else ProjectContext(initial_prompt=task)
        agent_name = STAGE_TO_AGENT_NAME.get(stage_key, stage_key)

        ctx.current_stage = stage_key
        prev_st = ctx.stage_statuses.get(stage_key, "waiting")
        ctx.stage_statuses[stage_key] = "running"
        if status_callback:
            status_callback(stage_key, "running", {"message": f"Running {agent_name} independently"})

        stage_start = time.perf_counter()
        try:
            result = self._execute_stage_agent_result(
                stage_key,
                ctx,
                force_agentic=True,
                task_override=task,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - stage_start
            fail_res = AgentResult(status="failed", reason=str(exc), error=str(exc))
            self._record_execution_trace(
                ctx,
                stage_key=stage_key,
                agent_name=agent_name,
                result=fail_res,
                elapsed=elapsed,
            )
            ctx.stage_statuses[stage_key] = "failed"
            self._safe_record_kg_lifecycle(
                project_context=ctx,
                stage_key=stage_key,
                agent_name=agent_name,
                result=fail_res,
            )
            if status_callback:
                status_callback(stage_key, "failed", str(exc))
            return fail_res

        elapsed = time.perf_counter() - stage_start
        target_stage = None
        if result.status == "handoff":
            target_stage = result.target_stage or AGENT_NAME_TO_STAGE.get((result.target_agent or "").strip())

        self._record_execution_trace(
            ctx,
            stage_key=stage_key,
            agent_name=agent_name,
            result=result,
            elapsed=elapsed,
            target_stage=target_stage,
        )

        if result.status == "complete":
            ctx.stage_outputs[stage_key] = result.output
            ctx.stage_statuses[stage_key] = "completed"
            ctx.last_completed_stage = stage_key
            if status_callback:
                status_callback(stage_key, "completed", result.output)
        elif result.status == "needs_input":
            ctx.stage_statuses[stage_key] = "needs_input"
            ctx.pending_clarification = {
                "stage": stage_key,
                "questions": result.questions or [result.reason or "Please clarify."],
                "assumptions": [],
                "reason": result.reason,
            }
            if status_callback:
                status_callback(stage_key, "needs_input", ctx.pending_clarification)
        elif result.status == "handoff":
            ctx.stage_outputs[stage_key] = result.output or result.reason
            ctx.stage_statuses[stage_key] = "completed"
            ctx.handoff_context = {
                "from_stage": stage_key,
                "from_agent": agent_name,
                "target_stage": target_stage,
                "reason": result.reason,
                "output": result.output,
            }
            if status_callback:
                status_callback(stage_key, "completed", ctx.stage_outputs[stage_key])
        else:
            ctx.stage_statuses[stage_key] = "failed"
            if status_callback:
                status_callback(stage_key, "failed", result.reason or result.error)

        self._safe_record_kg_lifecycle(
            project_context=ctx,
            stage_key=stage_key,
            agent_name=agent_name,
            result=result,
            target_stage=target_stage,
        )
        return result

    def _safe_get_kg_context(
        self,
        stage_key: str,
        project_context: ProjectContext,
        focus_files: list[str] | None = None,
    ) -> dict:
        """Non-fatal compact Knowledge Graph summary retrieval; returns `{}` on empty/missing/error."""
        if not self.workspace_path:
            return {}
        ws_obj = Path(self.workspace_path).resolve()
        if not ws_obj.exists() or not ws_obj.is_dir():
            return {}

        try:
            resolved_focus: list[str] = list(focus_files) if focus_files is not None else []
            if focus_files is None:
                for item in project_context.created_files or []:
                    cleaned = (
                        str(item)
                        .replace("File created successfully: ", "")
                        .replace("File modified successfully: ", "")
                        .strip()
                    )
                    if cleaned and not cleaned.startswith("[") and cleaned not in resolved_focus:
                        resolved_focus.append(cleaned)
                disc = project_context.discovery_report or {}
                applied = disc.get("applied_changes") or {}
                for key in ("modified", "created"):
                    for p in applied.get(key) or []:
                        if p and p not in resolved_focus:
                            resolved_focus.append(p)

            return KnowledgeGraph(ws_obj).build_stage_summary(
                stage_key,
                query=project_context.initial_prompt,
                focus_files=resolved_focus or None,
                max_items=5,
            )
        except Exception as exc:
            print(f"[KG WARNING] Context retrieval failed (non-fatal): {exc}", flush=True)
            return {}

    def _safe_record_kg_lifecycle(
        self,
        *,
        project_context: ProjectContext,
        stage_key: str,
        agent_name: str,
        result: AgentResult,
        session_id=None,
        target_stage: str | None = None,
    ) -> None:
        """Non-fatal SDLC Knowledge Graph recording; never invalidates a successful agent run."""
        if not self.workspace_path:
            return
        ws_obj = Path(self.workspace_path).resolve()
        if not ws_obj.exists() or not ws_obj.is_dir():
            return

        try:
            session_key = (
                f"session_{session_id}"
                if session_id is not None
                else f"exec_{project_context.execution_id}"
            )
            affected_files: list[str] = []
            for item in project_context.created_files or []:
                cleaned = (
                    str(item)
                    .replace("File created successfully: ", "")
                    .replace("File modified successfully: ", "")
                    .strip()
                )
                if cleaned and not cleaned.startswith("["):
                    affected_files.append(cleaned)

            disc = project_context.discovery_report or {}
            applied = disc.get("applied_changes") or {}
            for key in ("modified", "created"):
                for p in applied.get(key) or []:
                    if p not in affected_files:
                        affected_files.append(p)

            for tr in result.tool_trace or []:
                if tr.get("tool_name") == "apply_code_output" and tr.get("ok"):
                    preview = str(tr.get("output_preview") or "")
                    for prefix in ("File created successfully: ", "File modified successfully: "):
                        if prefix in preview:
                            for part in preview.split(prefix)[1:]:
                                candidate = part.split('"')[0].split("'")[0].split("\\")[0].strip()
                                if candidate and candidate not in affected_files:
                                    affected_files.append(candidate)

            if stage_key == "debugging":
                # Only link files actually modified during debugging (from tool_trace)
                dbg_files: list[str] = []
                for tr in result.tool_trace or []:
                    if tr.get("tool_name") == "apply_code_output" and tr.get("ok"):
                        preview = str(tr.get("output_preview") or "")
                        for prefix in ("File created successfully: ", "File modified successfully: "):
                            if prefix in preview:
                                for part in preview.split(prefix)[1:]:
                                    candidate = part.split('"')[0].split("'")[0].split("\\")[0].strip()
                                    if candidate and candidate not in dbg_files:
                                        dbg_files.append(candidate)
                affected_files = dbg_files

            test_info = None
            for tr in reversed(result.tool_trace or []):
                if tr.get("tool_name") == "run_tests":
                    preview = str(tr.get("output_preview") or "")
                    passed = None
                    if '"passed":true' in preview.lower():
                        passed = True
                    elif '"passed":false' in preview.lower():
                        passed = False
                    target_path = (tr.get("arguments") or {}).get("target_path") or "."
                    test_info = {"passed": passed, "target_path": target_path}
                    break

            handoff_target_agent = result.target_agent or (
                STAGE_TO_AGENT_NAME.get(target_stage) if target_stage else None
            )
            KnowledgeGraph(ws_obj).record_sdlc_event(
                session_key=session_key,
                stage_key=stage_key,
                agent_name=agent_name,
                status=result.status,
                summary=result.output or result.reason or "",
                affected_files=affected_files,
                test_info=test_info,
                handoff_target_agent=handoff_target_agent if result.status == "handoff" else None,
                handoff_target_stage=target_stage if result.status == "handoff" else None,
                handoff_reason=result.reason if result.status == "handoff" else "",
                error=result.error,
                event_key=f"cycle_{project_context.correction_cycles}",
            )
        except Exception as exc:
            print(f"[KG WARNING] Lifecycle recording failed (non-fatal): {exc}", flush=True)

    def _resolve_handoff_target(
        self,
        current_stage: str,
        result: AgentResult,
        project_context: ProjectContext,
    ) -> str:
        target_stage = result.target_stage
        if not target_stage and result.target_agent:
            target_stage = AGENT_NAME_TO_STAGE.get(result.target_agent.strip())

        if not target_stage or target_stage not in STAGE_ORDER:
            raise RoutingError(
                f"Unknown handoff target (agent={result.target_agent!r}, stage={result.target_stage!r})."
            )

        allowed = ALLOWED_HANDOFF_TRANSITIONS.get(current_stage, set())
        if target_stage not in allowed:
            raise RoutingError(
                f"Unsupported stage transition: '{current_stage}' -> '{target_stage}'."
            )

        target_idx = STAGE_ORDER.index(target_stage)
        for gate in sorted(APPROVAL_GATES, key=STAGE_ORDER.index):
            gate_idx = STAGE_ORDER.index(gate)
            if gate_idx < target_idx and project_context.stage_approvals.get(gate) != "approved":
                raise RoutingError(
                    f"Cannot route to '{target_stage}' while approval gate '{gate}' is not approved."
                )
        return target_stage

    def _determine_next_stage(
        self,
        current_stage: str,
        result: AgentResult,
        project_context: ProjectContext,
    ) -> str | None:
        if result.status == "handoff":
            return self._resolve_handoff_target(current_stage, result, project_context)

        if self.agentic_mode:
            if current_stage == "testing":
                return "documentation"
            if current_stage == "debugging":
                return "testing"

        idx = STAGE_ORDER.index(current_stage)
        if idx + 1 < len(STAGE_ORDER):
            return STAGE_ORDER[idx + 1]
        return None

    @staticmethod
    def _record_execution_trace(
        project_context: ProjectContext,
        *,
        stage_key: str,
        agent_name: str,
        result: AgentResult,
        elapsed: float,
        target_stage: str | None = None,
    ) -> None:
        test_passed = None
        for tr in reversed(result.tool_trace):
            if tr.get("tool_name") == "run_tests":
                preview = str(tr.get("output_preview") or "")
                if '"passed":true' in preview.lower():
                    test_passed = True
                elif '"passed":false' in preview.lower():
                    test_passed = False
                break

        project_context.total_transitions += 1
        project_context.execution_trace.append(
            {
                "transition": project_context.total_transitions,
                "stage": stage_key,
                "agent": agent_name,
                "status": result.status,
                "duration_seconds": round(elapsed, 2),
                "handoff_to": target_stage,
                "tool_calls": len(result.tool_trace),
                "test_passed": test_passed,
                "error": result.error or (result.reason if result.status == "failed" else None),
            }
        )

    def _select_initial_stage(self, project_context: ProjectContext) -> str | None:
        for stage_key in STAGE_ORDER:
            st = project_context.stage_statuses.get(stage_key, "waiting")
            if st != "completed":
                return stage_key
            if stage_key in APPROVAL_GATES and project_context.stage_approvals.get(stage_key) != "approved":
                return stage_key
            if stage_key not in project_context.reviewed_stages:
                return stage_key
        return None

    def run_until_pause(self, project_context: ProjectContext, status_callback=None, session_id=None) -> str:
        """Execute stages with controlled dynamic routing until completion, clarification, or approval gate."""
        run_start = time.perf_counter()
        last_handoff_sig: tuple[str, str, str] | None = None
        stage_key = self._select_initial_stage(project_context)

        while stage_key is not None:
            if time.perf_counter() - run_start >= self.max_execution_seconds:
                project_context.workflow_status = "failed"
                raise TimeoutError(f"Global execution time limit ({self.max_execution_seconds:.0f}s) exceeded.")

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
                stage_key = self._select_initial_stage(project_context)
                continue

            if project_context.total_transitions >= self.max_total_transitions:
                project_context.workflow_status = "failed"
                raise RoutingError(f"Maximum total agent transitions ({self.max_total_transitions}) reached.")

            visits = int(project_context.stage_visit_counts.get(stage_key, 0))
            if visits >= self.max_stage_executions:
                project_context.workflow_status = "failed"
                raise RoutingError(f"Maximum executions ({self.max_stage_executions}) reached for stage '{stage_key}'.")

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
            project_context.stage_visit_counts[stage_key] = visits + 1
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
                agent_result = self._execute_stage_agent_result(
                    stage_key,
                    project_context,
                    progress_callback=_emit_phase,
                    session_id=session_id,
                )
            except (LLMTimeoutError, LLMAPIError, CodeExtractionError, Exception) as exc:
                elapsed = time.perf_counter() - stage_start
                fail_res = AgentResult(status="failed", error=str(exc), reason=str(exc))
                self._record_execution_trace(
                    project_context,
                    stage_key=stage_key,
                    agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                    result=fail_res,
                    elapsed=elapsed,
                )
                self._safe_record_kg_lifecycle(
                    project_context=project_context,
                    stage_key=stage_key,
                    agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                    result=fail_res,
                    session_id=session_id,
                )
                project_context.stage_statuses[stage_key] = "failed"
                project_context.workflow_status = "failed"
                _log_status_event(stage_key, "running", "failed", session_id=session_id)
                if status_callback:
                    status_callback(stage_key, "failed", str(exc))
                raise

            elapsed = time.perf_counter() - stage_start

            if agent_result.status == "needs_input":
                self._record_execution_trace(
                    project_context,
                    stage_key=stage_key,
                    agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                    result=agent_result,
                    elapsed=elapsed,
                )
                self._safe_record_kg_lifecycle(
                    project_context=project_context,
                    stage_key=stage_key,
                    agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                    result=agent_result,
                    session_id=session_id,
                )
                project_context.stage_statuses[stage_key] = "needs_input"
                project_context.workflow_status = "needs_input"
                project_context.pending_clarification = {
                    "stage": stage_key,
                    "questions": agent_result.questions or [agent_result.reason or "Please clarify."],
                    "assumptions": [],
                    "reason": agent_result.reason,
                }
                if status_callback:
                    status_callback(stage_key, "needs_input", project_context.pending_clarification)
                return "needs_input"

            if agent_result.status == "failed":
                self._record_execution_trace(
                    project_context,
                    stage_key=stage_key,
                    agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                    result=agent_result,
                    elapsed=elapsed,
                )
                self._safe_record_kg_lifecycle(
                    project_context=project_context,
                    stage_key=stage_key,
                    agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                    result=agent_result,
                    session_id=session_id,
                )
                project_context.stage_statuses[stage_key] = "failed"
                project_context.workflow_status = "failed"
                _log_status_event(stage_key, "running", "failed", session_id=session_id)
                err_msg = agent_result.reason or agent_result.error or f"{stage_label} failed."
                if status_callback:
                    status_callback(stage_key, "failed", err_msg)
                raise RuntimeError(err_msg)

            next_stage = self._determine_next_stage(stage_key, agent_result, project_context)

            if agent_result.status == "handoff":
                sig = (stage_key, next_stage or "", agent_result.reason)
                if sig == last_handoff_sig:
                    raise RoutingError(f"Repeated identical handoff detected: {stage_key} -> {next_stage}")
                last_handoff_sig = sig

                if stage_key == "testing" and next_stage == "debugging":
                    project_context.correction_cycles += 1
                    if project_context.correction_cycles > self.max_correction_cycles:
                        project_context.stage_statuses[stage_key] = "failed"
                        project_context.workflow_status = "failed"
                        raise RoutingError(
                            f"Maximum test-debug correction cycles ({self.max_correction_cycles}) exceeded."
                        )

                project_context.handoff_context = {
                    "from_stage": stage_key,
                    "from_agent": STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                    "target_stage": next_stage,
                    "reason": agent_result.reason,
                    "output": agent_result.output,
                }
                project_context.stage_outputs[stage_key] = agent_result.output or agent_result.reason
                project_context.stage_statuses[stage_key] = "completed"
                if next_stage:
                    project_context.stage_statuses[next_stage] = "waiting"
                self._record_execution_trace(
                    project_context,
                    stage_key=stage_key,
                    agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                    result=agent_result,
                    elapsed=elapsed,
                    target_stage=next_stage,
                )
                self._safe_record_kg_lifecycle(
                    project_context=project_context,
                    stage_key=stage_key,
                    agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                    result=agent_result,
                    session_id=session_id,
                    target_stage=next_stage,
                )
                if status_callback:
                    status_callback(stage_key, "completed", project_context.stage_outputs[stage_key])
                stage_key = next_stage
                continue

            # status == "complete"
            last_handoff_sig = None
            output = agent_result.output
            self._record_execution_trace(
                project_context,
                stage_key=stage_key,
                agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                result=agent_result,
                elapsed=elapsed,
                target_stage=next_stage,
            )
            self._safe_record_kg_lifecycle(
                project_context=project_context,
                stage_key=stage_key,
                agent_name=STAGE_TO_AGENT_NAME.get(stage_key, stage_key),
                result=agent_result,
                session_id=session_id,
                target_stage=next_stage,
            )

            print(f"[ORCHESTRATOR] {stage_label} function returned successfully", flush=True)
            project_context.stage_outputs[stage_key] = output
            project_context.last_completed_stage = stage_key
            project_context.stage_statuses[stage_key] = "completed"
            _log_status_event(stage_key, "running", "completed", session_id=session_id)

            # In agentic mode, if testing completed without needing debugging, mark debugging skipped/reviewed
            if self.agentic_mode and stage_key == "testing" and next_stage == "documentation":
                if project_context.stage_statuses.get("debugging") == "waiting":
                    project_context.stage_statuses["debugging"] = "completed"
                if "debugging" not in project_context.reviewed_stages:
                    project_context.reviewed_stages.append("debugging")

            # In agentic mode, debugging completion must re-verify via testing
            if self.agentic_mode and stage_key == "debugging" and next_stage == "testing":
                project_context.stage_statuses["testing"] = "waiting"
                project_context.handoff_context = {
                    "from_stage": "debugging",
                    "from_agent": "Debugging Agent",
                    "target_stage": "testing",
                    "reason": "Re-verify fixes applied during debugging.",
                    "output": output,
                }
                if status_callback:
                    status_callback(stage_key, "completed", output)
                stage_key = "testing"
                continue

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
        classification = classify_user_request(project_idea)
        if classification.intent != "DEVELOPMENT_REQUEST":
            return {
                "intent": classification.intent,
                "response": classification.reply,
                "workflow_status": "skipped",
                "execution_trace": [],
            }

        if self.agentic_mode:
            return self._build_software_agentic(project_idea, status_callback=status_callback)

        results = {}
        legacy_ctx = ProjectContext(initial_prompt=project_idea)

        print("\n===== DEVFACTORY AI STARTED =====")

        # 1. Requirements Analysis
        results["requirements"] = self._run_stage(
            "requirements",
            lambda: self.requirements_agent.run(project_idea),
            status_callback,
        )
        self._safe_record_kg_lifecycle(
            project_context=legacy_ctx,
            stage_key="requirements",
            agent_name="Requirements Agent",
            result=AgentResult(status="complete", output=results["requirements"]),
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
        self._safe_record_kg_lifecycle(
            project_context=legacy_ctx,
            stage_key="design",
            agent_name="Design Agent",
            result=AgentResult(status="complete", output=results["design"]),
        )

        # 3. Code Generation & Workspace Extraction
        def _run_coding_and_save():
            feature_query = "\n".join(
                part for part in (
                    project_idea,
                    ProjectContext._compact_text(results.get("requirements", ""), 600),
                ) if part
            )
            discovery_report, incomplete_files = self._prepare_coding_discovery(feature_query)
            results["discovery_report"] = discovery_report

            cli_ctx = ProjectContext(initial_prompt=project_idea)
            cli_ctx.stage_outputs["requirements"] = results["requirements"]
            cli_ctx.stage_outputs["design"] = results["design"]
            cli_ctx.discovery_report = discovery_report
            coding_context = cli_ctx.build_agent_context("coding")

            code_output = self.coding_agent.run(
                "Generate or modify application source code based on the requirements, design, and repository discovery context.",
                context=coding_context,
            )
            results["created_files"] = extract_and_save_files(
                code_output,
                workspace_path=self.workspace_path,
                incomplete_files=incomplete_files,
                discovery_report=discovery_report,
            )
            self.last_created_files = results["created_files"]
            return code_output

        results["code"] = self._run_stage(
            "coding",
            _run_coding_and_save,
            status_callback,
        )
        legacy_ctx.created_files = list(results.get("created_files") or [])
        legacy_ctx.discovery_report = results.get("discovery_report")
        self._safe_record_kg_lifecycle(
            project_context=legacy_ctx,
            stage_key="coding",
            agent_name="Coding Agent",
            result=AgentResult(status="complete", output=results["code"]),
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
        self._safe_record_kg_lifecycle(
            project_context=legacy_ctx,
            stage_key="testing",
            agent_name="Testing Agent",
            result=AgentResult(status="complete", output=results["testing"]),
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
        self._safe_record_kg_lifecycle(
            project_context=legacy_ctx,
            stage_key="debugging",
            agent_name="Debugging Agent",
            result=AgentResult(status="complete", output=results["debugging"]),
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
        self._safe_record_kg_lifecycle(
            project_context=legacy_ctx,
            stage_key="documentation",
            agent_name="Documentation Agent",
            result=AgentResult(status="complete", output=results["documentation"]),
        )

        print("\n===== DEVFACTORY AI COMPLETED =====")

        return results

    def _safe_get_kg_context(
        self,
        stage_key: str,
        project_context: ProjectContext,
        focus_files: list[str] | None = None,
    ) -> dict:
        """Non-fatal compact Knowledge Graph summary retrieval; returns `{}` on empty/missing/error."""
        if not self.workspace_path:
            return {}
        ws_obj = Path(self.workspace_path).resolve()
        if not ws_obj.exists() or not ws_obj.is_dir():
            return {}

        try:
            resolved_focus: list[str] = list(focus_files) if focus_files is not None else []
            if focus_files is None:
                for item in project_context.created_files or []:
                    cleaned = (
                        str(item)
                        .replace("File created successfully: ", "")
                        .replace("File modified successfully: ", "")
                        .strip()
                    )
                    if cleaned and not cleaned.startswith("[") and cleaned not in resolved_focus:
                        resolved_focus.append(cleaned)
                disc = project_context.discovery_report or {}
                applied = disc.get("applied_changes") or {}
                for key in ("modified", "created"):
                    for p in applied.get(key) or []:
                        if p and p not in resolved_focus:
                            resolved_focus.append(p)

            return KnowledgeGraph(ws_obj).build_stage_summary(
                stage_key,
                query=project_context.initial_prompt,
                focus_files=resolved_focus or None,
                max_items=5,
            )
        except Exception as exc:
            print(f"[KG WARNING] Context retrieval failed (non-fatal): {exc}", flush=True)
            return {}

    def _build_software_agentic(self, project_idea: str, status_callback=None) -> dict:
        """Headless CLI execution sharing the same `run_until_pause` routing and limits."""
        ctx = ProjectContext(initial_prompt=project_idea)
        ctx.clarified_stages = list(STAGE_ORDER)
        print("\n===== DEVFACTORY AI STARTED (AGENTIC MODE) =====")

        while True:
            outcome = self.run_until_pause(ctx, status_callback=status_callback)
            if outcome == "completed":
                break
            if outcome == "awaiting_approval" and ctx.pending_approval:
                gate = ctx.pending_approval["stage"]
                ctx.stage_approvals[gate] = "approved"
                if gate not in ctx.reviewed_stages:
                    ctx.reviewed_stages.append(gate)
                ctx.pending_approval = None
                continue
            if outcome == "stage_review" and ctx.pending_review:
                st = ctx.pending_review
                if st not in ctx.reviewed_stages:
                    ctx.reviewed_stages.append(st)
                ctx.pending_review = None
                continue
            if outcome == "needs_input":
                raise RuntimeError(
                    f"CLI execution paused for user input at '{ctx.current_stage}': "
                    f"{(ctx.pending_clarification or {}).get('questions')}"
                )
            break

        print("\n===== DEVFACTORY AI COMPLETED =====")
        return {
            "requirements": ctx.stage_outputs.get("requirements", ""),
            "design": ctx.stage_outputs.get("design", ""),
            "code": ctx.stage_outputs.get("coding", ""),
            "created_files": ctx.created_files,
            "discovery_report": ctx.discovery_report,
            "testing": ctx.stage_outputs.get("testing", ""),
            "debugging": ctx.stage_outputs.get("debugging", ""),
            "documentation": ctx.stage_outputs.get("documentation", ""),
            "execution_trace": ctx.execution_trace,
            "workflow_status": ctx.workflow_status,
        }
