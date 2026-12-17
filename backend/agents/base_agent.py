from datetime import datetime
import json
from pathlib import Path
import re
import time
from typing import Any

from backend.agents.agent_result import AgentResult
from backend.services.llm_service import (
    INPUT_TOKEN_BUDGET,
    LLMAPIError,
    LLMTimeoutError,
    _fit_prompt_to_budget,
    generate_response,
)
from backend.tools.tool_registry import ToolRegistry, create_default_tool_registry

_VALID_ACTIONS = frozenset({"call_tool", "complete", "needs_input", "handoff", "fail"})


def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _parse_action_json(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Action response must be a JSON object.")
    return parsed


def _validate_action_payload(payload: dict[str, Any]) -> tuple[bool, str]:
    action = payload.get("action")
    if not isinstance(action, str) or action not in _VALID_ACTIONS:
        return False, f"Unsupported or missing action '{action}'. Allowed: {sorted(_VALID_ACTIONS)}"

    if action == "call_tool":
        tool_name = payload.get("tool_name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return False, "Action 'call_tool' requires a non-empty string 'tool_name'."
        args = payload.get("arguments", {})
        if args is not None and not isinstance(args, dict):
            return False, "Action 'call_tool' field 'arguments' must be a JSON object."
        return True, ""

    if action == "complete":
        output = payload.get("output")
        if not isinstance(output, str):
            return False, "Action 'complete' requires a string 'output'."
        return True, ""

    if action == "needs_input":
        questions = payload.get("questions")
        reason = payload.get("reason", "")
        has_questions = isinstance(questions, list) and any(
            isinstance(q, str) and q.strip() for q in questions
        )
        has_reason = isinstance(reason, str) and bool(reason.strip())
        if not (has_questions or has_reason):
            return False, "Action 'needs_input' requires non-empty 'questions' list or 'reason'."
        if questions is not None and not isinstance(questions, list):
            return False, "Action 'needs_input' field 'questions' must be a list of strings."
        return True, ""

    if action == "handoff":
        target_agent = payload.get("target_agent")
        target_stage = payload.get("target_stage")
        valid_agent = isinstance(target_agent, str) and bool(target_agent.strip())
        valid_stage = isinstance(target_stage, str) and bool(target_stage.strip())
        if not (valid_agent or valid_stage):
            return False, "Action 'handoff' requires 'target_agent' or 'target_stage'."
        return True, ""

    if action == "fail":
        reason = payload.get("reason")
        error = payload.get("error")
        if not (
            (isinstance(reason, str) and reason.strip())
            or (isinstance(error, str) and error.strip())
        ):
            return False, "Action 'fail' requires a non-empty 'reason' or 'error'."
        return True, ""

    return False, f"Unhandled action '{action}'."


def _compact_observation(data: Any, max_chars: int = 1600) -> str:
    try:
        serialized = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"), default=str)
    except Exception:
        serialized = str(data)
    if len(serialized) <= max_chars:
        return serialized
    return serialized[: max_chars - 32] + "... [observation truncated]"


class BaseAgent:

    def __init__(self, name, role, system_prompt):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt

    def run(self, task, context=None, progress_callback=None):
        start = time.perf_counter()
        print(f"\n[{_ts()}] [{self.name}] Initializing...", flush=True)
        if progress_callback:
            progress_callback(f"Initializing {self.name}")

        user_prompt = f"""
TASK:
{task}

PREVIOUS AGENT OUTPUTS:
{json.dumps(context or {}, separators=(",", ":"))}

Complete your assigned responsibility.
Be concise and avoid unnecessary explanations.
Focus only on the essential deliverables.
"""
        if progress_callback:
            progress_callback(f"Sending request to Groq ({self.name})")

        print(f"[{_ts()}] [{self.name}] Working (waiting for LLM response)...", flush=True)
        if progress_callback:
            progress_callback("Waiting for LLM response")

        result = generate_response(
            self.system_prompt,
            user_prompt,
        )

        elapsed = time.perf_counter() - start
        print(f"[{_ts()}] [{self.name}] Completed in {elapsed:.2f}s.", flush=True)

        return result

    def run_agentic(
        self,
        task: str,
        context: dict[str, Any] | None = None,
        tool_registry: ToolRegistry | None = None,
        workspace_path: str | Path | None = None,
        *,
        max_steps: int = 5,
        max_tool_calls: int = 4,
        max_write_attempts: int | None = None,
        max_consecutive_errors: int = 2,
        max_time_seconds: float = 120.0,
        max_input_tokens: int | None = None,
        max_observation_chars: int = 1600,
        progress_callback=None,
    ) -> AgentResult:
        """
        Execute a bounded reasoning-action-observation loop using `tool_registry`
        and return a structured `AgentResult`.
        """
        start_time = time.perf_counter()
        registry = tool_registry or create_default_tool_registry()
        ws_path = str(Path(workspace_path).resolve()) if workspace_path else str(Path(".").resolve())
        token_budget = max_input_tokens if max_input_tokens is not None else INPUT_TOKEN_BUDGET

        allowed_tools = registry.list_tools_for_agent(self.name)
        tool_trace: list[dict[str, Any]] = []
        observations: list[dict[str, Any]] = []
        tool_calls_used = 0
        write_attempts_used = 0
        failed_write_signatures: set[tuple[str, str]] = set()
        consecutive_errors = 0

        agentic_system_prompt = (
            f"{self.system_prompt.strip()}\n\n"
            "AGENTIC ACTION PROTOCOL:\n"
            "You operate in a bounded step-by-step loop. Respond with ONLY ONE valid JSON object per step:\n"
            '1. {"action":"call_tool","tool_name":"<name>","arguments":{...}}\n'
            '2. {"action":"complete","output":"<final deliverable>","reason":"<optional>"}\n'
            '3. {"action":"needs_input","questions":["..."],"reason":"<optional>"}\n'
            '4. {"action":"handoff","target_agent":"<name>","target_stage":"<stage>","reason":"<why>"}\n'
            '5. {"action":"fail","reason":"<why failed>"}\n'
            "Use ONLY tools listed in AVAILABLE_TOOLS."
        )

        for step in range(1, max_steps + 1):
            elapsed = time.perf_counter() - start_time
            if elapsed >= max_time_seconds:
                return AgentResult(
                    status="failed",
                    reason=f"Time budget ({max_time_seconds:.1f}s) exceeded before step {step}.",
                    error="time_budget_exceeded",
                    tool_trace=tool_trace,
                    metadata={"steps_taken": step - 1, "tool_calls_used": tool_calls_used, "elapsed": round(elapsed, 2)},
                )

            if progress_callback:
                progress_callback(f"{self.name}: reasoning step {step}/{max_steps}")

            step_payload = {
                "task": task,
                "context": context or {},
                "available_tools": allowed_tools,
                "observations": observations[-max_steps:],
                "budget": {
                    "step": step,
                    "max_steps": max_steps,
                    "remaining_tool_calls": max(0, max_tool_calls - tool_calls_used),
                    "remaining_seconds": round(max(0.0, max_time_seconds - elapsed), 1),
                },
            }
            user_prompt = _fit_prompt_to_budget(
                agentic_system_prompt,
                json.dumps(step_payload, separators=(",", ":"), default=str),
                token_budget,
            )
            remaining_timeout = max(1.0, max_time_seconds - (time.perf_counter() - start_time))

            try:
                raw_response = generate_response(
                    agentic_system_prompt,
                    user_prompt,
                    timeout=remaining_timeout,
                )
            except (LLMTimeoutError, LLMAPIError, Exception) as exc:
                return AgentResult(
                    status="failed",
                    reason=f"LLM error during {self.name} step {step}: {exc}",
                    error=str(exc),
                    tool_trace=tool_trace,
                    metadata={"steps_taken": step, "tool_calls_used": tool_calls_used},
                )

            try:
                action_obj = _parse_action_json(raw_response)
                is_valid, err_msg = _validate_action_payload(action_obj)
            except (ValueError, json.JSONDecodeError) as exc:
                action_obj = {}
                is_valid = False
                err_msg = f"Malformed JSON action: {exc}"

            if not is_valid:
                consecutive_errors += 1
                tool_trace.append({
                    "step": step,
                    "action": "invalid",
                    "ok": False,
                    "error": err_msg,
                })
                observations.append({"step": step, "type": "validation_error", "error": err_msg})
                if consecutive_errors >= max_consecutive_errors:
                    return AgentResult(
                        status="failed",
                        reason=f"Stopped after {consecutive_errors} consecutive invalid action responses: {err_msg}",
                        error=err_msg,
                        tool_trace=tool_trace,
                        metadata={"steps_taken": step, "tool_calls_used": tool_calls_used},
                    )
                continue

            action = action_obj["action"]

            if action == "complete":
                return AgentResult(
                    status="complete",
                    output=action_obj["output"],
                    reason=str(action_obj.get("reason") or ""),
                    tool_trace=tool_trace,
                    metadata={"steps_taken": step, "tool_calls_used": tool_calls_used},
                )

            if action == "needs_input":
                questions = [str(q).strip() for q in (action_obj.get("questions") or []) if str(q).strip()]
                return AgentResult(
                    status="needs_input",
                    questions=questions,
                    reason=str(action_obj.get("reason") or ""),
                    tool_trace=tool_trace,
                    metadata={"steps_taken": step, "tool_calls_used": tool_calls_used},
                )

            if action == "handoff":
                return AgentResult(
                    status="handoff",
                    target_agent=action_obj.get("target_agent"),
                    target_stage=action_obj.get("target_stage"),
                    output=str(action_obj.get("output") or ""),
                    reason=str(action_obj.get("reason") or ""),
                    tool_trace=tool_trace,
                    metadata={"steps_taken": step, "tool_calls_used": tool_calls_used},
                )

            if action == "fail":
                reason = str(action_obj.get("reason") or action_obj.get("error") or "Agent reported failure.")
                return AgentResult(
                    status="failed",
                    reason=reason,
                    error=str(action_obj.get("error") or reason),
                    tool_trace=tool_trace,
                    metadata={"steps_taken": step, "tool_calls_used": tool_calls_used},
                )

            # action == "call_tool"
            if tool_calls_used >= max_tool_calls:
                return AgentResult(
                    status="failed",
                    reason=f"Maximum tool calls ({max_tool_calls}) reached without completion.",
                    error="max_tool_calls_exceeded",
                    tool_trace=tool_trace,
                    metadata={"steps_taken": step, "tool_calls_used": tool_calls_used},
                )

            tool_name = action_obj["tool_name"].strip()
            arguments = action_obj.get("arguments") or {}
            tool_def = registry.get_tool(tool_name)
            is_write_tool = bool(tool_def is not None and tool_def.is_write)

            write_sig = None
            if is_write_tool:
                write_sig = (
                    tool_name,
                    json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str),
                )
                if write_sig in failed_write_signatures:
                    consecutive_errors += 1
                    err_msg = "Identical failed write operation blocked; inspect the file or symbol first and generate a corrected change."
                    tool_trace.append({
                        "step": step,
                        "action": "call_tool",
                        "tool_name": tool_name,
                        "arguments": arguments,
                        "ok": False,
                        "error_type": "duplicate_failed_write",
                        "error": err_msg,
                        "output_preview": err_msg,
                    })
                    observations.append({
                        "step": step,
                        "tool_name": tool_name,
                        "ok": False,
                        "result": err_msg,
                    })
                    if consecutive_errors >= max_consecutive_errors:
                        return AgentResult(
                            status="failed",
                            reason=f"Stopped after {consecutive_errors} consecutive tool errors: {err_msg}",
                            error=err_msg,
                            tool_trace=tool_trace,
                            metadata={"steps_taken": step, "tool_calls_used": tool_calls_used, "write_attempts_used": write_attempts_used},
                        )
                    continue

                if max_write_attempts is not None and write_attempts_used >= max_write_attempts:
                    return AgentResult(
                        status="failed",
                        reason=f"Maximum write attempts ({max_write_attempts}) reached without success.",
                        error="max_write_attempts_exceeded",
                        tool_trace=tool_trace,
                        metadata={"steps_taken": step, "tool_calls_used": tool_calls_used, "write_attempts_used": write_attempts_used},
                    )
                write_attempts_used += 1

            tool_calls_used += 1

            if progress_callback:
                progress_callback(f"{self.name}: executing tool {tool_name}")

            tool_res = registry.execute(
                tool_name,
                agent_name=self.name,
                workspace_path=ws_path,
                arguments=arguments,
            )
            obs_preview = _compact_observation(
                tool_res.output if tool_res.ok else {"error_type": tool_res.error_type, "error": tool_res.error},
                max_chars=max_observation_chars,
            )
            tool_trace.append({
                "step": step,
                "action": "call_tool",
                "tool_name": tool_name,
                "arguments": arguments,
                "ok": tool_res.ok,
                "error_type": tool_res.error_type,
                "error": tool_res.error,
                "output_preview": obs_preview,
            })
            observations.append({
                "step": step,
                "tool_name": tool_name,
                "ok": tool_res.ok,
                "result": obs_preview,
            })

            if tool_res.ok:
                consecutive_errors = 0
            else:
                if write_sig is not None:
                    failed_write_signatures.add(write_sig)
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_errors:
                    return AgentResult(
                        status="failed",
                        reason=f"Stopped after {consecutive_errors} consecutive tool errors: {tool_res.error}",
                        error=tool_res.error,
                        tool_trace=tool_trace,
                        metadata={"steps_taken": step, "tool_calls_used": tool_calls_used, "write_attempts_used": write_attempts_used},
                    )

        return AgentResult(
            status="failed",
            reason=f"Maximum reasoning steps ({max_steps}) reached without completion.",
            error="max_steps_exceeded",
            tool_trace=tool_trace,
            metadata={"steps_taken": max_steps, "tool_calls_used": tool_calls_used},
        )
