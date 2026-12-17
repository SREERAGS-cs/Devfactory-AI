import importlib.util
from pathlib import Path
import subprocess
import sys
from typing import Any

from backend.tools.file_manager import _resolve_workspace_target

_DEFAULT_TIMEOUT = 30.0
_MAX_TIMEOUT = 120.0
_MAX_OUTPUT_CHARS = 3000


def _bounded_text(text: str | None, max_chars: int = _MAX_OUTPUT_CHARS) -> str:
    raw = (text or "").strip()
    if len(raw) <= max_chars:
        return raw
    return raw[: max_chars - 32] + "\n... [output truncated]"


def _detect_test_framework(workspace_root: Path) -> str:
    if importlib.util.find_spec("pytest") is not None:
        return "pytest"
    return "unittest"


def run_workspace_tests(
    workspace_path: str | Path,
    target_path: str | None = None,
    timeout_seconds: float = _DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """
    Safely execute workspace tests using an explicitly constructed Python test command
    (`pytest` or `unittest`) with no shell interpolation and a strict timeout.
    """
    ws_root = Path(workspace_path).resolve()
    if not ws_root.exists() or not ws_root.is_dir():
        raise ValueError(f"Invalid workspace directory: {workspace_path}")

    rel_target: str | None = None
    if target_path is not None and str(target_path).strip():
        _, resolved_target = _resolve_workspace_target(target_path, workspace_path=ws_root)
        if not resolved_target.exists():
            raise FileNotFoundError(f"Test target not found in workspace: {target_path}")
        rel_target = str(resolved_target.relative_to(ws_root)).replace("\\", "/")

    framework = _detect_test_framework(ws_root)
    if framework == "pytest":
        cmd = [sys.executable, "-m", "pytest", "-q"]
        if rel_target:
            cmd.append(rel_target)
    else:
        cmd = [sys.executable, "-m", "unittest"]
        if rel_target:
            cmd.append(rel_target)
        else:
            cmd.extend(["discover", "-s", "."])

    bounded_timeout = max(1.0, min(float(timeout_seconds), _MAX_TIMEOUT))
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ws_root),
            shell=False,
            capture_output=True,
            text=True,
            timeout=bounded_timeout,
        )
        exit_code = int(proc.returncode)
        stdout = _bounded_text(proc.stdout)
        stderr = _bounded_text(proc.stderr)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = -1
        stdout = _bounded_text(exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout)
        stderr = _bounded_text(
            (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr)
            or f"Test execution timed out after {bounded_timeout:.1f}s."
        )

    passed = (not timed_out) and (exit_code == 0)
    if timed_out:
        summary = f"Timed out after {bounded_timeout:.1f}s"
    elif passed:
        summary = "All tests passed"
    else:
        summary = f"Tests failed (exit_code={exit_code})"

    return {
        "framework": framework,
        "target_path": rel_target or ".",
        "passed": passed,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "summary": summary,
        "stdout": stdout,
        "stderr": stderr,
    }
