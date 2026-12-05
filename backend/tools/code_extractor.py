from pathlib import Path, PurePosixPath
import re
from backend.tools.file_manager import create_file

_KNOWN_EXTENSIONLESS = {"Dockerfile", "Makefile", "Procfile", "README", "LICENSE"}

# Primary format: FILE: path/to/file.ext followed by a fenced code block
_FILE_MARKER_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:\*\*|`)?FILE:\s*(.+?)(?:\*\*|`)?[ \t]*\r?\n"
    r"(?:[ \t]*\r?\n)*"
    r"[ \t]*```[^\n]*\r?\n"
    r"(.*?)"
    r"\r?\n[ \t]*```",
    re.DOTALL,
)

# Fallback format: Markdown heading containing an unambiguous filename followed by a fenced code block
_HEADING_FILE_PATTERN = re.compile(
    r"(?im)^[ \t]*#{1,6}[ \t]+(?:[0-9]+[.)][ \t]+)?(?:`|\"|')?([^\n`\"']+?)(?:`|\"|')?[ \t]*\r?\n"
    r"(?:[ \t]*\r?\n)*"
    r"[ \t]*```[^\n]*\r?\n"
    r"(.*?)"
    r"\r?\n[ \t]*```",
    re.DOTALL,
)

_FENCE_COUNT_PATTERN = re.compile(r"```[^\n]*\r?\n.*?\r?\n[ \t]*```", re.DOTALL)
_SECRET_REDACT_PATTERN = re.compile(r"(?i)(gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{10,}|api_key\s*=\s*['\"][^'\"]+['\"])")


def _clean_candidate_path(raw_path: str) -> str:
    cleaned = (raw_path or "").strip()
    cleaned = cleaned.strip("*`\"' ")
    cleaned = cleaned.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip()


def _validate_relative_path(raw_path: str) -> str:
    cleaned = _clean_candidate_path(raw_path)
    if not cleaned:
        raise ValueError("Empty file path.")

    # Reject Windows drive letters, UNC paths, and POSIX absolute paths
    if cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
        raise ValueError(f"Absolute paths are not allowed: {raw_path}")

    parts = PurePosixPath(cleaned).parts
    if not parts or any(part in ("..", "") for part in parts):
        raise ValueError(f"Path traversal is not allowed: {raw_path}")

    if re.search(r'[<>:"|?*]', cleaned):
        raise ValueError(f"Path contains invalid characters: {raw_path}")

    return cleaned


def _looks_like_filename(candidate: str) -> bool:
    cleaned = _clean_candidate_path(candidate)
    if not cleaned or " " in cleaned:
        return False
    name = PurePosixPath(cleaned).name
    if name in _KNOWN_EXTENSIONLESS:
        return True
    return bool(re.match(r"^[A-Za-z0-9_.\-/]+\.[A-Za-z0-9]{1,10}$", cleaned))


def _redact_secrets(text: str) -> str:
    return _SECRET_REDACT_PATTERN.sub("[REDACTED]", text or "")


def _log_extraction_diagnostics(agent_output: str, detected_markers: list, code_block_count: int, reason: str):
    preview = _redact_secrets((agent_output or "")[:1000])
    print("\n[CODE EXTRACTOR DIAGNOSTICS]", flush=True)
    print(f"Reason: {reason}", flush=True)
    print(f"Detected file markers ({len(detected_markers)}): {detected_markers}", flush=True)
    print(f"Fenced code blocks found: {code_block_count}", flush=True)
    print(f"Raw output preview (first 1000 chars):\n{preview}\n", flush=True)


def extract_and_save_files(agent_output, workspace_path=None):
    text = agent_output or ""
    detected_markers = re.findall(r"(?im)^[ \t]*(?:\*\*|`)?FILE:\s*(.+)$", text)
    heading_markers = [
        h.strip()
        for h in re.findall(r"(?im)^[ \t]*#{1,6}[ \t]+(?:[0-9]+[.)][ \t]+)?(.+)$", text)
        if _looks_like_filename(h)
    ]
    all_markers = detected_markers or heading_markers
    code_block_count = len(_FENCE_COUNT_PATTERN.findall(text))

    candidates = []
    for match in _FILE_MARKER_PATTERN.finditer(text):
        candidates.append((match.group(1), match.group(2), "file_marker"))

    if not candidates:
        for match in _HEADING_FILE_PATTERN.finditer(text):
            raw_heading = match.group(1)
            if _looks_like_filename(raw_heading):
                candidates.append((raw_heading, match.group(2), "heading"))

    created_files = []
    seen_paths = set()
    rejection_reasons = []

    for raw_path, raw_code, _source in candidates:
        code = (raw_code or "").strip()
        if not code:
            rejection_reasons.append(f"Empty code block for '{raw_path.strip()}'")
            continue

        try:
            safe_path = _validate_relative_path(raw_path)
        except ValueError as exc:
            rejection_reasons.append(str(exc))
            continue

        if safe_path in seen_paths:
            continue
        seen_paths.add(safe_path)

        result = create_file(safe_path, code, workspace_path=workspace_path)
        created_files.append(result)

    if not created_files:
        if not text.strip():
            reason = "Coding Agent returned an empty response."
        elif rejection_reasons:
            reason = "; ".join(rejection_reasons)
        elif code_block_count > 0 and not all_markers:
            reason = "Code blocks found, but no valid FILE: markers or filename headings were detected."
        elif all_markers and code_block_count == 0:
            reason = "File markers detected, but no closed fenced code blocks were found."
        else:
            reason = "Output did not contain valid FILE: markers or filename-headed code blocks."

        _log_extraction_diagnostics(text, all_markers, code_block_count, reason)
        raise ValueError(
            f"No files found. Coding Agent output did not match the expected FILE format. ({reason})"
        )

    return created_files
