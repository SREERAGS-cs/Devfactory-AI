from pathlib import Path, PurePosixPath
import re
from backend.services.duplicate_detector import (
    build_existing_symbol_index,
    check_proposed_python_duplicates,
    extract_symbol_scope_keys,
)
from backend.tools.file_manager import WORKSPACE, apply_targeted_edits, create_file

_KNOWN_EXTENSIONLESS = {"Dockerfile", "Makefile", "Procfile", "README", "LICENSE"}

# Primary creation/update format: CREATE: path or FILE: path followed by a fenced code block
_FILE_MARKER_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:\*\*|`)?(?:CREATE|FILE):\s*(.+?)(?:\*\*|`)?[ \t]*\r?\n"
    r"(?:[ \t]*\r?\n)*"
    r"[ \t]*```[^\n]*\r?\n"
    r"(.*?)"
    r"\r?\n[ \t]*```",
    re.DOTALL,
)

# Targeted modification format: MODIFY: path followed by a fenced block containing <<<SEARCH / === / >>>REPLACE
_MODIFY_MARKER_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:\*\*|`)?MODIFY:\s*(.+?)(?:\*\*|`)?[ \t]*\r?\n"
    r"(?:[ \t]*\r?\n)*"
    r"[ \t]*```[^\n]*\r?\n"
    r"(.*?)"
    r"\r?\n[ \t]*```",
    re.DOTALL,
)

_EDIT_BLOCK_PATTERN = re.compile(
    r"<<<SEARCH[ \t]*\r?\n(.*?)\r?\n===[ \t]*\r?\n(.*?)\r?\n>>>REPLACE",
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


def _parse_edit_blocks(block_text: str) -> list[dict]:
    edits = []
    for match in _EDIT_BLOCK_PATTERN.finditer(block_text or ""):
        edits.append(
            {
                "search": match.group(1),
                "replace": match.group(2),
            }
        )
    return edits


def _log_extraction_diagnostics(agent_output: str, detected_markers: list, code_block_count: int, reason: str):
    preview = _redact_secrets((agent_output or "")[:1000])
    print("\n[CODE EXTRACTOR DIAGNOSTICS]", flush=True)
    print(f"Reason: {reason}", flush=True)
    print(f"Detected file markers ({len(detected_markers)}): {detected_markers}", flush=True)
    print(f"Fenced code blocks found: {code_block_count}", flush=True)
    print(f"Raw output preview (first 1000 chars):\n{preview}\n", flush=True)


def _preview_targeted_edits(safe_path: str, edits: list[dict], workspace_path=None) -> tuple[str, str] | None:
    workspace = Path(workspace_path).resolve() if workspace_path else WORKSPACE
    target = (workspace / safe_path).resolve()
    if not target.exists() or not target.is_file():
        return None
    original = target.read_text(encoding="utf-8", errors="replace")
    updated = original
    for edit in edits:
        search = edit.get("search", "")
        replace = edit.get("replace", "")
        if search and updated.count(search) == 1:
            updated = updated.replace(search, replace, 1)
    return original, updated


def _enforce_duplicate_guard(
    safe_path: str,
    proposed_code: str,
    symbol_index,
    *,
    is_overwrite: bool = False,
    ignore_existing_symbols: set | None = None,
) -> None:
    if symbol_index is None or len(symbol_index) == 0:
        return
    blocked, allowed = check_proposed_python_duplicates(
        safe_path,
        proposed_code,
        symbol_index,
        is_overwrite=is_overwrite,
        ignore_existing_symbols=ignore_existing_symbols,
    )
    for col in allowed:
        print(
            f"[DUPLICATE GUARD] Allowing intentional duplicate '{col.proposed_qualified_name}' "
            f"in '{safe_path}': {col.justification}",
            flush=True,
        )
    if blocked:
        for col in blocked:
            print(f"[DUPLICATE GUARD] Blocked: {col.reason}", flush=True)
        raise ValueError("; ".join(col.reason for col in blocked))


def extract_and_save_files(agent_output, workspace_path=None, incomplete_files=None, discovery_report=None):
    text = agent_output or ""
    incomplete_set = set(incomplete_files or [])
    symbol_index = build_existing_symbol_index(discovery_report)
    detected_markers = re.findall(r"(?im)^[ \t]*(?:\*\*|`)?(?:CREATE|FILE|MODIFY):\s*(.+)$", text)
    reject_markers = re.findall(r"(?im)^[ \t]*(?:\*\*|`)?REJECT:\s*(.+)$", text)
    heading_markers = [
        h.strip()
        for h in re.findall(r"(?im)^[ \t]*#{1,6}[ \t]+(?:[0-9]+[.)][ \t]+)?(.+)$", text)
        if _looks_like_filename(h)
    ]
    all_markers = detected_markers or heading_markers
    code_block_count = len(_FENCE_COUNT_PATTERN.findall(text))

    modify_candidates = [
        (match.group(1), match.group(2))
        for match in _MODIFY_MARKER_PATTERN.finditer(text)
    ]
    create_candidates = [
        (match.group(1), match.group(2))
        for match in _FILE_MARKER_PATTERN.finditer(text)
    ]

    if not modify_candidates and not create_candidates:
        for match in _HEADING_FILE_PATTERN.finditer(text):
            raw_heading = match.group(1)
            if _looks_like_filename(raw_heading):
                create_candidates.append((raw_heading, match.group(2)))

    saved_results = []
    seen_paths = set()
    rejection_reasons = []

    # 1. Process targeted MODIFY blocks first
    for raw_path, block_body in modify_candidates:
        try:
            safe_path = _validate_relative_path(raw_path)
        except ValueError as exc:
            rejection_reasons.append(str(exc))
            continue

        edits = _parse_edit_blocks(block_body)
        if not edits:
            rejection_reasons.append(f"MODIFY block for '{safe_path}' contained no valid <<<SEARCH/===/>>>REPLACE blocks.")
            continue

        try:
            if safe_path.lower().endswith(".py") and len(symbol_index) > 0:
                preview = _preview_targeted_edits(safe_path, edits, workspace_path=workspace_path)
                if preview is not None:
                    original_src, updated_src = preview
                    _enforce_duplicate_guard(
                        safe_path,
                        updated_src,
                        symbol_index,
                        is_overwrite=True,
                        ignore_existing_symbols=extract_symbol_scope_keys(original_src),
                    )
            res = apply_targeted_edits(safe_path, edits, workspace_path=workspace_path)
            saved_results.append(res)
            seen_paths.add(safe_path)
        except (ValueError, FileNotFoundError, OSError) as exc:
            rejection_reasons.append(str(exc))

    # 2. Process CREATE / FILE blocks
    for raw_path, raw_code in create_candidates:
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

        allow_overwrite = safe_path not in incomplete_set
        try:
            ws_dir = Path(workspace_path).resolve() if workspace_path else WORKSPACE
            target_exists = (ws_dir / safe_path).resolve().exists()
            _enforce_duplicate_guard(
                safe_path,
                code,
                symbol_index,
                is_overwrite=target_exists,
            )
            result = create_file(
                safe_path,
                code,
                workspace_path=workspace_path,
                allow_overwrite=allow_overwrite,
            )
            saved_results.append(result)
        except (ValueError, OSError) as exc:
            rejection_reasons.append(str(exc))

    if not saved_results:
        if reject_markers:
            reason = f"Modification rejected by agent: {reject_markers[0].strip()}"
        elif not text.strip():
            reason = "Coding Agent returned an empty response."
        elif rejection_reasons:
            reason = "; ".join(rejection_reasons)
        elif code_block_count > 0 and not all_markers:
            reason = "Code blocks found, but no valid FILE:/CREATE:/MODIFY: markers or filename headings were detected."
        elif all_markers and code_block_count == 0:
            reason = "File markers detected, but no closed fenced code blocks were found."
        else:
            reason = "Output did not contain valid FILE:/CREATE:/MODIFY: markers or filename-headed code blocks."

        _log_extraction_diagnostics(text, all_markers, code_block_count, reason)
        raise ValueError(
            f"No files found. Coding Agent output did not match the expected FILE format. ({reason})"
        )

    return saved_results
