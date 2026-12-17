import ast
import hashlib
import os
from pathlib import Path
import tempfile

WORKSPACE = Path("workspace").resolve()
BACKUP_ROOT = Path.home() / ".devfactory_ai" / "backups"


def _resolve_workspace_target(file_path, workspace_path=None) -> tuple[Path, Path]:
    workspace = Path(workspace_path).resolve() if workspace_path else WORKSPACE
    raw_path = str(file_path).strip().replace("\\", "/")
    if not raw_path or raw_path.startswith("/") or Path(raw_path).is_absolute():
        raise ValueError(f"Invalid file path: {file_path}")

    target = (workspace / raw_path).resolve()

    # Prevent writing outside the workspace
    if target != workspace and workspace not in target.parents:
        raise ValueError("Invalid file path")

    return workspace, target


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(str(tmp_path), str(target))
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _backup_existing_file(target: Path, workspace: Path) -> Path | None:
    if not target.exists() or not target.is_file():
        return None
    ws_hash = hashlib.sha256(str(workspace).encode("utf-8")).hexdigest()[:12]
    rel = target.relative_to(workspace)
    backup_path = BACKUP_ROOT / ws_hash / f"{rel}.bak"
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(backup_path, target.read_text(encoding="utf-8", errors="replace"))
    return backup_path


def _extract_top_level_symbols(source: str) -> set[str] | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _verify_symbol_preservation(file_path: str, original: str, updated: str) -> None:
    if not str(file_path).lower().endswith(".py"):
        return
    orig_syms = _extract_top_level_symbols(original)
    if orig_syms is None:
        return
    updated_syms = _extract_top_level_symbols(updated)
    if updated_syms is None:
        raise ValueError(f"Modified Python code for '{file_path}' has invalid syntax; preserving original file.")
    deleted = sorted(orig_syms - updated_syms)
    if deleted:
        raise ValueError(
            f"Refusing modification to '{file_path}': would delete existing symbols {deleted}."
        )


def create_file(file_path, content, workspace_path=None, allow_overwrite=True):
    workspace, target = _resolve_workspace_target(file_path, workspace_path=workspace_path)

    if target.exists():
        if not allow_overwrite:
            raise ValueError(
                f"Refusing to overwrite existing file '{file_path}' without complete context or targeted MODIFY edits."
            )
        original = target.read_text(encoding="utf-8", errors="replace")
        _verify_symbol_preservation(file_path, original, content)
        _backup_existing_file(target, workspace)

    _atomic_write_text(target, content)
    print(f"[FILE MANAGER] Saved file to absolute path: {target}", flush=True)

    return f"File created successfully: {file_path}"


def apply_targeted_edits(file_path, edits, workspace_path=None):
    """Apply validated, unique-anchor search/replace edits atomically to an existing file."""
    workspace, target = _resolve_workspace_target(file_path, workspace_path=workspace_path)
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Cannot modify non-existent file: {file_path}")
    if not edits:
        raise ValueError(f"No edit blocks provided for '{file_path}'.")

    original = target.read_text(encoding="utf-8")
    updated = original

    for idx, edit in enumerate(edits, 1):
        search = edit.get("search", "")
        replace = edit.get("replace", "")
        if not search.strip():
            raise ValueError(f"Edit #{idx} for '{file_path}' has an empty SEARCH anchor.")

        occurrences = updated.count(search)
        if occurrences == 0:
            raise ValueError(f"Edit #{idx} anchor not found in '{file_path}'.")
        if occurrences > 1:
            raise ValueError(
                f"Ambiguous edit #{idx} anchor in '{file_path}': matched {occurrences} times."
            )

        updated = updated.replace(search, replace, 1)

    _verify_symbol_preservation(file_path, original, updated)
    _backup_existing_file(target, workspace)
    _atomic_write_text(target, updated)
    print(f"[FILE MANAGER] Modified file atomically at absolute path: {target}", flush=True)

    return f"File modified successfully: {file_path}"
