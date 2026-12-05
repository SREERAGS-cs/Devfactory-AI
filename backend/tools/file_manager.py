from pathlib import Path

WORKSPACE = Path("workspace").resolve()


def create_file(file_path, content, workspace_path=None):
    workspace = Path(workspace_path).resolve() if workspace_path else WORKSPACE
    raw_path = str(file_path).strip().replace("\\", "/")
    if not raw_path or raw_path.startswith("/") or Path(raw_path).is_absolute():
        raise ValueError(f"Invalid file path: {file_path}")

    target = (workspace / raw_path).resolve()

    # Prevent writing outside the workspace
    if target != workspace and workspace not in target.parents:
        raise ValueError("Invalid file path")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    print(f"[FILE MANAGER] Saved file to absolute path: {target}", flush=True)

    return f"File created successfully: {file_path}"