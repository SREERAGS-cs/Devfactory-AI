import re
import subprocess
import sys
from pathlib import Path


def pick_folder_native(initial_dir=None):
    """Open a native OS folder picker in a clean subprocess so Streamlit's worker thread stays safe."""
    start_dir = str(Path(initial_dir).resolve()) if initial_dir and Path(initial_dir).exists() else str(Path.home())
    script = (
        "import tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "root.attributes('-topmost', True)\n"
        f"folder = filedialog.askdirectory(initialdir={start_dir!r}, title='Select DevFactory AI Workspace Folder')\n"
        "root.destroy()\n"
        "print(folder or '')\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            err = (result.stderr or "").strip() or "Folder picker exited with an error."
            return None, err
        selected = (result.stdout or "").strip()
        return (selected if selected else None), None
    except subprocess.TimeoutExpired:
        return None, "Folder picker timed out."
    except Exception as exc:
        return None, f"Native folder picker unavailable: {exc}"


def sanitize_workspace_name(name):
    cleaned = (name or "").strip()
    if not cleaned:
        raise ValueError("Folder name cannot be empty.")
    if cleaned in (".", "..") or cleaned.endswith("."):
        raise ValueError("Folder name is invalid.")
    if any(sep in cleaned for sep in ("/", "\\", "..")) or re.search(r'[<>:"|?*]', cleaned):
        raise ValueError("Folder name contains invalid characters.")
    return cleaned


def create_workspace_folder(parent_dir, workspace_name):
    parent_raw = (parent_dir or "").strip()
    if not parent_raw:
        raise ValueError("Parent directory cannot be empty.")

    try:
        parent = Path(parent_raw).expanduser().resolve()
    except OSError as exc:
        raise ValueError(f"Invalid parent directory path: {exc}") from exc

    if not parent.exists():
        raise ValueError(f"Parent directory does not exist: {parent}")
    if not parent.is_dir():
        raise ValueError(f"Parent path is not a directory: {parent}")

    safe_name = sanitize_workspace_name(workspace_name)
    target = (parent / safe_name).resolve()
    if target.parent != parent:
        raise ValueError("Invalid workspace path.")

    if target.exists():
        raise FileExistsError(f"A folder named '{safe_name}' already exists at {target}.")

    try:
        target.mkdir(parents=False, exist_ok=False)
    except PermissionError as exc:
        raise PermissionError(f"Permission denied creating folder at {target}.") from exc
    except OSError as exc:
        raise OSError(f"Could not create folder at {target}: {exc}") from exc

    return str(target)
