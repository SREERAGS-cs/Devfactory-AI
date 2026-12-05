from contextlib import contextmanager
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

DB_PATH = Path.home() / ".devfactory_ai" / "history.db"

_LOCKS_GUARD = threading.Lock()
_ACTIVE_EXECUTIONS = set()


def acquire_session_lock(workspace_path, session_id):
    key = (_canonical_path(workspace_path), int(session_id))
    with _LOCKS_GUARD:
        if key in _ACTIVE_EXECUTIONS:
            return False
        _ACTIVE_EXECUTIONS.add(key)
        return True


def release_session_lock(workspace_path, session_id):
    key = (_canonical_path(workspace_path), int(session_id))
    with _LOCKS_GUARD:
        _ACTIVE_EXECUTIONS.discard(key)


def is_session_locked(workspace_path, session_id):
    key = (_canonical_path(workspace_path), int(session_id))
    with _LOCKS_GUARD:
        return key in _ACTIVE_EXECUTIONS

STAGE_COLUMN_MAP = {
    "requirements": "requirements_output",
    "design": "design_output",
    "coding": "code_output",
    "testing": "testing_output",
    "debugging": "debugging_output",
    "documentation": "documentation_output",
}


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _canonical_path(workspace_path):
    return str(Path(workspace_path).resolve())


@contextmanager
def _get_conn(db_path=None):
    target = Path(db_path) if db_path else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path=None):
    with _get_conn(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS build_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_path TEXT NOT NULL,
                project_request TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                error_message TEXT,
                requirements_output TEXT,
                design_output TEXT,
                code_output TEXT,
                created_files_json TEXT,
                testing_output TEXT,
                debugging_output TEXT,
                documentation_output TEXT,
                stage_statuses_json TEXT,
                project_context_json TEXT,
                current_stage TEXT,
                last_completed_stage TEXT
            )
            """
        )
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(build_sessions)").fetchall()
        }
        if "project_context_json" not in cols:
            conn.execute("ALTER TABLE build_sessions ADD COLUMN project_context_json TEXT")
        if "current_stage" not in cols:
            conn.execute("ALTER TABLE build_sessions ADD COLUMN current_stage TEXT")
        if "last_completed_stage" not in cols:
            conn.execute("ALTER TABLE build_sessions ADD COLUMN last_completed_stage TEXT")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_path TEXT NOT NULL,
                session_id INTEGER,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_ws ON build_sessions(workspace_path, id DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chat_ws ON chat_messages(workspace_path, id ASC)"
        )


def add_chat_message(workspace_path, role, content, session_id=None, db_path=None):
    init_db(db_path)
    ws = _canonical_path(workspace_path)
    now = _now_str()
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO chat_messages (workspace_path, session_id, role, content, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (ws, session_id, role, content, now),
        )
        return cur.lastrowid


def get_chat_history(workspace_path, db_path=None):
    init_db(db_path)
    ws = _canonical_path(workspace_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, session_id, role, content, created_at
            FROM chat_messages
            WHERE workspace_path = ?
            ORDER BY id ASC
            """,
            (ws,),
        ).fetchall()
    return [dict(r) for r in rows]


def create_build_session(workspace_path, project_request, initial_statuses=None, db_path=None):
    init_db(db_path)
    ws = _canonical_path(workspace_path)
    now = _now_str()
    statuses_json = json.dumps(initial_statuses or {})
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO build_sessions (
                workspace_path, project_request, status, started_at, stage_statuses_json
            )
            VALUES (?, ?, 'running', ?, ?)
            """,
            (ws, project_request, now, statuses_json),
        )
        return cur.lastrowid


def update_build_stage(
    session_id,
    stage_key,
    stage_status,
    payload=None,
    created_files=None,
    stage_statuses=None,
    db_path=None,
):
    init_db(db_path)
    updates = []
    params = []

    if stage_statuses is not None:
        updates.append("stage_statuses_json = ?")
        params.append(json.dumps(stage_statuses))

    col = STAGE_COLUMN_MAP.get(stage_key)
    if stage_status == "completed" and col and payload is not None:
        updates.append(f"{col} = ?")
        params.append(payload)

    if stage_key == "coding" and created_files is not None:
        updates.append("created_files_json = ?")
        params.append(json.dumps(created_files))

    if stage_status == "failed":
        updates.append("status = 'failed'")
        updates.append("completed_at = ?")
        params.append(_now_str())
        if payload is not None:
            updates.append("error_message = ?")
            params.append(str(payload))

    if not updates:
        return

    params.append(session_id)
    sql = f"UPDATE build_sessions SET {', '.join(updates)} WHERE id = ?"
    with _get_conn(db_path) as conn:
        conn.execute(sql, params)


def complete_build_session(session_id, stage_statuses=None, db_path=None):
    init_db(db_path)
    now = _now_str()
    with _get_conn(db_path) as conn:
        if stage_statuses is not None:
            conn.execute(
                """
                UPDATE build_sessions
                SET status = 'completed', completed_at = ?, stage_statuses_json = ?
                WHERE id = ?
                """,
                (now, json.dumps(stage_statuses), session_id),
            )
        else:
            conn.execute(
                """
                UPDATE build_sessions
                SET status = 'completed', completed_at = ?
                WHERE id = ?
                """,
                (now, session_id),
            )


def fail_build_session(session_id, error_message, stage_statuses=None, db_path=None):
    init_db(db_path)
    now = _now_str()
    with _get_conn(db_path) as conn:
        if stage_statuses is not None:
            conn.execute(
                """
                UPDATE build_sessions
                SET status = 'failed', completed_at = ?, error_message = ?, stage_statuses_json = ?
                WHERE id = ?
                """,
                (now, str(error_message), json.dumps(stage_statuses), session_id),
            )
        else:
            conn.execute(
                """
                UPDATE build_sessions
                SET status = 'failed', completed_at = ?, error_message = ?
                WHERE id = ?
                """,
                (now, str(error_message), session_id),
            )


def save_project_context(session_id, context_dict, status=None, error_message=None, db_path=None):
    init_db(db_path)
    stage_outputs = context_dict.get("stage_outputs") or {}
    updates = [
        "project_context_json = ?",
        "stage_statuses_json = ?",
        "current_stage = ?",
        "last_completed_stage = ?",
    ]
    params = [
        json.dumps(context_dict),
        json.dumps(context_dict.get("stage_statuses") or {}),
        context_dict.get("current_stage"),
        context_dict.get("last_completed_stage"),
    ]

    for stage_key, col in STAGE_COLUMN_MAP.items():
        if stage_key in stage_outputs:
            updates.append(f"{col} = ?")
            params.append(stage_outputs[stage_key])

    if context_dict.get("created_files"):
        updates.append("created_files_json = ?")
        params.append(json.dumps(context_dict["created_files"]))

    if status is not None:
        updates.append("status = ?")
        params.append(status)
        if status in ("completed", "failed", "interrupted"):
            updates.append("completed_at = ?")
            params.append(_now_str())
        elif status == "running":
            updates.append("completed_at = NULL")

    if error_message is not None:
        updates.append("error_message = ?")
        params.append(str(error_message))
    elif status == "running":
        updates.append("error_message = NULL")

    params.append(session_id)
    sql = f"UPDATE build_sessions SET {', '.join(updates)} WHERE id = ?"
    with _get_conn(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(sql, params)
    stages = context_dict.get("stage_statuses") or {}
    for stg_k, stg_v in stages.items():
        if stg_v == "completed" and stg_k == context_dict.get("last_completed_stage"):
            print(f"[WORKFLOW STORE] {stg_k.title()} COMPLETED persisted", flush=True)
    print(
        f"[{_now_str()}] [DB CHECKPOINT] [session={session_id}] "
        f"workflow={status or 'unchanged'} stages={stages}",
        flush=True,
    )


def _row_to_session_dict(row):
    item = dict(row)
    try:
        item["created_files"] = json.loads(item.get("created_files_json") or "[]")
    except Exception:
        item["created_files"] = []
    try:
        item["stage_statuses"] = json.loads(item.get("stage_statuses_json") or "{}")
    except Exception:
        item["stage_statuses"] = {}
    try:
        raw_ctx = item.get("project_context_json")
        item["project_context"] = json.loads(raw_ctx) if raw_ctx else None
    except Exception:
        item["project_context"] = None
    return item


def get_build_sessions(workspace_path, db_path=None):
    init_db(db_path)
    ws = _canonical_path(workspace_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM build_sessions
            WHERE workspace_path = ?
            ORDER BY id DESC
            """,
            (ws,),
        ).fetchall()
    return [_row_to_session_dict(r) for r in rows]


def session_to_results_dict(session_record):
    if not session_record:
        return None
    results = {}
    mapping = [
        ("requirements", "requirements_output"),
        ("design", "design_output"),
        ("code", "code_output"),
        ("testing", "testing_output"),
        ("debugging", "debugging_output"),
        ("documentation", "documentation_output"),
    ]
    for result_key, col in mapping:
        val = session_record.get(col)
        if val is not None:
            results[result_key] = val
    if session_record.get("created_files"):
        results["created_files"] = session_record["created_files"]
    return results if results else None
