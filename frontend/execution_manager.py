from datetime import datetime
from pathlib import Path
import queue
import threading

from backend.orchestrator.orchestrator import SoftwareFactory
from backend.orchestrator.project_context import ProjectContext, REVIEW_TITLES
from frontend.history_store import (
    acquire_session_lock,
    add_chat_message,
    fail_build_session,
    release_session_lock,
    save_project_context,
)

_REGISTRY_LOCK = threading.Lock()
_WORKERS = {}


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _worker_key(workspace_path, session_id):
    return (str(Path(workspace_path).resolve()), int(session_id))


class PipelineWorker:
    def __init__(self, workspace_path, session_id, project_context):
        self.workspace_path = str(Path(workspace_path).resolve())
        self.session_id = int(session_id)
        self.context = ProjectContext.from_dict(project_context.to_dict())
        self.event_queue = queue.Queue()
        self.done = False
        self.outcome = None
        self.error = None
        self.seq = 0
        self.thread = None

    def push_event(self, stage_key, status, payload=None, outcome=None):
        self.seq += 1
        self.event_queue.put(
            {
                "seq": self.seq,
                "session_id": self.session_id,
                "stage_key": stage_key,
                "status": status,
                "payload": payload,
                "outcome": outcome,
                "context_dict": self.context.to_dict(),
                "timestamp": _now_str(),
            }
        )


def is_worker_active(workspace_path, session_id):
    if not workspace_path or session_id is None:
        return False
    key = _worker_key(workspace_path, session_id)
    with _REGISTRY_LOCK:
        worker = _WORKERS.get(key)
        return bool(worker and not worker.done)


def get_worker(workspace_path, session_id):
    if not workspace_path or session_id is None:
        return None
    key = _worker_key(workspace_path, session_id)
    with _REGISTRY_LOCK:
        return _WORKERS.get(key)


def clear_finished_worker(workspace_path, session_id):
    if not workspace_path or session_id is None:
        return
    key = _worker_key(workspace_path, session_id)
    with _REGISTRY_LOCK:
        worker = _WORKERS.get(key)
        if worker and worker.done and worker.event_queue.empty():
            _WORKERS.pop(key, None)


def start_pipeline_worker(workspace_path, session_id, project_context):
    """Start a managed background worker for (workspace_path, session_id). Returns True if started."""
    key = _worker_key(workspace_path, session_id)
    with _REGISTRY_LOCK:
        existing = _WORKERS.get(key)
        if existing and not existing.done:
            return False
        if not acquire_session_lock(workspace_path, session_id):
            return False
        worker = PipelineWorker(workspace_path, session_id, project_context)
        _WORKERS[key] = worker

    def _run():
        ws_path = worker.workspace_path
        sid = worker.session_id
        ctx = worker.context
        last_persisted_status = {}
        factory = SoftwareFactory(workspace_path=ws_path, agentic_mode=True)

        def on_stage_update(stage_key, status, payload):
            if status == "completed":
                print(f"[UI CALLBACK] {stage_key.title()} COMPLETED received", flush=True)
            print(
                f"[UI CALLBACK] [session={sid}] {stage_key}: status={status} "
                f"ctx_stages={ctx.stage_statuses}",
                flush=True,
            )
            if last_persisted_status.get(stage_key) != status:
                last_persisted_status[stage_key] = status
                db_status = "failed" if status == "failed" else ("running" if status == "running" else status)
                save_project_context(
                    sid,
                    ctx.to_dict(),
                    status=db_status,
                    error_message=payload if status == "failed" else None,
                )
            worker.push_event(stage_key, status, payload=payload)

        try:
            outcome = factory.run_until_pause(
                ctx,
                status_callback=on_stage_update,
                session_id=sid,
            )
            worker.outcome = outcome

            if outcome == "needs_input":
                clar = ctx.pending_clarification
                q_lines = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(clar["questions"]))
                a_lines = ""
                if clar.get("assumptions"):
                    a_lines = "\n\n**Default Assumptions:**\n" + "\n".join(
                        f"- {a}" for a in clar["assumptions"]
                    )
                msg = (
                    f"**Clarification Needed ({clar['stage'].title()} Stage)**\n\n"
                    f"{clar.get('reason') or 'Please clarify a few details so I can proceed accurately.'}\n\n"
                    f"{q_lines}{a_lines}"
                )
                add_chat_message(ws_path, "assistant", msg, session_id=sid)
                save_project_context(sid, ctx.to_dict(), status="needs_input")
            elif outcome == "awaiting_approval":
                appr = ctx.pending_approval
                msg = f"**{appr['title']}** is ready for review. Opening full-screen review."
                add_chat_message(ws_path, "assistant", msg, session_id=sid)
                save_project_context(sid, ctx.to_dict(), status="awaiting_approval")
            elif outcome == "stage_review":
                rev_stage = ctx.pending_review
                rev_title = REVIEW_TITLES.get(rev_stage, rev_stage.title())
                msg = f"**{rev_title}** is complete. Opening full-screen review."
                add_chat_message(ws_path, "assistant", msg, session_id=sid)
                save_project_context(sid, ctx.to_dict(), status="stage_review")
            else:
                save_project_context(sid, ctx.to_dict(), status="completed")
                created = ctx.created_files
                files_md = "\n".join(f"- `{item}`" for item in created) if created else "- No files recorded"
                summary = (
                    f"### Build Completed\n\n"
                    f"All 6 SDLC agents finished running for workspace `{Path(ws_path).name}`.\n\n"
                    f"**Files Written:**\n{files_md}\n\n"
                    f"Use the stage buttons on the right to inspect any stage, or open **Generated Files** in the sidebar."
                )
                add_chat_message(ws_path, "assistant", summary, session_id=sid)

            worker.done = True
            worker.push_event(None, "pipeline_done", outcome=outcome)
        except Exception as exc:
            err_msg = f"Pipeline stopped with an error: `{exc}`"
            worker.outcome = "failed"
            worker.error = str(exc)
            fail_build_session(sid, str(exc), stage_statuses=ctx.stage_statuses)
            save_project_context(sid, ctx.to_dict(), status="failed", error_message=str(exc))
            add_chat_message(ws_path, "assistant", err_msg, session_id=sid)
            worker.done = True
            worker.push_event(None, "pipeline_done", payload=str(exc), outcome="failed")
        finally:
            release_session_lock(ws_path, sid)

    thread = threading.Thread(
        target=_run,
        name=f"df-worker-{session_id}",
        daemon=True,
    )
    worker.thread = thread
    thread.start()
    return True


def drain_worker_events(workspace_path, ws_session):
    """Consume queued worker events on the Streamlit main thread. Returns (changed, pipeline_outcome)."""
    if not workspace_path or not ws_session:
        return False, None
    sid = ws_session.get("selected_session_id")
    if sid is None:
        return False, None

    worker = get_worker(workspace_path, sid)
    if not worker:
        return False, None

    changed = False
    pipeline_outcome = None
    last_seq = ws_session.get("_last_event_seq", 0)

    while True:
        try:
            ev = worker.event_queue.get_nowait()
        except queue.Empty:
            break

        if ev.get("session_id") != sid:
            continue
        if ev.get("seq", 0) <= last_seq:
            continue
        last_seq = ev["seq"]
        ws_session["_last_event_seq"] = last_seq
        changed = True

        ctx_dict = ev.get("context_dict")
        if ctx_dict:
            ws_session["project_context"] = ProjectContext.from_dict(ctx_dict)
            ws_session["agent_statuses"] = dict(ws_session["project_context"].stage_statuses)

        status = ev.get("status")
        stage_key = ev.get("stage_key")
        payload = ev.get("payload")

        if status == "running" and isinstance(payload, dict):
            ws_session["active_agent"] = stage_key
            ws_session["live_phase_message"] = payload.get("message")
            ws_session["live_elapsed_sec"] = payload.get("elapsed")
        elif status in ("completed", "failed", "needs_input"):
            ws_session["active_agent"] = None
            ws_session["live_phase_message"] = None
            ws_session["live_elapsed_sec"] = None
            if status == "failed" and payload is not None:
                ws_session["last_error"] = str(payload)
        elif status == "pipeline_done":
            ws_session["active_agent"] = None
            ws_session["live_phase_message"] = None
            ws_session["live_elapsed_sec"] = None
            pipeline_outcome = ev.get("outcome")
            if pipeline_outcome == "failed" and payload is not None:
                ws_session["last_error"] = str(payload)

    if worker.done and worker.event_queue.empty():
        if pipeline_outcome is None and worker.outcome is not None and not ws_session.get("_handled_worker_done_sid") == sid:
            pipeline_outcome = worker.outcome
        clear_finished_worker(workspace_path, sid)

    return changed, pipeline_outcome


def run_single_agent_task(
    workspace_path,
    stage_or_agent,
    task,
    project_context=None,
    session_id=None,
):
    """
    Execute a single agent independently via `SoftwareFactory.run_agent_task()`
    without resetting or corrupting existing workspace context or history.
    """
    ctx = project_context if project_context is not None else ProjectContext(initial_prompt=task)
    factory = SoftwareFactory(workspace_path=workspace_path, agentic_mode=True)
    result = factory.run_agent_task(stage_or_agent, task, project_context=ctx)
    if session_id is not None:
        save_project_context(session_id, ctx.to_dict())
    return result, ctx
