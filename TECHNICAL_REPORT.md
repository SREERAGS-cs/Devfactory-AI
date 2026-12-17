# TECHNICAL REPORT

---

<div align="center">

## **DevFactory AI**
### *Agentic Software Development Ecosystem*

<br/>

**Organization:** AIVAR Innovations  
**Project:** 2  
**Submitted by:** Sreerag S  
**Date:** December 2026  

</div>

---

## Abstract

**DevFactory AI** is a multi-agent software engineering platform designed to automate and structure the Software Development Life Cycle (SDLC) through six specialized Large Language Model (LLM) agents operating inside isolated project workspaces. Unlike conventional single-prompt code assistants that generate unstructured snippets without architectural continuity, DevFactory AI coordinates a sequential, dependency-aware pipeline comprising a **Requirements Analysis Agent**, **Software Design Agent**, **Coding Agent**, **Testing Agent**, **Debugging Agent**, and **Documentation Agent**, all inheriting from a unified `BaseAgent` abstraction and powered by the Groq inference API.

To bridge autonomous agent execution with human-in-the-loop engineering governance, the system implements a shared `ProjectContext` state model, adaptive stage-readiness clarification gates (which avoid redundant questioning when user prompts are already complete), mandatory approval gates for Software Requirements Specifications (SRS) and System Architecture/Design, and full-screen stage deliverable reviews. Reliable real-time observability in the Streamlit web interface is achieved through a managed daemon background worker (`PipelineWorker`), a thread-safe `queue.Queue` event channel, and a `0.5s` `@st.fragment(run_every=0.5)` polling loop on the main Streamlit thread. Persistent SQLite checkpointing (`~/.devfactory_ai/history.db`) ensures workspace isolation, conversation restoration, interruption recovery, and stage-accurate resume execution across browser refreshes and application restarts.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Existing System](#4-existing-system)
5. [Proposed System](#5-proposed-system)
6. [System Architecture](#6-system-architecture)
7. [Agent Workflow](#7-agent-workflow)
8. [Technology Stack](#8-technology-stack)
9. [Implementation Details](#9-implementation-details)
10. [Testing and Validation](#10-testing-and-validation)
11. [Results and Discussion](#11-results-and-discussion)
12. [Limitations](#12-limitations)
13. [Future Enhancements](#13-future-enhancements)
14. [Conclusion](#14-conclusion)
15. [References](#references)

---

## 1. Introduction

Modern software engineering involves distinct, interdependent phases—requirements elicitation, architectural design, implementation, testing, debugging, and technical documentation. While Large Language Models have demonstrated strong capabilities in code synthesis, using a single conversational chat interface for end-to-end software development often produces fragmented code, missing entry points, inconsistent module boundaries, and zero traceability between requirements and implementation.

**DevFactory AI** addresses this by modeling software creation as a deterministic, multi-agent Software Development Life Cycle (SDLC) pipeline. Built in Python with a Streamlit-based developer interface and a Groq-backed LLM service layer, DevFactory AI allows users to create or open any local project directory as an isolated workspace, submit a software idea, answer only essential clarification questions, review and approve formal deliverables, and inspect generated source files written directly to disk.

---

## 2. Problem Statement

Conventional AI coding workflows and naive multi-agent prototypes suffer from four core engineering problems:

1. **Lack of Structured SDLC Governance:** Single-turn LLM prompts skip formal requirements specification and architectural design, leading to brittle codebases and unverified assumptions.
2. **UI Blocking and Stale Execution State:** Running synchronous multi-agent LLM calls inside a Streamlit request handler blocks the ScriptRunner thread, preventing the UI from displaying live `Waiting → Running → Completed / Failed` transitions without manual page navigation.
3. **Fragile Code Extraction and Path Safety:** LLM responses frequently vary in formatting (wrapped fences, Markdown headings, or malformed paths). Naive regex extractors fail silently or risk path-traversal writes outside the target project folder.
4. **Loss of Progress Across Restarts:** Relying solely on in-memory `st.session_state` erases conversation history, approvals, and stage outputs upon browser refresh or process termination, forcing interrupted builds to restart from Phase 1.

---

## 3. Objectives

The primary objectives of **DevFactory AI** are:

1. **Role-Specialized SDLC Automation:** Decompose software generation into six specialized agents (`Requirements`, `Design`, `Coding`, `Testing`, `Debugging`, `Documentation`) sharing a structured `ProjectContext`.
2. **Adaptive Clarification & Human-in-the-Loop Gates:** Analyze prompt completeness before each stage, skip unnecessary questions when sufficient information is present, and enforce formal review/approval gates on SRS and Architecture deliverables.
3. **Real-Time Non-Blocking UI Synchronization:** Execute agent stages in a managed background worker thread publishing sequenced events to a thread-safe queue consumed by a Streamlit `@st.fragment(run_every=0.5)` loop.
4. **Safe, Isolated Workspace File Generation:** Standardize the `FILE: <relative/path>` output contract, validate relative paths against traversal/absolute-path attacks, and write generated files strictly inside the user's selected workspace.
5. **Persistent Checkpointing and Resume:** Persist build sessions, stage statuses, outputs, approvals, and chat history in SQLite keyed by canonical workspace path, enabling stage-accurate recovery after interruptions.

---

## 4. Existing System

In traditional or baseline LLM-assisted development setups (as well as the initial CLI prototype in `main.py`):

- **CLI-Only Sequential Execution (`main.py`):** `SoftwareFactory.build_software(project_idea)` executes all six agents sequentially from start to finish in a terminal, accepting a single `input()` prompt with no interactive clarification, no approval gates, and no persistent session history.
- **Hardcoded Single Workspace:** File output defaults to a static `workspace/` directory rather than letting users create or open arbitrary project folders on their filesystem.
- **No Interruption Recovery:** If an API timeout or network error occurs during Coding or Testing, all prior Requirements and Design work is lost from memory.

---

## 5. Proposed System

**DevFactory AI** extends the existing `SoftwareFactory` backend with a modular, dark-themed Streamlit IDE (`app.py`) and an event-driven orchestration layer:

- **Workspace Selection Landing Screen:** Users can create a new workspace in any valid parent directory or open an existing directory via a native Windows folder picker (`tkinter` subprocess), with recent workspaces persisted locally.
- **Chat-First IDE + Full-Screen Stage Reviews:** Entering **AI Factory** presents a 75% / 25% split between the conversation interface and a compact **Live Execution** panel. Whenever a stage produces a formal deliverable, the UI automatically transitions to a full-screen **Stage Review** view with `Approve & Continue`, `Continue to Next Stage`, `Request Changes`, and `Back to Chat` controls.
- **Background Worker & Fragment Polling:** `frontend/execution_manager.py` runs `SoftwareFactory.run_until_pause()` on a daemon thread, pushing sequenced events (`seq`, `session_id`, `stage_key`, `status`, `payload`, `context_dict`) to a `queue.Queue`, while `@st.fragment(run_every=0.5)` updates the UI automatically on the main thread.
- **SQLite Checkpointing & Resume:** `frontend/history_store.py` atomically persists checkpoints (`BEGIN IMMEDIATE`) to `~/.devfactory_ai/history.db`, detects stale `"running"` stages as `"interrupted"` on restart, and resumes from the exact interrupted stage without repeating completed stages.

---

## 6. System Architecture

DevFactory AI follows a layered architecture separating the **Presentation Layer** (`frontend/`), **Concurrency & Persistence Layer** (`frontend/execution_manager.py`, `frontend/history_store.py`), **Orchestration Layer** (`backend/orchestrator/`), and **Agent / Tool / LLM Layer** (`backend/agents/`, `backend/tools/`, `backend/services/`).

```mermaid
flowchart TD
    User["User (Browser / Windows)"] --> App["app.py (Streamlit Entry Point)"]
    App --> Landing["Landing View (landing.py + workspace_picker.py)"]
    App --> Sidebar["Sidebar Navigation (sidebar.py)"]
    App --> MainUI["Main Interface (main_interface.py)"]

    MainUI --> Fragment["Live Execution Fragment (@st.fragment run_every=0.5)"]
    MainUI --> ExecMgr["Execution Manager (execution_manager.py)"]
    Fragment -->|"drain_worker_events()"| EventQ["Thread-Safe queue.Queue"]
    Fragment --> Panel["Live Execution Panel (workflow_panel.py)"]

    ExecMgr -->|"Daemon Thread + Lock"| Factory["SoftwareFactory (orchestrator.py)"]
    Factory -->|"status_callback"| EventQ
    Factory -->|"save_project_context()"| SQLite["SQLite Store (~/.devfactory_ai/history.db)"]
    MainUI -->|"Hydrate / Restore"| SQLite

    Factory --> Context["Shared ProjectContext (project_context.py)"]
    Factory --> Agents["6 Specialized Agents (BaseAgent subclasses)"]
    Agents --> LLM["LLM Service (llm_service.py -> Groq API)"]
    Factory --> Extractor["Code Extractor (code_extractor.py)"]
    Extractor --> FileMgr["File Manager (file_manager.py)"]
    FileMgr --> Workspace["Isolated User Workspace Directory"]
```

---

## 7. Agent Workflow

All six agents inherit from `BaseAgent` (`backend/agents/base_agent.py`) and execute sequentially under `SoftwareFactory.run_until_pause()` (`backend/orchestrator/orchestrator.py`), sharing a unified `ProjectContext` (`backend/orchestrator/project_context.py`).

### 7.1 Execution Sequence and State Transitions

```mermaid
flowchart LR
    Start(["User Project Prompt"]) --> Assess{"_assess_stage_readiness()"}
    Assess -->|"Missing Material Info"| Clarify["Pause: needs_input (Chat Clarification)"]
    Clarify -->|"User Answers / Defaults"| RunAgent["Execute Stage Agent"]
    Assess -->|"Sufficient Info"| RunAgent

    RunAgent -->|"Exception / Timeout"| Failed["Stage: failed (Checkpoint Saved)"]
    RunAgent -->|"Success"| Gate{"Approval Gate? (Req / Design)"}
    Gate -->|"Yes"| Approve["Pause: awaiting_approval (Full-Screen Review)"]
    Gate -->|"No (Code / Test / Debug / Docs)"| Review["Pause: stage_review (Full-Screen Review)"]

    Approve -->|"Request Changes"| RunAgent
    Approve -->|"Approve & Continue"| NextStage{"More Stages?"}
    Review -->|"Request Changes"| RunAgent
    Review -->|"Continue"| NextStage

    NextStage -->|"Yes"| Assess
    NextStage -->|"No (Docs Done)"| Done(["Build Completed"])
```

### 7.2 Specialized Agents

1. **Requirements Analysis Agent (`backend/agents/requirements_agent.py`)**
   - **Role:** `Software Requirements Analyst`
   - **Responsibilities:** Analyzes the user's project prompt, clarifications, and assumptions to produce a structured Software Requirements Specification (SRS) covering project overview, problem statement, functional/non-functional requirements, target users, main features, technical constraints, and assumptions without generating code.
   - **Gate:** Formal Approval Gate (`Approve & Continue` or `Request Changes`).

2. **Software Design Agent (`backend/agents/design_agent.py`)**
   - **Role:** `Software Architect`
   - **Responsibilities:** Translates approved requirements into a recommended technology stack, system architecture, major components, database/API design (when applicable), folder structure, and component data flow.
   - **Gate:** Formal Approval Gate (`Approve & Continue` or `Request Changes`).

3. **Coding Agent (`backend/agents/coding_agent.py`)**
   - **Role:** `Software Developer`
   - **Responsibilities:** Generates complete, modular source files—including a root-level `main.py` entry point and dependency/configuration files—formatted strictly with `FILE: <relative/path>` markers followed by closed fenced code blocks. Output is immediately parsed and written to the active workspace via `extract_and_save_files()`.
   - **Gate:** Continuation Stage Review (`Continue to Next Stage` or `Request Changes`).

4. **Testing Agent (`backend/agents/testing_agent.py`)**
   - **Role:** `Software Test Engineer`
   - **Responsibilities:** Reviews approved requirements and generated code (up to 3,000 characters of code context) to produce at most 5 concise, high-impact functional and edge-case test scenarios with automated test code, inputs, and expected outputs without modifying application source files.
   - **Gate:** Continuation Stage Review (`Continue to Next Stage` or `Request Changes`).

5. **Debugging Agent (`backend/agents/debugging_agent.py`)**
   - **Role:** `Software Debugging Engineer`
   - **Responsibilities:** Inspects generated source code and testing output to identify bugs, analyze potential test failures, determine root causes, and suggest or provide corrected code while preserving the existing architecture.
   - **Gate:** Continuation Stage Review (`Continue to Next Stage` or `Request Changes`).

6. **Documentation Agent (`backend/agents/documentation_agent.py`)**
   - **Role:** `Technical Documentation Engineer`
   - **Responsibilities:** Synthesizes requirements, design, code, testing, and debugging outputs into concise, accurate project documentation covering overview, features, stack, structure, installation, configuration, run commands, and testing instructions.
   - **Gate:** Final Continuation Stage Review (`Finish Build` or `Request Changes`).

---

## 8. Technology Stack

| Layer | Technology / Library | Purpose in DevFactory AI |
| :--- | :--- | :--- |
| **Language** | Python (`3.13.14` in `venv`) | Core runtime for backend orchestration, agents, tools, and UI |
| **Web Framework** | Streamlit (`1.67.0`) | Multi-view web IDE, `@st.fragment(run_every=0.5)`, `st.html()`, `AppTest` |
| **LLM Inference** | `groq` Python SDK | Chat completions against Groq-hosted models (default `openai/gpt-oss-120b`) |
| **Environment** | `python-dotenv` | Loads `GROQ_API_KEY`, `GROQ_MODEL`, and `GROQ_TIMEOUT` from `.env` |
| **Persistence** | Python `sqlite3` (stdlib) | Local relational storage (`~/.devfactory_ai/history.db`) with `BEGIN IMMEDIATE` |
| **Concurrency** | `threading`, `queue` (stdlib) | Managed daemon worker threads, per-session locks, and FIFO event queue |
| **OS Integration** | `tkinter.filedialog` (subprocess) | Thread-safe native Windows folder picker (`pick_folder_native`) |
| **Testing** | `pytest` (`9.2.0`), `unittest.mock`, `AppTest` | Unit tests for code extraction and end-to-end UI/orchestrator verification |
| **Styling** | Custom CSS + `.streamlit/config.toml` | Dark navy theme (`#080C14`), Inter & JetBrains Mono fonts, status indicators |

---

## 9. Implementation Details

### 9.1 Frontend (`app.py`, `frontend/`)
- **Entry Point (`app.py`):** Configures wide layout and page metadata, injects custom CSS (`inject_custom_css()`), initializes session state (`init_session_state()`), and routes between `render_landing_screen()` (when `current_workspace` is `None`) and `render_sidebar()` + `render_main_interface()`.
- **Styling (`frontend/styles.py`, `.streamlit/config.toml`):** Uses Streamlit's native dark theme alongside `st.html()` (`render_html()`) to avoid CommonMark treating indented HTML/SVG blocks as literal code blocks.
- **Navigation (`frontend/views/sidebar.py`):** Displays active workspace name/path, `← Back to Workspaces`, five navigation views (`Overview`, `AI Factory`, `Generated Files`, `Execution Results`, `History`), and live 6-agent status dots reading from `get_effective_statuses(ws_session)`.
- **Main Views (`frontend/views/main_interface.py`):**
  - **Overview:** Workspace file count, completed agent count, last modified timestamp, 6-agent summary grid, and recent build activity.
  - **AI Factory:** Chat-first layout (`75%` conversation / `25%` compact `Live Execution` panel) with starter prompts, inline clarification answering, and automatic full-screen **Stage Review** transitions (`_render_full_screen_stage_review`).
  - **Generated Files:** Isolated workspace file browser (`list_workspace_files`) with syntax-highlighted `st.code()` preview and `st.download_button()`.
  - **Execution Results:** Build session selector (`st.selectbox`) with 7 tabbed deliverable views (`Requirements`, `Design`, `Code`, `Created Files`, `Testing`, `Debugging`, `Documentation`).
  - **History:** Lists all persisted build sessions for the active workspace with `Inspect Outputs` navigation and full conversation logs.

### 9.2 Backend & Shared Context (`backend/agents/`, `backend/orchestrator/`)
- **`BaseAgent` (`backend/agents/base_agent.py`):** Formats the task and JSON-serialized `context` into a structured user prompt, logs timestamped initialization/completion (`flush=True`), emits optional `progress_callback` phase updates, and calls `generate_response()`.
- **`ProjectContext` (`backend/orchestrator/project_context.py`):** Serializable dataclass holding `initial_prompt`, `extracted_info`, `clarifications`, `assumptions`, `approved_decisions`, `stage_outputs`, `created_files`, `stage_approvals`, `stage_statuses`, `clarified_stages`, `reviewed_stages`, `pending_clarification`, `pending_approval`, `pending_review`, `modification_requests`, `current_stage`, `last_completed_stage`, and `workflow_status`.
- **`SoftwareFactory` (`backend/orchestrator/orchestrator.py`):**
  - Preserves `build_software(project_idea, status_callback=None)` for CLI compatibility (`main.py`).
  - Implements `run_until_pause(project_context, status_callback=None, session_id=None)` for interactive, checkpointed execution:
    - Skips stages already marked `"completed"` and approved/reviewed.
    - Runs `_assess_stage_readiness()` (30s timeout) once per stage to extract structured project info and decide whether genuine ambiguities require `"needs_input"` clarification.
    - Executes `_execute_stage_agent()` with phase callbacks, elapsed-time tracking, and 9-point `[CODING TRACE 1/9]`–`[CODING TRACE 9/9]` boundary logging for Coding.
    - Distinguishes `LLMTimeoutError`, `LLMAPIError`, and `CodeExtractionError`, preserving partial raw `coding` output on extraction failure.

### 9.3 LLM Integration (`backend/services/llm_service.py`)
- Initializes a `Groq` client with `GROQ_API_KEY` and `DEFAULT_TIMEOUT` (default `90` seconds via `GROQ_TIMEOUT`).
- Wraps `client.chat.completions.create(..., temperature=0.3, timeout=req_timeout)` in `generate_response()`, catching `APITimeoutError` (raising `LLMTimeoutError`) and `APIConnectionError`/`APIError` (raising `LLMAPIError`), and logging request/response timestamps and character counts.

### 9.4 Code Extraction and File Management (`backend/tools/`)
- **`extract_and_save_files()` (`backend/tools/code_extractor.py`):**
  - Primary match: `_FILE_MARKER_PATTERN` (`FILE: <relative/path>` with optional bold/backtick wrappers and blank lines) followed by a closed fenced code block.
  - Fallback match: `_HEADING_FILE_PATTERN` (Markdown headings containing unambiguous filenames validated by `_looks_like_filename()`).
  - Security & quality validation (`_validate_relative_path()`): normalizes `\` to `/`, strips `./`, rejects empty paths, absolute paths (`/`, `C:\`), `..` traversal, invalid Windows characters, and empty code blocks.
  - Failure diagnostics (`_log_extraction_diagnostics()`): logs failure reason, detected markers, fenced block count, and secret-redacted first 1,000 characters.
- **`create_file()` (`backend/tools/file_manager.py`):** Resolves `(workspace / raw_path).resolve()` against the active workspace root, verifies `workspace in target.parents`, creates parent directories, writes UTF-8 text, and logs the absolute saved path.

### 9.5 Background Execution, Event Queue, and Fragment Polling (`frontend/execution_manager.py`)
- **`start_pipeline_worker(workspace_path, session_id, project_context)`:** Acquires a per-`(workspace_path, session_id)` lock (`acquire_session_lock`), clones `ProjectContext`, and launches a daemon `threading.Thread` executing `SoftwareFactory.run_until_pause()`.
- **Thread-Safe Event Queue:** `PipelineWorker.push_event()` enqueues monotonic `seq`-numbered dictionaries (`session_id`, `stage_key`, `status`, `payload`, `outcome`, `context_dict`, `timestamp`) into `queue.Queue`. Worker threads never call Streamlit APIs.
- **Main-Thread Consumption & Fragment Polling:** `_render_live_execution_fragment` (`@st.fragment(run_every=0.5)`) calls `drain_worker_events()`, ignores stale `seq` or mismatched `session_id` events, updates `ws_session`, renders `render_workflow_panel()`, and calls `st.rerun(scope="app")` when `pipeline_done` arrives.

### 9.6 Database Persistence (`frontend/history_store.py`)
- Stores all data in `~/.devfactory_ai/history.db` (outside user project directories) using two tables:
  - `build_sessions`: `id`, `workspace_path`, `project_request`, `status`, `started_at`, `completed_at`, `error_message`, per-stage output columns, `created_files_json`, `stage_statuses_json`, `project_context_json`, `current_stage`, `last_completed_stage`.
  - `chat_messages`: `id`, `workspace_path`, `session_id`, `role`, `content`, `created_at`.
- Uses `BEGIN IMMEDIATE` transactions in `save_project_context()` for atomic checkpoints and auto-migrates missing columns via `PRAGMA table_info`.

### 9.7 Workspace Management (`frontend/workspace_picker.py`, `frontend/state.py`)
- **Native Picker:** `pick_folder_native()` invokes `tkinter.filedialog.askdirectory()` inside a short-lived `sys.executable` subprocess to remain thread-safe with Streamlit's ScriptRunner.
- **Creation & Restoration:** `create_workspace_folder()` validates existing parent directories and safe folder names without overwriting existing folders. `_hydrate_workspace_session()` restores chat history, build sessions, and `ProjectContext` by canonical path, converting any stale `"running"` stage (with no active lock) into `"interrupted"` for resume recovery.

---

## 10. Testing and Validation

Validation in this project consists of **automated unit tests**, **automated Streamlit `AppTest` integration checks** (with mocked LLM calls), and **live Groq API / manual UI verification**.

### 10.1 Automated Unit Tests (`tests/test_code_extractor.py`)
Executed via `.\venv\Scripts\python.exe -m pytest tests/test_code_extractor.py -v` (**9 passed in 0.11s**):

| Test Case | Purpose | Result |
| :--- | :--- | :--- |
| `test_single_python_file` | Extracts single `FILE: main.py` block | Passed |
| `test_multiple_files` | Extracts `main.py` and `requirements.txt` | Passed |
| `test_nested_folders_unix_and_windows_separators` | Normalizes `/` and `\` nested paths | Passed |
| `test_markdown_headings_with_filenames` | Extracts `### main.py` and ``## `src/config.py` `` | Passed |
| `test_missing_filename_raises` | Rejects unnamed code blocks with `ValueError` | Passed |
| `test_empty_code_block_rejected` | Rejects whitespace-only code blocks | Passed |
| `test_malformed_output_raises` | Rejects unclosed code fences | Passed |
| `test_path_traversal_and_absolute_paths_rejected` | Blocks `../`, `C:\...`, and `/etc/passwd` | Passed |
| `test_explanatory_response_with_code_examples_ignored_and_preserves_existing` | Ignores prose headings (`### Example Usage`) and preserves existing files | Passed |

### 10.2 Automated Integration & Lifecycle Verification (`streamlit.testing.v1.AppTest`)
Executed via `AppTest.from_file('app.py')` using isolated temporary SQLite databases, temporary workspaces, and `unittest.mock.patch` on `_assess_stage_readiness` and `generate_response`:
- **Workspace Navigation & Creation:** Verified landing screen defaults (empty Parent Directory), empty-name/existing-folder/invalid-parent error handling, automatic navigation to `Overview` on open/create, and `← Back to Workspaces`.
- **HTML Rendering:** Verified zero raw HTML tags appear in `st.markdown` elements across all views.
- **Live Worker & Fragment Flow (All 6 Agents):** Verified `Requirements → Design → Coding → Testing → Debugging → Documentation` transitions (`Running → Completed`), adaptive clarification (`needs_input`), full-screen approval gates (`awaiting_approval` / `stage_review`), and zero duplicate agent executions across polling ticks.
- **Failure & Checkpointing Recovery:** Verified `LLMAPIError` and `CodeExtractionError` transition Coding to `failed` in memory, SQLite, and UI; verified interrupted Coding/Testing sessions resume from the exact interrupted stage without rerunning completed stages; verified workspace isolation across multiple workspaces.

### 10.3 Live Groq API & Manual Testing
- **Live Coding Agent Verification:** Executed `SoftwareFactory.run_until_pause()` directly against Groq (`openai/gpt-oss-120b`) for a minimal CLI calculator prompt on a temporary workspace; Groq responded in `2.72s` (`1214 chars`), and `extract_and_save_files()` saved `calculator.py` and `main.py` with `stage_statuses['coding'] == 'completed'`.
- **Manual Streamlit UI Testing:** Interactive UI layout, native Windows folder picker (`Browse`), and visual styling were verified manually in the browser by running the Streamlit server.

---

## 11. Results and Discussion

The implemented architecture resolves the three core challenges identified during development:

1. **Non-Blocking Live Observability:** Moving `run_until_pause()` off the Streamlit ScriptRunner thread into `PipelineWorker` paired with `@st.fragment(run_every=0.5)` eliminated UI freezes during 10–30 second Groq inference calls and ensured `Running → Completed / Failed` transitions appear automatically without manual navigation.
2. **Reliable Code Extraction:** Fixing the unclosed code fence in `CodingAgent.system_prompt` and hardening `extract_and_save_files()` with path validation and fallback heading support eliminated silent extraction failures while protecting the host filesystem from traversal.
3. **True Session Continuity:** Persisting `ProjectContext` atomically in SQLite after every stage transition ensures that browser refreshes, crashes, and workspace switches preserve exact progress and resume from the interrupted stage.

---

## 12. Limitations

1. **In-Process Worker Registry:** `_WORKERS` and `_ACTIVE_EXECUTIONS` in `execution_manager.py` and `history_store.py` are process-local in-memory structures; if the Streamlit server process is killed mid-run, the worker cannot continue in the background, and the session is marked `"interrupted"` upon next open.
2. **Sequential Stage Execution & Context Truncation:** Agents execute strictly sequentially, and downstream context payloads (e.g., `requirements[:3000]`, `code[:3000]`) are character-truncated to fit prompt budgets, which may omit details in very large multi-file projects.
3. **No Automated Test Runner Execution:** The `TestingAgent` generates test cases and test code as text/deliverables, and `DebuggingAgent` performs static LLM review; DevFactory AI does not automatically execute generated user applications or `pytest` inside a sandboxed runtime.
4. **Windows-Oriented Folder Picker:** `pick_folder_native()` relies on `tkinter` in a subprocess, which requires a local desktop display session and is not suitable for headless cloud deployments without falling back to manual path entry.

---

## 13. Future Enhancements

1. **Sandboxed Test & Execution Runner:** Execute generated applications and `pytest` suites inside an isolated subprocess or container and feed actual stack traces into `DebuggingAgent`.
2. **AST / Semantic Context Summarization:** Replace fixed character slicing (`[:3000]`) with symbol/file summaries so large multi-file codebases retain full architectural context.
3. **Streaming Token Output:** Stream Groq chat completion tokens into the **Stage Outputs** review area while an agent is generating long deliverables.
4. **Multi-Provider LLM & Model Selection:** Allow per-stage model configuration in the UI while preserving Groq as the primary inference backend.

---

## 14. Conclusion

**DevFactory AI** demonstrates a structured, fault-tolerant approach to agentic software engineering. By combining six specialized SDLC agents, adaptive clarification, mandatory human approval gates, safe workspace code extraction, a non-blocking background worker with Streamlit fragment polling, and atomic SQLite checkpointing, the platform provides a cohesive, resumable software development environment that maintains clear separation between conversational interaction, live execution state, and formal engineering deliverables.

---

## References

1. Streamlit Documentation — *Fragments (`@st.fragment`)*, *App Testing (`streamlit.testing.v1.AppTest`)*, and *HTML Rendering (`st.html`)*.
2. Groq Python SDK Documentation — *Chat Completions API and Timeout/Error Handling*.
3. Python 3 Standard Library Documentation — `sqlite3`, `threading`, `queue`, `pathlib`, `re`, and `tkinter.filedialog`.
4. Project Source Code — `app.py`, `main.py`, `backend/`, `frontend/`, and `tests/test_code_extractor.py` in the DevFactory AI repository.
