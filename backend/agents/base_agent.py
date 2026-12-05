from datetime import datetime
import json
import time
from backend.services.llm_service import generate_response


def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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
{json.dumps(context or {}, indent=2)}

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
