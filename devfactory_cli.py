import argparse
from pathlib import Path

from backend.orchestrator.orchestrator import SoftwareFactory


def main():
    parser = argparse.ArgumentParser(description="DevFactory AI CLI")
    parser.add_argument(
        "--workspace",
        default=None,
        help="Target workspace folder path (defaults to ./workspace).",
    )
    parser.add_argument(
        "--idea",
        default=None,
        help="Software project idea or feature request.",
    )
    parser.add_argument(
        "--agentic",
        action="store_true",
        help="Enable agentic Coding/Testing/Debugging execution and dynamic test-debug-test routing.",
    )
    parser.add_argument(
        "--agent",
        default=None,
        help="Run a single agent independently (e.g., requirements, design, coding, testing, debugging, documentation).",
    )
    args = parser.parse_args()

    workspace_path = str(Path(args.workspace).resolve()) if args.workspace else None
    project_idea = args.idea or input("Enter your software project idea: ")

    factory = SoftwareFactory(workspace_path=workspace_path, agentic_mode=args.agentic)

    if args.agent:
        res = factory.run_agent_task(args.agent, project_idea)
        print(f"\n===== AGENT RESULT ({args.agent} -> {res.status.upper()}) =====")
        if res.output:
            print(res.output)
        if res.status == "needs_input" and res.questions:
            print("\nQuestions:")
            for i, q in enumerate(res.questions, 1):
                print(f"  {i}. {q}")
        if res.status == "handoff":
            target = res.target_agent or res.target_stage
            print(f"\nSuggested handoff: {target} ({res.reason})")
        if res.status == "failed":
            print(f"\nError: {res.reason or res.error}")
        if res.tool_trace:
            print(f"\nTools executed: {len(res.tool_trace)}")
        return

    results = factory.build_software(project_idea)

    if results.get("workflow_status") == "skipped":
        print(f"\n[{results.get('intent')}] {results.get('response')}")
        return

    print("\n===== FINAL RESULTS =====")
    for stage, output in results.items():
        print(f"\n--- {stage.upper()} ---")
        print(output)


if __name__ == "__main__":
    main()
