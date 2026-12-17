from unittest.mock import patch

from backend.agents.agent_result import AgentResult
from backend.orchestrator.orchestrator import SoftwareFactory
from backend.orchestrator.project_context import ProjectContext
from backend.services.knowledge_graph import KnowledgeGraph


def _seed_full_kg(tmp_path):
    (tmp_path / "helpers.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    (tmp_path / "calc.py").write_text(
        "from helpers import helper\n"
        "SECRET_SOURCE_CODE = 'do_not_expose'\n"
        "def f1(): return 1\n"
        "def f2(): return 2\n"
        "def f3(): return 3\n"
        "def f4(): return 4\n"
        "def add(a, b):\n    return a + b + helper()\n",
        encoding="utf-8",
    )
    (tmp_path / "other.py").write_text("def other():\n    return 0\n", encoding="utf-8")
    kg = KnowledgeGraph(tmp_path)
    from backend.services.repository_discovery import RepositoryInspector
    RepositoryInspector().inspect(tmp_path)
    kg.record_sdlc_event(session_key="s1", stage_key="requirements", agent_name="Requirements Agent", status="complete", summary="Calculator requirement " + "x" * 150)
    kg.record_sdlc_event(session_key="s1", stage_key="design", agent_name="Design Agent", status="complete", summary="Calculator architecture")
    kg.record_sdlc_event(session_key="s1", stage_key="coding", agent_name="Coding Agent", status="complete", summary="Implemented calc.py", affected_files=["calc.py"])
    kg.record_sdlc_event(session_key="s1", stage_key="testing", agent_name="Testing Agent", status="handoff", summary="test_add failed", affected_files=["calc.py"], test_info={"passed": False, "target_path": "test_calc.py"})
    kg.record_sdlc_event(session_key="s1", stage_key="debugging", agent_name="Debugging Agent", status="complete", summary="Fixed add", affected_files=["calc.py"], test_info={"passed": True, "target_path": "test_calc.py"})
    kg.record_sdlc_event(session_key="s1", stage_key="documentation", agent_name="Documentation Agent", status="complete", summary="Documented calc.py", affected_files=["calc.py"])
    return kg


def test_1_2_3_4_5_stage_summaries_focus_limits_direction_and_no_source_leak(tmp_path):
    kg = _seed_full_kg(tmp_path)

    for stage in ("requirements", "design", "coding", "testing", "debugging", "documentation"):
        summary = kg.build_stage_summary(stage, query="calc", focus_files=["calc.py"], max_items=5)
        assert summary["stage"] == stage
        assert 1 <= len(summary["items"]) <= 5
        assert len({item["id"] for item in summary["items"]}) == len(summary["items"])
        for item in summary["items"]:
            assert len(item["summary"]) <= 120
        assert "SECRET_SOURCE_CODE" not in str(summary)

    # Check actual stored relationship direction in debugging summary
    dbg_sum = kg.build_stage_summary("debugging", focus_files=["calc.py"], max_items=5)
    assert any(
        r["relation"] == "RESOLVES" and r["source"].startswith("debug_finding:") and r["target"].startswith("bug:")
        for r in dbg_sum["relationships"]
    )

    # Focus-file prioritization: coding retrieves calc.py + stage neighbors, not unrelated other.py
    coding_sum = kg.build_stage_summary("coding", query="calc", focus_files=["calc.py"], max_items=5)
    coding_ids = [item["id"] for item in coding_sum["items"]]
    assert "file:calc.py" in coding_ids
    assert "file:other.py" not in coding_ids
    assert any(r["relation"] in {"FOUND_IN", "IMPLEMENTED_IN", "DEPENDS_ON", "CONTAINS"} for r in coding_sum["relationships"])

    # Missing focus file handled safely without errors
    missing_sum = kg.build_stage_summary("coding", query="calc", focus_files=["nonexistent_file.py"], max_items=5)
    assert missing_sum["stage"] == "coding"
    assert len(missing_sum["items"]) <= 5


def test_6_empty_graph_returns_empty_dict_without_creating_db(tmp_path):
    kg = KnowledgeGraph(tmp_path)
    assert kg.build_stage_summary("coding", query="anything") == {}
    assert not (tmp_path / ".devfactory" / "repo_index.db").exists()


def test_7_8_9_10_project_context_discovery_and_failure_isolation(tmp_path):
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    factory = SoftwareFactory(workspace_path=str(tmp_path), agentic_mode=True)

    # 8. Empty KG context is omitted cleanly; existing fields preserved
    ctx_obj = ProjectContext(initial_prompt="Build app")
    built_empty = ctx_obj.build_agent_context("requirements", workspace_available=True, knowledge_graph_context={})
    assert "knowledge_graph_context" not in built_empty
    assert built_empty["initial_user_prompt"] == "Build app"
    assert built_empty["workspace_available"] is True

    # 7 & 10. Graph retrieval failure returns {} and does not interrupt CodingAgent
    captured = {}

    def spy_coding(task, context=None, **kwargs):
        captured["ctx"] = context
        return AgentResult(status="complete", output="Done")

    with (
        patch("backend.orchestrator.orchestrator.KnowledgeGraph.build_stage_summary", side_effect=RuntimeError("KG corrupted")),
        patch.object(factory.coding_agent, "run_agentic_coding", side_effect=spy_coding),
    ):
        res = factory.run_agent_task("coding", "Update greet", project_context=ctx_obj)

    assert res.status == "complete"
    assert "knowledge_graph_context" not in captured["ctx"]
    # 9. CodingAgent retains repository_discovery context
    assert "repository_discovery" in captured["ctx"]
    assert captured["ctx"]["repository_discovery"]["relevant_files"][0]["path"] == "app.py"
