from unittest.mock import patch
import pytest

from backend.tools.code_extractor import extract_and_save_files
from backend.tools.file_manager import apply_targeted_edits


def test_a_modify_one_of_five_functions_preserves_others(tmp_path):
    target = tmp_path / "module.py"
    original = (
        "def f1():\n    return 1\n\n"
        "def f2():\n    return 2\n\n"
        "def f3():\n    return 3\n\n"
        "def f4():\n    return 4\n\n"
        "def f5():\n    return 5\n"
    )
    target.write_text(original, encoding="utf-8")

    output = (
        "MODIFY: module.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "def f3():\n"
        "    return 3\n"
        "===\n"
        "def f3():\n"
        "    return 300\n"
        ">>>REPLACE\n"
        "```\n"
    )
    res = extract_and_save_files(output, workspace_path=tmp_path)
    assert res == ["File modified successfully: module.py"]

    updated = target.read_text(encoding="utf-8")
    assert "return 300" in updated
    for unchanged in ("def f1():\n    return 1", "def f2():\n    return 2", "def f4():\n    return 4", "def f5():\n    return 5"):
        assert unchanged in updated


def test_b_partial_snippet_rejects_full_overwrite_but_allows_targeted_modify(tmp_path):
    target = tmp_path / "large_mod.py"
    original = (
        "def existing_one():\n    return 'one'\n\n"
        "def existing_two():\n    return 'two'\n"
    )
    target.write_text(original, encoding="utf-8")

    # Full-file FILE: overwrite with incomplete_files must be rejected
    full_overwrite = (
        "FILE: large_mod.py\n"
        "```python\n"
        "def existing_one():\n    return 'updated'\n"
        "```\n"
    )
    with pytest.raises(ValueError, match="Refusing to overwrite existing file"):
        extract_and_save_files(
            full_overwrite,
            workspace_path=tmp_path,
            incomplete_files={"large_mod.py"},
        )
    assert target.read_text(encoding="utf-8") == original

    # Targeted MODIFY: succeeds even when only a partial snippet was in context
    targeted = (
        "MODIFY: large_mod.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "def existing_two():\n"
        "    return 'two'\n"
        "===\n"
        "def existing_two():\n"
        "    return 'two_enhanced'\n"
        ">>>REPLACE\n"
        "```\n"
    )
    res = extract_and_save_files(
        targeted,
        workspace_path=tmp_path,
        incomplete_files={"large_mod.py"},
    )
    assert res == ["File modified successfully: large_mod.py"]
    updated = target.read_text(encoding="utf-8")
    assert "return 'one'" in updated
    assert "return 'two_enhanced'" in updated


def test_c_ambiguous_anchor_rejected(tmp_path):
    target = tmp_path / "dup.py"
    original = (
        "def alpha():\n    x = 1\n    return x\n\n"
        "def beta():\n    x = 1\n    return x\n"
    )
    target.write_text(original, encoding="utf-8")

    output = (
        "MODIFY: dup.py\n"
        "```text\n"
        "<<<SEARCH\n"
        "    x = 1\n"
        "    return x\n"
        "===\n"
        "    x = 2\n"
        "    return x\n"
        ">>>REPLACE\n"
        "```\n"
    )
    with pytest.raises(ValueError, match="Ambiguous edit"):
        extract_and_save_files(output, workspace_path=tmp_path)
    assert target.read_text(encoding="utf-8") == original


def test_d_create_genuinely_new_file_works(tmp_path):
    output = (
        "CREATE: utils/formatter.py\n"
        "```python\n"
        "def fmt(v):\n"
        "    return str(v).strip()\n"
        "```\n"
    )
    res = extract_and_save_files(output, workspace_path=tmp_path)
    assert res == ["File created successfully: utils/formatter.py"]
    assert (tmp_path / "utils" / "formatter.py").exists()


def test_e_failed_validation_or_symbol_deletion_preserves_original(tmp_path):
    target = tmp_path / "service.py"
    original = (
        "def keep_me():\n    return True\n\n"
        "def target_fn():\n    return False\n"
    )
    target.write_text(original, encoding="utf-8")

    # 1. Missing anchor
    with pytest.raises(ValueError, match="not found"):
        apply_targeted_edits(
            "service.py",
            [{"search": "def non_existent():\n    pass", "replace": "def x():\n    pass"}],
            workspace_path=tmp_path,
        )
    assert target.read_text(encoding="utf-8") == original

    # 2. Symbol deletion attempt
    with pytest.raises(ValueError, match="delete existing symbols"):
        apply_targeted_edits(
            "service.py",
            [{"search": "def keep_me():\n    return True", "replace": "# removed"}],
            workspace_path=tmp_path,
        )
    assert target.read_text(encoding="utf-8") == original


def test_f_path_outside_workspace_rejected(tmp_path):
    outside = tmp_path.parent / "outside_target.py"
    outside.write_text("def secret():\n    return 1\n", encoding="utf-8")
    try:
        output = (
            "MODIFY: ../outside_target.py\n"
            "```text\n"
            "<<<SEARCH\n"
            "return 1\n"
            "===\n"
            "return 999\n"
            ">>>REPLACE\n"
            "```\n"
        )
        with pytest.raises(ValueError, match="Path traversal"):
            extract_and_save_files(output, workspace_path=tmp_path)
        assert outside.read_text(encoding="utf-8") == "def secret():\n    return 1\n"
    finally:
        if outside.exists():
            outside.unlink()


def test_g_interrupted_write_does_not_corrupt_original(tmp_path):
    target = tmp_path / "atomic.py"
    original = "def stable():\n    return 'intact'\n"
    target.write_text(original, encoding="utf-8")

    with patch("backend.tools.file_manager.os.replace", side_effect=OSError("Simulated disk interruption")):
        with pytest.raises(OSError, match="Simulated disk interruption"):
            apply_targeted_edits(
                "atomic.py",
                [{"search": "return 'intact'", "replace": "return 'changed'"}],
                workspace_path=tmp_path,
            )

    assert target.read_text(encoding="utf-8") == original
    # Ensure no leftover .tmp files remain in target.parent
    tmp_leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert tmp_leftovers == []
