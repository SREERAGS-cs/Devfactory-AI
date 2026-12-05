import pytest
from backend.tools.code_extractor import extract_and_save_files


def test_single_python_file(tmp_path):
    output = (
        "FILE: main.py\n"
        "```python\n"
        "print('Hello World')\n"
        "```\n"
    )
    created = extract_and_save_files(output, workspace_path=tmp_path)
    assert len(created) == 1
    assert (tmp_path / "main.py").read_text(encoding="utf-8") == "print('Hello World')"


def test_multiple_files(tmp_path):
    output = (
        "FILE: main.py\n"
        "```python\n"
        "import streamlit\n"
        "print('app')\n"
        "```\n\n"
        "FILE: requirements.txt\n"
        "```text\n"
        "streamlit\n"
        "pandas\n"
        "```\n"
    )
    created = extract_and_save_files(output, workspace_path=tmp_path)
    assert len(created) == 2
    assert (tmp_path / "main.py").exists()
    assert (tmp_path / "requirements.txt").read_text(encoding="utf-8") == "streamlit\npandas"


def test_nested_folders_unix_and_windows_separators(tmp_path):
    output = (
        "FILE: src/models/student.py\n"
        "```python\n"
        "class Student:\n"
        "    pass\n"
        "```\n\n"
        "FILE: src\\utils\\helpers.py\n"
        "```python\n"
        "def ping():\n"
        "    return 'pong'\n"
        "```\n"
    )
    created = extract_and_save_files(output, workspace_path=tmp_path)
    assert len(created) == 2
    assert (tmp_path / "src" / "models" / "student.py").exists()
    assert (tmp_path / "src" / "utils" / "helpers.py").exists()


def test_markdown_headings_with_filenames(tmp_path):
    output = (
        "### main.py\n"
        "```python\n"
        "def run():\n"
        "    return True\n"
        "```\n\n"
        "## `src/config.py`\n"
        "```python\n"
        "DEBUG = False\n"
        "```\n"
    )
    created = extract_and_save_files(output, workspace_path=tmp_path)
    assert len(created) == 2
    assert (tmp_path / "main.py").exists()
    assert (tmp_path / "src" / "config.py").exists()


def test_missing_filename_raises(tmp_path):
    output = (
        "```python\n"
        "print('no file marker')\n"
        "```\n"
    )
    with pytest.raises(ValueError, match="No files found"):
        extract_and_save_files(output, workspace_path=tmp_path)


def test_empty_code_block_rejected(tmp_path):
    output = (
        "FILE: main.py\n"
        "```python\n"
        "   \n"
        "```\n"
    )
    with pytest.raises(ValueError, match="Empty code block"):
        extract_and_save_files(output, workspace_path=tmp_path)
    assert not (tmp_path / "main.py").exists()


def test_malformed_output_raises(tmp_path):
    output = "FILE: main.py\n```python\nprint('unclosed fence')\n"
    with pytest.raises(ValueError, match="No files found"):
        extract_and_save_files(output, workspace_path=tmp_path)


def test_path_traversal_and_absolute_paths_rejected(tmp_path):
    output = (
        "FILE: ../outside.py\n"
        "```python\n"
        "print('evil')\n"
        "```\n\n"
        "FILE: C:\\Windows\\Temp\\evil.py\n"
        "```python\n"
        "print('evil')\n"
        "```\n\n"
        "FILE: /etc/passwd\n"
        "```text\n"
        "root:x:0:0\n"
        "```\n"
    )
    with pytest.raises(ValueError, match="No files found"):
        extract_and_save_files(output, workspace_path=tmp_path)
    assert not (tmp_path.parent / "outside.py").exists()


def test_explanatory_response_with_code_examples_ignored_and_preserves_existing(tmp_path):
    existing = tmp_path / "keep_me.py"
    existing.write_text("# existing code", encoding="utf-8")

    output = (
        "### Example Usage\n"
        "Here is how you can run the module:\n\n"
        "### Installation\n"
        "```bash\n"
        "pip install streamlit\n"
        "```\n\n"
        "### Quick Demo\n"
        "```python\n"
        "print('demo')\n"
        "```\n"
    )
    with pytest.raises(ValueError, match="No files found"):
        extract_and_save_files(output, workspace_path=tmp_path)

    assert existing.read_text(encoding="utf-8") == "# existing code"
    assert list(tmp_path.iterdir()) == [existing]
