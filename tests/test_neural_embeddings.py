import math
from pathlib import Path
from unittest.mock import MagicMock, patch
from streamlit.testing.v1 import AppTest

from backend.services import repository_discovery as rd
from backend.services.repository_discovery import (
    EmbeddingProvider,
    FallbackEmbeddingProvider,
    LocalTfidfEmbeddingProvider,
    SemanticFileDiscovery,
    SentenceTransformerEmbeddingProvider,
    discover_relevant_files,
)


class _MockSemanticProvider(EmbeddingProvider):
    """Deterministic semantic vector mock that maps synonyms into shared concept dimensions."""

    provider_name = "mock-semantic"
    supports_incremental_cache = True

    def __init__(self):
        self.calls = []

    def embed_texts(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for t in texts:
            low = t.lower()
            # Concept 0: auth/login/sign-in; Concept 1: attendance/presence; Concept 2: database/sql
            v = [
                1.0 if any(k in low for k in ("auth", "login", "sign-in", "password")) else 0.0,
                1.0 if any(k in low for k in ("attendance", "presence", "absent")) else 0.0,
                1.0 if any(k in low for k in ("postgres", "database", "sql", "pool")) else 0.0,
                0.05,
            ]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            vectors.append([x / norm for x in v])
        return vectors


def test_a_and_b_semantic_queries_and_unrelated_query(tmp_path):
    rd._FILE_EMBEDDING_CACHE.clear()
    (tmp_path / "auth.py").write_text("def verify_user(name, secret):\n    return True\n", encoding="utf-8")
    (tmp_path / "attendance.py").write_text("def mark_present(sid):\n    return True\n", encoding="utf-8")

    disc = SemanticFileDiscovery(embedding_provider=_MockSemanticProvider())

    # Test A: two differently worded queries with similar meaning retrieve auth.py
    r1 = disc.discover(tmp_path, "Add user sign-in verification")
    r2 = disc.discover(tmp_path, "Implement account login check")
    assert r1["relevant_files"][0]["path"] == "auth.py"
    assert r2["relevant_files"][0]["path"] == "auth.py"

    # Test B: unrelated query should not score high enough for modify_existing
    r3 = disc.discover(tmp_path, "Configure PostgreSQL connection pooling")
    assert r3["strategy"] == "create_new"


def test_c_tfidf_fallback_when_neural_model_fails(tmp_path):
    (tmp_path / "attendance.py").write_text("def calculate_attendance(p, t):\n    return p / t\n", encoding="utf-8")

    failing_neural = SentenceTransformerEmbeddingProvider(model_name="nonexistent-model")
    with patch.object(failing_neural, "_get_model", side_effect=ImportError("sentence-transformers not installed")):
        provider = FallbackEmbeddingProvider(primary=failing_neural, fallback=LocalTfidfEmbeddingProvider())
        disc = SemanticFileDiscovery(embedding_provider=provider)
        report = disc.discover(tmp_path, "Update attendance calculation")

    assert report["embedding_provider"] == "local-tfidf"
    assert report["relevant_files"][0]["path"] == "attendance.py"


def test_d_batch_embedding_and_model_singleton_cache():
    rd._SENTENCE_TRANSFORMER_CACHE.clear()
    fake_model = MagicMock()
    fake_model.encode.return_value = [[1.0, 0.0], [0.0, 1.0]]

    fake_st_cls = MagicMock(return_value=fake_model)
    try:
        with patch.dict("sys.modules", {"sentence_transformers": MagicMock(SentenceTransformer=fake_st_cls)}):
            p = SentenceTransformerEmbeddingProvider(model_name="all-MiniLM-L6-v2")
            vecs1 = p.embed_texts(["query one", "doc one"])
            vecs2 = p.embed_texts(["query two", "doc two"])
    finally:
        rd._SENTENCE_TRANSFORMER_CACHE.clear()

    assert len(vecs1) == 2 and len(vecs2) == 2
    # Model loaded only once via singleton cache
    assert fake_st_cls.call_count == 1
    assert fake_model.encode.call_count == 2


def test_f_file_change_invalidates_cached_embedding(tmp_path):
    rd._FILE_EMBEDDING_CACHE.clear()
    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

    mock_provider = _MockSemanticProvider()
    disc = SemanticFileDiscovery(embedding_provider=mock_provider)

    # First run: embeds [query, a.py, b.py] -> 3 texts
    disc.discover(tmp_path, "Update alpha")
    assert len(mock_provider.calls[-1]) == 3

    # Second run (no file changes): embeds only [query] -> 1 text
    disc.discover(tmp_path, "Update alpha again")
    assert len(mock_provider.calls[-1]) == 1

    # Modify a.py -> invalidates only a.py's cache entry -> embeds [query, a.py] -> 2 texts
    (tmp_path / "a.py").write_text("def alpha():\n    return 42\n", encoding="utf-8")
    disc.discover(tmp_path, "Update alpha third time")
    assert len(mock_provider.calls[-1]) == 2


def test_g_app_starts_cleanly_without_sentence_transformers(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-for-ui-check")
    # Default auto mode falls back cleanly even when sentence-transformers is not installed
    report = discover_relevant_files(tmp_path, "Build a todo app")
    assert report["embedding_provider"] in ("local-tfidf", "sentence-transformers:all-MiniLM-L6-v2")

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=10)
    at.run()
    assert not at.exception
