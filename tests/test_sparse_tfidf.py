import math
from unittest.mock import patch

from backend.services import repository_discovery as rd
from backend.services.repository_discovery import (
    LocalTfidfEmbeddingProvider,
    SemanticFileDiscovery,
    SourceFileRecord,
    SymbolRecord,
    _cosine_similarity,
    _tokenize,
)


def test_a_sparse_vectors_contain_only_nonzero_l2_normalized_features():
    provider = LocalTfidfEmbeddingProvider()
    vecs = provider.embed_texts([
        "calculate attendance percentage for students",
        "render invoice pdf report",
    ])
    assert len(vecs) == 2
    for vec in vecs:
        assert isinstance(vec, dict)
        assert len(vec) > 0
        assert all(w > 0.0 for w in vec.values())
        norm = math.sqrt(sum(w * w for w in vec.values()))
        assert math.isclose(norm, 1.0, rel_tol=1e-6)


def test_b_and_c_similar_docs_rank_higher_and_score_query_matches_cosine():
    provider = LocalTfidfEmbeddingProvider()
    docs = [
        "def calculate_attendance_percentage(present, total): return present / total",
        "def send_email_notification(recipient, subject): pass",
        "class InvoiceGenerator: def render_pdf(self): pass",
    ]
    query = "attendance percentage calculation"
    vecs = provider.embed_texts([query] + docs)
    cos_scores = [_cosine_similarity(vecs[0], v) for v in vecs[1:]]
    inv_scores = provider.score_query(query, docs)

    assert cos_scores[0] > cos_scores[1]
    assert cos_scores[0] > cos_scores[2]
    for a, b in zip(cos_scores, inv_scores):
        assert math.isclose(a, b, rel_tol=1e-6)


def test_d_and_e_empty_and_repeated_documents_handled_safely():
    provider = LocalTfidfEmbeddingProvider()
    assert provider.embed_texts([]) == []
    assert provider.score_query("hello", []) == []

    vecs = provider.embed_texts(["", "   ", "the and or"])
    assert vecs == [{}, {}, {}]
    assert _cosine_similarity({}, {}) == 0.0

    rep_vecs = provider.embed_texts(["calculate gpa", "calculate gpa", "unrelated xyz"])
    assert math.isclose(_cosine_similarity(rep_vecs[0], rep_vecs[1]), 1.0, rel_tol=1e-6)


def test_f_and_g_no_dense_numpy_matrix_and_large_synthetic_corpus():
    provider = LocalTfidfEmbeddingProvider()
    corpus = [
        f"module_{i} function_alpha_{i} process_data_{i % 25} handler_item_{i}"
        for i in range(600)
    ]
    with patch.object(rd.np, "zeros", side_effect=AssertionError("Dense np.zeros matrix must not be allocated")):
        scores = provider.score_query("process_data_7 function_alpha_7", corpus)
    assert len(scores) == 600
    assert max(scores) > 0.0


def test_h_symbol_ranking_uses_bounded_candidate_selection():
    provider = LocalTfidfEmbeddingProvider()
    disc = SemanticFileDiscovery(embedding_provider=provider)

    # Create 200 symbols across 20 files (exceeds max_candidate_symbols=120)
    files = []
    for f_idx in range(20):
        syms = [
            SymbolRecord(
                file_path=f"mod_{f_idx}.py",
                name=f"fn_{f_idx}_{s_idx}",
                kind="function",
                docstring="generic helper",
                start_line=s_idx * 3 + 1,
                end_line=s_idx * 3 + 2,
                source=f"def fn_{f_idx}_{s_idx}():\n    return {s_idx}\n",
            )
            for s_idx in range(10)
        ]
        files.append(
            SourceFileRecord(
                rel_path=f"mod_{f_idx}.py",
                size_bytes=200,
                extension=".py",
                content="",
                symbols=syms,
            )
        )

    embedded_counts = []
    orig_embed = provider.embed_texts

    def spy_embed(texts):
        embedded_counts.append(len(texts))
        return orig_embed(texts)

    with patch.object(provider, "embed_texts", side_effect=spy_embed):
        disc._rank_and_retrieve_symbols(
            feature_query="update fn_0_9",
            query_tokens=set(_tokenize("update fn_0_9")),
            files=files,
            relevant_file_paths={"mod_0.py"},
            max_candidate_symbols=40,
        )

    # Embedded only bounded candidates (query + <=40 candidates), not all 200 symbols
    assert embedded_counts[-1] <= 41


def test_i_and_j_lru_cache_eviction_and_content_invalidation(tmp_path):
    rd._FILE_EMBEDDING_CACHE.clear()
    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
    (tmp_path / "c.py").write_text("def gamma():\n    return 3\n", encoding="utf-8")

    class _CountingProvider(rd.EmbeddingProvider):
        provider_name = "counting-mock"
        supports_incremental_cache = True

        def __init__(self):
            self.calls = []

        def embed_texts(self, texts):
            self.calls.append(list(texts))
            return [[1.0, 0.0] for _ in texts]

    provider = _CountingProvider()
    disc = SemanticFileDiscovery(embedding_provider=provider)

    with patch.object(rd, "_MAX_EMBEDDING_CACHE_SIZE", 2):
        # Cache holds at most 2 entries; inserting 3 files evicts only the oldest, not all
        disc._compute_texts_with_cache("q", ["doc_one", "doc_two", "doc_three"])
        assert len(rd._FILE_EMBEDDING_CACHE) == 2

        # doc_two and doc_three remain cached; only query + doc_one need embedding
        disc._compute_texts_with_cache("q", ["doc_two", "doc_three"])
        assert len(provider.calls[-1]) == 1  # only query

        # Changing content invalidates only the changed text
        disc._compute_texts_with_cache("q", ["doc_two_modified", "doc_three"])
        assert len(provider.calls[-1]) == 2  # query + doc_two_modified
    rd._FILE_EMBEDDING_CACHE.clear()
