"""
Tests 44-45: SentenceTransformerEmbedding and CrossEncoderReranker.
Marked @slow — skipped by default in CI.
Run with: pytest -m slow
"""
import os
import pytest

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"

pytestmark = pytest.mark.slow


# ── Test 44 ──────────────────────────────────────────────────────────────────
def test_sentence_transformer_output_is_correct_dimension():
    """SentenceTransformerEmbedding.encode returns a float vector."""
    from app.services.embedding.sentence_transformer import SentenceTransformerEmbedding

    model = SentenceTransformerEmbedding(model_name="all-MiniLM-L6-v2")
    embedding = model.encode("hello world")

    assert isinstance(embedding, list)
    assert len(embedding) > 0
    assert all(isinstance(v, float) for v in embedding)
    # all-MiniLM-L6-v2 produces 384-dimensional vectors
    assert len(embedding) == 384


# ── Test 45 ──────────────────────────────────────────────────────────────────
def test_cross_encoder_ranks_relevant_doc_higher():
    """CrossEncoderReranker ranks a relevant doc above an irrelevant one."""
    from app.services.reranker.cross_encoder_reranker import CrossEncoderReranker
    from app.models.internal import Node, NodeKind, SemanticSummary

    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

    relevant_node = Node(
        uri="u1", name="login", kind=NodeKind.FUNCTION, repo_id="r1",
        file_path="auth.py",
        summary=SemanticSummary(purpose="Handles user login and authentication with JWT tokens"),
    )
    irrelevant_node = Node(
        uri="u2", name="render_dashboard", kind=NodeKind.FUNCTION, repo_id="r1",
        file_path="ui.py",
        summary=SemanticSummary(purpose="Renders the main dashboard UI component"),
    )

    ranked = reranker.rerank("user authentication login", [relevant_node, irrelevant_node], top_n=2)

    assert len(ranked) == 2
    top_node, top_score = ranked[0]
    # The relevant node should rank higher
    assert top_node.uri == "u1"
