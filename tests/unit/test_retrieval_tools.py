"""
Coverage boost for mcp/tools/retrieval.py — KG_tools class methods
and the registered MCP tool wrappers.
"""
import os
import pytest
from unittest.mock import MagicMock, patch

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"

from app.mcp.tools.retrieval import KG_tools


def _mock_settings(kg):
    s = MagicMock()
    s.get_knowledge_graph.return_value = kg
    return s


# ── get_all_nodes ─────────────────────────────────────────────────────────────
def test_kg_tools_get_all_nodes_success():
    kg = MagicMock()
    kg.get_all_nodes_uri.return_value = ["u1", "u2"]
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_all_nodes()
    assert result["status"] == "pass"
    assert result["count"] == 2
    assert result["nodes"] == [{"uri": "u1"}, {"uri": "u2"}]


def test_kg_tools_get_all_nodes_exception():
    kg = MagicMock()
    kg.get_all_nodes_uri.side_effect = RuntimeError("db down")
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_all_nodes()
    assert result["status"] == "fail"
    assert "db down" in result["error"]


# ── get_node_details ──────────────────────────────────────────────────────────
def test_kg_tools_get_node_details_success():
    kg = MagicMock()
    kg.kg.query.return_value = [
        {"uri": "u1", "name": "login", "kind": "FUNCTION",
         "file_path": "auth.py", "summary_purpose": "auth", "summary_feature_domain": "auth"}
    ]
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_node_details(["u1"])
    assert result["status"] == "pass"
    assert result["count"] == 1
    assert result["nodes"][0]["uri"] == "u1"


def test_kg_tools_get_node_details_with_missing_uris():
    kg = MagicMock()
    kg.kg.query.return_value = [
        {"uri": "u1", "name": "login", "kind": "FUNCTION",
         "file_path": "auth.py", "summary_purpose": "auth", "summary_feature_domain": "auth"}
    ]
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_node_details(["u1", "u2"])  # u2 missing
    assert result["status"] == "pass"
    assert "missing_uris" in result
    assert "u2" in result["missing_uris"]


def test_kg_tools_get_node_details_no_result():
    kg = MagicMock()
    kg.kg.query.return_value = []
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_node_details(["u1"])
    assert result["status"] == "fail"


def test_kg_tools_get_node_details_exception():
    kg = MagicMock()
    kg.kg.query.side_effect = RuntimeError("timeout")
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_node_details(["u1"])
    assert result["status"] == "fail"


# ── get_node_code_details ─────────────────────────────────────────────────────
def test_kg_tools_get_node_code_details_success():
    kg = MagicMock()
    kg.kg.query.return_value = [
        {"uri": "u1", "name": "login", "kind": "FUNCTION",
         "file_path": "auth.py", "code_snippet": "def login(): pass"}
    ]
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_node_code_details(["u1"])
    assert result["status"] == "pass"
    assert result["nodes"][0]["code_snippet"] == "def login(): pass"


def test_kg_tools_get_node_code_details_no_result():
    kg = MagicMock()
    kg.kg.query.return_value = []
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_node_code_details(["u1"])
    assert result["status"] == "fail"


def test_kg_tools_get_node_code_details_missing_uris():
    kg = MagicMock()
    kg.kg.query.return_value = [
        {"uri": "u1", "name": "login", "kind": "FUNCTION",
         "file_path": "auth.py", "code_snippet": "def login(): pass"}
    ]
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_node_code_details(["u1", "u3"])
    assert "missing_uris" in result
    assert "u3" in result["missing_uris"]


def test_kg_tools_get_node_code_details_exception():
    kg = MagicMock()
    kg.kg.query.side_effect = RuntimeError("fail")
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_node_code_details(["u1"])
    assert result["status"] == "fail"


# ── evaluate_retrieval ────────────────────────────────────────────────────────
def test_kg_tools_evaluate_retrieval_perfect():
    result = KG_tools.evaluate_retrieval("q", ["u1", "u2"], ["u1", "u2"])
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["mrr"] == 1.0


def test_kg_tools_evaluate_retrieval_partial():
    result = KG_tools.evaluate_retrieval("q", ["u1", "u3", "u5"], ["u1", "u2"])
    assert result["precision"] == pytest.approx(1 / 3, rel=0.01)
    assert result["recall"] == 0.5
    assert result["mrr"] == 1.0  # u1 is first


def test_kg_tools_evaluate_retrieval_no_overlap():
    result = KG_tools.evaluate_retrieval("q", ["u3", "u4"], ["u1", "u2"])
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    assert result["mrr"] == 0.0


def test_kg_tools_evaluate_retrieval_empty_retrieved():
    result = KG_tools.evaluate_retrieval("q", [], ["u1"])
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0


def test_kg_tools_evaluate_retrieval_precision_at_k():
    result = KG_tools.evaluate_retrieval("q", ["u1", "u2", "u3"], ["u1"])
    assert "P@1" in result["precision_at_k"]
    assert "P@3" in result["precision_at_k"]


# ── get_related_nodes (KG_tools static) ──────────────────────────────────────
def test_kg_tools_get_related_nodes_success():
    from app.models.internal import Node, NodeKind, SemanticSummary
    related_node = Node(uri="u2", name="hash", kind=NodeKind.FUNCTION,
                        repo_id="r1", file_path="utils.py",
                        summary=SemanticSummary(purpose="hash pw"))
    kg = MagicMock()
    kg.set_repo_id = MagicMock()
    kg.get_related_nodes_batch.return_value = {"u1": [related_node]}
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_related_nodes("u1", repo_id="r1")
    assert result["status"] == "pass"
    assert result["count"] == 1


def test_kg_tools_get_related_nodes_list_input():
    from app.models.internal import Node, NodeKind, SemanticSummary
    related_node = Node(uri="u2", name="hash", kind=NodeKind.FUNCTION,
                        repo_id="r1", file_path="utils.py",
                        summary=SemanticSummary(purpose="hash pw"))
    kg = MagicMock()
    kg.set_repo_id = MagicMock()
    kg.get_related_nodes_batch.return_value = {"u1": [related_node]}
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_related_nodes(["u1"], relation_types="USES", repo_id="r1")
    assert result["status"] == "pass"


def test_kg_tools_get_related_nodes_no_repo_id():
    kg = MagicMock()
    kg.get_related_nodes_batch.return_value = {}
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_related_nodes(["u1"])
    assert result["status"] == "pass"
    assert result["count"] == 0


def test_kg_tools_get_related_nodes_exception():
    kg = MagicMock()
    kg.set_repo_id = MagicMock()
    kg.get_related_nodes_batch.side_effect = RuntimeError("KG error")
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_related_nodes("u1", repo_id="r1")
    assert result["status"] == "fail"


# ── get_cluster_summaries (KG_tools static) ───────────────────────────────────
def test_kg_tools_get_cluster_summaries_with_repo():
    kg = MagicMock()
    kg.set_repo_id = MagicMock()
    kg.kg.query.return_value = [{"summary": "Auth cluster"}]
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_cluster_summaries("r1", "p1")
    assert result["status"] == "pass"
    assert len(result["clusters"]) == 1


def test_kg_tools_get_cluster_summaries_repo_all():
    kg = MagicMock()
    kg.set_repo_id = MagicMock()
    kg.kg.query.return_value = []
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_cluster_summaries("all", "p1")
    assert result["status"] == "pass"


def test_kg_tools_get_cluster_summaries_exception():
    kg = MagicMock()
    kg.set_repo_id = MagicMock()
    kg.kg.query.side_effect = RuntimeError("db fail")
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = KG_tools.get_cluster_summaries("r1", "p1")
    assert result["status"] == "fail"


# ── Registered MCP tool wrappers ──────────────────────────────────────────────
def _register_and_get(fn_name):
    """Register all retrieval tools and return the named one."""
    from app.mcp.tools.retrieval import register
    mcp = MagicMock()
    registered = {}
    def _tool_decorator():
        def _inner(fn):
            registered[fn.__name__] = fn
            return fn
        return _inner
    mcp.tool = _tool_decorator
    register(mcp)
    return registered[fn_name]


def test_registered_get_node_details_calls_kg_tools():
    fn = _register_and_get("get_node_details")
    kg = MagicMock()
    kg.kg.query.return_value = [
        {"uri": "u1", "name": "n", "kind": "FUNCTION", "file_path": "f.py",
         "summary_purpose": "p", "summary_feature_domain": "d"}
    ]
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = fn(node_uris=["u1"])
    assert result["status"] == "pass"


def test_registered_get_node_code_details_calls_kg_tools():
    fn = _register_and_get("get_node_code_details")
    kg = MagicMock()
    kg.kg.query.return_value = [
        {"uri": "u1", "name": "n", "kind": "FUNCTION",
         "file_path": "f.py", "code_snippet": "pass"}
    ]
    with patch("app.mcp.tools.retrieval.get_settings", return_value=_mock_settings(kg)):
        result = fn(node_uris=["u1"])
    assert result["status"] == "pass"


def test_registered_evaluate_retrieval():
    fn = _register_and_get("evaluate_retrieval")
    result = fn(query="q", retrieved_uris=["u1"], relevant_uris=["u1"])
    assert result["precision"] == 1.0
