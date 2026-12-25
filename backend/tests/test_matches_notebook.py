"""Compares the ported code and sample data with the notebook's source, so any drift is caught."""
import ast
import json
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parent.parent
NOTEBOOK = BACKEND.parent / "notebook" / "HR_Recruitment_Beginner_Friendly.ipynb"
pytestmark = pytest.mark.skipif(not NOTEBOOK.exists(), reason="the notebook is not here")

# Notebook definitions that the API replaces, or that are deliberately adapted. Everything else must match exactly.
REPLACED = {
    "WORK_DIR", "DATA_DIR",                                # the data folder is now backend/data
    "INTERACTIVE", "interactive_session",                  # input() is replaced by the decisions endpoint
    "RESET_ON_RUN",                                        # now an environment variable
    "llm", "embeddings",                                   # created on first use
    "show_graph", "_summ", "show_review", "drive", "start", "recruiter",  # printing is replaced by API responses
    "candidates", "jobs", "policies",                      # now files, compared below
    "checkpointer", "graph",                               # created when the app starts
    "raw_c004", "demo", "T1", "T2", "T4", "_", "cfg1", "final", "p2", "snap", "name", "counts",  # demo cells
}


def cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def definitions(source):
    """Name to normalised code for every top-level function, class and simple assignment. Ignores encoding=."""
    found = {}
    for node in ast.parse(source).body:
        for call in ast.walk(node):
            if isinstance(call, ast.Call):
                call.keywords = [k for k in call.keywords if k.arg != "encoding"]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            found[node.targets[0].id] = ast.dump(node)
    return found


def module(name):
    return (BACKEND / name).read_text(encoding="utf-8")


def test_workflow_code_matches():
    original = {}
    for cell in cells():
        if not cell.startswith(("!", "%%")):
            original.update(definitions(cell))
    ported = {}
    for name in ("config.py", "guardrails.py", "policy_rag.py", "workflow.py"):
        ported.update(definitions(module(name)))
    expected = set(original) - REPLACED
    assert len(expected) > 60
    assert expected - set(ported) == set()
    assert [n for n in sorted(expected) if original[n] != ported[n]] == []


def test_mcp_server_matches():
    [cell] = [c for c in cells() if c.startswith("%%writefile hr_mcp_server.py")]
    original, ported = definitions(cell.split("\n", 1)[1]), definitions(module("hr_mcp_server.py"))
    assert set(original) == set(ported)
    assert [n for n in original if original[n] != ported[n]] == ["DATA_DIR"]


def test_sample_data_matches():
    [cell] = [c for c in cells() if c.startswith("candidates = [")]
    original = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(cell).body if isinstance(n, ast.Assign)}
    assert json.loads(module("data/candidates.json")) == original["candidates"]
    assert json.loads(module("data/jobs.json")) == original["jobs"]
    files = {p.name: p.read_text(encoding="utf-8") for p in (BACKEND / "data" / "policies").glob("*.md")}
    assert files == original["policies"]
