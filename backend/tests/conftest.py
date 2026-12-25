"""Fakes for the LLM and embeddings, and a temporary data folder. No test uses the network or the real drafts file."""
import os
import shutil
import tempfile
import zlib
from pathlib import Path

# Set before the backend is imported: ignore the real .env, and never point at the real data folder.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["HR_DATA_DIR"] = tempfile.mkdtemp(prefix="hr_tests_")
os.environ["OPENAI_API_KEY"] = "test-key"
for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
    os.environ[name] = "false"

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from backend import config, hr_mcp_server
from backend.main import app

SAMPLE_DATA = Path(__file__).resolve().parent.parent / "data"

GOOD_EMAIL = {
    "invite": "Dear {name},\n\nWe would like to invite you to talk to us for 45 minutes. "
              "Reasonable adjustments are available on request.\n\nThe Talent Team",
    "phone_screen": "Dear {name},\n\nWe would like to arrange a 20 minute call. "
                    "Reasonable adjustments are available on request.\n\nThe Talent Team",
    "rejection": "Dear {name},\n\nThank you for applying. We will not be moving forward this time.\n\nThe Talent Team",
}


class FakeEmbeddings(Embeddings):
    """Repeatable unit vectors made from word counts."""
    def embed_query(self, text):
        vector = np.zeros(256)
        for word in text.lower().split():
            vector[zlib.crc32(word.encode()) % 256] += 1
        return (vector / (np.linalg.norm(vector) or 1)).tolist()

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FakeLLM:
    """Stands in for ChatOpenAI. `script[schema name]` queues replies (dicts, exceptions, or None); then defaults are used."""
    def __init__(self):
        self.calls, self.script, self.gate, self.score = [], {}, None, 5

    def bind_tools(self, tools):
        return _Call(self, "agent", None)

    def with_structured_output(self, schema, method):
        assert method == "function_calling"
        return _Call(self, schema.__name__, schema)

    def prompts(self, kind):
        return [text for k, text in self.calls if k == kind]

    def default(self, kind, text):
        if kind == "DocGrades":
            labels = [line[1:-1] for line in text.splitlines() if line.startswith("[") and line.endswith("]")]
            return {"grades": [{"citation": c, "relevant": True, "reason": "useful"} for c in labels]}
        if kind == "RewrittenQuery":
            return {"query": "screening rules", "reason": "simpler"}
        if kind == "Assessment":
            recommendation = "advance_to_interview" if self.score >= 4 else "phone_screen" if self.score == 3 else "do_not_advance"
            return {"score": self.score, "recommendation": recommendation, "matched_must_haves": ["Python"],
                    "missing_must_haves": [], "strengths": ["Built payment services"], "gaps": ["Kubernetes"], "flags": [],
                    "policy_citations": ["Candidate Screening Guidelines § Scoring rubric (1-5)"],
                    "rationale": "The profile shows the required skills."}
        if kind == "FairnessJudgement":
            return {"compliant": True, "issues": []}
        if kind == "InterviewQuestions":
            kinds = ["technical"] * 3 + ["behavioural"] * 2 + ["gap_probe"]
            return {"questions": [{"question": f"Question {i}?", "type": t, "assesses": "Python"} for i, t in enumerate(kinds, 1)]}
        if kind == "EmailDraft":
            email_type = text.split("EMAIL TYPE: ")[1].split("\n")[0]
            name = text.split("CANDIDATE FIRST NAME: ")[1].split("\n")[0]
            return {"email_type": email_type, "subject": "Your application", "body": GOOD_EMAIL[email_type].format(name=name)}
        raise AssertionError(kind)


class _Call:
    def __init__(self, owner, kind, schema):
        self.owner, self.kind, self.schema = owner, kind, schema

    async def ainvoke(self, messages):
        import asyncio
        owner = self.owner
        text = "\n".join(m[1] if isinstance(m, tuple) else str(m.content) for m in messages)
        owner.calls.append((self.kind, text))
        while owner.gate and not owner.gate.is_set():
            await asyncio.sleep(0.01)
        queue = owner.script.get(self.kind)
        if queue:
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if reply is None or isinstance(reply, AIMessage):
                return reply
            if self.schema:
                return self.schema(**{**owner.default(self.kind, text), **reply})
        if self.kind == "agent":
            if "Collected so far: nothing yet" not in text:
                return AIMessage("DONE")
            queries = ["Scoring rubric (1-5)", "Interview questions", "Communication tone"]
            return AIMessage("", tool_calls=[{"name": "retrieve_hr_policy", "args": {"query": q}, "id": f"call{i}"}
                                             for i, q in enumerate(queries)])
        return self.schema(**owner.default(self.kind, text))


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """Temporary copy of the sample data, fake embeddings, a fake key, and no way to look up outside hosts."""
    import socket
    real_lookup = socket.getaddrinfo

    def local_only(host, *args, **kwargs):
        assert host in (None, "localhost", "127.0.0.1", "::1"), f"test tried to reach {host}"
        return real_lookup(host, *args, **kwargs)

    data = tmp_path / "data"
    shutil.copytree(SAMPLE_DATA, data, ignore=shutil.ignore_patterns("approved_drafts.json"))
    monkeypatch.setattr(socket, "getaddrinfo", local_only)
    monkeypatch.setattr(hr_mcp_server, "DATA_DIR", data)
    monkeypatch.setattr(hr_mcp_server, "DRAFTS_FILE", data / "approved_drafts.json")
    monkeypatch.setattr(hr_mcp_server, "EMBEDDINGS", FakeEmbeddings())
    monkeypatch.setattr(hr_mcp_server, "_STORE", {"fingerprint": None, "vectorstore": None})
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("RESET_ON_RUN", raising=False)
    return data


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(config.llm, "client", fake)
    return fake


@pytest.fixture
def client(llm):
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
