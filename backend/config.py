"""Settings, the lazy OpenAI client and the in-memory MCP call, ported from the notebook's config cell."""
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=DeprecationWarning)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # before hr_mcp_server, which reads HR_DATA_DIR on import

from fastmcp import Client
from langchain_openai import ChatOpenAI

from . import hr_mcp_server

CHAT_MODEL  = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
os.environ["EMBED_MODEL"] = EMBED_MODEL     # used by the MCP server's FAISS index

MAX_RAG_STEPS         = 4   # agent ↔ retrieval iterations
MAX_QUERY_REWRITES    = 2   # rewrites when graded results are irrelevant
MAX_GUARDRAIL_RETRIES = 2   # LLM regenerations per stage when a guardrail fails
MAX_HUMAN_REVISIONS   = 3   # recruiter "revise" rounds per thread
USE_LLM_JUDGE         = True  # extra LLM-as-judge fairness check on assessments


def key_configured() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def reset_drafts() -> None:
    """The notebook's RESET_ON_RUN: clear the approved-draft store, unless RESET_ON_RUN is set to false."""
    if os.getenv("RESET_ON_RUN", "true").strip().lower() not in {"false", "0", "no", "off"}:
        hr_mcp_server.DRAFTS_FILE.unlink(missing_ok=True)


class _LazyLLM:
    """The notebook's `llm`, created on first use so the app can start without an API key."""
    client = None

    def __getattr__(self, name):
        if self.client is None:
            self.client = ChatOpenAI(model=CHAT_MODEL, temperature=0.2)
        return getattr(self.client, name)


llm = _LazyLLM()


def structured(schema):
    """LLM bound to a Pydantic schema (function calling = widest schema support)."""
    return llm.with_structured_output(schema, method="function_calling")

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

async def call_mcp(tool_name: str, args: dict | None = None):
    """Call a tool on the FastMCP server via the MCP protocol (in-memory transport)."""
    async with Client(hr_mcp_server.mcp) as client:
        result = await client.call_tool(tool_name, args or {})
        return result.data
