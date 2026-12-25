"""HR Recruitment MCP server (FastMCP): standardised access to HR data + policy RAG retriever."""
import hashlib, json, os, uuid, warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Optional

warnings.filterwarnings("ignore", category=DeprecationWarning)
from fastmcp import FastMCP
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from pydantic import Field

DATA_DIR = Path(os.getenv("HR_DATA_DIR", Path(__file__).resolve().parent / "data"))
DRAFTS_FILE = DATA_DIR / "approved_drafts.json"

mcp = FastMCP(
    name="hr-recruitment",
    instructions="HR data server: candidate profiles, job descriptions, semantic search over HR policies, and "
                 "storage of recruiter-approved email drafts. Only save drafts a human has approved.",
)

# ------------------------------------------------------------------ RAG: OpenAI embeddings + FAISS
EMBEDDINGS = None          # injection hook (the notebook passes its embeddings object; standalone → OpenAI)
_STORE = {"fingerprint": None, "vectorstore": None}

def _embeddings():
    global EMBEDDINGS
    if EMBEDDINGS is None:
        from langchain_openai import OpenAIEmbeddings
        EMBEDDINGS = OpenAIEmbeddings(model=os.getenv("EMBED_MODEL", "text-embedding-3-small"))
    return EMBEDDINGS

def _policy_documents() -> list[Document]:
    """Split every policy markdown file into one Document per '## ' section."""
    docs = []
    for path in sorted((DATA_DIR / "policies").glob("*.md")):
        title, section, buf = path.stem, "Overview", []
        def flush():
            text = "\n".join(buf).strip()
            if text:
                cit = f"{title} § {section}"
                docs.append(Document(page_content=f"{cit}\n{text}",
                                     metadata={"citation": cit, "source": path.name, "section": section, "text": text}))
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                flush(); section, buf = line[3:].strip(), []
            else:
                buf.append(line)
        flush()
    return docs

def get_vectorstore() -> FAISS:
    docs = _policy_documents()
    fp = hashlib.sha256("".join(d.page_content for d in docs).encode()).hexdigest()
    if _STORE["fingerprint"] != fp:          # (re)build when policies change
        _STORE["vectorstore"] = FAISS.from_documents(
            docs, _embeddings(), distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)  # OpenAI vectors are unit-length → cosine
        _STORE["fingerprint"] = fp
    return _STORE["vectorstore"]

def get_retriever(k: int = 3):
    """LangChain retriever over the FAISS store."""
    return get_vectorstore().as_retriever(search_kwargs={"k": k})

@mcp.tool
def search_hr_policies(
    query: Annotated[str, Field(description="One focused topic, e.g. 'scoring rubric thresholds'")],
    k: Annotated[int, Field(ge=1, le=8, description="Number of passages to return")] = 3,
) -> list[dict]:
    """Semantic search over the HR policy handbook (OpenAI embeddings + FAISS).
    Returns passages with citation labels and cosine similarity."""
    hits = get_vectorstore().similarity_search_with_score(query, k=k)
    return [{"citation": d.metadata["citation"], "text": d.metadata["text"], "similarity": round(float(s), 3)}
            for d, s in hits]

@mcp.tool
def policy_index_info() -> dict:
    """Describe the FAISS policy index (number of sections and source documents)."""
    vs = get_vectorstore()
    docs = list(vs.docstore._dict.values())
    return {"vector_store": "FAISS (cosine / inner product)", "sections": vs.index.ntotal,
            "sources": sorted({d.metadata["source"] for d in docs})}

# ------------------------------------------------------------------ HR records

def _load(name):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))

def _drafts():
    return json.loads(DRAFTS_FILE.read_text(encoding="utf-8")) if DRAFTS_FILE.exists() else []

@mcp.tool
def list_candidates() -> list[dict]:
    """List all candidates (ID, name, current role)."""
    return [{"candidate_id": c["candidate_id"], "name": c["name"], "current_role": c["current_role"]}
            for c in _load("candidates.json")]

@mcp.tool
def get_candidate_profile(candidate_id: Annotated[str, Field(description="e.g. C001")]) -> dict:
    """Retrieve a full candidate profile by ID."""
    for c in _load("candidates.json"):
        if c["candidate_id"].upper() == candidate_id.upper():
            return c
    raise ValueError(f"Candidate '{candidate_id}' not found")

@mcp.tool
def list_jobs() -> list[dict]:
    """List open roles (ID, title, department)."""
    return [{"job_id": j["job_id"], "title": j["title"], "department": j["department"]}
            for j in _load("jobs.json")]

@mcp.tool
def get_job_description(job_id: Annotated[str, Field(description="e.g. J100")]) -> dict:
    """Retrieve a job description with must-have and nice-to-have requirements."""
    for j in _load("jobs.json"):
        if j["job_id"].upper() == job_id.upper():
            return j
    raise ValueError(f"Job '{job_id}' not found")

@mcp.tool
def save_approved_email_draft(
    candidate_id: str, job_id: str, subject: str, body: str,
    approved_by: Annotated[str, Field(description="Recruiter who approved the draft")],
    email_type: str = "other",
    thread_id: Optional[str] = None,
) -> dict:
    """Store a recruiter-approved email draft for audit. Call only after human approval."""
    if not approved_by or not approved_by.strip():
        raise ValueError("approved_by is required: drafts must be approved by a human recruiter")
    record = {"draft_id": f"D-{uuid.uuid4().hex[:8]}", "candidate_id": candidate_id, "job_id": job_id,
              "email_type": email_type, "subject": subject, "body": body, "approved_by": approved_by,
              "thread_id": thread_id, "approved_at": datetime.now(timezone.utc).isoformat(), "status": "approved"}
    drafts = _drafts(); drafts.append(record)
    DRAFTS_FILE.write_text(json.dumps(drafts, indent=2), encoding="utf-8")
    return {"saved": True, "draft_id": record["draft_id"]}

@mcp.tool
def list_approved_email_drafts(candidate_id: Optional[str] = None) -> list[dict]:
    """List stored approved drafts, optionally for one candidate."""
    d = _drafts()
    return [x for x in d if x["candidate_id"].upper() == candidate_id.upper()] if candidate_id else d

@mcp.resource("hr://policies/{name}")
def get_policy(name: str) -> str:
    """Raw text of an HR policy document."""
    return (DATA_DIR / "policies" / f"{name}.md").read_text(encoding="utf-8")

if __name__ == "__main__":
    mcp.run(show_banner=False)
