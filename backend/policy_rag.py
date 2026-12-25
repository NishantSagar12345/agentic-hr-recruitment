"""Graph A: the agentic policy search, ported verbatim from the notebook (Parts 3 and 4)."""
import json
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from .config import MAX_QUERY_REWRITES, MAX_RAG_STEPS, call_mcp, llm, structured


@tool
async def retrieve_hr_policy(query: str) -> str:
    """Semantic search over the organisation's HR policy handbook (via the HR MCP server).
    Use ONE focused topic per query (e.g. 'scoring rubric thresholds', 'right to work sponsorship').
    Returns a JSON list of passages with citation labels."""
    return json.dumps(await call_mcp("search_hr_policies", {"query": query, "k": 3}))

def merge_docs(existing: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Reducer: union of documents keyed by citation."""
    out = {d["citation"]: d for d in (existing or [])}
    for d in new or []:
        out.setdefault(d["citation"], d)
    return list(out.values())

class PolicyRAGState(TypedDict, total=False):
    information_need: str
    messages: Annotated[list, add_messages]
    documents: Annotated[list[dict], merge_docs]
    trace: Annotated[list[str], operator.add]
    steps: int
    rewrites: int
    last_relevant: int

class DocGrade(BaseModel):
    citation: str
    relevant: bool = Field(description="True only if the passage helps with the information need")
    reason: str

class DocGrades(BaseModel):
    grades: list[DocGrade]

class RewrittenQuery(BaseModel):
    query: str = Field(description="A better search query for the policy handbook")
    reason: str

RAG_AGENT_PROMPT = """You are a policy-research agent working for an HR team.
Gather every HR policy passage needed for this task:
{need}

Rules:
- Call `retrieve_hr_policy` with short, focused queries (one topic each). You may make several calls at once.
- Only search for topics that are NOT already covered by the collected passages.
- When the collected passages cover every part of the task, reply with exactly: DONE (no tool calls).

Collected so far: {collected}"""

async def rag_agent(state: PolicyRAGState) -> dict:
    collected = "; ".join(d["citation"] for d in state.get("documents", [])) or "nothing yet"
    system = SystemMessage(RAG_AGENT_PROMPT.format(need=state["information_need"], collected=collected))
    response = await llm.bind_tools([retrieve_hr_policy]).ainvoke([system] + state["messages"])
    queries = [tc["args"].get("query") for tc in response.tool_calls]
    note = f"agent → search {queries}" if queries else "agent → DONE"
    return {"messages": [response], "steps": state.get("steps", 0) + 1, "trace": [note]}

def route_agent(state: PolicyRAGState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None) and state.get("steps", 0) <= MAX_RAG_STEPS:
        return "retrieve"
    return "finalize"

async def grade_documents(state: PolicyRAGState) -> dict:
    tool_msgs = []
    for m in reversed(state["messages"]):
        if isinstance(m, ToolMessage): tool_msgs.append(m)
        else: break
    have = {d["citation"] for d in state.get("documents", [])}
    candidates = merge_docs([], [d for m in tool_msgs for d in json.loads(m.content)])
    candidates = [d for d in candidates if d["citation"] not in have]
    if not candidates:
        return {"last_relevant": 0, "trace": ["grade → no new passages"]}

    passages = "\n\n".join(f"[{d['citation']}]\n{d['text']}" for d in candidates)
    grades: DocGrades = await structured(DocGrades).ainvoke([
        ("system", "You grade retrieved HR policy passages for relevance. Be strict: passages about unrelated "
                   "HR topics (expenses, leave, etc.) are NOT relevant to candidate screening."),
        ("human", f"INFORMATION NEED:\n{state['information_need']}\n\nPASSAGES:\n{passages}\n\n"
                  "Grade every passage by its citation label."),
    ])
    keep = {g.citation for g in grades.grades if g.relevant}
    relevant = [d for d in candidates if d["citation"] in keep]
    dropped = [d["citation"] for d in candidates if d["citation"] not in keep]
    return {"documents": relevant, "last_relevant": len(relevant),
            "trace": [f"grade → kept {len(relevant)}, dropped {dropped}"]}

def route_grade(state: PolicyRAGState) -> str:
    if state.get("last_relevant", 0) == 0 and state.get("rewrites", 0) < MAX_QUERY_REWRITES:
        return "rewrite"
    return "agent"

async def rewrite_query(state: PolicyRAGState) -> dict:
    last_ai = next(m for m in reversed(state["messages"]) if isinstance(m, AIMessage))
    tried = [tc["args"].get("query") for tc in last_ai.tool_calls]
    rq: RewrittenQuery = await structured(RewrittenQuery).ainvoke([
        ("system", "Rewrite search queries for an HR policy handbook so they retrieve passages relevant to the need."),
        ("human", f"NEED:\n{state['information_need']}\n\nQUERIES THAT FOUND NOTHING RELEVANT: {tried}"),
    ])
    hint = HumanMessage(f"Those searches {tried} returned nothing relevant. Try instead: '{rq.query}' ({rq.reason}).")
    return {"messages": [hint], "rewrites": state.get("rewrites", 0) + 1, "trace": [f"rewrite → '{rq.query}'"]}

async def finalize_rag(state: PolicyRAGState) -> dict:
    if state.get("documents"):
        return {"trace": [f"finalize → {len(state['documents'])} grounded passages"]}
    fallback = await call_mcp("search_hr_policies", {"query": state["information_need"], "k": 4})
    return {"documents": fallback, "trace": ["finalize → fallback to direct retrieval"]}

def build_policy_rag():
    g = StateGraph(PolicyRAGState)
    g.add_node("agent", rag_agent)
    g.add_node("retrieve", ToolNode([retrieve_hr_policy]))
    g.add_node("grade", grade_documents)
    g.add_node("rewrite", rewrite_query)
    g.add_node("finalize", finalize_rag)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_agent, {"retrieve": "retrieve", "finalize": "finalize"})
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_grade, {"rewrite": "rewrite", "agent": "agent"})
    g.add_edge("rewrite", "agent")
    g.add_edge("finalize", END)
    return g.compile()

policy_rag = build_policy_rag()

async def run_policy_rag(need: str) -> dict:
    return await policy_rag.ainvoke({"information_need": need, "messages": [HumanMessage("Begin your research.")],
                                     "documents": [], "trace": [], "steps": 0, "rewrites": 0, "last_relevant": 0})
