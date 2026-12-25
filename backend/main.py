"""FastAPI app for the recruitment workflow. The contract is API.md."""
import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal, Optional

import openai
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field, StrictBool
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import call_mcp, key_configured, reset_drafts
from .workflow import build_recruitment_graph

logger = logging.getLogger("uvicorn.error")

# Steps that never call OpenAI: a crash in one of these is our fault, not an LLM failure.
LOCAL_STEPS = {"validate_request", "fetch_context", "input_guardrail", "human_review", "save_draft", "discard", "blocked"}


class ReviewRequest(BaseModel):
    candidate_id: str = Field(min_length=1, max_length=20)
    job_id: str = Field(min_length=1, max_length=20)


class EditedEmail(BaseModel):
    subject: Optional[str] = Field(None, max_length=300)
    body: Optional[str] = Field(None, max_length=10000)


class Decision(BaseModel):
    action: Literal["approve", "edit", "revise", "reject"]
    reviewer: Optional[str] = Field(None, max_length=100)
    override: Optional[StrictBool] = None
    target: Optional[Literal["assessment", "questions", "email"]] = None
    feedback: Optional[str] = Field(None, max_length=2000)
    edited_email: Optional[EditedEmail] = None


class Review(BaseModel):
    review_id: str
    candidate_id: str
    job_id: str
    status: str
    packet: Optional[dict] = None
    saved_draft_id: Optional[str] = None
    policy_citations_found: list[str] = []
    policy_search_steps: list[str] = []
    guardrail_log: list[dict] = []


@dataclass
class Record:
    """The last settled result of a review, and the lock that stops two decisions running at once."""
    review: Review
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


@asynccontextmanager
async def lifespan(app: FastAPI):
    reset_drafts()
    app.state.graph = build_recruitment_graph(MemorySaver())
    app.state.reviews = {}
    app.state.save_lock = asyncio.Lock()  # the drafts file is read, changed and rewritten, so save one at a time
    yield


app = FastAPI(title="HR Recruitment Assistant API", lifespan=lifespan)


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.exception_handler(ApiError)
async def on_api_error(_: Request, exc: ApiError):
    return error_response(exc.status, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def on_invalid_request(_: Request, exc: RequestValidationError):
    problems = []
    for e in exc.errors():
        where = ".".join(str(p) for p in e["loc"] if p != "body")
        problems.append(f"{where}: {e['msg']}" if where else e["msg"])
    return error_response(422, "invalid_request", "Please correct the request. " + "; ".join(problems))


@app.exception_handler(StarletteHTTPException)
async def on_http_error(_: Request, exc: StarletteHTTPException):
    code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
    return error_response(exc.status_code, code, f"{exc.detail}. Check the address and method against API.md.")


@app.exception_handler(Exception)
async def on_unexpected_error(_: Request, exc: Exception):
    return error_response(500, "internal_error", "Something went wrong in the backend. Check its log and try again.")


def require_key() -> None:
    if not key_configured():
        raise ApiError(503, "openai_key_missing",
                       "OPENAI_API_KEY is not set. Add it to the .env file in the project root and restart the backend.")


def llm_failure_reason(exc: Exception) -> str:
    # The exception text is never returned or logged: OpenAI's messages can quote part of the key.
    if isinstance(exc, openai.AuthenticationError):
        return "OpenAI rejected the API key. Check OPENAI_API_KEY."
    if isinstance(exc, openai.RateLimitError):
        return "OpenAI refused the call because of a rate limit or no remaining credit."
    if isinstance(exc, openai.APIConnectionError):  # includes timeouts
        return "OpenAI could not be reached or did not answer in time."
    return "OpenAI failed or returned an unusable answer."


async def run(record: Record, graph_input) -> Review:
    """Run the workflow until it pauses for the recruiter or ends, then store and return the result."""
    graph, review = app.state.graph, record.review
    config = {"configurable": {"thread_id": review.review_id}}
    error = None
    try:
        await graph.ainvoke(graph_input, config)
    except Exception as exc:
        error = exc
    snap = await graph.aget_state(config)
    values = snap.values
    if error:
        status = "failed"
    else:
        status = "awaiting_review" if snap.interrupts else values["status"]
    record.review = Review(
        review_id=review.review_id, candidate_id=review.candidate_id, job_id=review.job_id, status=status,
        packet=snap.interrupts[0].value if status == "awaiting_review" else None,
        saved_draft_id=values.get("saved_draft_id"),
        policy_citations_found=[p["citation"] for p in values.get("policy_context", [])],
        policy_search_steps=values.get("rag_trace", []),
        guardrail_log=values.get("guardrail_log", []),
    )
    if error:
        step = snap.next[0] if snap.next else "unknown"
        logger.error("Review %s failed at step %s: %s", review.review_id, step, type(error).__name__)
        ending = f"Review {review.review_id} has failed; start a new one."
        if step in LOCAL_STEPS:
            raise ApiError(500, "internal_error", f"The backend failed at step '{step}'. {ending}") from None
        raise ApiError(502, "llm_error", f"{llm_failure_reason(error)} {ending}") from None
    return record.review


def find(review_id: str) -> Record:
    record = app.state.reviews.get(review_id)
    if record is None:
        raise ApiError(404, "review_not_found",
                       "No review has this ID. Reviews are lost when the backend restarts; start a new one.")
    return record


@app.get("/health")
async def health():
    return {"status": "ok", "openai_key_configured": key_configured()}


@app.get("/candidates")
async def candidates() -> list[dict]:
    return await call_mcp("list_candidates")


@app.get("/jobs")
async def jobs() -> list[dict]:
    return await call_mcp("list_jobs")


@app.post("/reviews", status_code=201)
async def start_review(body: ReviewRequest) -> Review:
    require_key()
    review_id = f"{body.candidate_id}-{body.job_id}-{uuid.uuid4().hex[:6]}"
    record = Record(Review(review_id=review_id, **body.model_dump(), status="failed"))
    async with record.lock:
        try:
            return await run(record, body.model_dump())
        finally:
            app.state.reviews[review_id] = record


@app.get("/reviews/{review_id}")
async def get_review(review_id: str) -> Review:
    return find(review_id).review


@app.post("/reviews/{review_id}/decisions")
async def decide(review_id: str, body: Decision) -> Review:
    require_key()
    record = find(review_id)
    if record.lock.locked():
        raise ApiError(409, "review_busy", "This review is still working on the last decision. Wait for it to finish.")
    async with record.lock:
        if record.review.status != "awaiting_review":
            raise ApiError(409, "review_finished",
                           f"This review is no longer open (status: {record.review.status}). Start a new one.")
        resume = Command(resume=body.model_dump(exclude_unset=True, exclude_none=True))
        if body.action == "approve":
            async with app.state.save_lock:
                return await run(record, resume)
        return await run(record, resume)


@app.get("/drafts")
async def drafts(candidate_id: Optional[str] = None) -> list[dict]:
    return await call_mcp("list_approved_email_drafts", {"candidate_id": candidate_id})
