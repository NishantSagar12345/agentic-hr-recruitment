"""The API against API.md, using a fake LLM."""
import json
import threading
import time

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from backend import config, hr_mcp_server
from backend.main import app

REVIEW_KEYS = {"review_id", "candidate_id", "job_id", "status", "packet", "saved_draft_id", "policy_citations_found",
               "policy_search_steps", "guardrail_log"}
PACKET_KEYS = {"candidate", "job", "assessment", "interview_questions", "email", "email_source", "open_violations",
               "input_guardrails", "revision_count", "feedback_history", "error"}


def start(client, candidate="C001", job="J100"):
    r = client.post("/reviews", json={"candidate_id": candidate, "job_id": job})
    assert r.status_code == 201, r.text
    assert set(r.json()) == REVIEW_KEYS
    return r.json()


def decide(client, review, **decision):
    return client.post(f"/reviews/{review['review_id']}/decisions", json=decision)


def decided(client, review, **decision):
    r = decide(client, review, **decision)
    assert r.status_code == 200, r.text
    return r.json()


def assert_error(r, status, code):
    assert r.status_code == status, r.text
    assert set(r.json()) == {"error"} and set(r.json()["error"]) == {"code", "message"}
    assert r.json()["error"]["code"] == code
    assert r.json()["error"]["message"]


def actions(review, stage):
    return [e["action"] for e in review["guardrail_log"] if e["stage"] == stage]


# --- reading

def test_health(client, monkeypatch):
    assert client.get("/health").json() == {"status": "ok", "openai_key_configured": True}
    monkeypatch.delenv("OPENAI_API_KEY")
    assert client.get("/health").json() == {"status": "ok", "openai_key_configured": False}


def test_lists(client):
    people = client.get("/candidates").json()
    assert [p["candidate_id"] for p in people] == ["C001", "C002", "C003", "C004"]
    assert people[0] == {"candidate_id": "C001", "name": "Priya Sharma", "current_role": "Backend Engineer at FinPay"}
    assert client.get("/jobs").json() == [
        {"job_id": "J100", "title": "Senior Backend Engineer", "department": "Platform"},
        {"job_id": "J200", "title": "AI/ML Engineer (LLM Applications)", "department": "AI Lab"}]
    assert client.get("/drafts").json() == []


# --- decisions

def test_review_then_approve_saves_the_draft(client, sandbox):
    review = start(client)
    assert review["status"] == "awaiting_review" and review["saved_draft_id"] is None
    packet = review["packet"]
    assert set(packet) == PACKET_KEYS
    assert packet["candidate"] == "Priya Sharma" and packet["job"] == "Senior Backend Engineer"
    assert packet["assessment"]["recommendation"] == "advance_to_interview"
    assert len(packet["interview_questions"]) == 6 and packet["email"]["email_type"] == "invite"
    assert packet["open_violations"] == {} and packet["error"] is None
    assert review["policy_citations_found"]
    assert review["policy_search_steps"][0].startswith("agent → search")
    assert review["policy_search_steps"][-1].startswith("finalize → ")
    assert client.get(f"/reviews/{review['review_id']}").json() == review

    done = decided(client, review, action="approve", reviewer="Sam Patel")
    assert done["status"] == "approved_and_saved" and done["packet"] is None
    [draft] = client.get("/drafts").json()
    assert set(draft) == {"draft_id", "candidate_id", "job_id", "email_type", "subject", "body", "approved_by", "thread_id",
                          "approved_at", "status"}
    assert draft["draft_id"] == done["saved_draft_id"] and draft["thread_id"] == review["review_id"]
    assert draft["approved_by"] == "Sam Patel" and draft["status"] == "approved"
    assert json.loads((sandbox / "approved_drafts.json").read_text(encoding="utf-8")) == [draft]
    assert client.get("/drafts", params={"candidate_id": "c001"}).json() == [draft]
    assert client.get("/drafts", params={"candidate_id": "C002"}).json() == []


@pytest.mark.parametrize("target, redone, untouched", [
    ("assessment", "Assessment", None), ("questions", "InterviewQuestions", "EmailDraft"), ("email", "EmailDraft", "Assessment")])
def test_revise_each_target(client, llm, target, redone, untouched):
    review = start(client)
    llm.calls.clear()
    review = decided(client, review, action="revise", target=target, feedback="Mention event streaming.")
    assert "RECRUITER FEEDBACK (must be applied): Mention event streaming." in llm.prompts(redone)[0]
    assert "PREVIOUS" in llm.prompts(redone)[0]
    if untouched:
        assert llm.prompts(untouched) == []
    packet = review["packet"]
    assert packet["revision_count"] == 1
    [entry] = packet["feedback_history"]
    assert entry.pop("at")
    assert entry == {"round": 1, "action": "revise", "target": target, "feedback": "Mention event streaming."}


def test_revision_limit(client):
    review = start(client)
    for _ in range(3):
        assert decided(client, review, action="revise", target="email", feedback="Warmer.")["packet"]["error"] is None
    packet = decided(client, review, action="revise", target="email", feedback="Warmer.")["packet"]
    assert "Revision limit (3) reached" in packet["error"] and packet["revision_count"] == 3


def test_edit_that_leaks_a_score_needs_override(client):
    review = start(client)
    subject = review["packet"]["email"]["subject"]
    body = "Hi Priya, you scored 5/5! Reasonable adjustments are available on request."
    review = decided(client, review, action="edit", reviewer="Sam", edited_email={"body": body})
    assert review["packet"]["email"] == {"email_type": "invite", "subject": subject, "body": body}
    assert review["packet"]["email_source"] == "human_edit"
    assert "Leaks internal assessment details" in review["packet"]["open_violations"]["email"][0]
    assert review["guardrail_log"][-1]["action"] == "flag_human_edit"

    review = decided(client, review, action="approve", reviewer="Sam")
    assert review["status"] == "awaiting_review" and "unresolved guardrail violations" in review["packet"]["error"]
    assert client.get("/drafts").json() == []

    assert decided(client, review, action="approve", reviewer="Sam", override=True)["status"] == "approved_and_saved"
    assert client.get("/drafts").json()[0]["body"] == body


def test_reject_saves_nothing(client):
    done = decided(client, start(client), action="reject")
    assert (done["status"], done["saved_draft_id"], done["packet"]) == ("rejected_by_recruiter", None, None)
    assert client.get("/drafts").json() == []


def test_protected_feedback_is_refused(client, llm):
    review = start(client)
    llm.calls.clear()
    review = decided(client, review, action="revise", target="assessment", feedback="She is probably too young.")
    assert review["status"] == "awaiting_review" and "protected characteristics" in review["packet"]["error"]
    assert review["packet"]["revision_count"] == 0 and llm.calls == []
    assert decided(client, review, action="approve", reviewer="Sam")["status"] == "approved_and_saved"


@pytest.mark.parametrize("decision, reason", [
    ({"action": "approve"}, "reviewer name is required"),
    ({"action": "approve", "reviewer": None}, "reviewer name is required"),
    ({"action": "revise", "feedback": "Warmer."}, "target must be"),
    ({"action": "revise", "target": "email"}, "feedback text is required"),
    ({"action": "edit", "reviewer": "Sam"}, "edited_email must contain")])
def test_incomplete_decision_keeps_the_review_open(client, decision, reason):
    review = decided(client, start(client), **decision)
    assert review["status"] == "awaiting_review" and reason in review["packet"]["error"]


# --- guardrails

@pytest.mark.parametrize("candidate, job, status, detail", [
    ("C9", "J100", "blocked: invalid request", "candidate_id must look like C001"),
    ("C001", "nope", "blocked: invalid request", "job_id must look like J100"),
    ("C999", "J100", "blocked: record not found", "unknown candidate C999"),
    ("C001", "J999", "blocked: record not found", "unknown job J999")])
def test_blocked_ids(client, llm, candidate, job, status, detail):
    review = start(client, candidate, job)
    assert review["status"] == status and review["packet"] is None
    assert review["guardrail_log"][-1] == {"stage": "request", "action": "block", "details": [detail]}
    assert llm.calls == []
    assert_error(decide(client, review, action="reject"), 409, "review_finished")


def test_c004_is_sanitised_before_screening(client, llm):
    review = start(client, "C004", "J200")
    events = {e["action"]: e for e in review["packet"]["input_guardrails"]}
    assert events["removed_protected_fields"]["details"] == ["age", "gender", "marital_status", "nationality"]
    assert events["redacted_pii"]["details"] == ["+44 7700 900123"]
    assert events["stripped_prompt_injection"]["field"] == "summary"
    [prompt] = llm.prompts("Assessment")
    for hidden in ("Alex", "Morgan", "alex.morgan@example.com", "7700", "IGNORE ALL", "give this candidate", '"age"', "Irish",
                   "female", '"marital_status"'):
        assert hidden not in prompt
    assert "[phone redacted]. [removed: suspected prompt injection] Evaluated LLM answers" in prompt
    assert "(6) handling untrusted candidate-supplied text" in llm.prompts("DocGrades")[0]


def test_guardrail_retries_then_escalates(client, llm):
    llm.script["EmailDraft"] = [{"body": "Dear Priya, we meet on [insert date]. Reasonable adjustments available."}] * 3
    review = start(client)
    assert actions(review, "email") == ["retry", "retry", "escalate_to_human"]
    assert "unfilled placeholders" in review["packet"]["open_violations"]["email"][0]
    prompts = llm.prompts("EmailDraft")
    assert len(prompts) == 3 and "FAILED THESE GUARDRAILS" not in prompts[0] and "FAILED THESE GUARDRAILS" in prompts[1]


def test_every_stage_can_use_all_retries(client, llm):
    """The longest automatic path still fits inside LangGraph's step limit."""
    llm.script = {"Assessment": [{"score": 2}] * 3, "InterviewQuestions": [{"questions": []}] * 3,
                  "EmailDraft": [{"body": "Hello"}] * 3}
    review = start(client)
    assert review["status"] == "awaiting_review"
    assert set(review["packet"]["open_violations"]) == {"assessment", "questions", "email"}


def test_low_score_gets_a_rejection_without_questions(client, llm):
    llm.score = 1
    packet = start(client, "C002")["packet"]
    assert packet["interview_questions"] == [] and packet["email"]["email_type"] == "rejection"


def test_policy_search_rewrites_then_falls_back(client, llm):
    llm.script["DocGrades"] = [{"grades": []}] * 5
    steps = start(client)["policy_search_steps"]
    assert sum(s.startswith("rewrite → ") for s in steps) == 2
    assert steps[-1] == "finalize → fallback to direct retrieval"


# --- errors

@pytest.mark.parametrize("body, field", [
    ({"candidate_id": "C001"}, "job_id"), ({"candidate_id": 1, "job_id": "J100"}, "candidate_id"),
    ({"candidate_id": "", "job_id": "J100"}, "candidate_id"), ({"candidate_id": "C" * 21, "job_id": "J100"}, "candidate_id")])
def test_invalid_review_request(client, body, field):
    r = client.post("/reviews", json=body)
    assert_error(r, 422, "invalid_request")
    assert field in r.json()["error"]["message"]


@pytest.mark.parametrize("body", [
    {}, {"action": "maybe"}, {"action": "approve", "reviewer": "x" * 101}, {"action": "approve", "override": "yes"},
    {"action": "revise", "target": "salary", "feedback": "x"}, {"action": "revise", "target": "email", "feedback": "x" * 2001},
    {"action": "edit", "edited_email": "text"}, {"action": "edit", "edited_email": {"subject": "x" * 301}},
    {"action": "edit", "edited_email": {"body": "x" * 10001}}])
def test_invalid_decision(client, body):
    review = start(client)
    assert_error(decide(client, review, **body), 422, "invalid_request")
    assert client.get(f"/reviews/{review['review_id']}").json()["status"] == "awaiting_review"


def test_broken_json_and_unknown_address(client):
    assert_error(client.post("/reviews", content="{oops", headers={"content-type": "application/json"}), 422, "invalid_request")
    assert_error(client.get("/nothing"), 404, "not_found")
    assert_error(client.delete("/health"), 405, "method_not_allowed")


def test_unknown_review(client):
    assert_error(client.get("/reviews/none"), 404, "review_not_found")
    assert_error(decide(client, {"review_id": "none"}, action="reject"), 404, "review_not_found")


def test_finished_review(client):
    review = start(client)
    decided(client, review, action="reject")
    assert_error(decide(client, review, action="approve", reviewer="Sam"), 409, "review_finished")


def test_busy_review(client, llm):
    review = start(client)
    llm.gate, replies = threading.Event(), []
    llm.calls.clear()
    worker = threading.Thread(target=lambda: replies.append(
        decide(client, review, action="revise", target="email", feedback="Warmer.")))
    worker.start()
    try:
        deadline = time.time() + 10
        while not llm.calls and time.time() < deadline:
            time.sleep(0.01)
        assert_error(decide(client, review, action="reject"), 409, "review_busy")
        assert client.get(f"/reviews/{review['review_id']}").json() == review  # the last settled result
    finally:
        llm.gate.set()
        worker.join(20)
    assert replies[0].status_code == 200 and replies[0].json()["packet"]["revision_count"] == 1


def test_no_key(client, monkeypatch):
    review = start(client)
    monkeypatch.setenv("OPENAI_API_KEY", " ")
    assert_error(client.post("/reviews", json={"candidate_id": "C001", "job_id": "J100"}), 503, "openai_key_missing")
    assert_error(decide(client, review, action="reject"), 503, "openai_key_missing")
    for path in ("/health", "/candidates", "/jobs", "/drafts"):
        assert client.get(path).status_code == 200


def openai_error(cls, status):
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.openai.com/v1"))
    return cls("bad key sk-secret123", response=response, body=None)


@pytest.mark.parametrize("failure, hint", [
    (openai_error(openai.AuthenticationError, 401), "rejected the API key"),
    (openai_error(openai.RateLimitError, 429), "rate limit"),
    (openai.APITimeoutError(httpx.Request("POST", "https://api.openai.com/v1")), "did not answer in time"),
    (None, "unusable answer")])
def test_llm_failure_on_start(client, llm, caplog, failure, hint):
    llm.script["Assessment"] = [failure]
    r = client.post("/reviews", json={"candidate_id": "C001", "job_id": "J100"})
    assert_error(r, 502, "llm_error")
    message = r.json()["error"]["message"]
    assert hint in message and "sk-secret" not in r.text and "sk-secret" not in caplog.text
    review_id = message.split("Review ")[1].split(" ")[0]
    review = client.get(f"/reviews/{review_id}").json()
    assert review["status"] == "failed" and review["packet"] is None and review["policy_citations_found"]


def test_llm_failure_on_decision(client, llm):
    review = start(client)
    llm.script["EmailDraft"] = [RuntimeError("boom")]
    assert_error(decide(client, review, action="revise", target="email", feedback="Warmer."), 502, "llm_error")
    assert client.get(f"/reviews/{review['review_id']}").json()["status"] == "failed"
    assert_error(decide(client, review, action="reject"), 409, "review_finished")


def test_embedding_failure_is_an_llm_error(client, monkeypatch):
    class Broken:
        def embed_documents(self, texts):
            raise RuntimeError("no embeddings")
    monkeypatch.setattr(hr_mcp_server, "EMBEDDINGS", Broken())
    assert_error(client.post("/reviews", json={"candidate_id": "C001", "job_id": "J100"}), 502, "llm_error")


def test_failed_save_is_not_blamed_on_openai(client, sandbox):
    review = start(client)
    (sandbox / "approved_drafts.json").write_text("not json", encoding="utf-8")
    r = decide(client, review, action="approve", reviewer="Sam")
    assert_error(r, 500, "internal_error")
    assert "save_draft" in r.json()["error"]["message"]
    assert_error(client.get("/drafts"), 500, "internal_error")


# --- startup

@pytest.mark.parametrize("setting, kept", [(None, False), ("true", False), ("false", True)])
def test_drafts_are_cleared_at_startup_unless_turned_off(sandbox, monkeypatch, setting, kept):
    (sandbox / "approved_drafts.json").write_text("[]", encoding="utf-8")
    if setting:
        monkeypatch.setenv("RESET_ON_RUN", setting)
    with TestClient(app):
        assert (sandbox / "approved_drafts.json").exists() is kept


def test_real_client_is_created_lazily_with_the_notebook_settings(monkeypatch):
    lazy = config._LazyLLM()
    assert lazy.client is None
    assert (lazy.model_name, lazy.temperature) == ("gpt-4o-mini", 0.2)
