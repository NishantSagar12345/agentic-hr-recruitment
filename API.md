# API contract

FastAPI backend at `http://localhost:8000`. The Streamlit frontend calls it over HTTP. All bodies are JSON (UTF-8).
The app keeps the notebook's workflow unchanged. It never sends email; it only stores drafts a recruiter approved.

## Endpoints

| Method and path | Purpose | Success |
|---|---|---|
| `GET /health` | Is the API up, and is a key configured? | 200 `{"status": "ok", "openai_key_configured": true}` |
| `GET /candidates` | List candidates | 200 list of `{"candidate_id", "name", "current_role"}` (strings) |
| `GET /jobs` | List jobs | 200 list of `{"job_id", "title", "department"}` (strings) |
| `POST /reviews` | Start a review and run it until it pauses or stops | 201 `Review` |
| `GET /reviews/{review_id}` | Read a review again | 200 `Review` |
| `POST /reviews/{review_id}/decisions` | Submit a recruiter decision and run until the next pause or the end | 200 `Review` |
| `GET /drafts` | List approved drafts; optional query `candidate_id` | 200 list of `Draft` |

The two POST endpoints call the LLM several times and may take up to 3 minutes. Clients must use a timeout of at least 180 seconds
and show progress. The first three endpoints need no OpenAI key; neither does `GET /drafts`.

## POST /reviews

| Field | Type | Range | Meaning |
|---|---|---|---|
| `candidate_id` | string, required | 1-20 characters; valid IDs look like `C001` | Who to review |
| `job_id` | string, required | 1-20 characters; valid IDs look like `J100` | Which job |

A badly formed or unknown ID is not an HTTP error: as in the notebook, the workflow returns a `Review` with a `blocked: ...` status.

## POST /reviews/{review_id}/decisions

| Field | Type | Range | Meaning |
|---|---|---|---|
| `action` | string, required | `approve`, `edit`, `revise`, `reject` | What to do |
| `reviewer` | string, optional | up to 100 characters | Recruiter's name; the workflow needs it for `approve` and `edit` |
| `override` | boolean, optional | default `false` | With `approve`: accept unresolved email problems |
| `target` | string, optional | `assessment`, `questions`, `email` | With `revise`: what to redo |
| `feedback` | string, optional | up to 2000 characters | With `revise`: what to change |
| `edited_email` | object, optional | `subject` up to 300, `body` up to 10000 characters, each optional | With `edit`: only the fields sent are replaced |

Omitted or `null` optional fields are not passed to the workflow. If the workflow's own rules refuse a decision (no reviewer, no feedback,
feedback about protected characteristics, revision limit, unresolved email problems), the reply is still 200 with status
`awaiting_review` and the reason in `packet.error`. The review stays open for another decision.

After an `edit`, the email is checked again and the review returns to `awaiting_review`; it still needs approval. While a decision is
running, `GET /reviews/{review_id}` returns the last settled result.

## Review

| Field | Type | Meaning |
|---|---|---|
| `review_id` | string | Identifies this review |
| `candidate_id`, `job_id` | string | As submitted |
| `status` | string | `awaiting_review`, `approved_and_saved`, `rejected_by_recruiter`, `failed`, or text starting `blocked: ` |
| `packet` | `Packet` or null | What the recruiter reviews; null unless `awaiting_review` |
| `saved_draft_id` | string or null | Set when approved |
| `policy_citations_found` | list of strings | Policy sections the search kept |
| `policy_search_steps` | list of strings | What the policy search did, in order |
| `guardrail_log` | list of `{"stage": string, "action": string, "details": list of strings}` | Every safety check, in order. May also have `field` (string) |

`Packet`:

| Field | Type | Meaning |
|---|---|---|
| `candidate`, `job` | string | Candidate name and job title |
| `assessment` | object | `score` (integer; 1-5 is requested from the LLM but not enforced), `recommendation` (`advance_to_interview`, `phone_screen`, `do_not_advance`), `rationale` (string), and lists of strings: `matched_must_haves`, `missing_must_haves`, `strengths`, `gaps`, `flags`, `policy_citations` |
| `interview_questions` | list | Each has `question`, `type` (`technical`, `behavioural`, `gap_probe`), `assesses`. Empty for `do_not_advance` |
| `email` | object | `email_type` (`invite`, `phone_screen`, `rejection`), `subject`, `body` |
| `email_source` | string | `llm` or `human_edit` |
| `open_violations` | object | Unresolved problems: stage (`assessment`, `questions`, `email`) to list of strings. Empty if none |
| `input_guardrails` | list | Entries like `guardrail_log`: what was removed from the profile before screening |
| `revision_count` | integer | Revisions used, 0-3 |
| `feedback_history` | list | Each has `round` (integer), `at` (ISO 8601 UTC), `action`, plus the decision fields that were sent |
| `error` | string or null | Why the last decision was refused |

`Draft`: `draft_id`, `candidate_id`, `job_id`, `email_type`, `subject`, `body`, `approved_by`, `thread_id` (same as `review_id`),
`approved_at` (ISO 8601 UTC), `status` (`approved`).

## Example

`POST /reviews` with `{"candidate_id": "C001", "job_id": "J100"}` returns 201 (example values, not a real result):

```json
{
  "review_id": "C001-J100-3f9a1c",
  "candidate_id": "C001",
  "job_id": "J100",
  "status": "awaiting_review",
  "packet": {
    "candidate": "Priya Sharma",
    "job": "Senior Backend Engineer",
    "assessment": {
      "score": 5, "recommendation": "advance_to_interview",
      "matched_must_haves": ["Python"], "missing_must_haves": [], "strengths": ["Payments experience"], "gaps": [], "flags": [],
      "policy_citations": ["Candidate Screening Guidelines § Scoring rubric (1-5)"], "rationale": "Meets all must-haves."
    },
    "interview_questions": [{"question": "Describe a Python service you scaled.", "type": "technical", "assesses": "Python"}],
    "email": {"email_type": "invite", "subject": "Interview invitation", "body": "Dear Priya, ..."},
    "email_source": "llm", "open_violations": {}, "input_guardrails": [], "revision_count": 0, "feedback_history": [], "error": null
  },
  "saved_draft_id": null,
  "policy_citations_found": ["Candidate Screening Guidelines § Scoring rubric (1-5)"],
  "policy_search_steps": ["agent → search ['scoring rubric']", "finalize → 1 grounded passages"],
  "guardrail_log": [{"stage": "request", "action": "pass", "details": []}]
}
```

Decision: `{"action": "revise", "target": "email", "feedback": "Make it warmer."}`

## Errors

Every HTTP error uses `{"error": {"code": "review_not_found", "message": "Plain explanation and what to do next."}}`

| HTTP | `code` | When |
|---|---|---|
| 404 | `review_not_found` | Unknown ID. Open reviews are kept in memory, as in the notebook, so a backend restart loses them |
| 409 | `review_busy` | This review is already running a decision |
| 409 | `review_finished` | The review is no longer awaiting a decision |
| 422 | `invalid_request` | Missing field, wrong type, or outside the ranges above |
| 502 | `llm_error` | OpenAI failed. A review that fails after it started becomes `failed`; start a new one |
| 503 | `openai_key_missing` | `OPENAI_API_KEY` is not set (both POST endpoints; checked before anything else) |
| 404 / 405 | `not_found` / `method_not_allowed` | Unknown address or wrong method |
| 500 | `internal_error` | The backend itself failed, for example a draft could not be saved |
