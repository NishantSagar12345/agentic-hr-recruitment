"""HTTP calls to the backend described in API.md. No Streamlit code here, so it is safe to use from a worker thread."""
import os
from urllib.parse import quote

import httpx

API_URL = (os.getenv("API_URL") or "http://localhost:8000").rstrip("/")
READ_TIMEOUT = httpx.Timeout(10.0)
REVIEW_TIMEOUT = httpx.Timeout(240.0, connect=10.0)  # the two POSTs may take up to 3 minutes

# code -> (what went wrong, what to do next). Fixed text only: these are shown as formatted text.
HELP = {
    "cannot_connect": (
        "The app cannot reach the backend.",
        "Start it from the project folder with `uvicorn backend.main:app`, then try again. If it runs somewhere else, "
        "set the `API_URL` environment variable and restart this app.",
    ),
    "bad_api_url": (
        "The backend address is not valid.",
        "Set the `API_URL` environment variable to an address such as `http://localhost:8000`, then restart this app.",
    ),
    "timeout": ("The backend took too long to answer.", "Check that it is still running, then try again."),
    "connection_lost": (
        "The connection to the backend was lost before it answered.",
        "Check that it is still running, then try again.",
    ),
    "bad_response": (
        "The backend sent an answer this app does not understand.",
        "Check that `API_URL` points to this project's backend and look at the backend's terminal for errors.",
    ),
    "review_not_found": (
        "The backend no longer has this review.",
        "Open reviews are lost when the backend restarts. Start a new review.",
    ),
    "review_busy": (
        "This review is still working on an earlier decision.",
        "Wait a minute, then choose **Load the latest version**. Do not send the decision again yet.",
    ),
    "review_finished": (
        "This review is already finished, so it cannot take another decision.",
        "Check its result, or start a new review.",
    ),
    "invalid_request": (
        "The backend did not accept what was entered.",
        "Check the fields using the details below, then try again.",
    ),
    "llm_error": (
        "The AI service (OpenAI) failed, so the review could not be completed.",
        "Check your internet connection and your OpenAI key and credit, then start a new review.",
    ),
    "openai_key_missing": (
        "The backend has no OpenAI key.",
        "Add `OPENAI_API_KEY` to the `.env` file in the project folder, restart the backend, then try again.",
    ),
}
UNKNOWN_HELP = (
    "The backend reported an unexpected problem.",
    "Look at the backend's terminal for errors, then try again.",
)


class ApiError(Exception):
    """A failed call. `detail` is the backend's own message and must be shown as plain text."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code = code
        self.detail = detail
        self.title, self.next_step = HELP.get(code, UNKNOWN_HELP)


def _request(method: str, path: str, timeout: httpx.Timeout, **kwargs):
    try:
        response = httpx.request(method, API_URL + path, timeout=timeout, **kwargs)
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise ApiError("cannot_connect") from exc
    except httpx.TimeoutException as exc:
        raise ApiError("timeout") from exc
    except (httpx.InvalidURL, httpx.UnsupportedProtocol) as exc:
        raise ApiError("bad_api_url") from exc
    except httpx.HTTPError as exc:
        raise ApiError("connection_lost") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise ApiError("bad_response", f"HTTP {response.status_code}") from exc
    if response.is_success:
        return data
    error = data.get("error") if isinstance(data, dict) else None
    if not isinstance(error, dict):
        raise ApiError("bad_response", f"HTTP {response.status_code}")
    raise ApiError(str(error.get("code", "")), str(error.get("message", "")))


def _list(data) -> list[dict]:
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ApiError("bad_response")
    return data


def _review(data) -> dict:
    if not isinstance(data, dict) or not data.get("review_id") or not isinstance(data.get("status"), str):
        raise ApiError("bad_response")
    return data


def get_health() -> dict:
    data = _request("GET", "/health", READ_TIMEOUT)
    if not isinstance(data, dict):
        raise ApiError("bad_response")
    return data


def get_candidates() -> list[dict]:
    return _list(_request("GET", "/candidates", READ_TIMEOUT))


def get_jobs() -> list[dict]:
    return _list(_request("GET", "/jobs", READ_TIMEOUT))


def get_drafts(candidate_id: str | None = None) -> list[dict]:
    params = {"candidate_id": candidate_id} if candidate_id else None
    return _list(_request("GET", "/drafts", READ_TIMEOUT, params=params))


def get_review(review_id: str) -> dict:
    return _review(_request("GET", f"/reviews/{quote(review_id, safe='')}", READ_TIMEOUT))


def start_review(candidate_id: str, job_id: str) -> dict:
    body = {"candidate_id": candidate_id, "job_id": job_id}
    return _review(_request("POST", "/reviews", REVIEW_TIMEOUT, json=body))


def send_decision(review_id: str, decision: dict) -> dict:
    path = f"/reviews/{quote(review_id, safe='')}/decisions"
    return _review(_request("POST", path, REVIEW_TIMEOUT, json=decision))
