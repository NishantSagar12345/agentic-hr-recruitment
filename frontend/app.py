"""Streamlit page for the recruitment review assistant.

Text from the AI, candidates or recruiters is only shown with plain-text elements (st.text, st.code), never as Markdown.
Slow calls run once in a worker thread whose Future is kept in session state, so a rerun waits for the same call
instead of paying for a second one.
"""
import re
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone

import streamlit as st

import api_client as api
from api_client import ApiError

EXAMPLE = ("C001", "J100")
MAX_REVISIONS = 3

RECOMMENDATIONS = {
    "advance_to_interview": "Invite to an interview",
    "phone_screen": "Arrange a phone screen first",
    "do_not_advance": "Do not move forward",
}
EMAIL_TYPES = {
    "invite": "Interview invitation",
    "phone_screen": "Phone screen invitation",
    "rejection": "Rejection",
}
QUESTION_TYPES = {"technical": "Technical", "behavioural": "Behavioural", "gap_probe": "Checks a gap"}
EMAIL_SOURCES = {"llm": "Written by AI", "human_edit": "Edited by a person"}
STAGES = {
    "request": "Request",
    "input": "Candidate profile",
    "assessment": "Assessment",
    "questions": "Interview questions",
    "email": "Email draft",
}
CHECK_ACTIONS = {
    "pass": "passed",
    "retry": "problem found, AI asked to try again",
    "escalate_to_human": "still a problem, passed to the recruiter",
    "block": "stopped the review",
    "flag_human_edit": "problem found in the edited email",
    "removed_protected_fields": "removed protected personal details",
    "stripped_prompt_injection": "removed text that tried to instruct the AI",
    "redacted_pii": "hid contact details",
}
ACTIONS = {
    "approve": "Approve: save this email draft",
    "edit": "Edit: change the email myself",
    "revise": "Revise: ask the AI to redo a part",
    "reject": "Reject: end the review without saving a draft",
}
SUBMIT_LABELS = {
    "approve": "Approve and save draft",
    "edit": "Send my edits for checking",
    "revise": "Ask the AI to revise",
    "reject": "Reject and end review",
}
TARGETS = {"assessment": "The assessment", "questions": "The interview questions", "email": "The email draft"}

# Kept across reruns even while the matching field is hidden, so typed text is never lost.
FIELD_DEFAULTS = {
    "pick_candidate": None,
    "pick_job": None,
    "d_action": None,
    "d_reviewer": "",
    "d_override": False,
    "d_target": None,
    "d_feedback": "",
    "d_subject": "",
    "d_body": "",
    "draft_filter": "",
}
STATE_DEFAULTS = {
    "setup": None,  # health, candidates and jobs, or the problem loading them
    "drafts": None,  # saved drafts, or the problem loading them
    "review": None,
    "email_loaded": None,  # the email last copied into the edit fields
    "pending": None,  # the slow call in progress
    "turn": 0,  # goes up after every slow call; clicks from an earlier turn are ignored
    "notice": None,
}


# ---------- plain-text display ----------


def as_list(value) -> list:
    return value if isinstance(value, list) else []


def show_plain(value) -> None:
    """Show untrusted text exactly as written, wrapped so that it fits a phone."""
    st.code(str(value or "None"), language=None, wrap_lines=True)


def show_list(title: str, items, empty: str = "None listed.") -> None:
    st.markdown(f"**{title}**")
    items = as_list(items)
    if items:
        show_plain("\n".join(f"- {item}" for item in items))
    else:
        st.write(empty)


def format_time(value) -> str:
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return moment.astimezone(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return str(value)


def describe_checks(entries) -> str:
    lines = []
    for number, entry in enumerate(as_list(entries), 1):
        stage = STAGES.get(entry.get("stage"), entry.get("stage"))
        action = CHECK_ACTIONS.get(entry.get("action"), entry.get("action"))
        field = f" (in: {str(entry['field']).replace('_', ' ')})" if entry.get("field") else ""
        lines.append(f"{number}. {stage}: {action}{field}")
        lines += [f"   - {detail}" for detail in as_list(entry.get("details"))]
    return "\n".join(lines)


def show_notice(place: str) -> None:
    notice = st.session_state.notice
    if not notice or notice["place"] != place:
        return
    {"error": st.error, "success": st.success}[notice["kind"]](notice["text"])
    if notice["detail"]:
        st.write("Details from the backend:")
        show_plain(notice["detail"])
    if notice["can_reload"] and st.session_state.review:
        st.button("Load the latest version", key=f"reload_{place}", on_click=reload_review, disabled=busy())


# ---------- state ----------


def busy() -> bool:
    return st.session_state.pending is not None


def set_notice(place: str, text: str, kind: str = "error", detail: str = "", can_reload: bool = False) -> None:
    st.session_state.notice = {
        "place": place, "kind": kind, "text": text, "detail": detail, "can_reload": can_reload,
    }


def init_state() -> None:
    for key, default in STATE_DEFAULTS.items():
        st.session_state.setdefault(key, default)
    for key, default in FIELD_DEFAULTS.items():
        # Assigning a field to itself stops Streamlit from dropping it while it is not on the page.
        st.session_state[key] = st.session_state.get(key, default)


def run_in_background(place: str, function, *args) -> None:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(function, *args)
    executor.shutdown(wait=False)
    st.session_state.pending = {"place": place, "future": future}


def clear_decision_fields() -> None:
    for key in ("d_action", "d_override", "d_target", "d_feedback"):
        st.session_state[key] = FIELD_DEFAULTS[key]


def store_review(review: dict) -> None:
    """Keep a review. Copy its email into the edit fields only if it changed and no decision was refused."""
    packet = review.get("packet") or {}
    email = packet.get("email") or {}
    current = (review["review_id"], email.get("subject", ""), email.get("body", ""))
    if email and not packet.get("error") and st.session_state.email_loaded != current:
        st.session_state.d_subject = current[1]
        st.session_state.d_body = current[2]
        st.session_state.email_loaded = current
    if review["status"] == "approved_and_saved":
        st.session_state.drafts = None  # load the list again, it has a new draft
    st.session_state.review = review


def finish_pending() -> None:
    """Apply the result of a slow call. Runs before any field is drawn, so fields can still be changed."""
    pending = st.session_state.pending
    if pending is None or not pending["future"].done():
        return
    place = pending["place"]
    error = pending["future"].exception()

    if error is None:
        review = pending["future"].result()
        refused = (review.get("packet") or {}).get("error")
        store_review(review)
        if not refused:
            clear_decision_fields()
        if place == "decision" and review["status"] == "awaiting_review" and not refused:
            set_notice(place, "The review was updated. Read it again, then make your next decision.", "success")
        else:
            st.session_state.notice = None
    else:
        if not isinstance(error, ApiError):
            error = ApiError("unexpected")
        report_failure(place, error)

    st.session_state.turn += 1
    st.session_state.pending = None  # last, so an interrupted run applies the same result again


def report_failure(place: str, error: ApiError) -> None:
    unknown_outcome = error.code in ("timeout", "connection_lost")
    next_step = error.next_step
    if unknown_outcome and place == "start":
        next_step = (
            "Check that the backend is still running. The unfinished review cannot be opened from here, and starting "
            "again makes new paid AI calls."
        )
    elif unknown_outcome:
        next_step = (
            "Your decision may still have been carried out. Wait a minute, then choose **Load the latest version** "
            "before you send it again."
        )
    elif place == "decision" and error.code in ("llm_error", "review_finished"):
        try:
            store_review(api.get_review(st.session_state.review["review_id"]))
        except ApiError:
            pass  # the message below still says what happened
    can_reload = place == "decision" and error.code not in (
        "cannot_connect", "invalid_request", "openai_key_missing", "review_not_found",
    )
    set_notice(place, f"{error.title} {next_step}", detail=error.detail, can_reload=can_reload)


# ---------- button actions ----------


def fill_example() -> None:
    st.session_state.pick_candidate, st.session_state.pick_job = EXAMPLE
    st.session_state.notice = None


def start_review(turn: int) -> None:
    if busy() or turn != st.session_state.turn or st.session_state.review:
        return
    candidate_id, job_id = st.session_state.pick_candidate, st.session_state.pick_job
    if not candidate_id or not job_id:
        set_notice("start", "Choose both a candidate and a job first, or use **Fill in an example**.")
        return
    st.session_state.notice = None
    run_in_background("start", api.start_review, candidate_id, job_id)


def new_review() -> None:
    if busy():
        return
    st.session_state.review = None
    st.session_state.notice = None
    st.session_state.email_loaded = None
    st.session_state.d_subject = ""
    st.session_state.d_body = ""
    clear_decision_fields()


def reload_review() -> None:
    if busy() or not st.session_state.review:
        return
    try:
        store_review(api.get_review(st.session_state.review["review_id"]))
    except ApiError as error:
        set_notice(
            "decision", f"{error.title} {error.next_step}", detail=error.detail,
            can_reload=error.code != "review_not_found",
        )
    else:
        set_notice(
            "decision",
            "This is the version the backend has now. If your last decision is not in it, it may still be running: "
            "wait and load again before you resend it.",
            "success",
            can_reload=True,
        )


def reload_setup() -> None:
    st.session_state.setup = None
    st.session_state.drafts = None


def reload_drafts() -> None:
    st.session_state.drafts = None


def build_decision(packet: dict) -> tuple[dict | None, str]:
    """Return the decision to send, with only the fields its action needs, or a message about what is missing."""
    state = st.session_state
    action = state.d_action
    reviewer = state.d_reviewer.strip()
    if action not in ACTIONS:
        return None, "Choose what you want to do first."
    if action in ("approve", "edit") and not reviewer:
        return None, "Enter your name. It is needed to approve or edit."

    decision = {"action": action}
    if action == "approve":
        decision["reviewer"] = reviewer
        if state.d_override and (packet.get("open_violations") or {}).get("email"):
            decision["override"] = True
    elif action == "edit":
        if not state.d_subject.strip() or not state.d_body.strip():
            return None, "The email needs both a subject and a message."
        email = packet.get("email") or {}
        edited = {}
        if state.d_subject != email.get("subject"):
            edited["subject"] = state.d_subject
        if state.d_body != email.get("body"):
            edited["body"] = state.d_body
        if not edited:
            return None, "You have not changed the email. Change it first, or choose another action."
        decision["reviewer"] = reviewer
        decision["edited_email"] = edited
    elif action == "revise":
        if not state.d_target:
            return None, "Choose which part the AI should redo."
        if not state.d_feedback.strip():
            return None, "Say what should change."
        decision["target"] = state.d_target
        decision["feedback"] = state.d_feedback.strip()
    return decision, ""


def submit_decision(turn: int) -> None:
    review = st.session_state.review
    if busy() or turn != st.session_state.turn or not review or review["status"] != "awaiting_review":
        return
    decision, problem = build_decision(review.get("packet") or {})
    if decision is None:
        set_notice("decision", problem)
        return
    st.session_state.notice = None
    run_in_background("decision", api.send_decision, review["review_id"], decision)


# ---------- page sections ----------


def load_setup() -> dict:
    if st.session_state.setup is None:
        with st.spinner("Connecting to the backend..."):
            try:
                st.session_state.setup = {
                    "health": api.get_health(),
                    "candidates": {c["candidate_id"]: c for c in api.get_candidates() if c.get("candidate_id")},
                    "jobs": {j["job_id"]: j for j in api.get_jobs() if j.get("job_id")},
                    "problem": None,
                }
            except ApiError as error:
                st.session_state.setup = {"health": {}, "candidates": {}, "jobs": {}, "problem": error}
    return st.session_state.setup


def show_setup_problems(setup: dict) -> None:
    problem = setup["problem"]
    if problem:
        st.error(f"{problem.title} {problem.next_step}")
        if problem.detail:
            show_plain(problem.detail)
        st.button("Try again", on_click=reload_setup, disabled=busy())
    elif not setup["health"].get("openai_key_configured"):
        st.warning(
            "The backend has no OpenAI key, so reviews cannot run yet. Put `OPENAI_API_KEY=your-key` in the `.env` file "
            "in the project folder, restart the backend, then check again."
        )
        st.button("Check again", on_click=reload_setup, disabled=busy())


def show_start(setup: dict):
    """Draw the form and return the place where progress should appear."""
    st.header("Start a review")
    candidates, jobs = setup["candidates"], setup["jobs"]
    if setup["problem"]:
        st.write("Candidates and jobs appear here once the backend is connected.")
        return st.container()
    if not candidates or not jobs:
        st.warning("The backend has no candidates or no jobs to choose from. Check its sample data, then reload this page.")
        return st.container()

    # A choice that is no longer in the list would make the selectbox fail.
    if st.session_state.pick_candidate not in candidates:
        st.session_state.pick_candidate = None
    if st.session_state.pick_job not in jobs:
        st.session_state.pick_job = None

    if EXAMPLE[0] in candidates and EXAMPLE[1] in jobs:
        st.button("Fill in an example", on_click=fill_example, disabled=busy())
    st.selectbox(
        "Candidate",
        list(candidates),
        index=None,
        key="pick_candidate",
        placeholder="Choose a candidate",
        format_func=lambda i: f"{candidates[i].get('name')}, {candidates[i].get('current_role')} ({i})",
        disabled=busy(),
    )
    st.selectbox(
        "Job",
        list(jobs),
        index=None,
        key="pick_job",
        placeholder="Choose a job",
        format_func=lambda i: f"{jobs[i].get('title')}, {jobs[i].get('department')} ({i})",
        disabled=busy(),
    )
    turn = st.session_state.turn
    st.button(
        "Start AI review", key=f"start_{turn}", type="primary", on_click=start_review, args=(turn,), disabled=busy(),
    )
    show_notice("start")
    return st.container()


def show_review(review: dict, setup: dict):
    """Draw the review and return the place where progress should appear."""
    status = review["status"]
    packet = review.get("packet") or {}
    progress = None

    st.header("Review")
    candidate = packet.get("candidate") or setup["candidates"].get(review.get("candidate_id"), {}).get("name")
    job = packet.get("job") or setup["jobs"].get(review.get("job_id"), {}).get("title")
    show_plain(
        f"Candidate: {candidate or 'Unknown'} ({review.get('candidate_id')})\n"
        f"Job: {job or 'Unknown'} ({review.get('job_id')})\n"
        f"Review reference: {review['review_id']}"
    )

    if status == "awaiting_review" and packet:
        if packet.get("error"):
            st.error("Your last decision was not accepted. The reason is under **Your decision** below.")
        else:
            st.info("Waiting for your decision. Nothing has been saved or sent.")
        show_packet(packet)
        show_records(review, packet)
        progress = show_decision(packet)
    else:
        show_outcome(review)
        show_notice("decision")
        show_records(review, packet)

    st.divider()
    if status == "awaiting_review":
        st.write("Starting a new review leaves this one without a decision, and you cannot return to it here.")
    st.button("Start a new review", on_click=new_review, disabled=busy())
    return progress or st.container()


def show_outcome(review: dict) -> None:
    status = review["status"]
    if status == "approved_and_saved":
        st.success("Approved. The email draft was saved. No email was sent.")
        st.text(f"Draft ID: {review.get('saved_draft_id') or 'not given'}")
    elif status == "rejected_by_recruiter":
        st.info("You rejected this review. No draft was saved and no email was sent.")
    elif status == "failed":
        st.error("This review failed before it could finish, and no draft was saved. Start a new review to try again.")
    elif status.startswith("blocked: "):
        st.error("The review was stopped by a safety check. Read the reason, then start a new review with another choice.")
        details = [
            detail
            for entry in as_list(review.get("guardrail_log"))
            if entry.get("action") == "block"
            for detail in as_list(entry.get("details"))
        ]
        show_plain("\n".join([f"Reason: {status.removeprefix('blocked: ')}", *(f"- {d}" for d in details)]))
    else:
        st.warning("The backend returned a review this app cannot show. Start a new review.")
        show_plain(f"Status: {status}")


def show_packet(packet: dict) -> None:
    violations = {stage: items for stage, items in (packet.get("open_violations") or {}).items() if items}
    if violations:
        st.warning("**Unresolved problems.** The automatic checks still object to the parts below. Read them before you decide.")
        for stage, problems in violations.items():
            show_list(STAGES.get(stage, "Other"), problems)

    assessment = packet.get("assessment") or {}
    st.subheader("AI recommendation")
    recommendation = assessment.get("recommendation")
    if recommendation in RECOMMENDATIONS:
        st.markdown(f"**{RECOMMENDATIONS[recommendation]}**")
    else:
        st.text(str(recommendation))
    st.text(f"Score: {assessment.get('score', 'not given')} out of 5")
    st.write("This is the AI's suggestion, not a fact or a measured prediction. You make the decision.")

    st.markdown("**Reasoning**")
    show_plain(assessment.get("rationale"))
    show_list("Required skills the AI found", assessment.get("matched_must_haves"))
    show_list("Required skills the AI did not find", assessment.get("missing_must_haves"))
    show_list("Strengths", assessment.get("strengths"))
    show_list("Gaps", assessment.get("gaps"))
    show_list("Points to check", assessment.get("flags"))
    show_list("Company policies the AI cited", assessment.get("policy_citations"))

    st.subheader("Removed before screening")
    removed = describe_checks(packet.get("input_guardrails"))
    if removed:
        st.write("These parts of the profile were taken out before the AI assessed it.")
        show_plain(removed)
    else:
        st.write("The checks found nothing to remove from this profile.")

    st.subheader("Interview questions")
    questions = as_list(packet.get("interview_questions"))
    if questions:
        show_plain("\n\n".join(
            f"{number}. {q.get('question')}\n"
            f"   Type: {QUESTION_TYPES.get(q.get('type'), q.get('type'))}\n"
            f"   Tests: {q.get('assesses')}"
            for number, q in enumerate(questions, 1)
        ))
    else:
        st.write("None. The AI does not write questions when it suggests not moving forward.")

    st.subheader("Email draft")
    email = packet.get("email") or {}
    source = packet.get("email_source")
    st.text(f"Type: {EMAIL_TYPES.get(email.get('email_type'), email.get('email_type'))}")
    st.text(f"Source: {EMAIL_SOURCES.get(source, source)}")
    st.markdown("**Subject**")
    show_plain(email.get("subject"))
    st.markdown("**Message**")
    show_plain(email.get("body"))


def show_records(review: dict, packet: dict) -> None:
    st.subheader("How this review was made")
    with st.expander("Policy search steps"):
        show_list("Steps, in order", review.get("policy_search_steps"))
        show_list("Policy sections found", review.get("policy_citations_found"))
    with st.expander("Safety check log"):
        show_plain(describe_checks(review.get("guardrail_log")) or "No checks recorded.")
    if packet:
        with st.expander("Earlier decisions and feedback"):
            history = as_list(packet.get("feedback_history"))
            show_plain("\n\n".join(describe_decision(entry) for entry in history) or "No decisions yet.")


def describe_decision(entry: dict) -> str:
    lines = [f"Round {entry.get('round')}: {entry.get('action')}, {format_time(entry.get('at'))}"]
    if entry.get("reviewer"):
        lines.append(f"By: {entry['reviewer']}")
    if entry.get("target"):
        lines.append(f"Part to redo: {TARGETS.get(entry['target'], entry['target'])}")
    if entry.get("feedback"):
        lines.append(f"Feedback: {entry['feedback']}")
    if entry.get("override"):
        lines.append("Accepted the unresolved email problems")
    edited = entry.get("edited_email") or {}
    if edited.get("subject"):
        lines.append(f"New subject: {edited['subject']}")
    if edited.get("body"):
        lines.append(f"New message:\n{edited['body']}")
    return "\n".join(lines)


def show_decision(packet: dict):
    st.header("Your decision")
    if packet.get("error"):
        st.error("Your last decision was not accepted. What you entered is still here, so you can correct it and try again.")
        show_plain(packet["error"])
    show_notice("decision")

    action = st.radio(
        "What do you want to do?", list(ACTIONS), index=None, key="d_action", format_func=ACTIONS.get, disabled=busy(),
    )
    if action in ("approve", "edit"):
        st.text_input("Your name (required)", key="d_reviewer", max_chars=100, disabled=busy())
    if action == "approve":
        st.write("This saves the email draft with your name. It does not send an email.")
        if (packet.get("open_violations") or {}).get("email"):
            st.warning(
                "The email still has the unresolved problems listed above. You can edit it, ask the AI to revise it, or "
                "tick the box to save it as it is. Ticking the box means you accept responsibility for those problems."
            )
            st.checkbox(
                "I have read the email problems and accept responsibility for saving it as it is",
                key="d_override",
                disabled=busy(),
            )
    elif action == "edit":
        st.write("Your version is checked again and comes back here. You still need to approve it to save it.")
        st.text_input("Email subject", key="d_subject", max_chars=300, disabled=busy())
        st.text_area("Email message", key="d_body", max_chars=10000, height=320, disabled=busy())
    elif action == "revise":
        used = packet.get("revision_count") or 0
        st.write(f"Revisions used: {int(used)} of {MAX_REVISIONS}.")
        if used >= MAX_REVISIONS:
            st.warning("No revisions are left. Approve, edit or reject instead.")
        st.selectbox(
            "Which part should be redone?",
            list(TARGETS),
            index=None,
            key="d_target",
            format_func=TARGETS.get,
            placeholder="Choose a part",
            disabled=busy(),
        )
        st.text_area(
            "What should change?",
            key="d_feedback",
            max_chars=2000,
            help="Keep it about the job. Feedback about age, gender, religion or other protected characteristics is refused.",
            disabled=busy(),
        )
        st.write("Redoing the assessment also redoes the questions and the email.")
    elif action == "reject":
        st.write("This ends the review. Nothing is saved, no email is sent, and it cannot be undone.")

    if action:
        turn = st.session_state.turn
        st.button(
            SUBMIT_LABELS[action],
            key=f"decide_{turn}",
            type="primary",
            on_click=submit_decision,
            args=(turn,),
            disabled=busy(),
        )
    return st.container()


def show_drafts(setup: dict) -> None:
    st.header("Saved drafts")
    st.write("Email drafts a recruiter approved. None of them has been sent.")
    if setup["problem"]:
        st.write("Saved drafts appear here once the backend is connected.")
        return
    candidates = setup["candidates"]
    if st.session_state.draft_filter not in candidates:
        st.session_state.draft_filter = ""
    st.selectbox(
        "Show drafts for",
        ["", *candidates],
        key="draft_filter",
        format_func=lambda i: f"{candidates[i].get('name')} ({i})" if i else "All candidates",
        on_change=reload_drafts,
        disabled=busy(),
    )
    st.button("Refresh drafts", on_click=reload_drafts, disabled=busy())
    if st.session_state.drafts is None:
        if busy():
            return
        with st.spinner("Loading saved drafts..."):
            try:
                items = api.get_drafts(st.session_state.draft_filter or None)
                st.session_state.drafts = {"items": items, "problem": None}
            except ApiError as error:
                st.session_state.drafts = {"items": [], "problem": error}

    problem = st.session_state.drafts["problem"]
    if problem:
        st.error(f"The saved drafts could not be loaded. {problem.title} {problem.next_step}")
        if problem.detail:
            show_plain(problem.detail)
        return
    items = sorted(st.session_state.drafts["items"], key=lambda d: str(d.get("approved_at")), reverse=True)
    if not items:
        st.write("No saved drafts yet.")
    for draft in items:
        kind = EMAIL_TYPES.get(draft.get("email_type"), "Email")
        # Expander labels are Markdown, so keep only harmless characters from the IDs.
        ids = re.sub(r"[^A-Za-z0-9 -]", "", f"{draft.get('candidate_id')} for {draft.get('job_id')} - {draft.get('draft_id')}")
        with st.expander(f"{kind}: {ids}"):
            show_plain(
                f"Approved by: {draft.get('approved_by')}\n"
                f"Approved at: {format_time(draft.get('approved_at'))}\n"
                f"Status: {draft.get('status')}\n"
                f"Review reference: {draft.get('thread_id')}"
            )
            st.markdown("**Subject**")
            show_plain(draft.get("subject"))
            st.markdown("**Message**")
            show_plain(draft.get("body"))


def show_limits() -> None:
    st.header("Limits")
    st.markdown(
        "- This is a demonstration with fictional sample data. Do not use it for real hiring.\n"
        "- The AI can be wrong or biased. The automatic checks can miss problems.\n"
        "- Its accuracy has not been measured, so do not read the score as a probability.\n"
        "- A person must make every decision.\n"
        "- There is no login: anyone who can open this page can use it and read the saved drafts.\n"
        "- Open reviews are lost if the backend restarts. This page forgets its review if you reload it."
    )


def main() -> None:
    st.set_page_config(page_title="Recruitment review assistant", layout="centered")
    init_state()
    finish_pending()

    st.title("Recruitment review assistant")
    st.write(
        "Compare a candidate with a job using AI, then decide for yourself whether to save the email it drafts. "
        "No email is ever sent."
    )
    setup = load_setup()
    show_setup_problems(setup)

    review = st.session_state.review
    progress = show_review(review, setup) if review else show_start(setup)
    st.divider()
    show_drafts(setup)
    st.divider()
    show_limits()

    # Wait last, so the whole page is already drawn with its buttons switched off.
    pending = st.session_state.pending
    if pending:
        with progress, st.spinner("Working on it. This can take a few minutes. Keep this page open.", show_time=True):
            wait([pending["future"]])
        st.rerun()


main()
