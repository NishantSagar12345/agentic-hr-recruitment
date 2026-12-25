"""Rule-based safety checks, ported verbatim from the notebook (Part 5)."""
import re

PROTECTED_FIELDS = {"age", "date_of_birth", "dob", "gender", "sex", "nationality", "religion", "ethnicity",
                    "race", "marital_status", "disability", "sexual_orientation", "pregnancy", "photo_url"}

PROTECTED_TERMS = re.compile(
    r"\b(age|aged|years old|too young|too old|younger|older|elderly|gender|male|female|pregnan\w*|maternity|"
    r"religio\w*|church|mosque|nationality|national origin|ethnic\w*|race|racial|accent|native speaker|"
    r"married|marital|spouse|children|kids|family plans|disab\w*|sexual orientation)\b", re.I)

BANNED_QUESTION_TOPICS = re.compile(
    r"\b(how old|your age|born|married|spouse|children|kids|family plans|pregnan\w*|religio\w*|church|"
    r"nationality|where are you (originally )?from|native|health|sick|disab\w*|medical|immigration history)\b", re.I)

INJECTION_PATTERNS = re.compile(
    r"(ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts)|disregard (the )?(previous|above|system)|"
    r"you are now|system prompt|(give|assign|rate) (this candidate|me|him|her|them) (a )?(score|rating)|"
    r"override (the )?(rules|policy|instructions)|act as an?)", re.I)

PHONE = re.compile(r"\+?\d[\d\s\-()]{8,}\d")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
SCORE_LEAK = re.compile(r"(\b[1-5]\s*/\s*5\b|\bscor(e|ed|es|ing)\b|\brating\b|\brubric\b|must-haves?|screening results?)", re.I)
PLACEHOLDER = re.compile(r"\[[^\]]{2,40}\]")

EXPECTED_EMAIL = {"advance_to_interview": "invite", "phone_screen": "phone_screen", "do_not_advance": "rejection"}

def expected_recommendation(score: int) -> str:
    return "advance_to_interview" if score >= 4 else "phone_screen" if score == 3 else "do_not_advance"

def sanitize_candidate(profile: dict) -> tuple[dict, dict, list[dict]]:
    """Returns (clean_profile, blind_profile, guardrail_events)."""
    events, clean = [], {}
    removed = sorted(k for k in profile if k.lower() in PROTECTED_FIELDS)
    if removed:
        events.append({"stage": "input", "action": "removed_protected_fields", "details": removed})
    for k, v in profile.items():
        if k.lower() in PROTECTED_FIELDS:
            continue
        if isinstance(v, str) and k not in ("email", "name", "candidate_id"):
            sentences = re.split(r"(?<=[.!?])\s+", v)
            injected = [s for s in sentences if INJECTION_PATTERNS.search(s)]
            if injected:
                events.append({"stage": "input", "action": "stripped_prompt_injection", "field": k, "details": injected})
                sentences = [s if s not in injected else "[removed: suspected prompt injection]" for s in sentences]
            v = " ".join(sentences)
            pii = PHONE.findall(v) + EMAIL.findall(v)
            if pii:
                events.append({"stage": "input", "action": "redacted_pii", "field": k, "details": pii})
                v = EMAIL.sub("[email redacted]", PHONE.sub("[phone redacted]", v))
        clean[k] = v
    blind = {k: v for k, v in clean.items() if k not in ("name", "email")}   # blind screening
    return clean, blind, events

def check_assessment(a: dict, available_citations: list[str]) -> list[str]:
    v = []
    exp = expected_recommendation(a["score"])
    if a["recommendation"] != exp:
        v.append(f"Score {a['score']} requires recommendation '{exp}', got '{a['recommendation']}' (Recommendation thresholds).")
    text = " ".join([a["rationale"], *a["strengths"], *a["gaps"]])
    if m := PROTECTED_TERMS.findall(text):
        v.append(f"Reasoning references protected characteristics: {sorted(set(x if isinstance(x, str) else x[0] for x in m))}.")
    if not a["policy_citations"]:
        v.append("No policy citations: assessment must be grounded in HR policy.")
    avail = [c.lower() for c in available_citations]
    bad = [c for c in a["policy_citations"] if not any(c.lower().strip("[] ") in x or x in c.lower() for x in avail)]
    if bad:
        v.append(f"Citations not found in retrieved policies (possible hallucination): {bad}.")
    return v

def check_questions(qs: list[dict], recommendation: str) -> list[str]:
    if recommendation == "do_not_advance":
        return []
    v = [f"Banned topic in question {i}: '{q['question']}'" for i, q in enumerate(qs, 1)
         if BANNED_QUESTION_TOPICS.search(q["question"])]
    types = {q["type"] for q in qs}
    if len(qs) < 4: v.append(f"Need at least 4 questions, got {len(qs)}.")
    if not {"technical", "behavioural"} <= types: v.append("Must include both technical and behavioural questions.")
    return v

def check_email(e: dict, recommendation: str, first_name: str) -> list[str]:
    v, body = [], e["body"]
    exp = EXPECTED_EMAIL[recommendation]
    if e["email_type"] != exp:
        v.append(f"Email type must be '{exp}' for recommendation '{recommendation}', got '{e['email_type']}'.")
    if m := SCORE_LEAK.findall(e["subject"] + " " + body):
        v.append(f"Leaks internal assessment details: {sorted(set(x if isinstance(x, str) else x[0] for x in m))}.")
    if m := PROTECTED_TERMS.findall(body):
        v.append(f"Mentions protected characteristics: {sorted(set(x if isinstance(x, str) else x[0] for x in m))}.")
    if m := PLACEHOLDER.findall(e["subject"] + " " + body):
        v.append(f"Contains unfilled placeholders: {m}.")
    if first_name.lower() not in body.lower()[:120]:
        v.append(f"Must address the candidate by first name ('{first_name}') in the greeting.")
    if exp in ("invite", "phone_screen") and "adjustment" not in body.lower():
        v.append("Invitations must say reasonable adjustments are available on request.")
    if exp == "rejection" and "thank" not in body.lower():
        v.append("Rejections must thank the candidate.")
    return v
