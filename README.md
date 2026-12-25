# HR recruitment review assistant

A web app that helps a recruiter compare a candidate with a job. It finds the relevant HR policies, suggests a score from 1 to 5,
and drafts interview questions and an email. The recruiter approves, edits, revises or rejects. Only approved drafts are saved, and
**no email is ever sent**.

It is a demonstration with four fictional candidates and two jobs. **Do not use it for real hiring.**

    Streamlit page (frontend/) -> HTTP, see API.md -> FastAPI (backend/) -> LangGraph workflow -> OpenAI

## Run it

You need Python 3.12 and an OpenAI API key. Each review makes several paid calls to `gpt-4o-mini`.

1. Create a virtual environment and install the packages:

       python -m venv .venv
       .venv\Scripts\python -m pip install -r requirements.txt -r frontend/requirements.txt

   On macOS or Linux, use `.venv/bin/python` here and below.
2. Create a file named `.env` in this folder containing `OPENAI_API_KEY=your-key`. Never commit it.
3. Start the backend:

       .venv\Scripts\python -m uvicorn backend.main:app --port 8000

4. In a second terminal, start the page, then open http://localhost:8501:

       .venv\Scripts\python -m streamlit run frontend/app.py --server.address localhost

Run the tests with `.venv\Scripts\python -m pytest`. They use a fake LLM, so they need no key and cost nothing.

## Score

There is no accuracy score. The app uses an existing language model and trains nothing, and neither the notebook nor this app
measures how good its assessments are. The tests check the workflow and safety rules, not the quality of the AI's judgement.

## Limits

- The AI can be wrong or biased, and may invent details such as interview times. Read every draft before approving it.
- The app keeps the notebook's behaviour, including these known weaknesses:
  - Lists such as `skills` are not scanned for hidden instructions or contact details.
  - Broad word lists cause false alarms, for example "native" in a technical question.
  - Unresolved problems block approval only when they concern the email, not the assessment or questions.
- Open reviews are lost when the backend restarts.
- **Saved drafts are deleted each time the backend starts**, as in the notebook. Set `RESET_ON_RUN=false` in `.env` to keep them.
- There is no login. Keep it on your own computer.
- The page shows the recruiter what was removed from a profile, including phone numbers.
- The `Dockerfile` covers the backend only and has not been tested.

## Credit

Converted from my own notebook, `notebook/HR_Recruitment_Beginner_Friendly.ipynb`, which is included unchanged. The sample candidates,
jobs and policies come from it and are fictional.
