# Patient Intake Assistant — Conversational AI, Phase I

**AIMLCZG521 · Conversational AI · S1-26 · Assignment 1 (10 marks)**
**Project:** Appendix A → Healthcare → **Group #3 — Patient intake assistant**
*"Collect visit details using a synthetic intake form, clarify missing fields,
and return a summary for review."*

---

## What is this, explained like you're five (ELI5)

Imagine you walk into a clinic. Before the doctor sees you, someone at the front
desk asks a few questions: *"What's your patient number? How old are you? What
brings you in? How long has it hurt? How bad is it, 1 to 10? Any allergies? Any
medicines?"*

They write each answer on a **form**. If you forget something, they **ask again**.
If you say *"oops, I'm 46 not 45"*, they **cross out the old number and fix it**.
Then they slide the finished form across the desk and say **"is this all
correct?"** — and you get a clean summary to check.

**This program is that front-desk helper, as a chatbot.** It:

- remembers everything you've said so far (it keeps the form in its memory),
- asks for the next missing thing, one question at a time,
- politely refuses nonsense or out-of-range answers and tells you the right format,
- lets you correct any value at any time,
- prints a tidy **reviewable summary**, adds a **"priority" note** if severity is
  8–10, and **cites** a tiny fake clinic guide so you know where advice came from.

It is **entirely synthetic and offline**: fake patient tokens like `PT-1042`, no
real names, no hospital connection, no API key, no internet. Nothing is sent
anywhere. That's on purpose — the assignment demands reproducible, safe data.

> It is a coursework demo, **not** a medical device. It gives no medical advice.

---

## What it does (the five things the assignment grades)

| # | Behaviour | Try it |
|---|-----------|--------|
| 1 | Carries context across turns | answer the questions one by one |
| 2 | Asks for **missing** fields | skip ahead / give short answers |
| 3 | Rejects **invalid** input with a hint | type `twelve` for severity, or a wrong `PT-` token |
| 4 | Applies a **user correction** | `actually my age is 46` |
| 5 | Returns an **actionable summary** | say `yes` when it shows the review |
| + | Handles unknown input & cancellation gracefully | `asdf qwerty` then `cancel` |

---

## What's in the box

```
patient-intake-assistant/
├── intake/        Member 1  — the synthetic form + validators (PII guard)
├── nlu/          Member 2  — turn text → intent + fields (JSON-Schema contract)
├── dialogue/     Member 3  — the brain: state, memory, clarify/correct policy
├── retrieval/    Member 4  — TF-IDF over a fake clinic guide (cited notes)
├── generation/   Member 4  — prints replies and the final summary
├── app/          Member 4  — CLI + Flask web UI + JSON API (3 thin adapters)
├── tests/        Member 4  — pytest suite, 5 scenarios + 2 negative tests
├── docs/         report figures, transcripts, test evidence, environment
├── screenshots/  real browser screenshots used in the report
├── requirements.txt   .env.example   .gitignore
└── README.md     ← you are here
```

All four members own a **real technical module** (see `docs/` report §contribution
matrix). The same `IntakeService.turn()` function powers the CLI, the web page and
the API — so a transcript is identical everywhere.

---

## How to run it

### 0. Prerequisites

Python **3.11+** (built and verified on 3.13.5). That's it.

### 1. Create a virtual environment and install

```bash
cd patient-intake-assistant
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

> The CLI and the core need **no packages at all** — the standard library only.
> `Flask` is just for the optional web page, `pytest` for the tests.

### 2. Talk to it (CLI — the main demo)

```bash
python -m app.cli
```

Then type answers like `PT-1042` → `34` → `persistent headache` → `3 days` →
`6` → `penicillin` → `ibuprofen` → `yes`.

Handy in-chat commands: `help` (what's collected), `state` (dump the memory),
`transcript` (print the conversation), `start` (fresh form), `cancel`, `exit`.

### 3. See all five use cases instantly (no typing)

```bash
python -m app.cli --list-scenarios
python -m app.cli --scenario basic          # full conversation, context carry
python -m app.cli --scenario multi_field     # several fields in ONE message
python -m app.cli --scenario invalid        # invalid → hint → corrected
python -m app.cli --scenario correction     # "actually my age is 46"
python -m app.cli --scenario review_high    # severity 9 → priority + citations
```

### 4. Web chat UI (optional, but pretty)

```bash
python -m app.web
```

Open **<http://127.0.0.1:5000/>** in your browser.
It's a chat box with a live progress bar and a form-fields panel.

### 5. JSON API (curl / programmatic)

```bash
curl -X POST http://127.0.0.1:5000/api/session        # → {"session_id": 1, ...}
curl -X POST http://127.0.0.1:5000/api/turn \
     -H "Content-Type: application/json" \
     -d '{"session_id":1,"text":"PT-1042"}'
curl http://127.0.0.1:5000/api/schema                  # the NLU JSON-Schema contract
curl http://127.0.0.1:5000/api/transcript/1             # transcript evidence
```

### 6. Run the tests & regenerate report evidence

```bash
python -m pytest -v                 # 24 unit + scenario tests
python -m tests.make_evidence      # regenerates docs/transcripts/ + docs/test_results.*
```

---

## How it works (the one-minute version)

```
Your words
   │
   ▼
[nlu]  "34" or "actually my age is 46" → which field? what intent?
   │        (a published JSON Schema says exactly which 7 fields exist)
   ▼
[intake]  validator checks it: number in range? token shaped PT-####? no real PII?
   │        OK → keep it    BAD → "please try again, here's the format"
   ▼
[dialogue]  the form lives here (this is its MEMORY).
   │        picks the next empty field to ask about, or re-shows the summary.
   ▼
[retrieval]  looks up 2 relevant lines from the fake clinic guide (TF-IDF).
   ▼
[generation]  writes the reply + the final reviewable summary with citations.
```

Because every step is a **plain Python function** (no AI model, no randomness, no
sampling), the same conversation always produces the same output — which is
exactly what the assignment's *"make all experiments reproducible"* asks for.
The course ideas show up as: **Session 2** schema/validation/fallback →
**Session 3** architecture & state → **Session 4** the JSON-Schema tool
contract → **Session 5** memory → **Session 6** retrieval + citation.

---

## Data, privacy & limits

- Synthetic tokens only (`PT-1042`). A validator **refuses** anything that looks
  like a real email, phone number, name or ID. No PII is stored or transmitted.
- No network calls, no credentials, no `.env` secrets needed.
- Known limits (full list in the report): fixed keyword vocabulary, no free-form
  paraphrasing, in-memory sessions only (lost on restart), English only, no real
  clinical validation. These are the honest Phase I boundaries; Phase II would
  add an LLM-backed extractor behind the same `parse()` interface, a vector DB,
  persistent storage and guardrail tests.

---

## Deliverables map (for the evaluator)

| Deliverable | Where |
|---|---|
| D1 problem + 5 use-case table | technical report (`docs/`) |
| D2 annotated architecture + technology decisions | `docs/architecture.png`, `docs/pipeline.png`, report |
| D3 runnable code, startup, 5 transcripts | this README + `docs/transcripts/` |
| D4 tests (≥7) + 2 negative/edge + limitations | `tests/`, `docs/test_results.md`, report |
| D5 four-member matrix (group details to be filled by the team) | report contribution matrix |
| Technical report (PDF) | `docs/technical_report.pdf` |
| Video script (12–20 min, 4 presenters) | held by the team locally; not part of this repository |
| `.env.example`, dependency file, README | repo root |
| Tag `assignment-1` | created by the team on GitHub upload |

*The report, repository and video must agree — everything here is generated from
the same source code and the same scenarios.*

---

## Thumbs up

Built, run, and verified: **24/24 pytest tests**, **35/35 expected-vs-actual
checks**, 5 real browser screenshots, a live API walkthrough, and clean imports
of all 20 modules.

---

*AI assistance: minimal — used for scaffolding and wording; see report end note.*
