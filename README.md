# Patient Intake Assistant — Phase I Submission

**Course:** AIMLCZG521 · Conversational AI · S1-26 · BITS Pilani WILP
**Assessment:** Assignment 1 — Phase I, Core Implementation (10 marks)
**Problem:** Appendix A → Healthcare → Group #3, *Patient intake assistant*
**Team:** four members · **Repository tag:** `assignment-1`

> **Assignment brief (verbatim).** "Collect visit details using a synthetic intake form,
> clarify missing fields, and return a summary for review."

This repository contains the complete Phase I submission: a deterministic, offline,
task-oriented conversational agent that conducts a synthetic patient-intake dialogue,
validates and repairs user-supplied values, maintains multi-turn dialogue state, and
produces a reviewable summary with severity-based triage and cited guidance. The core is
implemented with the Python standard library only; the optional web interface uses Flask.
No credentials, network access, external model, or patient data are required.

---

## 1. Problem statement and scope

Outpatient intake requires a structured set of attributes before a clinician review, yet
users provide that information incrementally, out of order, with omissions, errors and
mid-dialogue corrections. The system must therefore:

1. maintain a **stateful form** across turns (context carry),
2. **clarify missing fields** by selecting the next unanswered item,
3. **reject invalid input** with an actionable hint rather than storing it,
4. accept and **apply corrections** to previously recorded values, and
5. emit an **actionable summary for review**, including a priority note for high severity
   and citations to the guidance consulted.

Phase I is scoped deliberately to the six course sessions covered to date (S1–S6). Later
sessions (L9–L16) are out of scope and are addressed in Phase II, which extends **this
project in this same repository**. The agent is coursework software, not a medical device;
it provides no clinical advice.

---

## 2. Assessment alignment

The build is organised directly against the published marking scheme. Every criterion
maps to a concrete, inspectable artifact in this repository.

| Rubric criterion | Marks | Addressed by |
|---|---|---|
| Problem definition and use cases | 1 | §1; five use cases (UC1–UC5) in `tests/scenarios.py`; technical report §1 |
| Architecture and technology decisions | 2 | §3 below; `docs/architecture.png`, `docs/pipeline.png`; report architecture and decision tables |
| Core conversational implementation | 4 | §3–§5; `intake/`, `nlu/`, `dialogue/`, `retrieval/`, `generation/`, `app/` |
| Testing and evidence | 1 | §6; `tests/test_all.py`, `docs/test_results.md`, `docs/test_results.json`, `docs/transcripts/` |
| Individual contribution and video demonstration | 2 | §3 module-ownership matrix; report contribution matrix; team Microsoft Stream recording |
| **Total** | **10** | |

The report, repository, commits and video are derived from the same source code and the same
scenario set, so the four artifacts remain mutually consistent as required by the brief.

---

## 3. System design

### 3.1 Architecture

A single facade, `IntakeService.turn()`, is exposed through three thin adapters (CLI,
Flask web UI and JSON API). All three therefore produce byte-identical transcripts; no
dialogue logic is duplicated in the adapters. The request path is:

```
user utterance
    │
    ▼
nlu         7-intent classification and multi-slot extraction against a published
            JSON-Schema tool contract; context-aware correction target inference
    │
    ▼
intake      pure validators + conservative PII guard; normalisation (e.g. "2 wks" →
            "2 weeks"); rejection with a field-specific hint
    │
    ▼
dialogue    ConversationState (form / history / events / retry_counts / phase /
            corrections); finite-state policy for clarify, correct, confirm, cancel,
            help, greet and unknown; bounded re-asks (MAX_RETRIES = 3)
    │
    ▼
retrieval   TF-IDF cosine ranking over 8 synthetic clinic-guide documents (G1–G8);
            top-2 hits with citable identifiers
    │
    ▼
generation  template NLG: next prompt, progress meter, reviewable summary,
            severity >= 8 triage flag, cited guide notes
```

![High-level architecture](docs/architecture.png)

*Figure 1 — High-level architecture and module boundaries.*

![User-to-response pipeline](docs/pipeline.png)

*Figure 2 — User-to-response pipeline and data flow.*

### 3.2 Module ownership

Each of the four members owns a substantive technical module, as required by the
individual-contribution criterion. Group identification, registration numbers, video
timestamps and commit references are recorded in the report's contribution matrix.

| Member | Modules | Responsibility |
|---|---|---|
| 1 | `intake/` | `form_schema.py` — single source of truth for 7 `FieldSpec` entries (5 required, 2 optional safety fields) and `json_schema()`; `validators.py` — pure validation functions and PII guard |
| 2 | `nlu/` | `parser.py` — 7 intents, multi-slot extraction, `parse_with_context()`, `infer_field()`, published JSON-Schema tool contract |
| 3 | `dialogue/` | `state.py` — `ConversationState`, `DialogueManager` FSM, clarify/correct/confirm policy, bounded re-asks, correction log |
| 4 | `retrieval/`, `generation/`, `app/`, `tests/` | cited TF-IDF retriever, template responder and summary, three adapters over `IntakeService`, pytest suite and evidence generators |

### 3.3 Alignment with covered course sessions

| Session | Topic | Realisation in this build |
|---|---|---|
| S1 | Foundations, agent action loop | Per-turn perceive → decide → act cycle in `DialogueManager.handle()` |
| S2 | LLM foundations, schema, validation, fallback, intents | 7 named intents; JSON-Schema field contract; validation with bounded fallback and explicit unknown handling |
| S3 | Architecture, context, state, memory | `form` (semantic), `history` (working), `events` (episodic), plus `retry_counts`, `phase`, `corrections` |
| S4 | Tool integration, function calling, JSON Schema | `json_schema()` publishes the `record_intake_field` contract; adapters act as callers of the facade |
| S5 | Memory mechanisms | Explicit separation of state types; in-place correction of stored values with an auditable event log |
| S6 | Embeddings, vector databases, retrieval, RAG | `query → ranked documents` interface realised as TF-IDF cosine retrieval over synthetic guidance, with citations in the summary |

Phase I uses deterministic stand-ins for learned components by design. This satisfies the
reproducibility requirement and provides a stable `parse()` / `retrieve()` boundary that
Phase II can replace with an LLM function-calling extractor and a vector store without
changing the dialogue policy.

---

## 4. Repository layout

```
patient-intake-assistant-submission/
├── README.md                  this document
├── requirements.txt           pinned dependencies (Flask 3.1.3, pytest 9.2.0)
├── .env.example               placeholder-only configuration, no secrets
├── .gitignore
├── intake/                    form schema, validators, PII guard
├── nlu/                       intent classification and slot extraction
├── dialogue/                  state machine, memory, clarification policy
├── retrieval/                  synthetic clinic guide + TF-IDF retriever
├── generation/                 reply and summary templates
├── app/
│   ├── service.py             IntakeService facade
│   ├── cli.py                  interactive CLI and scenario runner
│   ├── web.py                 Flask web UI and JSON API
│   └── templates/index.html
├── tests/
│   ├── test_all.py             24 pytest tests
│   ├── scenarios.py            5 use cases + 2 negative/edge scenarios
│   └── make_evidence.py         regenerates transcripts and test results
├── docs/
│   ├── technical_report.pdf    12-page technical report
│   ├── architecture.png        Figure 1
│   ├── pipeline.png            Figure 2
│   ├── test_results.md / .json
│   └── transcripts/            7 conversation transcripts
└── screenshots/               5 browser captures used as report evidence
```

The repository is intentionally limited to deliverables. Authoring aids (report and
diagram generators, the capture script, the DOCX source and the video script) are held
outside the submission. The video script is maintained by the team locally and is not
part of this repository.

---

## 5. Reproduction and operation

### 5.1 Environment

Python **3.11+** (developed and verified on **3.13.5**). The CLI and the entire core are
standard-library only; `Flask` is needed solely for the optional web interface and
`pytest` for the test suite.

```bash
cd patient-intake-assistant-submission
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Configuration is optional. `.env.example` contains placeholder values only (`PORT`,
`BASE_URL`); the application runs with built-in defaults if no `.env` exists. A real
`.env` is excluded by `.gitignore` and must never be committed. Consistent with
assignment section 3, the project uses **only authorised or synthetic data** — patient
references are synthetic tokens of the form `PT-####`.

### 5.2 Interfaces

```bash
# Interactive CLI (primary demonstration)
python -m app.cli

# Deterministic scenario replay — no typing required
python -m app.cli --list-scenarios
python -m app.cli --scenario basic          # UC1 context carry, full intake
python -m app.cli --scenario multi_field     # UC2 several fields in one utterance
python -m app.cli --scenario invalid        # UC3 invalid input, hint, recovery
python -m app.cli --scenario correction     # UC4 mid-dialogue correction
python -m app.cli --scenario review_high    # UC5 severity triage + citations

# Optional web UI at http://127.0.0.1:5000/
python -m app.web
```

In-CLI commands: `help`, `state` (dump memory), `transcript`, `start` (fresh form),
`cancel`, `exit`.

JSON API endpoints (with the web server running):

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/session` | create a session |
| `POST` | `/api/turn` | submit `{"session_id", "text"}` |
| `GET` | `/api/schema` | published NLU JSON-Schema contract |
| `GET` | `/api/fields` | field specifications |
| `GET` | `/api/transcript/<id>` | recorded transcript |

```bash
curl -X POST http://127.0.0.1:5000/api/session
curl -X POST http://127.0.0.1:5000/api/turn \
     -H "Content-Type: application/json" \
     -d '{"session_id":1,"text":"PT-1042"}'
curl http://127.0.0.1:5000/api/schema
```

### 5.3 Tests and evidence

```bash
python -m pytest -v             # 24 unit and scenario tests
python -m tests.make_evidence    # regenerates docs/transcripts/ and docs/test_results.*
```

`make_evidence.py` compares each scenario's declared expectations with the observed
outcomes; it is the single source of the measured results quoted below and in the report.

---

## 6. Verification evidence

All results below were reproduced locally from a clean checkout.

| Check | Result | Artifact |
|---|---|---|
| Unit and scenario test suite | **24/24 passed** | `tests/test_all.py` |
| Expected-versus-actual scenario checks | **7 scenarios, 35/35 PASS** | `docs/test_results.md`, `docs/test_results.json` |
| Determinism | repeated `run_all()` transcripts byte-identical | `docs/transcripts/` |
| Conversation transcripts | 7 (UC1–UC5 plus NEG1/NEG2) | `docs/transcripts/*.txt` |
| Negative and edge behaviour | PII refusal; unknown input and cancellation handled | `neg_pii`, `neg_unknown_cancel` |
| Live API walkthrough | session → turn → schema → complete UC1 to `done` | `app/web.py` |
| Browser evidence | 5 captured screens | `screenshots/*.png` |
| Architecture figures | 2 | `docs/architecture.png`, `docs/pipeline.png` |
| Technical report | 12 pages, BITS-Pilani-inspired palette | `docs/technical_report.pdf` |

The measured outcomes reported by `make_evidence.py` cover field-completion rate,
slot-extraction correctness, invalid-input rejection, correction application,
clarification coverage, fallback safety and test pass rate; the definitions and
measurement procedure are documented in the report's evaluation section.

---

## 7. Data, privacy, reproducibility and limitations

**Data and privacy.** All patient identifiers are synthetic `PT-####` tokens. A
conservative validator rejects inputs resembling real emails, phone numbers,
government identifiers or personal names before they can enter the form. No PII is
stored or transmitted, there are no outbound network calls, and no API keys are
required or present in `.env.example`.

**Reproducibility.** Every stage of the pipeline is a deterministic Python function: no
model, sampling, temperature, embedding service, inference framework, quantisation,
batch size or GPU is involved. Consequently the same utterance sequence always yields
the same transcript and summary. Dependencies are pinned in `requirements.txt`, and
the measurement procedure is fixed in `tests/make_evidence.py`. Fields that would
normally describe a learned model (model identifier, inference framework, batch size,
quantisation, GPU) are therefore reported as *not applicable*, not omitted.

**Limitations (Phase I boundaries).** Slot extraction uses a fixed keyword vocabulary
and does not support free-form paraphrasing; retrieval is a small TF-IDF index over a
synthetic corpus rather than a production vector database; sessions are in-memory and
lost on restart; responses are template-generated; input is English-only; and no clinical
validation has been performed. These are declared honestly rather than hidden. Phase II
will extend the **same repository** with an LLM function-calling extractor behind the
existing `parse()` interface, a real vector store, persistent state, and the L9–L16
planning, security, AgentOps and governance topics, together with held-out paraphrase
and guardrail evaluations.

---

## 8. Deliverables and submission index

| Deliverable | Location |
|---|---|
| D1 — Problem definition and five use cases | §1; `tests/scenarios.py`; technical report §1 |
| D2 — Annotated architecture and technology decisions | §3; `docs/architecture.png`, `docs/pipeline.png`; technical report |
| D3 — Runnable code, startup instructions, five transcripts | §4–§5; `docs/transcripts/` |
| D4 — Tests (>=7), two negative/edge cases, limitations | §6–§7; `tests/`; `docs/test_results.md`; technical report |
| D5 — Four-member contribution matrix | technical report (identification fields completed by the team) |
| Technical report (PDF) | `docs/technical_report.pdf` |
| Microsoft Stream video (12–20 min, four presenters) | recorded by the team; script held locally, not in this repository |
| Configuration template, dependency file, README | repository root |
| Phase I tag `assignment-1` | git tag marking this submission |

The report's blank group-identification fields, the repository URL and the Stream link are
completed by the team at submission time so that the report, repository, commits and video
agree. The repository is private; faculty access is granted through GitHub collaborators.

---

*Phase I verified locally: 24/24 tests, 35/35 scenario checks. Thumbs up.*

---

## Acknowledgement of AI assistance

Generative AI tooling was used judiciously in this project, primarily for code
scaffolding, editorial refinement of documentation, and exploring alternative
formulations. It was not used to make architectural or safety decisions, to construct the
synthetic data, to generate the reported measurements, or to stand in for any member's
understanding of the work. All logic, validation rules, tests, transcripts, screenshots
and results in this repository were reviewed, executed, and can be explained and
reproduced by the team, consistent with the assessment requirement that each member
account for the work they claim. No personal or real patient data was disclosed to any
external service; the delivered system is fully offline and deterministic, with no model
in the inference path. This acknowledgement is placed as the closing note of the document, as required.
