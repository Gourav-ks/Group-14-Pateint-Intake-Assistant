# -*- coding: utf-8 -*-
"""Member 4 module: lightweight retrieval over a synthetic clinic guide.

Course alignment (Session 6 - Embeddings, Vector Databases & Retrieval):
The classic retrieval pipeline is `encode -> index -> similarity -> rank`. A full
embedding model / vector DB is intentionally NOT used in Phase I because the
brief requires a reproducible, offline, no-dependency implementation. Instead
we use a transparent TF-IDF + cosine-similarity retriever over a tiny mock
document set - the same `query -> ranked docs` interface an embedding store
would expose, so it can be swapped for FAISS/Chroma in Phase II behind the same
`retrieve()` function. The trade-off is documented in the report.

Synthetic data only; no clinical advice is implied. The assistant cites the
guide entries it used (D: "produce an outcome the user can act on").
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

from generation.responder import format_citation


@dataclass(frozen=True)
class GuideDoc:
    doc_id: str
    title: str
    body: str
    tags: Tuple[str, ...]


# Mock "clinic intake preparation guide" - entirely synthetic, authored for
# this assignment. Each entry is citable by a stable ID (G1..G8).
GUIDE: Tuple[GuideDoc, ...] = (
    GuideDoc("G1", "What to bring to your visit",
             "Bring a photo ID, your insurance or visit reference token, a list "
             "of current medications, and any relevant prior reports. Arrive 15 "
             "minutes early for check-in.",
             ("bring", "documents", "check-in", "prepare", "id", "arrive")),
    GuideDoc("G2", "Reporting your symptoms",
             "Describe the main symptom, when it started, and how severe it is on "
             "a 1-10 scale. Mention anything that makes it better or worse.",
             ("symptoms", "severity", "duration", "describe", "pain")),
    GuideDoc("G3", "Allergy and medication safety",
             "Always report known allergies and current medications, including "
             "over-the-counter ones. This helps avoid unsafe prescriptions.",
             ("allergy", "allergies", "medication", "medicines", "safety", "prescription")),
    GuideDoc("G4", "Severe symptom escalation",
             "For severity 8-10 or emergency symptoms such as chest pain or "
             "difficulty breathing, the intake is flagged for urgent triage "
             "rather than a routine queue.",
             ("severe", "urgent", "triage", "emergency", "chest pain", "8", "9", "10")),
    GuideDoc("G5", "After your summary is confirmed",
             "A clinician reviews the finalised intake summary before the visit. "
             "Nothing is submitted to any external system in this demo.",
             ("summary", "review", "confirm", "clinician", "next")),
    GuideDoc("G6", "Correcting a recorded detail",
             "You can change any recorded value at any time, for example by "
             "saying 'actually my age is 35'. The summary is re-generated.",
             ("correction", "change", "wrong", "update", "edit")),
    GuideDoc("G7", "Privacy and synthetic data",
             "This system uses synthetic patient tokens only. Never enter real "
             "names, contact details, or government identifiers in a demo.",
             ("privacy", "pii", "synthetic", "data", "token")),
    GuideDoc("G8", "Follow-up and referral",
             "Depending on the reason for visit, the clinic may suggest a "
             "general medicine consultation or a specialist referral.",
             ("follow-up", "referral", "specialist", "reason", "visit")),
)

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"a", "an", "the", "is", "are", "to", "of", "for", "and", "or",
         "i", "my", "it", "this", "that", "in", "on", "with", "do", "you",
         "be", "was", "what", "how", "about", "your", "we", "me"}


def _tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def _doc_text(d: GuideDoc) -> str:
    return (d.title + " " + d.title + " " + d.body + " " +
            " ".join(d.tags) + " " + " ".join(d.tags))


def _build_index(docs: Tuple[GuideDoc, ...]):
    """Return (idf, doc_vectors) - a minimal, deterministic TF-IDF index."""
    tokenised = [_tokenize(_doc_text(d)) for d in docs]
    df: Counter = Counter()
    for toks in tokenised:
        df.update(set(toks))
    n = len(docs)
    idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
    vectors: List[Dict[str, float]] = []
    for toks in tokenised:
        tf = Counter(toks)
        vec = {t: (1 + math.log(c)) * idf[t] for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
        vectors.append({t: x / norm for t, x in vec.items()})
    return idf, vectors


_INDEX: Tuple[Dict[str, float], List[Dict[str, float]]] = _build_index(GUIDE)


@dataclass
class Hit:
    doc_id: str
    title: str
    snippet: str
    score: float
    citation: str


def retrieve(query: str, top_k: int = 2) -> List[Hit]:
    """Rank guide docs by TF-IDF cosine similarity to `query`.

    This is the `retrieve()` interface that an embedding/vector DB would also
    satisfy (Session 6). Deterministic and dependency-free.
    """
    idf, vectors = _INDEX
    qtf = Counter(_tokenize(query))
    qvec = {t: (1 + math.log(c)) * idf.get(t, 1.0) for t, c in qtf.items()}
    qnorm = math.sqrt(sum(x * x for x in qvec.values())) or 1.0
    qvec = {t: x / qnorm for t, x in qvec.items()}
    scored: List[Tuple[float, int]] = []
    for i, dv in enumerate(vectors):
        dot = sum(qvec[t] * dv.get(t, 0.0) for t in qvec)
        scored.append((dot, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    hits: List[Hit] = []
    for score, i in scored[:top_k]:
        if score <= 0:
            continue
        d = GUIDE[i]
        hits.append(Hit(d.doc_id, d.title, d.body, round(float(score), 4),
                        format_citation(d.doc_id, d.title)))
    return hits
