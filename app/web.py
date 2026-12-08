# -*- coding: utf-8 -*-
"""Flask web UI + JSON API (D3: 'running interface or callable API').

Run:  python -m app.web        then open http://127.0.0.1:5000/

Routes:
  GET  /                     -> chat UI
  POST /api/session          -> {"session_id": ...}  (new session + greeting)
  POST /api/turn             -> {"session_id", "text"} -> JSON Response
  GET  /api/transcript/<id>  -> plain-text transcript (evidence export)
  GET  /api/schema            -> the published NLU JSON-Schema contract

The API returns the same Response object the CLI uses, which is why the README
can claim one pipeline behind three adapters.
"""
from __future__ import annotations

import os
from flask import Flask, jsonify, request, render_template, Response as FResponse

from app.service import IntakeService
from nlu.parser import tool_contract
from intake.form_schema import FIELDS

SERVICE = IntakeService()

app = Flask(__name__, template_folder="templates")


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/session")
def api_new_session():
    sid = SERVICE.new_session()
    g = SERVICE.greeting(sid)
    return jsonify({"session_id": sid, "greeting": g.reply,
                    "progress": g.progress, "phase": g.phase,
                    "pending_field": g.pending_field})


@app.post("/api/turn")
def api_turn():
    data = request.get_json(force=True, silent=True) or {}
    sid = data.get("session_id")
    text = (data.get("text") or "").strip()
    if sid is None:
        return jsonify({"error": "session_id is required"}), 400
    try:
        r = SERVICE.turn(int(sid), text)
    except KeyError as e:
        return jsonify({"error": str(e)}), 404
    return jsonify({
        "session_id": r.session_id, "reply": r.reply, "phase": r.phase,
        "progress": r.progress, "filled": r.filled, "total": r.total,
        "pending_field": r.pending_field, "form": r.form,
        "accepted": r.accepted, "rejected": r.rejected,
        "events": r.events,
        "summary": (r.summary or {}),
    })


@app.get("/api/transcript/<int:sid>")
def api_transcript(sid: int):
    try:
        txt = SERVICE.export_transcript(sid)
    except KeyError as e:
        return str(e), 404
    return FResponse(txt, mimetype="text/plain")


@app.get("/api/schema")
def api_schema():
    return jsonify(tool_contract())


@app.get("/api/fields")
def api_fields():
    return jsonify([{"name": f.name, "label": f.label, "required": f.required,
                     "prompt": f.prompt, "hint": f.hint, "kind": f.kind}
                    for f in FIELDS])


def main() -> None:
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
