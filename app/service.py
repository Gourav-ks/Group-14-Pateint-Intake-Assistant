# -*- coding: utf-8 -*-
"""Application service facade - the single callable API of the system.

Both the CLI and the browser UI call `IntakeService.turn()`. This keeps the
transport layer thin (D3: "running interface or callable API") and guarantees
that all adapters exercise exactly the same pipeline, so a transcript captured
in the CLI is reproducible via the API and in the web UI.

Pipeline (matches docs/architecture.png, annotated in the technical report):
  user text -> NLU (intent + slots) -> validators -> dialogue state / memory
            -> retrieval (clinic guide) -> NLG summary -> Response
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from dialogue.state import DialogueManager, ConversationState, Response


class IntakeService:
    """Owns a small session registry; all state is in-memory (Session 5)."""

    def __init__(self, dm: Optional[DialogueManager] = None):
        self.dm = dm or DialogueManager()
        self._sessions: Dict[int, ConversationState] = {}

    # -- session lifecycle -------------------------------------------------
    def new_session(self) -> int:
        st = self.dm.new_session()
        self._sessions[st.session_id] = st
        return st.session_id

    def greeting(self, session_id: int) -> Response:
        st = self._require(session_id)
        return self.dm.greeting(st)

    def turn(self, session_id: int, text: str) -> Response:
        st = self._require(session_id)
        return self.dm.handle(st, text)

    def snapshot(self, session_id: int) -> Dict[str, Any]:
        return self._require(session_id).to_dict()

    def export_transcript(self, session_id: int) -> str:
        st = self._require(session_id)
        lines = ["Patient Intake Assistant - session %d transcript" % st.session_id,
                 "=" * 60]
        for h in st.history:
            tag = "USER" if h["speaker"] == "user" else "ASSISTANT"
            lines.append("%s: %s" % (tag, h["text"]))
        return "\n".join(lines)

    def _require(self, session_id: int) -> ConversationState:
        if session_id not in self._sessions:
            raise KeyError("Unknown session_id %r" % session_id)
        return self._sessions[session_id]

    # -- convenience for the batch/scenario runner ---------------------------
    def run_script(self, turns) -> "list":
        """Run a list of user turns, returning [(user, Response), ...]."""
        sid = self.new_session()
        out = []
        for t in turns:
            out.append((t, self.turn(sid, t)))
        return out
