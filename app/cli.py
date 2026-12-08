# -*- coding: utf-8 -*-
"""Command-line interface - primary demonstration interface.

Run:  python -m app.cli
      python -m app.cli --scenario basic      (non-interactive transcript)
      python -m app.cli --list-scenarios
"""
from __future__ import annotations

import argparse
import sys

from app.service import IntakeService
from tests.scenarios import SCENARIOS, run_scenario


def interactive() -> None:
    svc = IntakeService()
    sid = svc.new_session()
    g = svc.greeting(sid)
    print(g.reply)
    while True:
        try:
            user = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nExiting. Goodbye.")
            break
        low = user.lower()
        if low in ("quit", "exit", "q"):
            print("Goodbye.")
            break
        if low == "start":
            sid = svc.new_session()
            print(svc.greeting(sid).reply)
            continue
        if low == "state":
            import json
            print(json.dumps(svc.snapshot(sid), indent=2, default=str))
            continue
        if low == "transcript":
            print(svc.export_transcript(sid))
            continue
        resp = svc.turn(sid, user)
        print("\nAssistant [%s | %s filled | phase=%s]> %s" %
              (resp.progress, resp.progress, resp.phase, resp.reply))
        if resp.summary:
            pass
        if resp.phase in ("done", "cancelled"):
            # allow a fresh start
            pass


def show_scenario(name: str) -> None:
    if name not in SCENARIOS:
        print("Unknown scenario '%s'. Available: %s" %
              (name, ", ".join(SCENARIOS)))
        sys.exit(2)
    out = run_scenario(name)
    print(out["transcript"])
    print("\n" + "=" * 62)
    print("SCENARIO RESULT")
    print("=" * 62)
    import json
    print(json.dumps({k: v for k, v in out.items() if k != "transcript"},
                     indent=2, default=str))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Patient Intake Assistant (demo)")
    ap.add_argument("--scenario", metavar="NAME",
                    help="run a named scenario non-interactively and print its transcript")
    ap.add_argument("--list-scenarios", action="store_true",
                    help="list available demo scenarios")
    args = ap.parse_args(argv)
    if args.list_scenarios:
        for k, v in SCENARIOS.items():
            print("%-22s %s" % (k, v["description"]))
    elif args.scenario:
        show_scenario(args.scenario)
    else:
        interactive()


if __name__ == "__main__":
    main()
