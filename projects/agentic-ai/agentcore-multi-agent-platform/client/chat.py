"""Interactive chat with the deployed supervisor.

    MAS_DEMO_PASSWORD=... python client/chat.py --user demo-alice
"""
from __future__ import annotations

import argparse
import uuid

from mas_client import invoke, sign_in


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="demo-alice", choices=["demo-alice", "demo-bob"])
    ap.add_argument("--show-trace", action="store_true", help="print tool calls and guardrail actions")
    a = ap.parse_args()

    token = sign_in(a.user)
    session = f"chat-{a.user}-{uuid.uuid4()}"
    print(f"Signed in as {a.user}. Session {session}. Empty line to quit.\n")
    while True:
        try:
            q = input("you> ").strip()
        except EOFError:
            break
        if not q:
            break
        out = invoke(token, q, session_id=session)
        print(f"\nagent> {out.get('answer', out)}\n")
        if a.show_trace:
            if out.get("error_type"):
                print(f"  error {out['error_type']}  (details: python scripts/mas.py logs)")
            for call in out.get("tool_calls", []):
                print(f"  tool  {call.get('agent')}: {call.get('tool')} -> {call.get('status')}")
            for g in out.get("guardrail", []):
                print(f"  guard {g}")
            print(f"  cost  ~${out.get('usage', {}).get('cost_usd', 0):.4f}  turns {out.get('usage', {}).get('turns')}\n")


if __name__ == "__main__":
    main()
