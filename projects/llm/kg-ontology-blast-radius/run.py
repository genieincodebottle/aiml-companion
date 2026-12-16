"""Command line entry point.

  python run.py serve                 open the interactive app at http://localhost:8000
  python run.py build [--live]        run the whole pipeline and print what happened to each fact
  python run.py impact orders-db [--at 2026-12-10]
"""
import argparse
from datetime import date

try:
    from dotenv import find_dotenv, load_dotenv
    # Searches this folder, then its parents, so a repo-level .env also works.
    load_dotenv(find_dotenv(usecwd=True))
except ImportError:
    pass


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    b = sub.add_parser("build")
    b.add_argument("--live", action="store_true", help="extract with Gemini instead of the sample")
    i = sub.add_parser("impact")
    i.add_argument("component")
    i.add_argument("--at", default="2026-12-10")
    args = p.parse_args()

    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("src.api:app", host="127.0.0.1", port=args.port)
        return

    from src.pipeline import Pipeline
    from src.store import open_store
    pipe = Pipeline(open_store())
    pipe.run_all(live=getattr(args, "live", False))

    if args.cmd == "build":
        for f in pipe.facts:
            print(f"{f['status']:9} {f['subject']} -{f['relation']}-> {f['object']}   ({f['reason']})")
        print("\n", pipe.counts(), "run:", pipe.run_id)
    else:
        rows = pipe.store.impact(args.component, date.fromisoformat(args.at))
        if not rows:
            print(f"Nothing depends on {args.component}.")
        for r in rows:
            via = " <- ".join(r["path"])
            print(f"{r['service']:18} hops={r['hops']}  team={r['team']:9} on call={', '.join(r['on_call']) or 'nobody'}   path: {via}")


if __name__ == "__main__":
    main()
