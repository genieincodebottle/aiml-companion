"""Operator CLI for the demo. Every command that writes to AWS is run by YOU, with your own credentials.

    python scripts/mas.py bootstrap   # once: a CDK toolkit of the demo's own (qualifier masdemo), not shared with prod
    python scripts/mas.py deploy      # all six stacks, then refresh .mas-outputs.json
    python scripts/mas.py users       # create demo-alice and demo-bob (password from MAS_DEMO_PASSWORD)
    python scripts/mas.py ingest      # index data/kb into the Knowledge Base, wait for it
    python scripts/mas.py seed        # reset the demo orders and refunds
    python scripts/mas.py evals       # golden + red-team gates
    python scripts/mas.py chat --user demo-alice
    python scripts/mas.py pause       # destroy Observability, Agents, Tools (the parts with hourly or idle cost)
    python scripts/mas.py resume      # bring them back
    python scripts/mas.py status      # read-only: stack states, runtime states
    python scripts/mas.py logs [h]    # read-only: agent errors from the last h hours (default 1)
    python scripts/mas.py destroy     # remove everything (asks you to type the prefix)

Extra cdk arguments go after `--`, e.g. `python scripts/mas.py deploy -- -c alertEmail=you@example.com`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / ".mas-outputs.json"
PREFIX = os.environ.get("MAS_PREFIX", "mas")
P = PREFIX.capitalize()
KEEP = [f"{P}Foundation", f"{P}Data", f"{P}Model"]
PAUSABLE = [f"{P}Tools", f"{P}Agents", f"{P}Observability"]
DEMO_USERS = ("demo-alice", "demo-bob")

sys.path.insert(0, str(ROOT / "client"))


def _cdk(*args: str) -> None:
    exe = shutil.which("cdk") or shutil.which("cdk.cmd")
    cmd = [exe] if exe else [shutil.which("npx") or "npx", "-y", "aws-cdk@2"]
    full = [*cmd, *args, "-c", f"prefix={PREFIX}"]
    print("+", " ".join(full), flush=True)
    subprocess.run(full, cwd=ROOT, check=True)


def _deploy(stacks: list[str], extra: list[str]) -> None:
    """cdk writes only the stacks it deployed into --outputs-file, so merge into the existing file."""
    tmp = ROOT / "cdk.out" / "outputs-latest.json"
    tmp.parent.mkdir(exist_ok=True)
    _cdk("deploy", *stacks, "--outputs-file", str(tmp), *extra)
    merged = json.loads(OUTPUTS.read_text()) if OUTPUTS.exists() else {}
    merged.update(json.loads(tmp.read_text()))
    OUTPUTS.write_text(json.dumps(merged, indent=2))
    print(f"outputs -> {OUTPUTS.name}")


def _outputs() -> dict:
    from mas_client import outputs
    return outputs()


def cmd_bootstrap(a) -> None:
    import boto3
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    account = boto3.client("sts").get_caller_identity()["Account"]
    _cdk("bootstrap", f"aws://{account}/{region}", "--qualifier", "masdemo", "--toolkit-stack-name", "MasCDKToolkit",
         "--tags", "Project=mas-demo", *a.extra)


def cmd_deploy(a) -> None:
    _deploy(["--all"], a.extra)
    print("\nNext: users, ingest, seed, evals (see docs/RUNBOOK.md).")


def cmd_resume(a) -> None:
    _deploy(PAUSABLE, a.extra)


def cmd_pause(a) -> None:
    _cdk("destroy", *reversed(PAUSABLE), "--force", *a.extra)
    if OUTPUTS.exists():
        merged = json.loads(OUTPUTS.read_text())
        OUTPUTS.write_text(json.dumps({k: v for k, v in merged.items() if k not in PAUSABLE}, indent=2))
    print("Paused. Kept: identity, KMS key, tables, Knowledge Base, guardrail, prompts, config. `resume` to bring agents back.")


def cmd_destroy(a) -> None:
    if input(f"This deletes every {PREFIX} demo resource, data included. Type '{PREFIX}' to go on: ").strip() != PREFIX:
        raise SystemExit("Not confirmed; nothing deleted.")
    _cdk("destroy", "--all", "--force", *a.extra)
    OUTPUTS.unlink(missing_ok=True)
    print("Stacks gone. The MasCDKToolkit stack (asset bucket + image repo) stays; docs/RUNBOOK.md shows how to remove it.")


def cmd_users(a) -> None:
    import boto3
    pw = os.environ.get("MAS_DEMO_PASSWORD")
    if not pw or len(pw) < 12:
        raise SystemExit("Set MAS_DEMO_PASSWORD (12+ chars, with a digit and a symbol) first. It is never written to disk.")
    o = _outputs()
    idp = boto3.client("cognito-idp", region_name=o["Region"])
    for u in DEMO_USERS:
        try:
            idp.admin_create_user(UserPoolId=o["UserPoolId"], Username=u, MessageAction="SUPPRESS")
            print(f"created {u}")
        except idp.exceptions.UsernameExistsException:
            print(f"{u} exists")
        idp.admin_set_user_password(UserPoolId=o["UserPoolId"], Username=u, Password=pw, Permanent=True)


def cmd_ingest(a) -> None:
    import boto3
    o = _outputs()
    ba = boto3.client("bedrock-agent", region_name=o["Region"])
    job = ba.start_ingestion_job(knowledgeBaseId=o["KbId"], dataSourceId=o["DataSourceId"])["ingestionJob"]
    print("ingestion", job["ingestionJobId"], flush=True)
    while job["status"] in ("STARTING", "IN_PROGRESS"):
        time.sleep(5)
        job = ba.get_ingestion_job(knowledgeBaseId=o["KbId"], dataSourceId=o["DataSourceId"],
                                   ingestionJobId=job["ingestionJobId"])["ingestionJob"]
    print(job["status"], json.dumps(job.get("statistics", {})))
    if job["status"] != "COMPLETE":
        raise SystemExit(job.get("failureReasons"))


def _run(script: str, extra: list[str]) -> None:
    subprocess.run([sys.executable, str(ROOT / script), *extra], cwd=ROOT, check=True)


def cmd_seed(a) -> None:
    _run("scripts/seed.py", a.extra)


def cmd_evals(a) -> None:
    _run("evals/run_evals.py", a.extra)


def cmd_chat(a) -> None:
    _run("client/chat.py", a.extra)


def cmd_status(a) -> None:
    """Read-only."""
    import boto3
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    cfn = boto3.client("cloudformation", region_name=region)
    for name in KEEP + PAUSABLE:
        try:
            st = cfn.describe_stacks(StackName=name)["Stacks"][0]["StackStatus"]
        except cfn.exceptions.ClientError:
            st = "not deployed"
        print(f"{name:<20} {st}")
    try:
        ctl = boto3.client("bedrock-agentcore-control", region_name=region)
        for rt in ctl.list_agent_runtimes().get("agentRuntimes", []):
            if rt["agentRuntimeName"].startswith(f"{PREFIX}_"):
                print(f"runtime {rt['agentRuntimeName']:<20} {rt['status']}")
    except Exception as e:  # older boto3 or no permission: stack states above are enough
        print(f"(runtimes not listed: {e.__class__.__name__})")


def cmd_logs(a) -> None:
    """Read-only: recent errors from every agent runtime, written to evals/reports/agent-errors-<time>.txt (UTF-8)."""
    import boto3
    hours = float(a.extra[0]) if a.extra else 1.0
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    logs = boto3.client("logs", region_name=region)
    since = int((time.time() - hours * 3600) * 1000)
    out: list[str] = []
    groups = logs.describe_log_groups(logGroupNamePrefix=f"/aws/bedrock-agentcore/runtimes/{PREFIX}_")["logGroups"]
    for g in groups:
        name = g["logGroupName"]
        kw = {"logGroupName": name, "startTime": since, "filterPattern": '?"failed in session" ?Traceback ?ERROR'}
        events = []
        for page in logs.get_paginator("filter_log_events").paginate(**kw, PaginationConfig={"MaxItems": 20}):
            events += page["events"]
        if events:
            out.append(f"===== {name.rsplit('/', 1)[-1]} ({len(events)} events) =====")
            out += [f"[{time.strftime('%H:%M:%S', time.gmtime(e['timestamp'] / 1000))}Z] {e['message']}" for e in events]
    text = "\n".join(out) or f"No errors in the last {hours:g} h."
    path = ROOT / "evals" / "reports" / f"agent-errors-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text.encode("ascii", "replace").decode("ascii")[-12000:])  # Windows consoles choke on box-drawing chars
    print(f"\nfull text: {path}")


def main() -> None:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["bootstrap", "deploy", "resume", "pause", "destroy", "users", "ingest", "seed",
                                        "evals", "chat", "status", "logs"])
    a, unknown = ap.parse_known_args(argv)
    a.extra = unknown + extra  # e.g. `chat --user demo-bob` passes straight through
    try:
        globals()[f"cmd_{a.command}"](a)
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"{a.command} failed (exit {e.returncode}); the error is above.") from None


if __name__ == "__main__":
    main()
