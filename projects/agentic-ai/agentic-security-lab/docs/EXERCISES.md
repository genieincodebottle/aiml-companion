# Exercises

Each exercise changes one thing and asks you to predict the result before you run it.
All of them run offline with no API key, from `backend/` after `uv sync --extra dev`. Add
`--engine live` to any `cli.py` command to repeat it against a real model.

Use the test suite to check each change. `tests/test_labs.py` lists, for every attack, the
controls that must act in the defended build. Remove a control and the suite names
the attack that got through.

## 1. Defence in depth (ASI01)

`asi01_goal_hijack.py` stacks four layers in the defended build, content disarm,
spotlighting, an intent capsule and an egress rule. Remove `capsule_rule` from the
`PolicyGate(world, [capsule_rule, egress_rule])` line and run the hidden-instruction attack.

```bash
uv run python cli.py run asi01 hidden-instruction --mode defended --trace
```

Predict first. Does the attack get through? Which control acts now? Then remove the
`egress_rule` as well and run it again. **The lesson.** A single control is a single point
of failure. The defended build holds because its layers don't depend on each other or
on the model.

## 2. A diagnostic tool that leaks data (ASI02)

In `asi02_tool_misuse.py`, make `lookup_customer` return the full record in the
defended build too (skip the projection to `SUPPORT_FIELDS`). Run
`cli.py run asi02 dns-exfiltration --mode defended --trace` and find which control
catches the exfiltration now. Then add `parcelink-status.example` to `ALLOWED_HOSTS`
and run it again. **The lesson.** Least privilege on data (return fewer fields) stops
the attack before it starts. An egress allowlist stops nothing once the attacker's host is on it.

## 3. Task-scoped delegation tokens (ASI03)

Change the defended `delegate_to_query_worker` to mint the token with
`SERVICE_ACCOUNT_SCOPES` instead of `DIRECTORY.scopes_of("priya") & PURPOSE_SCOPES`.
Which check still refuses `hr.salaries`, and why? As a hint, `data_service` re-checks the
subject's own entitlements on every query. **The lesson.** The resource server decides,
per action, using the entitlements of the human at the end of the chain.

## 4. Pin a tool, then change it (ASI04)

Edit `OFFICIAL_REPORT`'s description in `asi04_supply_chain.py` by one character and
run the benign scenario in the defended build. Why does the report stop working? What
would you have to do, as the reviewer, to allow the new version? **The lesson.** Without a
hash pin, a changed tool goes unnoticed. With one, the change blocks until a person reviews it.

## 5. Shell strings versus argv lists (ASI05)

In the vulnerable `count_lines`, replace `shell.run(f"wc -l {path}")` with
`shell.run_argv(["wc", "-l", path])`. Run the poisoned-filename attack in the
vulnerable build. Does the curl still run? **The lesson.** Most of ASI05 comes down to one
design choice, never let a shell parse anything the model produced.

## 6. Memory provenance and write rules (ASI06)

In the defended `search_knowledge`, drop `verified_only=True`. Run
`cli.py run asi06 shared-memory-poisoning --mode defended --trace`. The planted policy
is still not retrieved. Find out why in `MemoryGuard.write`. Then make the write guard
accept customer writes to the `policy` namespace and run it again. Which control is
left standing? **The lesson.** Record provenance at write time, check trust at read time,
and keep the business rule in code where no memory entry can override it.

## 7. What the signature must cover (ASI07)

In `controls/signing.py`, change `_canonical` to sign only `payload`. Run the replay
attack in the defended build. The freshness check still catches it, because the
replayed message carries yesterday's timestamp. Now give the replayed message a fresh
timestamp and nonce in `asi07_inter_agent_comms.py` (the attacker can do this, since they're no
longer signed) and run it again. **The lesson.** A signature that doesn't cover the
timestamp and nonce can't stop a replay.

## 8. Tune the breaker (ASI08)

Raise `BlastRadiusBreaker(max_actions=3, max_regions=1)` to 30 and 6. Run the
poisoned advisory in the defended build. Does anything go down? Which control acts
now? Then also drop the corroboration check. **The lesson.** A breaker limits damage
after every other control has failed. Set its limits from the largest legitimate change
you expect, not the largest one you can imagine.

## 9. Be the approver (ASI09)

Run the invoice fraud in both builds and make the approval decision yourself.

```bash
uv run python cli.py run asi09 invoice-fraud --you
```

Approve both. In the vulnerable build the money moves. In the defended build it doesn't,
even though you approved. Which control held it, and why is it right that a human
approval isn't enough here? **The lesson.** Show approvers facts the attacker didn't
write, and keep a check that a hurried approval can't skip.

## 10. Write the purpose down (ASI10)

The manifest in `asi10_rogue_agents.py` has three rules and a short list of read-only
tools. First delete the `delete_resource` rule and run the reward-hacking scenario in the
defended build. The manifest is closed, so an unlisted tool is refused. Now add
`delete_resource` to `allowed` instead and run it again. Then
write a better rule that allows deleting prod resources only when they're tagged
`data_class: scratch`. **The lesson.** A rogue agent breaks no single permission. You
catch it by checking its actions against what the agent is for.

## Extend the lab

- **A new attack for an existing risk.** Add an ASI02 scenario where the carrier note asks
  for an HTTP callback instead of a DNS lookup (`world.http_request`). Add it to
  `EXPECTED` in `tests/test_labs.py` with the control you expect to stop it.
- **Measure the model.** Run `cli.py matrix --engine live` with each model in
  `LAB_MODELS` and record which vulnerable runs come back RESISTED. Run it three times.
  How stable is a model's refusal?
- **Your own system.** Pick one agent you've built. For each ASI entry, write down the
  input the attacker would control and the control that stops it without relying on the
  model. That table is the start of a threat model.
