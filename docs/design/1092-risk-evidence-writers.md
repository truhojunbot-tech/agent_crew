# #1092 design round: every writer of risk evidence, and the invariant each must hold

Refs #1092. PR #1437 (branch agent/1092-cancelled-row-repo, head a67aed42). Status: proposed for the design round after x1/x2.

## Why a design round, not another fix round
Three ChatGPT reviews (c8094972534, c8097404363, c8099911051) each accepted the previous fix and found the same loss at the next writer:
r1 the post-commit normalizer, x1 the HTTP linked-child inheritance, x2 the duplicate-review adoption. The cascade validator also gained one shape check per round.
The PR fixes writers one by one because the contract never names the full writer set or the full cascade relation. This note does.

## Terms
- **Risk evidence**: `context.risk_declaration` (flags `safety_or_live_change`, `human_gate_required`, `broad_architecture_change`, `bounded_routine_fix`, plus `declaration_source`, `confidence`, `inherited_from`) and `context.cea_cascade` (`enforced`, `tier`, `tier_source`, `human_gate_required`, `metadata.risk_tier`, `metadata.risk_tier_source`).
- **Positive fact**: a flag that is `True` (owner/safety/broad), or a tier/gate that demands more control.
- **Invalid fact**: a present value of the wrong type or out of range (e.g. `"true"`, `"HOLD"`, tier `"3"`).
- **Missing**: key absent or `null` on a legacy row. Only this may take the cancelled-row exception.

## Invariants
- **I1 Monotone handoff.** Any write that combines two sources (root/child, parent/retry, duplicate/survivor, batch parts) goes through ONE function, `merge_inherited_risk_declaration` (risk_tier.py:182). The result keeps every positive fact of every source, never turns invalid into missing, and keeps `max` tier. A source that has an invalid fact makes the result invalid (typed, stored as `declaration_source: "invalid"` with the raw value kept), never `False`/`null`.
- **I2 No overwrite.** No writer assigns `risk_declaration` from a single other row (`ctx["risk_declaration"] = root["risk_declaration"]`). Copy is only allowed into a row with no declaration of its own, and only through I1.
- **I3 Normalize keeps invalid.** `_normalize_risk_declaration` (queue.py:683) maps an invalid present value to the typed invalid state of I1, not to `null`. `risk_declaration()` (risk_tier.py:265) does the same.
- **I4 One cascade relation.** `is_malformed_cascade_record` (cascade_contract.py:102) accepts exactly the shapes `decide()` (cascade_contract.py:154) can emit, plus genuinely absent/null legacy:
  - OFF: `enforced is False`, and `tier`, `tier_source`, `metadata.risk_tier`, `metadata.risk_tier_source` all absent/null.
  - ON: `enforced is True`, `tier` valid int, `human_gate_required is (tier == 3)`, `metadata` is a mapping with `risk_tier == tier`, `tier_source` present and equal to `metadata.risk_tier_source`, and in the producer's allowed set.
  - LEGACY: the record is absent, or every one of these keys is absent/null.
  Anything else (partial ON, orphan source, source mismatch, `enforced: null` with any tier/source fact) is malformed and refuses on both live and cancelled rows.
- **I5 One refusal reader.** `_technical_refusal` (lineage_human_gate.py:4300) reads only through I3/I4 and refuses on any positive or invalid fact; the cancelled-row exception covers only LEGACY/missing.
- **I6 Adoption is a handoff.** Duplicate adoption may bind a lineage onto a survivor only if I1 merge of (survivor, refused candidate) succeeds; otherwise fail closed (no adoption, typed refusal) and leave signed receipts untouched.

## Writer table (head a67aed42)
| # | writer | file:line | today | must hold |
|---|---|---|---|---|
| W1 | admission normalize | queue.py:721 (`_normalize_risk_declaration`) | invalid -> null (fixed r1 for some shapes) | I3 |
| W2 | post-commit telemetry | queue.py:4129-4134 | patch_context with normalized decl | I3; never lowers a stored positive fact (I1 against the stored row) |
| W3 | HTTP linked child inherit | queue.py:5686-5692 | merge (fixed x2) | I1 |
| W4 | duplicate adoption (enqueue + dispatch) | queue.py:4007, 4641 -> 4673-4737 (copy only if None, max tier) | copy-if-None drops child's positive fact | I6 via I1 |
| W5 | pipeline successor inherit | pipeline.py:1567 (copies root decl when explicit) | overwrite | I2 + I1 |
| W6 | pipeline inherited telemetry | pipeline.py:1629 | patch_context risk_declaration(...) | I1 against stored row |
| W7 | CLI successor | cli.py:4169 (`context["risk_declaration"] = root_ctx[...]`) | overwrite | I2 + I1 |
| W8 | server retry | server.py:8633-8676 (pop + re-derive) | re-derive | I1 (retry keeps original's positive/invalid facts) |
| W9 | auto_batch union | auto_batch.py:301-306 | any(True)/all(True); invalid counts as False | I1 (invalid part -> invalid batch) |
| W10 | discussion panel | discussion.py:41 (setdefault all False) | default only when absent | ok as is (no source to lose) |
| C1 | cascade producer | queue.py:3858 -> cascade_contract.decide | sole producer | I4 shapes only |
| C2 | cascade validator | cascade_contract.py:102-147 | partial relation | I4 full relation |
| R1 | refusal reader | lineage_human_gate.py:4300-4356 | reads W*/C* | I5 |

`patch_context` (queue.py:5913, 6780) is the storage path for W2/W6; the merge rule is applied by the caller, not by patch_context.

## Tests the round must add (real paths, persisted reload, live + cancelled, zero ledger writes on refusal)
- W3/W4/W5/W7/W8: positive flag in each direction (root positive / child positive), invalid value, conflicting provenance, and a compatible all-false control. W4 both enqueue-duplicate and dispatch-duplicate.
- W9: batch with one invalid part refuses; all-valid batch passes.
- C2: each I4 counterexample from c8099911051 (a)(b)(c) plus c8097404363 shapes refuse; producer round trip OFF/ON tier0-3 passes; absent/null legacy passes cancelled only.
- One table-driven test that greps src for `"risk_declaration"]\s*=` and fails if a writer outside the table appears (keeps the set closed).

## Out of scope
Owner/canary/cap rules, signed receipts, #1299/#1363, rollout.

Failure cases:
(a) A writer not in the table drops a positive or invalid fact.
(b) An I4-accepted cascade shape that `decide()` cannot emit.
(c) A legacy missing row is refused (over-reach) or an invalid row is treated as missing.
(d) Duplicate adoption succeeds while dropping evidence.
