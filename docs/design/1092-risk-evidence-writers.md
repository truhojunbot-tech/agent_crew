# #1092 design round: risk evidence is guarded at the storage boundary

Refs #1092. PR #1437 (branch agent/1092-cancelled-row-repo, head a67aed42). Status: r2, revised after ChatGPT c8100873376 (4 P1).

## Why a design round, not another fix round
Reviews c8094972534, c8097404363, c8099911051 each accepted the last fix and found the same loss at the next writer. r1 of this note still listed writers by hand and merged in callers; c8100873376 showed two more handoffs (batch carry, conflict rebase), three generic storage setters that shallow-replace or delete, a merge helper that sees only declarations, and an I4 that accepts shapes the producer never emits.
Decision: the invariant is enforced **once, where context is stored**, not by each caller. Callers may still merge early, but correctness no longer depends on it, and the closure test checks the storage boundary, not a regex over assignments.

## 1. Risk evidence and the admission contract (the typed domain)
Two different things, with different rules.

**Evidence E(ctx)** (mergeable, union toward stricter, never loosened):
| field | type | merge of sources | invalid |
|---|---|---|---|
| `risk_declaration.safety_or_live_change`, `.human_gate_required`, `.broad_architecture_change` | bool or absent/null | True if any True; else False if any False; else null | non-bool present |
| `risk_declaration.bounded_routine_fix` | bool or absent/null | False if any False; else True if any True; else null (a technical classification, AND polarity, never OR) | non-bool present |
| top-level `human_gate_required`, `requires_human_gate`, `external_impact`, `irreversible` (risk_tier.py:26-31) | bool or absent/null | each key kept as its own top-level key, True if any True; else False if any False; else absent | non-bool present |
| `risk_declaration.declaration_source` | `explicit`/`unknown`/`invalid`; legacy `heuristic`/missing read as unknown | `invalid` > `explicit` > `unknown` | - |
| `risk_declaration.inherited_from` | non-empty str | first non-empty in source order (successor, then root) | dropped |
| `risk_evidence_raw` (new, internal key) | list of `{from_task, key, value_repr}` (value_repr = `json.dumps` cut to 200 chars) | concatenated, de-duplicated | - |

A source with any invalid fact makes the merged `declaration_source` `invalid` and appends the raw value to `risk_evidence_raw`; the valid booleans of every source are still kept. Invalid is never turned into missing or False. `risk_evidence_raw` is the raw-evidence store the review asked for; it is in TASK_CONTEXT_KEYS but stripped from caller-supplied HTTP/MCP/CLI context (like `cea_*`).

**Admission contract A(ctx)** (immutable once the row is inserted, never merged):
- `risk_tier` (strict int 0-3, bool is not int) and `cea_cascade` (sole producer queue.py:3858 `decide()`).
- Existing rules stay: an HTTP successor's tier must equal the root tier (queue.py:5679-5685); a batch is a new admission and takes the max of its parts (pipeline.py:1579-1591). Nothing else may change A after insert. A conflict (two sources with different valid tiers, or a stored `cea_cascade` that a write would change or delete) fails closed with a typed code; it is never resolved by max or by rewriting a receipt.
- Owner/canary/cap fields (`owner_gate`, `owner_status`, `owner_conflict`, capability fields, fix-round caps, grants, signed receipts) are outside both E and A. Their writers and refusal checks are unchanged.

`merge_inherited_risk_declaration` (risk_tier.py:182) is replaced by `merge_risk_evidence(sources: Sequence[Mapping]) -> RiskMerge`, taking whole contexts (so a root with only top-level `external_impact: true` and no declaration is a valid source). `RiskMerge` = `{evidence: <E fields>, invalid: bool, conflict: None | "risk_tier_conflict" | "cascade_conflict"}`. It returns, never raises.

## 2. Invariants
- **I1 Storage monotonicity.** Every write of `tasks.context` goes through `TaskQueue._write_context(conn, task_id, proposed, *, writer)`. Inside one `BEGIN IMMEDIATE` it re-reads the stored row and writes `stored ⊕ proposed` where E is `merge_risk_evidence([stored, proposed])` and A must be equal (or absent in stored, only at insert). `conflict` raises `RiskEvidenceConflict(code, writer)`, nothing is written. So a stale or interleaved writer cannot lower a fact that landed after its read, and a `null`/missing key in `proposed` never deletes stored evidence.
- **I2 Generic setters carry no risk keys.** `patch_context`, `patch_context_in_txn`, `_merged_context_on`, `merge_task_context` (json_patch) and every raw `UPDATE tasks SET context` site become thin callers of `_write_context`. Frozen request (#1216 D2) and route checks run inside it unchanged. `merge_task_context` refuses an `updates` dict that names an E or A key (json_patch null would delete it).
- **I3 Handoffs merge, never copy.** A handoff (root/child, parent/retry, duplicate/survivor, batch parts, rebase lineage) builds the child's E with `merge_risk_evidence` over all applicable sources. Copy-if-None, `setdefault`, first-non-null and pop-and-rederive are removed for E keys. A is set only by the existing tier rules above.
- **I4 One cascade relation, equal to the producer.** `is_malformed_cascade_record` accepts exactly:
  - OFF (`decide()` with enforcement off, cascade_contract.py:160-161 + as_record :75-82): `enforced is False`, `tier is None`, `tier_source is None`, `human_gate_required is False`, `metadata == {}`.
  - ON (cascade_contract.py:162-176, risk_tier.py:278-281): `enforced is True`, `type(tier) is int` and 0-3, `tier_source == "explicit"`, `human_gate_required is (tier == 3)`, `metadata == {"risk_tier": tier, "risk_tier_source": "explicit"}` with `type(metadata["risk_tier"]) is int`.
  - LEGACY: the key is absent or its value is `null`.
  Any present value that is not exactly OFF or ON is malformed, on live and cancelled rows: non-mapping, missing key, `metadata` non-mapping or with any extra/`null` key (keeps baseline :139-146 refusal of `metadata.risk_tier: null`), string or bool gate/tier, `True` as tier, orphan source, gate contradicting tier. Only the risk projection is constrained; J7/review/test fields keep their own checks. Evidence for LEGACY/OFF only: live DBs 12-26 hold 3806 (agent_crew) + 7219 (athena) OFF-exact records and 638 absent; no ON, null or other shape.
- **I5 Refusal policy unchanged.** `_technical_refusal` (lineage_human_gate.py:4327-4369) keeps today's classes: gate/tier3/owner -> `owner_gate`; safety/external/irreversible -> `excluded_capability`; malformed (now including I4 and `declaration_source == "invalid"`) -> `unknown_capability`; valid `broad_architecture_change: true` (tier 2) is technical and is **not** refused. The cancelled-row exception covers only LEGACY/absent evidence; present-malformed and positive facts still refuse. This round adds no refusal class.
- **I6 Adoption is a handoff with an explicit result.** Duplicate adoption (queue.py:4007, 4641 -> 4673-4737) adopts only if `merge_risk_evidence([survivor, candidate])` has `conflict is None and not invalid` and the two valid `risk_tier`s are equal (replaces `max(tiers)` at :4728). Otherwise: no adoption, typed refusal `duplicate_adoption_refused:<risk_tier_conflict|cascade_conflict|invalid_evidence>` on the candidate, survivor and signed receipts untouched, zero grant/ledger writes.
- **I7 Telemetry never vetoes.** The #342 post-commit writer (queue.py:4129-4134) and pipeline/server telemetry still run after the INSERT committed and catch `RiskEvidenceConflict` with a log line; the INSERT stands.

## 3. Boundary and writer inventory (baseline a67aed42)
Storage boundary (I1/I2; all must call `_write_context`):
| id | site | today |
|---|---|---|
| S1 | `_merged_context_on` + `patch_context` queue.py:6749-6799 | shallow `{**existing, **extra}`; `BEGIN IMMEDIATE` only for route keys |
| S2 | `patch_context_in_txn` queue.py:5913-5930 | `ctx.update(extra)` |
| S3 | `merge_task_context` queue.py:7160-7179 | SQL `json_patch`, null deletes |
| S4 | every other `UPDATE tasks SET context` in src/agent_crew (queue.py 2009, 2118, 2157, 4364, 4423, 4662, 4735, 5298, 5345, 5498, 6432-6437, 6526, 6573, 6900, 6921, 6952, 7138, 8785, 9596-9607, 9872, 9896, 9933-9940, 9987, 10057-10061, 10676, 11958, 12810; chatgpt_review.py:1609; memory_delivery.py:110) | read-modify-write or json_set/json_remove outside any guard |
| S5 | INSERT of a new row (enqueue) | sets A once; E from admission normalize |

Handoffs (I3; must call `merge_risk_evidence`):
| id | site | today |
|---|---|---|
| H1 | HTTP linked child, queue.py:5686-5692 | 2-declaration merge, ignores root top-level facts |
| H2 | duplicate adoption, queue.py:4673-4737 | copy-if-None, `max` tier (I6) |
| H3 | pipeline `_inherit_root_risk` + `_enqueue_with_inherited_risk`, pipeline.py:1552-1629 (incl. root-invalid filter :1563-1567 and `successor_context`) | overwrite with explicit root decl; invalid root dropped |
| H4 | pipeline `_carry_lineage_intent`, pipeline.py:127-150 (callers :2647, :3072, :3234, :3488) | batch parent's `risk_declaration` overwrites child's |
| H5 | CLI successor, cli.py:4169 | overwrite from root |
| H6 | server retry, server.py:8633-8676 | pop + re-derive |
| H7 | server `_auto_enqueue_conflict_rebase`, server.py:8295-8399 (`inherited()` :8324-8325, copy :8394-8399) | first non-null decl in lineage masks older positive/invalid |
| H8 | auto_batch union, auto_batch.py:301-306 | `any(True)`/`all(True)`; invalid counts as False |
| H9 | admission normalize `_normalize_risk_declaration` queue.py:683-709 and post-commit telemetry queue.py:4129-4134 | invalid kept typed (r1 fix); must not lower stored E (I1) |
Not writers (attribution only, verified): queue.py:721 `_quality_evidence_envelope` (quality evidence JSON), cea/signed_receipt.py VOLATILE_CONTEXT, shadow receipt, server.py:9448 health report. discussion.py:41 `setdefault` all-False on a fresh panel row with no source: allowed, goes through S5.

## 4. Tests the round must add
- **Closure test (CI).** An AST walk over `src/agent_crew/**/*.py` collects every string constant matching `(?i)\b(UPDATE\s+tasks\s+SET[^;]*\bcontext\b|INSERT\s+(OR\s+\w+\s+)?INTO\s+tasks\b)` and fails unless its enclosing function is `_write_context` or the single insert helper. A second AST check fails if any function outside `merge_risk_evidence`/`_write_context` stores to a subscript or calls `setdefault`/`update`/`pop` with a key in E∪A on a context dict, except an allowlist of H1-H9 call sites that pass through `merge_risk_evidence` (asserted by call-graph: the function also calls `merge_risk_evidence`). A new writer of either kind fails CI.
- **Storage backstop test.** A SQLite `BEFORE UPDATE OF context ON tasks` trigger (created in schema init) raises ABORT if a stored true E flag (declaration or top-level) becomes non-true, stored `declaration_source = 'invalid'` changes, stored `risk_tier` changes, or a stored `cea_cascade` changes or is removed. Test: a raw `sqlite3` UPDATE and a `json_patch` with null are refused; a non-risk update on legacy rows (including the 6 existing string-`risk_tier` rows and `heuristic`/sourceless declarations) passes unchanged.
- **Stale/interleaved (S1-S5).** Deterministic: reader A reads, writer B stores a positive fact, A writes stale False/null; readback keeps True; same for invalid. Persisted reload and server restart. Normal non-risk patch on every S site still lands. Frozen request (#1216 D2) and route checks still refuse as today.
- **Handoffs (H1-H9).** Each path: root-positive/child-false and child-positive/root-false (both directions), top-level-only root fact (`external_impact: true`, no declaration), invalid on either side (`"true"`, `"HOLD"`, tier `"3"`, tier `True`), conflicting valid tiers, all-false explicit control, replay of the same handoff (idempotent). H4 via fix/retry/review/test; H7 via a 3-row lineage where the nearest row is technical and an older row positive/invalid. H2 both enqueue- and dispatch-duplicate, both orders; refusal writes zero grants/ledger rows and leaves survivor and receipts byte-equal.
- **I4.** Producer round trip: `decide()` OFF and ON for each input tier 0-3 is accepted. Refused: each single-field omission, `null` and wrong type of `enforced`/`tier`/`tier_source`/`human_gate_required`/`metadata`; `metadata` as list; `metadata.risk_tier: null`; extra metadata key; tier `True`; gate `"true"`; gate contradicting tier for 0/1/2/3; orphan source; OFF with gate true. Legacy absent/null passes only on cancelled rows; a present `{}` refuses. Live and cancelled persisted rows.
- **I5 regression.** `broad_architecture_change: true` tier 2 still returns None; owner/canary/cap checks give the same codes as baseline on the existing fixtures.

## Out of scope
Owner/canary/cap rules, signed receipt format, #1299/#1363, rollout, back-fill of existing rows (readers already treat them as LEGACY or invalid).

Failure cases:
(a) A context write outside `_write_context` (caught by the closure test and the trigger).
(b) A stale or null write lowers or deletes stored evidence.
(c) An I4-accepted cascade shape that `decide()` cannot emit, or a real producer shape refused.
(d) A legacy absent row refused on a cancelled lineage, or an invalid/malformed present value treated as absent.
(e) Duplicate adoption, rebase, batch carry or retry succeeds while dropping evidence or changing a tier.
(f) The round adds a refusal for a valid technical class (tier 2 broad) or touches owner/canary/cap.
