# #1092 design round: risk evidence is guarded at the storage boundary

Refs #1092. PR #1437 (branch agent/1092-cancelled-row-repo, head a67aed42). Status: r3, revised after ChatGPT r2 (5 P1). Line numbers are baseline a67aed42.

## Why a design round, not another fix round
Reviews c8094972534, c8097404363, c8099911051 each accepted the last fix and found the same loss at the next writer. r1/r2 of this note listed writers by hand, then added a new evidence domain, a raw-evidence key and a partial trigger; r2 review showed those relax existing refusals, change the signed payload and miss mixed status/context writes.
Decision: enforce the invariant **once, in one in-transaction kernel that every `tasks` context write must pass**, and otherwise change as little as possible. r3 **removes** from r2: the new source/type domain (the existing validator is kept as is), `risk_evidence_raw`, mutable top-level flags, the SQLite trigger, the regex closure test, and any generic tier conflict.

## 1. What may change after INSERT
Partition of the risk-relevant context keys, chosen by the existing signing contract (cea/signed_receipt.py:20-23 `VOLATILE_CONTEXT`, `payload_hash` :26-29):
- **E = `risk_declaration` only.** It is in VOLATILE_CONTEXT, so changing it never changes `payload_hash` and never makes a signed row unclaimable. It may only tighten (rules below).
- **A = everything else that carries risk and is hashed or admission-decided:** `risk_tier`, `risk_tier_source` and the top-level flags are hashed; `cea_cascade` (volatile, sole producer queue.py:3858) is the admission decision; top-level flags = `human_gate_required`, `requires_human_gate`, `external_impact`, `irreversible` (risk_tier.py:26-31). A is written **only by the INSERT** and is byte-immutable afterwards. Live DBs 12-26: 0 rows (of 4447 + 7225) hold any top-level flag, so this forbids nothing that is in use.
- Owner/canary/cap fields, grants, receipts, nonces: outside E and A, writers and checks unchanged.

**Declaration merge `merge_risk_declaration(stored, proposed) -> dict`** (replaces `merge_inherited_risk_declaration`, risk_tier.py:182; also used by H-sites). The existing structural validator `is_malformed_risk_declaration` (risk_tier.py:39-69) and `_normalize_risk_declaration` (queue.py:683-709) are reused **unchanged** — no new accepted or refused shape:
1. `proposed` absent (key not in the patch): stored kept byte-identical, whatever its shape (legacy `heuristic`, `escalated_by`, sourceless, string tier rows are not converted).
2. stored malformed (validator True, incl. `declaration_source: invalid`): stored kept byte-identical; malformed is sticky.
3. proposed malformed: result = `_invalid_risk_declaration(proposed, ctx)` (existing shape, risk_tier.py:104); the full raw value goes to an exec event `risk_declaration_invalid` {writer, raw_json, raw_sha256} (one event per distinct sha; replay adds none). Context gets no new key.
4. both valid: per field, `safety_or_live_change`/`human_gate_required`/`broad_architecture_change`: True > False > null; `bounded_routine_fix`: False > True > null (AND polarity); `declaration_source` = `explicit` if any field is bool else `unknown` (exactly the validator's coupling); `confidence` = lowest present of low<medium<high, null when unknown; `inherited_from` = stored's, else proposed's. A valid `inherited` source is first normalized to `explicit` as today. The result must pass the validator (asserted).

Batch/handoff tier rules are **not** part of the merge and stay at their sites unchanged: a new batch admission takes `max` of valid part tiers (auto_batch.py:277-290, pipeline.py:1579-1591); an HTTP successor must equal the root tier (queue.py:5679-5685). The merge never reads, compares, copies or recomputes `risk_tier` or `cea_cascade`.

## 2. Invariants
- **I1 One kernel, caller owns the transaction.** `TaskQueue._write_context_in_txn(conn, task_id, proposed, *, writer, columns=None, where_status=None, restore_stored=False) -> int`:
  - requires `conn.in_transaction` (raises otherwise); never issues BEGIN/COMMIT/ROLLBACK, so it runs inside the caller's existing `BEGIN IMMEDIATE` (patch_context_in_txn :5913-5930, result paths :7720/:7894) with the caller's events/outbox/receipt writes;
  - re-reads the stored row under that lock, applies E by `merge_risk_declaration`, refuses any A difference (type-aware: presence vs null vs value, `type(a) is type(b) and a == b`, so `true` != `1`) with `RiskEvidenceConflict(code, writer)`; the exception propagates to the caller's existing `except: ROLLBACK`, so nothing of that transaction lands;
  - writes `context` plus the caller's `columns` (status, summary, claim_source, error_info) with the caller's status predicate, and returns rowcount, preserving each caller's return semantics;
  - `restore_stored=True` (only for the signed Codex-quota resume :10239-10244) writes the stored context string back verbatim and asserts it is unchanged.
  `TaskQueue._write_context(task_id, ...)` is the standalone wrapper: own connection, `BEGIN IMMEDIATE`, kernel, `COMMIT`.
- **I2 Closed SQL boundary.** `TaskQueue._connect()` installs a `sqlite3` authorizer (`set_authorizer`) that denies `SQLITE_UPDATE` on `tasks.context` and every `SQLITE_INSERT` on `tasks` unless the kernel's per-connection write flag is set (set only inside the kernel and the single INSERT helper, which uses plain `INSERT`, no `OR REPLACE`/upsert, so a same-task recreation hits the `task_id` primary key). The authorizer sees the real table/column after f-string expansion, so dynamic SQL, `REPLACE`, upsert, `json_set`/`json_patch`/`json_remove` outside the kernel are all denied at runtime. memory_delivery.py:84-110 already uses `queue._connect()`; it and chatgpt_review.py:1609 (json_set) become kernel calls.
- **I3 Generic setters carry no A keys.** `patch_context`, `patch_context_in_txn`, `_merged_context_on`, `merge_task_context` become kernel callers. `merge_task_context` (json_patch) refuses an `updates` dict naming an E or A key (null would delete). Frozen request (#1216 D2) and route checks run inside the kernel unchanged.
- **I4 All known evidence is in the INSERT.** Handoffs compute the child's E before `enqueue` and pass it in the request context: H3 pipeline currently patches after enqueue (pipeline.py:1629) — moved before. The #342 classifier (queue.py:4125-4137) runs **before** the INSERT inside the same `try/except` (an exception still yields `_unknown_risk_declaration()` and never vetoes the INSERT); the post-commit patch is removed. So no claim can observe a row whose known evidence is still in flight, and no optional telemetry write carries authority facts.
- **I5 Later evidence never re-signs.** After INSERT only E may tighten, through the kernel. The claim gate (queue.py:6091-6119) still verifies the unchanged payload hash; a tightened E is consumed by the existing `_technical_refusal` at the next lineage/successor decision. This round adds no claim-time refusal and changes no receipt, nonce or grant; deciding an already-admitted row again is outside the existing authority boundary and out of scope.
- **I6 Duplicate adoption is a same-row mutation.** queue.py:4673-4737 writes the survivor's E via the kernel (merge both declarations) and adopts only if the two valid `risk_tier`s are equal; it no longer writes `max(tiers)` (:4728-4731) or copies `risk_declaration`/`risk_tier_source` if-None. Unequal or non-int tiers: no adoption, typed refusal `duplicate_adoption_refused:risk_tier_mismatch` on the candidate, survivor and receipts byte-equal, zero grant/ledger writes. Batch admission keeps `max` (it is a new INSERT, not a mutation).
- **I7 Cascade relation equal to the producer.** `is_malformed_cascade_record` accepts exactly:
  - LEGACY: key absent or `null` — **not malformed on live or cancelled rows**; the row is then judged only by today's declaration/capability rules (`_technical_refusal({'risk_tier':0})` and with `cea_cascade=None` keep returning what they return at baseline).
  - OFF (cea/cascade_contract.py:160-161, :75-82): `enforced is False`, `tier is None`, `tier_source is None`, `human_gate_required is False`, `metadata == {}`.
  - ON (cea/cascade_contract.py:162-176): `enforced is True`, `type(tier) is int` 0-3 (bool is not int) and, when the row's `risk_tier` is a valid int, equal to it; `tier_source == "explicit"`; `human_gate_required is (tier == 3)`; `metadata == {"risk_tier": tier, "risk_tier_source": "explicit"}` with strict int.
  Any other present value is malformed -> existing `unknown_capability`. Live DBs 12-26: agent_crew 3809 OFF + 638 absent; athena 7225 OFF; no ON, null or other shape.
- **I8 Refusal policy unchanged.** `_technical_refusal` (lineage_human_gate.py:4327-4369) keeps every class and the cancelled-row `allow_missing_capability` exception exactly; malformed declarations refuse exactly as the validator says today (heuristic, unknown-with-bools, bad `inherited_from`/`confidence`, any `escalated_by`, extra key); valid `broad_architecture_change: true` tier 2 is not refused.

## 3. Writer inventory (all become kernel callers; closure test pins it)
| id | site (queue.py unless named) | shape |
|---|---|---|
| S1 | `_merged_context_on` + `patch_context` 6749-6799 | context only |
| S2 | `patch_context_in_txn` 5913-5930 (inside caller's txn) | context only |
| S3 | `merge_task_context` 7160-7179 | json_patch |
| S4 | context-only UPDATEs 2009, 2118, 2157, 4364, 4423, 4662, 4735, 5298, 5345, 5498, 6432-6437, 6526, 6573, 6900, 6921, 6952, 7138, 8785, 9596-9607, 9872, 9896, 9933-9940, 9987, 10057-10061, 10676, 11958, 12810; chatgpt_review.py:1609; memory_delivery.py:110 | context only |
| M1 | dispatch duplicate block 4646-4655 | status+summary+context |
| M2 | independence block 6666-6673, 6726-6733 | status+claim_source+summary+context+error_info, `status='pending'` predicate |
| M3 | `mark_needs_human` 6981 | status+summary+context |
| M4 | Codex quota resume 10239-10244 | status+claim_source+context+error_info, `restore_stored=True` |
| M5 | result paths 7720, 7894 (with outbox/receipt in the same txn) | context in caller's txn |
| S5 | the single INSERT helper (enqueue) | sets A once, E from I4 |

Handoffs (compute E by `merge_risk_declaration` before the write/INSERT): H1 HTTP child 5686-5692; H2 duplicate adoption 4673-4737 (I6); H3 pipeline.py:1552-1629 (I4); H4 pipeline.py:127-150 `_carry_lineage_intent` (callers :2647, :3072, :3234, :3488); H5 cli.py:4169; H6 server.py:8633-8676 retry (no pop-and-rederive); H7 server.py:8295-8399 rebase (merge over the whole lineage, not first non-null); H8 auto_batch.py:301-306 (merge over all part declarations; source `inherited`, confidence `high` kept for a valid result, invalid part -> invalid result). Not writers (attribution only): queue.py:721 `_quality_evidence_envelope`, signed_receipt VOLATILE_CONTEXT, shadow receipt, server.py:9448.

## 4. Tests the round must add
- **Closure (CI).** (a) Runtime: on a `TaskQueue._connect()` connection, raw `UPDATE tasks SET context`, f-string column/table, `REPLACE INTO tasks`, `INSERT ... ON CONFLICT DO UPDATE`, `json_set`/`json_patch`/`json_remove` on context are each denied by the authorizer. (b) Static, pinned: an AST list of every `sqlite3.connect(` call site in `src/agent_crew` (today 31, in 11 modules) is pinned in the test with the DB each opens; a new site, or one whose path can resolve to `tasks.db`, fails CI. (c) Pinned list of kernel callers (the S/M/H ids above as module:function); an added or removed caller fails CI until the list is updated in review.
- **Kernel.** Inside a caller's `BEGIN IMMEDIATE`: no nested BEGIN; conflict rolls back the caller's events/outbox/receipt; M1-M5 normal paths land with the same rowcount/return as baseline; M4 leaves the stored bytes and `payload_hash` identical; persisted reload and server restart.
- **E merge.** Stale/interleaved: A reads, B stores a positive fact, A writes stale False/null -> True kept; same for invalid; `bounded_routine_fix` False is sticky against True and absent. Validator parity: every baseline-accepted declaration (valid `inherited`, explicit, sourceless-with-bools, unknown) stays accepted, every baseline-refused one (heuristic, unknown-with-bools, `inherited_from=0`, bad confidence, `escalated_by`, extra key, non-mapping) stays refused, before and after any write. Non-risk patch on the 176 heuristic, 15 escalated_by, 2 sourceless and 6 string-tier legacy rows leaves them byte-identical. Invalid raw: one event per sha, replay adds none.
- **A immutability.** Any patch changing, nulling or deleting `risk_tier`, `cea_cascade`, `risk_tier_source` or a top-level flag is refused with nothing written; `true` vs `1` distinguished; a signed row's `payload_hash` is unchanged by every allowed write and claim still verifies.
- **Handoffs H1-H8.** Both directions positive/false, invalid on either side, replay idempotent; H3 and the #342 classifier: evidence present at INSERT (no post-insert patch), classifier exception -> unknown, INSERT stands; H7 3-row lineage with an older positive/invalid row; H8 mixed valid tier0+tier2 batch -> tier 2 admitted (unchanged), invalid part -> refused by the existing class; H2 equal tiers adopt, unequal refuse, both orders, zero grant/ledger writes.
- **I7/I8.** Producer round trip OFF and ON for tiers 0-3; refused: each field omitted/null/wrong type, bool tier, string gate, metadata list/extra/null key, gate contradicting tier, ON tier != row tier; live and cancelled rows with absent/null cascade give the baseline result (no new refusal); genuinely missing capability on a live row still refuses, cancelled exception unchanged; owner/canary/cap fixtures give baseline codes.

## Out of scope
Owner/canary/cap rules, signed receipt format, claim-time re-decision, #1299/#1363, rollout, back-fill of existing rows.

Failure cases:
(a) A `tasks` context write or INSERT that bypasses the kernel (authorizer + pinned lists).
(b) A stale, null or concurrent write lowers or deletes stored E, or a malformed declaration becomes valid or absent.
(c) An A key or the signed payload hash changes after INSERT.
(d) A mixed status/context transaction loses atomicity or its return semantics.
(e) A shape the baseline accepts is refused, or one it refuses is accepted (declaration, cascade, legacy absent/null).
(f) Batch max or HTTP same-tier rules change, or duplicate adoption changes a survivor tier.
