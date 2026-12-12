Purpose: State the fix-chain admission contract once, on the landed A01 base, as #1081 transition rows with exactly one writer per transition, so that #1126 code is implemented from one design instead of two independent edits of `lineage_human_gate.py`.
Reuse/current design: #1081 c-r admission authority (the cascade's durable cap refusal is the only extra-round authority), the deterministic fix id (#244/#245), `successor_refused` evidence (#914, #1095), `lineage_extra_round_admitted` (#1081 c-r), the #1194 read-once admission snapshot, the #1206/#1215 producer binding as approved by ChatGPT at 50967123. No new table, event type, authority or scheduler.
Input → mechanism → actual consumer: a review `request_changes` / failed script test / HTTP implement enqueue → `pipeline.auto_enqueue_fix` and `TaskQueue.enqueue_with_receipt` (lineage gate + sibling gate under one admission transaction) → the fix row, its durable refusal, or the extra-round admission event that the next round reads.
Invariants: the fix-round counter survives every round trip; a durable producer contradiction is refused before any unresolved/unknown classification; an unresolved reference never admits an extra round and never blocks an ordinary in-budget round; every state change below has one writer; the gate itself writes only `lineage_extra_round_admitted` and only inside the admission transaction.
Predecessor/parallel lane: A01 #716 landed as PR #1198 (`3b9cf41d`). #1215 (`a3d79ea3`) is frozen. Code follows only after this design is approved, through the corrective admission #1216 item 5 adds.
Completion/change boundary: one design file. No code, no test edits, no fix round, no live-store access, no claim that any test below was run by this task.

# #1126 — fix-chain admission on landed A01, as #1081 transition rows

**proposal (design only).** Refs #1126, #1081, truhojunbot-tech/alfred#405 (RCA c7649494239 item 1, classified DESIGN; scope addition "Alfred 101607z" recorded in #1216 item 5). Cost of not doing it: a fifth code round on #1215 cannot converge while the fix-chain admission contract lives in two heads at once (#1081 c-r on `main`, producer binding on `a3d79ea3`); every post-approval failure of this lineage so far (#1197: seven lineage regressions; #1206: the #244 counter round trip) was an integration failure between those two, not a model failure.

## 0. Evidence pins

Inspection date: 2026-12-12. All `main` line numbers below were re-read on this worktree at `cc0c077ffe22e0dd893591569ce8c20c799863aa`, whose `src/agent_crew/lineage_human_gate.py` is byte-identical to `3b9cf41d500f650f269414cd4b87c6e89abbe487` (same md5; `git diff --stat 3b9cf41d cc0c077f` touches only `docs/design/a02-1182-authority-use-fence.md`). So "main 3b9cf41d" and the cited lines are the same file.

| Pin | What | Where |
|---|---|---|
| **M** | landed main, A01 included | `3b9cf41d` = merge of PR #1198 at 2026-12-12T07:56:57Z |
| **P6** | #1206 head, ChatGPT **approve** | `50967123d004dce6088c906025335067beeccb87`; verdict comment c7648046176 (2026-12-12T08:17:03Z) after request_changes at `8f72a634` (c7643155839, 03:12:43Z) |
| **P5** | #1215 head, frozen, open, unreviewed | `a3d79ea3ebe2e15fcc5c20a626ea74d17b4f4118` = `5db4c222` (merge of `cc0c077f` into P6) + one fix commit; review request posted 2026-12-12T09:52:27Z, no verdict read on this date |
| **R** | Alfred RCA | alfred#405 c7649494239 (09:54:30Z) item 1; #1216 body "Scope addition (Alfred 101607z)" item 5 |
| **A01** | PR #1198 | `git diff 3b9cf41d^ 3b9cf41d -- src/agent_crew/lineage_human_gate.py` is **empty**. A01 touches `queue.py` (+6, `memory_delivery` removal on re-dispatch, :7882-7888), `task_context.py` (+3, reserved key, :141-144), `server.py` (dispatch/credit_result delivery writes) and 26 test files, none of them lineage tests. |

Discovery that changes the framing: **A01 did not edit the lineage state machine's source.** The "two designs" that collide are (i) #1081 c-r admission authority as it stands on `main` and (ii) the #1197→#1206→#1215 producer binding. A01 is a concurrent *reader* of lineage edges and a concurrent *writer* of task context on the same rows (rows R18–R19 below). The one deterministic interaction failure reported by #1215 (test_issue_244 round trip on `5db4c222`) is attributed in its body to the producer ancestry walk treating an absent historical root as a contradiction; that attribution was not re-run by this task and is pinned here as row R14 regardless of trigger. Between P6's base `ce91a662` and `3b9cf41d`, `queue.py` differs by 19 lines (A01's removal plus `get_dispatch_attempt`), `pipeline.py` and the gate by 0.

## 1. Current state on main `3b9cf41d`: every admission decision site for the fix chain

Order is evaluation order along one round. "Reads" lists the inputs the site decides on. "Writes" names the durable effect, if any.

### 1a. Producer side — `src/agent_crew/pipeline.py`

| Site | Decision | Reads | Writes |
|---|---|---|---|
| `auto_enqueue_fix` :1989; predecessor shape :2044-2063 | review must be `request_changes` (verdict resolver) or test must be `failed` with findings / `script_test.new_failures`; else `no_actionable_findings` (:2059) or `None` | `tasks` row + result of the leaf | `successor_refused: no_actionable_findings` via `_record_successor_refused` |
| :2070-2077 cross project; :2082-2089 findings_only; :2092-2111 default branch; :2116-2120 terminal PR; :2125-2136 stale finding (#253) | typed refusals before any budget is spent | leaf context, `pr_state_fn`, `head_sha_fn` | `successor_refused: <reason>` |
| :2140-2151 cap in force | `baseline_cap = contract.fix_round_cap(review_fix_max_rounds())`, narrowed by `lineage_fix_round_grant` (:1351-1374, #1039, minimum over `prev_task_id` ancestors) | lineage contexts (`_ancestor_tasks_by_id` :1377-1386) | none |
| :2155-2191 canary | held canary / pending re-resolve / counterfactual cap; `max_rounds = min(...)` | `tokenomics_shadow_receipts` | canary receipts (out of scope here) |
| **:2206-2209 counter** | `fix_round = review_ctx.fix_round (default 0) + 1`; non-int or negative → `MalformedStoredRow` | leaf context `fix_round` | none |
| :2290-2351 exhaustion | `max_rounds <= 0 or fix_round > max_rounds` → refusal `fix_grant_exhausted` (grant narrower) else `fix_rounds_exhausted` (:2340-2345); typed `fix_grant_exhausted` exec event once (:2332-2335); PR comment :2352-2360+ (not for tests) | cap, counter, `lineage_terminal_reason` | `successor_refused` event + `lineage_terminal_reason` marker (writer §1d) |
| :2429-2433, :2441-2443 fix context | `prev_task_id=leaf`, `fix_round`, `review_findings`; `fix_round_grant` carried as the lineage minimum | root + leaf contexts | the new row's context |
| :2476 `fix_task_id(leaf, round)` (:1809-1842) | deterministic id `fix-<leaf>-r<n>`; PRIMARY KEY is the idempotency guard | — | — |
| :2488-2497 | `_enqueue_with_inherited_risk(..., ingress="cascade.fix")` (:1425-1482) → `queue.enqueue` with `caller_provenance=CASCADE` (`cea/adapters.py:64`) | — | the fix row (writer §1d) |
| :2498-2501 `LineageSiblingActiveError`; :2541-2544 `AdmissionRefused`; :2545-2549 `LineageHumanGateError` | gate denial recorded as a typed durable refusal, never as `cascade_enqueue_failed` (#1095) | exception reason | `successor_refused: <reason>` |
| :2550-2554 any other exception | `record_cascade_enqueue_failure` (:1510-1536) | — | `error_info.reason=cascade_enqueue_failed`, `cascade_outcome`, lineage-end notice |
| `_record_successor_refused` :1484-1507 | relay to the queue writer; one coordinator notice per outcome | — | see §1d `record_successor_refusal` |

### 1b. Counter carriers (copy, never increment)

| Site | What is carried |
|---|---|
| `auto_enqueue_review` :2998-3000 reads `impl_ctx.fix_round` (malformed → `MalformedStoredRow`); :3041 copies `fix_round` into the review context; :3080-3081 review id `review-<impl>-r<round>` | the counter rides the review so the next `auto_enqueue_fix` reads it at :2206 |
| `auto_enqueue_review` :3057-3063 `_approved_test_fix_sha` (:1061-1088) | delta review after a failed post-approval test: fix `fix_round == test.fix_round + 1`, test parent failed, grandparent review approved, 40-hex approved sha |
| `_review_round_cap` :1091-1151 | per-provider review cap; first delta review exempt (:1127-1139); refusal `review_round_cap` via `_record_successor_refused` (:1147-1150) |
| `auto_enqueue_test` :3255-3266 | copies `prev_task_id`, `reviewed_sha`, `fix_round` from the approving review onto the test row |

### 1c. Server routing — `src/agent_crew/server.py`

| Site | Event → cascade |
|---|---|
| :9500-9503 | test result `failed` (test_failure) → `_auto_enqueue_fix(task_id)`; expected id `fix_task_id(task_id, ctx.fix_round+1)` |
| :9686-9694 | review `approve` → `_auto_enqueue_test` unless `no_tester` |
| :9700-9703 | review `request_changes` + actionable → `_auto_enqueue_fix` |
| :9530-9533 | implement `completed` → `_auto_enqueue_review` |
| :4178-4185 | duplicate-review survivor verdict → same two transitions |
| :4338 | canary-suppressed review → `_auto_enqueue_fix` |
| :7584-7609 | HTTP wrapper: `suppress_side_effects=_REPLAYING`, never 500s a result POST |
| :3741-3747 | `LineageHumanGateError` → HTTP 409 `{error, reason, blocking_task_id, admitted_task_id}` |

### 1d. Queue admission — `src/agent_crew/queue.py`

| Site | Decision | Writes |
|---|---|---|
| `enqueue` :4929 → `enqueue_with_receipt` :3401 | one admission path for every ingress; `verified_owner` only from a verified owner-reuse receipt (:3452-3466) | — |
| `_admission_precheck` :3325-3399 | reads outside the write lock: STOP, lineage gate + sibling (`_implement_admission_reads` :3297-3323 → `admit_lineage_extra_round(record=False)`, `active_implement_sibling`), duplicate review, existing task id; a refusal is raised only if `PRAGMA data_version` is unchanged (:3385-3390), else the snapshot is handed to the locked path | nothing |
| locked path :3522-3561 | `BEGIN IMMEDIATE`; up to `_ADMISSION_SNAPSHOT_ATTEMPTS`=3 (:1551) re-prechecks; STOP re-check in the transaction (:3537-3539); if the snapshot is stale, re-decides under the lock (:3545-3551) | sibling: `lineage_sibling_refused` event committed alone, then raise (:3552-3559); grant: `record_lineage_extra_round` (:3560-3561); then the row INSERT |
| `record_successor_refusal` :5934-5971 | `lineage_terminal_reason` keeps the **first** cap refusal (`durable_cap_refusal`, :5944, :5958); `successor_refused` event once per terminal | marker + event in one `BEGIN IMMEDIATE` |
| `submit_result` :6350-6365, :6528-6531 | end-of-attempt authority: only `force_failed`/`dispatcher_failed` events are system authority; worker `result` is not | `_record_end_on` |

### 1e. Gate module — `src/agent_crew/lineage_human_gate.py` (657 lines), in evaluation order

| Lines | Decision | Reads |
|---|---|---|
| :37-106 `active_implement_sibling` | identity = (root by `lineage_root_task_id`/`prev_task_id` walk, finding); predecessor must be `review`/`test` (:68); active statuses :100-101; PR match or identity match (:103-105) | parsed project rows |
| :109-113 `_TERMINAL_PREFIXES` | the three cap refusals that are extra-round authority (`fix_budget_exhausted`, `fix_rounds_exhausted`, `fix_grant_exhausted`) | — |
| :117, :120, :125 cutoffs | legacy proof windows; `_TECHNICAL_AUTHORITY_START` 2026-11-26T21:26:10Z (405-v1.1 non-retroactivity) | — |
| :126-128 `_LINK_KEYS` | the nine persisted edge keys | — |
| :145-184 `_project_rows`/`refresh_project_rows` | read once, parse once (#1194); columns :170-172 | `tasks` |
| :201-256 `_resolved_chain` | component over persisted edges incl. descendants; `cyclic_lineage` (:248), `invalid_lineage_metadata` (:221), **missing endpoint → `unresolved_lineage_reference` (:254-255), unconditionally** | parsed rows |
| :266-274 `durable_cap_refusal` | first `successor_refused` event whose `terminal_reason` ∈ prefixes | `task_exec_events` |
| :277-317 `_legacy_lineage_end_refusal` | pre-cutoff `lineage_end` notice with `fix_round >= fix_round_cap` | events, `tasks` (child by SQL `json_extract`) |
| :331-332 | `verified_owner` bypass | — |
| :344-349 | `fresh_root`; early `None` when no PR, no issue, no links, no grant | context |
| :353-379 | authority closure **by issue number / PR / links** (:366-369) — the #1092 join | parsed rows |
| :380-382, :386-392 | conflicting issue; seeds → `_resolved_chain`; cyclic → deny | — |
| :396-408 | `independent_pr`; fallback component from authority rows when nothing resolved | — |
| :413-433 | own ids, terminal PRs, shared rows, conflicting repo | contexts |
| :437-447 | `refused_ids` = durable cap refusal ∪ legacy proof ∪ marker prefix; `blocker`; `shared_exhausted` | events + markers |
| :454-458 | `conflicting_lineage_pr` | — |
| **:459-461** | **ordinary admission**: no fresh root, no independent PR, no blocker, no shared exhaustion, no grant → `None` (admit, write nothing) | — |
| :468-495 | owner receipts (`owner_gate:receipt`, `owner_gate:receipt_corrupt`), `owner_gate:canary_HELD`, in stored row order | `authorization_receipts`, `tokenomics_shadow_receipts` |
| :496-497 | fresh root / independent PR / shared-exhausted request without grant and without blocker → `None` | — |
| :499-500 | `metadata_error` → deny (`unresolved_lineage_reference`, `invalid_lineage_metadata`, `conflicting_lineage_*`) | — |
| :501-503 | no grant → `fix_budget_exhausted` | — |
| :504-521 | grant schema (`405-v1.1`, `owner:17253`, authorizer, finding id) | context |
| **:523-527** | predecessor must be a **`review`** row of the component → else `durable_refusal_required` (**the #1126 defect**: :68 accepts `test`, :526 does not) | — |
| :528-544 | explicit proof: `successor_refused` event matching the leaf's `lineage_terminal_reason`, or pre-cutoff notice; else `legacy_cap_provenance_required…` / `durable_refusal_required` | events |
| :546-558 | root by stored `prev_task_id` walk; cyclic (:551); missing parent → `unresolved_lineage_reference` (:557) | — |
| :560-573 | prior admissions on the component: `review_already_used`, `extra_round_finding_reused` | `lineage_extra_round_admitted` events |
| :575-580 | any child of the leaf → `review_already_used` (SQL `json_extract`) | `tasks` |
| :581-582 | `len(admissions) >= 2` → `extra_rounds_exhausted` | — |
| :585-586 | `review_not_from_previous_round` | — |
| :588-605 | issue/repo consistency, `nonretroactive_lineage` (:598-601), `_technical_refusal` (:625-657) | contexts |
| :606-613, :616-622 | admission tuple; `record_lineage_extra_round` writes `lineage_extra_round_admitted` on the root | events |

### 1f. A01 #1198 touch points on the same rows

| Site | A01 behaviour | Relation to the gate |
|---|---|---|
| `server.py:6276-6283` | `task_lineage(db_path, task_id, include_same_pr=False)` for causal predecessors; on failure falls back to `prev_task_id` | read-only consumer of the same edges the gate resolves |
| `server.py` dispatch (A01 hunks after :6399) | `patch_context(task_id, {"memory_delivery": pending})` before spawn and `{"memory_delivery": proof}` after spawn; `record_required_context_recalled(None)` | context writes on lineage rows **between** a precheck read and its lock (row R19) |
| `server.py` result path (A01 hunk) | `422 reserved_context_key:memory_delivery` on client-supplied key; `credit_result` | server-owned key; a client cannot forge it |
| `task_context.py:141-144` | `memory_delivery` in `TASK_CONTEXT_KEYS`, reserved | not in `_LINK_KEYS`; not `fix_round` |
| `queue.py:7882-7888` | re-dispatch removes `memory_delivery`, resets `required_context_recalled` | context text changes → `refresh_project_rows` re-parses that row (:173-183) |

## 2. The reconciled contract as #1081 transition rows

### 2.1 States (derived from durable evidence; nothing new is stored)

| State | Defined by |
|---|---|
| `OPEN(n)` | the component's leaf has no cap refusal; the last fix row's bound round is `n` (0 for a root) |
| `CAP_REFUSED` | the leaf (review **or** test row) has a `successor_refused` event whose `terminal_reason` ∈ `_TERMINAL_PREFIXES` and the matching marker |
| `INFRA_FAILED` | the leaf is a bound fix row (or an admitted extra round) whose last end event is `dispatcher_failed`/`force_failed` with a reason in the durable provider/infra set (P6/P5 `durable_failure_terminal`) |
| `EXTRA(k)`, k∈{1,2} | the root carries `k` `lineage_extra_round_admitted` events |
| `EXHAUSTED` | `EXTRA(2)` and a new `CAP_REFUSED`/`INFRA_FAILED` leaf |
| `HELD` | any authority row has a held receipt / canary hold, or the chain is owner-only / unknown capability / pre-cutover |
| `TERMINAL_PR` | PR merged/closed (`pr_state`, `successor_refused: pr_merged` / `pr_closed`) |

Row facts, orthogonal to the state: `BOUND` (first receipt seq `caller_provenance='cascade'` **and** id `fix-<parent>-r<n>` reproduces `prev_task_id`/`fix_round`, or a unique admission event names the row), `UNBOUND` (manual/legacy/retry row carrying fix labels without proof), `CONTRADICTED` (a bound edge disagrees with stored context: `fix_round_mismatch`, `fix_parent_mismatch`, `fix_root_mismatch`, `ambiguous_fix_producer`), `UNRESOLVED` (an edge names a row that does not exist).

### 2.2 Events

E1 review `request_changes` (actionable) · E2 test `failed` (test_failure with findings/new_failures) · E3 `cascade.fix` enqueue of the deterministic fix id · E4 fix `completed` → review · E5 review `approve` → test · E6 HTTP/CLI implement enqueue **without** `technical_extra_round` (manual fix, retry, fresh root) · E7 implement enqueue **with** `technical_extra_round` · E8 `dispatcher_failed`/`force_failed` on an implement row · E9 A01 dispatch `memory_delivery` write · E10 A01 `credit_result` · E11 A01 re-dispatch removal · E12 any commit between a precheck read and its lock.

### 2.3 Rows (one writer each)

| # | State | Event | Guard (in order) | Next state | **Writer** (the only one) |
|---|---|---|---|---|---|
| R1 | `OPEN(n)` | E1 / E2 | actionable; same project; not findings_only; not default branch; PR open; finding current; `n+1 ≤ cap` where `cap = min(port ceiling, contract cap, lineage fix_round_grant, canary)`; no held canary | `OPEN(n+1)` with pending row `fix-<leaf>-r<n+1>`, context `prev_task_id=leaf`, `fix_round=n+1`, `fix_round_grant` carried | **queue admission transaction** (`enqueue_with_receipt` locked INSERT :3530-3561), decided by `auto_enqueue_fix` :2206-2209/:2429-2443/:2476 |
| R2 | `OPEN(n)` | E1 / E2 | `n+1 > cap` or `cap ≤ 0`; no canary | `CAP_REFUSED` (`fix_grant_exhausted` if the grant is the binding cap, else `fix_rounds_exhausted`) | **`TaskQueue.record_successor_refusal`** :5934-5971 (marker keeps the first cap refusal; event once). The `fix_grant_exhausted` exec event (:2332-2335) and PR comment are telemetry of this transition, not state. |
| R3 | `OPEN(n)` | E3 refused by admission (`LineageHumanGateError`, `LineageSiblingActiveError`, `AdmissionRefused`) | exception is typed | `CAP_REFUSED`-class leaf with `successor_refused: <reason>` (e.g. `fix_budget_exhausted`, `sibling_active:<id>`, `owner_gate:*`, `admission:<reason>`) — never `cascade_enqueue_failed` (#1095) | `record_successor_refusal` via pipeline :2498-2501, :2541-2549. Any other exception → `record_cascade_enqueue_failure` :2550-2554 (writer `annotate_error_info`), which authorizes nothing. |
| R4 | `OPEN(n)` fix row | E4 | `fix_round` int ≥ 0 on the fix row | review row `review-<fix>-r<n>` carrying `fix_round=n` (+ `delta_review`/`approved_sha` when `_approved_test_fix_sha` holds) | queue admission transaction, decided by `auto_enqueue_review` :2998-3000, :3041, :3057-3063, :3080-3081. **Carrier, not incrementer.** |
| R5 | review approve | E5 | not `no_tester` | test row carrying `prev_task_id=review`, `reviewed_sha`, `fix_round` | queue admission transaction, decided by `auto_enqueue_test` :3255-3266 |
| R6 | `OPEN(n)` test row | E2 after approve | as R1 with the test row as leaf; the fix's next review is the one delta-review exemption of `_review_round_cap` :1127-1139 | as R1 / R2 | as R1 / R2 (same writers). Pinned by #967, #824. |
| R7 | any | E3 / E6 (no grant) | resolve component; `cyclic_lineage` → deny; **`CONTRADICTED` anywhere in the resolved component or in the fallback component → deny `durable_refusal_required:<kind>`** (P6 ordering, kept); no blocker, no shared exhaustion, not fresh root / independent PR → **admit**. `UNRESOLVED` and `UNBOUND` are facts here, not refusals. | unchanged state; row inserted | queue admission transaction. The gate writes nothing (`main` :459-461 returns `None`). |
| R8 | `CAP_REFUSED` or shared-exhausted component | E6 (no grant) | owner receipts / canary (:468-495) → `owner_gate:*`; `metadata_error` (:499-500); then `fix_budget_exhausted` (:501-503) | unchanged | **none**. HTTP → 409 (`server.py:3741-3747`); a cascade caller records it through R3. |
| R9 | any | E6 fresh root (self-root marker, no PR) or independent PR | only issue-wide owner authority applies (:462-497); unrelated exhausted/legacy rows do **not** block (#1092 chain scoping) | unchanged; row inserted | queue admission transaction |
| R10 | `CAP_REFUSED` (leaf = **review**) | E7 | grant schema (:504-521) → **durable proof on the leaf's own row first** (:528-544: `successor_refused` event with matching `lineage_terminal_reason`, or legacy proof) → root by stored edges (:546-558) → `review_already_used` / `extra_round_finding_reused` (:560-573) → child exists (:575-580) → `k ≥ 2` → `extra_rounds_exhausted` (:581-582) → `review_not_from_previous_round` (:585-586) → issue/repo/nonretroactive/technical (:588-605) | `EXTRA(k+1)`; row inserted | **`record_lineage_extra_round`** inside the admission transaction (`queue.py:3560-3561`), event on the root |
| R11 | `CAP_REFUSED` (leaf = **test**) | E7 | identical guards to R10, proof query on the **test row's own** `successor_refused` event; a test row without its own durable refusal stays `durable_refusal_required` | `EXTRA(k+1)` | same writer as R10. **This is the #1126 change** (`main` :526 denies by type). |
| R12 | `INFRA_FAILED` (leaf = bound fix row or admitted extra round) | E7 | row is `BOUND` or admission-named (`_fix_lineage_row`); last end event is `dispatcher_failed`/`force_failed` with a reason in the durable set; a worker `result` is never proof; then R10's uniqueness, cap, descent and scope guards | `EXTRA(k+1)` | same writer as R10. Approved in P6; see §3 for the one-owner requirement on the reason set. |
| R13 | any | E6 / E7 | `CONTRADICTED` evidence on any row of the resolved or fallback component: `fix_root_mismatch` (stored root/alias ≠ bound ancestry), `fix_round_mismatch` (context ≠ id), `fix_parent_mismatch` (context ≠ bound parent), `ambiguous_fix_producer` (two producers claim one row). **Evaluated before** `UNRESOLVED`/`UNBOUND` classification and before R7's ordinary admit. | unchanged | **none** (refusal only). Evidence it reads is immutable: first receipt seq, task id, admission event. |
| R14 | any | E6 / E7 | an ancestor named by a stored edge does not exist and no `CONTRADICTED` fact exists | E6: admit as R7 (an absent historical root is not a contradiction — the #244 round trip, whose review names `impl-1` which never existed). E7: deny `unresolved_lineage_reference` (`main` :499-500 / :557). Never downgrades R13. | none |
| R15 | `EXTRA(2)` | E7 | third grant | deny `extra_rounds_exhausted` (:581-582). The only future door is #1216 item 5 (RCA-backed corrective admission on the same lineage, DESIGN category requires an approved design ref); **not designed here**, its writer will be a new typed admission event in the same admission transaction. | none |
| R16 | any | E6 / E7 while an implement sibling is active (`pending/queued/waiting_pool/in_progress/claimed`) with the same PR or the same (root, finding) | sibling identity from `BOUND` edges only | deny `sibling_active:<survivor>`; grant **not** recorded | **`lineage_sibling_refused`** event committed alone (`queue.py:3552-3559`) — the only evidence write a refusal makes |
| R17 | `HELD` | E6 / E7 | held receipt (`owner_gate:receipt`, `owner_gate:receipt_corrupt`), `owner_gate:canary_HELD`, `owner_gate`, `excluded_capability`, `unknown_capability*`, `nonretroactive_lineage`, `conflicting_lineage_*` | deny with that reason | none (cascade callers record via R3) |
| R18 | any | E9 / E10 / E11 | `memory_delivery` is server-owned (422 on client supply), not in `_LINK_KEYS`, not `fix_round` | **lineage state unchanged** | server dispatch / `credit_result` `patch_context`; re-dispatch `json_remove` (`queue.py:7882-7888`). Invariant: the gate ignores the key; A01 never writes an edge key or the counter. |
| R19 | precheck snapshot | E12 (incl. A01's E9/E11 on a row in the project) | `PRAGMA data_version` moved | precheck result discarded; the locked path re-reads changed rows (`refresh_project_rows` reuses unchanged text) and decides again, ≤3 attempts then decides under the lock | **the locked path** (`queue.py:3531-3551`) |

Writer uniqueness check: R1/R4/R5/R7/R9 insert rows through one transaction; R2/R3 share `record_successor_refusal`; R10/R11/R12 share `record_lineage_extra_round`; R16 has `lineage_sibling_refused`; R18 has the server's delivery writers; R8/R13/R14/R15/R17 write nothing. No state transition has two writers. The counter has one incrementer (R1 :2206-2209) and two carriers (R4, R5) that copy without arithmetic; the bound id `fix-<parent>-r<n>` is the authoritative value and the context copy must equal it (R13 `fix_round_mismatch`).

## 3. Reconciliation with what was approved (P6 `50967123`) and the frozen head (P5 `a3d79ea3`)

Line ranges for P5 are the new-file ranges from `git diff cc0c077f a3d79ea3 -- src/agent_crew/lineage_human_gate.py` hunk headers.

| Behaviour | Where in P6/P5 | Decision | Why |
|---|---|---|---|
| Producer binding of cascade fix rows by first receipt `caller_provenance='cascade'` + deterministic id; `fix_round`/`prev_task_id` normalised to the bound values | P5 `_lineage_receipts` :193-206, `_producer_bound_rows` :208-313 | **kept** (rows R13, facts `BOUND`) | the only immutable evidence of who produced a round; mutable context (`patch_context`) proves nothing |
| Hard producer refusals `fix_round_mismatch`, `fix_parent_mismatch`, `fix_root_mismatch`, `ambiguous_fix_producer` | P5 :208-313; admissions root check :829-833 | **kept** (R13) | the stated #1215 acceptance "hard producer refusals win" |
| Error priority in `_resolved_chain`: hard > other metadata > `unknown_fix_producer`; `missing` does not downgrade a hard error; fallback merge keeps a hard fallback error | P6 fix `8f72a634→50967123`; P5 :374-389, :649-650, :663-673 | **kept** (R13 before R14) | ChatGPT's P1 on `8f72a634` was exactly this masking; approved at P6 |
| Missing ancestor → `unresolved_lineage_reference`, not `fix_root_mismatch`, unless a hard error already exists | P5 fix commit `a3d79ea3` (`5db4c222→a3d79ea3`, +9/−2 in `_producer_bound_rows`) | **kept** (R14) | restores the #244 round trip whose review names a root that never existed; an absence cannot prove a contradiction |
| `_UNKNOWN_FIX_PRODUCER` deferred for ordinary admission and sibling identity; required for extra-round authority | P6 `8f72a634`, P5 :18-26 | **kept** (R7 facts; R10-R12 require `BOUND`/proof) | manual/legacy/retry fix chains (#649/#793/#824/#967 tests) must stay admissible without claiming authority |
| Predecessor kinds for E7: `review`, `test` | P5 :780-795 | **kept** (R10, R11) | #1126's stated smallest fix |
| Predecessor kind `implement` with `durable_failure_terminal` + `_DURABLE_FAILURE_REASONS` | P5 :409-460, :790-795 | **kept as approved** (R12) with one change: the reason set must have **one owner**. P5 spells the reasons as a second literal set in the gate; the dispatcher writes them (`queue.py:6528-6531` `dispatcher_failed`, `:10849/:10884` `force_failed`). The code round must import or share the dispatcher's definition, or add a parity test (T-M4). Not verified here whether a shared constant exists. | two literal copies of one reason set is the same two-writer defect at the vocabulary level |
| `active_implement_sibling` raises `LineageHumanGateError` for hard errors found during the identity walk | P5 :85-86, :99-100 | **changed → dropped**: the sibling gate consumes `BOUND` rows but does not raise producer refusals. R13 is evaluated once, by the lineage gate, which runs first in both the precheck and the locked path (`queue.py:3314-3322`). | two raise sites for one refusal are two deciders of one transition; ChatGPT's P1 already showed the sibling walk cannot be relied on to catch the case (`identity()` returns `None` for an implement predecessor, :68) |
| `_legacy_lineage_end_refusal` child check and the `review_already_used` child check read the parsed snapshot instead of SQL `json_extract` over `tasks` | P5 :547, :842-846 | **kept** | #1194: one consistent read; the SQL path also tripped on malformed JSON in unrelated rows |
| `tests/unit/test_issue_1194_lock_hold_r2.py::test_malformed_unrelated_context_behaves_as_before` expectation changed from `sqlite3.OperationalError` to admitted | P5 diff of that file (+3/−5) | **kept** | consistent with `test_issue_1194_lineage_read_once.py::test_malformed_context_in_unrelated_row_is_ignored` on `main`; the old expectation pinned an accident of the SQL path, not a contract |
| Admission events: `root_task_id` must equal the event's `task_id` | P5 :829-833 | **kept** (R13 `fix_root_mismatch`) | the event is the root's immutable record |
| #1197 (`08899de7`, closed) component-wide refusal of missing producer proof | superseded by P6 | **dropped** | caused the seven regressions |
| `main` :526 review-only predecessor | `main` | **changed** (R11) | the #1126 defect |
| Everything in §1 not named above (counter, cap in force, grant narrowing, `record_successor_refusal` first-refusal semantics, owner/canary order, 2-round cap, descent rule, non-retroactivity, technical refusal) | `main` | **kept unchanged** | #1081 c-r authority; no new policy (owner 4085) |

Not reconciled here (out of scope, named so nobody reads silence as approval): the post-approval merge-main / conflict-only round (#1126 comment c7631018307, 2026-12-11T18:43Z and the P1 raise at 00:53Z) and #1216 item 5. Both need a new admission kind; R15 marks the door.

## 4. Test map

"main" = exists on `3b9cf41d`. "P5" = exists only on `a3d79ea3` (`tests/unit/test_issue_1126_extra_round_terminal.py`, author-reported 55 tests; not on main). "missing" = no test today. Nothing here was run by this task.

| Row | Pins it today | Missing |
|---|---|---|
| R1, R2 counter + cap | main `test_issue_244_auto_fix.py`: `test_round_counter_starts_at_one_and_is_recorded`, `test_the_round_past_the_cap_does_not_enqueue`, `test_the_last_allowed_round_still_enqueues`, `test_zero_rounds_disables_the_transition`, **`test_the_counter_survives_the_round_trip_through_a_new_review`** (:285-316; review's `prev_task_id="impl-1"` never exists — also pins R14/E6); `test_exhausting_the_budget_says_so_on_the_pr`; `test_issue_1039_fix_round_grant.py` (grant narrowing, `fix_grant_exhausted`, successors carry the grant, POST allowlist) | T-M1: round trip where the fix rows also carry `lineage_root_task_id` aliases to the absent root (R13 vs R14 boundary) |
| R3 (#1095) | main `test_issue_1095_cascade_gate_refusal.py`: `test_real_cascade_allows_second_but_not_third_extra_round`, `test_gate_refusal_never_becomes_generic_lineage_end` (4 reasons), `test_generic_enqueue_error_remains_failure`, `test_sibling_successor_errors_are_durable`, `test_refusal_persistence_failure_is_not_silent`; `test_issue_1095_resume_outcomes.py::test_current_error_and_refusal_preserve_historical_cap` | — |
| R4, R5, R6 carriers + post-approval test fix | the restored IDs: `test_issue_649_mandatory_risk.py::test_cascade_chain_keeps_root_tier_and_declaration` (cascade.fix → retry → test chain admitted, tier inherited), `test_issue_824_test_pin_after_prep_error.py::test_test_from_two_round_fix_chain_carries_the_approving_review_pin` (two manual fix rounds, test carries `fix_round=2` and the approving sha), `test_issue_967_review_round_cap.py::test_post_approval_test_fix_gets_one_delta_review_with_bounded_fix_rounds` (delta exemption once, third round refused), `test_issue_793_work_intent.py::test_second_request_changes_in_lineage_still_vetoes_success`, `::test_timed_out_fix_superseded_by_completed_retry_reaches_success` (`original_task_id` retry provenance), `::test_retry_fix_without_approve_rereview_still_vetoes`, `::test_http_redispatched_fix_does_not_supersede_without_provenance` (second HTTP fix off one review, same `fix_round`, is `UNBOUND` and admitted but does not supersede) | — |
| R7 ordinary admission with `UNBOUND`/`UNRESOLVED` facts | main `test_issue_1081cr_lineage_admission.py::test_normal_unexhausted_lineage_unchanged`, `::test_ordinary_truncated_legacy_chain_preserves_main`, `::test_unexhausted_legacy_reference_does_not_add_new_policy`, `::test_ordinary_independent_fix_preserves_shared_authority`; P5 `test_ordinary_manual_fix_chain_does_not_claim_extra_round_authority`, `test_cascade_fix_with_missing_historical_root` (parametrized), `test_patched_fix_labels_are_not_proof` | — |
| R8 `fix_budget_exhausted` | main 1081cr `::test_two_rounds_require_their_own_refused_review`, `::test_same_pr_exhaustion_blocks_but_other_pr_is_independent`, `::test_cap_refusal_survives_default_branch_replay`, `::test_context_overwrite_cannot_hide_durable_cap_refusal`, `::test_no_pr_marker_inherits_exhaustion`, `::test_pr_self_root_marker_cannot_reset_exhaustion`, `::test_missing_direct_predecessor_cannot_reset_exhausted_pr`; `test_issue_1194_lock_hold_r2.py::test_lineage_refusal_without_the_write_lock` | — |
| R9 fresh root / independent PR (#1092) | main 1081cr `::test_fresh_root_on_exhausted_issue_is_admitted` (4 root markers; old history carries an unresolved legacy root), `::test_fresh_chain_ignores_unrelated_legacy_capabilities`, `::test_old_root_is_not_retroactively_authorized`, `::test_unrelated_issue_receipt_still_blocks_extra_round` (fresh_root both ways), `::test_unrelated_issue_canary_hold_still_blocks_extra_round`, `::test_unrelated_missing_root_does_not_poison_second_chain`, `::test_resolved_chain_remains_independent_of_exhausted_pr`; `test_issue_1095_lineage_scope.py::test_j808mm_fresh_existing_pr_against_exhausted_pr444`, `::test_pr810_refusal_ignores_terminal_issue705_history` | T-M5: live acceptance of #1092 (athena succ3 on 8114) is recorded nowhere in tests; stays an issue-level acceptance |
| R10 extra round after review refusal | main 1081cr `::test_committed_review_waits_for_cascade_refusal`, `::test_approve_result_and_tester_never_authorize_extra`, `::test_missing_and_malformed_authority`, `::test_http_grant_schema_and_typed_conflict`, `::test_port_cap_also_produces_durable_admission_authority`, `::test_preexisting_child_blocks_grant_even_without_admission_event`, `::test_admission_event_rolls_back_if_task_insert_fails`, `::test_1103_durable_refusal_proof`, legacy proof trio `::test_legacy_*`; `test_issue_1194_lineage_read_once.py::test_extra_round_admitted`, `::test_refused_without_durable_refusal`; `test_issue_1194_lock_hold_r2.py::test_admitted_extra_round_reads_project_rows_outside_the_lock`, `::test_commit_between_check_and_lock_is_re_decided_under_the_lock` | — |
| R11 extra round after **test** refusal (#1126) | main: **negative only** — `test_issue_1194_lineage_read_once.py::test_refused_with_test_row_predecessor` (a test row **without** its own durable refusal → `durable_refusal_required`; stays valid under R11). P5: `test_refused_test_row_after_approve_admits_extra_round`, `test_test_row_without_durable_refusal_refuses`, `test_caller_marker_on_test_row_is_not_proof`, `test_third_round_via_refused_test_row_is_exhausted`, `test_finding_reused_across_review_and_test_row`, `test_cascade_fix_of_refused_test_row_admits_after_provider_limit` | T-M2: HTTP 409 shape for the test-row path (`server.py:3741-3747`), mirroring `test_http_grant_schema_and_typed_conflict` |
| R12 extra round after durable infra/provider failure | P5: `test_provider_limit_fix_row_admits_extra_round`, `test_infra_fix_row_admits_extra_round`, `test_merit_or_unknown_fix_failure_refuses`, `test_transient_max_retries_refuses_for_either_kind`, `test_post_spawn_dispatcher_exception_refuses`, `test_prelaunch_dispatch_exception_admits`, `test_root_implement_provider_limit_refuses`, `test_worker_self_reported_provider_limit_is_not_proof`, `test_completed_fix_row_refuses`, `test_provider_limit_round_counts_toward_the_same_cap` | T-M4: parity of `_DURABLE_FAILURE_REASONS` with the dispatcher's written reasons (§3) |
| R13 hard producer refusal first | P5: `test_cascade_fix_cannot_redirect_its_producer` (parametrized), `test_cascade_receipt_without_recognizable_producer_identity_refuses`, `test_unknown_producer_does_not_mask_contradictory_producer`, `test_unresolved_reference_does_not_mask_contradictory_producer` (parametrized), `test_cascade_mutation_in_ancestor_refuses`, `test_malformed_cascade_ancestor_is_isolated`, `test_ambiguous_extra_round_events_refuse`, `test_extra_round_root_marker_patch_refuses`, `test_extra_round_cross_root_patch_refuses_and_preserves_budget`; main 1081cr `::test_malformed_link_cannot_hide_exhausted_root_marker` | T-M3: ChatGPT's combined case on real enqueue — a finished bound fix patched with `fix_round=2` **and** `fallback_of=<missing>` then an ordinary successor → typed hard refusal (P5 claims `test_unresolved_reference_does_not_mask_contradictory_producer` covers it; confirm the parametrization includes an E6 successor, not only E7) |
| R14 unresolved reference | main 1081cr `::test_missing_reference_in_own_exhausted_chain_denied`, `::test_no_pr_unresolved_identity_cannot_reset_exhausted_issue`; `test_issue_1194_lineage_read_once.py::test_malformed_context_in_the_chain_keeps_its_metadata_error`; P5 `test_cascade_fix_with_missing_historical_root`; and **`test_the_counter_survives_the_round_trip_through_a_new_review`** for E6 | — |
| R15 cap 2 | main 1081cr `::test_two_rounds_require_their_own_refused_review`; `test_issue_1095_cascade_gate_refusal.py::test_real_cascade_allows_second_but_not_third_extra_round`; `test_issue_1095_lineage_scope.py::test_changed_issue_after_two_rounds_cannot_reset_count`; P5 `test_third_round_via_refused_test_row_is_exhausted` | #1216 item 5 corrective door: no test, by design (not designed here) |
| R16 sibling | main `test_issue_1081cs_sibling_identity.py` (7 tests), 1081cr `::test_concurrent_admission_serializes_and_reports_survivor`, `::test_sibling_refusal_cannot_start_parallel_second_round`, `test_issue_1194_lock_hold_r2.py::test_refusals_with_evidence_still_write_it_in_one_transaction` | — |
| R17 held | main 1081cr `::test_excluded_unknown_and_owner_gated_lineages`, `::test_unsigned_owner_claim_cannot_bypass_lineage_gate`, `::test_verified_scoped_owner_receipt_can_admit`; `test_issue_1194_lineage_read_once.py::test_earlier_held_receipt_wins_over_later_malformed_gate_state`, `::test_malformed_gate_state_reached_first_fails_closed_typed` | — |
| R18 A01 writes are not lineage | A01 tests pin the key's reservation (`test_issue_941_task_context_admission.py` +9, `test_issue_1198_integration_p1.py`); none asserts the gate ignores it | T-M6: a bound fix chain whose rows carry `memory_delivery` pending/proof and a re-dispatch removal → identical admission decisions and identical `lineage_extra_round_admitted` fields |
| R19 re-decision across a concurrent commit | main `test_issue_1194_lock_hold_r2.py::test_commit_between_check_and_lock_is_re_decided_under_the_lock`, `::test_other_writer_commits_while_the_precheck_computes`, `::test_refusal_read_across_a_commit_is_decided_again`, `::test_data_version_sees_another_connections_commit_without_a_transaction` | T-M7: the concurrent writer is A01's `patch_context(memory_delivery)` on a row of the same component (today the tests use an unrelated insert) |

The seven restored regression IDs (rows R4–R6) and `test_the_counter_survives_the_round_trip_through_a_new_review` (R1/R14) are the acceptance IDs the code round reports **by name**, on the merged base, together with the full suite; counts alone do not close this lineage (Alfred c7642924495).

### 4b. Same-class issues as rows

| Issue | Row(s) | State on `3b9cf41d` | Note |
|---|---|---|---|
| #1092 gate joins by issue number | R9 (fresh root / independent PR admitted despite exhausted same-issue rows), R17 (issue-wide owner authority still applies) | the chain-scoped checks exist (`main` :396-408, :413-425, :459-461, :588-605) and are pinned (§4 R9 row); the authority closure at :353-379 is still issue-wide **by design** for owner receipts and canary holds, which #1092 asks to keep | issue stays open for live acceptance (8114 succ3); no row change proposed |
| #1095 cascade denial recorded as durable refusal | R3 | implemented (`pipeline.py:2545-2549`), pinned by `test_issue_1095_cascade_gate_refusal.py` | the `cascade_enqueue_failed` path survives only for untyped exceptions (R3 second clause) |
| #1039 per-lineage `fix_round_grant` at auto fix-enqueue | R1 (cap in force), R2 (`fix_grant_exhausted`), R10–R12 (the grant refusal is extra-round authority via `_TERMINAL_PREFIXES` :112) | implemented (`pipeline.py:1351-1374`, :2149-2151, :2322-2345), pinned by `test_issue_1039_fix_round_grant.py` | narrow-only; a successor can never widen (R1 guard) |

Not same class and not covered: #924, #1008, #1117, #1120, #1123, #1171 (per the dispatch).

## 5. Negative scenario: the full-suite gate fails on code built from this design

If the code round that starts from `a3d79ea3` and implements §2–§3 fails the paired full suite on the then-current `main` (new failures by ID, including any of the seven restored IDs or the #244 round trip), that is a **design failure of this document**, not a fix round:

1. The result is posted as `failed` with the failing IDs and the merged base sha. No fix successor is created (R2/R3 apply to the code lineage as usual; the cap stays as it is).
2. #1126 returns to **design approval**: this file is revised (new rows or corrected guards/writers), and ChatGPT reviews the revision. The revision must say for each failing ID which row it contradicted.
3. No further code rounds, no superseding root and no cap reset are admissible until the revised design is approved (Alfred c7649494239 item 1; #1216 item 5 for the admission record it requires).
4. The frozen head `a3d79ea3` stays the only code starting point; a revision reuses it or says which hunk it drops and why.

## 6. What the code round does after approval (for the implementer, not for this task)

- Start at `a3d79ea3`, via the #1216 item 5 corrective admission (RCA finding = alfred#405 c7649494239; design ref = this file at its approved sha).
- Touch `src/agent_crew/lineage_human_gate.py` and tests only. Apply §3's two changes (one owner for the durable reason set; no raise in the sibling walk) and add T-M1…T-M7 where they are not already in P5.
- Report: the seven restored IDs and `test_the_counter_survives_the_round_trip_through_a_new_review` by name; the lineage gate files (`test_issue_244_auto_fix.py`, `test_issue_1081cr_lineage_admission.py`, `test_issue_1081cs_sibling_identity.py`, `test_issue_1194_*`, `test_issue_1095_*`, `test_issue_1126_extra_round_terminal.py`) by count; the paired full suite against `main` with 0 new failures by ID. The full suite is the tester's gate, not the implementer's.
