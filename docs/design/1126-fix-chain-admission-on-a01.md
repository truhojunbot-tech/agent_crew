# Fix-chain admission on A01 — integrated amendment

This revision reconciles parked #1218 with the governing Alfred amendment
[c7652320559](https://github.com/truhojunbot-tech/agent_crew/issues/1126#issuecomment-7652320559),
ChatGPT's design approval
[c7653061147](https://github.com/truhojunbot-tech/agent_crew/issues/1126#issuecomment-7653061147),
and the #1217 RCA
[c7651470428](https://github.com/truhojunbot-tech/agent_crew/pull/1217#issuecomment-7651470428).
The preserved #1218 reference is `66fbe9dd7de84d909fcf6c3b3c7a3424ee034dc3`.
The integrated code starts at `b65a3fd5de2b56b3ecb2b4f0bf59e86d02dfa826`,
merging main without rebasing. It supersedes #1217; it does not reset its cap.

## Ownership and sequence

The single integrated round owns **L1, L2, L3, R11, R2' and R12**. This
supersedes the former allocation of predecessor-kind acceptance to #1126 and
the former R12 provider-failure transition. R12 below is specifically the
approved cancellation release, not a provider-hold bypass. Producer binding
from frozen #1215 (`a3d79ea3`) remains the later #1126 consumer's work.

1. The exact amendment comment receives independent design approval.
2. Codex implements the integrated correction; ChatGPT independently reviews it.
3. The coordinator compares full suites, merges and serves on 8114 and 8105.
4. The coordinator runs the named, evidence-bound backfill hooks and admits
   #1126 through the served gate. #1218 stays parked; this file is reconciled here.

This is inherited round 3, the last round. A review failure returns the lineage
to RCA. No further root, automatic follow-up, cap reset or live release is
created by this implementation.

## Resolution and approval invariants

**L1:** Every explicit ancestry reference must resolve. Missing/unreadable
ancestors, cycles and depth over 256 return unknown, never a root with zero
history. Invalid inherited counters are `UNKNOWN_LINEAGE:cap_history`.
Malformed fix counters are `UNKNOWN_LINEAGE:fix_round`. Ordinary legacy
in-budget admission retains its existing contract; unknown history never
supplies extra-round or supersession authority.

A stored `prev_task_id` does not bypass declared supersession. A successor may
reuse a prior supersession only after resolving every declared target and
proving that the predecessor's stored root already inherited those exact roots.
Otherwise the RCA and its lineage-bound evidence are required again.

### Replacement roots (#1420, amendment to #1216)

An implement root that replaces a PR must carry a valid `failure_rca`.
The gate resolves `failure_rca.superseded_pr` against the stored lineage and
checks the failure evidence. It keeps the RCA and stamps the full cumulative
`cap_inherited_from` history. On a new PR, that root can use one technical
extra round (x1) and one corrective round. Both still require their own
durable refusal and valid grant. A second x1 returns `extra_rounds_exhausted`
and a second corrective returns `corrective_rounds_exhausted`.

A root ID alone gives no fresh allowance. A replacement linked to another
task through any ancestry field keeps inherited usage. The gate checks PRs
on every row in the replacement lineage, including the refused review or
test, against both stored PR fields on other lineages. A reused PR or
conflicting local PR fields prevent a fresh allowance. Changing the requested
PR cannot restore a spent x1.

Ordinary automatic fix usage and the #1391 terminal ladder continue to carry
across replacements. Once a root spends its own terminal round, the gate
refuses further grants on that root with `terminal_rounds_exhausted`.

Each repository issue allows two replacement roots. Admission counts distinct
roots across the stored replacement links in both directions, including forks
and chains that change issue numbers. Separate PR chains on the same issue
share this limit. Each new PR supersession stamp consumes a slot even when
the request names another parent. The original root and successors reusing a
prior stamp consume no slots. A third replacement returns HTTP 409
`LINEAGE_HUMAN_GATE` with reason
`replacement_roots_exhausted:design_round_required`.

### Design approval

**L2:** DESIGN corrective admission requires an approved design review, explicit
issue/repo and an exact `design_binding` shared by the RCA and stored review.
An implementation review, absent metadata or a different head is unresolved.
For a PR artifact, the binding is:

```json
{"kind":"pr","pr_number":1218,"head_sha":"<40-hex exact reviewed head>","artifact_path":"docs/design/1126-fix-chain-admission-on-a01.md"}
```

The review's `reviewed_artifact_kind` must be `design` (legacy stored
`artifact_kind: design` is also recognized), its PR must match, and its
`reviewed_sha` must equal that head. A comment amendment uses
`{"kind":"comment","comment_id":7652320559,"revision":"<exact revision>","scope":"<exact approved scope>"}`
instead. All three fields are required and must match the stored review.
Approval of that comment is not approval of the parked PR or implementation.
New review tasks keep `artifact_kind: review` for their result contract and
carry `reviewed_artifact_kind: design` and `design_binding` as review metadata;
this does not introduce a new task result artifact contract.

## Transition rows and sole writers

| Row | Input and guard | Result | Sole writer / owner |
|---|---|---|---|
| R1 | Actionable review/test failure, within ordinary cap | Deterministic fix successor carrying the incremented round | Existing pipeline → queue enqueue |
| R2 | Ordinary cap exhausted | Durable cap refusal, original history retained | `queue.record_successor_refusal` |
| R2' (a) | Failed test row, authoritative persisted cap refusal | Eligible as a refusal predecessor, subject to all remaining guards | Same `record_successor_refusal`, reached by existing `auto_enqueue_fix` |
| R2' (b) | Failed test row without proof | `REFUSAL_RECEIPT_MISSING`; fail closed | Same writer for named backfill; gate otherwise refuses without mutation |
| R2' (c) | Non-cap infrastructure failure | No cap refusal; existing infrastructure retry path | Existing retry machinery |
| R3 | Typed successor admission refusal | Durable typed diagnostic, not cap authority unless exact cap reason | `record_successor_refusal` |
| R4–R6 | Review, retry and test carriers | Preserve round and ancestry; post-approval delta review keeps its existing bound | Existing pipeline carriers |
| R7 | Ordinary unexhausted legacy chain | Existing ordinary admission; no claim of extra-round authority | Queue enqueue |
| R8 | Exhausted chain, no grant | Refuse `fix_budget_exhausted` | Gate, no write |
| R9a | Independent root/PR | Existing isolation, still subject to issue-wide owner holds | Queue enqueue |
| R9b–c | Declared supersession | L1 resolution, RCA and inherited history. At most two replacement roots per issue | Queue admission transaction stamps `cap_inherited_from` |
| R10 | Refused review predecessor | Exact durable refusal plus valid technical/corrective grant | `record_lineage_extra_round` |
| R11 | Refused **test** predecessor | Same own-row proof and grant as R10; missing proof is R2'(b) | Same `record_lineage_extra_round`; integrated owner |
| R12 | Cancelled, never-dispatched extra-round admission with complete evidence | One `lineage_extra_round_released`; one distinct replacement attempt permitted | `cancel_with_binding` in its existing `BEGIN IMMEDIATE` transaction |
| R13–R14 | Producer contradiction / unresolved producer | Frozen #1126 producer-binding design remains later consumer work; this round does not invent that state machine | Later #1126 gate integration |
| R15a | Technical extra-round cap | Two effective slots including inherited usage, or one local x1 for a qualifying replacement | Gate, no new counter writer |
| R15b | Corrective grant after cap | Independent reviewer, per-task escalation, RCA, and L2 for DESIGN. One per lineage, with one local slot for a qualifying replacement | Same `record_lineage_extra_round` |
| R16 | Active implement sibling | Existing sibling refusal | Existing queue transaction |
| R17 | STOP/HOLD/CEA/pool/owner/independent-review restrictions | Retained; release conveys no exemption | Existing authorities |
| R18–R19 | A01 context delivery / concurrent commit | Delivery is not lineage authority; admission rechecks changed snapshots under lock | Existing delivery writers and admission snapshot |

Only the three exact cap reasons (`fix_budget_exhausted`,
`fix_rounds_exhausted`, `fix_grant_exhausted`) authorize R10/R11. An admission
refusal, missing receipt or infrastructure diagnostic cannot become cap proof.

## R12 transaction and one-shot semantics

Before cancellation mutates the row, the same writer lock reads:

- an active pending/queued task and exactly one original admission;
- all execution snapshots (claim, dispatch, attempt, lease, heartbeat, result),
  push and claim source;
- persisted claim/dispatch/end events;
- append-only receipt history, starting at sequence 0 / ISSUED, reaching QUEUED,
  with contiguous versions, attempt 1 throughout and no dispatch nonces;
- the dispatch nonce table itself, including unused nonces.

Absent receipt history or unknown/inconsistent state refuses release. A
replacement admission cannot itself be released. Cancellation, CEA revocation,
nonce spend, strict end-event write and release commit or roll back together.
The event binds the original admission event ID and its full root, predecessor,
finding and admitted task payload, plus the receipt version examined. The
cancelled row and original admission remain intact.

Every admission scan, finding-reuse check, child check and inherited-count read
uses the same exact release interpretation. The replacement must use the same
finding and a **distinct task ID**; it records `replaces_admission_event_id`.
The old task ID cannot be revived. Concurrent replacements serialize at queue
enqueue. The effective slot is transferred, not an extra cap grant. A second
release/replacement is refused, even if the replacement is also cancelled.

## Named repairs after serve

The coordinator runs `scripts/lineage/backfill_1216.py DATABASE TASK_ID`:

- athena issue 1060's failed test leaf;
- alfred `test-review-fix-review-impl-674-alfred-adapter-r0-r1-r1`;
- agent_crew `fix-design-1126-xr1-final-cl`.

The first two call `record_successor_refusal(backfill=True)`. Only a persisted
cap event or contemporaneous explicit cap evidence supplies state (a). A current
configuration or mutable marker is insufficient. Missing proof records state
(b); infrastructure failure returns state (c) without a refusal. Repeat calls
are idempotent. Original events and cap history remain intact.

The third calls `cancel_with_binding(release_backfill=True)` restricted to that
exact ID. It additionally requires the original cancellation event with a
pending/queued prior status, revoked receipt history, and the same complete
pre-dispatch proof. Incomplete evidence leaves the admission held. The hook
contains no SQL writes and fabricates neither receipts nor refusal evidence.

## Acceptance evidence

`test_issue_1216_integrated.py` covers the resolution and design-binding
matrices, unrelated stored predecessor regression, T-M8 technical/corrective
failed-test leaves, all three R2' states, cancel→normal enqueue, duplicate
replacement, cancellation versus claim, dispatched/unknown history refusal,
transaction rollback and named writer backfill idempotence.

The related #1081 admission, #1216 supersession, #1194 read-once, #1039 cap and
G12 cancellation suites remain regression gates. The full-suite comparison
against the exact main SHA is the coordinator/CI pre-merge gate; targeted
implementer results must not be presented as that comparison. Producer-binding
composition tests from #1218 remain required for the later #1126 consumer.
