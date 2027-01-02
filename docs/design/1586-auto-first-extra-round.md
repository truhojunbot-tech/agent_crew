# The crew writes the first extra fix round itself (#1586)

Status: design for review. No code in this commit; the build goes on this PR after approval.

## Problem

After a refused review, `auto_enqueue_fix` writes the fix row at once (median wait 0 min). When the automatic
budget is used up it stops, and the coordinator writes the first extra round (x1) by hand. On 8114 in 48 h, 14 such
rows waited a median of 46 min, 15.0 h in total. x1 is already authorised for every project (alfred#405
c8094649816), and the hand-written row only repeats the review's findings.

## Rule

When the automatic budget of a lineage is used up by a refused review, and the lineage has had no extra round, the
crew writes the x1 row itself. Everything that stops a hand-written x1 today stops this one.

| | today | with the switch on |
|---|---|---|
| automatic round | crew | crew |
| first extra round after a refused review | by hand | crew |
| first extra round after a failed test | by hand | by hand |
| second extra round and later | by hand | by hand |

## Changes

### 1. Producer: `auto_enqueue_fix` in `pipeline.py`

At the existing budget stop, non-canary branch only, and after all earlier stops (findings-only, default branch, terminal
PR, stale head, cross project), which do not change:

1. Record the durable refusal (`record_successor_refusal`), as today. The gate needs it as proof.
2. If every condition below holds, build the x1 row and enqueue it through `_enqueue_with_inherited_risk`, the
   path of the automatic fix row:
   - `auto_first_extra_round` is 1 in the project's `limits.json`;
   - the stop is `fix_rounds_exhausted`. `fix_grant_exhausted` is a tighter budget someone set for this lineage, so
     it stays by hand;
   - the refused row is a review with verdict `request_changes`, at least one finding and a stored
     `chatgpt_reply_comment_id`. That id is the grant's `finding`, which the gate already resolves against the row;
   - the root row carries an explicit `risk_declaration`.
3. Call `_record_successor_refused` as today. It already sends no notice when the review has a successor. So a
   refusal of the x1 row, for any reason, ends in today's notice, with the gate's reason added to its text. The
   "budget is used up" PR comment is skipped only if the x1 row exists.

The row has the text, branch, PR, builder and reviewer binding the automatic row would have. The common part of the two
is moved into one helper, not copied. The task id is fixed: `<fix_task_id(review, round)>-x1`. A second delivery of
the same result hits the primary key. A cancelled x1 row also keeps its id, so a replay never brings it back.

`_technical_refusal` refuses a row without an explicit risk declaration, and today the inherited one is written
only after the enqueue (#578 keeps it out of the broker payload). For this row it is in the context before the
enqueue, with `inherited_from`. Nothing is invented: no explicit declaration on the root means no x1 row.

### 2. Grant

The existing 405-v1.1 `technical_extra_round`, with no new kind:

- `authorizer`: the signer from `lineage_authorizers(project)`. If the map cannot be read, no row is written.
- `issued_by: "crew"`: new and optional. It is stored in the admission event, so automatic grants can be told apart.
- `finding`: the review's reply comment id. `decision`: that comment's URL.
- `failure_rca`: category `UNKNOWN`, which the gate accepts only together with `next_proof`. The crew has no cause
  analysis and says so. `observed` is the findings, `evidence_ref` the review's task id, and `next_proof` is the
  first step the builder gets today: reproduce each finding and name the shared cause before changing code (#1518).

**Why this is not a forged signature.** The coordinator delegates x1 by setting the switch in its own project's
file; the default is off. The event records who issued the grant. The crew can use the delegation once per lineage and
for nothing else.

### 3. Gate: `admit_lineage_extra_round`

One added check, where the spent rounds are counted under the write lock: if `issued_by` is `"crew"`, refuse with
`auto_extra_round_not_first` unless the lineage has 0 extra, corrective and terminal rounds, including those in
`cap_inherited_from`. It also refuses `issued_by: "crew"` on any other grant kind, on a replacement and on a design
round. The check only adds refusals. All caps, owner holds, STOP, receipts, the sibling check and the pool gate read
the row as they read a hand-written one.

### 4. Setting

`limits.py`: `"auto_first_extra_round": (0, 0, 1)`. Only the value 1 turns it on. Read at each refusal, so turning it
off needs no restart.

## Fit with #1092

The new rule allows two automatic steps per lineage. When it enforces, this row is the second of them, and the
grant and section 3 are removed. Until then the shadow must read this row as an ordinary automatic step.

Building it only inside #1092 would be smaller, but that rule first enforces after its shadow read on
2027-01-04, and the 15 h per 48 h would go on until then.

## Failure cases (each is one test)

1. Switch absent, 0 or 0.5: no x1 row; the notice and the comment are as today.
2. Second refusal, switch on: exactly one x1 row with the same branch, PR, builder and reviewer; no notice, no comment.
3. The same result delivered twice, or two deliveries at once: one row.
4. The x1 round is refused too: no second automatic row; today's notice is sent.
5. The lineage has an extra, corrective or terminal round, its own or inherited: refused under the lock.
6. A hand-written extra round commits between the producer's read and its enqueue: the automatic one is refused.
7. Owner hold, `human_gate_required`, `safety_or_live_change`, risk tier 3, STOP, or no explicit declaration on the root:
   no x1 row. The notice names the reason.
8. Failed test, review without a stored reply id, review without findings, `fix_grant_exhausted`, canary stop: no x1 row.
9. The coordinator cancels the x1 row before it starts and posts an own one for the same review: admitted as
   today after a release. A replay does not bring the automatic row back.
10. The signer map is missing or names two signers: no x1 row, notice sent.
11. The findings quote a phrase like "superseding" with an issue number: the row is admitted, not read as a superseding
    root. Seen live on #1584 on 2027-01-02. The row has a stored predecessor in the same lineage, so quoted review
    text must not make it a root. The findings go only into `review_findings` and the description uses a neutral
    form of such a phrase; the gate's text check itself does not change.
12. Pool closed: the row waits in `waiting_pool` like any fix row.
13. The #1092 shadow answer for the x1 row is no refusal.

## Out of scope

x2 and later, failed tests, reviews without a stored reply id (Claude or Codex reviews; 1 of 14 in the
sample), any change of a cap.

## Rollout, rollback and measure

Roll 8105 with the switch off, turn it on there, see one live x1 row, then 8114. Rollback: set 0.

Done on 8114 over 7 days: median wait under 2 min from a refused review to its first extra round (46 today); 0
automatic second or later extra rounds; 0 automatic rounds past a hold, STOP or cap.

Size: about 120 production lines, 10 of them in the gate.

Prior art: BORROW the automatic fix row and the 405-v1.1 grant; no new store, role or round type.
