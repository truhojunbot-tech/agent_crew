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

| | today | with the setting on |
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
   - `auto_first_extra_round` in the project's `limits.json` names the project's current signer (section 4);
   - the stop is `fix_rounds_exhausted`. `fix_grant_exhausted` is a tighter budget someone set for this lineage, so
     it stays by hand;
   - the refused row is a review with verdict `request_changes`, at least one finding and a stored
     `chatgpt_reply_comment_id`. That id is the grant's `finding`, which the gate already resolves against the row;
   - the root row carries an explicit `risk_declaration`;
   - every text field of section 2 can be filled from the stored row. If one is empty, no row is written.
3. Call `_record_successor_refused` as today. It already sends no notice when the review has a successor. So a
   refusal of the x1 row, for any reason, ends in today's notice, with the gate's reason added to its text. The
   "budget is used up" PR comment is skipped only if the x1 row exists.

The row has the text, branch, PR, builder and reviewer binding the automatic row would have. The common part of the two
is moved into one helper, not copied. The task id is fixed: `<fix_task_id(review, round)>-x1`. A second delivery of
the same result hits the primary key. A cancelled x1 row also keeps its id, so a replay never brings it back.

The row does not copy `issue_title` and `issue_body`: the gate searches both for a superseding phrase, and a hand-written
x1 does not carry them either. `issue`, `issue_url` and `repo` stay.

`_technical_refusal` refuses a row without an explicit risk declaration, and today the inherited one is written
only after the enqueue (#578 keeps it out of the broker payload). For this row it is in the context before the
enqueue, with `inherited_from`. Nothing is invented: no explicit declaration on the root means no x1 row.

### 2. Grant

The existing 405-v1.1 `technical_extra_round`, with no new kind. Complete example, for a review whose stored
`chatgpt_reply_comment_id` is the number 8296932602:

```json
{
  "grant_kind": "technical_extra_round",
  "authority_version": "405-v1.1",
  "issue": "truhojunbot-tech/agent_crew#1586",
  "source": "owner:17253",
  "authorizer": "agent_crew",
  "issued_by": "crew",
  "finding": "8296932602",
  "task_id": "fix-review-X-r2-x1",
  "decision": "https://github.com/truhojunbot-tech/agent_crew/pull/1587#issuecomment-8296932602",
  "failure_rca": {
    "finding": "8296932602",
    "category": "UNKNOWN",
    "observed": "Review review-X refused head 97c7df3d. Findings:\n- <finding 1>\n- <finding 2>",
    "expected": "Head of PR #1587 meets the acceptance of root task impl-X, and none of these findings occurs.",
    "root_cause": "Unknown. The crew wrote this round and made no diagnosis.",
    "corrective_strategy": "Reproduce each finding first. Then name the shared cause and fix every place with that cause.",
    "next_proof": "A failing reproduction of each finding at the refused head, and one line that names the shared cause.",
    "evidence_ref": "review-X",
    "acceptance": "A review by another provider family approves the new head, and the crew test passes at that head."
  }
}
```

- The stored id is a number, and the gate accepts only strings. The producer writes `str(id)` once and uses that
  value in both `finding` fields. `decision` is the stored `chatgpt_reply_url`, which must end in `issuecomment-<id>`.
- `observed` is the text block `_findings_block` gives the automatic row, trimmed. It is one string, not a list.
- `authorizer` is the name in the setting. `issued_by` is new and optional, and is stored in the admission event.
- Category `UNKNOWN` says that there is no diagnosis. The gate accepts it only with `next_proof`.

**Who signs.** The coordinator delegates x1 by writing its own name into its own project's setting. Without that
name there is no delegation. The event records the delegating signer and `issued_by: "crew"`. The crew can use it once
per lineage and for nothing else.

### 3. Admission

These checks act only on a grant with `issued_by: "crew"` and only add refusals.

1. **Shape.** `issued_by` is allowed only with the value `"crew"`, only on `technical_extra_round`, and not together
   with a replacement or a design round.
2. **Finding.** `finding` must equal the predecessor's own stored `chatgpt_reply_comment_id`. Today a resolvable
   `evidence_ref` is enough; that would not prove that the comment belongs to this review.
3. **First only.** In `admit_lineage_extra_round`, where spent rounds are counted: refuse with `auto_extra_round_not_first`
   unless extra, corrective and terminal rounds are all 0. The count includes `cap_inherited_from` and is taken
   before any replacement or reset exemption. A hand-written round that commits in between changes `data_version`, so the
   existing fence reads again.
4. **Delegation.** The gate already requires `authorizer` to be the current signer. `data_version` does not see a change
   of a file. So after `BEGIN IMMEDIATE`, next to the existing policy version check, the signer map and the setting
   are read once more: both must still equal `authorizer`. If not, the transaction is rolled back and the row
   is refused with `auto_extra_round_delegation_changed`. Two small local files, read only for this kind of row.
5. **Implement slot.** In `enqueue` the project's `max_open_implement` check is skipped for system successors. A row
   with ingress `cascade.fix` and `issued_by: "crew"` is not a system successor for this one check, so it meets
   the same `IMPLEMENT_SLOT_BUSY` as a hand-written x1. Its provenance and everything else stay. The automatic
   round and a retry of an admitted x1 row (ingress `retry.*`) keep their exemption.

Owner holds, STOP, receipts, caps, the sibling check and the pool gate read the row as they read a hand-written one.

### 4. Setting

`"auto_first_extra_round": "<signer>"` in `limits.json`, for example `"agent_crew"`. Absent or empty means off, and any
other type is off with the existing one-time warning. It is read live by a small reader next to `get_limit`, whose
table holds numbers only. If governance maps the project to another signer, the name no longer matches, the feature
is off, and every refusal sends today's notice with that reason until the new signer writes its own name.

## Fit with #1092

The new rule allows two automatic steps per lineage. When it enforces, this row is the second of them, and the
grant and section 3 are removed. Until then the shadow must read this row as an ordinary automatic step.

Building it only inside #1092 would be smaller, but that rule first enforces after its shadow read on
2027-01-04, and the 15 h per 48 h would go on until then.

## Failure cases (each is one test)

1. Setting absent, empty, a number or another bot's name: no x1 row; the notice and the comment are as today.
2. Second refusal, setting on, numeric stored reply id: the grant of section 2 is admitted by the real gate. Exactly one x1 row with the same branch, PR, builder and reviewer; no notice, no comment.
3. The same result delivered twice, or two deliveries at once: one row.
4. The x1 round is refused too: no second automatic row; today's notice is sent.
5. The lineage has an extra, corrective or terminal round, its own or inherited: refused under the lock.
6. A hand-written extra round commits between the producer's read and its enqueue: the automatic one is refused.
7. Owner hold, `human_gate_required`, `safety_or_live_change`, risk tier 3, STOP, or no explicit declaration on the root:
   no x1 row. The notice names the reason.
8. Failed test, review without a stored reply id, review without findings, `fix_grant_exhausted`, canary stop: no x1 row.
9. The coordinator cancels the x1 row before it starts and posts an own one for the same review: admitted as
   today after a release. A replay does not bring the automatic row back.
10. The signer map is missing or names two signers: no x1 row, notice sent. The map names another signer than the setting:
    the same. Only a governance file or the setting changes between the precheck and the write lock: refused, notice sent.
11. The findings quote a phrase like "superseding" with an issue number: the row is admitted, not read as a superseding
    root. Seen live on #1584 on 2027-01-02. The row has a stored predecessor in the same lineage, so quoted review
    text must not make it a root. The findings go word for word only into `review_findings` and `observed`, which the
    gate does not search. The description lists them with the phrase broken up, and `issue_body` is not copied.
12. Pool closed: the row waits in `waiting_pool` like any fix row.
13. The #1092 shadow answer for the x1 row is no refusal.
14. `max_open_implement` is 1 and another PR has an open implement row: no x1 row, notice with `IMPLEMENT_SLOT_BUSY`.
    With a free slot: one row. The automatic round and a retry of an admitted x1 row are still exempt.
15. `finding` is the id of a comment other than the predecessor's reply, or a text field is empty: refused, notice sent.

## Out of scope

x2 and later, failed tests, reviews without a stored reply id (Claude or Codex reviews; 1 of 14 in the
sample), any change of a cap.

## Rollout, rollback and measure

Roll 8105 with the setting absent, turn it on there, see one live x1 row, then 8114, where athena's coordinator writes
its own name. Rollback: remove the name; no restart.

Done on 8114 over 7 days: median wait under 2 min from a refused review to its first extra round (46 today); 0
automatic second or later extra rounds; 0 automatic rounds past a hold, STOP or cap.

Size: about 150 production lines, 30 of them in admission.

Prior art: BORROW the automatic fix row and the 405-v1.1 grant; no new store, role or round type.
