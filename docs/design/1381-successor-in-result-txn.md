# The successor is written in the result transaction

**Proposal for [#1381](https://github.com/truhojunbot-tech/agent_crew/issues/1381).** Design only, no code in this PR. It replaces [PR 1406](https://github.com/truhojunbot-tech/agent_crew/pull/1406), which tried to repair a lost successor afterwards and was refused four times.

**Rule.** One `BEGIN IMMEDIATE` stores the result, its `cascade_outbox` row, and the decision about what comes next: a child task row, a durable refusal, or "nothing follows". If that transaction cannot commit, none of it exists and the whole result is sent again. An outbox row may be `applied` only if its decision is in the same commit. A row without a decision is `pending`, which means owed.

Anchors are relative to `src/agent_crew/` at [06d72112](https://github.com/truhojunbot-tech/agent_crew/tree/06d721128bc4cac59c7f1e9aabf3778189f71a34/src/agent_crew).

## What goes wrong today

1. `submit_result` commits the result and an outbox row that already says `applied` (queue.py:7913–7950).
2. The handler then calls GitHub, decides, and enqueues the child in a second write (server.py:10985–11175).
3. If that write meets a locked database, `record_cascade_enqueue_failure` (pipeline.py:1661) tries a third write to the same locked database, and nothing re-creates the child.
4. Replay has the same hole. It re-runs the handler, which swallows the lock, and then marks the row applied regardless (server.py:11328). The alfred loss of 2026-12-29 took this route.

Measured read-only on the live databases on 2026-12-29:

| Crew | Parents marked `cascade_enqueue_failed:*:OperationalError` | Of those, no child names the parent in `prev_task_id` and no refusal event |
| --- | --- | --- |
| alfred | 1 | 0 |
| athena | 11 | 3 |
| agent_crew | 8 | 4 |

The last column says only that no direct child exists. Whether someone continued those lineages under another id was not checked. About half of the 20 parents carry only the `cascade_outcome` text and not the `cascade_enqueue_failure` record, because that marker can be lost to the same lock. `requeue_review_at_head` (pipeline.py:1271–1353) logs the lock and leaves no marker at all, so its losses are not in this table.

## The transaction

`submit_result` takes a planner from its caller. The planner has two halves, and the split is the core of the design.

**Prepare, before the write lock.** All network, git, file and socket reads happen here: GitHub PR state and head, repository and default branch, quota contract files, provider and policy inputs for admission, design-record comments. The result is one immutable set of facts. A failed read is recorded as "unknown", never guessed. If the child is an implement task and the open-implement cap is set, prepare also takes the existing file lock (queue.py:3256) and holds it until commit. That keeps today's lock order: file first, database second.

**Commit, inside one `BEGIN IMMEDIATE`:**

| Step | Work | Today |
| --- | --- | --- |
| T1 | Re-check the result receipt, validate, update the parent row. Store the result's branch, commit and artifact references here too | queue.py:5887, 7570–7900. The references are a later write today |
| T2 | Read STOP | queue.py:7922 |
| T3 | Write the outbox row as `pending`. A corrected result replaces the stored payload | queue.py:7939 keeps the old payload |
| T4 | Decide from the prepared facts plus database state read on this connection: round caps, grants, live siblings, gates, duplicates | Separate reads and writes in pipeline.py |
| T5a | Child: admission receipt, task row, work intent, on this connection | Own transactions in `enqueue` |
| T5b | Refusal: context fields, `successor_refused` event and `coordinator_notice_pending` event | queue.py:7122, own transaction |
| T5c | Nothing follows: the reason | Not recorded |
| T6 | Append `successor_decided {outcome, successor_task_id, reason}` to `task_exec_events` and set the outbox row to `applied` | New event in an existing table |
| T7 | Consume the result receipt, run the caller's `before_commit`, commit | queue.py:7954–7972 |

T4–T6 are one function, `decide_successor(conn, parent, result, facts)`. Replay calls the same function.

Constraints on the build:

- **No network and no second connection between T1 and T7.** A second writing connection would wait on our own lock.
- **`enqueue_with_receipt` is split** into a prepare half and an `admit_on(conn, …)` half that never commits or rolls back. It remains the only place that inserts into `tasks`. The admission engine already supports running on the caller's connection (`cea/engine.py`:656). Today's refusal branches commit on their own; inside `admit_on` they return a typed refusal.
- **A refused admission is undone with a SAVEPOINT**, then T5b records it. The parent's result stays.
- **The prepared admission snapshot predates the result.** `PRAGMA data_version` does not change for writes on our own connection, so the fence will not notice that T1 completed the parent. T4 must replace the parent's entry in the snapshot with the row just written.

### When the commit does not go cleanly

| Event | Outcome |
| --- | --- |
| Database locked, at any statement | Propagates. Everything rolls back. It is never turned into a refusal |
| Another writer changed the admission snapshot after prepare | Roll back, prepare again, up to the three attempts used today (queue.py:1681). If all three lose, commit the result with the row `pending` |
| STOP is active | Result commits, row `pending`, no child |
| Planner raises anything other than a database error | Savepoint rolls back, result commits, row `pending`, one notice |
| Caller supplied no planner | Row `pending` |

The last row matters most. Today a caller that forgets the cascade gets `applied`, and the work vanishes. After this change it gets `pending`, and replay decides.

## Every successor path

"Reads before" is what prepare must fetch. Every path then goes through T4–T6.

| Path | Reads before the transaction | Child id, unchanged | Moves into the transaction |
| --- | --- | --- | --- |
| Review asks for changes, or script test fails → **fix**. `auto_enqueue_fix` pipeline.py:2154, losses at 2727 and 2741, wrapper catch-all server.py:8673 | Default branch, PR state, PR head, quota contract | `fix-{parent}-r{n}` | Round cap and grant, canary hold and its receipt, sibling check, child or refusal |
| Implement completes → **review**. `auto_enqueue_review` 2921, losses at 3318 and 3332 | Repository, PR for branch, PR state, pinned head | `review-{impl}-r{round}` | Tier 3 gate row, duplicate check, child. A duplicate records the existing review as the successor |
| Same, but no PR found → **retry** | Same | `retry-{impl}-a{n}` | Parent context patch, child, notice intent |
| Review approves → **test**. `auto_enqueue_test` 3337, loss at 3540 | Publication decision (PR head), repository, PR state, pinned head | `test-{review}` | Tier 3 gate row, Gemini hold, child or refusal |
| Review judged an old head → **new review**. `requeue_review_at_head` 1271 | Same publication decision | From PR and head | Round cap, child or refusal. Two parents may share this child; each records it |
| **Refusal** of any of the above. `_record_successor_refused`, loss at 1649 | None | None | T5b |
| Script test hits a merge conflict → **rebase**. server.py:8690 | PR base, state, head | `rebase-pr{pr}-{sha}` | Child or refusal |
| Script test did not run → **refusal**. server.py:8677 | None | None | T5b |
| Task failed → **same-role retry**. server.py:8898 | PR or branch head, provider limit state | `retry-{task}-a{n}` | Attempt count, child or refusal |
| Canary answers a review without running it → **fix**. queue.py:12999, server.py:5028 | As for fix | As for fix | Already ends in `submit_result`; supply the planner |
| Review removed as a duplicate, surviving verdict still owes a step. server.py:4846 | As for fix or test | As for fix or test | Not a new result. Run `decide_successor` for the survivor in its own transaction |
| Tier 3 gate approved → held review or test. pipeline.py:3545 | As for review or test | Unchanged | Not a new result. Gate flag and child in one transaction |
| Batch author or union review. auto_batch.py:428 | As for review or test | Unchanged | Supply the planner |
| Batch union fails → smaller batch. auto_batch.py:552 | None | Existing batch id | See below |

MCP (mcp_server.py:300–560) uses the same planner as HTTP, so both transports store the same thing.

**The one exception** is the smaller batch. It must push a branch and open a PR before its review row can exist, and that cannot run under a write lock. The result commits with the row `pending`. The push runs next, then `decide_successor` inserts the review and applies the row in one transaction. A crash in between leaves the row owed. Handler and replay both reserve the push through the existing `external_op_reserve`, so the 10-second tick cannot push alongside a live handler. The build must show that repeating the push for the same subset finds the existing branch and PR; I have not verified that it does today.

Test PASS → merge creates no task. The outcome is recorded as `none: merge`, and its lease from #1277 is unchanged, including the `replaying` state it uses.

## Side effects after commit

None of these can lose the successor, because it is already committed.

| Effect | Durable intent | Repeat safety | Retry |
| --- | --- | --- | --- |
| Coordinator notice | `coordinator_notice_pending`, written in T5b | Existing notice key | Existing notice delivery |
| Review verdict on the PR | The stored review result | Marker check | Existing comment sweep (#1394) |
| "Fix budget exhausted" PR comment | The `successor_refused` event | `comment:fixbudget:{review}` reservation (pipeline.py:2526) | Extend the same comment sweep to select refusals whose reservation is not done |
| Merge | Outbox row and merge lease | Existing reservation | Existing replay |
| Waking a worker | The pending task row | Claim is atomic | Dispatcher loop |
| Telemetry, cost, memory capture | None | Unchanged | Best effort, as now |

## Locks: who sends the result again

The task brief says the result transport already retries. **That is only partly true, and the build must close the gaps**, otherwise this design trades a lost child for a lost result.

| Sender | On a lock today | Change |
| --- | --- | --- |
| HTTP `/result` | Three attempts in the server, then an untyped 500 | Return 503 with `Retry-After` and `reason: database_locked`, as `POST /tasks` does (server.py:10279) |
| Worker `curl` (server.py:3404) | No retry flag. The protocol text asks the agent to retry | Add `--retry 5`. curl treats 503 as transient and honours `Retry-After` |
| Script tester (server.py:5815–5833) | A finished test is failed as `script_test_exception` | Keep the computed result and resubmit it, bounded |
| ChatGPT review (chatgpt_review.py:1430) | Any handler exception ends the review `needs_human` | On a lock, return and let the next poll submit again. The reply is still on GitHub |
| Cloud review (claude_cloud.py:1893) | Any handler exception fails the review | Same |
| MCP | Tool error after three attempts | Return the same typed retryable error |
| Batch (auto_batch.py:428) | No retry | Use `retry_on_sqlite_lock` |

If a worker exhausts its retries, the dispatcher times the task out and handles it as a failure. That is visible, unlike today's loss.

## Replay after a roll or STOP

Replay needs one query, and it exists already (`outbox_pending`, queue.py:8657):

```sql
SELECT * FROM cascade_outbox WHERE state = 'pending' ORDER BY created_at, rowid;
```

There is no new table and no new sweeper. The maintenance loop already runs replay about every 10 seconds (server.py:8154), as well as at boot and on resume. For each row, replay prepares facts, opens `BEGIN IMMEDIATE`, confirms the row is still `pending`, and runs `decide_successor` on the stored result. It does **not** call `submit_result` again, so a consumed receipt cannot block it. The existing safety rules stay: STOP, cancelled or superseded parent, closed PR, 24-hour limit. Expiry records its reason with T5b instead of only changing the state.

**Exactly one successor per parent** follows from three facts:

1. SQLite allows one writer, and the child insert and `pending → applied` are one commit. A second replayer finds the row no longer `pending` and stops.
2. Child ids are derived from the parent, so a repeat produces the same id. Under the lock, `admit_on` looks the id up first and records an existing row as the successor without issuing a receipt. The insert is `INSERT OR IGNORE` as a backstop, with its row count checked.
3. A repeated post of the same completed result leaves an existing decision alone. Only a correction that the current rules accept, such as failed → completed, replaces the payload and is decided again.

An existing child with the derived id counts as the successor even if it was cancelled: cancelled work is not brought back. A cancelled *fallback* does not count, because it is not the derived child. The decision never asks the broad question `has_successor` asks.

Rows already `applied` before this ships are not reopened. The seven parents in the last column of the table above need one manual look.

## What is removed

- `record_cascade_enqueue_failure` and its lock and refusal branches, plus the lock retry, marker and `cascade_enqueue_locked_*` notice in `_enqueue_with_inherited_risk` (pipeline.py:1555–1690).
- The broad `except` around each enqueue in pipeline.py and the wrapper at server.py:8669–8673.
- `outbox_reopen` (queue.py:8805) and all its callers: pipeline.py:1344, 2720, 3311, 3523; server.py:4311, 8817, 9090.
- Whole-handler replay and the unconditional `outbox_mark_applied` (server.py:11328). The other uses in replay (server.py:11237 onward) go as well, except where a merge lease is being closed.
- The `cascade_owner` lease for tests that did not run, and its 503 `test_not_run_cascade_pending`.
- Readers of the removed markers: server.py:320, 407, 440, 3453, 3532, 3556; notice_policy.py:143, 167, 279. Keep display of historical rows only where a test proves it is needed.

Added: one event name, one typed 503, bounded resubmission. No table, column, state or background loop.

## How this answers the PR 1406 refusals

| Refused because | Here |
| --- | --- |
| Recovery wrote to the same locked database | There is no recovery write |
| Replay resubmitted a parent whose receipt was consumed | Replay never resubmits |
| Replay marked a row applied with no child | `applied` and the decision are one commit |
| A corrected result kept the old payload | T3 replaces it in the result transaction |
| MCP omitted the owner and got `applied` | The default is `pending`; there is no owner to omit |
| A stale owner discarded a correction | Successor creation has no lease |
| A 300-second lease delayed recovery | Same |
| A cancelled fallback hid a missing review | Only the exact derived id counts |

## Alternatives

- **Always commit `pending` and let replay create every child.** Simpler to reason about, but every step gains a second write and up to one tick of delay. It is kept as the fallback for the cases listed above, using the same function.
- **Retry the second write for longer.** Narrows the window without closing it.
- **Scan for parents with no child and repair them.** This is PR 1406.

## Costs and risks

- **The write lock is held longer**, by one admission. The time is not measured. The build must report p50 and max hold time for `submit_result` before and after, on a copy of the athena database (7,427 tasks, the largest of the three measured). If the new maximum exceeds 1 second, stop and report before serving. That limit is a proposal, set against the 10-second busy timeout.
- **Prepared facts can be stale at commit.** A PR can merge between prepare and commit. The same gap exists today between the GitHub read and the enqueue.
- **A planner bug that always raises** leaves the row owed and retried until the 24-hour limit, then expires with a notice. The result itself is kept.

## Build and tests

Two PRs: first split `enqueue_with_receipt` with no behaviour change, then switch every path and delete the list above.

| Case | Proof |
| --- | --- |
| Lock during the result transaction | Raise a lock at each statement of T1–T7 in turn. Parent, outbox, child, receipts and events are all unchanged. The next post stores everything once |
| Every path in the table | One parametrised test per row, on HTTP and on MCP where MCP has the path. Child or refusal is visible in the same commit as the result |
| Refused successor (#1363 class) | Each refusal reason: result kept, event and notice intent present, row `applied`. Kill before commit: none present |
| Replay after restart | Kill after commit in each `pending` case, then run two replays at once. One child, and no second receipt consumption under `enforce` |
| Correction | `no_artifact`, then completed: exactly one review, built from the corrected payload |
| Cancelled work | A cancelled derived child stays cancelled. A cancelled fallback does not suppress the review |
| Stale snapshot | Admission in T4 sees the parent as completed, not in progress |
| No network under the lock | Patch the GitHub, git, socket and connect calls to raise between T1 and T7 |
| Senders | For each row in the senders table, one lock, then success: one result and no failed task |

These existing tests assert the removed behaviour and are rewritten or deleted: the `test_issue_*` files for 816 (cascade lock), 932, 943, 1081cr, 1095 (two files), 1441 and 709, plus `test_notice_wake_policy.py`, `test_pause_cascade.py` and `test_stop_epoch.py`. The static inventories of task inserts and dynamic SQL need updating too.

## Done and rollback

**Done:** seven days after serving on all crews, both counts are 0 on every crew.

The metric in the issue is completed parents with `cascade_enqueue_failure` and no successor. **On its own it cannot fail**, because this change deletes the code that writes that marker. The real check is the second count: applied rows with no decision, or with a decision naming a child that does not exist.

```sql
-- 1. The issue's metric, widened to the text-only marker.
SELECT count(*) FROM cascade_outbox o JOIN tasks p ON p.task_id = o.parent_task_id
WHERE o.created_at >= :served_at AND p.status = 'completed'
  AND (json_extract(p.context, '$.cascade_enqueue_failure') IS NOT NULL
       OR json_extract(p.context, '$.cascade_outcome') LIKE 'cascade_enqueue_failed:%')
  AND NOT EXISTS (SELECT 1 FROM tasks c
                  WHERE json_extract(c.context, '$.prev_task_id') = p.task_id);

-- 2. Applied without a decision, or with a child that is missing.
SELECT count(*) FROM cascade_outbox o
WHERE o.created_at >= :served_at AND o.state = 'applied'
  AND NOT EXISTS (
    SELECT 1 FROM task_exec_events e
    WHERE e.task_id = o.parent_task_id AND e.event = 'successor_decided'
      AND (json_extract(e.fields, '$.successor_task_id') IS NULL
           OR EXISTS (SELECT 1 FROM tasks c
                      WHERE c.task_id = json_extract(e.fields, '$.successor_task_id'))));
```

Also report rows `pending` for more than 10 minutes while not stopped, and rows that expired, with reasons.

**Rollback:** revert the build PRs. There is no schema change, and the old code ignores the new event. Drain `pending` rows to zero first, or list them: the old replay resubmits the parent and can be refused on a consumed receipt.

## Prior art

[Transactional outbox](https://microservices.io/patterns/data/transactional-outbox.html): **ADOPT**. The pattern writes the state change and the record of follow-up work in one local transaction, and a relay delivers it afterwards. We have the outbox table but mark the row delivered before the follow-up exists. Because the child task lives in the same database, it can go into the transaction directly. The outbox then carries only what is owed: replay, the smaller batch, and merge.
