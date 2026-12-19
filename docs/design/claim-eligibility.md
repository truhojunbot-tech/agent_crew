# One eligibility rule before claim and delivery

**Proposal for [#1322](https://github.com/truhojunbot-tech/agent_crew/issues/1322).** A release makes a row available to the consumers that can supply its exact inputs. It never makes those inputs optional. A named HTTP poller that arrives first after a quota probe is released must be able to take the next fresh task while leaving the probe, saved tree and all execution authority untouched.

This addresses [review gap 2](https://github.com/truhojunbot-tech/agent_crew/pull/1320#issuecomment-7859500095). Use [#1320 at 3bbc1c13](https://github.com/truhojunbot-tech/agent_crew/blob/3bbc1c134ba44f860be1bf104bbacfd119153f91/docs/design/1299-wip-ownership.md) for ownership, phases, C1, D1–D5, R1, A5, Z4 and Q1–Q4. That design is parked. The proposed records below describe the interface to it. Neither design has landed on the surveyed main.

## Surface on main

All anchors are relative to `src/agent_crew/` at [8690563f](https://github.com/truhojunbot-tech/agent_crew/tree/8690563fa143c3f6ab8bbd4858ec92695a0223fc/src/agent_crew). Ranges beginning with a colon refer to the previous file. The appendix gives the reproducible search and every hit. Read from both ends, from public entry points to worker exposure and from every task write back to its callers.

**There is one task INSERT, one SQL acquisition, two dequeue functions and six calls to record_dispatch.** Neither the SQL mutation nor the CEA claim gate alone covers delivery. The name `_dispatch_claim` in the issue has no definition or use here. The push path is the dispatcher loop, queue claim and `_dispatch_task`. The old wake hooks return immediately (server.py:4744–4750). Pane submission in setup.py:99 starts a viewer.

### Acquisition and exposure

Each path ID below indexes the interruption tables. Split comma-separated variants into separate paths, even when they share a function.

| ID | Entry and path to the consumer | Proof the path can supply |
| --- | --- | --- |
| Q, QD | queue.py:6378–6464,6467–6627 ordinary dequeue (independent-only, explicit override, named role, unnamed role, agent only, unrestricted), queue.py:9856–9908 targeted discuss. Both reach queue.py:5456–5551,8236–8266. Include direct calls to the gate | Default to ordinary fresh work for an unspecified caller. Require explicit internal authority even for a direct call |
| H | server.py:3456–3463,9296–9413 GET /tasks/next → Q → API dispatch → task with nonce. Test default both, push, api and mcp. The channel is api. Literal delivery setting api falls back to both. mcp returns 405 | Neither HTTP mode prepares a tree. Keep project, anonymous and role checks |
| M, MD | mcp_server.py:186–268 get_next_task → Q, :270–301 get_next_discuss_task → QD. Shared :118–184,75–95 API dispatch and payload | Same limit as HTTP even with a named local provider |
| D, DO, DD | server.py:7379,7483–7499,7644 role loop, :7662 override-only, :7670–7755 primary, extra slot and local cloud fallback, :7770–7813 discuss → Q or QD → :5459–5500,5539,5959–6007,6107–6127,6233–6248,6804–6878,6925–6958. Include app.state entry :7847 | Only a local runner wired through #1320 D in a verified slot can take saved WIP. Resolve actual target before claim, including a role change after override. A discuss runner without D skips |
| T, TD | server.py:5302–5319 direct script drain → Q, :5576–5582 dispatcher diversion → :5188–5299 API dispatch, start, attribution and script execution. script_tester.py:636–649,1295–1322 | Can prove test refs when resolved and fixed before use. Disposable test checkout cannot restore local WIP |
| C, CR, CI | server.py:7599,7608,7621 cloud implement and review, :5161–5175 independent review → claude_cloud.py:1103–1123,1205–1226,1333–1356,1395–1457,1482–1575. Includes derived branch, continuation, timeout recovery and fresh launch | Remote repo and immutable revision only where proven. A session ID or a prompt asking for verification cannot satisfy local D |
| CC | claude_cloud.py:1298,1306 → :1162–1190 cloud daily or USD cap → Q → annotate, reroute or delay, requeue | A real acquisition even without dispatch. Cannot take WIP to route it elsewhere |
| CS | server.py:7723 → claude_cloud.py:1588–1679, queue.py:6229–6240 shadow reservation before local prep | Auxiliary review only. Gate before reservation, cost, prompt and CLI. Never send a local or exclusive input to shadow |
| G | server.py:7581 → chatgpt_review.py:411–421,704–764,783–892,895–929 → queue.py:6115–6204 freeze, post, read back, bind or adopt | Exact repo, PR, head, base, scope and carrier for a remote review only. Check the actual candidate before the first-row carrier probe |
| GR, GC | server.py:4022–4041,4804–4810,7531–7533 → chatgpt_review.py:1058–1105,1203–1263,1564–1638 recovery, adoption and one reminder. claude_cloud.py:1684–1729,1856–1912,1921–2102 cloud and shadow reconciliation | Continue only the recorded request/session. Repost is a reminder for the same request. Never reassign the task on readback |
| V, B, S | queue.py:8343–8477 dispatch, :8503–8524 PID/lease bind, :10408–10454 branch and push markers, :10527–10632 attribution. server.py:3493–3558,6945–6958 process ownership, :9503–9524 POST /start and :5227 script start → queue.py:8543–8609 | These are independent entry points for stale callers. Require the winning generation even when bypassing dequeue |

### Insertion, binding and release

| ID | Current writers and callers | Boundary to guard |
| --- | --- | --- |
| I | queue.py:2874–2915,5035–5177 → :3273–3306 authorize → :3487,3728–3750. server.py:9205–9248, cli.py:4217, loop.py:126,319,359, discussion.py:55, triage.py:357, watch.py:912. Cascades via pipeline.py:1154–1196,1452–1468,2509,3121,3330 and server.py:8142. Tier 3 resume via server.py:10567–10589 → pipeline.py:3365–3382 | Root, review at new head, fix, review, test and conflict rebase. Classify every insert, including direct enqueue_with_receipt and copied context (pipeline.py:113–123) |
| IW, IA | server.py:9109–9172, cli.py:833, queue.py:3750,4412,4785,4843–4940 intent admission, later binding and descendants. queue.py:3686,4263–4314,4322–4385 duplicate review adoption and prepared base, server.py:4463–4539 | Intent and survivor metadata grant no execution. Reject any change of protected input. Include context patch/merge (queue.py:5322,6068,6357) and legacy backfill (:1673,1950–1984). Heartbeat, activity, checkpoint and delivery credit are projections only (queue.py:8637,10392, server.py:10606, mcp_server.py:568, memory_delivery.py:110) |
| RC | server.py:7172–7191,8187–8232 and queue.py:8812–8872 | Capacity reuse of same task versus enforced RE_ADMIT, retry insert then parent cancel |
| RF | server.py:9736,9998–10006,8234–8420,7302–7376 and queue.py:6687,6918–6958 | Accepted failed POST may enqueue retry before worker exit. Include duplicate result and cascade replay (server.py:10234–10373, queue.py:7646–7693) |
| RP, RL | pipeline.py:2882–2931 missing-PR retry, claude_cloud.py:932–985,1014–1057 closed cloud submit retry | Same authorized retry binding. Stale cloud closes without retry (:1001–1011). Legacy fallback currently returns false (pipeline.py:3384–3401, mcp_server.py:564) |
| RO | server.py:4814,7526 → queue.py:3955–4105, especially :3991,4033,4043,4070,4105 and :3934–3951 | Owner approval writes successor ID, inserts retry directly with receipt, then retires needs_human parent |
| U | queue.py:3863–3870 → union_tests.py:66–110 → queue.py:9451–9467 | Union admission precedes each conditional cancellation. No WIP transfer between constituent tests |
| RB, RI | server.py:5099–5146,7486–7487 → queue.py:5754–5815 stale provider override, :5874–5972,5983–6039 independent binding or block. claude_cloud.py:292–306,1340–1341 cloud holds | Select only permitted targets able to supply all requirements. No laundering through a metadata change |
| RQ, RW, RR | server.py:4043–4079,7202 → queue.py:8927–9044 quota park, probe and cohort. server.py:4121–4129,4226–4310,4334–4385,6814–6838,8007 → queue.py:9047–9146 pool, Gemini and review cap. Also queue.py:3856,6610–6614,9112, server.py:4304 → queue.py:5774,5816–5870 parked reroute | Include preclaim park, claimed park, direct resume, grant use (queue.py:9177–9206) and routed waiting_pool → pending |
| RA, RD | queue.py:5562–5614,8881–8915 generic requeue, :9208–9257 dispatcher-only. server.py:3744,4417,5218,5246,5659,7216,7702,7710,7789,7796,9370, mcp_server.py:140, chatgpt_review.py:756,778,791,808,880, claude_cloud.py:1183,1190,1385,1407,1415,1466. server.py:4821–4845 watchdog, :5510–5538 unspawned, :10437–10471 POST recover (force uses RA) | Every recovery returns through eligibility. Neither force nor an old lease proves exit |
| RT, RE, RS | queue.py:8687–8735 push refusal, :8742–8788 prep retry (server.py:5364), :9621–9658 stale reset (cli.py:2296) | Include callable legacy helpers. The registry at queue.py:5558–5560 alone misses capacity and park paths |
| BO | server.py:3696–3745,3823–3825 startup today only resets dispatcher claims when enabled. Also queue.py:1819–1850 migration, server.py:4804–4845 watchdog and adapter scans | Scan durable phases for **all** claim sources, including independent MCP processes and API-only startup |
| X | server.py:536–581,9686–9704,10380–10423,10475–10520, cli.py:1896–1976, mcp_server.py:602, queue.py:9270–9277,9343–9468,9530–9578,11579–11646 | Cancellation, dependent orphaning, late original versus fallback, expiry and watchdog failure may close authority. None grants a new claim |

Cross-check task_state.py:118–248,367 and protocol.py:97,195. Generic result status cannot create pending or in_progress. The canary can close without worker exposure (server.py:6048, queue.py:11398–11435). Preserve #1050 at queue.py:6646–6686, including sibling acceptance (chatgpt_review.py:1284–1365). Metadata reads (server.py:9415,9494 and mcp_server.py:578–595) return no usable dispatch nonce. Watch issues (watch.py:242), notices and announcements (queue.py:8013,5630), ports (setup.py:756), CEA lineage (cea/store.py:485) and outbox claims lease other objects. Only their resulting task writes enter the paths above.

## Decision and evidence

Use one queue-owned predicate `eligible(row, operation, consumer, evidence, expected_generation)`. Return a proof scoped to that operation or **SKIP**. A proof is a checked snapshot, never a transferable credential. All writers above call it on the current row and proposed transition. It is mandatory with CEA off, test or enforced. Only internal code can supply a runner, its verifier and its locked destination. Query parameters, a provider name, `claimed_via`, context, a matching role, a session and a caller's assertion of D5 confer no capability.

### Durable read set

The first three rows exist today. The remaining names are logical columns proposed for tasks.db. Implement them with the #1320 records, with a single authoritative copy of each fact.

| Read from | Reject for this operation when |
| --- | --- |
| tasks.task_id, project, task_type, branch, pr_number, status, quarantine_field, context, error_info, claim_source, claimed_at, dispatched_at, dispatch_channel, dispatch_agent, dispatch_target, dispatch_attempt, lease_owner, lease_expires_at, last_heartbeat_at and task_exec_events.event_id/event/fields | Missing, unreadable, quarantined, wrong state or owner. Check context.repo, agent, agent_override, provider_pin, independent_review_binding, implementer_agent, push_not_before and push_refusal_reason. Honor live role policy, provider limits, pool signals/grants and independence. Inspect codex_quota_hold, cloud_review_hold and parking events. A historical PID cannot clear a hold. Re-evaluate cloud capacity before permitting the matching cloud consumer to clear its own wait |
| runtime_stop.paused/state/epoch, tasks.receipt_id → latest authorization_receipts.seq/state/attempt/receipt_json, signed_receipt_spent.nonce, dispatch_nonces.receipt_id/attempt/nonce/used_at/used_by, work_intents.external_operation_id/state/task_ids | STOP, stale authority, denial under existing gates, spent signed grant, superseded parent, wrong intent or wrong nonce for this phase. Preserve existing CEA modes and validated reuse. The current claim's signed spend must match its own operation on continuation. A HELD requeue receipt alone says nothing about WIP readiness |
| tasks.context.reviewed_sha, expected_head_sha, head_sha, worktree_base_sha, rebase_onto_floor_sha, rebase_source_sha, rebase_onto_sha, local_inputs, constituent_prs, retry_of, original_task_id, prev_task_id, lineage_root_task_id and task_exec_events frozen request/binding | Required target absent, conflicting, moved where a live pin is required, wrong project/repo/lineage or stale attempt. Compare Git commit objects, remote PR identity and frozen review evidence. Review/test must match their immutable target. Require declared local inputs on the authorized host and verify them against the bound input where applicable. Move the cloud exclusion (queue.py:1514–1519, claude_cloud.py:1091) before claim. An implementer's original artifact base and a fix's prior review are distinct from the resumed HEAD (server.py:1733–1819,4463–4512) |
| delivery(task_id, version, generation, phase, runner, operation_id, ready_seq, required_input, required_target, prepared_generation, attempt, launch_evidence, hold, probe_cohort). Join #1320 owner, operation, slot and attachment by project, repo, task, generation, slot ID and epoch | Another owner, active reservation, pending save, archive, cleanup, rollback, unknown launch, gate wait, hold, wrong epoch, wrong recipient or unresolved probe. Require a matching launch-capable dispatcher for a local probe. A missing record is unknown. Store the generation independently of best-effort claim telemetry |
| #1320 snapshot(producer, generation, token, private_ref, h, w, manifest, slot), consumer input and consumption generation | Missing, consumed without replacement, wrong tuple or unverified Git evidence. Resolve the exact create-only ref and objects in the correct common directory. Require h for head-only or w with first parent h for dirty. Verify token, manifest, slot registration and attachment by #1320. Never consult stash position. Only verified fresh or explicit empty permits ordinary base prep |
| dependency(source_task, source_generation, kind, recipient, obligation_id, authorized_payload, disposition, final_input, phase, reason) and cascade_outbox.parent_task_id/state/result_json where applicable | Any unresolved required edge, unapproved retry, changed recipient, missing source or wrong disposition. For retry, reserve one recipient per producer generation and one immutable source per child. Also serialize against reuse of the same generation. Multiple union edges are a conjunction |

Protect these values from generic patches. Changing any relevant fact increments the row version in the same transaction. Recheck joins even if the child version is unchanged. `error_info` and task_attribution alone cannot prove ownership. Legacy `wip_stash`, `wip_restored`, `wip_stash_error`, inferred retry IDs or missing evidence require reconciliation. Backfill only proven fresh rows or verified imports. Keep unresolved rows excluded on every open, including during migration. No dispatcher-only memory flag can protect another connection.

### One predicate at each boundary

1. **Classify the transition.** Insert and bind require trusted provenance, matching immutable identity and a complete declaration of required edges. They may create a *held* row without certifying it runnable. Metadata-only binding cannot change custody. Recovery and release require the exact predecessor phase, owner, inputs and disposition. They may discharge only the obligation proved complete. A transition to ready requires all edges satisfied. A cancellation writer may complete its own pending edge without granting execution. A close or safety hold may always reduce authority under its existing CAS. It cannot release other work implicitly.
2. **Validate the consumer.** For acquire, require ready, pending, due, no current claim, no fence or hold, valid gates and proof of every required input for the actual route. Resolve target and slot before acquisition. Fetch or inspect external evidence outside the SQLite writer lock. Use #1320 lock order, read-only preflight of Git and destination, then re-read the tuple and gates under BEGIN IMMEDIATE. Hold slot locks through reservation. A provider that can verify only a commit cannot take a saved tree. A remote review may prove a frozen artifact by identity. A plain pull cannot take a mandatory checkout, a local probe, a pending dependency or an unverified pin. Explicitly empty retries still require authorized binding.
3. **Acquire once.** Run the check inside both selectors before any parking side effect and again inside claim_through_gate **before queue.py:5508**. CAS pending, version, input, no active generation and unchanged dependencies. Commit C1 with fresh generation, runner, prior attribution invalidation, claimed event and CEA CLAIM including any signed spend. Roll back the entire candidate on a lost CAS or refused claim, including nested savepoints. Never return a task from a failed commit. No separate check-then-dequeue.
4. **Continue only that claim.** For prepare, dispatch, bind, expose and start, require in_progress and the same generation, runner, target, receipt, input, phase and expected attempt. Allow only its own reservation. C1 proves ability to perform D. At D5 require the exact verified prepared bytes and attribution for this generation. Require that proof again before local dispatch and exposure. No early prompt, shadow copy, grant use, nonce or lease for a saved input. Verification failure after a legitimate C1 follows #1320 rollback or hold. It cannot become a fresh checkout.
5. **Fence delivery.** CAS once per generation at record_dispatch (V), including lease, event, attempt and nonce in one commit. Persist a single permission to expose before crossing the process/network boundary. Combine it with V for HTTP/MCP, use L2 for local spawn, the frozen request for ChatGPT and a submission reservation for cloud. For script execution use the one-shot start. Serialize the final recheck and send against reclaim using the same per-task exclusion, with cancellation retaining revocation before signal. Never replay an uncertain send. The worker may start before PID binding. Match the launch reservation then bind the same generation without resetting start. Reject stale PID, attribution, session, prompt, callback, start and result even when CEA is off. Guard direct dispatch by task ID and require current generation evidence for nonce-less internal calls. Preserve #1050 and authorized result revisions. A reminder, recovery of an existing session or shadow observation cannot authorize a second executor.

**A released input stays bound.** Neither release nor a skipped poll consumes it. A new claim cannot adopt an older generation's D5, even at the same path. Keep producer and consumer identities distinct. Recheck the stored pin at each acquire, including direct reclaims after cooldown. If verification becomes impossible after C1, keep #1320's hold and evidence, revoke exposure authority and vacate any failed probe atomically. Never turn a preflight skip into a claim-and-requeue.

**A skip is read-only.** No claimed timestamp, status, version, event, lease, heartbeat, dispatch, attempt, signed spend, receipt sequence, nonce mint/spend/revocation, grant, probe change, pin movement, reservation, context patch, failure or requeue. No row returned to that consumer. Separate reconciliation may record a persistent fault. Lack of capability is never a fault on the task. If the DB itself is unreadable, fail closed and retry with bounds.

**Make progress.** Replace first-row selection with ordered iteration through each applicable stage and then the next stage. Deduplicate skipped IDs for that pass only. Apply the predicate before LIMIT, independent selection, largest-review filtering, cloud holds, carrier probing and probe election. Recompute preferences after removing a loser. Page by stable keys to exhaustion of the pass's finite snapshot. Do no slow I/O under the queue write lock. Malformed JSON must be isolated per row, including SQL prefilters. A busy slot excludes only candidates needing that slot.

Assign a monotonic ready_seq on each actual admission or release. Keep it through failed probes of eligibility. At every second available scheduling opportunity for a runner, consider its oldest eligible row across all its supported role/override queues first. Use existing priority and preferences on the other turns. Track turn parity with successful acquisitions per runner in tasks.db, including across restart. Use a single stable runner key for all aliases sharing the resource. Count only that runner's wins. An HTTP poller cannot advance the local dispatcher's turn. Apply this before a busy role can monopolize a shared slot. A requeued winner goes to the tail. With finite older work, fair lock access, continued scheduling and a compatible available runner, each such turn removes an older eligible row or takes this one. No capable runner means a visible wait, never a downgrade. A periodic scan and startup read durable ready rows and incomplete operations. Wakeups only shorten latency. Hold or defer a stalled probe through #1320 Q so another ready probe can run. Only a completed launched probe of that cohort releases peers.

## Hold contract for replacement work

An obligation is durable **at the first write that creates the ordering**, even if no child exists yet. Store the source generation (an admission generation for a never-claimed source), intended recipient or pending decision, replay key, original authorization inputs, required disposition and phase. A unique operation ID links admission to its outcome. Keep admission, pool, quota and owner approval waits independent. Releasing one leaves the others in force. A WAIT child may have tasks.status=pending for compatibility. Every selector, pending watchdog, rerouter, direct dispatch and release must honor its dependency. Use a non-runnable hold for unresolved evidence. Keep the prior pin and intent BOUND. Do not mutate signed payloads to encode this state.

**There are two admission commits.** queue.py:3273–3306 records authorization before :3728–3766 writes the task and QUEUED transition. Blind retry can increment an attempt (cea/engine.py:1074–1094). Persist the unique operation key and authorized payload digest with the decision in the authority's transaction. On restart retrieve and validate that exact decision before issuing another request. Reuse the answer only for the same authorized payload and valid gate state. For a separate receipt store (cea/service.py:105–141), require equivalent authoritative lookup or idempotent response. If the answer is unknowable, hold the obligation. Never infer refusal from a missing task row. In the second transaction compare authorization, dependency and parent again, then link the receipt and transition it with the INSERT.

* **RC reuse.** On ordinary permitted reuse, persist the same-row destination and save fence with the capacity decision. Complete the existing receipt transition exactly once, retaining the delay. No successor, no parent cancellation, no early visibility. A refused transition stays in gate wait. A spent signed grant cannot be reset to simulate permission. If reuse lacks a valid next grant, stay in gate wait until authorized readmission. Use the replacement path if the gate requires it. Do not apply a second requeue transition when Z4 finishes an already gated operation.
* **RC replacement.** Commit SUPERSEDED and a frozen readmission obligation together. Freeze parent redelivery even though the parent still says in_progress. Reenter existing admission with the same authorized request. Insert child, its receipt link, QUEUED transition and WAIT atomically. Confirm that exact child, then commit the parent cancellation, revocation/end and archive obligation before signalling. Keep a terminal SUPERSEDED receipt terminal while revoking any outstanding nonces. A matching replacement cancellation must preserve its linked WAIT child across queue.py:9461–9466. Ordinary cancellation keeps its dependent semantics and invalidates any unauthorized transfer.
* **RF.** Commit the accepted failed result, source barrier and owed retry evaluation together (E2). Keep the exact disposition. Replay the existing decision against its durable inputs. If authorized, admit once behind WAIT even while the writer is alive. On a durable no-retry decision close the evaluation without manufacturing a child. Never infer exit from POST. RP and RL use the same barrier when a successor needs a source, including a completed source awaiting cleanup. Require positive proof of no transferable WIP for a base-only retry.
* **RO.** Persist the dependency when recording the owner approval generation and successor ID. Replay only with verified approval. Insert held with its own receipt, then retire the exact parked parent. Owner-conflict approval cannot release a WIP recovery hold.
* **U.** Record a union hold and the finite candidate set with admission. Resolve each item by existing project, PR, head, parent, ancestry and pending CAS rules. Record cancellation and edge completion together, or record a proven non-match as skipped. On unreadable evidence keep the unresolved edge. Release only after the set is complete. No automatic resurrection of cancelled tests.
* **Join.** Record final input on the source generation at A5 and cleanup completion at Z4, retaining both even if admission comes later. No separate wakeup is required. After disposition, verified writer exit, publication, cleanup, valid child authority and all other holds clear, CAS WAIT → bound ready with the final tuple and single recipient (R1). If already resolved, do this in the child INSERT. A consumed s can never substitute for the new n. Preserve immutable producer evidence. A later child save becomes its own input. For a never-attributed source, record its verified empty or still-unconsumed input and absence of a writer explicitly. Do not follow a moving retry_of pointer.

Startup reconciles parent dispositions and archived generations before releasing waiting recipients. Scan both sides of every edge, including operations lacking children and cleaned sources still owed a bind. Retry uncertain writes by reading the committed phase. Same key, generation, payload and receipt means resume. A collision, wrong generation, held source, permanent denial or missing proof blocks transfer. A transient gate refusal waits for valid admission. Do not cancel on a mere duplicate ID. Cancellation of the child closes its edge against replay. The source's archive still finishes. No transfer can override STOP, CEA, lineage or existing retry policy.

## Red-team table · path × interruption

The observation is **after one complete reconciliation, before ordinary scheduling**. Also assert the precise committed prefix before reopening. Every row expands over the named paths, variants and writes separately. Each side has one expected end state. Inputs are fixed before injection. In the normal fixture the killed scheduler is dead, storage is durable, gates allow reuse, no further fault occurs, and no provider result arrives spontaneously. Run recovery twice. The second run must add no transition. No ordinary delivery occurs in recovery. For a proven dead claim without exposure or attribution, recover through Q3. For a stopped attributed local writer with known disposition and no durable destination, use O1. For legacy or inconsistent claims first apply 50–53. Do this on writable startup before offering affected rows, even if the dispatcher is disabled. A process lacking the necessary evidence leaves the durable exclusion to the capable reconciler.

A DB write is a transaction commit. Abort after each constituent statement, including receipt append, spend, event, context, CAS and savepoint release, as **before**. Lost commit reply is **after**. Split each listed file, Git, prompt and remote write at its own boundary. For any cell, retain exactly the side's committed prefix of audit, attempt, grants, nonce and metadata plus the specified recovery writes. A rolled-back write leaves none of its effects. No test may infer the expected input from the recovered database.

* `N(v)` means ready pending with exactly v, no usable old generation, lease or nonce. `s` is the frozen prior input, `n` the one replacement of the attributed tree, `e` verified empty. `v` is fixed by the fixture. A recovery to N passes through the existing requeue gate exactly once when retiring a claim. Retire outstanding authority atomically. No launched attempt for preparation. Preserve #1297 accounting and the committed dispatch history.
* `K(v)`, `W(v)`, `G(v)` mean saved quota wait, pool wait and gate wait. `P(v)` is N with the one elected probe. `H` is a frozen recovery hold with all evidence retained and no delivery. `X(v)`, `J(v)`, `E(v)` are cancelled, accepted failed and accepted completed, respectively, after required cleanup. `+H` preserves the committed disposition under a hold.
* `A` is the one live authorized executor with its original lease and generation. `F` means exclusive exposure reservation with outcome unproved, no second send or automatic reclaim. `Y` is the same authorized executor with its start recorded once. For local launch the observable here is solely exclusion from new delivery until the launch owner resolves disposition. No inference of input consumption.
* `p` denotes a fixture's **specific** pre-state with no reconciliation due. For a metadata commit `p[k]` is exactly p with the named mutation k. `Ø` means no inserted row or debt. `=` in a cell means byte-for-byte unchanged from that fixture's p. No wildcard for success or failure.
* Default N cells assume reusable authorization. For each claim already committed with a spent signed grant and no valid next authority, substitute G for N at the **requeue** boundary only. Never clear signed_receipt_spent. A refused acquire before C1 uses 01. A newly admitted child uses its own authorization.

### Selection, preparation and exposure

For direct Q and QD stop at C1. Compose each caller with the same C1 row, then its own continuation rows. Use saved s for D, DO and D-enabled DD, e for fresh controls on every path. Also run the pin-only case with e plus its immutable target wherever supported. For a runner without D use `u=e`. For a local runner after D5 use `u=n`. This fixes u before each run.

| ID | Paths and write or observation | Before | After |
| --- | --- | --- | --- |
| 01 | Q QD H M MD D DO DD T TD C CR CI CC CS G GR GC V B S, each incompatible candidate, including direct calls and shadow before reservation. No write, kill at check. p is the selected protected row | = | = |
| 02 | Q QD H M MD D DO DD T TD C CR CI CC G, C1 including signed spend and fairness counter | N(s) | N(s) |
| 03 | D DO DD, each pre-D5 context/slot setup write, D1 reservation, D2 creation, D3 checkout, D4 apply, S1 rollback, Q3 release | N(s) | N(s) |
| 04 | D DO DD and IA, D5 verified base, attachment and attribution commit | N(s) | N(n) |
| 05 | C CR CI G branch derivation where applicable and pre-dispatch context, CC annotation, each before routing | N(e) | N(e) |
| 06 | CC local reroute and requeue committed together | N(e) | N(e) with local override |
| 07 | CC no local target, durable delay and requeue together | N(e) | N(e) with delay |
| 08 | V via H M MD, atomic dispatch and permission to return | N(e) | F |
| 09 | H M MD task/nonce response, including lost response. No start observed | F | F |
| 10 | V via D DO DD T TD C CR CI G, dispatch transaction before separate permission to expose | N(u) | N(u) |
| 11 | D DO DD T TD C CR CI G, each pre-exposure grant use, attribution projection, cost, context, prompt-file and late-gate write after V | N(u) | N(u) |
| 12 | D DO DD L2, C CR CI submission reservation, G request freeze | N(u) | F |
| 13 | D DO DD L3 spawn with child surviving, C CR CI CLI submission with identifiable live session, G original post with verifiable comment | F | A |
| 14 | B via D DO DD L4 PID, C CR CI GC session adoption, G GR original bind by post/readback/recovery and legacy adoption. External executor independently verifiable, start absent | A | A |
| 15 | S via H M MD D DO DD start CAS. Live recipient established, includes start before PID bind | A | Y |
| 16 | B via D DO DD PID bind following early start | Y | Y |
| 17 | T TD script start and execution permission, crash kills script host, execution unconfirmed | N(e) | F |
| 18 | T TD each post-start attribution and script invocation, no surviving writer or result proof | F | F |
| 19 | C CR CI GC timeout marker with ambiguous acceptance, G GR unconfirmed post marker, each without readback | F | F |
| 20 | C CR CI proven refused submission, record definitive refusal and retire reservation, crash before another authorized send | F | N(e) |
| 21 | GR reminder reservation for A | A | A with reminder reserved |
| 22 | GR reminder post, skip/failure evidence and comment mirror, each after reservation. GC and GR each session/request projection, cost, push and reconciliation write with A | A | A |
| 23 | CS reservation, each shadow attribution, cost, context, CLI and session write. Local claim interrupted before D, shadow has no execution rights | N(e) | N(e) |
| 24 | H M MD T TD C CR CI G D DO DD proven unexposed failure, RA or RD release after claim, including locks | N(u) | N(u) |
| 25 | All existing generations, second V, stale B, late S, competing claim or duplicate callback rejected. p is the winner | = | = |

For 02 use s=e on fresh paths. For 11 and 24 take u=s if the local interruption precedes D5. Move a grant spent before prep today into the verified launch path. For 13–14 use a fixture with durable external identity recoverable by the runner. With no such evidence apply 19's F on the exposed side, including a cloud timeout. Neither fresh-after-resume nor a timed-out submit may send again on uncertain acceptance. In 22 a skipped reminder uses its skip marker as 21's reservation. In 23 retain the precise auxiliary prefix, including a committed reservation even after loss of acknowledgement. Never resubmit that reservation. F only describes the eligibility fence. Apply 11 to each applicable write only in the specified interval. For pre-V projections use 03 before D5, 04's after state on both sides after D5, and 05 for nonlocal pre-dispatch projections including G. The separate #1299 launch decision owns ambiguous L2/L3 accounting.

### Admission, holds, requeue and recovery

| ID | Paths and write or observation | Before | After |
| --- | --- | --- | --- |
| 26 | I IW root or non-transfer successor insert including receipt, intent and explicit input | Ø | N(e) |
| 27 | I initial owner-conflict park | Ø | owner wait |
| 28 | I RW initial pool park with insert | Ø | W(e) |
| 29 | IW IA RB RI metadata bind, adoption, safe patch, legacy provenance backfill, stale override removal, independent assignment, cloud hold annotation. Each k separately | = | p[k] |
| 30 | RI independent block or IA duplicate block on fresh review, atomic block with unused receipt settlement | N(e) | blocked review |
| 31 | RA RD RE RS RT, dead unprepared claim, ordinary requeue, prep retry, reset or push deferral | N(s) | N(s) |
| 32 | RT refusal ceiling, live claimant retained | A | A |
| 33 | RA RS RC attributed stopped writer, O1 orphan, O2 ordinary or capacity reuse reservation | N(n) | N(n) |
| 34 | RA RW unchanged attributed deferral L5, destination fixed below | N(n) | d(s) |
| 35 | RA RW changed attributed deferral L6 | N(n) | d(n) |
| 36 | RW pending park, claimed pre-slot park L7, including review cap and preclaim Gemini | N(s) | W(s) |
| 37 | RQ P1 quota reservation with stopped attributed writer | N(n) | K(n) |
| 38 | RQ Q1 election | K(s) | P(s) |
| 39 | RQ Q1 each peer release after verified launched probe completion | K(s) | N(s) |
| 40 | RW Q2 release, RR atomic parked reroute. Include authorized override on RR | W(s) | N(s) |
| 41 | RA RD RS RE RT RC gate closes on attempted return, durable gate wait | G(v) | G(v) |
| 42 | Q4 authorized gate release | G(v) | N(v) |
| 43 | RQ RW RR refused resume, stale reroute, ineligible probe, direct resume while held. p is original wait | = | = |
| 44 | X cancellation of idle row with fixed input v, including late-original withdrawal of pending fallback | = | X(v) |
| 45 | X attributed cancel, expiry with proven exit, archive obligation | N(n) | X(n) |
| 46 | X live writer cancellation before signal, writer remains live through inspection | A | X+H |
| 47 | X accepted successful result with cleanup obligation, stopped writer | N(n) | E(s) |
| 48 | X GR GC accepted failed result, no retry due, stopped writer with edits | N(n) | J(n) |
| 49 | X BO watchdog, sibling reply, forced recovery, late result or status patch attempting to bypass a protected wait | = | = |
| 50 | BO legacy API, MCP, script or remote claim with required local D5 missing and possible exposure. Persist quarantine, deny start and preserve evidence | H | H |
| 51 | BO each source with positive proof of no exposure, valid input and dead owner, invalidate generation through Q3 | N(s) | N(s) |
| 52 | BO legitimate live owner, including fresh API and verified local D5. Scan cannot take it | A | A |
| 53 | BO persistent broken pin/manifest/owner, ambiguous legacy retry or unresolved writer. Record hold | H | H |
| 54 | BO verified repair of held unprepared input and authorized release | H | N(s) |

For 29 the test supplies the exact old and new metadata. Neither side can weaken the input. For 30 use ordinary unprepared e before duplicate detection. For 31 retain only a committed delay. In 34–35 d is N for RA and W for RW. For 41 v=s before attribution and n after capture. For 48 use e in place of n on remote rows with proven empty input. Never assume API exit from dispatcher restart. In 50 isolate a suspect live writer and retain its slot until proven stopped. With a committed exposure reservation and unresolved delivery use F for valid routes. Without a verified proof of prior non-exposure, 51 is forbidden.

### Replacement and publication

Use stopped source with consumed s and edits n for RC replacement and RF. RO has a never-claimed parent. RP has a completed parent awaiting cleanup. RL has a failed remote parent with certified empty input. Set admission, verification and gate decisions to success unless the row fixes a fault. Recovery drives all durable obligations to quiescence, including authorized admission and binding, without launching a new worker.

| Route | Fixed final state b after the obligation is durable |
| --- | --- |
| RC replacement | X(n) and one N(n) child with its own receipt and inherited delay |
| RF retry | J(n) and one N(n) child with its own receipt |
| RO approved | X(e) and one N(e) child |
| RP no PR | E(s) and one N(e) child with the proven pushed target |
| RL closed cloud | J(e) and one N(e) child |
| U | One ready union with its pinned head, all selected pending matches cancelled, proven nonmatches unchanged |

| ID | Paths and write or observation | Before | After |
| --- | --- | --- | --- |
| 55 | RC replacement, supersession plus admission debt | N(n) on parent alone | b |
| 56 | RF E2 failed POST plus archive and retry-evaluation debt | N(n) on parent alone | b |
| 57 | RO record approved generation and intended successor | owner wait alone | b |
| 58 | RP record authorized retry decision on completed parent, no earlier retry debt in fixture | E(s) alone | b |
| 59 | RL close proven failed cloud submission with retry debt, no earlier durable decision | F | b |
| 60 | RC RF RO RP RL each authorization checkpoint, outbox lease/ack, child INSERT with WAIT and receipt, retry decision and parent pointer, separately after debt | b | b |
| 61 | RC parent cancel with retained archive, RO retirement, after child insert | b | b |
| 62 | RC RF RP each writer-exit confirmation, before or after admission wherever reachable | b | b |
| 63 | RC RF RO RP RL final child bind R1, including atomic late insert + bind, missed wakeup after Z4 | b | b |
| 64 | I authorized retry of already stable source s, no earlier debt. Atomic R1 | source alone | source and one N(s) child |
| 65 | I invalid source, atomic H10 | source alone | source and one H child |
| 66 | RF no retry selected by durable evaluation | J(n) alone | J(n) alone |
| 67 | RC admission persistently denied before insertion, record gate wait | superseded parent fenced alone | superseded parent fenced alone |
| 68 | RC RF child admitted, source archive persistently broken, record hold | t+H and WAIT | t+H and WAIT |
| 69 | RF failed POST before exit, writer still alive, each admission write after E2 | failed parent fenced and WAIT | failed parent fenced and WAIT |
| 70 | RC RF verified repair of 68 | t+H and WAIT | b |
| 71 | RC RF child cancelled after disposition with source archive owed | b | t(n) and cancelled child |
| 72 | All retry paths duplicate replay after bind | b | b |
| 73 | All retry paths wrong recipient, parent generation, pin, project, receipt or existing child collision, persistent conflict write | H on transfer | H on transfer |
| 74 | U admission with supersession set | Ø | b |
| 75 | U each constituent cancellation plus edge, nonmatch resolution, final release | b | b |
| 76 | U unresolved ancestry persists at edge check | union WAIT | union WAIT |

In 68–71 t is X for RC and J for RF. For 72 use b from the five replacement routes. For stable direct R1 use 25 on the already bound child. In 73 preserve the unrelated row and every committed disposition unchanged. For 60–63 inspect WAIT **before reconciliation** after every intermediate write. Until admission there is no child. After admission only final binding can remove WAIT. After A5 the new tuple exists but cleanup still blocks. After Z4 a missing callback cannot strand the child. Run RF in both orders, including exit and cleanup before retry admission. If the parent has no writer or attributed tree, require explicit evidence of that fact in place of A5/Z4. When a recorded decision already owes a retry, use 60 rather than the no-debt setup of 58.

| ID | All applicable routes × each separate boundary | Before | After |
| --- | --- | --- | --- |
| 77 | D DO DD RA RS RC RF RP RQ RW X BO, every applicable #1320 A1 reservation, A2 object/index, A3 ref, A4 registration, A5 publication, Z1 tracked, Z2 untracked, Z3 protocol and Z4 release write | f | f |
| 78 | BO replay of each recovery write from the normal tables, kill during restart | same row's before cell | same row's after cell |
| 79 | Any DB boundary with persistent lock through inspection | frozen prior prefix | frozen committed prefix |

For 77 choose f from the *committed destination* before injection. Use b for RC replacement, RF retry and RP, N(n) for orphan and same-row reuse, K(n) for quota, d(v) for deferral with v fixed by 34 or 35, X(n) for cancel, E(s) for success and J(n) for failed no-retry. Skip capture for discard-only cleanup. Head-only omits A2 and A4. Before A5 replay the same reservation, after A5 perform cleanup only. No Git access to a released slot. Apply 78 and 79 to the additional admission and fault cases below as well. In 79 admit nothing on unreadable state, then follow the original cell once writable. Internal WIP fault handling remains #1320's.

### Competing consumers at release

Run the following schedule for **each** release in 31, 33–40, 42, 51, 54, 60–64, 70, 75 and 77 that makes a protected input ready. Include direct R1 and Q1. For atomic R1, w means the recipient does not exist yet. Freeze clocks at readiness, including expiry of any delay. Let r be that single ready row (P for the elected probe, N otherwise) and w its exact preceding wait or fence. Include each intermediate WAIT, A5 and Z4 before a separate bind. Select a mandatory local input for this schedule. For an empty retry add a mandatory local target pin. For a never-claimed reroute use a local pin without prior attribution. Use a second, compatible fresh task j behind the protected candidate. The competitor is a named role-eligible H, M or MD in separate runs, then simultaneous H and M. A released discussion uses MD. Also run a pull already blocked on the release transaction. Once it obtains the DB lock it must see 81. Use two fresh controls for simultaneous pulls. For this table kill **the indicated participant only**, keeping other owners alive. Observe the specified schedule before the next autonomous tick.

| ID | Intervention | Before | After |
| --- | --- | --- | --- |
| 80 | Pull-only process dies at eligibility check on the last committed pre-release state, before the release writer takes its lock | w | w |
| 81 | Pull-only process dies at eligibility check immediately **after** release commit, before any dispatcher tick | r | r |
| 82 | Competing pull skips r and acquires j. Kill pull at j's C1, reconcile only that dead claim | r and N(e) on j | r and N(e) on j |
| 83 | Same pull at j's V, no start observed | r and N(e) on j | r and F on j |
| 84 | Pulls have returned j to live started recipients. Kill losing contender at capable winner's C1 | r and started controls | one claimed generation on r and started controls |
| 85 | Two capable schedulers plus H and M. Kill losing contender at winner's D5 | one reserved preparation | one verified preparation |
| 86 | Same schedule at winner's V | one verified preparation | one dispatch reservation |
| 87 | Same schedule at winner's L2 | one dispatch reservation | one launch reservation |
| 88 | Same schedule at winner's L3 with surviving child | one launch reservation | one live child |
| 89 | Same schedule at winner's L4 before start | one live child without PID bind | one live child with PID bind |
| 90 | Same schedule at S | one bound child before start | Y |

For 80–81 run again without killing the poller and require actual delivery of j. Assert identical protected-row snapshots across the skip, including probe identity, private ref and receipt sequence. For 84–90 freeze the winner at the boundary, run a stale callback from a previous generation and a fresh poll, then let it finish. Only the capable winner sees the verified manifest, exactly once. Reverse the first two contenders and race two capable C1 transactions under a barrier. A lost response never licenses a second winner.

### Separate commits and fault overrides

These variants override the normal case only for the specified inputs. `a` is a recorded authorization alone. `L` is a held admission obligation with no runnable child. `p` is defined above.

| ID | Paths and write or observation | Before | After |
| --- | --- | --- | --- |
| 91 | I IW U direct admission, no prior obligation, issue receipt before INSERT | Ø | a |
| 92 | RC RF RP RL RO issuer commit with an obligation and retrievable decision, including reply loss | b | b |
| 93 | RC RF RP RL RO uncertain remote admission, persist uncertainty after request, authoritative lookup unavailable | L | L |
| 94 | RO transient authorization failure, record retry generation and delay | owner wait | owner wait with delay |
| 95 | RC RF RO RP RL permanent denial after recorded decision, no authorized child | L | L |
| 96 | RC RF RO RP RL held child has both WAIT and an independent closed pool gate, commit transfer proof only | source disposition from b and W(v) child awaiting release | source disposition from b and W(v) child awaiting release |
| 97 | RA RD RT RE RS RC already spent signed grant, no new authority, commit recovery gate wait | G(v) | G(v) |
| 98 | X cancellation during committed nonterminal save/cleanup with destination f, replacing destination only | f | X(v) |
| 99 | X cancellation on H | H | X+H |
| 100 | D DO DD RQ RW denied gate resume, p is original wait | = | = |
| 101 | H M MD D DO DD T TD C CR CI G transient contention clears on restart, valid unexposed claim, exhausted retries before hold commit | N(u) | H |
| 102 | RQ active probe, verified unchanged deferral with probe retirement | N(n) | N(s) |
| 103 | RQ probe persistent restore fault, hold and vacate probe position | H | H |
| 104 | GR GC G matching verified prior request/session exists on entry to recovery, each adoption write before a new post | A | A |
| 105 | IW IA active owner heartbeat, checkpoint, context, memory credit, session projection, each k separately | = | p[k] |
| 106 | X accepted late original after confirmed fallback cancellation, no WIP obligation | original failed with fallback cancelled | original completed with fallback cancelled |
| 107 | X authorized canary completion after D5 on fresh unchanged review | N(n) | E(e) |
| 108 | X watchdog validated launched failure reservation, stopped attributed writer, archive through Z4 | N(n) | failed with n |
| 109 | X ordinary unsaved pending watchdog failure | N(e) | failed with e |
| 110 | X dependent orphaning on ordinary parent cancellation with idle child, one transaction | parent pending and child pending | parent cancelled and child orphaned |

91 supplies the receipt retained on the before side of 26–28, 64–65 and 74. Ø there means no **task or debt**. For 96 v is the child's input from b, with transfer evidence recorded but no ready publication. Recheck R1 when the other wait clears. For 97 use v=s before D5 and n after D5. For 98 use only nonterminal same-row saves from 77, v is the archived input from that fixture. For 101 use u=s before D5. In 102 the old probe is retired on either recovery path. For 108 include all applicable 77 writes with f fixed to failed with n. No protected pending row takes 109.

## Test matrix for the later implementation

Generate `test_<family>[path,variant,write,side]` for each row below. Expand all applicable paths from the inventory, both sides and every component write. Require exactly one expected state for every generated key. Fail collection on missing paths, duplicate expectations, unspecified variants or unmapped new writers. Use file-backed SQLite with independent processes, real temporary linked worktrees and bare origin, fake remote services recording accepted sends, and controllable barriers. Kill the process at each write, reopen using real startup twice, then drive the next eligible tick. Repeat the same injection in recovery. Compare the pre-restart prefix as well as the indicated end state.

| Test family | Setup | Interruptions | Assertions in addition to the cell |
| --- | --- | --- | --- |
| `surface` | Enumerate selectors, direct gates, task SQL, transition registry, adapters and callbacks against the pinned search | 01, 25, new caller bypass | Predicate reached before any spend. Unknown capability cannot impersonate dispatcher |
| `skip` | Bound dirty, head-only, empty retry, pin-only, malformed, legacy, busy, held, revoked and delayed rows before fresh work. Each selector stage, local_inputs declaration and delivery setting | 01, 25, 43, 49, 80–83 | No skipped-row mutation. Compare full task, claim history, lease, dispatch_attempt, signed spend, receipt history, nonces, grants, slots, intent, probe and Git refs. Fresh control immediately available |
| `claim` | CEA off, test, enforce with valid grant, refused grant, stale version and direct calls | 02–11, 24–25 | Only winner spends. Savepoint abort leaves no spend. Commit ambiguity resolved by generation. No unverified task body, grant or lease |
| `expose` | HTTP and MCP lost replies, local PID before/after start, scripts, duplicate starts and late callback after reclaim | 08–18, 24–25, 84–90 | One authority, guarded nonce even with enforcement off. No replay of F. No second script execution |
| `adapters` | Independent review, largest held review, first carrier unusable, cap reroute, shadow, cloud continuation/timeout, frozen request, adoption and reminder | 01–02, 05–07, 10–14, 19–25, 29–30 | No shadow prompt for protected row. Same request/session on readback. Ambiguous acceptance produces no new send. No skipped-row cost |
| `bind` | Ingress, work intent descendants, duplicate survivor, preclaim park, override, missing independent reviewer, pinned provider | 26–30, 36, 40, 43 | Binding cannot erase protected requirements, change signed payload silently or grant execution |
| `recover` | Ordinary, force, CLI stale, unspawned, startup with dispatcher off/on, API-claimed bound row with and without exposure evidence, live fresh control | 03–04, 24, 31–35, 41–54, 77–79 | No role-path cleanup. No live takeover or generation reuse. Repair resumes the exact input |
| `release` | Quota probe and peers, pool/override and gate release, direct R1 and delayed child. Two capable processes versus H and M | 36–43, 63–64, 77–90 | Named pull immediately after release gets only j. Intact pin and probe. Compare winner HEAD, index modes/blobs, staged and unstaged bytes, deletions, untracked files and absence of foreign files. Only completed launched probe frees peers |
| `replace` | Capacity reuse separately from enforced RE_ADMIT. Failed POST before exit. Missing PR, cloud failure and owner approval. Distinct consumed s and final n | 33, 55–73, 77–79, 80–90 | Inspect after enqueue before cancel, both sides of A5/Z4 and bind, suppress wakeups. One authorized recipient, exact final pin, no base fallback, no resurrected parent, no duplicate receipt or retry |
| `supersede` | Union with two pending matches, moved head, concurrent claim, failed ancestry read and cancellation | 44, 74–76, 78–79 | No delivery before final edge. Preserve winning claimant. Replay cancels each matched row once |
| `progress` | More protected rows than one page, continuous higher priority arrivals, shared roles, restart between turns and temporarily unavailable slot | 01–02, 38–43, 80–90 | Fresh task reachable in same scan. Oldest eligible served on fair turns. A skipped probe stays intact. A genuinely deferred probe vacates its place |
| `admission` | Local and remote receipt stores, owner refusal, compound pool wait, spent grant | 91–97 | Retrieve original decision once. No attempt increment on replay. Never manufacture a signed grant |
| `faults` | Late cancel, broken probe, active projection, stale callback, canary and watchdog | 98–110 | Assert committed disposition, probe vacancy, preserved replacement evidence, no new exposure |
| `replay` | Each prior fixture, SQLite lock and acknowledgement loss | 78–79 over every applicable boundary | No writes while blocked, no doubled release, publication, grant, launch or child on second startup |

**Scope.** No changes here to capture, restore, attachment, cleanup algorithms or pin collection. #1299 gap 1 receives only the dependency and hold contract. Gap 3's unknown-launch disposition and accounting remain separate. Keep retry policy, successor naming, CEA budgets, quota timing and provider control with their owners. This is a design for one later implementation after independent review at the exact head. That implementation needs the generated matrix, zero new full-suite failures against main and independent approval at its exact head.

## Appendix · reproducible coverage search

Run at repository root. This includes comments, registry entries, indirect method references used as retry callbacks and all task UPDATEs, including parameterized status writes. Results are grouped by file and matched term with every line number retained, including repeated matches on a line. Paths outside src/agent_crew retain their repository prefix. Scripts use the same interfaces. The chaos poll is an HTTP client and the lineage backfill calls the cancel writer.

```bash
python3 - <<'PY'
from collections import defaultdict
from subprocess import check_output
rev = '8690563fa143c3f6ab8bbd4858ec92695a0223fc'
words = """
_dispatch_claim _dispatch_task dispatch_task _claim_spawned_child _dispatcher_loop
dequeue dequeue_discuss_for_agent claim_through_gate _record_claim_on gate_claim
record_dispatch bind_dispatch_target start_execution record_attribution set_push_at
set_claimed_branch record_prepared_review_base record_pool_grant_use _pool_gate_dispatch
get_next_task get_next_discuss_task _run_script_test_task execute_test_task
_claimable _claimable_cloud_reviews cloud_review_skip_ids dispatch_chatgpt_review freeze_review_request bind_review_request _repost_request
dispatch_cloud_for_role _route_capped_implement launch_shadow_review reserve_cloud_shadow_launch
reconcile_chatgpt_review reconcile_cloud_dispatch reconcile_shadow_reviews
authorize_task enqueue enqueue_with_receipt _enqueue_with_inherited_risk retry_of _backfill_legacy_task_metadata
bind_work_intent _bind_work_intent_on _adopt_blocked_review_lineage_in_txn
reroute_stale_provider_bindings _reroute_parked_binding bind_independent_reviews
readmit_parked_owner_conflicts _finish_owner_readmission _requeue_orphans
defer_push_delivery defer_provider_capacity defer_prep_retry requeue_through_gate
requeue requeue_dispatcher_claim reset_stale_to_pending recover_orphan_task
park_codex_quota resume_codex_quota park_pool_hold _park_pool_hold_on resume_pool_hold
cancel_with_binding cancel supersede outbox_claim _restore_task_wip _prepare_worktree_for_task
_try_push_next _try_push_discuss _write_dispatch_prompt_file _resume_tier3_gate resume_tier3_gate
record_heartbeat bump_activity local_inputs _readmit_provider_capacity _auto_retry_failed_task
expire_stale _drain_script_tests _requeue_stale_cloud_once _enqueue_cloud_retry_once
""".split()
pattern = r'\b(' + '|'.join(words) + r')\b|/tasks/next|INSERT (OR [A-Z]+ )?INTO tasks|UPDATE tasks|_task_state\.transition'
data = check_output(['git','grep','-noE',pattern,rev,'--','src','scripts','tools'],text=True)
hits = defaultdict(list)
for line in data.splitlines():
    _,file,n,term = line.split(':',3)
    hits[file.removeprefix('src/agent_crew/'),term].append(n)
for (file,term),nums in sorted(hits.items()):
    print(file, term, ','.join(nums))
print('absent', *sorted(set(words)-{term for _,term in hits}))
PY
```

```text
cea/README.md enqueue 63
cea/__init__.py enqueue 15
cea/__init__.py enqueue_with_receipt 13
cea/adapters.py _auto_retry_failed_task 66
cea/adapters.py enqueue 28,50,57
cea/auth.py enqueue 201
cea/callsites.py _auto_retry_failed_task 311
cea/callsites.py _requeue_orphans 298
cea/callsites.py defer_prep_retry 304
cea/callsites.py defer_provider_capacity 303
cea/callsites.py defer_push_delivery 302
cea/callsites.py dequeue 16
cea/callsites.py enqueue 4,312
cea/callsites.py enqueue_with_receipt 14
cea/callsites.py gate_claim 184,393,404
cea/callsites.py park_pool_hold 306
cea/callsites.py record_dispatch 17
cea/callsites.py recover_orphan_task 301
cea/callsites.py requeue 294,298,348
cea/callsites.py requeue_dispatcher_claim 301
cea/callsites.py reset_stale_to_pending 307
cea/callsites.py resume_codex_quota 305
cea/callsites.py start_execution 19
cea/cascade_contract.py enqueue 17
cea/cascade_contract.py enqueue_with_receipt 16
cea/engine.py enqueue 781,1449
cea/intent.py _requeue_orphans 63
cea/intent.py requeue 63
cea/runtime_state.py enqueue 21
cea/store.py cancel 450
cea/validator.py _dispatch_task 18
cea/validator.py dequeue 15
cea/validator.py enqueue 3,13,37,193,194,195,196,201,520
cea/validator.py requeue 381,384
chatgpt_review.py UPDATE tasks 1609
chatgpt_review.py _claimable 411,715
chatgpt_review.py _repost_request 1205,1564
chatgpt_review.py bind_review_request 913
chatgpt_review.py dequeue 8,729
chatgpt_review.py dispatch_chatgpt_review 704
chatgpt_review.py freeze_review_request 863
chatgpt_review.py reconcile_chatgpt_review 1058,1638
chatgpt_review.py record_attribution 783
chatgpt_review.py record_dispatch 8,764
chatgpt_review.py requeue 756,778,791,795,808,880
chatgpt_review.py set_push_at 826,843,925,928
claude_cloud.py _claimable_cloud_reviews 297,1103,1207,1260
claude_cloud.py _enqueue_cloud_retry_once 985,1014
claude_cloud.py _requeue_stale_cloud_once 1001,1908,2037
claude_cloud.py _route_capped_implement 1162,1298,1306
claude_cloud.py _try_push_next 1247
claude_cloud.py cloud_review_skip_ids 1205,1335
claude_cloud.py dequeue 7,1167,1247,1333
claude_cloud.py dispatch_cloud_for_role 599,1228
claude_cloud.py enqueue 1044,1049,1955
claude_cloud.py launch_shadow_review 1588
claude_cloud.py local_inputs 1091
claude_cloud.py reconcile_cloud_dispatch 26,615,1921,2095,2102
claude_cloud.py reconcile_shadow_reviews 1684
claude_cloud.py record_attribution 9,962,1457,1556,1633,1665
claude_cloud.py record_dispatch 7,78,1248,1395
claude_cloud.py requeue 1183,1190,1385,1407,1415,1466
claude_cloud.py reserve_cloud_shadow_launch 1626
claude_cloud.py retry_of 1031,1199,1199,1202,1202
claude_cloud.py set_claimed_branch 1353
claude_cloud.py set_push_at 1575
cli.py cancel 1867,1884,1896,1949,1973,1976,2295
cli.py enqueue 2429,2686,3084,3569,3676,3798,3802,3818,3831,3847,3860,3908,4087,4099,4104,4217,4218
cli.py expire_stale 1981
cli.py reset_stale_to_pending 2296
cli.py supersede 859,865
context_pack.py retry_of 159,290,305,306,307,696,696,741,741,1299,1299
discussion.py enqueue 55
github.py retry_of 1047
instructions.py /tasks/next 195,227
instructions.py enqueue 185,708
instructions.py get_next_task 86,192,227,916
lineage_human_gate.py _bind_work_intent_on 1873
lineage_human_gate.py enqueue 172,1110
lineage_human_gate.py retry_of 148
lineage_human_gate.py supersede 797,1431
loop.py enqueue 22,126,319,359,392
mcp_server.py bump_activity 13,568,572
mcp_server.py cancel 602
mcp_server.py dequeue 192,225,228,277
mcp_server.py dequeue_discuss_for_agent 274
mcp_server.py enqueue 473
mcp_server.py get_next_discuss_task 270,277
mcp_server.py get_next_task 9,66,135,143,176,186,228,330
mcp_server.py record_dispatch 124,135
mcp_server.py requeue 140,143
memory_delivery.py UPDATE tasks 110
memory_hybrid.py cancel 83,89,105,107,126,129,451,460,460,644,650,656,800,921,924
pipeline.py _enqueue_with_inherited_risk 1452,2509,2918,3121,3330
pipeline.py _try_push_next 17
pipeline.py cancel 2044
pipeline.py enqueue 5,6,1196,1468,1745,2019,2024,2047,2167,2282,2499
pipeline.py requeue 930,994,994,1229
pipeline.py resume_tier3_gate 3365
pipeline.py retry_of 2898
pool_signal.py cancel 5
procedural_memory.py supersede 516,605
prompts/task_loop.py bump_activity 134,173,177
prompts/task_loop.py get_next_task 25,93,173,176
protocol.py enqueue 54,57
queue.py /tasks/next 6462
queue.py INSERT INTO tasks 3728
queue.py UPDATE tasks 1835,1850,1872,1944,1983,4033,4092,4295,4311,4384,4891,4938,5336,5542,5798,5805,5939,5965,6025,6076,6182,6203,6234,6263,6335,6369,6918,7758,8251,8279,8448,8456,8467,8519,8651,8731,8782,8852,8856,8910,8944,9034,9066,9132,9245,9355,9454,9654,10401,10417,10438,10463,10723,11565,11569,11595,11639
queue.py _adopt_blocked_review_lineage_in_txn 3686,4290,4322
queue.py _auto_retry_failed_task 359,4517
queue.py _backfill_legacy_task_metadata 1673,1950
queue.py _bind_work_intent_on 3750,4412,4894,4940
queue.py _finish_owner_readmission 3934,3991,4105
queue.py _park_pool_hold_on 9060,9064,9109
queue.py _readmit_provider_capacity 8817
queue.py _record_claim_on 5546,8236
queue.py _reroute_parked_binding 5774,5816
queue.py _task_state.transition 3947,5860,9428,9465
queue.py _try_push_next 6462
queue.py authorize_task 3273,4054,5158
queue.py bind_dispatch_target 8503
queue.py bind_independent_reviews 5874
queue.py bind_review_request 6185
queue.py bind_work_intent 4843
queue.py bump_activity 10392
queue.py cancel 153,154,160,162,162,5857,6819,9270,9280,9350,9360,9364,9428,9442,9460,9479,9533,9542,9547,9551,9553,9573,9578
queue.py cancel_with_binding 9274,9343
queue.py claim_through_gate 5455,5458,6620,9901
queue.py defer_prep_retry 5559,8742,8761
queue.py defer_provider_capacity 8797,8835
queue.py defer_push_delivery 5559,6402,8687,8718
queue.py dequeue 2177,5456,5504,6378,6385,6435,6444,8238,8748,8804,9888,9895
queue.py dequeue_discuss_for_agent 5456,5466,9856
queue.py enqueue 168,342,1111,1475,1529,1626,2177,2635,2847,2851,2945,2978,3096,3183,3445,3494,3586,3631,3760,3806,3845,4061,4179,4717,4785,5035,5089,5522,5582,5772,5957,6020,7966,11109,11451
queue.py enqueue_with_receipt 2840,3246,3292,3487,4070,5173,5222,5463
queue.py expire_stale 9530,9578,9585,9592,9628
queue.py freeze_review_request 6043,6134
queue.py gate_claim 5447
queue.py local_inputs 1517,1519
queue.py outbox_claim 7646
queue.py park_codex_quota 8927
queue.py park_pool_hold 9071,9093
queue.py readmit_parked_owner_conflicts 3955
queue.py reconcile_cloud_dispatch 9814
queue.py record_attribution 6983,10527
queue.py record_dispatch 6659,8245,8343,9707,9722,10515
queue.py record_heartbeat 8637
queue.py record_pool_grant_use 9177
queue.py record_prepared_review_base 4263
queue.py requeue 384,465,508,795,3098,4185,5558,5566,5566,5569,5598,8694,8881,8899,9077,9213,9626,9658,9659
queue.py requeue_dispatcher_claim 5558,9208,9240
queue.py requeue_through_gate 5556,5562,8717,8723,8760,8773,8834,8842,8885,8899,9024,9092,9239,9646
queue.py reroute_stale_provider_bindings 3856,5754,6612,9112
queue.py reserve_cloud_shadow_launch 6229
queue.py reset_stale_to_pending 5560,9621,9647
queue.py resume_codex_quota 9009,9025
queue.py resume_pool_hold 9120
queue.py retry_of 356,961,1970,1971,3829,4043,4518,5100,5101,5102,7160,7189,7189,7189,10548,10599,10614,10614,10632
queue.py set_claimed_branch 10408
queue.py set_push_at 10425
queue.py start_execution 8543
queue.py supersede 405,423,3864,3866,10515,10975
role_mapping.py enqueue 260
script_tester.py execute_test_task 1295
scripts/chaos/qouta_failure_containment.py /tasks/next 139
scripts/lineage/backfill_1216.py cancel_with_binding 19
scripts/measure_row15_shadow.py enqueue 161
scripts/runtime_swap.py _requeue_orphans 228
server.py /tasks/next 9296,9329,9365,9373,9398
server.py _auto_retry_failed_task 5945,8193,8234,8264,8270,8278,8323,8341,8346,8391,8412,8420,10004
server.py _claim_spawned_child 3530,6945,7033,7862
server.py _dispatch_task 1810,5472,5539,5596,7808,7847
server.py _dispatcher_loop 3825,5466,5613,7379
server.py _drain_script_tests 5302,5319
server.py _pool_gate_dispatch 4226,7715,8007
server.py _prepare_worktree_for_task 998,1004,1270,1321,1335,1358,1519,1541,1693,1710,1766,1835,1841,1851,1888,1900,1905,5962
server.py _readmit_provider_capacity 7177,8187
server.py _requeue_orphans 3696,3824
server.py _restore_task_wip 1466,5996
server.py _resume_tier3_gate 77,10580
server.py _run_script_test_task 5188,5312,5580
server.py _try_push_discuss 4748,4754,9963
server.py _try_push_next 1809,1969,4744,4754,4817,7525,7851,7902,7906,7922,8010,8180,8408,8729,9880,10200,10202,10589,10592
server.py _write_dispatch_prompt_file 2079,6925
server.py bind_dispatch_target 6222,6954,6960
server.py bind_independent_reviews 5143,7843
server.py bind_work_intent 9166,9172
server.py cancel 549,1929,2172,2176,3470,3483,3491,3497,3502,3521,3536,3538,3548,3609,3616,3658,3670,3839,6942,6942,7284,7827,7829,7857,8230,9686,10383,10414,10414,10417,10480,10482,10483,10501,10520
server.py cancel_with_binding 551,556
server.py cloud_review_skip_ids 7643
server.py defer_prep_retry 5364
server.py defer_provider_capacity 7173
server.py dequeue 5307,7577,7588,7619,7644,7662,9324,9329
server.py dequeue_discuss_for_agent 7770
server.py dispatch_chatgpt_review 7581
server.py dispatch_cloud_for_role 5169,7599,7608,7621
server.py dispatch_task 7747,7750,7847
server.py enqueue 390,419,1967,3880,3905,3908,3921,5946,7594,7901,8142,8160,8177,8226,8388,8961,9244,9248,10006,10015,10176,10178,10327
server.py execute_test_task 5265
server.py expire_stale 1918,1921,10487,10492,10517,10520,10530
server.py get_next_task 9297,9304,9311
server.py launch_shadow_review 7723
server.py outbox_claim 10208,10234
server.py park_codex_quota 7202
server.py park_pool_hold 4125,4370
server.py readmit_parked_owner_conflicts 4814,7526
server.py reconcile_shadow_reviews 4806,7533
server.py record_attribution 5236,6107
server.py record_dispatch 1928,3062,3496,4821,5202,6233,6244,9350,9363,9365
server.py record_heartbeat 5260,7039,10606
server.py record_pool_grant_use 4243
server.py record_prepared_review_base 4525
server.py recover_orphan_task 10438,10468
server.py requeue 1341,1736,1738,1759,1981,3718,3744,4251,4417,5218,5220,5246,5248,5367,5377,5522,5526,5612,5659,6881,7166,7194,7216,7226,7560,7702,7710,7789,7796,9370,9373,10463,10466
server.py requeue_dispatcher_claim 4843,5513,10459
server.py reroute_stale_provider_bindings 4304,5106
server.py resume_codex_quota 4070,4076
server.py resume_pool_hold 4310,4334,4340,4385
server.py resume_tier3_gate 77
server.py retry_of 1472,5945,5949,6125,6507,6507,8211,8371
server.py start_execution 5227,9523
server.py supersede 9189,9194
setup.py get_next_task 438
task_context.py local_inputs 151
task_context.py retry_of 204
task_state.py UPDATE tasks 3,367
task_state.py _finish_owner_readmission 244
task_state.py _park_pool_hold_on 169
task_state.py _reroute_parked_binding 177
task_state.py bind_independent_reviews 189
task_state.py cancel 28,232,233
task_state.py cancel_with_binding 234,240
task_state.py claim_through_gate 120
task_state.py defer_prep_retry 130,131
task_state.py defer_provider_capacity 136,137
task_state.py defer_push_delivery 124,125
task_state.py park_codex_quota 158,159
task_state.py park_pool_hold 168
task_state.py record_prepared_review_base 183
task_state.py requeue 127,132,138,143,144,145,155,166
task_state.py requeue_dispatcher_claim 147,148
task_state.py reset_stale_to_pending 153
task_state.py resume_codex_quota 163,164
task_state.py resume_pool_hold 172,173
triage.py enqueue 357
union_tests.py cancel 103
union_tests.py enqueue 110
union_tests.py supersede 66
watch.py enqueue 8,18,28,29,81,511,544,582,587,590,594,595,603,635,636,647,812,874,912,914,915,917
absent _dispatch_claim
```
