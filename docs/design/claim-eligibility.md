# One eligibility rule before claim and delivery

**Proposal for [#1322](https://github.com/truhojunbot-tech/agent_crew/issues/1322).** A release makes a row available to the consumers that can supply its exact inputs. It never makes those inputs optional. A named HTTP poller that arrives first after a quota probe is released must be able to take the next fresh task while leaving the probe, saved tree and all execution authority untouched.

This addresses [review gap 2](https://github.com/truhojunbot-tech/agent_crew/pull/1320#issuecomment-7859500095). Use [#1320 at 3bbc1c13](https://github.com/truhojunbot-tech/agent_crew/blob/3bbc1c134ba44f860be1bf104bbacfd119153f91/docs/design/1299-wip-ownership.md) for ownership, phases, C1, D1–D5, R1, A5, Z4 and Q1–Q4. That design is parked. The proposed records below describe the interface to it. Neither design has landed on the surveyed main.

## Surface on main

All anchors are relative to `src/agent_crew/` at [f2800148](https://github.com/truhojunbot-tech/agent_crew/tree/f28001482b224ce2b05481dabfe6a8d5c5ccadfe/src/agent_crew). Ranges beginning with a colon refer to the previous file. The appendix gives the reproducible search and every hit. Read from both ends, from public entry points to worker exposure and from every task write back to its callers.

**There is one task INSERT, one SQL acquisition, two dequeue functions and six calls to record_dispatch.** Neither the SQL mutation nor the CEA claim gate alone covers delivery. The name `_dispatch_claim` in the issue has no definition or use here. The push path is the dispatcher loop, queue claim and `_dispatch_task`. The old wake hooks return immediately (server.py:4744–4750). Pane submission in setup.py:99 starts a viewer.

### Acquisition and exposure

Each path ID below indexes the interruption tables. Split comma-separated variants into separate paths, even when they share a function.

| ID | Entry and path to the consumer | Proof the path can supply |
| --- | --- | --- |
| Q, QD | queue.py:6414–6500,6503–6663 ordinary dequeue (independent-only, explicit override, named role, unnamed role, agent only, unrestricted), queue.py:9892–9944 targeted discuss. Both reach queue.py:5492–5587,8272–8302. Include direct calls to the gate | Default to ordinary fresh work for an unspecified caller. Require explicit internal authority even for a direct call |
| H | server.py:3456–3463,9301–9418 GET /tasks/next → Q → API dispatch → task with nonce. Test default both, push, api and mcp. The channel is api. Literal delivery setting api falls back to both. mcp returns 405 | Neither HTTP mode prepares a tree. Keep project, anonymous and role checks |
| M, MD | mcp_server.py:186–268 get_next_task → Q, :270–301 get_next_discuss_task → QD. Shared :118–184,75–95 API dispatch and payload | Same limit as HTTP even with a named local provider |
| D, DO, DD | server.py:7379,7483–7499,7644 role loop, :7662 override-only, :7670–7755 primary, extra slot and local cloud fallback, :7770–7813 discuss → Q or QD → :5459–5500,5539,5959–6007,6107–6127,6233–6248,6804–6878,6925–6958. Include app.state entry :7847 | Only a local runner wired through #1320 D in a verified slot can take saved WIP. Resolve actual target before claim, including a role change after override. A discuss runner without D skips |
| T, TD | server.py:5302–5319 direct script drain → Q, :5576–5582 dispatcher diversion → :5188–5299 API dispatch, start, attribution and script execution. script_tester.py:636–649,1295–1322 | Can prove test refs when resolved and fixed before use. Disposable test checkout cannot restore local WIP |
| C, CR, CI | server.py:7599,7608,7621 cloud implement and review, :5161–5175 independent review → claude_cloud.py:1103–1123,1205–1226,1333–1356,1395–1457,1482–1575. Includes derived branch, continuation, timeout recovery and fresh launch | Remote repo and immutable revision only where proven. A session ID or a prompt asking for verification cannot satisfy local D |
| CC | claude_cloud.py:1298,1306 → :1162–1190 cloud daily or USD cap → Q → annotate, reroute or delay, requeue | A real acquisition even without dispatch. Cannot take WIP to route it elsewhere |
| CS | server.py:7723 → claude_cloud.py:1588–1679, queue.py:6265–6276 shadow reservation before local prep | Auxiliary review only. Gate before reservation, cost, prompt and CLI. Never send a local or exclusive input to shadow |
| G | server.py:7581 → chatgpt_review.py:411–421,704–764,783–892,895–929 → queue.py:6151–6240 freeze, post, read back, bind or adopt | Exact repo, PR, head, base, scope and carrier for a remote review only. Check the actual candidate before the first-row carrier probe |
| GR, GC | server.py:4022–4041,4804–4810,7531–7533 → chatgpt_review.py:1058–1105,1203–1263,1564–1638 recovery, adoption and one reminder. claude_cloud.py:1684–1729,1856–1912,1921–2102 cloud and shadow reconciliation | Continue only the recorded request/session. Repost is a reminder for the same request. Never reassign the task on readback |
| GC → I | claude_cloud.py:1997–2023 → pipeline.py:3016,3121 inserts a linked review before cloud success. Parent cancel can orphan an active child at queue.py:9495–9503 | Wait for the exact parent result, then release once |
| GR, GC result | chatgpt_review.py:1284–1365,1410–1437 direct or sibling reply, claude_cloud.py:1869–1903 marked review → queue.py:6723,7033–7071 | Bind acceptance and cascade to the same result transaction |
| V, B, S | queue.py:8379–8513 dispatch, :8539–8560 PID/lease bind, :10444–10490 branch and push markers, :10563–10668 attribution. server.py:3493–3558,6945–6958 process ownership, :9508–9529 POST /start and :5227 script start → queue.py:8579–8645 | These are independent entry points for stale callers. Require the winning generation even when bypassing dequeue |

### Insertion, binding and release

| ID | Current writers and callers | Boundary to guard |
| --- | --- | --- |
| I | queue.py:2874–2915,5071–5213 → :3273–3306 authorize → :3491,3744–3766. server.py:9210–9253, cli.py:4217, loop.py:126,319,359, discussion.py:55, triage.py:357, watch.py:912. Cascades via pipeline.py:1154–1196,1452–1468,2509,3121,3330 and server.py:8142. Tier 3 resume via server.py:10572–10594 → pipeline.py:3365–3382 | Root, review at new head, fix, review, test and conflict rebase. Classify every insert, including direct enqueue_with_receipt and copied context (pipeline.py:113–123) |
| I replacement | queue.py:3522–3523,3604–3608,3670–3677,4155–4174 and lineage_human_gate.py:667–710,2457–2474,2695–2738 | Verify stored replacement scope, admission_head_sha, replaces_task_id and one-use event. No new WIP entitlement. Use 26 for the atomic event and insert, 01 for denied delivery |
| IW, IA | server.py:9114–9177, cli.py:833, queue.py:3766,4448,4821,4879–4976 intent admission, later binding and descendants. queue.py:3702,4299–4350,4358–4421 duplicate review adoption and prepared base, server.py:4463–4539 | Intent and survivor metadata grant no execution. Reject any change of protected input. Include context patch/merge (queue.py:5358,6104,6393) and legacy backfill (:1673,1950–1984). Heartbeat, activity, checkpoint and delivery credit are projections only (queue.py:8673,10428, server.py:10611, mcp_server.py:568, memory_delivery.py:110) |
| RC | server.py:7172–7191,8187–8232 and queue.py:8848–8908 | Capacity reuse of same task versus enforced RE_ADMIT, retry insert then parent cancel |
| RF | server.py:9741,10003–10011,8234–8420,7302–7376 and queue.py:6723,6954–6994 | Accepted failed POST may enqueue retry before worker exit. Include duplicate result and cascade replay (server.py:10239–10378, queue.py:7682–7729) |
| RP, RL | pipeline.py:2882–2931 missing-PR retry, claude_cloud.py:932–985,1014–1057 closed cloud submit retry | Same authorized retry binding. Stale cloud closes without retry (:1001–1011). Legacy fallback currently returns false (pipeline.py:3384–3401, mcp_server.py:564) |
| RO | server.py:4814,7526 → queue.py:3971–4121, especially :4007,4049,4059,4086,4121 and :3950–3967 | Owner approval writes successor ID, inserts retry directly with receipt, then retires needs_human parent |
| U | queue.py:3879–3886 → union_tests.py:66–110 → queue.py:9487–9503 | Union admission precedes each conditional cancellation. No WIP transfer between constituent tests |
| RB, RI | server.py:5099–5146,7486–7487 → queue.py:5790–5851 stale provider override, :5910–6008,6019–6075 independent binding or block. claude_cloud.py:292–306,1340–1341 cloud holds | Select only permitted targets able to supply all requirements. No laundering through a metadata change |
| RQ, RW, RR | server.py:4043–4079,7202 → queue.py:8963–9080 quota park, probe and cohort. server.py:4121–4129,4226–4310,4334–4385,6814–6838,8007 → queue.py:9083–9182 pool, Gemini and review cap. Also queue.py:3872,6646–6650,9148, server.py:4304 → queue.py:5810,5852–5906 parked reroute | Include preclaim park, claimed park, direct resume, grant use (queue.py:9213–9242) and routed waiting_pool → pending |
| RA, RD | queue.py:5598–5650,8917–8951 generic requeue, :9244–9293 dispatcher-only. server.py:3744,4417,5218,5246,5659,7216,7702,7710,7789,7796,9375, mcp_server.py:140, chatgpt_review.py:756,778,791,808,880, claude_cloud.py:1183,1190,1385,1407,1415,1466. server.py:4821–4845 watchdog, :5510–5538 unspawned, :10442–10476 POST recover (force uses RA) | Every recovery returns through eligibility. Neither force nor an old lease proves exit |
| RT, RE, RS | queue.py:8723–8771 push refusal, :8778–8824 prep retry (server.py:5364), queue.py:9657–9694 stale reset (cli.py:2296) | Include callable legacy helpers. The registry at queue.py:5594–5596 alone misses capacity and park paths |
| BO | server.py:3696–3745,3823–3825 startup today only resets dispatcher claims when enabled. Also queue.py:1819–1850 migration, server.py:4804–4845 watchdog and adapter scans | Scan durable phases for **all** claim sources, including independent MCP processes and API-only startup |
| X | server.py:536–581,9691–9709,10385–10428,10480–10525, cli.py:1896–1976, mcp_server.py:602, queue.py:9306–9313,9379–9504,9566–9614,11615–11682 | Cancellation, dependent orphaning, late original versus fallback, expiry and watchdog failure may close authority. None grants a new claim |

Cross-check task_state.py:118–248,367 and protocol.py:97,195. Generic result status cannot create pending or in_progress. The canary can close without worker exposure (server.py:6048, queue.py:11434–11471). Preserve #1050 at queue.py:6682–6722, including sibling acceptance (chatgpt_review.py:1284–1365). Metadata reads (server.py:9420,9499 and mcp_server.py:578–595) return no usable dispatch nonce. Watch issues (watch.py:242), notices and announcements (queue.py:8049,5666), ports (setup.py:756), CEA lineage (cea/store.py:485) and outbox claims lease other objects. Only their resulting task writes enter the paths above.

## Decision and evidence

Use one queue-owned predicate `eligible(row, operation, consumer, evidence, expected_generation)`. Return a proof scoped to that operation or **SKIP**. A proof is a checked snapshot, never a transferable credential. All writers above call it on the current row and proposed transition. It is mandatory with CEA off, test or enforced. Only internal code can supply a runner, its verifier and its locked destination. Query parameters, a provider name, `claimed_via`, context, a matching role, a session and a caller's assertion of D5 confer no capability.

### Durable read set

The first three rows describe current evidence. The remaining rows propose logical columns in tasks.db alongside the existing cascade_outbox. Implement them with the #1320 records, with a single authoritative copy of each fact.

| Read from | Reject for this operation when |
| --- | --- |
| tasks.task_id, project, task_type, branch, pr_number, status, quarantine_field, context, error_info, claim_source, claimed_at, dispatched_at, dispatch_channel, dispatch_agent, dispatch_target, dispatch_attempt, lease_owner, lease_expires_at, last_heartbeat_at and task_exec_events.event_id/event/fields | Missing, unreadable, quarantined, wrong state or owner. Check context.repo, agent, agent_override, provider_pin, independent_review_binding, implementer_agent, push_not_before and push_refusal_reason. Honor live role policy, provider limits, pool signals/grants and independence. Inspect codex_quota_hold, cloud_review_hold and parking events. A historical PID cannot clear a hold. Re-evaluate cloud capacity before permitting the matching cloud consumer to clear its own wait |
| runtime_stop.paused/state/epoch, tasks.receipt_id → latest authorization_receipts.seq/state/attempt/receipt_json, signed_receipt_spent.nonce, dispatch_nonces.receipt_id/attempt/nonce/used_at/used_by, work_intents.external_operation_id/state/task_ids | STOP, stale authority, denial under existing gates, spent signed grant, superseded parent, wrong intent or wrong nonce for this phase. Preserve existing CEA modes and validated reuse. The current claim's signed spend must match its own operation on continuation. A HELD requeue receipt alone says nothing about WIP readiness |
| tasks.context.reviewed_sha, expected_head_sha, head_sha, worktree_base_sha, rebase_onto_floor_sha, rebase_source_sha, rebase_onto_sha, local_inputs, constituent_prs, retry_of, original_task_id, prev_task_id, lineage_root_task_id and task_exec_events frozen request/binding | Required target absent, conflicting, moved where a live pin is required, wrong project/repo/lineage or stale attempt. Compare Git commit objects, remote PR identity and frozen review evidence. Review/test must match their immutable target. Require declared local inputs on the authorized host and verify them against the bound input where applicable. Move the cloud exclusion (queue.py:1514–1519, claude_cloud.py:1091) before claim. An implementer's original artifact base and a fix's prior review are distinct from the resumed HEAD (server.py:1733–1819,4463–4512) |
| delivery(task_id, version, generation, phase, runner, operation_id, ready_seq, required_input, required_target, prepared_generation, attempt, launch_evidence, hold, probe_cohort). Join #1320 owner, operation, slot and attachment by project, repo, task, generation, slot ID and epoch | Another owner, active reservation, pending save, archive, cleanup, rollback, unknown launch, gate wait, hold, wrong epoch, wrong recipient or unresolved probe. Require a matching launch-capable dispatcher for a local probe. A missing record is unknown. Store the generation independently of best-effort claim telemetry |
| #1320 snapshot(producer, generation, token, private_ref, h, w, manifest, slot), consumer input and consumption generation | Missing, consumed without replacement, wrong tuple or unverified Git evidence. Resolve the exact create-only ref and objects in the correct common directory. Require h for head-only or w with first parent h for dirty. Verify token, manifest, slot registration and attachment by #1320. Never consult stash position. Only verified fresh or explicit empty permits ordinary base prep |
| dependency(source_task, source_generation, kind, recipient, obligation_id, authorized_payload, disposition, final_input, phase, recipient_generation, recipient_receipt, recipient_outcome, source_phase, reason) and cascade_outbox.parent_task_id/state/result_json where applicable | Any unresolved required edge, unapproved retry, changed recipient, missing source or wrong disposition. For retry, reserve one recipient per producer generation and one immutable source per child. Also serialize against reuse of the same generation. Multiple union edges are a conjunction |
| quota_cohort(project, pool, window_id, epoch, state, cutoff, task_id, park_generation, claim_generation, attempt, success_evidence), frozen membership and delivery.probe_cohort | Outstanding quota wait without Q1 release, wrong current window or generation, competing election, stale callback or peer outside the successful election's coverage |

Protect these values from generic patches. Changing any relevant fact increments the row version in the same transaction. Recheck joins even if the child version is unchanged. `error_info` and task_attribution alone cannot prove ownership. Legacy `wip_stash`, `wip_restored`, `wip_stash_error`, inferred retry IDs or missing evidence require reconciliation. Backfill only proven fresh rows or verified imports. Keep unresolved rows excluded on every open, including during migration. No dispatcher-only memory flag can protect another connection.

### One predicate at each boundary

1. **Classify the transition.** Insert and bind require trusted provenance, matching immutable identity and a complete declaration of required edges. They may create a *held* row without certifying it runnable. Metadata-only binding cannot change custody. Recovery and release require the exact predecessor phase, owner, inputs and disposition. They may discharge only the obligation proved complete. A transition to ready requires all edges satisfied. A cancellation writer may complete its own pending edge without granting execution. A close or safety hold may always reduce authority under its existing CAS. It cannot release other work implicitly.
2. **Validate the consumer.** For acquire, require ready, pending, due, no current claim, no fence or hold, valid gates and proof of every required input for the actual route. Resolve target and slot before acquisition. Fetch or inspect external evidence outside the SQLite writer lock. Use #1320 lock order, read-only preflight of Git and destination, then re-read the tuple and gates under BEGIN IMMEDIATE. Hold slot locks through reservation. A provider that can verify only a commit cannot take a saved tree. A remote review may prove a frozen artifact by identity. A plain pull cannot take a mandatory checkout, a local probe, a pending dependency or an unverified pin. Explicitly empty retries still require authorized binding.
3. **Acquire once.** Run the check inside both selectors before any parking side effect and again inside claim_through_gate **before queue.py:5544**. CAS pending, version, input, no active generation and unchanged dependencies. Commit C1 with fresh generation, runner, prior attribution invalidation, claimed event and CEA CLAIM including any signed spend. Roll back the entire candidate on a lost CAS or refused claim, including nested savepoints. Never return a task from a failed commit. No separate check-then-dequeue.
4. **Continue only that claim.** For prepare, dispatch, bind, expose and start, require in_progress and the same generation, runner, target, receipt, input, phase and expected attempt. Allow only its own reservation. For an elected probe require the current election at C1 and every continuation through completion. An ordinary ready peer must have its own committed Q1 release for this park generation. C1 proves ability to perform D. At D5 require the exact verified prepared bytes and attribution for this generation. Require that proof again before local dispatch and exposure. No early prompt, shadow copy, grant use, nonce or lease for a saved input. Verification failure after a legitimate C1 follows #1320 rollback or hold. It cannot become a fresh checkout.
5. **Fence delivery.** CAS once per generation at record_dispatch (V), including lease, event, attempt and nonce in one commit. Persist a single permission to expose before crossing the process/network boundary. Combine it with V for HTTP/MCP, use L2 for local spawn, the frozen request for ChatGPT and a submission reservation for cloud. For script execution use the one-shot start. Serialize the final recheck and send against reclaim using the same per-task exclusion, with cancellation retaining revocation before signal. Never replay an uncertain send. The worker may start before PID binding. Match the launch reservation then bind the same generation without resetting start. Reject stale PID, attribution, session, prompt, callback, start and result even when CEA is off. Guard direct dispatch by task ID and require current generation evidence for nonce-less internal calls. Preserve #1050 and authorized result revisions. A reminder, recovery of an existing session or shadow observation cannot authorize a second executor.

**A released input stays bound.** Neither release nor a skipped poll consumes it. A new claim cannot adopt an older generation's D5, even at the same path. Keep producer and consumer identities distinct. Recheck the stored pin at each acquire, including direct reclaims after cooldown. If verification becomes impossible after C1, keep #1320's hold and evidence, revoke exposure authority and vacate any failed probe atomically. Never turn a preflight skip into a claim-and-requeue.

**A skip is read-only.** No claimed timestamp, status, version, event, lease, heartbeat, dispatch, attempt, signed spend, receipt sequence, nonce mint/spend/revocation, grant, probe change, pin movement, reservation, context patch, failure or requeue. No row returned to that consumer. Separate reconciliation may record a persistent fault. Lack of capability is never a fault on the task. If the DB itself is unreadable, fail closed and retry with bounds.

**Make progress.** Replace first-row selection with ordered iteration through each applicable stage and then the next stage. Deduplicate skipped IDs for that pass only. Apply the predicate before LIMIT, independent selection, largest-review filtering, cloud holds, carrier probing and probe election. Recompute preferences after removing a loser. Page by stable keys to exhaustion of the pass's finite snapshot. Do no slow I/O under the queue write lock. Malformed JSON must be isolated per row, including SQL prefilters. A busy slot excludes only candidates needing that slot.

Assign a monotonic ready_seq on each actual admission or release. Keep it through failed probes of eligibility. At every second available scheduling opportunity for a runner, consider its oldest eligible row across all its supported role/override queues first. Use existing priority and preferences on the other turns. Track turn parity with successful acquisitions per runner in tasks.db, including across restart. Use a single stable runner key for all aliases sharing the resource. Count only that runner's wins. An HTTP poller cannot advance the local dispatcher's turn. Apply this before a busy role can monopolize a shared slot. A requeued winner goes to the tail. With finite older work, fair lock access, continued scheduling and a compatible available runner, each such turn removes an older eligible row or takes this one. No capable runner means a visible wait, never a downgrade. A periodic scan and startup read durable ready rows and incomplete operations. Wakeups only shorten latency. Hold or defer a stalled probe through #1320 Q and apply the RQ rollover below so another eligible probe can run. Only a completed launched probe of that cohort releases peers.

## Hold contract for replacement work

An obligation is durable **at the first write that creates the ordering**, even if no child exists yet. Store the source generation (an admission generation for a never-claimed source), intended recipient or pending decision, replay key, original authorization inputs, required disposition and phase. A unique operation ID links admission to its outcome. Keep admission, pool, quota and owner approval waits independent. Releasing one leaves the others in force. A WAIT child may have tasks.status=pending for compatibility. Every selector, pending watchdog, rerouter, direct dispatch and release must honor its dependency. Use a non-runnable hold for unresolved evidence. Keep the prior pin and retain BOUND during recovery waits without overriding an accepted disposition. Do not mutate signed payloads to encode this state.

**There are two admission commits.** queue.py:3273–3306 records authorization before :3744–3782 writes the task and QUEUED transition. Blind retry can increment an attempt (cea/engine.py:1074–1094). Persist the unique operation key and authorized payload digest with the decision in the authority's transaction. On restart retrieve and validate that exact decision before issuing another request. Reuse the answer only for the same authorized payload and valid gate state. For a separate receipt store (cea/service.py:105–141), require equivalent authoritative lookup or idempotent response. If the answer is unknowable, hold the obligation. Never infer refusal from a missing task row. In the second transaction compare authorization, dependency and parent again, then link the receipt and transition it with the INSERT.

* **RC reuse.** On ordinary permitted reuse, persist the same-row destination and save fence with the capacity decision. Complete the existing receipt transition exactly once, retaining the delay. No successor, no parent cancellation, no early visibility. A refused transition stays in gate wait. A spent signed grant cannot be reset to simulate permission. If reuse lacks a valid next grant, stay in gate wait until authorized readmission. Use the replacement path if the gate requires it. Do not apply a second requeue transition when Z4 finishes an already gated operation.
* **RC replacement.** Commit SUPERSEDED and a frozen readmission obligation together. Freeze parent redelivery even though the parent still says in_progress. Reenter existing admission with the same authorized request. Insert child, its receipt link, QUEUED transition and WAIT atomically. Confirm that exact child, then commit the parent cancellation, revocation/end and archive obligation before signalling. Keep a terminal SUPERSEDED receipt terminal while revoking any outstanding nonces. A matching replacement cancellation must preserve its linked WAIT child across queue.py:9497–9502. Ordinary cancellation keeps its dependent semantics and invalidates any unauthorized transfer.
* **RF.** Commit the accepted failed result, source barrier and owed retry evaluation together (E2). Keep the exact disposition. Replay the existing decision against its durable inputs. If authorized, admit once behind WAIT even while the writer is alive. On a durable no-retry decision close the evaluation without manufacturing a child. Never infer exit from POST. RP and RL use the same barrier when a successor needs a source, including a completed source awaiting cleanup. Require positive proof of no transferable WIP for a base-only retry.
* **RO.** Persist the dependency when recording the owner approval generation and successor ID. Replay only with verified approval. Insert held with its own receipt, then retire the exact parked parent. Owner-conflict approval cannot release a WIP recovery hold.
* **U.** Record a union hold and the finite candidate set with admission. Resolve each item by existing project, PR, head, parent, ancestry and pending CAS rules. Record cancellation and edge completion together, or record a proven non-match as skipped. On unreadable evidence keep the unresolved edge. Release only after the set is complete and the union is still eligible. No automatic resurrection of cancelled tests.
* **Join.** Record final input on the source generation at A5 and cleanup completion at Z4, retaining both even if admission comes later. No separate wakeup is required. After disposition, verified writer exit, publication, cleanup, valid child authority and all other holds clear, CAS WAIT → bound ready with the final tuple and single recipient (R1). If already resolved, do this in the child INSERT. A consumed s can never substitute for the new n. Preserve immutable producer evidence. A later child save becomes its own input. For a never-attributed source, record its verified empty or still-unconsumed input and absence of a writer explicitly. Do not follow a moving retry_of pointer.

Startup reconciles parent dispositions and archived generations before releasing waiting recipients. Scan both sides of every edge, including operations lacking children and cleaned sources still owed a bind. Retry uncertain writes by reading the committed phase. Same key, generation, payload and receipt means resume. A collision, wrong generation, held source, permanent denial or missing proof blocks transfer. A transient gate refusal waits for valid admission. Do not cancel on a mere duplicate ID. Cancellation of the child closes its edge against replay. The source's archive still finishes. No transfer can override STOP, CEA, lineage or existing retry policy.

### When a recipient or its parent is cancelled

**RC and RO.** The dependency stores two independent facts, `recipient_outcome` and `source_phase`. At child insertion bind the obligation to the exact child admission generation, task ID, project, repo, authorized payload digest and receipt ID. At the WAIT child's cancel CAS, check that tuple and source generation, commit `recipient_outcome=CANCELLED` with child cancellation, revoke remaining authority, spend outstanding nonces and end its lease. Keep the unique recipient key occupied permanently. This change disables R1 in the same commit, including a racing wakeup that already read WAIT.

Startup and inline retirement must process **source_phase even for a cancelled recipient**. On RC finish the recorded parent cancellation from in_progress with SUPERSEDED preserved. On RO retire the matching needs_human parent as cancelled against the recorded approval generation. Revoke each nonterminal parent receipt, invalidate outstanding nonces and end each lease once. Complete any archive under the original generation and keep the final pin with the source. If already retired, resume only the unfinished archive. Commit source completion independently of delivery. A verified cancelled child proves admission for retirement only. Source retirement and R1 remain separate commits for RC and RO. Neither startup, duplicate admission, a second approval scan nor an archive callback may recreate, redirect or release it. A matching ID without the recorded admission tuple proves nothing. Freeze that transfer for investigation and leave the foreign row alone. If R1 won before a regular child cancellation, use X against the actual child phase.

**GC cloud implementation → review.** Preserve the existing order. Before child authorization record a dependency on the active parent generation, dispatch attempt, cloud session, project, repo, branch, PR, observed head and intended review. Store the exact result evidence for revalidation. Insert the review with its receipt link, prev_task_id and WAIT in one transaction. Check that the parent remains live and matches. No selector can take the review, including direct and independent review dispatch. Never adopt a same-ID or duplicate survivor lacking this dependency. A mismatch freezes the operation.

The parent success transaction must validate the same evidence and child identity. Commit accepted success, receipt consumption, lease end and satisfaction of this edge together. Publish one ready sequence there if no other wait remains. Record that the cascade already has this review. Replaying the outcome cannot enqueue a second one. On lost acknowledgement reread that commit. Without it, retain WAIT and resume the same session's reconciliation on the next verified provider observation. Startup can finish owed admission from stored evidence but cannot infer success from review existence. A parent failure or cancellation closes the edge, blocks any later insertion, and orphans its waiting review atomically. An independently cancelled review remains cancelled. Keep its operation key closed. A later verified parent success can commit its own outcome with that review recorded as cancelled and no new review obligation. When parent success wins, stale parent cancellation is refused. When cancellation wins, stale success and release are refused.

**X active dependents.** Except for the exact authorized replacement retained by RC or RO, parent cancellation must enumerate linked dependents under its write lock, including claimed and parked rows. Apply the same rule to descendants whose prerequisite becomes invalid. In that transaction mark affected children orphaned, close their edges, fence delivery and reuse, retire the current claim, invalidate the lease, revoke unspent authority and outstanding nonces, and record any writer and archive obligation with the exact generation, slot, epoch and pin. Serialize against claim, start, result and release. An already accepted terminal child keeps its disposition. Reject late callbacks. A stale delivery permission cannot start work. On startup, quarantine a legacy active review missing required parent success before accepting any further execution, even when the parent has yet to be cancelled.

Only signal after commit. A live or unverified writer keeps the fence across startup, including a remote executor and a legacy active review in the cloud gap. After proven quiescence use the recorded #1320 archive or disposable rollback, retain the input and leave the child orphaned. No redelivery. A cleanup error adds a hold without undoing orphaning. Missing local attribution never licenses touching a role checkout.

### Remote review acceptance

GR direct and sibling reply acceptance revalidate the generation, frozen request, carrier, artifact, posted binding, selected reply and any sibling provenance under the result lock. Commit the acceptance binding, reply projection, verdict, receipt consumption, lease end and one durable cascade obligation together. GC remote review success follows the same rule with its exact session and marked verdict evidence. Require one accepted identity per task generation. A replay of the same reply reads the recorded decision. On a handler exception or lost acknowledgement, reread the committed acceptance before any failure writer can run. A conflicting reply cannot revise the binding.

Use a recoverable outbox entry even for an immediately runnable cascade. The current live default can mark it applied before the effect (queue.py:7033–7071). Reserve by acceptance identity, run through the normal idempotent successor path, verify its exact effect, then mark applied. A closed gate leaves the obligation pending. Startup resumes admission or confirms the committed effect without accepting the verdict again. Rollback leaves the same remote request active, with no accepted reply or cascade. Reconcile that request on the next poll. Never create a second dispatch or initial post to recover the transaction.

### Union supersession

**U.** In the transaction for **each** edge, including a skip, lock for writing and require the same live union admission generation, membership digest, project, repo, pinned head, WAIT phase and open edge. Revalidate the candidate's original identity, parent, pending status, generation and pin against the ancestry proof. A claim or changed candidate wins over stale selection. Close that edge as skipped without touching the winner. Recheck the same union generation on recovery before resuming the first unfinished edge. The final release transaction repeats the union check and requires every edge resolved. Union cancellation closes all remaining edges and invalidates release in its own cancellation transaction. Previous cancellations stand. Neither a stale loop nor startup may touch another candidate for that generation. A later cancel of a released union follows ordinary X.

### RQ · quota election and rollover

**One current window.** Serialize park, election, retirement, completion, peer release and rollover under BEGIN IMMEDIATE on the same project and quota pool in tasks.db. Keep one authoritative current window ID per key, even when schedulers see different candidates. Use increasing window IDs and monotonically increasing election epochs across windows. Keep the epoch on rollover. Keep a durable set of outstanding waits keyed by task and park generation, including their original timing markers, other holds and input obligations. Maintain a durable park sequence, with a new position on each fresh park. A vacant window takes **all** outstanding waits, including new arrivals. It has no cutoff. Losing its last candidate cannot exclude a later arrival.

**Q1 election.** Require the current vacant window, matching epoch, an outstanding eligible park generation, a capable route and open timing and resume gates under that lock. Commit the epoch increment, election, resume, receipt decision and probe marker together. Only the elected wait becomes P, ready exclusively under that election. Freeze the covered set of outstanding (task, park generation) pairs at this commit with the existing cutoff `failed_at <= resumed_at`. A park committed later is outside even with an equal or backdated timestamp. A lost CAS rolls back everything, including on a different candidate. A stale observation never authorizes a retry. Read the current window again. A skipped poll or restart before C1 leaves the election intact. Attach the claim generation at C1 and dispatch attempt at V in those transactions. Compare project, pool, window, epoch, task, park generation and every assigned claim and dispatch field on every subsequent write.

**Retirement without success.** In the transaction that invalidates the election, revoke its delivery and start rights, retire outstanding lease and nonce, commit the row's disposition and **roll over** as defined below. Never publish ordinary ready, even transiently. Apply this to every path including direct requeue, startup, watchdog, cancellation and deferral.

* For same-row reuse, replace the elected generation with one fresh non-runnable quota wait at the tail. Preserve the exact input, immutable target, timing and any delay. Before attribution return the prior pin s, using Q3 for a dead unexposed claim after any disposable rollback. After D5, including after V but before L2, reserve capture of the attributed tree as n. Only a committed verified unchanged deferral (L5) keeps s instead. For work spanning commits, store the fenced quota destination, generation and archive or cleanup obligation at retirement. A5 and Z4 finish that same destination once. Until then no election or peer release may take it. Never perform Git work in the rollover transaction.
* Pool deferral, gate wait and recovery hold retain the quota wait underneath. Q2, Q4, reroute, repair and cleanup can clear only their own barrier. The next possible release is Q1, as a new probe or a covered peer of a **new** successful election. Preserve terminal, orphan and superseded dispositions with their archive and dependency obligations. Remove those rows from candidacy. A valid terminal disposition without proven launch (including 107) also retires without probe success. Neither replacement admission nor a cascade inherits election rights.
* Use the existing requeue gate once for the retired claim at its normal boundary (Q3, Z4 or an already committed decision). Record its outcome by operation and generation. At Q1 revalidate current authority and all gates. Do not append a second reuse transition or increment the attempt again for that return. Where still owed, commit the ordinary resume transition with Q1. Keep spent signed grants spent, denied returns in gate wait and refused resumes unchanged. Neither rollover nor replay grants authority.
* A live or uncertain launch cannot be recovered as unexposed. Retain the election while awaiting disposition. If safety revocation or a non-success disposition retires it with a possible writer, block the next probe election and launch for this cohort until quiescence is proved. Keep the task fence and snapshot on unknown consumption even after exit. A missing PID cannot distinguish a crash before spawn from an unrecorded child that already exited. Neither history permits automatic reuse of the old authority. A pre-exposure restore hold with no possible writer blocks only that input.

**Success and peers.** Commit success only with accepted completion of the exact current elected tuple and verified launch. Move to succeeded, remove the winner from outstanding waits and prohibit another election. On the peer tick visit the entire finite covered set. For each release recheck the current succeeded window, epoch, exact proof, frozen membership, unchanged outstanding park generation and all release gates in one transaction. Record that release and remove the wait atomically. Preserve the committed prefix across restart. A released peer keeps its own authorization after closure. No remaining wait inherits it.

**Rollover.** Close the old window, invalidate all election and peer-release rights against it and install a fresh vacant window over all remaining waits in one CAS transaction. Carry pins, fences, unresolved edges, markers and delays unchanged, including later arrivals. Retain old evidence for audit only. Rollover itself releases nobody. A concurrent park, repair, cancellation or release serializes on the same key. Check the expected current ID, epoch, state and affected generations under lock. A losing writer rereads without replaying a stale decision.

1. On retirement without success always roll over in the retirement transaction, even if other old members remain eligible. There is no frozen vacant interval.
2. After success close in the last covered peer’s resolution transaction, or in the success commit if no covered peer remains. If only blocked peers remain, **also close** at the end of the peer pass. Revalidate the remaining covered set and its barriers under lock against the preflight evidence. Retry changed decisions. Missing proof, an independent hold or a closed timing gate prevents release but cannot require waiting for repair to close. Never use a filtered selector's empty result as proof of exhaustion. If interrupted, the next periodic pass resumes from durable outstanding waits, including when no covered row is ready.

On either side of a crash there is exactly one current window. On rollback reconcile the old window from its durable phase without inferring an uncommitted disposition. After commit never rotate again for the same cause. Ignore old successes, retirements, timers and release requests even if the same task wins again. On the next scheduling pass scan the vacant window in durable park order, skipping blocked rows and trying the next eligible candidate. At election and peer release keep the existing quota readiness test (server.py:2017–2034), including the pool delay for a genuinely reparked exhausted probe (:4055–4059). Recovery alone never reports another exhaustion or resets a clock. Preserve STOP, CEA, provider, pool and runner checks. With continuing passes, fair access and those gates open, a due j with a capable runner can win without repair of an older held i.

## Red-team table · path × interruption

The observation is **after one complete reconciliation, before ordinary scheduling**. Also assert the precise committed prefix before reopening. Every row expands over the named paths, variants and writes separately. Each side has one expected end state. Inputs are fixed before injection. In the normal fixture the killed scheduler is dead, storage is durable, gates allow reuse, no further fault occurs, and no provider result arrives spontaneously. Run recovery twice. The second run must add no transition. No ordinary delivery occurs in recovery. For a proven dead claim without exposure or attribution, recover through Q3. For a stopped attributed local writer with known disposition and no durable destination, use O1. For legacy or inconsistent claims first apply 50–53. Do this on writable startup before offering affected rows, even if the dispatcher is disabled. A process lacking the necessary evidence leaves the durable exclusion to the capable reconciler.

A DB write is a transaction commit. Abort after each constituent statement, including receipt append, spend, event, context, CAS and savepoint release, as **before**. Lost commit reply is **after**. Split each listed file, Git, prompt and remote write at its own boundary. For any cell, retain exactly the side's committed prefix of audit, attempt, grants, nonce and metadata plus the specified recovery writes. A rolled-back write leaves none of its effects. No test may infer the expected input from the recovered database.

* `N(v)` means ready pending with exactly v, no usable old generation, lease or nonce. `s` is the frozen prior input, `n` the one replacement of the attributed tree, `e` verified empty. `v` is fixed by the fixture. A recovery to N passes through the existing requeue gate exactly once when retiring a claim. Retire outstanding authority atomically. No launched attempt for preparation. Preserve #1297 accounting and the committed dispatch history.
* `K(v)`, `W(v)`, `G(v)` mean saved quota wait, pool wait and gate wait. `P(v)` is N with the one elected probe. `H` is a frozen recovery hold with all evidence retained and no delivery. `X(v)`, `J(v)`, `E(v)` are cancelled, accepted failed and accepted completed, respectively, after required cleanup. `+H` preserves the committed disposition under a hold.
* `A` is the one live authorized executor with its original lease and generation. `F` means exclusive exposure reservation with outcome unproved, no second send or automatic reclaim. `Y` is the same authorized executor with its start recorded once. For local launch the observable here is solely exclusion from new delivery until the launch owner resolves disposition. No inference of input consumption.
* `p` denotes a fixture's **specific** pre-state with no reconciliation due. For a metadata commit `p[k]` is exactly p with the named mutation k. `Ø` means no inserted row or debt. `=` in a cell means byte-for-byte unchanged from that fixture's p. No wildcard for success or failure.
* **Elected probe override.** A crash before C1 with no retirement keeps P. On retirement without probe success replace every same-row return to N(v) by K(v) in the new vacant window. This includes recovery on the before side of a disposition, and applies through 77–79. Preserve W, G and H as additional barriers over that quota wait. Never apply this substitution to an ordinary released peer or an unrelated child.
* Default N cells assume reusable authorization. For each claim already committed with a spent signed grant and no valid next authority, add G at the **requeue** boundary instead of publishing N or making K eligible. Never clear signed_receipt_spent. A refused acquire before C1 uses 01. A newly admitted child uses its own authorization.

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
| 22 | GR reminder post, skip/failure evidence and comment mirror, each after reservation. GC and GR each session/request projection, cost, push and nonterminal reconciliation write with A | A | A |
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
| 61 | RC parent cancel with retained archive, RO retirement, after child insert with live WAIT recipient | b | b |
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
| 74 | U admission with supersession set, union remains live | Ø | b |
| 75 | U live generation, each constituent cancellation plus edge, nonmatch resolution, final release | b | b |
| 76 | U unresolved ancestry persists at edge check | union WAIT | union WAIT |

In 68–71 t is X for RC and J for RF. For 72 use b from the five replacement routes. For stable direct R1 use 25 on the already bound child. In 73 preserve the unrelated row and every committed disposition unchanged. For 60–63 inspect WAIT **before reconciliation** after every intermediate write. Until admission there is no child. After admission only final binding can remove WAIT. After A5 the new tuple exists but cleanup still blocks. After Z4 a missing callback cannot strand the child. Run RF in both orders, including exit and cleanup before retry admission. If the parent has no writer or attributed tree, require explicit evidence of that fact in place of A5/Z4. When a recorded decision already owes a retry, use 60 rather than the no-debt setup of 58.

| ID | All applicable routes × each separate boundary | Before | After |
| --- | --- | --- | --- |
| 77 | D DO DD RA RS RC RF RP RQ RW X BO, every applicable #1320 A1 reservation, A2 object/index, A3 ref, A4 registration, A5 publication, Z1 tracked, Z2 untracked, Z3 protocol and Z4 release write | f | f |
| 78 | BO replay of each recovery write from the normal tables, kill during restart | same row's before cell | same row's after cell |
| 79 | Any DB boundary with persistent lock through inspection | frozen prior prefix | frozen committed prefix |

For 77 choose f from the *committed destination* before injection. Use b for RC replacement, RF retry and RP, N(n) for orphan and same-row reuse, K(n) for quota, d(v) for deferral with v fixed by 34 or 35, X(n) for cancel, E(s) for success and J(n) for failed no-retry. Skip capture for discard-only cleanup. Head-only omits A2 and A4. Before A5 replay the same reservation, after A5 perform cleanup only. No Git access to a released slot. Apply 78 and 79 to all subsequent recovery writes, including the cancellation and election races. In 79 admit nothing on unreadable state, then follow the original cell once writable. Internal WIP fault handling remains #1320's.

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
| 102 | RQ active probe, verified unchanged deferral with probe retirement | K(n) | K(s) |
| 103 | RQ probe persistent restore fault before exposure, hold and roll over | H over quota wait | H over quota wait |
| 104 | GR GC G matching verified prior request/session exists on entry to recovery, each adoption write before a new post | A | A |
| 105 | IW IA active owner heartbeat, checkpoint, context, memory credit, session projection, each k separately | = | p[k] |
| 106 | X accepted late original after confirmed fallback cancellation, no WIP obligation | original failed with fallback cancelled | original completed with fallback cancelled |
| 107 | X authorized canary completion after D5 on fresh unchanged review | N(n) | E(e) |
| 108 | X watchdog validated launched failure reservation, stopped attributed writer, archive through Z4 | N(n) | failed with n |
| 109 | X ordinary unsaved pending watchdog failure | N(e) | failed with e |
| 110 | X dependent orphaning on ordinary parent cancellation with idle child, one transaction | parent pending and child pending | parent cancelled and child orphaned |

91 supplies the receipt retained on the before side of 26–28, 64–65 and 74. Ø there means no **task or debt**. For 96 v is the child's input from b, with transfer evidence recorded but no ready publication. Recheck R1 when the other wait clears. For 97 use v=s before D5 and n after D5. For 98 use only nonterminal same-row saves from 77, v is the archived input from that fixture. For 101 use u=s before D5. In 102–103 retirement includes rollover on either recovery path. In 102 an interrupted L5 leaves attributed work to capture. A committed L5 owes only cleanup. For 108 include all applicable 77 writes with f fixed to failed with n. No protected pending row takes 109.

### Cancellation and remote acceptance races

These rows specialize 22, 26, 38–39, 44–48, 60–77 and 110. Use 78–79 on each applicable write below. The crash interrupts only the indicated operation. Do not execute an uncommitted competing action on restart. Observe after durable recovery, before a new external observation or scheduler tick. For 134–137 drain the committed outbox through recovery with expired leases and an available successor authority, subject to the specified STOP state. Each variant has fixed evidence before the run.

**Recipient fixtures.** Use the RC and RO fixtures for b. Let c be X(n) parent on RC and X(e) parent on RO, each with one cancelled recipient, a closed transfer, retired authority on both rows, retained source input and zero runnable replacements. The source writer is stopped except in 117. In 111–115 check the raw prefix before reopening. A cancelled recipient with unfinished source_phase must still have an enforceable source fence. Neither pass may reacquire that parent. Include the RO case with an explicitly retained unconsumed pin in place of e throughout.

| ID | Paths and boundary | Before | After |
| --- | --- | --- | --- |
| 111 | RC RO child cancellation after WAIT insert, before source disposition | b | c |
| 112 | RC RO source cancellation or retirement after 111 committed | c | c |
| 113 | RC RO source disposition first, child cancellation has not run | b | b |
| 114 | RC RO WAIT child cancellation after 113, before release | b | c |
| 115 | RC RO after child cancellation, every outstanding archive write from 77, source completion and duplicate admission or R1 attempt | c | c |
| 116 | RC RO foreign cancelled row at intended ID, persist conflict with unretired source | frozen source and untouched foreign row | frozen source and untouched foreign row |
| 117 | RC original writer still live through inspection after recipient cancellation, source cancel before signal | X+H and cancelled child | X+H and cancelled child |

**Cloud fixtures.** `C0` is the original in-progress cloud dispatch without a review or obligation. `CW` is the same parent with one matching WAIT review. `CE` is the completed parent with exactly one ready review pinned to the observed PR and SHA. `CX` is the cancelled parent with one orphaned review, both authorities retired. For CX the remote writer is proven stopped. On parent result rollback no acceptance or result receipt consumption survives. A committed child admission still stands. Keep gates open and admission retrievable. Cases with live writers explicitly say so.

| ID | Paths and boundary | Before | After |
| --- | --- | --- | --- |
| 118 | GC record obligation from verified cloud observation before authorization | C0 | CW |
| 119 | GC I issuer commit, review INSERT and duplicate admission replay, each with obligation durable | CW | CW |
| 120 | GC Q H M G CR CI competing acquisition before parent success | CW | CW |
| 121 | GC parent success with release, including lost commit acknowledgement | CW | CE |
| 122 | GC duplicate parent result, stale parent cancellation and duplicate cascade after success, each separately | CE | CE |
| 123 | GC X parent cancellation while review waits | CW | CX |
| 124 | GC parent cancellation after obligation but before review insertion, remote exit verified | CW | cancelled parent without child |
| 125 | GC delayed parent success and attempted release after 123 | CX | CX |
| 126 | GC review cancelled while parent active, then no new external observation | CW | active parent and cancelled review |
| 127 | GC wrong session, generation or PR head persists at parent success, record conflict | frozen transfer and WAIT | frozen transfer and WAIT |
| 128 | X parent cancellation with authorized active dependent, both live through inspection | two active owners | two revoked fenced owners |
| 129 | X after 128, each signal attempt with both writers still live | two revoked fenced owners | two revoked fenced owners |
| 130 | X after 128 with exit proven, each archive and cleanup write for the dependent | cancelled parent and archived orphan | cancelled parent and archived orphan |
| 131 | X parent cancellation before dependent claim, idle child | parent pending and child pending | parent cancelled and child orphaned |
| 132 | X legacy active dependent with no verified writer location, persist orphan recovery hold after parent cancel | revoked orphan under hold | revoked orphan under hold |
| 133 | GC X parent cancellation with legacy active review already violating WAIT, both writers live | active parent and quarantined review | two revoked fenced owners |

In 128 and 133 the after state has a cancelled parent and orphaned child, with no valid start or result authority and no slot reuse. Run 130 with local attributed n, disposable s and certified empty remote e separately. For 123–124 and 161 use an outstanding remote reconciliation with verified writer exit. Its in-progress task still awaits a committed provider disposition. For 121 repeat 80–90 with a checkout-required review and race eligible remote reviewers on the same pinned review in a separate run. Only a matching release permits a claim.

**Review fixtures.** `R` is the original in-progress request or cloud session with no accepted verdict, receipt consumption or cascade. `Accepted` is one committed completion, one accepted reply binding and exactly one applied cascade effect after replay. Use approval → test and request_changes → fix separately, with one enabled successor. `Deferred` has the same acceptance but one pending cascade and no effect under STOP.

| ID | Paths and boundary | Before | After |
| --- | --- | --- | --- |
| 134 | GR direct, GR sibling and GC marked review, acceptance transaction including before_commit and lost reply | R | Accepted |
| 135 | GR GC after committed acceptance, each outbox reservation, successor authorization, INSERT, acknowledgement, context mirror and duplicate reply | Accepted | Accepted |
| 136 | GR GC STOP permits result and defers cascade at acceptance | R | Deferred |
| 137 | GR GC gate reopening for pending cascade with recovery enabled | Deferred | Accepted |
| 138 | GR sibling evidence changes before commit, binding rejected | R | R |

After a rollback in 134, 136 or 138 verify the original frozen request, posted binding, lease, receipt and attempt are unchanged. Repoll with valid evidence and the same request identity. Execute 134 again and verify exactly one accepted comment ID, sibling provenance only on adoption, one receipt consumption and one successor. For 135 verify the effect by its immutable key even if the crash follows insertion but precedes outbox acknowledgement.

### Union and probe races

Use two verified pending matches in order. `U2` is the ready union with both cancelled. `Xk` is a cancelled union with exactly the first k constituents cancelled and the rest unchanged pending, no open edges. Run k=0 and k=1 separately. Inject cancellation at a transaction boundary. A before crash rolls back that action, so a still-live union finishes its remaining edges on restart. An after crash retains that cancellation. Interleave the other contender only as specified.

| ID | Paths and boundary | Before | After |
| --- | --- | --- | --- |
| 139 | U X cancellation after k edges before the next edge CAS | U2 | Xk |
| 140 | U stale edge CAS or release after 139 committed | Xk | Xk |
| 141 | U next edge wins first, interrupt its commit before cancellation starts | U2 | U2 |
| 142 | U X cancel immediately after the edge won, before any further edge or release | U2 | X(k+1) |
| 143 | U X cancellation after both edges before final release | U2 | X2 |
| 144 | U final release wins before cancellation | U2 | U2 |
| 145 | U X ordinary cancellation after release, before claim | U2 | X2 |
| 146 | U candidate two already claimed by live worker before second edge, record skip | ready union, first cancelled, second active | ready union, first cancelled, second active |
| 147 | U X cancellation while candidate two has a live winning claim after first edge | ready union, first cancelled, second active | cancelled union, first cancelled, second active |

For 141 inspect the immediate prefix k versus k+1 before startup. For 144 check WAIT versus released before recovery. Repeat 139–145 with a stale observed union version or generation attempting each mutation against the winner. It must change nothing. Also race a pending candidate claim after the constituent cancellation wins. It cannot acquire the cancelled row.

**RQ fixtures.** Two schedulers read the same vacant epoch with distinct eligible candidates i and j. Run both winner orders. `V0` has both parked and no election. `Pi` has only i elected and ready, j parked. `Li` is i's exact launched live generation with j parked. `V1` is the new vacant window with i deferred to pool over quota wait and j parked. `Pj` has i deferred and j alone elected in that window. `Si` has i completed, its success durable, j still parked until the peer tick. Keep worker liveness fixed while killing the election or result writer. No automatic election in startup.

| ID | Paths and boundary | Before | After |
| --- | --- | --- | --- |
| 148 | RQ competing Q1 commits, interrupt i before j retries | V0 | Pi |
| 149 | RQ j rechecks after i won, including stale different-candidate CAS | Pi | Pi |
| 150 | RQ j rechecks after i rolled back | V0 | i parked and j alone elected |
| 151 | RQ elected i deferred before claim, atomically vacate and park | Pi | V1 |
| 152 | RQ elect j after vacancy | V1 | Pj |
| 153 | RQ stale retirement and late success from retired i after j elected | Pj | Pj |
| 154 | RQ matched completion of launched i, commit success proof | Li | Si |
| 155 | RQ Q1 peer release under committed success | Si | i completed and j ready |
| 156 | RQ late completion during vacancy | V1 | V1 |
| 157 | RQ failed launched i, accepted failure with rollover, stopped writer and durable archive | K(n) and j parked | J(n) and j parked |
| 158 | RQ new election for j after 157 committed | J(n) and j parked | J(n) and j elected |
| 159 | RQ old launched i completion after 158, attempt to release a third parked peer | J(n), j elected, peer parked | J(n), j elected, peer parked |

Use 02–04, 10–16, 24 and 77 with the elected probe override. A live or uncertain launch retains exclusion under RQ. Run 151 also for hold, cancel and repark, fixing i's destination to H over quota wait, X(s) and K(s) respectively in place of pool deferral throughout 151–153 and 156. Repeat the stale callbacks after the same task wins a later election with a different park generation. Only a matching launch and completion can open a peer release. Rows 38–39 also apply per peer when a cohort contains more than two tasks.

### Further competing writes

| ID | Paths and boundary | Before | After |
| --- | --- | --- | --- |
| 160 | GC parent success after 126 committed | active parent and cancelled review | completed parent and cancelled review |
| 161 | GC parent failure while linked review waits, verified remote exit, no retry | CW | failed parent and orphaned review |
| 162 | GC late child admission after parent cancellation in 124 | cancelled parent without child | cancelled parent without child |
| 163 | X dependent result won first, cancel attributed parent with verified exit | N(n) parent and completed child | X(n) parent and completed child |
| 164 | RQ stale election based on V0 after 151, before a fresh election | V1 | V1 |
| 165 | RQ retire or complete stale generation of i after i itself wins a new election | i newly elected and j parked | i newly elected and j parked |
| 166 | RQ accepted completion with stopped attributed writer, before any peer release | K(n) and j parked | Si |

In 166 use the completed disposition E(s) for i and preserve its committed success proof through 77. In 154 the writer remains live through inspection and the completed disposition retains the cleanup fence. In 157 use J(n) for every applicable archive write, with rollover fixed at failed-result acceptance. In 165 fix the new epoch and generation in advance and compare the complete election tuple before and after the stale call.

### Probe retirement and window progress

**Dead claimant.** Start from Pi with j covered. Use the normal dead-owner fixture with proven non-exposure, reusable authority and no new quota failure. `Ki(v)` means a new vacant window with i in K(v) under one fresh park generation and j still parked. `Ji(v)` is that state with only j elected. Freeze scheduling through two startup passes. Check the raw committed prefix before either pass. Before the retirement commit the old election still excludes j. After it i has no runnable interval, even while saving.

| ID | Paths and boundary | Before | After |
| --- | --- | --- | --- |
| 167 | RQ BO i's C1 | Pi | Ki(s) |
| 168 | RQ BO D1–D4 and disposable rollback through Q3, each write | Ki(s) | Ki(s) |
| 169 | RQ BO i's D5 attribution | Ki(s) | Ki(n) |
| 170 | RQ BO V, each following pre-exposure write and the check immediately before L2 | Ki(n) | Ki(n) |
| 171 | RQ BO attributed orphan reservation with rollover, each capture and cleanup write through Z4 | Ki(n) | Ki(n) |
| 172 | RQ direct capable C1 on i without Q1, before j's election | Ki(v) | Ki(v) |
| 173 | RQ Q1 elect j racing 172, both lock orders | Ki(v) | Ji(v) |
| 174 | RQ direct capable C1, old V, start, retirement and completion on i after 173 | Ji(v) | Ji(v) |
| 175 | RQ Q1 peer release of i after j's verified launched success | j completed and i in K(v) | j completed and i in N(v) |

Run 172–175 after each recovered Ki in 167–171 and both sides of 102 with the specified v. Let all applicable delays expire. Let j win the fresh election, then drive it through exposure. Before its success only j runs. Compare i's exact producer, token, ref, HEAD, manifest and target with the fixture, including s after L5 and the single n after capture. Assert one original C1 spend where required, at most one receipt transition for that return, no new nonce or grant and zero launches or completion credit on i. Preserve V's committed attempt and invalidate its nonce. At 175 repeat 80–90 on i with a separate fresh control. Also race **two fresh elections** per 148–150, allowing i to win only via Q1. Repeat retirement with STOP, a spent grant without reuse, pool deferral and a persistent verification fault separately. Clearing each independent barrier alone leaves quota wait. With uncertain L2 use F and deny automatic replay even for a stopped child without launch evidence.

**Cutoff and rollover.** Use i as the original probe and j as a later arrival. In the success fixture add covered peer k with a persistent independent hold. `Old` is i completed with current success, k blocked, j outside. `Next` is a new vacant window with j parked and the specified hold carried unchanged. `New` is Next with j alone elected. Keep the restore fault in 103 persistent with no possible writer. A peer pass is a scheduling tick, separate from startup. For 178–179 include one other eligible peer already released and compare its committed release unchanged.

| ID | Paths and boundary | Before | After |
| --- | --- | --- | --- |
| 176 | RQ park j after i's cutoff, including equal or backdated failed_at | i elected alone, j absent from waits | i elected, j parked outside coverage |
| 177 | RQ BO i loses the last covered candidacy at 103, atomic hold and rollover with j outside | Next with i held | Next with i held |
| 178 | RQ peer release attempted for blocked k or later j under i's success | Old | Old |
| 179 | RQ end of peer pass with only k blocked, atomic rollover | Old | Next with k held |
| 180 | RQ Q1 on j before timing permits, after 177 or 179 | Next | Next |
| 181 | RQ first eligible Q1 on j with capable runner and gates open | Next | New |
| 182 | RQ late i success, stale election, retirement, rollover and old peer release, each against New | New | New |
| 183 | RQ verified repair of the held input after 181, while j remains elected | New | j elected and repaired row in K(v) |

For 176 also commit j **before** election with failed_at equal to resumed_at and require coverage. Race the park with rollover in both orders. In 177 inspect the old election before a rolled-back hold and exactly one new window after recovery. Also lose the last candidate before j parks, then insert j into the open vacancy. For 179 interrupt each statement and lose the commit reply. On rollback rerun the peer tick after both startups. On commit the repeated tick cannot close the successor on the old proof. Race repair and eligible release against closure. A committed release stands. A carried wait can use only a new election. Repeat 182 during vacancy and after 183, checking every old proof against the unchanged current tuple. Exercise reset, fresh account evidence and actual exhaustion repark delay. Once timing permits, drive j through verified launch and success without repairing the held row. Assert zero exposure of the held input, no release from old success and no repeat of any previously committed release. Run 183 separately with v fixed by the verified repair, then require j's own success and matching coverage before peer release.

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
| `cancel_recipient` | RC and RO exact child, same-ID foreign child, live source, duplicate admission and stale release | 111–117, 77–79 | Interrupt both commit orders. On matching cancellation assert terminal source, retired receipts, no usable nonce or lease, preserved pin and zero runnable replacements after two startup passes. A foreign ID never retires the source |
| `cloud_parent` | GC cloud review inserted before parent success, competing pull, duplicate reconciliation, moved PR and cancellation | 118–127, 160–162, 80–90 | Inspect WAIT at insert, release only once on matching success. Lost acknowledgement never repeats dispatch or review creation |
| `orphan_active` | Ordinary and legacy cloud dependents in pending, claimed, running and exit phases, with live local or remote writer | 128–133, 163, 77–79 | Revoke before signal. Deny stale start/result and slot reuse. Archive exactly once after exit, keep orphaned disposition |
| `remote_accept` | GR direct and sibling adoption, GC marked result, open gate and STOP, duplicate and conflicting reply | 134–138, 78–79 | Roll back after each binder statement. Reconcile same request. After commit verify one binding and one cascade effect, without a second post or dispatch |
| `union_cancel` | Two matches, claimed candidate, separate cancellation connection, stale union snapshot | 139–147, 78–79 | Race both winners at each edge and final release. Compare exact cancellation prefix before and after restart. No revival or stale cancellation |
| `probe_election` | Two writers choose distinct members from the same vacancy, reversed winners, re-election and late old completion | 148–159, 164–166, 38–39, 78–90 | At most one probe across the cohort. Compare losing task, receipt, nonce and epoch unchanged. Only current launched success releases peers |
| `probe_retirement` | Dead elected claimant, direct capable claim versus peer election, verified deferral, attributed capture, gate refusal | 167–175, 02–04, 10–12, 24, 77–90, 102–103, 157, 166 | One fresh park generation, exact pin, no ordinary claim or duplicate spend. Only the elected row runs before success |
| `probe_rollover` | Cutoff races, last candidate held, blocked peer after success, delayed arrival, stale callback and repair | 176–183, 38–39, 78–79, 103 | Exactly one current window across restart. Carry every unresolved wait. No stale credit or early release. Due j progresses without repair |
| `replay` | Each prior fixture, SQLite lock and acknowledgement loss | 78–79 over every applicable boundary | No writes while blocked, no doubled release, publication, grant, launch or child on second startup |

**Scope.** No changes here to capture, restore, attachment, cleanup algorithms or pin collection. #1299 gap 1 receives only the dependency and hold contract. Gap 3's unknown-launch disposition and accounting remain separate. Keep retry policy, successor naming, CEA budgets, quota timing and provider control with their owners. This is a design for one later implementation after independent review at the exact head. That implementation needs the generated matrix, zero new full-suite failures against main and independent approval at its exact head.

## Appendix · reproducible coverage search

Run at repository root. This includes comments, registry entries, indirect method references used as retry callbacks and all task UPDATEs, including parameterized status writes. Results are grouped by file and matched term with every line number retained, including repeated matches on a line. Paths outside src/agent_crew retain their repository prefix. Scripts use the same interfaces. The chaos poll is an HTTP client and the lineage backfill calls the cancel writer.

```bash
python3 - <<'PY'
from collections import defaultdict
from subprocess import check_output
rev = 'f28001482b224ce2b05481dabfe6a8d5c5ccadfe'
words = """
_dispatch_claim _dispatch_task dispatch_task _claim_spawned_child _dispatcher_loop
dequeue dequeue_discuss_for_agent claim_through_gate _record_claim_on gate_claim
record_dispatch bind_dispatch_target start_execution record_attribution set_push_at
set_claimed_branch record_prepared_review_base record_pool_grant_use _pool_gate_dispatch
get_next_task get_next_discuss_task _run_script_test_task execute_test_task
_claimable _claimable_cloud_reviews cloud_review_skip_ids dispatch_chatgpt_review freeze_review_request bind_review_request _repost_request
dispatch_cloud_for_role _route_capped_implement launch_shadow_review reserve_cloud_shadow_launch
reconcile_chatgpt_review reconcile_cloud_dispatch reconcile_shadow_reviews
_replacement_refusal replaces_task_id admission_head_sha record_lineage_extra_round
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
_acceptance_binder bind_reply _adoptable_sibling_reply auto_enqueue_review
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
cea/adapters.py auto_enqueue_review 62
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
chatgpt_review.py _acceptance_binder 1284,1389,1410
chatgpt_review.py _adoptable_sibling_reply 1193,1349,1497
chatgpt_review.py _claimable 411,715
chatgpt_review.py _repost_request 1205,1564
chatgpt_review.py bind_reply 1416,1421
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
claude_cloud.py auto_enqueue_review 11,722,1568,1935,1951,1959,2008,2009,2012,2016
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
github.py auto_enqueue_review 596
github.py retry_of 1047
instructions.py /tasks/next 195,227
instructions.py enqueue 185,708
instructions.py get_next_task 86,192,227,916
lineage_human_gate.py _bind_work_intent_on 1998
lineage_human_gate.py _replacement_refusal 667,2560
lineage_human_gate.py admission_head_sha 679
lineage_human_gate.py enqueue 189,1235
lineage_human_gate.py record_lineage_extra_round 2198,2712,2715
lineage_human_gate.py replaces_task_id 2202,2457,2458,2459,2460,2520,2522,2522,2531,2534,2539,2699,2702
lineage_human_gate.py retry_of 165
lineage_human_gate.py supersede 922,1556
loop.py enqueue 22,126,319,359,392
mcp_server.py auto_enqueue_review 42,486,515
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
pipeline.py auto_enqueue_review 5,2038,2753,2799,2823,2842,2850,2861,2928,2949,2955,2967,3128,3138,3151,3156,3379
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
queue.py /tasks/next 6498
queue.py INSERT INTO tasks 3744
queue.py UPDATE tasks 1835,1850,1872,1944,1983,4049,4108,4331,4347,4420,4927,4974,5372,5578,5834,5841,5975,6001,6061,6112,6218,6239,6270,6299,6371,6405,6954,7794,8287,8315,8484,8492,8503,8555,8687,8767,8818,8888,8892,8946,8980,9070,9102,9168,9281,9391,9490,9690,10437,10453,10474,10499,10759,11601,11605,11631,11675
queue.py _adopt_blocked_review_lineage_in_txn 3702,4326,4358
queue.py _auto_retry_failed_task 359,4553
queue.py _backfill_legacy_task_metadata 1673,1950
queue.py _bind_work_intent_on 3766,4448,4930,4976
queue.py _finish_owner_readmission 3950,4007,4121
queue.py _park_pool_hold_on 9096,9100,9145
queue.py _readmit_provider_capacity 8853
queue.py _record_claim_on 5582,8272
queue.py _reroute_parked_binding 5810,5852
queue.py _task_state.transition 3963,5896,9464,9501
queue.py _try_push_next 6498
queue.py admission_head_sha 3522,3523,3677
queue.py authorize_task 3273,4070,5194
queue.py bind_dispatch_target 8539
queue.py bind_independent_reviews 5910
queue.py bind_review_request 6221
queue.py bind_work_intent 4879
queue.py bump_activity 10428
queue.py cancel 153,154,160,162,162,5893,6855,9306,9316,9386,9396,9400,9464,9478,9496,9515,9569,9578,9583,9587,9589,9609,9614
queue.py cancel_with_binding 9310,9379
queue.py claim_through_gate 5491,5494,6656,9937
queue.py defer_prep_retry 5595,8778,8797
queue.py defer_provider_capacity 8833,8871
queue.py defer_push_delivery 5595,6438,8723,8754
queue.py dequeue 2177,5492,5540,6414,6421,6471,6480,8274,8784,8840,9924,9931
queue.py dequeue_discuss_for_agent 5492,5502,9892
queue.py enqueue 168,342,1111,1475,1529,1626,2177,2635,2847,2851,2945,2978,3096,3183,3448,3498,3592,3643,3776,3822,3861,4077,4215,4753,4821,5071,5125,5558,5618,5808,5993,6056,8002,11145,11487
queue.py enqueue_with_receipt 2840,3246,3292,3491,4086,5209,5258,5499
queue.py expire_stale 9566,9614,9621,9628,9664
queue.py freeze_review_request 6079,6170
queue.py gate_claim 5483
queue.py local_inputs 1517,1519
queue.py outbox_claim 7682
queue.py park_codex_quota 8963
queue.py park_pool_hold 9107,9129
queue.py readmit_parked_owner_conflicts 3971
queue.py reconcile_cloud_dispatch 9850
queue.py record_attribution 7019,10563
queue.py record_dispatch 6695,8281,8379,9743,9758,10551
queue.py record_heartbeat 8673
queue.py record_lineage_extra_round 3647,3670
queue.py record_pool_grant_use 9213
queue.py record_prepared_review_base 4299
queue.py replaces_task_id 3265,3606
queue.py requeue 384,465,508,795,3098,4221,5594,5602,5602,5605,5634,8730,8917,8935,9113,9249,9662,9694,9695
queue.py requeue_dispatcher_claim 5594,9244,9276
queue.py requeue_through_gate 5592,5598,8753,8759,8796,8809,8870,8878,8921,8935,9060,9128,9275,9682
queue.py reroute_stale_provider_bindings 3872,5790,6648,9148
queue.py reserve_cloud_shadow_launch 6265
queue.py reset_stale_to_pending 5596,9657,9683
queue.py resume_codex_quota 9045,9061
queue.py resume_pool_hold 9156
queue.py retry_of 356,961,1970,1971,3845,4059,4554,5136,5137,5138,7196,7225,7225,7225,10584,10635,10650,10650,10668
queue.py set_claimed_branch 10444
queue.py set_push_at 10461
queue.py start_execution 8579
queue.py supersede 405,423,3880,3882,10551,11011
role_mapping.py enqueue 260
script_tester.py execute_test_task 1295
scripts/chaos/qouta_failure_containment.py /tasks/next 139
scripts/lineage/backfill_1216.py cancel_with_binding 19
scripts/measure_row15_shadow.py enqueue 161
scripts/runtime_swap.py _requeue_orphans 228
server.py /tasks/next 9301,9334,9370,9378,9403
server.py _auto_retry_failed_task 5945,8193,8234,8264,8270,8278,8323,8341,8346,8391,8412,8420,10009
server.py _claim_spawned_child 3530,6945,7033,7862
server.py _dispatch_task 1810,5472,5539,5596,7808,7847
server.py _dispatcher_loop 3825,5466,5613,7379
server.py _drain_script_tests 5302,5319
server.py _pool_gate_dispatch 4226,7715,8007
server.py _prepare_worktree_for_task 998,1004,1270,1321,1335,1358,1519,1541,1693,1710,1766,1835,1841,1851,1888,1900,1905,5962
server.py _readmit_provider_capacity 7177,8187
server.py _requeue_orphans 3696,3824
server.py _restore_task_wip 1466,5996
server.py _resume_tier3_gate 77,10585
server.py _run_script_test_task 5188,5312,5580
server.py _try_push_discuss 4748,4754,9968
server.py _try_push_next 1809,1969,4744,4754,4817,7525,7851,7902,7906,7922,8010,8180,8408,8729,9885,10205,10207,10594,10597
server.py _write_dispatch_prompt_file 2079,6925
server.py admission_head_sha 9009,9013
server.py auto_enqueue_review 65
server.py bind_dispatch_target 6222,6954,6960
server.py bind_independent_reviews 5143,7843
server.py bind_work_intent 9171,9177
server.py cancel 549,1929,2172,2176,3470,3483,3491,3497,3502,3521,3536,3538,3548,3609,3616,3658,3670,3839,6942,6942,7284,7827,7829,7857,8230,9691,10388,10419,10419,10422,10485,10487,10488,10506,10525
server.py cancel_with_binding 551,556
server.py cloud_review_skip_ids 7643
server.py defer_prep_retry 5364
server.py defer_provider_capacity 7173
server.py dequeue 5307,7577,7588,7619,7644,7662,9329,9334
server.py dequeue_discuss_for_agent 7770
server.py dispatch_chatgpt_review 7581
server.py dispatch_cloud_for_role 5169,7599,7608,7621
server.py dispatch_task 7747,7750,7847
server.py enqueue 390,419,1967,3880,3905,3908,3921,5946,7594,7901,8142,8160,8177,8226,8388,8961,9010,9249,9253,10011,10020,10181,10183,10332
server.py execute_test_task 5265
server.py expire_stale 1918,1921,10492,10497,10522,10525,10535
server.py get_next_task 9302,9309,9316
server.py launch_shadow_review 7723
server.py outbox_claim 10213,10239
server.py park_codex_quota 7202
server.py park_pool_hold 4125,4370
server.py readmit_parked_owner_conflicts 4814,7526
server.py reconcile_shadow_reviews 4806,7533
server.py record_attribution 5236,6107
server.py record_dispatch 1928,3062,3496,4821,5202,6233,6244,9355,9368,9370
server.py record_heartbeat 5260,7039,10611
server.py record_pool_grant_use 4243
server.py record_prepared_review_base 4525
server.py recover_orphan_task 10443,10473
server.py requeue 1341,1736,1738,1759,1981,3718,3744,4251,4417,5218,5220,5246,5248,5367,5377,5522,5526,5612,5659,6881,7166,7194,7216,7226,7560,7702,7710,7789,7796,9375,9378,10468,10471
server.py requeue_dispatcher_claim 4843,5513,10464
server.py reroute_stale_provider_bindings 4304,5106
server.py resume_codex_quota 4070,4076
server.py resume_pool_hold 4310,4334,4340,4385
server.py resume_tier3_gate 77
server.py retry_of 1472,5945,5949,6125,6507,6507,8211,8371
server.py start_execution 5227,9528
server.py supersede 9194,9199
setup.py get_next_task 438
task_context.py admission_head_sha 16,18
task_context.py local_inputs 155
task_context.py replaces_task_id 17,19
task_context.py retry_of 208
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
