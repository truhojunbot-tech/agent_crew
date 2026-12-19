# #1299 · Who owns parked work?

**Proposal for design review.** A worker receives exactly its own saved HEAD, index, tracked contents and untracked files, or its work stays recoverably held. Treat a checkout as the only copy until a verified Git snapshot has a durable owner. Otherwise even a successful restore can hand A the contents of B, or a clean checkout can replace A's only copy.

[Issue and second incident](https://github.com/truhojunbot-tech/agent_crew/issues/1299#issuecomment-7843709988) · [Alfred's decision](https://github.com/truhojunbot-tech/agent_crew/issues/1299#issuecomment-7859066644) · [last review](https://github.com/truhojunbot-tech/agent_crew/pull/1302#issuecomment-7858996500). This is a proposed contract for a later implementation. PR #1302 stays unmerged.

## Where ownership changes today

Source anchors below are under `src/agent_crew/`. The two columns have different line numbers. The observations come from reading the code and review evidence.

| Boundary | main `8690563f` | #1302 `ed701d28` |
| --- | --- | --- |
| Capture and apply | server.py:1382–1509 reads shared stash tip, follows `retry_of` and marks restored. server.py:5959–6007 prepares base first | server.py:1327–1547 pins by token, checks parent, infers prior checkout from save path and attribution |
| Claim, prep and launch | queue.py:5458–5614,10527–10619 and server.py:4463–4539,5510–5538,6107–6127,6233–6248,6804–6878,6930–6955 separate claim, base, attribution, reservation, late gates and PID | queue.py:5546–5551,5617–5625,10525–10529 and server.py:5963–6027,6130–6139,6830–6863 clear some markers and change current slot |
| Quota, pool, retry and stale recovery | server.py:4043–4079,4417,7171–7227,8211,8371 and queue.py:8881–9045,9064–9146,9208–9259,9621–9658 | queue.py:8829–8950 and server.py:4131–4155,7225–7235 add pending saves and probe filtering |
| Startup and exit | server.py:3696–3745,3824,7302–7376 uses role on restart and saves incomplete work in finally | server.py:3731–3823,7337–7398 and queue.py:8768–8827,11486–11501 reserve only some orphans and condition retirement on the token |
| Holds, results and intent | queue.py:4569–4715,5966,6026,6916–6958,10258–10303,11565,11579–11646 include whole `error_info` replacements. Cancellation commits before signalling at queue.py:9387–9467 and server.py:536–581 | queue.py:4677–4690,8733–8766,10183–10189,11515–11558 still has distinct hold and failure writers |
| Slot reuse | server.py:793,925–1001,1664–1706,7379–7810 and cli.py:2458–2489 | server.py:5557–5560,7581–7603,7720–7749,7829–7839 checks held paths |

## Durable state and invariants

The normal path is `pending → claimed → preparing → attributed → saving → published/cleanup → parked or pending`. Launch is an attribute of the current claim. Only current attribution or its explicit archive obligation can initiate capture. A hold freezes the exact phase and its recovery evidence.

Use a queue-owned record in **tasks.db** per task, immutable snapshot rows and unique slot reservations. Join them in the existing task transaction. `error_info` may mirror recovery details for operators. Replacing it cannot delete ownership. Route status changes through the existing writers and update the transition inventory (main task_state.py:118–175,210–242).

| State | Durable in tasks.db | Durable in Git |
| --- | --- | --- |
| Current owner | Project, repo, task ID, fresh claim generation per acquisition, dispatch attempt when assigned, launch evidence. Current attribution carries that generation | No ownership inferred from a branch name, PID, role, timestamp or session |
| Last verified input `s` | Exact producer task and generation, save token, private ref, HEAD `h`, optional stash OID `w`, content manifest and capture slot. Empty input is explicit. A retry stores the source tuple and authorized consumer separately | Create-only `refs/agent-crew/wip/<task-key>-<token>` points to `w` with `w^1=h`, or directly to `h` for head-only. Shared stash list is for recovery |
| Current location | Canonical repo/common-dir identity, linked worktree ID, real path, slot epoch, claimant and phase. Exactly one reservation per slot. Epoch changes on reuse | Actual HEAD, index, files and linked-worktree registration |
| Branch attachment | Separate record for repo, Crew branch, attaching task/generation, slot ID/epoch and last verified attached tip. Retain across detached saves | Symbolic HEAD in that slot, local ref OID and Git's checked-out path must agree |
| Pending operation | Phase, destination after cleanup, pending token, expected manifest, old input, attribution generation, hold reason and fence. Persist quota/probe identity and terminal disposition separately | Pending private ref when installed. The source tree remains intact until publication |

**I1 · Exact identity.** A save has a fresh unpredictable token even on first capture, even at the original base. Compare owner, generation, slot epoch, phase, old input and token in each SQLite write under `BEGIN IMMEDIATE`. Zero matches means the stale caller stops, including its finally block. Never adopt a stash by list position, matching HEAD alone or a task name prefix. Retain previous pins and source bindings through replacement. No pin deletion in this design.

**I2 · One publisher.** Publication installs the complete verified tuple, clears pending, retires current worktree attribution and transfers the slot to cleanup **in one commit**. A published slot cannot be captured again. A later capture needs a new attributed claim. Historical attribution and task outcome remain available for accounting.

**I3 · Exclusive slot.** Acquire the same per-worktree lock for admission and mutation, then recheck the durable reservation and Git identity. Lock multiple slots in canonical order. A durable fence survives process death, lease expiry, status changes and lost in-memory sets. Check primary, numbered, override, fallback, discussion, test, slot creation, sync, pre-checkout stash, protocol rewrites and both runner exits. Fail closed if ownership cannot be read. No fallback to a role path. A live writer retains its slot until proven stopped.

**I4 · Attachment is independent.** Only an observed attach, verified tip update there, detach or slot reassignment changes attachment proof. Invalidate the old epoch before reuse. If A still holds the Crew branch, B can restore detached when A is the verified idle, clean prior checkout of this owner, including an explicitly bound source. Check A's recorded tip against A's actual tip, **never against B's new HEAD**. Reject active, fenced, foreign, dirty or unverifiable occupants. Leave A and its ref untouched. A detached B cannot overwrite A's record by saving or recording attribution.

**I5 · Recovery is nonterminal.** A save or restore failure fences the affected slot and holds the task in `needs_human` with owner, token, slot, pin, HEAD, stash if present, failing step and notice. Keep the last good input and pending evidence. No provider result, final flag, lineage end, attempt charge for an unlaunched claim or terminal work intent, even on a sibling result. Keep `BOUND` and return no result for WIP holds. A prior authorized cancellation or accepted provider outcome keeps its disposition independently of a cleanup hold. WIP errors can never create that outcome.

## Transitions

| ID | Move and local invariant |
| --- | --- |
| C · reclaim | Claim through admission only after any prior fence has cleared, issue a fresh generation and invalidate stale current attribution together. No checkout owned yet. A restart here requeues the same input without inspecting the previous slot. |
| R · retry_of | At authorized retry creation bind the immutable eligible source input to the child. Validate project, repo, lineage and branch/target. A retry's own later save supersedes its input. Never chase the source's latest row on each reclaim. |
| D · prepare and restore | Reserve a verified clean destination (or absent numbered slot) before mutation. Refuse unknown leftovers. Verify ref, token, owner, objects, manifest and first parent. Restore at `h` then `git stash apply --index <w>` once for this claim if dirty. Verify exact contents before committing prepared base and current attribution together. |
| L · launch or defer | Check launch gates again. Reservation and a prepared marker cannot consume input. Cooldown, pool, failed spawn and other unlaunched releases keep the input replayable. A verified unchanged prepared copy can be cleaned under its fence. Changed attributed contents require capture. |
| P · quota park | Commit quota marker and save reservation together before any asynchronous Git work. Neither probe selection nor direct resume may pass until publication and cleanup finish. |
| O · orphan publish | First capture, resumed capture and attributed prelaunch retry use identical reservation and publication. Exclusive current attribution is required even with no previous snapshot. |
| B · second park | Apply P again from detached B with a new token, preserving attachment A. Publish B's current HEAD even when unchanged or when a new clean commit replaces dirty work. |
| S · startup | Scan operation phases including blocked and terminal rows before opening admission. Reconcile only dead dispatcher claims. Resume the recorded step, never rediscover ownership by looking for a stash. |
| Q · release and probe | Commit queue status, receipt gate, probe marker, release of fence and claim invalidation together. Quota waits for readiness, pool for release. A held or deferred probe vacates the probe position. Only a completed, actually launched probe of this cohort releases peers. Clear a failed probe in the same DB transaction as its hold or deferral. |
| X · cancel | Preserve cancel CAS, revocation, nonce spend and end event before signal. In that transaction freeze reuse and disable automatic resume. Keep any pending save and old pin. Quiesce an attributed writer and archive its work. Never resurrect a cancelled row. |
| F · force_fail | Reject watchdog failure for an unlaunched WIP claim, pending save or recovery hold. A genuine launched timeout must preserve work before `force_fail` commits. `force_fail_pending` cannot consume a saved input. No failure dictionary owns the pin. |
| E · result and #482 cleanup | Only accepted completion authorizes discarding provider edits without capture. Freeze the slot in the result transaction and wait for writer exit. For accepted non-success retain a save obligation before a retry can read the source. No reset on a missing row or unverified disposition. |

### Operational rules

* **D.** Keep the original `worktree_base_sha` for artifact checks. Skip ordinary base checkout on resume. Use detached checkout with ignored-file protection and explicit `HEAD:<branch>` push for caller refs, unrelated local commits and cross-slot restores (#280, #300). A verified same-slot attachment already at `h` can stay attached. Never force-move an occupied ref. Resolve fresh bases via the configured/default branch. Review and test must first match the immutable review pin. Refuse missing objects, conflicting checkout, partial apply or a pin mismatch. An advanced remote does not change `h`.
* **R.** An authorized retry whose source is still saving waits behind the source barrier. Reevaluate it on publication and cleanup, with no child claim before release. Only a proven fresh task or proven absence of eligible WIP permits base prep. Bind a retry once, enforce a single authorized recipient and retain the producer's pin unchanged. Record consumption on the consumer, never on the source. A launched, consumed input is ineligible for another replay unless newly saved. An ambiguous legacy `wip_restored`, missing expected source, unverified legacy stash or `wip_stash_error` goes to hold. Import legacy evidence only after explicit verification. Never infer clean from a missing field.
* **P/O/B.** With the writer stopped, record HEAD and a manifest of index entries, tracked disk state, and nonignored untracked paths, modes and bytes, excluding only Crew protocol files (main server.py:1382–1385). Include deletions. Build a stash-compatible commit **without cleaning the real slot** using temporary indexes and Git objects (index parent, worktree tree, untracked parent, token-labelled stash). Verify the manifest, pin by create-only ref, then register the exact OID with `git stash store` for #482. On replay reuse the matching pin and check for exactly that token/OID before storing. Conflicting or duplicate entries hold. Clean saves pin HEAD directly. Refuse unsupported or unverifiable content before cleanup.
* **S.** Fences apply while the queue is locked. Retry transient SQLite locks with bounds, reread after an uncertain commit and resume by phase. If still unwritable, leave the last committed fence in force and exclude the slot from admission. A transient base/attribution lock takes the unlaunched release path, never a Git conflict. On a persistent Git or identity fault record the hold when writable. An operator resolves a hold by verifying the same evidence under lock and returning to the recorded safe step. A published hold can only resume cleanup. No blind clearing of a fence.
* **Q.** All ordinary, stale, capacity and dispatcher requeues, STOP/CEA checks and pool paths share the fence. A refused pending transition at cleanup or unprepared release leaves a durable wait with input intact. A refused resume leaves its existing wait unchanged. Do not let a previous PID, stale dispatch timestamp, failed restore, pending save or repark count as probe success. Skip unresolved rows and try the next eligible probe. Preserve #1050 receipt handling and existing quota timing.

## Red-team table · transition × interruption

Read each cell as **the end state after a process crash and one complete startup reconciliation**, before the next scheduler tick. Inspect the intermediate durable phase too. Stop the old writer, keep admission gates open, freeze external inputs and inject no second fault in the normal rows. A second restart must be a no-op. The fault rows below change one stated precondition. A SQLite write means the commit of the whole listed transaction. A kill between its statements is always the before cell. A lost acknowledgement is the after cell.

* `N(s)` is pending, no claim, no fence, exact old input (possibly explicitly empty). `N(n)` is pending with the one new snapshot of the attributed tree. Before reservation, recovery allocates its token. After reservation, `n` always uses that reserved token.
* `K` is quota-blocked and `W` is waiting_pool, both saved and unfenced. `G` is a durable release wait at a closed admission gate, no live attribution or slot reservation, no usable claim. Only explicit gate readmission releases G. `H` is the fenced recovery hold of I5. Before slot acquisition H reserves no foreign slot.
* `X` is cancelled, `F` failed, `E` completed. `J` is the exact accepted non-success status in the fixture. These states retain their specified archive, retire attribution and release the fence on clean exit. The form `X+H` means cancelled with an unresolved **fenced** archive. Nothing in startup requeues a terminal task.
* `d(v)` is a parameter fixed **before** each test by the route table. Every use expands to exactly one named state. `v` is either old input `s` or replacement `n`. No recovery step chooses between them.

| Route | Durable operation that fixes destination | d(v) |
| --- | --- | --- |
| O first, O resumed, O retry, ordinary interrupted launch, stale recovery, capacity or transient requeue | save reservation for requeue | N(v) |
| P first, P resumed, B second | quota save reservation | K(v) |
| L cooldown or unspawned retry | defer for requeue | N(v) |
| L pool | defer for pool | W(v) |
| X active | cancel with archive obligation | X(v) |
| F launched watchdog | save reservation with validated failure request | F(v) |
| E non-success | accepted outcome with archive obligation | J(v) |
| E success | accepted completion with cleanup obligation | E(s) |

### Claim, restore, launch and release

Startup interprets a claim without a destination as unprepared. Check the bound snapshot and slot evidence again on recovery. A reserved destination before attribution is disposable only because it was clean on entry, exclusively fenced and never exposed to a worker. Roll back only that preparation's writes, verify cleanliness and reconcile any actual attachment under the lock. Return an existing slot to the original checkout without moving shared refs. Remove only a newly created disposable slot of the same epoch. If rollback cannot be proved safe, hold. An attributed checkout instead goes through O, including between attribution and launch. Record a spawn-in-progress phase before process creation. Uncertain child liveness forbids touching Git.

| Write ID | Transition and durable boundary | Crash before | Crash after |
| --- | --- | --- | --- |
| R1 | R · insert eligible child and bind verified source s in DB | source unchanged, no child | N(s) on child, source unchanged |
| C1 | C · claim generation and stale attribution invalidation in DB | N(s) | N(s) |
| D1 | D · reserve slot/epoch, record original checkout and input, invalidate displaced attachment in DB | N(s) | N(s) |
| D2 | D · Git slot creation for a new numbered destination | N(s) | N(s) |
| D3 | D · Git checkout including HEAD, branch attachment and index | N(s) | N(s) |
| D4 | D · Git apply including index, tracked and untracked files, dirty input only | N(s) | N(s) |
| D5 | D · DB prepared base, verified input, attachment proof and current attribution | N(s) | N(n) |
| L1 | L · DB dispatch reservation, nonce and any subsequent pre-spawn context writes, each separately | N(n) | N(n) |
| L2 | L · DB spawn-in-progress | N(n) | N(n) |
| L3 | L · child creation, child proven stopped on restart | N(n) | N(n) |
| L4 | L · DB PID/launch binding, consume for this claim only | N(n) | N(n) |
| L5 | L · DB retire attribution into cleanup for a verified unchanged deferral | N(n) | d(s) |
| L6 | L · DB reserve changed attributed work on deferral | N(n) | d(n) |
| L7 | L · DB pool park before slot reservation | N(s) | W(s) |
| Q1 | Q · DB resume ready quota row through gate, including probe election | K(s) | N(s) |
| Q2 | Q · DB resume released pool row | W(s) | N(s) |
| Q3 | Q · DB requeue unprepared claim, release any rolled-back reservation and reconcile attachment | N(s) | N(s) |
| Q4 | Q · DB release recorded gate wait after authorization | G(s) | N(s) |
| S1 | S · Git rollback of disposable preparation, each checkout, index, file and registration write | N(s) | N(s) |
| S2 | S · Git rollback of cancelled disposable preparation, each write | X(s) | X(s) |
| S3 | S · DB release and reconcile attachment after S2 | X(s) | X(s) |

L3 after includes every edit made before the child stopped. Do not infer an unlaunched attempt from a missing PID. Deferral before attribution uses Q3 after rolling back any reserved preparation. For a completed probe run Q1 separately for each eligible peer. A crash preserves exactly the committed prefix and leaves all remaining peers in K until the next tick.

### Capture, publication, termination and cleanup

| Write ID | Transition and durable boundary | Crash before | Crash after |
| --- | --- | --- | --- |
| P1 | P/B · DB quota reservation including marker, token, manifest and fence | N(n) | K(n) |
| O1 | O · DB orphan reservation including token, manifest and fence, all three O routes | N(n) | N(n) |
| O2 | O · DB save reservation before ordinary post-launch requeue | N(n) | N(n) |
| X1 | X · DB cancel attributed writer and retain exclusive archive obligation | N(n) | X(n) |
| X2 | X · DB cancel idle, unprepared or disposable preparation, old input s | N(s) | X(s) |
| X3 | X · DB cancel quota wait | K(s) | X(s) |
| X4 | X · DB cancel pool wait | W(s) | X(s) |
| X5 | X · DB cancel recovery hold without clearing its evidence | H | X+H |
| X6 | X · DB cancel during nonterminal save or cleanup, preserve phase and token, replace destination only | d(v) | X(v) |
| X7 | X · DB cancel a gate wait | G(s) | X(s) |
| F1 | F · DB reserve validated launched watchdog save, before terminal failure | N(n) | F(n) |
| F2 | F · DB force_fail_pending on ordinary unsaved row | N(empty) | F(empty) |
| E1 | E · DB accept completed result, retire current attribution into cleanup | N(n) | E(s) |
| E2 | E · DB accept non-success, carry archive obligation and source barrier | N(n) | J(n) |
| A1 | X/E2 · DB reserve capture after writer exit with the committed obligation | d(n) | d(n) |
| A2 | Dirty saves · Git temporary index, blob, tree and commit writes, each individually | d(n) | d(n) |
| A3 | All saves · Git create private ref for stash or head-only commit | d(n) | d(n) |
| A4 | Dirty saves · Git register exact stash in common stash reflog | d(n) | d(n) |
| A5 | All saves · DB publish tuple, retire attribution, transfer fence to cleanup | d(n) | d(n) |
| Z1 | All cleanups · Git restore index and tracked files at current HEAD | d(v) | d(v) |
| Z2 | All cleanups · Git remove covered untracked files | d(v) | d(v) |
| Z3 | All cleanups · rewrite each Crew protocol file | d(v) | d(v) |
| Z4 | All cleanups · after clean check, DB retire fence, record idle attachment and commit destination including requeue or force_fail | d(v) | d(v) |

**How to replay identical-looking cells.** Before P1 the quota decision was never durable, so startup owns an ordinary orphan. Before A3 discard incomplete temporary indexes and rebuild only from the frozen tree matching the reserved manifest. After A3 verify and reuse that ref. Before A5 the source is intact, including after A4. After A5 perform Z only, even if the row still says `in_progress`. Before Z4 repeat idempotent cleanup under the same fence. A dirty remainder must be a subset of the authorized cleanup manifest. L5 uses the prepared manifest. For E1 use the stopped worker's exclusive slot. Do not reset another checkout, move a branch or delete ignored files. After Z4 never touch the released slot. For L5 and E1 run Z with `s`, skipping A entirely. All other Z routes use `n`. X6 inherits the interrupted route's input choice, including `s` for L5. For X1 and E2 retain the exact generation in an exclusive archive obligation when closing accounting attribution. A5 retires this sole remaining capture authority. On X6 a stale cleanup cannot overwrite cancellation. Use the committed destination on replay.

**Startup S has no separate save or requeue writer.** Its read-only scan maps unprepared → Q3, disposable → rollback then Q3, attributed → O1, archive owed → A1, reserved → A2–A5, published or deferred cleanup → Z, released/held → no mutation. Killing S before or after each replayed write uses that same row again. Use S1 for rollback. A cancelled disposable preparation follows S2 then S3 instead of Q3. Lost locks, torn registration, ambiguous Git state or unexpected residual files follow the fault table. Never clean an unidentified tree.

### Fault and race cells

| ID | Fixed condition and write under test | Crash before | Crash after |
| --- | --- | --- | --- |
| H1 | Bad pin, parent, checkout or identity still detectable on startup of a bound claim. DB hold | H | H |
| H2 | Persistent capture, stash lock, private ref, manifest or cleanup fault. DB hold for a nonterminal route | H | H |
| H3 | Same fault on an already committed X, E or J. DB archive hold, terminal value t fixed by fixture | t+H | t+H |
| H4 | Unresolved writer after spawn or lease loss. DB quarantine, nonterminal task | H | H |
| H5 | STOP or denied requeue at Q3 or Z4. DB release wait instead of pending on a requeue route | G(v) | G(v) |
| H6 | Another writer locks DB immediately on the indicated side of each ordinary DB write b through inspection | original durable phase of b, admission frozen | committed phase of b, admission frozen |
| H7 | Nonterminal DB hold after publication retries exhausted, DB writable again, Git and ownership valid | d(n) | H |
| H8 | Operator repairs a held capture. DB restore same pending phase and token | H | d(n) |
| H9 | Operator retries a repaired restore. DB release after verified rollback | H | N(s) |
| H10 | DB insert held retry when required source evidence is invalid | source unchanged, no child | H on child, source unchanged |
| H11 | DB hold after one-time apply failure, disposable slot and valid input | N(s) | H |
| H12 | Operator repairs held cleanup. DB restore cleanup phase only, same destination and pin | H | d(v) |
| H13 | Operator repairs archive of committed disposition t. DB resume frozen step with its original input choice | t+H | t(v) |

H1 takes precedence over rollback if ownership or snapshot verification fails. H11 covers a collision or failed apply whose output can still be safely rolled back. H6 observes the database before recovery can write. It resumes at the corresponding before/after cell once SQLite recovers. A lock at D5 never charges an attempt. A stale CAS, duplicate callback, stray result, watchdog against a protected row or direct resume of a hold performs **zero** ownership writes. The winning row determines recovery. For a live foreign occupant only the requesting task is held. For a live legitimate claim startup skips it and keeps its exclusive fence. On a repaired archive use `n` for capture and `s` for discard-only cleanup. If the hold preceded a save reservation, restart from its verified attribution with O1. Repair never grants launch authority.

## Test matrix for Implement

Generate `test_<family>[route,variant,write,side,startup_pass]` for **every** listed write, with side in {before, after} and every applicable route. Also interrupt every write repeated by startup. Fail generation if a reachable pair lacks a single expected state. Skip A2 and A4 for a clean save. Use real temporary linked Git worktrees, bare origin and file-backed tasks.db. Stop at the boundary in a separate process, reopen through the real startup loop twice, inspect the row, then exercise actual dispatch gates. At every DB boundary also abort between statements and lose the commit reply. For Git inject between component writes as well as around each command. An interrupted command with verifiable state uses the last durable boundary. Unverifiable partial state uses H2 on a nonterminal route and H3 on a committed disposition.

Build `s` and `n` from distinct expected manifests before injection. Include HEAD, index modes and blob IDs, unstaged modifications to the same paths, deletions, untracked `only-A` and foreign `only-B`. Assert the exact cell, token continuity, ref contents, attribution, attachment, fence, status, receipt, intent, attempt and result events. Try a competing dispatch while fenced. For every releasable case verify the next worker sees the entire expected manifest and no foreign file. Check old pins and the other slot after both restarts.

| Test family | Setup and variants | Interruptions | Additional assertions |
| --- | --- | --- | --- |
| `park` | First quota, resumed quota, capacity, transient, stale. Pushed/unpushed merges, advanced remote, dirty, untracked-only, clean ahead, clean at base | P1 or O2, A2–A5, Z1–Z4, Q1 | No early admission at the park barrier. Head-only skips A4, survives GC |
| `orphan` | Attributed first without s, resumed with s, retry with source s. Primary and numbered slots | O1, A2–A5, Z1–Z4 | One publication. After A5 no second capture even just before requeue. Stash third parent contains only-A for dirty fixtures |
| `retry` | Failed producer, authorized child, source still saving, consumed input, duplicate child, wrong repo | R1, C1, D1–D5, O1, H1–H2 | Source unchanged. No bare marker or implicit fallback. Locked stash after attribution leaves child BOUND and source pin intact |
| `reclaim` | Prior slot reused by clean-ahead or dirty B, no current attribution, then same and different destination | C1, Q3, D1–D5, S1 | No previous-slot Git calls. No base drift or double apply. Verify #280/#300 and review/test pin mismatch |
| `launch` | Real cooldown, pool, spawn refusal and observed exit, same/different slot, changed and unchanged attributed tree | L1–L7, Q2–Q3, applicable A and Z | Match s on unchanged deferral, n on changed. No phantom launch. Reject live-writer takeover |
| `second_park` | Leave agent/impl attached at idle A. Restore detached B, park B, reclaim B then C. Repeat with and without intervening commit | D1–D5, P1, A2–A5, Z1–Z4, Q1 | A's tip, symbolic HEAD, index and files unchanged. Active, held, dirty, reused-epoch and unrelated A refuse |
| `cancel` | Each X starting phase, including pending save before pin and published cleanup. Race stale finally | X1–X7, A1–A5, Z1–Z4, S2–S3 | Revocation precedes signal. One archive, no cancelled requeue or premature reuse |
| `watchdog` | Genuine launched timeout, ordinary pending, unlaunched retry, held and saving controls | F1–F2, A2–A5, Z1–Z4, rejected calls | Only authorized failure commits. A save failure blocks F1 completion |
| `exit_482` | Completed vs failed POST before exit, duplicate and late POST | E1–E2, A1–A5 on failure, Z1–Z4 | Completed cleanup makes no stash. Retry cannot read through unfinished archive |
| `fault` | Each fault fixture above, transient then exhausted DB locks, operator repair, STOP, sibling result | H1–H13, Q4, every locked DB boundary | I5, including no terminal result on held probe. Next ready probe runs and only its completed PID releases cohort |
| `linked` | Interleave B's ordinary, sync and pre-checkout stashes with A at equal and unequal parents. Inject duplicate token, wrong private ref and stale publisher | A2–A5 and competing writes on both sides | A never adopts B. Ambiguity holds. Wrong token cannot publish or clean |

### Named regressions and review coverage

The coordinator summaries c7846917663, c7849560179 and c7859053782 repeat the respective ChatGPT reviews below. Evidence requests about producer attribution are separate from checkout ownership.

| Evidence and named case | Transition / invariant | Test family |
| --- | --- | --- |
| [#1299](https://github.com/truhojunbot-tech/agent_crew/issues/1299) · 8114 unpushed merge `babd30728` + `71fada61`, untracked-only, and [pushed merge](https://github.com/truhojunbot-tech/agent_crew/issues/1299#issuecomment-7843709988) `a291c6ee6` + `7d5b5c62`, both prepared at `9c269bd6a` | P/D · I1, restore at first parent for both synthetic histories. Advance remote and require ordinary non-fast-forward rejection | park, reclaim |
| #1299 · missing HEAD, “Index was not unstashed”, failed probe stalls cohort, terminal lineage or intent | D/Q · I5 | fault |
| [c7844597375](https://github.com/truhojunbot-tech/agent_crew/pull/1302#issuecomment-7844597375) 1 · clean park/orphan drops pushed or unpushed local commit, owned or detached, missing clean object | P/O/D · I1 | park, orphan, fault |
| Same review 2 · SQLite lock at restored marker or prepared base loses WIP or parks permanently. Also check default base, unrelated local work and non-implementer mismatch | C/D/L · I3, I5 | reclaim, launch, fault |
| [c7846796748](https://github.com/truhojunbot-tech/agent_crew/pull/1302#issuecomment-7846796748) 1 · shared stash race | P/O · I1 | linked |
| Same review 2 · cooldown and pool retain consumption | L/C · I1, I3 | launch |
| Same review 3 · stale attribution captures clean or dirty B | C/S · I3 | reclaim |
| Same review 4 · ready probe races asynchronous save or failed annotation | P/Q · I2, I5 | park, fault |
| [c7849511234](https://github.com/truhojunbot-tech/agent_crew/pull/1302#issuecomment-7849511234) 1 · own idle attached branch refused after quota or deferral | D/L · I4 | launch, second_park |
| Same review 2 · resumed prelaunch orphan force-failed on stash lock | O/F · I2, I5 | orphan, watchdog, fault |
| [c7858996500](https://github.com/truhojunbot-tech/agent_crew/pull/1302#issuecomment-7858996500) 1 · first orphan loses only-A on restart | O/S · I2, specifically A5 through Z4 | orphan |
| Same review 2 · retry_of bypasses orphan protection | R/D/O · I1, I3, I5, specifically D5 through A4 | retry, orphan |
| Same review 3 · second park overwrites idle attachment | B/C/D · I4, specifically A5 and Z4 on B | second_park |

## Scope and decision

Preserve #839 restore, #482 cleanup, #653 probe sequencing and #1050 happy-path receipts. Separate issues include #1179 producer receipt provenance, #1297 reservation accounting, #1296 successor identity, #1280 retry policy, #716/#1248 memory, #999 suite scheduling and #1152 runtime swap. No live recovery, quota policy change, remote history repair, automatic pin collection or deployment. Crash tests target dispatcher/process loss with durable Git and SQLite storage, excluding media loss and arbitrary external edits.

ChatGPT reviews this design at its exact commit before implementation. The later implementation must generate the matrix, show zero new full-suite failures against main and obtain independent approval at its exact head. Close #1302 as superseded only after that implementation lands.
