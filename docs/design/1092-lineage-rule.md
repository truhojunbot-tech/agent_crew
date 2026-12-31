# The lineage rule (issue #1092)

This file is the only text of the rule. It replaces every earlier design comment on #1092 and every earlier version of this file.

The rule answers one question for every implement request: may this build get another round, and which one? It replaces `lineage_human_gate.py`, `next_admissible.py` and `design_decision_id.py`.

| Part | Content | Where |
|---|---|---|
| A | The rule: a pure function over supplied facts | `src/agent_crew/lineage.py`, at most 500 lines |
| B | The replay reader: turns stored rows into those facts and compares old and new answers | `scripts/replay_lineage_rule.py` |
| C | What surrounds the rule in the servers: stored facts, proof of the poster, shadow, switch | the pull request after A and B, at most 700 added production lines |

**How a review of this file works.** A finding names its part. A finding on part A blocks only if a recorded request of the replay shows it, or if it lets a request past an owner hold or past a cap (A5). Every other edge case goes into the list of known limits (A9) with the answer the rule gives. A refusal with a clear next action is acceptable there.

If part A does not fit in 500 lines, the work stops and Alfred is told which case costs the most. The limit is not raised.

---

# Part A: the rule

## A1. Words

- **Row:** a stored implement, review, test or design task. **Request:** the implement task that asks for admission.
- **Build:** all rows of one PR, plus the build that a row names in `supersedes` or as its root (A2).
- **Changed row:** an implement row whose digest before and after differ (A3). **Step:** the number a request is admitted at. **Round:** a changed row at step 1 or later that was not a free merge.
- **Takeover:** a request that names in `supersedes` what it replaces. It is step 3.
- **Adverse:** a review that requests changes, or a failed test.
- **Approval of a head:** the newest review of the head approves, and no later review or test of that head is adverse. This one definition is used everywhere.
- **Active row:** an admitted implement row that has not ended, queued or running.
- **Landing:** a verified merge into the base branch of this PR, or of an integration PR that names this PR and the head it carried.

The function reads only what it is given. A fact that is unknown is given as unknown, never as "no".

## A2. Which build a request belongs to

1. **PR.** A request with a PR number belongs to the build of that PR. A PR has one build.
2. **No PR, or a PR without a build.** Then it belongs to the build of `lineage_root_task_id` and of `prev_task_id`. An approved design review as `prev_task_id` is a parent and links nothing, unless a row of its own build carries a live hold.
3. **`supersedes`** (PR numbers or row ids) links to the build of each name.
4. **Two builds.** If these links lead to more than one build, or the two PR fields differ: `lineage_conflict`, always. A request whose PR has a build ignores its root: an inherited root is not a second link.
5. **`unknown_reference`:** a named row does not exist, or a named PR does not exist. A PR that exists but has no stored row is no build.
6. **Nothing else connects builds:** no shared commits, issue number, title, task text, quoted finding or age.
7. **Repository.** A row and a request use the repository of their PR. The same number in two repositories links nothing.
8. **No link:** a new build at step 0, after the question of A2.2.

A row belongs to its build from its admission on, also if it never started. It then counts for nothing, but a live hold on it counts like any other.

### A2.1 New work after an approval

A request whose `prev_task_id` is an approval (A1) of another PR starts a new build if it has no PR field, no root and no `supersedes`, no row of that PR's build carries a live hold, and it is proven that its branch starts outside that PR's own commits. Otherwise, also when the start is unknown, it belongs to that build. The answer is stored with the row and does not change later.

### A2.2 The question for a new build

This is the only place where the issue number is read for a link. It never links by itself.

- **When:** a hand-posted request that would start a new build, on an issue with a PR that has not landed and either has an adverse review or test, or a changed row at step 1 or later. The PR of the approval in A2.1 is left out.
- **Answer:** `round_needs:supersedes`, naming those PRs.
- **Way on:** name the PR in `supersedes`, if this request replaces it, or list it in `unrelated_prs`. Every listed PR is stored with the poster.

## A3. Which rows count

1. **Digest.** The diff of a head against its own merge base, without line numbers and text blob ids, but with whitespace, file modes and binary ids. A clean rebase keeps it.
2. **A changed row has spent its step,** also when it failed or was cancelled. An active row counts as changed until it ends, but it clears nothing yet (A4). An unchanged row has spent nothing.
3. **A row that never started** counts for nothing. This needs proof that no worker was given the row; without it the row is judged like every other.
4. **Commits come from the recorded fields and the branch only.** A word in a summary, finding or error text is never a commit.
5. **Old rows** (written before the rule) get their step by applying this rule to them in the order of their admission, at most 6.
6. **Unknown facts.** If a missing digest, end, head, family or Git answer (except the branch start of A2.1) could change the answer, the answer is `held`, naming the row and the fact.

## A4. What ends the count of a row

| Event | Rows that no longer count | For |
|---|---|---|
| A changed takeover has finished | every row of the build that was admitted before it | step, writers, automatic fixes, prohibited work |
| A PR landed | rows on that PR that finished before the landing, and what the changed takeovers among them had replaced | everything except holds and the one rebuild (A5.2) |
| A changed rebuild (A5.2) has finished | every row of the build that was admitted before it | everything except holds and used names, findings and designs |

- Nothing is cleared through a third PR. Rows on another PR of the build still count.
- A landing must be earlier than the request. A revert restores nothing and repeats nothing.
- If two different merged integration PRs name the same PR with the same head, neither is a landing of it.
- A hold ends only when its authority clears it.

## A5. The table of steps

The next step is the highest step that still counts, plus one, or 0. A takeover is always step 3. Free merges spend no step.

| Step | Who may post | What it must carry |
|---|---|---|
| 0 | anyone | nothing |
| 1, 2 | anyone; an automatic fix within the limits of A5.4 | nothing |
| 3, 4 | the project's coordinator | the newest adverse review or test, and `finding`: what failed and why |
| 5 | the coordinator | the newest adverse review or test, and `design_ref`: an approved design |
| 6 | the coordinator | the newest adverse review or test, `finding`, and a provider family that wrote neither of the last two changed rounds |
| 7 and later | nobody | `rounds_spent`; the way on is a takeover |

- **The newest adverse review or test.** From step 3 on, if the current head of the PR has one, `prev_task_id` must be it. If the head has none, nothing has to be cited.
- **A replaced PR.** From step 3 on, a request on a PR of the build whose rows are all replaced or cleared, while rows on another PR count, is refused: `round_needs:finding`, "that PR was replaced".
- **A used finding.** A finding serves one row until that row has landed. One exception, checked first: step 4 with the finding of step 3 becomes step 5, so it needs a design. The third use is refused.
- **A valid design** was approved by another provider family than its author, its text has not changed since, and no other changed row of the build has used it.
- **`finding`** is read from `failure_rca`, or from `technical_extra_round.failure_rca`.

### A5.1 Takeover

- It needs a coordinator, the newest adverse review or test of what it replaces, a finding and a valid design.
- A name in `supersedes` counts only while a changed row that it stands for still counts as a step, and no earlier changed row of the build has used the same name. If no name counts, the request is an ordinary next round.
- It counts once its row has changed something. Until then a retry is the same request again.

**The caps.** At most 2 takeovers and at most 14 rounds count at one time. A further takeover, or any further round at 14, is `takeovers_spent`.

### A5.2 One rebuild past a cap

At a cap one more takeover is admitted if the design it cites was approved for this issue and landed on the base branch after the newest adverse review or test of the build. It is step 3 and starts a new count of rounds. It is allowed once in a build, and no takeover follows it or runs beside it, also not after it has landed. Until it has finished with a change, the old count stands; one that ended without a change has not been used. This is today's `design_rebuild_round` (#1515) and no new grant.

### A5.3 One free merge of the base branch

- A hand-posted request on an open PR that conflicts with the base tip, citing the approval of the current head, spends no step. Git must show the conflict; the text of the request proves nothing.
- It is free once in the build for each base tip.
- It is allowed after step 6 and at a cap. From step 3 on, coordinator, signature and prohibited work are checked as usual; finding, design and family are not asked for.

### A5.4 Automatic fixes

- "Automatic" means a server receipt for this task. A field such as `fix_round` proves nothing.
- Automatic fixes stop at step 2, and at the lowest of 2, the crew's setting, the task's contract, the quota rule and an inherited grant.
- A round or takeover that the coordinator posted covers the one automatic fix that answers its review or test. That replaces the coordinator, the limit and the new finding, for that fix only. Design, family, signature and holds stay.
- Otherwise: `round_needs:coordinator`.

### A5.5 Prohibited work and risk

- Work with external impact, irreversible work and excluded capabilities get no step 3 or later, signed or not. A mark on any row that still counts decides. Only a takeover whose design confirms the complete separation may go on with the internal, reversible part.
- From step 3 on the risk tier must be stated (`round_needs:risk`). Tier 3 then needs a signed decision for exactly this repository, issue, PR, root, head and task, valid for at most 48 hours and once.

## A6. Order of the checks

1. Links: `lineage_conflict`, `unknown_reference`, the question of A2.2.
2. A live hold on any row of the build or on the request itself: `held`.
3. `sibling_active`: an active row on the same PR, or an active row of the build on any PR that starts from the head this request works on.
4. What counts (A3, A4), step, caps, `rounds_spent`.
5. Prohibited work, automatic limit, coordinator.
6. Newest adverse review or test, replaced PR, finding, design, family.
7. Risk tier and signature.

The first failed check gives the answer. The same facts always give the same answer.

## A7. The eight refusals and the one way on

Each refusal names the code, the row or field that blocks, one action and who does it.

| Code | Action | Who |
|---|---|---|
| `unknown_reference` | Correct the reference and repost | poster; coordinator for an automatic fix |
| `lineage_conflict` | Name only one of the two builds and repost | poster; coordinator for an automatic fix |
| `round_needs:<field>` | Supply the named field and repost. `supersedes`: replace it or list it as unrelated. `family` with none left: Alfred's signed decision | coordinator |
| `rounds_spent` | Submit a takeover with a new approved design | coordinator |
| `takeovers_spent` | Merge a revised, approved design for the issue and post the one rebuild with it. If the rebuild is used: bring the findings to Alfred | coordinator |
| `sibling_active` | Wait until the named row has ended | crew |
| `not_authorized` | Repost from this project's coordinator session | coordinator |
| `held` | See below | see below |

| `held` because | Action | Who |
|---|---|---|
| signed policy, STOP, PARK, HOLD, owner or safety label, owner conflict, canary | Stop until the named authority clears it | crew |
| a receipt waits for the owner, or was denied | Ask through Alfred, or stop the work it covers, takeovers included | coordinator |
| a receipt or GitHub cannot be read | Try again; after one hour Alfred. A new build without a PR does not wait for GitHub | crew |
| the signature is missing, used or for another task | Obtain one for this task | coordinator |
| evidence is missing (A3.6) | Try again; one hour after the end of the row the coordinator recovers it | crew, then coordinator |
| prohibited work | Submit the separated takeover | coordinator |

Waiting never admits anything.

## A8. Cases of the rule

Every case is a permanent test. Checks that a case does not mention pass. "Step n" means: admitted at step n.

| # | Case | Answer |
|---|---|---|
| **Links** | | |
| 1 | New request without links; the only other PR of the issue landed, or is at step 0 and was never refused | step 0 |
| 5 | A PR stacked on an open PR | two builds |
| 14 | A finding quotes "supersedes #N" | ignored |
| 15 | The two PR fields differ; one PR number and an inherited root in another build | `lineage_conflict`; the build of the PR |
| 31 | Two builds start from one approved design | both step 0 |
| 51 | The request names a PR whose build has spent step 6, nothing else | `rounds_spent` |
| 73 | The same PR number in two repositories; the first row carries another repository in its context | not linked; the PR's repository decides |
| 78 | Two pieces of work on one PR, at steps 2 and 4 | step 5 |
| 79 | Parent is an approving review, a cancelled test or a queued test, on the same PR | next step |
| 81 | The root names a review row | the build of that row |
| 95 | An open PR without a stored row; a PR number that does not exist | step 0; `unknown_reference` |
| 99 | Parent in one build, `supersedes` in another; PR number in one, `supersedes` in the other; both named in `supersedes` | `lineage_conflict` naming both, three times |
| 99a | Row U never started and names A as root; the next request names U | next step of A's build; U counts nothing |
| 110 | The request names a PR without a stored row: its parent is in a build with a live hold; its root is; its root is in a build that has spent step 6, without a hold | `held`, twice; `rounds_spent` |
| 111 | The parent is an approved design review whose build carries a live hold | `held` |
| 100 | A PR holds all commits of an earlier closed PR and names nothing | two builds |
| **The question** | | |
| 101 | A new root on an issue with an unlanded, refused PR; with a PR at step 2 that has no review yet | `round_needs:supersedes` naming it, twice |
| 102 | The same with the PR in `supersedes`; with it in `unrelated_prs`; with one of two listed | takeover rules; step 0, stored with the poster; asked for the other one |
| 103 | The unlanded PR is at step 0 and not refused; it is the approved PR of A2.1; the request is an automatic fix | not asked |
| **New work after an approval** | | |
| 67 | Independent start after an approval; the review passes and a later test fails; a failed test, then an approving review; a newer refusing review | step 0; same build; step 0; same build |
| 68 | The start is unknown; a row of that build carries a live hold | same build; `held` |
| **Counting** | | |
| 7 | A fix dies three times before any commit | no step spent |
| 8 | A clean rebase; only a space changed | no step spent; step spent |
| 49 | The digest of the last row is missing; missing, but the answer is the same either way | `held`, names the row; answered |
| 87 | One automatic fix is used, the review requests changes, all rows are old (apify-forge PR 492) | step 2 |
| 88 | The review approved, its test never ran, the coordinator posts a fix (alpha_engine PR 6351) | step 1 |
| 90 | A tier-3 row stopped without a commit; its summary quotes a comment number (athena PR 1757) | no step spent |
| 84 | A round is cancelled and never started; the same without proof; a row with a live hold never started | step unchanged; judged like every row; `held` |
| **Landing** | | |
| 10 | Landed directly; through an integration PR; into another branch | step 0; step 0; not landed |
| 11 | Two different merged integration PRs name the same PR and head; two heads of one PR land one after the other | no landing; both are landings |
| 12 | Merged, reverted, then a fix | step 0 |
| 39 | A round finished after the landing | its step still counts |
| 64 | A spent step 6, B took over on another PR and landed: work on A's PR; the same with a live hold on A; the same after A changed again | step 0; `held`; next step of that later row |
| 104 | A has two PRs at step 3 and 4 without a takeover; one lands | the rows on the other PR still count |
| **Steps and takeovers** | | |
| 2 | Takeover without a design; with a used design; complete | `round_needs:design_ref`, twice; step 3 |
| 6 | Third takeover without a landing; 15th round | `takeovers_spent`, twice |
| 21 | The design's author and approver are one family; its text changed after the approval | `round_needs:design_ref`, twice |
| 32 | Step 4 brings the finding of step 3; with a design; the same finding a third time | `round_needs:design_ref`; step 5; `round_needs:finding` |
| 33 | Step 3 cites an older refusal than the newest of that head; the head has no refusal | `round_needs:finding`, names the newest; not asked |
| 45 | Step 6 by a family that wrote one of the last two rounds | `round_needs:family` |
| 55 | After a takeover, its next fix; the old name is carried on in `supersedes` | step 4; step 4, no new takeover |
| 94 | B on PR 200 replaced A on PR 100: a request on PR 100; the next fix on PR 200 | `round_needs:finding`; step 4 |
| 61 | A takeover is retried before it changed anything | the same answer again |
| **Rebuild** | | |
| 105 | At the cap: no landed design; a design that landed before, or at the time of, the newest refusal; after it | `takeovers_spent`, twice; step 3 |
| 106 | After the rebuild: its next fix; another takeover, with a newer landed design; after the rebuild landed and its PR has a new step 1: another takeover | step 4; `takeovers_spent`, twice |
| 112 | At 14 rounds and 2 takeovers, while the rebuild runs: its next fix; a second rebuild with another landed design; the next fix after the rebuild ended or was cancelled without a change; a second try of the rebuild then | `takeovers_spent`, three times; step 3 |
| 107 | At the cap with a landed design: a live hold; a design for another issue | `held`; `takeovers_spent` |
| **Free merge** | | |
| 9 | Conflict with the base on an approved head; on a refused head; the text says "merge main" but Git shows no conflict | no step spent; ordinary table, twice |
| 69 | Free merge after step 6; again for the same base tip | admitted; `rounds_spent` |
| 71 | From step 3: no coordinator; tier 3 unsigned; prohibited work; live hold | `not_authorized`; `held`, three times |
| **Automatic fixes** | | |
| 50 | An inherited grant is zero | `round_needs:coordinator` |
| 74 | Automatic fix after a coordinator's round; a second one; step 5 without a design | admitted; `round_needs:coordinator`; `round_needs:design_ref` |
| 75 | A hand-posted row with `fix_round` | not automatic |
| **Holds, running rows, authority** | | |
| 18 | Policy denies; unreadable receipt; live hold on any row of the build; takeover of a build with a live hold | `held` |
| 108 | An active row, queued or running, on the same PR; on another PR, starting from the same head; on another PR, from another head | `sibling_active`, twice; next step after it |
| 19 | Tier 3 from step 3 without a signature; for another head or task; no tier | `held`, twice; `round_needs:risk` |
| 20 | From step 3 without proof of the coordinator | `not_authorized` |
| 40 | Prohibited work at step 3, signed; takeover that keeps it; separated takeover; its step 4 without the mark | `held`, twice; step 3; step 4 |
| 60 | Every code and every reason for `held` | exactly the one action and actor of A7 |

**Properties.** A generated test over small histories: a row of another build never changes the answer, except through the question of A2.2; a row that did no work never spends a step; a live hold in the build is never lost; no round is admitted at a cap except the one rebuild and free merges; every refusal has one action.

## A9. Known limits

The rule gives these answers on purpose.

| Situation | Answer |
|---|---|
| A poster lists a PR as unrelated although it is not | admitted as a new build. The poster is stored and the shadow counts these |
| Work is copied from another PR and the poster names nothing | asked if that PR was refused or fixed on the same issue; otherwise a new build |
| A fix that only merges the base, or only repairs a combined batch, without an approval or a conflict | an ordinary round. Recorded: rows for athena PRs 1547, 1620, 1627, 1640, 1647, 1649 and agent_crew's `rebase-pr1638`; each passes as one takeover |
| Work landed inside an integration PR that does not name its PR | not a landing; the next step counts on |
| A request that means to combine two builds | `lineage_conflict`; name one, or start a new build that lists the other |
| Two unrelated pieces of work on one PR | one build, one count |
| A third takeover without a landed design. Recorded: 20 rows, 5 of which landed later | refused until a revised design is merged |
| Unknown digests | Try every combination through 6 undecided rows. Above 6, try all changed, all except takeovers, none, each alone and all but each. If answers differ, return `held` naming the row and `digest`. Otherwise use the common answer. |

---

# Part B: the replay reader

It judges old requests with the rule and lists every difference. It reads a copy of a crew's database and Git, writes nothing and changes no admission. It covers all nine crews: admitted implement rows and saved refusals of the last 30 days.

1. **As of the request.** Rows, verdicts, PR numbers, heads and landings are used only as they were known then.
2. **Unknown stays unknown.** If a missing fact can change the answer, the request is `not available`, with the reason and the row. It never counts as passed and never as refused. This includes what the live rule answers with `held` for missing evidence.
3. **End of a row:** its stored end. A row without `claimed_at`, `dispatched_at`, `push_at` and `result_commit` that has ended never started. Rows from before 2026-10-05 may lack these fields because no crew stored them yet: for them the start is unknown, not "never".
4. **Automatic** needs a server receipt. Rows older than the receipts are recognised by their generated task id and `fix_round`, and the report counts them separately.
5. **Landings** come from GitHub: the PR itself, or an integration PR with the heads it carried.
6. **Missing fields.** For a newly refused row the reader names the field that would admit it, or the step it would need. Old rows could not carry the answer to A2.2, so they are reported as "asked".
7. **Report.** Per crew: compared, same, newly refused with code and row, newly admitted, not available with reasons. The coordinator judges every newly admitted and every still refused row on #1092.

| # | Case of the reader | Result |
|---|---|---|
| B-1 | The cause is only in `technical_extra_round.failure_rca` | used |
| B-2 | A PR number, verdict or landing that was written after the request | not used |
| B-3 | A decisive digest, end or family is missing | `not available`, names the row |
| B-4 | Cancelled row with none of the four marks; with one of them; an old row with none of them | never started; judged like every row; `not available` if it decides |
| B-5 | The saved requests of apify-forge PR 492, alpha_engine PRs 6351 and 6352, athena PR 1757, `athena1538-3src-search-cx`, `impl-athena1465c-ranking-cl` | admitted, or one named field is asked for |
| B-6 | The 49 roots of 12-05 to 12-16 that continue a closed PR only in words | asked, all 49 |
| B-7 | The database after the run | byte for byte as before |

The 42 rows that were judged on #1092 are mapped to cases in the pull request, row by row.

---

# Part C: around the rule

This part is built after A and B are merged. It refuses nothing until a crew is switched.

## C1. Content

1. **Facts are stored** in three moments, each in one transaction. At admission, which also makes the row active for the next request: step, build, takeover, rebuild, free pair, cover, `unrelated_prs` with its poster, and the head it starts from. When the row is handed to a worker: that it started, the family, and the head and digest before. At its end, also when it is cancelled or dies: repository, PR, base and tip, head and digest after, the end.
2. **Every real refusal is stored** with the full request and its facts (#1549).
3. **Proof of the coordinator.** The server follows the process that opened the connection up through its parents. The pane of the coordinator that the governance map names for this project (#1558) is accepted. A worker pane, any other pane or an unknown origin is `not_authorized` from step 3 on. A name in a field proves nothing.
4. **One task for the coordinator.** `round_needs:coordinator` for an automatic fix creates exactly one task with the review attached.
5. **Speed.** One decision with its database reads takes under 1 second at the 95th percentile. GitHub and Git are read before the write lock.

## C2. Shadow, switch and end

- **Shadow:** the rule answers every real request beside the old gate and changes nothing. It counts the questions of A2.2 and every "unrelated". The 330 saved refusals that cannot be replayed count as not proven; the shadow is their proof.
- **A crew may switch when** each of its differences is judged, with 0 wrong refusals and 0 admitted loops, over at least 30 comparable requests that include real refusals. The first reading is after 3 days; with too few requests the shadow goes on to 7 days.
- **Order:** alpha_engine, athena, then agent_crew and alfred, then the others. Alfred approves each switch. Before it, all live holds of the crew are listed.
- **Old builds** are judged by the rule from the switch on, with their steps from A3.5 and all their holds.
- **Rollback:** a crew setting returns to the old gate. Rows admitted meanwhile stay valid.
- **End:** 7 days after the last crew the old modules are deleted. During that time the old gate gets no new exception.

| # | Case | Result |
|---|---|---|
| 16 | Two requests for one review, before either was handed to a worker; the same after a server restart, before any result | one admitted, one `sibling_active`, twice |
| 27 | From step 3: a worker with the coordinator's name; unknown origin; another project's coordinator, Alfred included | `not_authorized` |
| 29 | The coordinator posts through a script that descends from its pane | accepted |
| 47 | Switch, crash and rollback with open rows | no row is lost or admitted twice |
| 77 | A refused automatic fix is tried three times | exactly one task with the review |
| 109 | The shadow function raises or is slow | the old gate's answer is unchanged, the error is stored |

## C3. Done

7 days on all switched crews: 0 refusals that a coordinator had to argue or work around, 0 builds beyond a cap, no commit that adds an exception to `lineage.py`.
