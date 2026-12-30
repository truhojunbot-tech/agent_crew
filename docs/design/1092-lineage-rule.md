# The lineage rule (issue #1092)

This file is the only text of the rule. It replaces every earlier design comment on #1092 (v4.2, section 10, v4.3 and the case lists after it).

The rule answers one question for every implement request: may this build get another round, and which one? It replaces `lineage_human_gate.py`, `next_admissible.py` and `design_decision_id.py`.

| Part | Content | Where |
|---|---|---|
| A | The rule: a pure function over supplied facts | `src/agent_crew/lineage.py`, at most 500 lines |
| B | The replay reader: turns stored rows into those facts and compares old and new answers | `scripts/replay_lineage_rule.py` |
| C | What surrounds the rule in the servers: stored facts, proof of the poster, shadow, switch | the pull request after A and B, at most 700 added production lines |

A review finding names its part. A finding on part B or its tests is corrected without touching `lineage.py`.

If the cases of part A do not fit in 500 lines, the work stops and Alfred is told which case costs the most. The limit is not raised.

---

# Part A: the rule

## A1. Words

- **Build (lineage):** the rows and the PRs of one piece of work. A row belongs to exactly one build.
- **Row:** a stored implement, review, test or design task. **Request:** the task that asks for admission.
- **Changed row:** an implement row whose digest before and after differ. **Step:** the number a request is admitted at. A changed row has spent its step. **Charged row:** a changed row at step 1 or later that was not a free merge (A5.2).
- **Assessment:** a finished review or test. **Adverse:** a review that requests changes, or a failed test.
- **Takeover:** a new build that declares, with `supersedes`, that it replaces an earlier one.
- **Closed build:** a build that a takeover has replaced, until a landing finishes it (A4.4). Every other build is a **current build**.
- **Chain:** a build with the builds it declares as predecessors, direct or further back, and the builds that declare it. **Group:** a chain with all chains joined to it, directly or through other chains (A2, rule 10).
- **Head:** the last commit of a PR. **Base:** the branch the PR merges into.

The function reads only what it is given. A fact that is unknown is given as unknown. It never becomes "no".

## A2. Which build a request belongs to

Only typed fields link. Issue number, titles, task text, quoted findings and the age of rows are never read. Each field has one role:

| Field | Names |
|---|---|
| `lineage_root_task_id` | the build of that row |
| `pr_number` or `context.pr_number` | the newest builds on that PR, and the PR to work on |
| `prev_task_id` | the assessment or row before this one, and with it that row's build |
| `supersedes` (PR numbers or build ids) | the builds that this request replaces |

1. **Repository.** Every row and request uses the repository of its actual PR. `context.repo` counts only when no PR is known. The same number in two repositories links nothing. If the repository of a named row is unknown, the answer is `held` for missing evidence.
2. **The build of a row** is the build it was admitted to. A review or test belongs to the build of its `prev_task_id`; without one, to the only newest build on its PR at that time. If there were several, or none, it belongs to no build, in whatever order the rows come. A link to such a row counts as a link to its PR number (rule 3). It is no build's assessment: a request that needs one gets `round_needs:finding`, and a fresh review that names a row of its build is the way on.
3. **PR number.** A PR can carry several builds. The newest are those that no other build on that PR declares as predecessor. As a link, the number must leave exactly one. If several are left: `lineage_conflict`, and the action is a takeover that supersedes the PR. An existing PR without a stored build starts a new build at step 0.
4. **`prev_task_id`** links whatever the verdict or status of the row is. An approved design review is a parent, not a link: any number of builds may start from it, and that does not use it up.
5. **`supersedes`** makes the request a takeover of its targets. A PR number there means all newest builds on that PR. A `pr_number` that `supersedes` names too, or a `pr_number` or `prev_task_id` that leads to a target, then only says where to work and which assessment is cited; it is no link. If A4.6 drops all targets, the request is no takeover and these fields link as usual.
   - **The same takeover again:** if the root, the parent or the PR number leads to a build that already replaced a target under this number or id, that target is ignored. If all are ignored, the request is the next round of that build. One new target beside an ignored one is `lineage_conflict`. To replace a build that works on the PR of its own target, name its build id.
   - Until a takeover has changed something, its retry may cite an assessment of a build it replaced.
6. **A closed build** cannot be linked to or replaced again: `lineage_conflict`, naming the current build. The two uses in rule 5 are no links.
7. **Conflicts.** `lineage_conflict` is also the answer when two links lead to different builds, when both PR fields are set and differ, and when a reference leads to another project. A cycle in the stored rows that this request's own references reach is a defect of the record: also `lineage_conflict`, but the action goes to Alfred. This check comes before any other use of the links.
8. **`unknown_reference`:** the named row, build or PR does not exist, or `supersedes` names a PR without a stored build.
9. **No link:** a new build at step 0, whatever else happened on the issue.
10. **Joins.** Builds that part C found to share commits are joined. A join is not a takeover. What it combines is in A2.2.

### A2.1 New work after an approval

An approval on another PR is a normal link (rule 4), except when the request is the first part of new work. Then the link is dropped and the build starts at step 0. All of these must hold:

- the request has `prev_task_id` and no PR field, no root and no `supersedes`, and never had one that another rule removed;
- the approval was not used by another row;
- it is the only newest finished assessment on the current head of the earlier PR, and it approves that head;
- neither it nor any row of the earlier PR's group carries a live hold;
- it is proven that the start of the new branch is not on the earlier PR's branch, is not its head and contains none of its own commits.

Anything unknown keeps the link. The decision is stored with the row. A later refusal on the earlier PR does not change it. A join by commits that is found later still applies.

### A2.2 What counts together

This table is the only place that says how far something reaches.

| What | Counted over | Ends |
|---|---|---|
| step, writers, automatic fixes | the current build and the current builds of its group that joins connect to it, directly or through others | with a landing (A4.4) |
| prohibited work | the same builds; for a takeover also the builds it replaced, until it has changed something | never |
| takeovers, charged rows | the group, each row and takeover once, also when several ways lead to it | with a landing (A4.4) |
| holds, open slots | the group | only when the hold is cleared or the slot released |
| used findings | the group | never |
| used assessments, used designs | the repository | never |

## A3. Which rows count

1. **Digest.** The diff of a head against its own merge base, without line numbers and without text blob ids, but with whitespace, file modes and binary ids. A clean rebase keeps it. A changed space changes it.
2. **A changed row has spent its step,** also when it failed or was cancelled. An unchanged row has spent nothing.
3. **A row that never started** counts for nothing: no step, no takeover, no slot, no use of a review, finding or design. "Never started" needs proof that no worker was given the row. Without that proof the row is judged like every other.
4. **Commits come from the recorded fields and the branch only:** the stored heads, `commit`, `commit_sha`, `result_commit` and what Git shows on the branch. A word in a summary, a finding or an error text that looks like a commit is never one.
5. **Unknown digest or end** of a row that is not proven never started: `held` for missing evidence, naming the row.
6. **Old rows** (written before the rule) have no stored step. The first implementation is step 0. Each later changed row adds one, at most 6.

## A4. Landing: a merge starts the steps again

1. A landing is a verified merge of this PR with this head into the base branch, directly or through one integration PR that names both. A merge into another branch, an unverified merge and an unknown order give no reset.
2. If two different merged integration PRs name the same PR and the same head, neither counts. Two landings of different heads of one PR are two landings.
3. The landing must be earlier than the request. Later landings never change an earlier answer.
4. **A landing finishes the current builds that are the newest on the landed PR, and every build they replaced, directly or further back.** Their rows that finished strictly before it no longer count as steps, charged rows or takeovers, and the replaced builds are open for new work again. Rows that finished after it still count. If the newest build on the landed PR is closed, the landing finishes nothing: the build that replaced it goes on. A revert neither restores nor repeats anything.
5. Nothing else ends with a landing: not the rows of a build that is only joined, and none of what A2.2 keeps.
6. A target in `supersedes` is dropped when it is finished, nothing changed in it after that, and no row of its group carries a live hold or an open slot. If all targets are dropped and nothing else links, the request is step 0. If something changed after the landing, superseding it is a real takeover.

## A5. The table of steps

The next step is the highest step spent (A2.2), plus one, or 0 if none is spent. For a takeover that has neither changed anything nor landed it is at least 3. After its landing a takeover is a build like any other.

| Step | Who may post | What it must carry |
|---|---|---|
| 0 | anyone | nothing |
| 1, 2 | the crew itself | nothing |
| 3, 4 | the project's coordinator | the newest assessment, and `finding`: what failed and why |
| 5 | the coordinator | the newest assessment, and `design_ref`: an approved design |
| 6 | the coordinator | the newest assessment, `finding`, and a provider family that wrote neither of the last two changed rounds |
| 7 and later | nobody in this build | `rounds_spent`; the way on is a takeover |

- **The newest assessment.** From step 3 on, `prev_task_id` must be the only newest adverse assessment of the required head, and unused.
- **Used once.** A review or test cited as assessment, a finding and a `design_ref` each serve one row, within the reach of A2.2. They are given back only if that row did no work on the same head, or never started. One that was used and is cited again is refused at every step, also at step 0.
- **Writers.** Step 6 looks at the last two changed rounds, or at the one there is; free merges are left out. If the family of one of them is unknown: `held` for missing evidence.
- **A repeated finding.** If step 4 brings the finding of step 3, it is treated as step 5 and needs a design. Any other repeated finding is refused.
- **A valid design** was approved by another provider family than its author, and its text has not changed since.
- **Cause.** `finding` is read from `failure_rca`, or from `technical_extra_round.failure_rca` where the request carries it there.

### A5.1 Takeover

- It starts at step 3 and has steps 3 to 6. Its first changed row spends step 3.
- It needs a coordinator, the newest unused adverse assessment of the head it replaces, a finding, and a design made for this takeover. The design of an earlier step does not count.
- It replaces all builds that its targets name, and the current builds joined to them. If those are several unrelated builds, the required head is the one of the build whose assessment the request cites.
- At most two takeovers count at one time. The third is `takeovers_spent`.
- Until its first row has changed something, a retry must meet the conditions of step 3 again and uses no further takeover.
- **The cap of 14.** When 14 or more charged rows count together (A2.2), every further charged round and every takeover is `takeovers_spent`. Builds that are joined or taken over together can bring more than 14 with them. Nothing is undone then, and nothing is added. A free merge stays possible.

### A5.2 One free merge of the base branch

An approved PR that conflicts with its base may be brought up to date without spending a step.

- It must be a continuation of the current build on its open PR, posted by hand, that cites the only newest, unused approval of the current head. Git must show a conflict between that head and the base tip. The request's text proves nothing.
- It is free once for each pair of head and base tip. A changed row uses the pair up, also when it fails. If its result does not contain the base tip, no other head gets a free merge against that tip.
- It needs neither an adverse assessment, a finding, a design nor another family, and it is allowed after step 6. A coordinator, a signature, holds, the slot and prohibited work are checked as at the ordinary next step.
- Free rows count neither as rounds nor as writers. The new head needs its own review and test before the merge.

### A5.3 Automatic fixes

- "Automatic" means a verified server receipt for this task. A field such as `fix_round` proves nothing.
- The limit is the lowest of 2, the crew's setting, the task's contract, the quota rule and an inherited grant. Zero forbids every automatic fix. Changed automatic rows count against it (A2.2). A row that did no work neither counts nor uses up the cover below.
- A round or takeover that the coordinator posted covers the first automatic fix directly after it. This replaces only the coordinator and the limit of two, for that one fix. The step, assessment, finding, design, family, signature and all other limits stay. The cover ends with a landing or a free merge and is not taken from a joined build, a replaced build or a free merge.
- Without cover, from step 3 or above the limit: `round_needs:coordinator`.

### A5.4 Prohibited work and risk

- Work with external impact, irreversible work and excluded capabilities get no step 3 or later, signed or not. A takeover may continue only the internal, reversible part, with a design that confirms the complete separation. Which rows carry the mark for a request is in A2.2; leaving it out of the request changes nothing.
- The risk tier is asked for from step 3 on; if it is missing: `round_needs:risk`. Tier 3 needs from step 3 on a signed decision for exactly this repository, issue, PR, root, assessment, head and task. It is valid for at most 48 hours and once. A signature for another task is refused, and the answer says that this task needs its own.

## A6. Order of the checks

1. Defects of the record, then landings (A4), then links (A2). Which build is closed depends on the landings.
2. Holds of the request and of every row in the group.
3. The slot: an unfinished row, a row whose workers may still push, a row with missing evidence.
4. Unknown references.
5. Free merge, takeover count, cap of 14, step.
6. Prohibited work, risk tier, automatic limit, coordinator, signature, assessment, finding, design, family.

The first failed check gives the answer. The same facts always give the same answer, in any order of the input rows that keeps the order of admission.

## A7. The eight refusals and the one way on

Each refusal names the code, the row or field that blocks, one action and who does it.

| Code | Action | Who |
|---|---|---|
| `unknown_reference` | Correct the reference and repost | poster; coordinator for an automatic fix |
| `lineage_conflict` | Reconcile the links to one build. Several unrelated builds on one PR: submit a takeover that supersedes the PR. Defect of the record: refer it to Alfred | poster; coordinator for an automatic fix |
| `round_needs:<field>` | Supply the one named field and repost | coordinator |
| `rounds_spent` | Submit a takeover with a new approved design | coordinator |
| `takeovers_spent` | Bring the findings of the last round to Alfred for a signed decision | coordinator |
| `sibling_active` | Wait until the named row releases the slot | crew |
| `not_authorized` | Repost from this project's coordinator session. If the session is not recognised, report the defect to Alfred | coordinator |
| `held` | See below | see below |

| `round_needs` | Action |
|---|---|
| `finding` | Cite the newest unused adverse assessment of the named head; or request a fresh one; or state what failed and why |
| `design_ref` | Supply a valid approved design |
| `family` | Choose an allowed family. If none is left: Alfred's signed decision |
| `coordinator` | Review the attached assessment and post the correction |
| `risk` | State the risk tier |

| `held` because | Action | Who |
|---|---|---|
| signed policy, STOP, PARK, runtime HOLD, owner or safety label, owner conflict, canary | Stop until the named authority clears it | crew |
| a receipt waits for the owner | Ask for the decision through Alfred | coordinator |
| a receipt was denied | Stop the work it covers, takeovers included | coordinator |
| a receipt cannot be read | Restore it | Alfred |
| GitHub cannot be read, for a fix | Try again when it answers. A new build without a PR does not wait | crew |
| signature missing, used or for another task | Obtain a new one for this task | coordinator |
| a worker or push may still be under way | Wait; stop the worker at its limit. One hour after the limit the coordinator settles it | crew, then coordinator |
| evidence is missing | Try again. One hour after the end of the row the coordinator recovers it, or refers the case to Alfred | crew, then coordinator |
| prohibited work | Submit the separated takeover. If it cannot be separated: Alfred | coordinator |

If the named correction is impossible, the coordinator stops and refers the case to Alfred. Waiting never admits anything.

## A8. Cases of the rule

Every case is a permanent test. All checks that a case does not mention pass. "Step n" means: admitted at step n.

### Links

| # | Case | Answer | Why |
|---|---|---|---|
| 1 | New request without links on an issue with an exhausted build | step 0 | the issue number links nothing |
| 5 | A PR stacked on an open PR | two builds | stacked work is normal |
| 14 | A finding quotes "supersedes #N" | ignored | text is never read |
| 15 | The two PR fields differ; reposted with one number | `lineage_conflict` naming both; admitted | contradictory link |
| 17 | A denied receipt on another build of the issue | no effect | holds belong to a build |
| 31 | Two builds start from one approved design, the first still runs | both step 0 | a design is a parent |
| 51 | The request names a PR whose build has spent step 6, nothing else | `rounds_spent` | the PR links |
| 73 | The first row carries another repository in its context, the PR is here | one build | the PR's repository decides |
| 73a | The same PR number in two repositories | never linked | a number alone is not an identity |
| 78 | A takeover works on the PR of the build it replaces and is refused in review; the same with a takeover of that takeover | next step of the newest build | the PR means the newest build |
| 78a | Two unrelated builds on one PR: (i) continuation; (ii) `supersedes` with the PR; (iii) a third takeover, each naming the build id of the one before; (iv) the closed build named as root | (i) `lineage_conflict`, action: supersede the PR; (ii) step 3, takes over both; (iii) `takeovers_spent`; (iv) `lineage_conflict` | every state needs a way on, and the count stays |
| 93 | Two unrelated newest builds A and B on one PR, an adverse review without `prev_task_id`; a takeover cites it; the rows in the other order; a fresh review with a row of A as parent | `round_needs:finding`, twice; step 3, takes over both, required head is A's | nobody guesses the build by row order |
| 93a | As 93, with a takeover of both on the same PR that was cancelled and never started | both builds are still newest, same answers | no worker, no use |
| 93b | The review of case 93 as the only link, by parent and by root; a review without a parent on an open PR that never had a build | `lineage_conflict`, twice; step 0 | such a row links like its PR number |
| 94 | B on PR 200 replaced A on PR 100. A request names PR 100; A's review as parent; `supersedes` with PR 100; B's own next round that still carries `supersedes` with PR 100 | `lineage_conflict` naming B, three times; next step of B | one current build, no second branch |
| 95 | An open PR without a stored build; a PR number that does not exist; `supersedes` with a PR that has no stored build | step 0; `unknown_reference`; `unknown_reference` | |
| 96 | A takeover on the PR of its target: first request with PR number, `supersedes` and the target's review; its retry with the root of the takeover and the same review | step 3; step 3, no further takeover | the fields have roles, not three links |
| 78c | A cycle in other builds of the repository | no effect | only what the request reaches is read |
| 78b | A stored cycle on one PR, asked through the PR number and through `supersedes` | `lineage_conflict` as a defect of the record, both times | the same defect, the same answer; no endless loop |
| 79 | A fix whose parent is an approving review, a cancelled test or a test still in the queue; with and without the PR number | next step of its own build | the verdict does not matter for the link at steps 1 and 2 |
| 81 | The root names a review or test row; a row of another repository | the build of that row; `lineage_conflict` | A2, rules 2 and 7 |
| 87 | One automatic fix is used, the review requests changes, all rows are older than any date the old gate knows (apify-forge PR 492) | step 2 on the same PR | the age of rows plays no part |
| 88 | The review approved, its test never ran, the coordinator posts a fix on the same PR (alpha_engine PR 6351) | step 1 | as 79; from step 3 on the same request gets `round_needs:finding`, because an approval names nothing to fix |

### New work after an approval

| # | Case | Answer | Why |
|---|---|---|---|
| 67 | Parent is the newest approval of an earlier PR, independent start; parent is a refusing review | step 0; same build | A2.1 |
| 68 | A refusal is newer; the approval is for an older head; same PR; common commits; verdict unreadable | same build each time | otherwise an old approval would avoid the count |
| 68a | Start unknown; two newest verdicts at one time; newer failed test; PR only in the context; `supersedes` that was dropped; the approval, or an older row of its group, with a live hold | same build each time; with the hold: `held`, twice | unknown keeps the link, a hold is never lost |
| 68b | A refusal arrives on the earlier PR after the split; a common commit is found later | stays split; joined | the decision is stored; commits always join |

### Counting

| # | Case | Answer | Why |
|---|---|---|---|
| 7 | A fix dies three times before any commit | no step spent | digest equal |
| 8, 35 | Clean rebase; only the base moved | no step spent | digest against the own merge base |
| 34 | Only a space inside a line changed | step spent | whitespace can change behaviour |
| 49 | The digest of the last row is missing | `held`, names the row | guessing either way is wrong |
| 36, 54 | A cancelled row whose worker, or whose push, may still be under way | `held`; its step is spent once it changed something | the slot stays until nothing can change |
| 59 | Digest missing before one hour; after one hour; for a takeover; then recovered | `held` with retry; `held` for the coordinator; `held`; step 3 | time admits nothing |
| 90 | A tier-3 row stopped without a commit and the head did not move; its summary quotes the comment `c8232145055` (athena PR 1757, `design-1757-read-budget-cl`). It is replaced, with a new signature for the new task | admitted, no step spent, its assessment and design free again | the words of a summary are no commit |
| 90a | As 90, but `result_commit` or the branch shows another head | the row is a changed row, its step is spent | the recorded facts decide |
| 57 | An old build with its first implementation and four changed fixes, joined with a build at step 0 | step 5 | A3.6 |
| 84 | A round is cancelled and never started; ten times; the same row started; the same without proof; a takeover that never started | review and finding free, step unchanged; the same; judged like every row, twice; no takeover used and its targets stay open | no worker, no use |

### Landing

| # | Case | Answer | Why |
|---|---|---|---|
| 10 | Landed through an integration PR, then a follow-up | step 0 | A4.1 |
| 11 | Two different merged integration PRs name the same PR and head | no reset | ambiguous |
| 11a | A PR lands head 1 through carrier 100, later head 2 through carrier 101 | both are landings; after each the next request is step 0 | different heads do not contradict |
| 12 | Merged, reverted, then a fix | step counted from the landing | a revert restores nothing |
| 37 | One squash merges two PRs and names both heads | both landed | |
| 38, 63 | Merge into staging; staging merged into the base later; landing not verified | not landed; landed; not landed | |
| 39 | A round finished after the landing | its step stays | A4.4 |
| 62 | `supersedes` a target that landed before the request; one second after it; one of two targets landed | step 0; takeover; takeover of the other | A4.3, A4.6 |
| 62a | Two events at the same time; a second carrier in the future; a landing of a joined build | no reset; earlier answer unchanged; the other chain keeps step, hold and slot | |
| 64 | A spent step 6, B took over and landed: a new request names A as root; works on A's PR; the same with A and B on one PR; the same while A carries a live hold | step 0, three times; `held` | the chain is finished, holds stay |
| 64a | As 64, and after the landing A is joined with an unrelated build C at step 4 | step 5 | the landing cleared nothing of C |
| 64b | After B's landing, the request supersedes A and nothing changed in A since | step 0 | A4.6 |
| 64d | As 64b, but a row of A's group carries a live hold | `held` | a dropped target must not hide a hold |
| 64e | B replaced A and has not landed; A's PR is merged; a request supersedes A; names A as root; names a build that A replaced; B's next round | `lineage_conflict` naming B, three times; next step of B | A4.4 |
| 64f | Two unrelated builds on one PR, which lands; then one of them changes something; a request supersedes the PR and cites that build's review | step 3 on that PR | the other target is dropped, the PR number is no link |
| 64c | After B's landing, A and B each get new fixes, 14 together, then one more on A | `takeovers_spent` | they still count together |
| 65 | As 64, but A changed after the landing, and the request supersedes A | without a design `round_needs:design_ref`; complete: step 3, takeover 1 | that work never landed |
| 65a | As 65, then a second and a third takeover | the third is `takeovers_spent` | count since the finish |
| 68c | After a landing the request cites a review that was already used | `round_needs:finding` | used once, at every step. The way on is a request without that link |

### Steps and takeovers

| # | Case | Answer | Why |
|---|---|---|---|
| 2 | Takeover with the old step-5 design; with a new design and the newest assessment | `round_needs:design_ref`; step 3 | A5.1 |
| 6, 66 | Third takeover without a landing | `takeovers_spent` | |
| 21, 44 | Design approved by its author's own family; text edited after the approval | `round_needs:design_ref`, twice | |
| 32 | Step 4 brings the finding of step 3; with a design; then the next | `round_needs:design_ref`; step 5; step 6 | the same cause twice means the design is wrong |
| 33 | Step 3 with a review of an older head | `round_needs:finding`, names the current one | |
| 45 | Step 6 and no allowed family | `round_needs:family`, Alfred's decision | |
| 55 | First changed row of a takeover, then its next fix | step 3 spent; step 4 | the closed build's steps do not apply |
| 61 | A later round repeats the target of its own takeover; with one more target | next step, no new takeover; `lineage_conflict` | A2, rule 5 |
| 91 | Two unrelated builds spend steps 1 to 6 each and are then joined; a takeover; its next fix; a third charged round | step 3; step 4; `takeovers_spent` | 12 + 2 = 14, counted together |
| 91a | The join is found when 16 rows already count; a free merge there; one of the two chains lands | `takeovers_spent`; admitted; only that chain's rows stop counting | a late join adds nothing |
| 91b | The joined builds share an earlier row | that row counts once | |
| 91c | A joined with B0, B1 replaced B0, C joined with B1; A, B0, B1 and C have 14 charged rows; C asks for a fix; the same with a live hold on A | `takeovers_spent`; `held` | a group reaches through other chains |
| 91d | A takeover whose first commits join it to a build at step 0, or at step 1 | step 3, twice | at least 3 |
| 92 | Two builds start from one approved design review; each later cites it as `design_ref` | both step 0; the first is admitted, the second `round_needs:design_ref` | a parent is no use |
| 61a | The takeover is retried before it changed anything; after | all of step 3 again; assessment of its own head | |

### Free merge

| # | Case | Answer | Why |
|---|---|---|---|
| 9 | Conflict with the base solved on an approved head; on a head without approval | no step spent; step spent | A5.2 |
| 69 | Free merge after step 6; again for the same pair; after the base moved and the new head was approved | admitted; `rounds_spent`; admitted | one for each pair |
| 69a | No coordinator at step 3; a third takeover; a closed build; result without the base tip and a new head; new approval, same pair | `not_authorized`; `takeovers_spent`; `lineage_conflict`; not free; not free | the exception is only for the merge |
| 70 | The text says "merge main", Git shows no conflict | ordinary table | |
| 71 | Live hold; open sibling; prohibited work from step 3; tier 3 without a signature | `held`; `sibling_active`; `held`; `held` | |
| 72 | The free row changes nothing and is repeated; the same at tier 3 with the used signature; its push is still under way, or its digest is missing | free again; `held`, needs a new signature; `held` | no work, no use; unknown is not "no work" |
| 72a | A free merge of an unrelated build against the same base; a free merge just before step 6 | no effect; the families of the last two changed rounds before it stay excluded | pairs belong to a build; a free row is no writer |

### Automatic fixes

| # | Case | Answer | Why |
|---|---|---|---|
| 50 | An inherited grant is zero | refused at every step | |
| 74 | Automatic fix after a coordinator's round; a second one; at step 5 without a design; at tier 3 | admitted; `round_needs:coordinator`; `round_needs:design_ref`; `held`, names the new task; the coordinator's own signature used again is refused | cover for one fix |
| 74a | Cover after a landing, from a joined build, from a free merge; limit one; the finding of step 3 repeated | no cover; the limit applies; `round_needs:design_ref` | |
| 74c | Limit one, changed rows: step 0 by hand, step 1 automatic, step 2 by the coordinator; then an automatic step 3 | `round_needs:coordinator` | the lower limit stays, one is used |
| 74d | Two automatic rows at step 1 did no work, a third comes; an automatic row under cover did no work and is repeated | admitted; still covered | no work, no use |
| 74b | The coordinator's row did no work | no cover | it was no round |
| 75 | A hand-posted row with `fix_round`; a server row without it | not automatic; automatic | only the receipt counts |

### Holds, risk, coordinator

| # | Case | Answer | Why |
|---|---|---|---|
| 13 | GitHub unreadable: new build; fix | step 0; `held` | |
| 18, 41 | Policy denies; unreadable receipt or canary in the own build | `held` | |
| 19 | Tier 3 from step 3 without a signature; for another head; for another task | `held` each time | |
| 20 | From step 3 without proof of the coordinator | `not_authorized` | |
| 40 | External impact at step 3 with a signature | `held` | |
| 53 | Takeover of an old build with a live hold | `held` | |
| 58 | Each kind of prohibited work: step 3; takeover that keeps it; separated takeover; separated with a live hold | `held`; `held`; step 3; `held` | |
| 58a | The first row was marked as prohibited work: step 3 of the same build without the mark; the separated takeover, then its step 4 | `held`; step 3, step 4 | the mark stays with its build |
| 58b | A takeover without the mark whose design confirms no separation; its retry before a change, with such a design; a separated takeover joined later to another marked build | `held`, three times | A2.2 |
| 97 | No risk tier: at steps 0 to 2; at step 3 | admitted; `round_needs:risk` | asked for where it decides |
| 98 | Step 6, the family of one of the last two changed rounds is unknown | `held` | |
| 60 | Every code, every reason for `held` and every fallback | exactly the one action and actor of A7 | |

**Properties.** A generated test runs over all small histories and states: a row of an unrelated build never changes the answer, unless it used the same assessment or design; a row that never started or did no work never changes the step; a finished build adds no step, charged row or takeover to new work; a hold in the group is never lost; no charged row is admitted while 14 or more count together; every refusal has one action.

---

# Part B: the replay reader

## B1. What it is for

It judges old requests with the new rule and lists every difference. It reads a copy of a crew's database and Git. It writes nothing and changes no admission.

It covers the crews on 8101, 8103, 8105, 8114 and **8109 (apify-forge)**: admitted implement rows and the saved refused commands of the last 30 days.

## B2. Rules

1. **As of the request.** Rows, verdicts, PR numbers, heads and landings are used only as they were known at the time of the request. A later value is never shown as an earlier one.
2. **Unknown stays unknown.** If a missing fact can change the answer, the request is `not available`, with the reason and the row. It is never counted as passed and never as refused. A fact is decisive if the answer differs between its possible values. This also covers facts for which the live rule answers `held` for missing evidence: in the replay that is `not available`, not a refusal.
3. **All builds of a PR.** The reader keeps every build for each `(repo, PR)`, and gives the rule all of them. A2, rule 2 gives the build of a review or test, with the builds known at that time. If it belongs to none and that decides the answer, rule 2 of this part applies.
4. **The end of a row** is `result_posted_at`. A cancelled row without it, without `claimed_at` and `dispatched_at`, with `push_at` 0 and without `result_commit` in its context never started; it ended when it was created. If one of these four is set and `result_posted_at` is not, its end is unknown.
5. **Poster.** Automatic needs exactly one matching server receipt. Hand-posted needs the proof of the poster's session. Neither: unknown. That holds for the row itself and for every row before it that decides the answer.
6. **Landings.** Ambiguity (case 11) is judged for each actually landed head first. Only then is the landing extended to the crew's own head, if Git shows that this head is an ancestor of the landed one. An extended landing never makes another landing ambiguous. Unknown ancestry: no landing, and rule 2 applies.
7. **Start of new work** (A2.1) is the head at admission, otherwise the recorded base of the work tree. If the relation to the earlier PR stays unknown and decides the answer, this row and every later row whose chain contains it are `not available`.
8. **Cause** is read as in A5. If neither place has one, it is missing, and the rule refuses.
9. **Head of the request** unknown and decisive: `not available`, "missing request head".

## B3. The report

For each crew: compared, same answer, newly refused, newly admitted, not available with its reasons. Each newly refused and newly admitted request is listed with its code and blocking row. The coordinator judges each one on #1092: right or wrong, why, and the legal way on. New kinds of refusal that only one crew shows are named.

## B4. Cases of the reader

| # | Case | Result | Why |
|---|---|---|---|
| B-1 (80) | The cause is only in `technical_extra_round.failure_rca`; in neither place | used; `round_needs:finding` | |
| B-2 (81) | The root names a review row | that row's build | |
| B-3 (82) | The landed head contains the crew's head; does not contain it; ancestry unknown | landed; not landed; rule 2 | |
| B-4 (11a) | Two landings of one PR with a growing head through two carriers, request after each | step 0 both times; the first answer does not change later | extension must not create ambiguity |
| B-5 (83) | The round before an automatic fix has no proof of its poster; it is proven hand-posted by the coordinator; proven automatic | `not available`, names that round; covered; not covered | "false" and "unknown" both need the check |
| B-6 (78a) | Two unrelated builds post on one PR, then a continuation; then `supersedes` | `lineage_conflict`; takes over both | no build may disappear |
| B-7 (78) | A takeover works on the PR of its target; a late row of the closed build; a review by parent | the review belongs to its parent's build; the next round is the takeover's | |
| B-8 (85) | Cancelled row: none of the five marks; `result_posted_at` alone; each of the other four alone | never started; started, end known; end unknown, four times | |
| B-18 | A decisive digest, end or family is missing in an old row | `not available`, names the row; never "newly refused" | the past cannot supply it |
| B-9 (86) | Approval on another PR and the start only in the work tree's base; relation unknown | new build; this and all later rows of the chain `not available` | |
| B-10 | Request head unknown and decisive; unknown and not decisive | `not available`; answered | |
| B-11 | A PR number, verdict or landing that was written after the request | not used | |
| B-12 | The database after the run | byte for byte as before | read only |
| B-13 (87) | The refused requests of apify-forge PR 492 | step 2 | a crew outside the first four |
| B-14 (88) | The refused fix of alpha_engine PR 6351 | step 1 | |
| B-16 (90) | The stopped row of athena PR 1757 with a comment number in its summary; the same row with another commit in `result_commit` | no work; changed row | text is not read for commits |
| B-17 (93) | A review without `prev_task_id` on a PR with two newest builds, decisive; not decisive | `not available`, names the review; answered | |

The 42 rows that were judged on #1092, and `root-athena1481-xdp-orphan-cx`, are mapped to these cases in the pull request, row by row. `athena1538-3src-search-cx` stays refused: `round_needs:finding` (case 68c).

---

# Part C: around the rule

This part is built after A and B are merged. It refuses nothing until a crew is switched.

## C1. Content

1. **Facts are stored** in the same transaction as the result: repository, PR, base and tip, merge base, heads and digests before and after, provider family that ran, proof that a worker started, end and settlement. The step, the build, the split of A2.1, the free pair and the cover are stored at admission.
2. **Every real refusal is stored** with the full request and its facts, so that it can be replayed.
3. **Proof of the coordinator.** The server follows the process that opened the connection up through its parents. A worker pane among them: `not_authorized`. The pane of the project's coordinator, or of Alfred: accepted, stored with pid and pane; for Alfred as "Alfred, for project X". Neither: refused from step 3 on, with the answer to post from the coordinator's session. A name in a field proves nothing.
4. **Joins** are worked out at each admission and each launch, from commits that are not in the base: the head contains all own commits of a PR of the same issue that is closed unmerged. A found join is stored and stays. Many equal files without a common commit give one line in the review request and block nothing.
5. **One task for the coordinator.** `round_needs:coordinator` for an automatic fix creates exactly one task with the review attached, and stores the wait.
6. **Many builds on one issue** give the coordinator one notice for each landing period, never a refusal. The limit is the value that 95% of the issues of the last 30 days stay under.
7. **Speed.** One decision, with reading its facts from the database, takes under 1 second at the 95th percentile.

## C2. Shadow, switch and end

- **Shadow:** the rule answers every real request beside the old gate and changes nothing.
- **A crew may switch when** each of its differences is judged, with 0 wrong refusals and 0 admitted loops, over at least 30 comparable requests that include real refusals. A request that cannot be replayed never counts as passed. The first reading is after 3 days; with too few requests the shadow goes on to 7 days, and then Alfred decides.
- **Order:** alpha_engine, athena, then agent_crew and alfred. Alfred approves each switch. Before it, all live holds of the crew are listed, and those that stand for a decision about the whole issue go into the signed policy.
- **Old builds:** an ordinary continuation of a build that began under the old gate stays there. A takeover or join moves it to the rule for good. So does a continuation that the old gate refuses for a limit, a grant form, a date or unproven independence: the rule then decides that request, with the steps of A3.6 and with all holds (cases 87 and 88 would otherwise stay stuck after the switch).
- **Rollback:** new builds begin under the old gate again. Builds under the rule stay there. If the rule itself is at fault, they are held until Alfred decides, and the list is posted.
- **End:** 7 days after the last crew the old modules are deleted. During that time the old gate gets no new exception.

## C3. Cases

| # | Case | Result |
|---|---|---|
| 3, 24, 48 | A PR contains the commits of an earlier PR that is closed unmerged; that closes later; that is taken in at a later fix | joined at its next fix; the highest step applies |
| 4 | The same work rewritten, no common commit | admitted; one line in the review request |
| 25 | The earlier PR was merged or landed | not joined |
| 26, 43 | Closed while the server was down; closed and reopened unseen; joined and then reopened | joined; not joined; stays joined |
| 42 | The earlier PR closes before admission; between admission and launch; during the run | joined at admission; at launch; at the next fix |
| 16 | Two requests for one review at once | one admitted, one `sibling_active` |
| 27, 28, 46 | From step 3: a worker with the coordinator's name; origin unknown; a detached process or cron job | `not_authorized` each time; steps 1 and 2 are not affected |
| 29 | The coordinator posts through a script that descends from its pane | accepted |
| 30 | More builds on an issue than the limit | all admitted, one notice |
| 22, 47 | Old builds with open rows; switch, crash and rollback in between | unmixed builds continue under their gate |
| 52 | An old program writes a row without a rule value after the switch | the database refuses it |
| 56 | A new build joins a closed old build with two changed fixes, which is reopened and retried | the rule decides: step 3, coordinator needed |
| 76 | Alfred's session posts for another project; Alfred's name without the proof | accepted and stored as Alfred; `not_authorized` |
| 77, 77a | A refused automatic fix is tried three times, with and without an earlier coordinator's round | exactly one task with the review, one stored wait |
| 89 | After the switch the old gate refuses a continuation of an old build because of its age (PR 492); the same build with a live hold | the rule decides, step 2; `held` |

## C4. Done

7 days on all switched crews: 0 refusals that a coordinator had to argue or work around, 0 chains beyond their limit, no commit that adds an exception to `lineage.py`.
