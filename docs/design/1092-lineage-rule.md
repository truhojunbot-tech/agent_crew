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

- **Row:** a stored implement, review, test or design task. **Request:** the task that asks for admission.
- **Build (lineage):** all rows that are connected (A2, rule 2). There is no smaller or larger unit: no old, new, closed or replaced build.
- **Changed row:** an implement row whose digest before and after differ. **Step:** the number a request is admitted at. A changed row has spent its step. **Charged row:** a changed row at step 1 or later that was not a free merge (A5.2).
- **Takeover:** a request that names in `supersedes` what it replaces. It is an event inside a build: the steps start again at 3.
- **Assessment:** a finished review or test. **Adverse:** a review that requests changes, or a failed test.
- **Approval of a head:** the only newest finished review of that head, if it approves and the newest finished test of that head, if there is one, passed. Of several newest tests all must have passed. A passed test alone is never an approval. This one definition is used everywhere.
- **Head:** the last commit of a PR. **Base:** the branch the PR merges into.

The function reads only what it is given. A fact that is unknown is given as unknown. It never becomes "no".

## A2. Which build a request belongs to

Only typed fields link: `lineage_root_task_id`, `prev_task_id`, the PR number (`pr_number` or `context.pr_number`) and `supersedes` (PR numbers or row ids). Issue number, titles, task text, quoted findings and the age of rows are never read.

1. **Repository.** Every row and request uses the repository of its actual PR. `context.repo` counts only when no PR is known. The same number in two repositories links nothing. If the repository of a named row is unknown, the answer is `held` for missing evidence.
2. **Connected rows are one build.** Connected are: all rows on one PR; a row and every row or PR that its typed fields name; builds that part C found to share commits (a join). It works in both directions and through other rows. Neither a landing nor a takeover undoes it. The verdict and status of a named row do not matter. A row connects from its admission on, also if it never started or changed nothing: it then counts for nothing (A3), but its links stay. One exception: an approved design review as `prev_task_id` is a parent, not a link: any number of builds may start from it, and that does not use it up.
3. **All links of a request lead to one build.** If they lead to several, `supersedes` included: `lineage_conflict`. There is no takeover of several builds. To combine two, take over one of them; the other joins when its commits are found in the new head (C1.4). A PR without a stored row is no build and conflicts with nothing.
4. **`lineage_conflict`** is also the answer when both PR fields are set and differ, and when a reference leads to another project.
5. **`unknown_reference`:** the named row or PR does not exist.
6. **No link:** a new build at step 0, whatever else happened on the issue.

**When `supersedes` counts.** A name in it is spent when an earlier changed row of the build carried the same name, also before a landing, or when no changed row it stands for still counts as a step. If all names are spent, the request is an ordinary next round. Otherwise it is a takeover of the whole build. To take over a build once more, the coordinator names its last changed row that still counts as a step.

### A2.1 New work after an approval

An approval on another PR is a normal link (rule 2), except when the request is the first part of new work. Then the link is dropped and the build starts at step 0. All of these must hold:

- the request has `prev_task_id` and no PR field, no root and no `supersedes`;
- the approval was not used by another row;
- it is the approval (A1) of the current head of the earlier PR;
- no row of the earlier PR's build carries a live hold;
- it is proven that the start of the new branch is not on the earlier PR's branch, is not its head and contains none of its own commits that are not in the base.

Anything unknown keeps the link. The decision is stored with the row. A later refusal on the earlier PR does not change it. A join by commits that is found later still applies.

### A2.2 What counts, and until when

Everything is counted over the build. Two events end the count of earlier rows:

- **A changed takeover** replaces every row that was in its build when it was admitted. It does so from the moment it finished. Rows that are joined later were not replaced and count.
- **A landing** (A4) clears what finished strictly before it: (a) the rows on the landed PR; (b) the rows on every closed, unmerged PR that has at least one own commit and whose own commits the landed head all contains; (c) every row that a changed takeover among (a) and (b) had replaced. It clears nothing else.

| What | Rows that no longer count |
|---|---|
| step, writers, automatic fixes, prohibited work | replaced or cleared |
| takeovers, charged rows (each once) | cleared |
| holds, open slots | none: they end only when the hold is cleared or the slot released |
| used findings | none |
| used assessments, used designs | none, and counted over the repository |

A row works on its PR. Without a PR number it is the PR of its branch, otherwise that of the row it continues. If there is none, only a takeover can bring it to a landing.

## A3. Which rows count

1. **Digest.** The diff of a head against its own merge base, without line numbers and without text blob ids, but with whitespace, file modes and binary ids. A clean rebase keeps it. A changed space changes it.
2. **A changed row has spent its step,** also when it failed or was cancelled. An unchanged row has spent nothing.
3. **A row that never started** counts for nothing: no step, no takeover, no slot, no use of a review, finding or design. "Never started" needs proof that no worker was given the row. Without that proof the row is judged like every other.
4. **Commits come from the recorded fields and the branch only:** the stored heads, `commit`, `commit_sha`, `result_commit` and what Git shows on the branch. A word in a summary, a finding or an error text that looks like a commit is never one.
5. **Unknown digest or end** of a row that is not proven never started: `held` for missing evidence, naming the row.
6. **Old rows** (written before the rule) have no stored step. The first implementation is step 0. Each later changed row adds one, at most 6. An old row with `supersedes` is a takeover like any other.

## A4. Landing: a merge starts the steps again

1. A landing is a verified merge of this PR with this head into the base branch, directly or through one integration PR that names both. A merge into another branch, an unverified merge and an unknown order give no reset.
2. If two different merged integration PRs name the same PR and the same head, neither counts. Two landings of different heads of one PR are two landings.
3. The landing must be earlier than the request. Later landings never change an earlier answer.
4. What a landing clears is in A2.2. Rows on the landed PR that finished after it, and rows on another PR that A2.2 does not name, still count. A revert neither restores nor repeats anything.

## A5. The table of steps

The next step is the highest spent step that counts (A2.2), plus one, or 0 if none counts. A takeover is always step 3.

| Step | Who may post | What it must carry |
|---|---|---|
| 0 | anyone | nothing |
| 1, 2 | the crew itself | nothing |
| 3, 4 | the project's coordinator | the newest assessment, and `finding`: what failed and why |
| 5 | the coordinator | the newest assessment, and `design_ref`: an approved design |
| 6 | the coordinator | the newest assessment, `finding`, and a provider family that wrote neither of the last two changed rounds |
| 7 and later | nobody | `rounds_spent`; the way on is a takeover |

- **The newest assessment.** From step 3 on, `prev_task_id` must be unused and the only newest adverse assessment of the current head of its PR. A changed row on that PR must still count as a step (A2.2), so the review of a replaced PR is no longer accepted.
- **Used once.** A review or test cited as assessment, a finding and a `design_ref` each serve one row, as far as A2.2 says. They are given back only if that row did no work on the same head, or never started. One that was used and is cited again is refused at every step, also at step 0.
- **Writers.** Step 6 looks at the last two changed rounds, or at the one there is; free merges are left out. If the family of one of them is unknown: `held` for missing evidence.
- **A repeated finding.** This is looked at before "used once". If step 4 brings the finding of step 3, the request becomes step 5: it needs a design and an unused assessment, and the finding is not judged again. Any other used finding is refused, also the same one a third time.
- **A valid design** was approved by another provider family than its author, and its text has not changed since.
- **Cause.** `finding` is read from `failure_rca`, or from `technical_extra_round.failure_rca` where the request carries it there.

### A5.1 Takeover

- It is step 3. Steps 4 to 6 follow as usual.
- It needs a coordinator, the newest unused adverse assessment, a finding, and a design made for this takeover. The design of an earlier step does not count.
- It counts, and replaces, once its row has changed something. Until then nothing has changed, and a retry is the same request again under the same conditions.
- At most two takeovers count at one time. The third is `takeovers_spent`.
- **The cap of 14.** When 14 or more charged rows count, every further charged round and every takeover is `takeovers_spent`. A join can bring more than 14 together. Nothing is undone then, and nothing is added. A free merge stays possible.

### A5.2 One free merge of the base branch

An approved PR that conflicts with its base may be brought up to date without spending a step.

- It must work on an open PR with a row that still counts as a step (A2.2), be posted by hand, cite the unused approval (A1) of the current head, and not be a takeover. Git must show a conflict between that head and the base tip. The request's text proves nothing.
- It is free once in the build for each pair of head and base tip. A changed row uses the pair up, also when it fails. If its result does not contain the base tip, no other head gets a free merge against that tip.
- It needs neither an adverse assessment, a finding, a design nor another family, and it is allowed after step 6. A coordinator, a signature, holds, the slot and prohibited work are checked as at the ordinary next step.
- Free rows count neither as rounds nor as writers. The new head needs its own review and test before the merge.

### A5.3 Automatic fixes

- "Automatic" means a verified server receipt for this task. A field such as `fix_round` proves nothing.
- The limit is the lowest of 2, the crew's setting, the task's contract, the quota rule and an inherited grant. Zero forbids every automatic fix. Changed automatic rows count against it (A2.2). A row that did no work neither counts nor uses up the cover below.
- A round or takeover that the coordinator posted covers the first automatic fix directly after it. This replaces only the coordinator and the limit of two, for that one fix. The step, assessment, finding, design, family, signature and all other limits stay. "Directly after it" means: the fix cites the assessment of the head that this round left. The cover ends with a landing or a free merge, and a free merge gives none.
- Without cover, from step 3 or above the limit: `round_needs:coordinator`.

### A5.4 Prohibited work and risk

- Work with external impact, irreversible work and excluded capabilities get no step 3 or later, signed or not. A takeover may continue only the internal, reversible part, with a design that confirms the complete separation. A mark on any row that counts for it (A2.2) decides; leaving it out of the request changes nothing.
- The risk tier is asked for from step 3 on; if it is missing: `round_needs:risk`. Tier 3 needs from step 3 on a signed decision for exactly this repository, issue, PR, root, assessment, head and task. It is valid for at most 48 hours and once. A signature for another task is refused, and the answer says that this task needs its own.

## A6. Order of the checks

1. Connect the rows (A2). Then apply takeovers and landings in the order in which they finished (A2.2).
2. Holds of the request and of every row in the build, or in the builds if the links lead to several.
3. The slot, over the same rows: an unfinished row, a row whose workers may still push, a row with missing evidence.
4. Unknown references and conflicts.
5. Free merge, takeover count, cap of 14, step.
6. Prohibited work, risk tier, automatic limit, coordinator, signature, assessment, finding, design, family.

The first failed check gives the answer. The same facts always give the same answer, in any order of the input rows that keeps the order of admission.

## A7. The eight refusals and the one way on

Each refusal names the code, the row or field that blocks, one action and who does it.

| Code | Action | Who |
|---|---|---|
| `unknown_reference` | Correct the reference and repost | poster; coordinator for an automatic fix |
| `lineage_conflict` | Correct the link that is wrong. If all these builds are meant: name only one of them | poster; coordinator for an automatic fix |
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
| 78 | A takeover works on the PR of what it replaces and is refused in review; the same with a takeover of that takeover | next step after the last takeover | one PR, one build |
| 78a | Two pieces of work meet on one PR, at steps 2 and 4: (i) next round; (ii) `supersedes` with the PR; (iii) two more takeovers, each naming the last changed row; (iv) the first row of all as root | (i) step 5; (ii) step 3; (iii) step 3, then `takeovers_spent`; (iv) next step | the PR connects them, no choice is needed |
| 93 | On the PR of case 78a, a review without `prev_task_id` is cited; the rows in the other order; the same on an open PR that never had an implement row | next step of the build, twice; step 0 | the review is on the PR, so it is in the build |
| 94 | B on PR 200 replaced A on PR 100. A request names PR 100; A's last row as parent; `supersedes` with PR 100; B's own next round still carries `supersedes` with PR 100 | the next step is the one after B, four times; as B is at step 3 or later, the request with A's last row as parent is refused as `round_needs:finding` | one build with one count; the name is spent |
| 95 | An open PR without a stored row; with `supersedes` instead; a PR number that does not exist | step 0; step 0; `unknown_reference` | |
| 96 | A takeover on the PR of its target, with PR number, `supersedes` and the target's review; its retry with the same fields before it changed anything; the retry without `supersedes` | step 3; step 3; ordinary next step, after step 6 `rounds_spent` | |
| 78c | A cycle in the stored links, in this build; in another build | ordinary answer; no effect | connection has no direction, so a cycle changes nothing |
| 99 | Parent in one build, PR number in another; the same with both named in `supersedes`; with one of them named | `lineage_conflict` naming both, three times | A2, rule 3 |
| 99a | Row U never started, or changed nothing, and names A as root; R names U as root and works on PR 200. While R runs, a request on A's PR; after R changed, a request on PR 200; the same with a live hold on A; U and another inert row name each other | `sibling_active`; next step after R; `held`; ordinary answer | a link stays, whatever the row did |
| 79 | A fix whose parent is an approving review, a cancelled test or a test still in the queue; with and without the PR number | next step of its own build | the verdict does not matter for the link at steps 1 and 2 |
| 81 | The root names a review or test row; a row of another repository | the build of that row; `lineage_conflict` | A2, rules 2 and 4 |
| 87 | One automatic fix is used, the review requests changes, all rows are older than any date the old gate knows (apify-forge PR 492) | step 2 on the same PR | the age of rows plays no part |
| 88 | The review approved, its test never ran, the coordinator posts a fix on the same PR (alpha_engine PR 6351) | step 1 | as 79; from step 3 on the same request gets `round_needs:finding`, because an approval names nothing to fix |

### New work after an approval

| # | Case | Answer | Why |
|---|---|---|---|
| 67 | Parent is the newest approval of an earlier PR, independent start; parent is a refusing review | step 0; same build | A2.1 |
| 67a | On the parent's head: review approves, then the test passes; review approves, then the test fails; review refuses, then the test passes and is the parent; two newest reviews at one time | step 0; same build, three times | one definition of approval |
| 68 | A refusal is newer; the approval is for an older head; same PR; common commits; verdict unreadable | same build each time | otherwise an old approval would avoid the count |
| 68a | Start unknown; two newest verdicts at one time; newer failed test; PR only in the context; the approval, or an older row of its build, with a live hold | same build each time; with the hold: `held`, twice | unknown keeps the link, a hold is never lost |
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
| 84a | A row with a live hold never started: a fix on its PR; a takeover of that PR | `held`, twice | a hold is never lost |
| 84c | A landed and changed once since, `supersedes` names a row from before the landing | step 1 | the name is spent |
| 84 | A round is cancelled and never started; ten times; the same row started; the same without proof; a takeover that never started | review and finding free, step unchanged; the same; judged like every row, twice; no takeover used | no worker, no use |

### Landing

| # | Case | Answer | Why |
|---|---|---|---|
| 10 | Landed through an integration PR, then a follow-up | step 0 | A4.1 |
| 11 | Two different merged integration PRs name the same PR and head | no reset | ambiguous |
| 11a | A PR lands head 1 through carrier 100, later head 2 through carrier 101 | both are landings; after each the next request is step 0 | different heads do not contradict |
| 12 | Merged, reverted, then a fix | step counted from the landing | a revert restores nothing |
| 37 | One squash merges two PRs and names both heads | both landed | |
| 38, 63 | Merge into staging; staging merged into the base later; landing not verified | not landed; landed; not landed | |
| 39 | A round finished after the landing; it is a takeover on another PR and the build has 10 charged rows on a third | its step stays; those 10 still count, until the takeover itself lands | A4.4 |
| 39a | PR 200 holds all own commits of PR 100, which is closed unmerged at step 5, and lands; a follow-up on PR 200; the same with one commit of PR 100 missing | step 0; next step | that work has landed |
| 39b | PR 100 landed with a merge commit; new work from the base cites its approval | step 0, a new build | its commits are in the base |
| 39c | B on PR 200 replaced A at its cap on PR 100; PR 200 is closed unmerged; PR 300 holds all its own commits and lands: a follow-up on A's PR; the same after A got one more changed row, which finished after the landing; the same where PR 200 was reset to the base and has no own commit | step 0; that row's step plus one; next step after B | the landing reaches what a contained takeover had replaced |
| 62 | `supersedes` a target that landed before the request; one second after it | step 0; step 3 | a name without a counting step is spent |
| 62a | Two events at the same time; a second carrier in the future; a landing of a joined PR | no reset; earlier answer unchanged; the rows on the other PR keep step, hold and slot | |
| 64 | A spent step 6, B took over and landed: a new request names A as root; works on A's PR; the same with A and B on one PR; the same while a row of A carries a live hold | step 0, three times; `held` | the landing cleared both, holds stay |
| 64a | As 64, and after the landing A is joined with an unrelated build C at step 4 | step 5 | the landing cleared nothing of C |
| 64b | After B's landing, the request supersedes A and nothing changed since | step 0 | nothing is left to replace |
| 64d | As 64b, but a row of A carries a live hold | `held` | |
| 64e | B replaced A and has not landed; A's PR is merged; a request supersedes A; names A as root; B's next round | next step after B, three times | B's rows are on another PR |
| 64f | Two pieces of work on one open PR, which lands; a request names the PR; after a change and a refusal: the next round; or `supersedes` with the PR and a new design; then its next fix | step 0; step 1; step 3; step 4 | |
| 64c | After B's landing, A's and B's PRs each get new fixes, 14 together, then one more on A | `takeovers_spent` | one build |
| 65 | As 64, but A changed after the landing, and the request supersedes A's last changed row; an automatic fix after the landing still carries B's old `supersedes` | without a design `round_needs:design_ref`; complete: step 3, takeover 1; ordinary next step | that work never landed; an old name is spent |
| 64h | After B's landing: B's PR gets two takeovers, then a request supersedes A's last changed row; instead, a row of B gets a live hold and A asks for a fix; the same when A and C, joined before, were both replaced by B and the hold is on C; the same along A, B, D with the hold on D | `takeovers_spent`; `held`, three times | connection reaches in both directions |
| 65a | As 65, then a second and a third takeover | the third is `takeovers_spent` | count since the finish |
| 68c | After a landing the request cites a review that was already used | `round_needs:finding` | used once, at every step. The way on is a request without that link |

### Steps and takeovers

| # | Case | Answer | Why |
|---|---|---|---|
| 2 | Takeover with the old step-5 design; with a new design and the newest assessment | `round_needs:design_ref`; step 3 | A5.1 |
| 6, 66 | Third takeover without a landing | `takeovers_spent` | |
| 21, 44 | Design approved by its author's own family; text edited after the approval | `round_needs:design_ref`, twice | |
| 32 | Step 4 brings the finding of step 3; with a design and a new assessment; then the next with a new finding; the next with the same finding a third time | `round_needs:design_ref`; step 5; step 6; `round_needs:finding` | the same cause twice means the design is wrong |
| 33 | Step 3 with a review of an older head | `round_needs:finding`, names the current one | |
| 45 | Step 6 and no allowed family | `round_needs:family`, Alfred's decision | |
| 55 | First changed row of a takeover, then its next fix | step 3 spent; step 4 | the replaced steps no longer count |
| 61 | A later round repeats the target of its own takeover; with a row of another build beside it | next step, no new takeover; `lineage_conflict` | the first name is spent |
| 91 | Two unrelated builds spend steps 1 to 6 each and are then joined; a takeover; its next fix; a third charged round | step 3; step 4; `takeovers_spent` | 12 + 2 = 14, counted together |
| 91a | The join is found when 16 rows already count; a free merge there; one of the two PRs lands | `takeovers_spent`; admitted; only the rows on that PR stop counting | a late join adds nothing |
| 91b | The joined builds share an earlier row | that row counts once | |
| 91c | A joined with B0, B1 replaced B0, C joined with B1; together 14 charged rows; C asks for a fix; the same with a live hold on A | `takeovers_spent`; `held` | connected through other rows |
| 91d | A takeover of A is admitted while A is joined with C at step 6; instead, its first commits join it with C at step 4 or 6, found at its next fix | step 3, C is replaced too; step 5; `rounds_spent` | what was not replaced counts |
| 92 | Two builds start from one approved design review; each later cites it as `design_ref` | both step 0; the first is admitted, the second `round_needs:design_ref` | a parent is no use |
| 61a | The takeover is retried before it changed anything; the next round after it did, with a review of the replaced PR | all of step 3 again; `round_needs:finding` | |

### Free merge

| # | Case | Answer | Why |
|---|---|---|---|
| 9 | Conflict with the base solved on an approved head; on a head without approval | no step spent; step spent | A5.2 |
| 69 | Free merge after step 6; again for the same pair; after the base moved and the new head was approved | admitted; `rounds_spent`; admitted | one for each pair |
| 69a | No coordinator at step 3; a third takeover; an approved PR that a takeover on another PR replaced; result without the base tip and a new head; new approval, same pair | `not_authorized`; `takeovers_spent`; ordinary table; not free; not free | the exception is only for the merge |
| 69b | A takeover request on an approved PR in conflict with its base, no takeover so far; review approves and the test fails, then a free merge | `round_needs:finding`; ordinary table | a takeover is never free; no approval |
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
| 58a | The first row was marked as prohibited work: step 3 of the same build without the mark; the separated takeover, then its step 4; the marked row landed, then an unmarked step 3 | `held`; step 3, step 4; step 3 | the mark stays until its work is replaced or has landed |
| 58b | A takeover without the mark whose design confirms no separation; its retry before a change, with such a design; a separated takeover joined later to another marked build | `held`, three times | A2.2 |
| 97 | No risk tier: at steps 0 to 2; at step 3 | admitted; `round_needs:risk` | asked for where it decides |
| 98 | Step 6, the family of one of the last two changed rounds is unknown | `held` | |
| 60 | Every code, every reason for `held` and every fallback | exactly the one action and actor of A7 | |

**Properties.** A generated test runs over all small histories and states: a row of an unrelated build never changes the answer, unless it used the same assessment or design; a row that did no work never spends a step; a cleared row adds no step, charged row or takeover to new work; connecting two builds never lowers a count; a hold in the build is never lost; a row that never started changes no answer except through its links and its holds; no charged row is admitted while 14 or more count together; every refusal has one action.

---

# Part B: the replay reader

## B1. What it is for

It judges old requests with the new rule and lists every difference. It reads a copy of a crew's database and Git. It writes nothing and changes no admission.

It covers the crews on 8101, 8103, 8105, 8114 and **8109 (apify-forge)**: admitted implement rows and the saved refused commands of the last 30 days.

## B2. Rules

1. **As of the request.** Rows, verdicts, PR numbers, heads and landings are used only as they were known at the time of the request. A later value is never shown as an earlier one.
2. **Unknown stays unknown.** If a missing fact can change the answer, the request is `not available`, with the reason and the row. It is never counted as passed and never as refused. A fact is decisive if the answer differs between its possible values. This also covers facts for which the live rule answers `held` for missing evidence: in the replay that is `not available`, not a refusal.
3. **Connections** are those known at the time of the request. Rows on one PR are connected from the moment the later one had that PR number.
4. **The end of a row** is `result_posted_at`. A cancelled row without it, without `claimed_at` and `dispatched_at`, with `push_at` 0 and without `result_commit` in its context never started; it ended when it was created. If one of these four is set and `result_posted_at` is not, its end is unknown.
5. **Poster.** Automatic needs exactly one matching server receipt. Hand-posted needs the proof of the poster's session. Neither: unknown. That holds for the row itself and for every row before it that decides the answer.
6. **Landings.** Ambiguity (case 11) is judged for each actually landed head first. Only then is the landing extended to the crew's own head, if Git shows that this head is an ancestor of the landed one. An extended landing never makes another landing ambiguous. Unknown ancestry: no landing, and rule 2 applies.
7. **Start of new work** (A2.1) is the head at admission, otherwise the recorded base of the work tree. If the relation to the earlier PR stays unknown and decides the answer, this row and every later row of either build are `not available`.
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
| B-6 (78a) | Two pieces of work post on one PR, then the next round; then `supersedes` | highest step plus one; step 3 | no row may disappear |
| B-7 (78) | A takeover works on the PR of its target; a row of the target finishes late | the row was replaced; the next round is the takeover's | |
| B-8 (85) | Cancelled row: none of the five marks; `result_posted_at` alone; each of the other four alone | never started; started, end known; end unknown, four times | |
| B-18 | A decisive digest, end or family is missing in an old row | `not available`, names the row; never "newly refused" | the past cannot supply it |
| B-9 (86) | Approval on another PR and the start only in the work tree's base; relation unknown | new build; this and all later rows of either build `not available` | |
| B-10 | Request head unknown and decisive; unknown and not decisive | `not available`; answered | |
| B-11 | A PR number, verdict or landing that was written after the request | not used | |
| B-12 | The database after the run | byte for byte as before | read only |
| B-13 (87) | The refused requests of apify-forge PR 492 | step 2 | a crew outside the first four |
| B-14 (88) | The refused fix of alpha_engine PR 6351 | step 1 | |
| B-19 (79) | alpha_engine `fix-test-review-impl-4810-renum-tbit-r0-r0-rt1-r1` (PR 6352, parent is its own passed test, a failed review of another PR on the same umbrella issue) | next step of its own build; no GitHub read for another PR of the issue | the issue number links nothing |
| B-16 (90) | The stopped row of athena PR 1757 with a comment number in its summary; the same row with another commit in `result_commit` | no work; changed row | text is not read for commits |
| B-17 (93) | A row got its PR number only after the request, and that number connects two builds | not connected in this answer; connected in later ones | as of the request |

The 42 rows that were judged on #1092, and `root-athena1481-xdp-orphan-cx`, are mapped to these cases in the pull request, row by row. `athena1538-3src-search-cx` stays refused: `round_needs:finding` (case 68c).

---

# Part C: around the rule

This part is built after A and B are merged. It refuses nothing until a crew is switched.

## C1. Content

1. **Facts are stored** in the same transaction as the result: repository, PR, base and tip, merge base, heads and digests before and after, provider family that ran, proof that a worker started, end and settlement. The step, the build, the split of A2.1, the free pair and the cover are stored at admission.
2. **Every real refusal is stored** with the full request and its facts, so that it can be replayed.
3. **Proof of the coordinator.** The server follows the process that opened the connection up through its parents. A worker pane among them: `not_authorized`. The pane of the coordinator that the governance map names for this project (#1558): accepted, stored with pid and pane. Any other pane, also Alfred's for a project that is not Alfred's: refused from step 3 on, with the answer to post from the coordinator's session. A name in a field proves nothing.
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
| 56 | A new build joins an old build with two changed fixes, whose PR was closed, is reopened and retried | the rule decides: step 3, coordinator needed |
| 76 | Alfred's session posts for another project; the coordinator's name without the proof | `not_authorized`, twice |
| 77, 77a | A refused automatic fix is tried three times, with and without an earlier coordinator's round | exactly one task with the review, one stored wait |
| 89 | After the switch the old gate refuses a continuation of an old build because of its age (PR 492); the same build with a live hold | the rule decides, step 2; `held` |

## C4. Done

7 days on all switched crews: 0 refusals that a coordinator had to argue or work around, 0 builds beyond their limit, no commit that adds an exception to `lineage.py`.
