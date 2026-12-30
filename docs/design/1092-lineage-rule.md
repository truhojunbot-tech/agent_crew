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
- **Changed row:** an implement row whose digest before and after differ. **Step:** the number a request is admitted at. A changed row has spent its step.
- **Assessment:** a finished review or test. **Adverse:** a review that requests changes, or a failed test.
- **Takeover:** a new build that declares, with `supersedes`, that it replaces an earlier one.
- **Current build:** a build that no active takeover has replaced. A replaced build is **closed**.
- **Chain:** a build with the builds it declares as predecessors, direct or further back, and the builds that declare it.
- **Head:** the last commit of a PR. **Base:** the branch the PR merges into.

The function reads only what it is given. A fact that is unknown is given as unknown. It never becomes "no".

## A2. Which build a request belongs to

Only these typed fields link: the PR number (`pr_number` or `context.pr_number`), `prev_task_id`, `lineage_root_task_id`, `supersedes` (PR numbers or build ids). Issue number, titles, task text, quoted findings and the age of rows are never read.

1. **Repository.** Every row and request uses the repository of its actual PR. `context.repo` counts only when no PR is known. The same number in two repositories links nothing. If the repository of a named row is unknown, the answer is `held` for missing evidence.
2. **PR number.** A PR can carry several builds, for example when a takeover keeps working on the same PR. The number means the newest builds on it: builds that another build on that PR declares as predecessor are dropped.
   - As a **continuation**, the number must leave exactly one build. If several unrelated builds are left, the answer is `lineage_conflict`, and its action is to submit a takeover that supersedes that PR.
   - In **`supersedes`**, the number means all builds that are left. Their takeovers all count.
3. **`prev_task_id`** links to the build of an implement, review or test row, whatever the verdict or status of that row is. An approved design review is a parent, not a link: several builds may start from it.
4. **`lineage_root_task_id`** may name any row of a build. It means that row's build. Naming a closed build is `lineage_conflict`.
5. **Conflicts.** `lineage_conflict` is the answer when two links lead to different builds, when both PR fields are set and differ, and when a reference leads to another project. Links that form a cycle in stored rows are a defect of the record: also `lineage_conflict`, but the action goes to Alfred. The cycle check comes before any other use of the links, so the answer is the same for a PR number and for `supersedes`.
6. **`unknown_reference`:** the named row or build does not exist.
7. **No link:** a new build at step 0, whatever else happened on the issue.
8. **Joins.** Builds that part C found to share commits are joined. A join combines the holds, the slot and the reservations of all its chains; the highest spent step applies. A join is not a takeover.

### A2.1 New work after an approval

An approval on another PR is a normal link (rule 3), except when the request is the first part of new work. Then the link is dropped and the build starts at step 0. All of these must hold:

- the request has `prev_task_id` and no PR field, no root and no `supersedes`, and never had one that another rule removed;
- the approval was not used by another row;
- it is the only newest finished assessment on the current head of the earlier PR, and it approves that head;
- it carries no hold;
- it is proven that the start of the new branch is not on the earlier PR's branch, is not its head and contains none of its own commits.

Anything unknown keeps the link. The decision is stored with the row. A later refusal on the earlier PR does not change it. A join by commits that is found later still applies.

### A2.2 A repeated `supersedes`

If the request already leads to an existing build and every target is a declared predecessor of that build, `supersedes` is ignored: it is the same takeover, not a new one. One target more than that is `lineage_conflict`.

## A3. Which rows count

1. **Digest.** The diff of a head against its own merge base, without line numbers and without text blob ids, but with whitespace, file modes and binary ids. A clean rebase keeps it. A changed space changes it.
2. **A changed row has spent its step,** also when it failed or was cancelled. An unchanged row has spent nothing.
3. **A row that never started** counts for nothing: no step, no takeover, no slot, no use of a review, finding or design. "Never started" needs proof that no worker was given the row. Without that proof the row is judged like every other.
4. **Unknown digest or end:** `held` for missing evidence, naming the row.
5. **Old rows** (written before the rule) have no stored step. The first implementation is step 0. Each later changed row adds one, at most 6.

## A4. Landing: a merge starts the steps again

1. A landing is a verified merge of this PR with this head into the base branch, directly or through one integration PR that names both. A merge into another branch, an unverified merge and an unknown order give no reset.
2. If two different merged integration PRs name the same PR and the same head, neither counts. Two landings of different heads of one PR are two landings.
3. The landing must be earlier than the request. Later landings never change an earlier answer.
4. It resets the steps of the rows of that build that finished strictly before it. Rows that finished after it keep their steps. A revert changes nothing: it neither restores nor repeats.
5. If the landed build is the newest takeover of its chain, the whole declared chain is finished: closed builds are open for new work again and the count of takeovers starts at zero.
6. A target in `supersedes` is dropped when its current head landed and nothing changed after that. If all targets are dropped and nothing else links, the request is step 0. If something changed after the landing, superseding it is a real takeover.
7. A landing of another build, also of a joined one, resets nothing here. Holds, open slots and reservations always stay.

## A5. The table of steps

The next step is the highest step spent in the current build since its last landing, plus one.

| Step | Who may post | What it must carry |
|---|---|---|
| 0 | anyone | nothing |
| 1, 2 | the crew itself | nothing |
| 3, 4 | the project's coordinator | the newest assessment, and `finding`: what failed and why |
| 5 | the coordinator | the newest assessment, and `design_ref`: an approved design |
| 6 | the coordinator | the newest assessment, `finding`, and a provider family that wrote neither of the last two changed rounds |
| 7 and later | nobody in this build | `rounds_spent`; the way on is a takeover |

- **The newest assessment.** From step 3 on, `prev_task_id` must be the only newest adverse assessment of the required head, and unused.
- **Used once.** A review, a finding and a design each serve one row. They are given back only if that row did no work on the same head, or never started. An assessment that was used and is cited again is refused at every step, also at step 0.
- **A repeated finding.** If step 4 brings the finding of step 3, it is treated as step 5 and needs a design. Any other repeated finding is refused.
- **A valid design** was approved by another provider family than its author, and its text has not changed since.
- **Cause.** `finding` is read from `failure_rca`, or from `technical_extra_round.failure_rca` where the request carries it there.

### A5.1 Takeover

- It starts at step 3 and has steps 3 to 6. Its first changed row spends step 3.
- It needs a coordinator, the newest unused adverse assessment of the head it replaces, a finding, and a design made for this takeover. The design of an earlier step does not count.
- It takes over all builds that its targets name. If those are several unrelated builds, the required head is the one of the build whose assessment the request cites.
- Holds, the slot and all reservations of the chain stay.
- At most two takeovers per chain since its last landing. The third is `takeovers_spent`.
- Until its first row has changed something, a retry must meet the conditions of step 3 again and uses no further takeover.
- So a declared chain has at most 14 charged rounds: 6, then 4 and 4. Joined chains together get no more than 14 either.

### A5.2 One free merge of the base branch

An approved PR that conflicts with its base may be brought up to date without spending a step.

- It must be a continuation of the current build on its open PR, posted by hand, that cites the only newest, unused approval of the current head. Git must show a conflict between that head and the base tip. The request's text proves nothing.
- It is free once for each pair of head and base tip. A changed row uses the pair up, also when it fails. If its result does not contain the base tip, no other head gets a free merge against that tip.
- It needs neither an adverse assessment, a finding, a design nor another family, and it is allowed after step 6. A coordinator, a signature, holds, the slot and prohibited work are checked as at the ordinary next step.
- Free rows count neither as rounds nor as writers. The new head needs its own review and test before the merge.

### A5.3 Automatic fixes

- "Automatic" means a verified server receipt for this task. A field such as `fix_round` proves nothing.
- The limit is the lowest of 2, the crew's setting, the task's contract, the quota rule and an inherited grant. Zero forbids every automatic fix.
- A round or takeover that the coordinator posted covers the first automatic fix directly after it. This replaces only the coordinator and the limit of two, for that one fix. The step, assessment, finding, design, family, signature and all other limits stay. The cover ends with a landing and is not taken from a joined build, a replaced build or a free merge.
- Without cover, from step 3 or above the limit: `round_needs:coordinator`.

### A5.4 Prohibited work and risk

- Work with external impact, irreversible work and excluded capabilities get no step 3 or later, signed or not. A takeover may continue only the internal, reversible part, with a design that confirms the complete separation.
- Risk tier 3 needs from step 3 on a signed decision for exactly this repository, issue, PR, root, assessment, head and task. It is valid for at most 48 hours and once. A signature for another task is refused, and the answer says that this task needs its own.

## A6. Order of the checks

1. Record defects and links (A2), then landings (A4).
2. Holds of the request and of every row in the chain and its joins.
3. The slot: an unfinished row, a row whose workers may still push, a row with missing evidence.
4. Unknown references and a missing risk tier.
5. Takeover count, step, free merge.
6. Prohibited work, automatic limit, coordinator, signature, assessment, finding, design, family.

The first failed check gives the answer. The same facts always give the same answer, in any order of the input rows that keeps the order of admission.

## A7. The eight refusals and the one way on

Each refusal names the code, the row or field that blocks, one action and who does it.

| Code | Action | Who |
|---|---|---|
| `unknown_reference` | Correct the reference and repost | poster; coordinator for an automatic fix |
| `lineage_conflict` | Reconcile the links to one build. Several unrelated builds on one PR: submit a takeover that supersedes the PR. Defect of the record: refer it to Alfred | poster; coordinator for an automatic fix |
| `round_needs:<field>` | Supply the one named field and repost | coordinator |
| `rounds_spent` | Submit a takeover with a new approved design | coordinator |
| `takeovers_spent` | Bring the findings of the last takeover to Alfred for a signed decision | coordinator |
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
| 78a | Two unrelated builds on one PR: (i) continuation; (ii) `supersedes` with the PR; (iii) a third takeover that way; (iv) the closed build named as root | (i) `lineage_conflict`, action: supersede the PR; (ii) step 3, takes over both; (iii) `takeovers_spent`; (iv) `lineage_conflict` | every state needs a way on, and the count stays |
| 78b | A stored cycle on one PR, asked through the PR number and through `supersedes` | `lineage_conflict` as a defect of the record, both times | the same defect, the same answer; no endless loop |
| 79 | A fix whose parent is an approving review, a cancelled test or a test still in the queue; with and without the PR number | next step of its own build | the verdict does not matter for the link at steps 1 and 2 |
| 81 | The root names a review or test row; a row of another repository | the build of that row; `lineage_conflict` | rule A2.4 |
| 87 | One automatic fix is used, the review requests changes, all rows are older than any date the old gate knows (apify-forge PR 492) | step 2 on the same PR | the age of rows plays no part |
| 88 | The review approved, its test never ran, the coordinator posts a fix on the same PR (alpha_engine PR 6351) | step 1 | as 79; from step 3 on the same request gets `round_needs:finding`, because an approval names nothing to fix |

### New work after an approval

| # | Case | Answer | Why |
|---|---|---|---|
| 67 | Parent is the newest approval of an earlier PR, independent start; parent is a refusing review | step 0; same build | A2.1 |
| 68 | A refusal is newer; the approval is for an older head; same PR; common commits; verdict unreadable | same build each time | otherwise an old approval would avoid the count |
| 68a | Start unknown; two newest verdicts at one time; newer failed test; PR only in the context; `supersedes` that was dropped; approval with a hold | same build each time; with the hold: `held` | unknown keeps the link, a hold is never lost |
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
| 57 | An old build with its first implementation and four changed fixes, joined with a build at step 0 | step 5 | A3.5 |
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
| 62a | Two events at the same time; a second carrier in the future; a landing of a joined chain | no reset; earlier answer unchanged; the other chain keeps step, hold and slot | |
| 64 | B took over A and landed: a new request names A; works on A's PR | step 0, twice | the chain is finished |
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
| 61 | A later round repeats the target of its own takeover; with one more target | next step, no new takeover; `lineage_conflict` | A2.2 |
| 61a | The takeover is retried before it changed anything; after | all of step 3 again; assessment of its own head | |

### Free merge

| # | Case | Answer | Why |
|---|---|---|---|
| 9 | Conflict with the base solved on an approved head; on a head without approval | no step spent; step spent | A5.2 |
| 69 | Free merge after step 6; again for the same pair; after the base moved and the new head was approved | admitted; `rounds_spent`; admitted | one for each pair |
| 69a | No coordinator at step 3; a third takeover or a closed build; result without the base tip and a new head; new approval, same pair | `not_authorized`; refused; not free; not free | the exception is only for the merge |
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
| 60 | Every code, every reason for `held` and every fallback | exactly the one action and actor of A7 | |

**Properties.** A generated test runs over all small histories and states: rows of an unrelated build never change the answer; a row that never started or did no work never changes the step; a finished chain never changes the answer of new work; a hold in the chain is never lost; a chain never gets more than 14 charged rounds; every refusal has one action.

---

# Part B: the replay reader

## B1. What it is for

It judges old requests with the new rule and lists every difference. It reads a copy of a crew's database and Git. It writes nothing and changes no admission.

It covers the crews on 8101, 8103, 8105, 8114 and **8109 (apify-forge)**: admitted implement rows and the saved refused commands of the last 30 days.

## B2. Rules

1. **As of the request.** Rows, verdicts, PR numbers, heads and landings are used only as they were known at the time of the request. A later value is never shown as an earlier one.
2. **Unknown stays unknown.** If a missing fact can change the answer, the request is `not available`, with the reason and the row. It is never counted as passed and never as refused. A fact is decisive if the answer differs between its possible values.
3. **All builds of a PR.** The reader keeps every build for each `(repo, PR)`, and gives the rule all of them. A review or test belongs to the build of its `prev_task_id`; only without one to the newest build that the PR had then.
4. **The end of a row** is the time of its result. A cancelled row without an end, without `claimed_at`, `dispatched_at`, `push_at`, `result_posted_at` and `result_commit` never started and ended when it was created. If one of them is set, its end is unknown. If the database lacks one of these columns, it is unknown whether the row started.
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
| B-8 (85) | Cancelled row: none of the five marks; each mark alone; a column missing | never started; end unknown, five times; unknown | |
| B-9 (86) | Approval on another PR and the start only in the work tree's base; relation unknown | new build; this and all later rows of the chain `not available` | |
| B-10 | Request head unknown and decisive; unknown and not decisive | `not available`; answered | |
| B-11 | A PR number, verdict or landing that was written after the request | not used | |
| B-12 | The database after the run | byte for byte as before | read only |
| B-13 (87) | The refused requests of apify-forge PR 492 | step 2 | a crew outside the first four |
| B-14 (88) | The refused fix of alpha_engine PR 6351 | step 1 | |
| B-15 (23) | alpha_engine's four requests of 12-30 | the lineage answer is right for each; what other checks say is reported beside it | |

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
- **A crew may switch when** each of its differences is judged, with 0 wrong refusals and 0 admitted loops, over at least 30 comparable requests that include real refusals. A request that cannot be replayed never counts as passed. If a crew has too few after 7 days, Alfred decides.
- **Order:** alpha_engine, agent_crew, alfred, athena. Alfred approves each switch. Before it, all live holds of the crew are listed, and those that stand for a decision about the whole issue go into the signed policy.
- **Old builds:** an ordinary continuation of a build that began under the old gate stays there. A takeover or join moves it to the rule for good. So does a continuation that the old gate refuses for a limit, a grant form, a date or unproven independence: the rule then decides that request, with the steps of A3.5 and with all holds (cases 87 and 88 would otherwise stay stuck after the switch).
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
