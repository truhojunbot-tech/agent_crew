# #1495 case 4: landed-root check by git containment (PR 1503, terminal design round)

Requesting ChatGPT design review of this whole file before the implement round.

Decision: D-17983-DR-0bdfd8dafa3c6208 (alfred#51 c8168008314). Finding: agent_crew#1503 review 8167917403 (r5 at 2ca4813c). Proposal: agent_crew#1503 c8167980399.

## Problem

Three rounds refused the same collector. Each round chose which recorded fields of a row name a commit by a hand-kept list of key names (_COMMIT_KEYS, then _RESULT_HEAD_KEYS). Each writer field missing from the list is a hole. r5 found script_test.head_sha in the stored result and outbox: a tested head outside the merge passed.

## Rule (no list of key names, neither include nor exclude)

1. Walk every stored record of the row: context, result, result_artifact, every outbox record, nested objects, lists and JSON text. Table columns the crew writes itself (claim_build_commit) are not records.
2. Every value that is, as a whole, a 40-hex string is looked up in git. A tree is skipped. A commit must be contained in the merged head. Anything git does not know refuses and names the path. base_sha needs no exception: it is contained too.
3. No "two different SHAs refuse" rule: containment decides alone, so a tested head outside the merge refuses whatever the dispatch pin says. A known commit field that is present but malformed or short still refuses unless it resolves today.
4. A row that never ran stays skipped (condition 4 of alfred#51 c8166270055). A setup that did not run adds no result head.
5. The same function runs in prefetch and in the write transaction. _RESULT_HEAD_KEYS, _COMMIT_KEYS and the key-inventory test are deleted.

## Tests

6. Rows made through the real submit_result, script tester and pipeline writers; an uncontained commit is put at EVERY 40-hex path found in them, one at a time; each must refuse. Plus the six cases of review 8167917403.
7. alfred#561 replay stays 17 of 17. If a row refuses, report the row and path on the PR; do not add a name.

## Measured

Live alfred DB, read-only: 53 rows with 561 in the id (context, results, outbox). Every 40-hex value is a commit or a tree, 0 unknown; every base_sha is contained.

## Failure cases

- any include or exclude list of key names remains: fail.
- a commit at any stored path outside the merged head passes: fail.
- a 40-hex value unknown to git passes: fail.
- prefetch and write transaction use different collectors: fail.
- a never-run row blocks a landed root: fail.

## Out of scope

If this round is refused, case 4 leaves the build and PR 1503 is closed.
