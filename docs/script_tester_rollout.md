# Script tester rollout (#772)

PR #774 adds a provider-free test stage. Existing project state files can still
explicitly select a provider tester, so merging the code alone does not switch
those projects. Changing a project's `state.json` is a separate rollout action;
its server must restart to load the new role mapping.

## Inventory before writing

Run the migration in read-only mode and review **every** project's old and new
tester, including unchanged projects:

Set `test_timeout_s` to at least 1.5 times the measured full suite duration
for each project. Pass `--test-timeout-s` and `--test-command` when planning
and repeat the same options when applying; they are included in the guarded
report hash. Omit either option to leave that state field unchanged.

```bash
PYTHONPATH=src python3 scripts/migrate_script_tester.py \
  --crew-home "$CREW_HOME" > /tmp/script-tester-plan.json
```

The JSON report includes the path, old/new tester, action, state-file digest,
and a report `sha256`. To retain a provider tester intentionally, add
`"tester_provider_opt_in": true` beside an explicit
`"role_agents": {"tester": "gemini", ...}` before generating the report.
Without that opt-in, explicit and legacy provider tester mappings are planned
for migration. Legacy `roles` and `worktrees` stay unchanged for checkout
routing.

After reviewing the complete report, apply **only that exact report**:

```bash
PYTHONPATH=src python3 scripts/migrate_script_tester.py \
  --crew-home "$CREW_HOME" --apply \
  --accept-report-sha256 "$(python3 -c 'import json; print(json.load(open("/tmp/script-tester-plan.json"))["sha256"])')"
```

Apply refuses a stale report hash, writes each changed state file atomically,
and preserves the file mode. Review and coordinate the server restarts
separately. Rollback is to restore the previous state-file tester assignments
and restart, or revert the code.

## Test command environment

The script runs with a small environment: `PATH`, `HOME`, locale, timezone,
temporary directory, a Python user-site path, and `PYTHONPATH` pointing at the
checkout under test. It never inherits `AGENT_CREW_*` or provider credentials
from the dispatcher. A project can add literal non-secret variables through
`state.json.test_env`, for example `{"PROJECT_TEST_FLAG": "1"}`. Keys containing
`TOKEN`, `SECRET`, `PASSWORD`, `API_KEY`, `CREDENTIAL`, `AUTH`, or `PRIVATE_KEY`
are rejected, as are `AGENT_CREW_*` and `PYTHONPATH`. The base-result cache
includes the effective test environment and timeout in its identity.

## Canonical suite receipt (#1100)

On a strict destination (see below) the merge gate consumes the digest-sealed `script_test.receipt` in the
existing test result. Its identity binds head, fetched base, squashed index tree,
effective suite command, normalized allowlisted environment, outcome and counts.
Only the generated checkout prefix in PYTHONPATH is normalized; explicit env
names and values are hashed in sorted order. Publication reconstructs these
inputs without launching pytest. Missing/corrupt receipts, changed inputs and
new failures refuse publication with a typed reason.

Premerge reads the same task database read-only (`AGENT_CREW_PREMERGE_DB`, default
`~/.agent_crew/agent_crew/tasks.db`) and its adjacent `state.json`. A missing or
mismatched receipt reports WAITING with owner `agent_crew script tester`; it does
not post a terminal PASS comment or run a suite. Cron must use the same allowlisted
environment/config as the canonical runner. A changed base invalidates old gate
comments as evidence.

At a 3600-second slot deadline, the runner emits DEFERRED/host_suite_contended,
including the holder. The server persists this observation before one synchronous
resume under the same task and executor binding. The second deadline remains
DEFERRED/needs_human. Neither attempt enters the suite without the lock. Failed
head ids are isolated first; only persistent isolated failures trigger the full
base comparator, whose uncontended result remains cached by base/config identity.

Rollback: set `AGENT_CREW_SUITE_RECEIPT_ROLLBACK=1` in the publisher and premerge
environments. This restores the former structured-PASS publisher and premerge's
own locked suite. It does not restore unlocked deadline launches. Unset the key
to require receipts again. No live environment or cron is changed by this patch.

The seven-day before/after suite-minutes and slot-wait measurement remains an
operator rollout observation; no such improvement is claimed from unit tests.

### Publication boundary: strict destinations only (PR #1110)

Receipt validation alone is not authority to publish the required success or
merge. The commit-status API binds only a head, and `gh pr merge
--match-head-commit` pins only the head. A base can still move between our last
read and the merge. What closes that race is GitHub itself: a branch whose
required status checks are `strict: true` ("require branches to be up to date")
refuses to merge a PR whose head no longer contains the base tip.

The receipt path is therefore used only for a destination whose
`repos/<repo>/branches/<base>/protection/required_status_checks` reports
`strict: true` **and** lists `crew/independent-review`. That is read from the
GitHub API when the server or `crew run` decides how to merge, and read again by
each of the publisher, the status consumer and `merge_pr` at the moment they act.

| Destination at decision time | Behaviour |
|---|---|
| strict + requires `crew/independent-review` | receipt path (below) |
| not strict (`destination_not_strict`) | pre-#1100 head-only path |
| review check not required (`review_check_not_required`) | pre-#1100 head-only path |
| branch unprotected (`destination_unprotected`) | pre-#1100 head-only path |
| read error / unreadable (`protection_read_failed`, `protection_unknown`, `destination_unresolved`) | refuse success publication and merge |

Unknown protection never authorizes a head-only fallback, including when an old
head-only PASS exists or a coordinator consumes it later. Blank required-check
identities are malformed evidence. An unprotected destination requires the API's
typed 404 response with message `Branch not protected`; diagnostic stderr alone
is insufficient. Restore readable, valid protection evidence before retrying.

The typed reason for a head-only fallback or refusal is logged and stored on the
implement task as `receipt_destination`. The head-only path is exactly the
former structured-PASS gate: no receipt, no `--match-head-commit`.

On the receipt path:

1. The receipt must validate against the reconstructed inputs, or publication is
   refused with the typed reason (no suite is launched).
2. Server and CLI re-read the PR base/head after validation. `base_changed`,
   `head_changed` or `receipt_boundary_unavailable` refuse, replace the head's
   `crew/independent-review` status with `pending`
   (`invalidation_published=false` means GitHub did not acknowledge it), and
   persist the refusal.
3. The publisher re-reads identities and protection, then writes `success`.
4. The consumer and `merge_pr` re-read identities and protection again. A
   destination that stopped being strict refuses with `destination_not_strict`
   (the receipt path is not silently downgraded at consume time).
   `merge_pr` merges with `--match-head-commit <tested head>`.
5. A head-only caller (no receipt inputs) on a strict destination is refused
   with `receipt_missing`. This covers a deferred `leave_to_coordinator` merge
   through these helpers; if the base moved, a receipt-bound call refuses with
   `base_changed`, and GitHub's strict check refuses the merge independently.

A merge made outside these helpers (a human, another integration) is bound only
by GitHub's own protection. No branch protection is changed by this patch.

The explicit rollback key still selects the previous head-only behaviour for
every destination; it is not equivalent same-base proof.
