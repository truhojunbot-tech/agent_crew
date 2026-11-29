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

The default merge gate consumes the digest-sealed `script_test.receipt` in the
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

### Publication limitation and fail-closed boundary (PR #1110 review fix)

Receipt validation alone is **not** authority to publish the required success or
merge. The GitHub commit-status API binds only a head, and the implemented
`gh pr merge` path has no atomic tested-base compare-and-swap. Reading the base
again immediately before publication still leaves a race; a deferred coordinator
could also consume that status after the base moves.

Consequently, the default receipt path currently **blocks PASS publication and
automatic merge**, even for a valid matching receipt. Server and CLI re-read the
PR base/head after validation, attempt to replace the head's existing
`crew/independent-review` status with `pending`, and persist the refusal:
`base_changed`, `head_changed`, `receipt_boundary_unavailable`, or (matching
identities) `atomic_base_guard_unavailable`. `invalidation_published=false` means
GitHub did not acknowledge the pending write; local consumers still refuse.
Independent approval remains recorded on the review task and the suite receipt
remains available; no additional suite is launched.

This refusal happens before `leave_to_coordinator` or CI deferral can leave a
success behind. Receipt-mode status consumers and the merge helper reject any
old head-only success, including after a later base movement or failed pending
write. This is a local fail-closed contract, not a claim that an external human
or unrelated GitHub integration cannot bypass it. No live protections are edited.

Restoring safe automatic publication requires an atomic base-aware mechanism
that also protects deferred consumption. That mechanism is not implemented in
this slice. The explicit rollback key retains the previous head-only behavior
and its known base-race limitation; it is not equivalent same-base proof. This
limitation supersedes the earlier rollout description of automatic publication.
