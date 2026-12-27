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

Before collection or suite launch, the script tester looks in the project's
`tasks.db` for a completed crew script run with a valid PASS receipt matching
all five inputs. On a match, the new row records the original counts and
`script_test.reused_receipt` with the source task ID and digest. CI checks and
the independent review gate still run for the current task. Set
`AGENT_CREW_SUITE_RECEIPT_REUSE=0` on the dispatcher to run each suite again.
This flag leaves the base cache and publication rules unchanged.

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

### Operator-only targeted post-review tests (#1147)

A host operator can set `{"full_suite": false}` in the existing
`~/.agent_crew/<project>/test_scope.json` (or the corresponding `AGENT_CREW_BASE`
location). The script stage then runs whole-suite pytest collection followed by
changed test files and tests attributed to changed Python modules. Imports match
every dotted module suffix, including bare stems; literal filename/stem references
also match path loaders. Every changed non-test Python file must have at least one
attributed test, or the configured full command runs with
`scope=full_suite reason=unmapped_change:<paths>` in the summary. Economics stores
`effective_test_scope=full_suite` and `scope_fallback=unmapped_change:<paths>`. The
script record also retains per-source attributions and non-Python changes. Both
old and new paths participate in rename selection. Files and their deterministic
SHA-256 selection hash are stored in the script record and attribution economics
row (`selected_test_files` is JSON text; `selection_hash` is the digest).

Queue protocol version 12 adds the nullable `selected_test_files`,
`selection_hash`, and `scope_fallback` attribution columns. Queue initialization
migrates version-11 databases additively and idempotently; existing rows retain
NULL (unknown) selection evidence. CLI and server versions must match before
the CLI writes a served database, so upgrade them together.

Only `load_scope` provenance `operator` authorizes this reduction. Environment,
repository, ingress context and CEA scope requests cannot reduce the script run.
Absent an operator file, the configured command still runs in full. Unsupported
command syntax, unreadable import scans, or shared pytest/dependency configuration
changes also keep the full command. Supported commands are direct pytest launches
with explicit file/directory roots and common non-selecting options. Without
explicit roots the import scan covers the checkout, while pytest collection uses
its existing discovery configuration.

Integration/union PR branch, title or label markers and integration task flags
force a full run. PR metadata lookup failure also keeps full scope. These markers
only increase scope. The sibling integration workflow should supply a consistent
integration marker. Whole-suite collection errors fail before any base waiver;
zero selection with only non-Python/test changes returns INCOMPLETE/no_selected_tests
after collection, never PASSED. Non-Python changes alone do not force full scope.
Failures use exactly the same full command or file selection on base; missing new files
on base cannot supply waiver evidence. Isolated flaky reruns still use exact
node IDs. Collection shares the head timeout budget, and host load/slot admission
and worker limits still apply.

The full merge-window gate is unchanged. In particular, a targeted command's
receipt does not satisfy a receipt gate expecting the configured full command.
Delete the operator file to roll back. No Athena configuration, live dispatcher,
or merge gate is changed by this implementation.

Rollout evidence remains an operator/coordinator action: on Athena 8114, retain
the first ten post-review script records and attribution rows, verify a
single-module PR completes under ten minutes, and compare their median elapsed
runtime with the preceding seven days. Report collection and selected execution
times separately where useful, and keep zero-selection runs distinct. Local
regression tests do not establish these live latency acceptance measurements.

## Integration batching (#1229)

`AGENT_CREW_AUTO_BATCH` is a typed boolean (`true`/`1`, `false`/`0`), default
**OFF**; invalid values disable batching. Enable only for the `agent_crew`
project after reviewing the offline fixtures and rollout evidence. No live
configuration is changed by this implementation.

At the first host-slot acquisition, the executor may group its own unstarted
suite with up to seven pending tests in the same repository and project. Each
requires an accepted independent approval bound to the exact PR, SHA, admission
scope and accepted author artifact. The real builder is admitted, claimed and
started before any checkout, merge or remote mutation. It retains the original
lineage, strongest risk/authority scope and existing round limits. The builder
fetches current main, merges exact objects in a detached worktree with rerere
disabled, aborts conflicts and verifies ancestry. It publishes an
`Integration-of: #N@sha ...` PR with `Refs` references. The accepted producer
result enters the normal ChatGPT review → script test → receipt-bound merge
cascade. Ambiguous publication is reconciled against exact remote PR metadata;
an interrupted producer is held without manufacturing completion or a new root.

While review is pending, constituent tests remain recoverable pending rows with
an `integration_review` deferral. Only an actual admitted union test with an
accepted union approval invokes #1148 supersession, limited to exact source IDs.
The lock owner requeues only its own unstarted attempt; status/head compare-and-set
checks preserve other executors. The existing script drain recovers cancelled,
refused or missing reviews/tests, and abandons a handoff after ten minutes if no
replacement test exists. Late abandoned reviews cannot enqueue another suite.
Partial supersession is reconciled using the real union test. Original test IDs,
producer identity and batch events remain in tasks.db.

Only a pinned suite's actual new-test failure permits one diagnostic isolation:
the last merged constituent is omitted and the rest enter a fresh admitted union
review and suite within the same lineage and round limits. This is **not evidence
that the omitted PR caused the failure**. Infrastructure errors, timeouts,
authority holds and review failures retain ordinary recovery and do not spend
isolation. Notifications identify exact source test IDs to recover/re-enqueue.
Conflicting constituents keep their original tests.

The union merge uses a merge commit and requires a pinned suite receipt; legacy
receipt rollback cannot auto-merge a batch. Closure requires the accepted review,
validated receipt, exact actual merged union head and ancestry of every member
through the merge commit into current main. A generic merged status or completed
merge operation cannot authorize closure. Changed constituent heads remain open;
ambiguous close responses are read back, and a head moved during close triggers
a guarded reopen and recovery notice.

Rollout acceptance requires a separate 48-hour observation of tasks.db lock
acquisitions and P1 wait percentiles. Local fixtures cannot establish the
requested p90 ≤ 60 minutes or the 48-hour no-separate-suites criterion. Keep the
flag off until the coordinator elects to collect that evidence.
