# Test scope — what the tester runs (#272)

The tester role used to run the full test suite for every project,
unconditionally. CI already runs the full suite on the PR, so that was a second
copy of the same work on a shared developer host. alpha_engine#5541 measured
the cost: **load 30.29 on 16 cores, 1 GB free, a dev job queued 45+ minutes**,
with two `make test` runs starting 69 s apart in the same worktree.

Two things changed.

## 1. Scope is configuration, and the default is targeted

The tester is now told to run the tests the diff needs plus cross-cutting
guards, and **not** the full suite. This is not conditional on any project
name — a per-project config decides, and a project that configures nothing gets
the targeted default. Full-suite is opt-**in**.

Resolution order, most authoritative first:

| # | source | when to use it |
|---|--------|----------------|
| 1 | `AGENT_CREW_TEST_SCOPE` — inline JSON, or a path to a JSON file | one-off, or a host-wide emergency clamp |
| 2 | `~/.agent_crew/<project>/test_scope.json` | operator override; **outranks the repo on purpose**, so turning the scope down under load never needs a commit to the repo whose tests are the problem |
| 3 | `<worktree>/.agent_crew/test_scope.json` | the project's own answer, versioned with the code it describes |
| 4 | built-in default | targeted, no full suite |

### Schema

```json
{
  "full_suite": false,
  "targeted": ["python3 -m pytest {paths} -q"],
  "guards":   ["ruff check .", "python3 -m pytest tests/contract -q"],
  "full":     ["make test"]
}
```

- **`targeted`** — how to run tests for the files the diff touched. `{paths}`
  is substituted by the tester from `git diff --name-only origin/main...HEAD`.
  Omit it and the tester derives the targeting itself.
- **`guards`** — cross-cutting checks that run whatever the diff touched.
  Contract tests, lint, typecheck: the things targeted tests structurally
  cannot catch. Omit and the tester runs the project's lint once.
- **`full`** — used only when `full_suite` is true.
- **`full_suite`** — set `true` for a project whose CI does *not* cover the
  suite, or where the tester's run is the only one.

### `post_review_test` — operator file only (#1329)

`"post_review_test": "batch"` in `~/.agent_crew/<project>/test_scope.json` stops
the automatic test row after an approved review, for projects that test a whole
batch before landing. The review gets an `awaiting_batch` event instead. That
event never means tested. PRs still open at that head after 24 h are listed in
one notice. Rows already pending are listed once and not cancelled; a test row
enqueued by hand is admitted as always.

The default is `"row"`. The key is ignored in the repo's own file, and a missing,
unreadable or invalid value means `"row"`. It is not part of the scope: it never
changes which tests run.

A malformed file is logged and ignored rather than fatal — a tester that cannot
start is worse than one running slightly the wrong commands — but the warning
names the file, so an override that is not in effect does not look like one
that is.

### The tester must say what it ran

The prompt requires the `summary` to name the scope and the commands. Without
that, a targeted pass and a full pass produce the same result shape and nobody
can tell whether any of this took effect. The tester may still decide a diff
needs the full suite and run it — but not silently.

## 1b. What gets recorded about it (#278)

The scope the tester ran under is durable structured telemetry, not only a
sentence in its `summary`. After #272 two tasks with the same `task_type`,
role, provider, project and context can cost very differently, so the treatment
has to be machine-joinable or a cohort cannot be built at all.

On `task_attribution`, joining by `task_id` alongside `context_id`:

| column | values |
|---|---|
| `effective_test_scope` | `targeted` \| `full_suite` — what was **used**, never what was requested |
| `test_scope_source` | `builtin` \| `env` \| `operator` \| `repo` |
| `test_scope_hash` | 16-hex digest of the effective config |
| `lock_wait_seconds` | scheduler delay from test-stage lock contention |
| `lock_defer_count` | how many dispatch attempts were deferred |

And two lifecycle events in `context_events.jsonl`: `test_scope_resolved` on a
dispatch that took the lock, `test_stage_deferred` on one that could not.

Three properties worth stating, because each is a decision rather than a
detail:

- **The hash covers behaviour, not provenance.** Two projects that reached the
  same policy through different files are the same treatment; folding the
  source into the digest would split one cohort in two. It also means the raw
  commands never leave the host — they can carry absolute worktree paths, and
  a digest still answers "are these two tasks running the same policy?".
- **The categorical `source_kind` is what is published, never `scope["source"]`**,
  which is a filesystem path under the user's home.
- **Absent means unknown.** All five columns default to `NULL`, not `''`/`0`,
  which departs from the rest of that table on purpose: a row that predates
  #278 has no treatment, and `targeted` or `lock_wait_seconds = 0` would both
  be claims nobody made. For a consumer this is the difference between two
  facts: on a row written after #278, `lock_wait_seconds = 0` means measured
  and there was no wait; `NULL` means never measured. Cohorts must **exclude**
  NULL rather than coerce it to a treatment.

The lock is taken *before* the attribution row is written, so a deferred
attempt records nothing at all — no `started_at`, no `task_started`. `#204`
pins `started_at` on first write and never overwrites it, so a deferred attempt
that wrote a row would hand the entire lock wait back as provider runtime,
which is exactly the conflation #278 exists to remove.

## 2. One test stage per worktree, enforced outside the process

The dispatcher already refused two concurrent tasks per worktree, but that
guard is a `set` in one process's memory. It does not survive a dispatcher
restart while a `start_new_session=True` child keeps running, and it cannot see
a second dispatcher at all — which is how two `make test` runs began 69 s apart.

Test-stage dispatches now take an `flock` before launching. The lock is keyed
on the worktree's real path but kept **outside** it, under
`~/.agent_crew/locks/`, so every process on the host resolves the same file
regardless of which project's state directory it started from, and no lock file
lands in the repo under test.

- Acquisition is **non-blocking**: a task that cannot get the lock is requeued
  and retried on the next tick, the same shape as the existing
  worktree-collision branch. Parking a role slot on a blocking acquire would
  trade a concurrency bug for a stall.
- The lock covers the **test stage only**. Gating implement/review on it would
  serialise the whole crew behind a slow test run.
- If the lock cannot be created at all (read-only filesystem, say), the
  dispatch proceeds unlocked and logs a warning. A hygiene mechanism must not
  become an outage.
