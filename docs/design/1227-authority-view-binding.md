# #1227 authority read view — implementation binding

**proposal → implementation binding.** Governing design: athena#1220
`docs/design/878-cold-authority-read.md` @ `fc1d4f2dbd32b7ccea9d10b3bbb31b1088bcf25a`
(sections "Runtime and complete-set binding", "One bounded refresh/invalidation
protocol", "Correctness, acceptance and rollback"). This note is written before
the code in the same PR, as that design requires.

## Runtime, schema and producer identity

| Item | Binding |
| --- | --- |
| Producer/runtime source | `src/agent_crew/memory_runtime.py` in this PR; base `b5d4d80d3e4835abcd1b5db076e83dffb5960b24` |
| Runtime Athena measured | **UNBOUND — not established here.** The tracked pin `tools/read/memory_pin.json` → `/home/truhojun/alfred/runtime/agent_crew-83d3a36/src` (agent_crew `83d3a36c`) is the *declared* runtime. Environment overrides in `decision_context.memory_paths` exist, so it is not proof of the measured runtime (design §Runtime binding). This PR therefore does not claim a measured binding. It makes the binding a typed, owner-supplied precondition (see "Owner binding" below): without it the view is `UNBOUND` and is never selected or published. |
| Consumer source (static, not measured) | athena `tools/read/memory_contract.py` @ `fc1d4f2d`, sha256 `60c7546bce5430a5b0ff7d097380dd9f1ddc5abd433bc90b73e8986f0e393d33`. `authority()` calls `runtime.effective_owner_statements(storage, project)` on `SQLiteMemoryStorage.existing(db)`, without opt-in today. This is a static reading of the source, not the measured consumer receipt. |
| DB | existing `adr001_memory.db` (`LEMMALOG_OWNER_MEMORY_DB=/home/truhojun/.agent_crew/memory/adr001_memory.db`). No second store. |
| SQLite | 3.37.2 on this host; live DB `journal_mode=wal` (read-only check, 2026-12-12). WAL means the producer's read snapshot does not block source writers. |
| Schema/revision capability | The manifest `schema` field and the binding's `schema` are the sha256 of four things: the `adr001_memory` table SQL from `sqlite_master`; the full `PRAGMA table_info` rows (name, type, notnull, default, pk); the applied `adr001_migrations` names; and the exact invalidation-trigger SQL. A reader recomputes it in its own snapshot. Any change, even one that does not write a row (e.g. `ALTER TABLE ADD COLUMN`, a new migration marker), makes the view `UNBOUND`. |
| Runtime build | `runtime_build` = sha256 over the **dependency closure** of the canonical reader and resolver. It starts from `effective_owner_statements`, `SQLiteMemoryStorage.retrieve` / `_retrieve_snapshot` and `memory.same_memory_project`. From each function it walks every global name the code references, nested lambdas included. Reached agent_crew functions and classes contribute their source; immutable constants contribute a canonical repr, so frozensets are sorted and stable across `PYTHONHASHSEED`. Names of `SQLiteMemoryStorage` methods contribute that method's source. So `_SCOPE_FIELDS`, `owner_statement_key`, `_REVISION_KEY_SUFFIX` and `procedural_row_servable` are all covered. Mutable globals are runtime state and are excluded. |
| Producer build | `producer_build` = the same closure walk, rooted at the producer, publisher and reader (`_install_authority_view`, `_authority_view_schema`, `set_authority_view_enabled`, `refresh_authority_view`, `_authority_view_build` / `_publish` / `_write` / `_select`, `authority_view_records`). It therefore includes the declared ceilings. If any source is unreadable, the identity is empty and nothing is published or selected. |
| View format | `agent_crew.authority_view/v1`: UTF-8 JSON array, `sort_keys`, compact separators, one `[layer,key,value,scope,version]` per row in canonical retrieval order. |
| Canonical scope/query | `retrieve(MemoryScope(project=P), query="", exact_key="", layers={"authoritative"})` — every scoped authoritative row including corrections, fleet ancestors and non-owner rows, with the newer-main physical family probes and `EFFECTIVE_HEAD_AMBIGUOUS` refusals. |
| Resolver version | `1` — `effective_owner_statements` = `_owner_subset` (exact project, `_validate_owner_records`) then PR #57 `supersedes` resolution. |

Any mismatch of `format`, `runtime`, `runtime_build`, `producer_build`,
`schema`, `query` or `resolver_version` disables fast selection and the reader
falls back to the canonical reader. So the view is used only once Athena's pin
runs code with the same resolver and producer closure.

### Owner binding (typed precondition, not a claim)

`set_authority_view_enabled(True, binding)` refuses unless the owner supplies the
measured evidence. Required fields: `consumer_path`, `consumer_sha256` (64 hex),
`consumer_commit`, `runtime_src` and `runtime_commit`. Every field must be non-empty.
The runtime stores them in `adr001_authority_control.binding`, together with its own
`runtime_build`, `producer_build` and the current `schema`.

Producer and reader both require the stored binding's build and schema to equal their own.
Otherwise the state is `UNBOUND`: nothing is published and the reader falls back.
Disabling clears the binding. Supplying the measured receipt is the owner's step at
serve time; this PR neither performs it nor claims it.

Reader states (`_authority_view_select`): `SELECTED`, `MISSING`, `DISABLED`, `UNVERIFIED`,
`UNBOUND`, `STALE`, `INCOMPATIBLE`. Only `SELECTED` serves the view, and corrupt bytes raise.

## Invalidation (inside the source transaction)

Table `adr001_authority_control(id=1, epoch, generation, enabled, binding)`. Three
built-in SQLite triggers on `adr001_memory`:

- `AFTER INSERT … WHEN NEW.layer='authoritative'`
- `AFTER UPDATE … WHEN OLD.layer='authoritative' OR NEW.layer='authoritative'`
  (any column: value, scope move OLD and NEW, version, supersession,
  invalidation, key, moves into and out of the layer)
- `AFTER DELETE … WHEN OLD.layer='authoritative'`

Each body is a single `UPDATE adr001_authority_control SET generation=generation+1 WHERE id=1`.
That is fixed-size work per changed row, with no payload, scope, hashing or project fanout.
Because the generation is shared, any authority change invalidates every project's view,
including fleet and ancestor scopes and absent views. Old writers, bypass writers
(`memory_hybrid`, raw `sqlite3`) and the generation-zero migration fire the same triggers,
so they need no new API.

Guards: `BEFORE DELETE` on the control row aborts. `BEFORE UPDATE` aborts if
the generation decreases or the epoch changes. So the generation cannot rewind
and an old payload can never become current again. Recreating the control
table mints a new epoch, which also invalidates every older publication.
Readers verify that all five triggers exist with exactly this SQL; any other
state disables fast selection (design: "unverified coverage disables fast selection").

**Coverage gaps are detected before they are repaired (review r0 of #1228).**
A missing or altered trigger means source writes may have committed without
advancing the generation. Checking the current SQL alone cannot show
continuity: a restored trigger looks exact while a pre-gap view still carries a
matching generation. So `_install_authority_view` runs in one write transaction,
which is the same install/migration path used by `__init__` and enable/disable.
It first checks the triggers. If an existing control row finds any of them
missing or altered, it drops all five, mints a **new epoch**, advances the generation,
sets `enabled=0` and clears the binding, then recreates the triggers.

Every pre-gap publication then fails the epoch check forever. An in-flight
rebuild is rejected at publication, which re-checks epoch, generation, enabled,
schema and binding. Re-enabling requires a new binding and a fresh build.

Residual limit: a writer that drops a trigger, writes, and then recreates the exact SQL
itself bypasses this runtime entirely. That is undetectable from inside the DB,
in the same way that a forged view row is.

`put()` keeps its default 5 s sqlite timeout (#1109), and writer semantics are unchanged (#733, #1170).

**Measured, not estimated (temp DB, this host, 2026-12-12):** 20 batches of 500 authoritative
inserts each. The median per-row insert time was 25.0 µs with the triggers and 27.7 µs with them
dropped. At this resolution the added cost cannot be told apart from noise. This is a
microbenchmark, not a live-DB measurement.

## Refresh and publication

- Explicit only: `SQLiteMemoryStorage.refresh_authority_view(projects)`, plus one
  coalesced attempt after a committed `put` / `put_many` / `compare_and_set`
  that wrote an authoritative row. It runs after commit on the write path and
  is never part of a serving read. There is no new job, thread or store.
- It covers only projects that already have a view row (registered by an
  explicit refresh), and only while `enabled=1`. Both default off, so a deploy
  changes nothing beyond the triggers until an operator enables it.
- One read-only snapshot (`BEGIN` on a `mode=ro` connection) captures
  `(epoch, G, enabled)`, runs the canonical read, runs owner validation and runs
  the completeness check.
- **Completeness check:** an independent scan of every authoritative row in the same snapshot.
  It filters by effectiveness and `_scope_applies`, then requires that multiset to equal the
  produced rows exactly, by key, scope, version and value digest. It also requires canonical order.
  A count/digest manifest is not evidence of completeness.
- Encoding, byte count and sha256 are computed outside any transaction.
- Publication: separate `BEGIN IMMEDIATE`, re-read control. It publishes only if
  epoch is unchanged, `generation == G` and `enabled=1`. One `INSERT OR REPLACE`
  per project then commits. Readers see the whole publication or none.
- Any failure discards the whole attempt, with no partial publication and no retry.
  Failures include ceiling exceeded, refusal, validation, serialization, generation
  mismatch, lock timeout and interruption. A source write is never affected:
  the post-write attempt catches everything and logs.

## Declared ceilings (finite; exceeding any one discards the attempt)

| Ceiling | Value | Reason |
| --- | --- | --- |
| Rows per project payload | 5,000 | Athena's consumer budget `AUTHORITY_ROWS = 5000`. Live athena has 1,139 effective authoritative rows, so this is about 4.4x headroom. A larger set would be UNKNOWN(budget) for the consumer anyway. |
| Payload bytes per project | 8,000,000 | 2x consumer `AUTHORITY_BYTES = 4_000_000`, because the payload also carries scope JSON and non-owner rows. Live athena values total 0.72 MB. The size check runs before any publication lock. |
| Source rows scanned by the completeness check | 50,000 | Live authoritative layer has 3,724 rows across 20 projects, history included. |
| Projects per attempt | 32 | 20 projects hold authoritative rows today. |
| Work time per attempt | 5.0 s | Read, validation and serialization share one deadline, enforced by a sqlite progress handler during reads plus checks between phases. The cold canonical authority read was measured at 1.5–2.9 s (athena#878), and the attempt does that read plus one completeness scan. |
| Publication lock wait | 0.25 s | `BEGIN IMMEDIATE` busy timeout on the publication connection. If it times out, the attempt is abandoned. |
| Publication transaction | 0.5 s | Wall-clock budget from lock acquisition. It is checked before and after every view-row write and before `COMMIT`. If it is exceeded, the attempt rolls back with `publish_time`. A progress handler interrupts long SQL on the same deadline. **Limit:** SQLite cannot put an absolute wall-clock bound on `COMMIT` itself (WAL append and fsync), so `COMMIT` duration is bounded by the size ceilings, not by this timer. That residual is declared here for the design owner's disposition, not claimed as enforced. |

These bound optional maintenance only. They change no READ_BUDGET, layer cap or A1 threshold.
No maintenance latency is claimed here.

## Reader (fast selection, opt-in)

`effective_owner_statements(storage, project, authority_view=True)` (default `False`).
The reader takes one read-only snapshot of the control row, the trigger SQL, the
columns and the view row. It requires `enabled=1`, verified triggers, a matching
epoch and generation, and a matching compatibility identity. It then verifies the
consumed byte count and sha256 against the manifest before decoding, and the decoded
row count. A missing, stale, disabled or incompatible view falls back to the
canonical reader in the same call. A selected view whose bytes or manifest fail
integrity raises `AuthorityViewCorrupt` (a `ValueError`, so the existing error typing
applies) and fails closed. The same `_owner_subset` validation and correction
resolution then run on the decoded rows. There is no TTL, mtime shortcut or reuse
across generations.

## Rollback

`set_authority_view_enabled(False)` sets `enabled=0` and advances the
generation under `BEGIN IMMEDIATE`, which is the publication lock. Fast selection
and refresh stop, and in-flight publications are rejected at their control re-check.
Only the fixed-size invalidation triggers remain. View rows stay unused until owner
cleanup. Re-enabling needs a fresh generation-checked build.

## Not in this change

Procedural and episodic paths (#716), retention and the canonical query plan (#1088),
`put()` timeout (#1109), CAS binding (#1170), writer in-place overwrite (#733).
No live DB or records were written; all tests use temp DBs.
