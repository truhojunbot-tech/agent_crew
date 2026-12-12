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
| Runtime Athena measured | tracked pin `tools/read/memory_pin.json` → `/home/truhojun/alfred/runtime/agent_crew-83d3a36/src` (agent_crew `83d3a36c`). Environment overrides in `decision_context.memory_paths` exist, so the pin is the *declared* runtime, not proof of the measured one (design §Runtime binding). |
| Consumer source | athena `tools/read/memory_contract.py` @ `fc1d4f2d`, sha256 `60c7546bce5430a5b0ff7d097380dd9f1ddc5abd433bc90b73e8986f0e393d33`; `authority()` calls `runtime.effective_owner_statements(storage, project)` on `SQLiteMemoryStorage.existing(db)` |
| DB | existing `adr001_memory.db` (`LEMMALOG_OWNER_MEMORY_DB=/home/truhojun/.agent_crew/memory/adr001_memory.db`). No second store. |
| SQLite | 3.37.2 on this host; live DB `journal_mode=wal` (read-only check, 2026-12-12). WAL means the producer's read snapshot does not block source writers. |
| Schema/revision capability | `adr001_memory(layer,key,value,scope,version,created,incarnation,superseded_by,invalidated_at)`. The manifest `schema` field is the sha256 of the sorted column list plus the exact invalidation-trigger SQL; a reader recomputes it in its own snapshot. |
| Runtime build | `runtime_build` = sha256 of the source of the canonical resolver: `_REVISION_KEY_SUFFIX` pattern, `_logical_revision_key`, `_scope_from_json`, `_canonical_scope_json`, `_scope_applies`, `_retrieval_rank`, `_family_sql`, `_family_identity`, `_assert_unambiguous`, `_value_retired`, `SQLiteMemoryStorage._family_meta` / `_family_rows` / `_retrieve_snapshot`, `_owner_subset`, `_validate_owner_records`, `effective_owner_statements`. A change to any of them changes the build; unrelated module edits do not. |
| Producer build | `producer_build` = sha256 of the producer/verifier source: `_install_authority_view`, `_authority_view_schema`, `_authority_view_query`, `_authority_value_digest`, `_authority_view_encode` / `_decode`, `_authority_view_complete`, `SQLiteMemoryStorage.refresh_authority_view` / `_authority_view_build` / `_authority_view_publish` / `_authority_view_write` / `authority_view_records`. If the source is unreadable, the identity is empty and nothing is published or selected. |
| View format | `agent_crew.authority_view/v1`: UTF-8 JSON array, `sort_keys`, compact separators, one `[layer,key,value,scope,version]` per row in canonical retrieval order. |
| Canonical scope/query | `retrieve(MemoryScope(project=P), query="", exact_key="", layers={"authoritative"})` — every scoped authoritative row including corrections, fleet ancestors and non-owner rows, with the newer-main physical family probes and `EFFECTIVE_HEAD_AMBIGUOUS` refusals. |
| Resolver version | `1` — `effective_owner_statements` = `_owner_subset` (exact project, `_validate_owner_records`) then PR #57 `supersedes` resolution. |

Any mismatch of `format`, `runtime`, `runtime_build`, `producer_build`,
`schema`, `query` or `resolver_version` disables fast selection and the reader
falls back to the canonical reader. So the view is used only once Athena's pin
runs code with the same resolver and producer source.

## Invalidation (inside the source transaction)

Table `adr001_authority_control(id=1, epoch, generation, enabled)`. Three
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
| Publication transaction | 0.5 s | Progress-handler deadline inside the publication transaction. |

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
