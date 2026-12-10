result — implement owner-authorized local vector serving and restart-safe publication under design v6.

Refs #741
Supersedes #1178

Vectors enter capped durable staging, then a pinned serving owner revalidates the current row, content and producer before SQL materialization and process-local admission. Staging survives speculative commits and fences. Fresh owners inherit no admission. WORKER, factory and losing SERVING consumers return typed lexical-only results; late authority changes reselect and render the saved lexical candidates.

Runtime and evaluation share ONNX attention-mask pooling and normalization, including actual model/external-weight/tokenizer contracts. Endpoint configuration fails closed. Maintenance performs staging/ingest off the response path; retrieval has one fixed 300 ms deadline with a 30 ms vector/render reserve and no expanding retry. Health scans are uncached and owner-fenced. Admission identities are pruned as rows leave the eligible corpus.

Targeted validation: **101 passed, 14 skipped across the latest runs** (unique tests; repeated subsets are not added to the count). The skips require an explicitly supplied live-copy database, which this task deliberately did not use. The real ONNX fixture ran successfully using isolated test dependencies under `/tmp/agent-crew-741-onnx`; earlier missing/incompatible protobuf and ml_dtypes dependencies were resolved before its successful rerun. Runtime tests use deterministic ONNX sessions; the real fixture also loads external weights and checks batch equality at 1e-5.

full suite: not run here (coordinator/CI verifies pre-merge).

Reproduction, with the optional `memory-hybrid` dependencies installed:

```bash
python3 -m pytest -q tests/unit/test_issue_741_v6.py tests/unit/test_eval_embedding_models.py tests/unit/test_issue_1032_budget_retry.py tests/unit/test_memory_readpath.py tests/unit/test_issue_671_a2_memory.py tests/unit/test_memory_startup_migration.py
```

Measured on Python 3.10.12, SQLite 3.37.2, Linux 5.15.0-202 x86_64, 16 logical CPUs:

- Conflict transition during a delayed speculative commit: **0.301 ms**; the fixture asserts <10 ms.
- Actual HTTP storage responses: healthy owner **13.657 ms**, owner-CONFLICT **11.280 ms**, with different selected keys (`standing, semantic` versus `standing, lexical`), scope filtering and a finite byte budget.
- Five TTL/cap cycles retained **1,112 payload bytes**; SQLite file size was **81,920 bytes**. Payload limits are not physical disk limits.
- Separate empty-temporary-database measurement: vector schema setup **58.760 ms**, warm migration-marker checks **0.011 ms**. This is not a production-corpus migration or latency guarantee.

The map below points to implemented boundaries and representative tests. The fixture file also covers independent processes, direct ranking, late conflict/closing/inode/binding barriers, three SIGKILL publication windows, stale/expired/corrupt recovery, real endpoint refusal, four simultaneous staging workers, and evaluator/direct-writer recovery. F4 is absent from the approved source design; it is explicitly not fabricated here.

| Design / fixture | File:line | Test name(s) |
|---|---|---|
| §1 | `src/agent_crew/memory_vectors.py:103`, `src/agent_crew/memory_vectors.py:384` | test_f1_live_conflict_warm_coverage_base_write; test_f3_symbolic_owner_requires_live_probe_before_ingest_and_rank |
| §2 | `src/agent_crew/memory_vectors.py:33`, `src/agent_crew/memory_vectors.py:316` | test_f2_targets_and_missing_gloss; test_f5_untrusted_and_mismatched_contract |
| §3 | `src/agent_crew/memory_vectors.py:484`, `src/agent_crew/memory_vectors.py:522` | test_f9_four_workers_serialize_retained_capacity; test_f9_ttl_byte_cap_and_physical_measurement |
| §4 | `src/agent_crew/memory_vectors.py:240` | test_f8_sigstop_no_reclaim_sigkill_same_inode_and_fork; test_f8_persistent_inode_and_close_pin |
| §5 | `src/agent_crew/memory_vectors.py:605`, `src/agent_crew/memory_vectors.py:475` | test_f11_kill_restart_empty_admission_idempotent; test_f11_restart_refuses_stale_recovery |
| §6 | `src/agent_crew/memory_hybrid.py:436`, `src/agent_crew/memory_hybrid.py:551`, `src/agent_crew/memory_vectors.py:430` | test_f10_http_owner_selection_scope_overflow_and_warm_health; test_f10_late_barrier_reselects_different_key; test_f6_slow_inference_deadline_discards_late_result |
| §7 | `src/agent_crew/memory_vectors.py:186`, `scripts/eval_embedding_models.py:175`, `scripts/eval_embedding_models.py:207` | test_f7_real_onnx_batch_equality_and_artifact_contract; test_f7_masked_batch_equality; test_f7_corrupt_current_cache_refuses_eval |
| §8 | `src/agent_crew/server.py:3650`, `src/agent_crew/memory_hybrid.py:709`, `scripts/drop_hybrid_memory.py:82`, `scripts/backfill_memory_vectors.py:11` | test_f10_fresh_factory_and_reexport_are_workers; test_f10_fresh_http_server_cannot_use_other_owners_cache; test_f8_drop_refuses_owner_preserves_lock_and_reopens |
| F1 | `tests/unit/test_issue_741_v6.py:68` | test_f1_live_conflict_warm_coverage_base_write |
| F2 | `tests/unit/test_issue_741_v6.py:90` | test_f2_targets_and_missing_gloss |
| F3 | `tests/unit/test_issue_741_v6.py:763` | test_f3_symbolic_owner_requires_live_probe_before_ingest_and_rank |
| F4 | Not specified in the supplied approved v6 design | No invented F4 test or pass claim |
| F5 | `tests/unit/test_issue_741_v6.py:641` | test_f5_real_endpoint_and_worker_cli_make_no_request |
| F6 | `tests/unit/test_issue_741_v6.py:137` | test_f6_commit_does_not_hold_registry_and_retains_staging |
| F7 | `tests/unit/test_issue_741_v6.py:615` | test_f7_real_onnx_batch_equality_and_artifact_contract |
| F8 | `tests/unit/test_issue_741_v6.py:496` | test_f8_sigstop_no_reclaim_sigkill_same_inode_and_fork |
| F9 | `tests/unit/test_issue_741_v6.py:362` | test_f9_four_workers_serialize_retained_capacity |
| F10 | `tests/unit/test_issue_741_v6.py:587` | test_f10_http_owner_selection_scope_overflow_and_warm_health |
| F11 | `tests/unit/test_issue_741_v6.py:296` | test_f11_kill_restart_empty_admission_idempotent |

Scope limits: no production backfill, deployment, paid/remote embedding fallback, Alfred consumer changes, or #743 vector/fusion acceptance. Ownership assumes cooperating local filesystem users. Clean close can wait for an active maintenance pin; it never force-unlocks or unlinks the persistent lock file. Previously persisted caches without staging are recomputed through the same bounded publication path before serving.

Review correction (PR #1187, round 1): all three findings reproduced against
`19ef0d9ea6a06a1c25cfbc1220184d0683667bd2` on 2026-12-10 before production edits.
The new regression subset initially reported seven failures: postcommit close
still admitted, failed/uncertain COMMIT reported positive mutations in four
cases, and delayed authority-head fallback lost the head or lacked verification
status in two cases.

The final admission now uses the publication guard, including the lease condition,
registry and exact binding/publication/admission snapshot. Closing wins coherently;
no SQLite or filesystem operation runs under that final fence. The barrier test
proves a contender still loses until the ingest pin drains, the staged source
survives, and a fresh owner can replay and normally admit it.

Retrieval reserves the last 25 ms of its existing 295 ms inner budget for a bounded
head effectiveness rejoin. Immutable serialized snapshots cross the storage/HTTP
timeout seam. A late or unavailable rejoin returns an explicitly unverified empty
head; the HTTP timeout starts no further SQLite work. Validation shares the existing
four-slot bound and has a deadline-limited SQLite busy timeout and progress handler.
Storage and actual HTTP-route fixtures cover retained owner principles, superseded
head exclusion, outer HTTP timeout, and discarded late validation.

Staging failure reports zero confirmed mutations for the failed batch and unknown
retained totals, including uncertain COMMIT outcomes. A separate fixture verifies
that confirmed prior batches remain counted. Insert/purge rollback and uncertain
commit database contents are checked directly.

Correction validation: **104 passed, 15 skipped in 81.05 seconds**:

```bash
python3 -m pytest -q tests/unit/test_issue_1032_budget_retry.py tests/unit/test_issue_741_v6.py tests/unit/test_memory_readpath.py tests/unit/test_issue_671_a2_memory.py tests/unit/test_memory_startup_migration.py -rs
```

Fourteen skips require an explicitly supplied live ADR-001 database. One skip is
the optional real-ONNX test because `onnx` is not installed in this interpreter.
The deterministic runtime fixtures, HTTP routes and F11 crash windows passed.
full suite: not run here (coordinator/CI verifies pre-merge).
