# Root A generic engine (#716 / #1170)

This implements the agent_crew engine scope authorized for
`impl-716-root-a-engine-cx`. It imports no Alfred or Athena policy.
The adapter and real consumer acceptance remain with alfred#674; C7 belongs
to quota-ops. This change does not close #716 or deploy anything.

## Public adapter interface

`agent_crew.decision_rule_gate` exports:

```python
@dataclass(frozen=True)
class SeedDefinition:
    value: Mapping          # COMPLETE producer value, including absent fields
    source_ref: str         # deployed source path
    deployed_sha: str       # full pinned Git commit

SeedSource = Callable[[str], SeedDefinition | None]
CanonicalValue = Callable[[Mapping], bytes]

gate = RuleGate(storage, seed_source, canonical_value, budget_seconds=0.3)
result = resolve_ranked_rule(gate, rule_id, action_class, scope=MemoryScope(...))
missing = lifecycle_selection_missing(gate, selection_row)
allowed = fleet_config_allowed(gate, rule_id, project=project)
current = gate.recheck(result.receipt, action_class, scope=scope)
```

The protocols in the module define these callable signatures. The adapter
must obtain definitions from its deployed pinned code, never from memory.
It must pass the same canonical value function its producer uses.
`canonical_json` is available for producers that want a shared implementation.
The canonicalizer receives the entire value; it must not omit governing fields.
An undefined key returns `None`. Callback exceptions deny permission.

`RuleResolution` exposes `allowed`, typed `reason`, `rule`, `receipt`,
`competitors`, and `protective`. Its boolean value is `allowed`.
Consumers must test permission, retain existing protective controls, and
recheck the receipt immediately before their side effect.

Both seed families require the procedural head at the exact fleet-only
canonical scope, complete canonical value agreement, and no applicable
competing effective head in any layer. The competitor query has no LIMIT
and does not consult truncated ranked output. Superseded history is excluded.
Seed authority does not require an incarnation; undefined source keys never
authorize. Other governing families require a UUID4 incarnation, preserved
across revisions; legacy NULL incarnations remain unproven.
`standing_decision:*` and meta citation rules cannot grant affirmative authority.

## Serving and delivery

Ranked retrieval uses one absolute deadline and a bounded dedicated executor.
Only COMPLETE responses contain consumable rows. A final worker transaction
compares captured identity, complete family uniqueness, scope, and value.
PARTIAL responses contain empty head/middle/overflow lists and a typed reason.
Timeout callbacks do no SQLite work or payload hashing. Worker abandonment
and rejoin time are exposed in health diagnostics.

Recall is recorded only for rendered predecessor identities delivered on
the same nonce as an accepted result. The stdin route writes and fsyncs the
payload before spawn. The argv route checks the process command-line element
digest; a fast exit or unreadable proc file leaves recall unknown.
A new dispatch invalidates the prior delivery observation. Unsupported
transports remain unknown. Adoption is not inferred.

## Failure cases

| Case | Outcome |
| --- | --- |
| Seed key absent from injected source | UNDEFINED_SEED; all affirmative paths deny |
| Canonical head missing, invalidated, or different, with an equal copy elsewhere | INDEX_MISMATCH; no fallback |
| Canonical head plus applicable decision/project copy | INDEX_MISMATCH with competitor layer/scope |
| Multiple effective rows in a family | EFFECTIVE_HEAD_AMBIGUOUS on readers and writers |
| Query error / deadline | AUTHORITY_QUERY_ERROR / AUTHORITY_TIMEOUT; no permission |
| Seed callback or canonicalizer failure | AUTHORITY_UNPROVEN |
| Changed receipt or recreated non-seed family | AUTHORITY_CHANGED |
| Empty/incomplete receipt or legacy NULL incarnation | AUTHORITY_UNPROVEN |
| Protective STOP/HOLD/RETIRE with an unproven index | Permission remains denied; block retained |
| Superseded history | Not a competing effective head |
| Unmapped direct writer / bare revision-range reader | Static map test fails |

The optional `memory_runtime.build_family_index(db)` is an explicit
provisioning operation. It is never run by startup or a reader. Indexed and
fallback probes share exact logical membership. Building it on a deployed
store requires its own authorized maintenance window. Hybrid rollback drops
the optional index before schema changes and preserves incarnations.

## Boundary

KNOWN_RESIDUAL_AUTHORITY_RACE: mutation can still commit between E2 and the
caller's effect. Root B #1182 owns serialization. No locks, re-attestation,
producer tokens, seed incarnation minting, or changes to producer skip logic
are introduced here. Owner expiry hardening remains alfred#672.

All replay fixtures originate in temporary populated databases and run on
SQLite backups. The live memory database is never opened. Each seed-family
fixture starts with 113 rows, including superseded history and 110 unrelated
rows. T93–T101 cover both families through the generic resolve, lifecycle,
and fleet-config entry points. The undefined-key negative asserts both
`undefined_seed_resolved == False` and `fleet_config_allowed == False`.

Consumer acceptance pending alfred#674: C1–C6/C8, the deployed seed adapter,
producer canonicalizer extraction, blackboard, watchdog, and settings
consumers. C7 acceptance belongs to quota-ops. Engine tests do not claim
real-consumer acceptance or a live-store replay.
