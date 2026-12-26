# #1092 scope ruling for PR #1437 (replaces the r1-r3 storage-wide design)

Coordinator decision. Baseline: main 92830dd2; PR #1437 head a67aed42. r5 answers r4 (c8103480989): the r4
presence rule is replaced by the value predicate below. Storage-wide work (r1-r3) stays in #1450.

## Classification of the #1437 review findings (deciding line)
| finding | class | deciding line |
|---|---|---|
| cancelled-row exemption admits rows main refuses (erased or invalid risk values, r0 c8091726304) | INTRODUCED | `lineage_human_gate.py:4352@a67aed42` (`not allow_missing_capability`), passed at `:4222`, first in b826df96 (`:4311`) |
| HTTP inheritance overwrites the child's declaration | PRE-EXISTING | `queue.py:5668-5669@main` |
| duplicate adoption copies only when survivor value is None | PRE-EXISTING | `queue.py:4697-4701@main` |
| corrupt declaration / contradictory cascade accepted with a valid tier | PRE-EXISTING | `risk_tier.py:54-69@main`, `lineage_human_gate.py:4292@main` |

## #1437 keeps
- b826df96: repo-null skip for cancelled rows (`:4208`), `allow_missing_capability` (`:4222`), the `tags is None`
  skip in `_technical_refusal`, and its test file.
- ONE value predicate. `allow_missing_capability` applies only when ALL hold; otherwise main's check runs unchanged:
  1. `risk_tier` absent or None. Any invalid tier ("3", True, -1, 4, 1.0) is not exempt and main refuses it
     (`risk_tier.py:31-35`, `lineage_human_gate.py:4287`, b826 `:4311`).
  2. `risk_declaration` absent, None, or exactly the canonical unknown dict of `queue.py:675-677`
     `_normalize_risk_declaration` (every field None, `declaration_source` "unknown", `confidence` None).
  3. `cea_cascade` absent, None, or exactly the canonical enforcement-off record of
     `cea/cascade_contract.py:74-80,97-98` `as_record()` (`enforced` False, `tier` None, `human_gate_required` False).
     `queue.py:3840` writes it on every enqueue, so real stored rows qualify.

## Non-closed limits (stated, not claimed closed)
- A malformed declaration string is erased to the canonical unknown dict at storage (`queue.py:675-677`); a stored
  row cannot tell it apart from a missing one. No raw provenance is claimed.
- main's acceptance of corrupt declarations / cascades next to a valid tier is pre-existing; parked in #1450.

## #1437 drops
- 3673e594, 96443663, a67aed42: `risk_tier.py` changes, `is_malformed_cascade_record`, `_has_malformed_risk_metadata`,
  and every `queue.py` normalizer / ingress / inheritance / adoption change. Each answers a PRE-EXISTING row above.

## Failure criterion (b), reworded
No cancelled row that main refuses is admitted; the only extra admissions are rows whose risk values equal the
canonical defaults above (absent / None / canonical unknown declaration / canonical OFF cascade).

## Tests the narrowed #1437 must carry
1. b826 positive tests unchanged, built from rows as real enqueue stores them (`cea_cascade` present, canonical OFF).
2. extend `test_cancelled_child_explicit_gates_nonretroactive_and_incoming_still_refused` with: `risk_tier` "3",
   True, -1, 4, 1.0; a non-canonical cascade; a declaration with a bool field or an explicit source -> all REFUSED.
3. live rows (status != cancelled): every `_technical_refusal` result equals main's for the same contexts.

Rollback: revert the #1437 squash; no schema or stored-row change.
