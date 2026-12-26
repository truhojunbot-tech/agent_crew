# #1092 scope ruling for PR #1437 (replaces the r1-r3 storage-wide design)

Coordinator decision. Baseline: main 92830dd2; PR #1437 head a67aed42. The r1-r3 design on this PR
(writer kernel, authorizer, E/A split) answered defects that are not #1437's; it moves to #1450.

## Classification of the #1437 review findings (deciding line)
| finding | class | deciding line |
|---|---|---|
| cancelled-row exemption lets a row whose malformed risk values were erased pass | INTRODUCED | `lineage_human_gate.py:4352@a67aed42` (`not allow_missing_capability`), passed at `:4222`, first in b826df96; the erasure itself is main's normalizer `queue.py:675-694` (non-dict -> `unknown`) |
| HTTP inheritance overwrites the child's declaration | PRE-EXISTING | `queue.py:5668-5669@main` (`context["risk_declaration"] = root_context[...]`) |
| duplicate adoption copies only when survivor value is None | PRE-EXISTING | `queue.py:4697-4701@main` (`if context.get(key) is None and ...`) |
| no cascade-record validation on live rows | PRE-EXISTING | `lineage_human_gate.py:4286-4294@main` (cascade read only as `isinstance(dict) and human_gate_required is True`) |

## #1437 keeps
- b826df96 only: `admit_lineage_extra_round` repo-null skip for cancelled rows (`:4208`), `allow_missing_capability`
  for cancelled rows (`:4222`), the `tags is None` skip in `_technical_refusal`, and its 175-line test.
- ONE added rule closing the introduced exposure: `allow_missing_capability` applies only when the row's RAW stored
  context (the JSON string in `tasks.context`, before `risk_declaration()` normalization) has neither a
  `risk_declaration` key nor a `cea_cascade` key, or both are None. Any present non-None value gets main's normal
  explicit-false check (`:4304-4307@main`) and refuses unless it passes it.

## #1437 drops
- 3673e594, 96443663, a67aed42: `risk_tier.py` changes, `is_malformed_cascade_record`, `_has_malformed_risk_metadata`,
  and every `queue.py` normalizer / ingress / HTTP-inheritance / adoption change.
- Why: each answers a PRE-EXISTING row above; #1092's Done-when needs only the cancelled-row admission.

## Pre-existing work goes to #1450
HTTP inheritance, duplicate adoption, cascade validation (+ normalizer erasure). Parked until agent_crew open PRs <= 12.

## Tests the narrowed #1437 must carry
1. cancelled row whose raw context has a malformed `risk_declaration` (e.g. a string or list) that the normalizer
   erases -> extra round REFUSED `unknown_capability`.
2. cancelled row whose raw context has a non-None `cea_cascade` and no explicit-false declaration -> REFUSED.
3. cancelled row with no `risk_declaration` / `cea_cascade` keys (or both None) -> ADMITTED (b826df96 case).
4. live rows: every `_technical_refusal` result equals main's for the same contexts (parametrized over the
   existing main test shapes plus the 3 above with status != cancelled).

Rollback: revert the #1437 squash; no schema or stored-row change.
