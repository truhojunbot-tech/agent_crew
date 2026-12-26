# #1092 scope ruling for PR #1437 (r6: rule prototyped and tested first)

Baseline main 92830dd2 (its gate code equals b826df96's parent). Storage-wide work (r1-r3) stays PARKED in #1450.
r6 replaces the r5 value predicate. The rule below was implemented on b826df96 and run before this note was written.

## Rule (one sentence)
A cancelled lineage row passes only if main's `_technical_refusal` passes on the same row with ONLY its missing
(absent or None) #1092 fields taken from the admitted incoming round; every present stored value is kept as is.

## Exactly what "missing" fills (`_cancelled_row_refusal`, new, lineage_human_gate.py:4297)
- `repo` None/"" on a cancelled row = the gate's repo (b826 line kept, :4196). Other/malformed repo still refuses.
- `risk_tier` + `risk_declaration`, as ONE unit: filled only when BOTH are absent/None. A present tier of any value
  ("3", True, -1, 4, 1.0) or a present declaration of any value (canonical unknown dict, "corrupt", list, partial
  dict) is never replaced, so main's verdict on it stands.
- `capability_tags`/`capabilities`/`capability_class`/`capability` set to None: replaced by the incoming key (or
  dropped if the incoming round has none, which is what the incoming round itself passed with).
- `cea_cascade` and every owner/excluded flag: never filled, never compared to a canonical value.
- `_technical_refusal` is main's, byte-equal (b826's `allow_missing_capability` flag is removed). Live
  (non-cancelled) rows and the incoming round call it directly, unchanged (:4211-4216).
- On refusal the reason returned is main's reason for the stored row.

## Criterion (b), as now tested
For every cancelled row: gate admits <=> main admits the filled row. So a cancelled row main refuses is admitted only
when the refusal came from an absent/None field above. No erased or present-but-invalid value is ever exempt.

## Answers to r5 c8104812680
1. Positives with real enqueue rows (tier1 + explicit declaration stored, cascade OFF stored, then repo dropped and
   `capability_tags`/`capability` None): green, fixtures unchanged:
   `test_cancelled_child_lacking_capability_metadata_admits_extra_round` [4/4], `..._lacking_repo_...` [3/3 + 1].
2. Present invalid tier: `test_r6_present_invalid_tier_is_never_filled` ["3", True, -1, 4, 1.0, "x", [1]]: with no
   declaration the gate refuses with main's reason (enqueue denied, no row); with the stored explicit declaration the
   verdict equals main's (main's tier fallback is pre-existing, #1450; no extra admission). Canonical unknown dict
   (= normalizer output of a malformed string) and raw corrupt declarations with no tier:
   `test_r6_present_unknown_or_corrupt_declaration_refuses` [6/6] -> unknown_capability, like main. So the
   "indistinguishable normalized cases" are both REFUSED; the admission delta for them is 0, nothing is claimed
   about erased provenance. Property over 7 tiers x 5 declarations x 5 tag values:
   `test_r6_exemption_never_beats_main_on_a_filled_row`.
3. No cascade value predicate. `test_r6_cascade_is_not_value_matched` [6/6] builds OFF records with the real producer
   `decide().as_record()` with no receipt and with a J7 receipt (they differ only in j7_reviewer/j7_tester), plus
   int-typed 0/0, ON tier3, "corrupt", None: gate == main on the filled row for each.
   `test_r6_gating_cascade_refuses_on_missing_risk_row` [2/2] -> owner_gate.
- Bad tags / STOP / requires_human_gate / owner_conflict on a missing-risk row still refuse:
  `test_r6_present_bad_capability_or_owner_signal_refuses_on_missing_risk_row` [6/6].
- r0 c8091726304 / r4-1 (malformed tier widening): answered by 2. r4-3 (real enqueue shapes): answered by 1 and 3.

## Results (scratch worktree at b826df96 + prototype, 2026-12-26 22:4xZ)
- tests/unit/test_issue_1092_cancelled_row_capability.py: 39 passed, 0 failed.
- All 18 unit files that reference `_technical_refusal`/`admit_lineage_extra_round`/`technical_extra_round`
  (incl. test_issue_1081cr_lineage_admission.py, 1216_*, 1194_*, 1339, 1391, 1420): 710 passed, 0 failed.
- Mutation check: making `_cancelled_row_refusal` always admit (b826-like) fails 22 of the 28 r6 cases.

## Prototype (functions changed; full diff kept by the coordinator, 46 src lines)
- `admit_lineage_extra_round`: cancelled-row repo skip (b826); incoming checked first; per row
  `reason = _technical_refusal(ctx)`, and only for `status == "cancelled"` `_cancelled_row_refusal(ctx, context, reason)`.
- `_cancelled_row_refusal(ctx, incoming, reason)`: new, fill rule above, returns `reason` or None.
- `_technical_refusal`: reverted to main. Tests: b826's 3 direct `allow_missing_capability` asserts now call the new
  helper; 5 r6 tests added.

## Non-closed limits (not claimed closed)
- main accepts a corrupt declaration / invalid tier / contradictory cascade next to another valid positive. The gate
  keeps that verdict for cancelled rows too (equal, not wider). PARKED in #1450.

Rollback: revert the #1437 squash; no schema or stored-row change.
