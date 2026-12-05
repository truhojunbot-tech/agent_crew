# Union test supersession

Declare coverage on the integration task, using full commit object IDs:

```json
{"context": {"constituent_prs": [{"pr": 988, "head_sha": "<40 hex characters>"}]}}
```

The review/test cascade carries this field. On test enqueue, the union must
have a pinned `reviewed_sha` or `expected_head_sha`. The queue checks ancestry
with `git merge-base --is-ancestor` in a project worktree from its `state.json`,
whose origin must match the project repository. Missing objects, a missing
checkout, and failed ancestry checks leave constituent tasks pending.

Only pending tests with a review predecessor, the same project, a declared PR,
and the exact declared head qualify. Status and head are checked again inside
the cancellation transaction. Descriptions are never parsed for constituents.

Cancelled rows record `context.cancel_reason=superseded_by_union:<test-task-id>`
and a `union_superseded` execution event. The existing durable coordinator
notice mechanism names each superseded task and explains how to re-enqueue it
if the union test fails or is cancelled. Constituent tasks are never revived
automatically. A failed notice delivery uses the existing notice retry path.

Malformed declarations and project/repository mismatches raise
`InvalidConstituentsError`; HTTP enqueue returns 422 with
`detail.error=invalid_constituent_prs`. No declaration means no supersession.

Reverting the implementation stops future supersession; already cancelled rows
remain cancelled. Deployment and verification against the next live Athena
union enqueue are coordinator operations.
