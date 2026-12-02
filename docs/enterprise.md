# Enterprise local mode (initial implementation)

Use this branch for company-PC evaluation, not as a replacement for the Rich
runtime. Do not run legacy crew setup/run/triage/watch on enterprise projects.
Those commands still contain GitHub, personal-provider and PR policies.

## Boundary

* Existing SQLite TaskQueue and MCP get_next_task/submit_result are reused.
  Each local worker is bound to one task, project and working directory.
* Enterprise work is coordinated by a separate local CLI; no GitHub Issues,
  PRs, remote merge/push, Telegram or personal provider fallback.
* Code is processed in an isolated local clone of a registered existing
  company clone. The original clone is read-only to the coordinator, and
  the isolated clone has no remote. Git is not the task transport.
* The registered local base ref is pinned at submission. Separate detached
  review/test worktrees use the actual implementation commit. The final
  output is a local patch; human review and company MR/PR remain outside.
* A report project can work with no Git repository at all.
* The initial implementation uses the already-configured Claude-compatible
  internal endpoint; no forced Claude model name, permission bypass, or
  automatic external model fallback. Independent sessions on one model
  are NOT independent model-family reviews. An actual operator-approved
  test command is mandatory for code work.
* Existing queue admission/STOP gates are not changed or forced off. If a
  configured CEA policy refuses a local task, stop and resolve the policy.
* This is a local single-user boundary, not a sandbox. Claude workers
  have a restricted tool list without Bash, separate config directories
  and strict MCP configuration. Apply company-managed OS/network controls
  before exposing any real source to agents. Do not run untrusted test
  commands. Managed Claude settings and provider behaviour still require
  verification. Do not use personal tokens or copy company data to GitHub.

## Quick start

On the company PC, bring the enterprise source in through the approved
process, in a clean directory (do not overwrite existing local modifications):

    python3 -m venv .venv
    .venv/bin/pip install -e '.[enterprise]'
    .venv/bin/crew-enterprise --help

First use a disposable local git repository with no company data and a
small deterministic test command. Use the company-approved package mirror.
Claude Code must already be configured with ANTHROPIC_BASE_URL and the
internal credentials (environment or user settings.json). Register the
exact endpoint; public provider endpoints and changed endpoints are refused.

    crew-enterprise register smoke --repo ~/crew-smoke --base HEAD --test-json '["python3","-m","unittest","discover"]'
    crew-enterprise submit smoke "Implement add(a,b)" --criteria "Add unit tests; all tests pass"
    crew-enterprise run smoke JOB_ID
    crew-enterprise status smoke

Activate the virtualenv or prefix crew-enterprise with .venv/bin/ as needed.
Use the job ID printed by submit. Exit 2/HOLD is not success. Inspect
~/.agent_crew_enterprise/smoke/jobs/JOB_ID/ for the logs, evidence and patch.
Do not push anything from the generated worktree. Apply a verified patch
through the normal company approval process.

For non-code tasks, register a project without --repo and submit a report:

    crew-enterprise register research
    crew-enterprise submit research "Analyze the supplied local context" --criteria "Create report.md with assumptions and evidence"
    crew-enterprise run research JOB_ID

A report is PRODUCED_REVIEW_REQUIRED, not an independently verified decision.

## Recovery

An interrupted model or deterministic test launch leaves a recovery marker until its result is reconciled. A provider error, timeout or missing result holds the job; the worker is not
repeated automatically and never switched to a public model. A process
interruption preserves task state and any partial edits. Inspect local logs.
If a worker launch marker remains, verify the previous process and all of
its descendants are stopped, then use:

    crew-enterprise recover smoke JOB_ID --confirm-stopped
    crew-enterprise run smoke JOB_ID

Test diagnostics are local by default. If the operator explicitly registers with
--share-test-output, at most the last 8000 bytes are sent to the approved internal
endpoint for fix rounds. Enable only for logs authorized for that model and known
not to contain secrets. Otherwise a failed test holds for manual inspection.

If the queue refuses re-admission or an unreported commit exists, keep the job
held and inspect the evidence; do not reset
the worktree or bypass the queue. Retry/fix rounds are bounded.

## Validation and remaining work

The initial code path must be evaluated with synthetic repos first. Execute
the new unit tests, then existing queue/MCP tests, then real internal Claude
MCP tool calling, request-changes and test-failure loops, restart/recovery
and two-project isolation. Inspect real exit codes and artifacts, not only
model reports. Verify no external traffic using company-approved monitoring.

Not production-certified: this slice intentionally does not recurse through
submodules, implement autonomous model failover, import GitLab/Bitbucket
issues, expose an Alfred-facing service, or implement a new UI. It refuses
submodule jobs rather than silently working on incomplete source. A shared
provider-independent review and company MR/PR approval remain future gates.
