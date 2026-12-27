# ADR-001 memory ingest

Copy [the example](memory_ingest.example.json) and replace its paths with the
existing ADR-001 database, read-only task sources and local repository roots.
Keep each task database under its project directory so legacy rows with no
project can inherit the directory name. Only include repositories you trust.
The caller fetches origin when present and reads committed files from the
first available ref in this order — origin/HEAD, origin/main, origin/master,
then local HEAD.

Run once with the installed package.

```sh
python -m agent_crew.memory_ingest --config /etc/agent-crew/memory_ingest.json
```

Set `AGENT_CREW_MEMORY_INGEST_CONFIG` to that file to enable an immediate
startup pass, periodic passes and post-merge refreshes. Unset it to disable
both hooks. The interval defaults to 900 seconds and accepts 60 through 3600.
Keep the [optional cron entry](cron/memory_ingest.cron) commented out during
fleet STOP.

- `doc_patterns` adds case-sensitive shell patterns per repository. Matching
  uses the entire Git path, so `docs/*.md` includes nested Markdown files.
  Standard ADR, spec, decision and verdict selection still applies.
- `historic_files` lists repository-relative path and revision pairs.
  `explicit_files` optionally maps repository slugs to lists of additional
  paths. Untracked files are marked as working files.
- `batch_size` defaults to 100 records per project. The writer stops SQL work
  at 4.5 seconds to reserve time for commit or rollback. Reduce the batch size
  if timeout errors recur.
- All callers sharing a database use its adjacent `.ingest.lock` file.
  Overlapping runs skip. Configuration and destination errors fail the CLI.
  Source errors are logged and the next run retries those sources. Check
  `failed_task_dbs` and `failed_repos` even when the exit status is zero.
