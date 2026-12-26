"""Shared ADR-004 conformance gate for CLI and server auto-merge."""

import json
import os
import re
import subprocess
from dataclasses import dataclass

import click

from agent_crew.cea.wiring import capability_registry_path


_PRIVATE_FLEET_IMPORT = re.compile(r"^\s*(?:from|import)\s+alfred(?:\.|\s|$)")
# Split the project name so an added line containing this detector is not evidence.
_PRIVATE_HOME_LITERAL = re.compile(
    r"""(['"])[^'"\n]*?/home/[^/'"\s]+/""" + "alf" + r"""red/[^'"\n]*?\1""")


_RETIRED_STATES = {"withdrawn", "deprecated", "superseded", "retired", "archived"}
# What the gate's provider (admission_inputs.capability) treats as retired; it
# blocks a declared one as RETIRED_COMPONENT. "retired"/"archived" read as live.
_GATE_RETIRED_STATES = {"withdrawn", "deprecated", "superseded"}


def _registry_locations(value: object) -> list[str]:
    if isinstance(value, list):
        return [path for item in value for path in _registry_locations(item)]
    if not isinstance(value, str):
        return []
    expanded = [value]
    while any("{" in item for item in expanded):
        next_items = []
        for item in expanded:
            group = re.search(r"\{([^{}]+)\}", item)
            if group:
                next_items.extend(item[:group.start()] + part.strip() + item[group.end():]
                                  for part in group.group(1).split(","))
            else:
                next_items.append(item)
        if next_items == expanded:
            break
        expanded = next_items
    return [part.strip().replace("\\", "/").removeprefix("./")
            for item in expanded for part in re.split(r"[,;]", item) if part.strip()]


def _registry_location_matches(changed: str, registered: str, repo: str) -> bool:
    changed = changed.replace("\\", "/").removeprefix("./")
    qualified = re.match(r"^([^/:\s]+/[^/:\s]+):", registered)
    if qualified:
        if qualified.group(1).lower() != repo.lower():
            return False
        registered = registered[qualified.end():].removeprefix("./")
    if registered.endswith("/"):
        return changed.startswith(registered)
    if qualified:
        return bool(registered and changed == registered)
    return bool(registered and (changed == registered or
                changed.endswith("/" + registered)))


def _registry_records(registry_path: str) -> list | None:
    if not registry_path:
        return None
    try:
        with open(registry_path, encoding="utf-8") as fh:
            records = json.load(fh)["records"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return records if isinstance(records, list) else None


def _active_registry_records(records: list):
    """(capability_id, owner, implementation locations, all locations) of live records."""
    for record in records:
        if not isinstance(record, dict):
            continue
        if (str(record.get("lifecycle_state", "")).lower() in _RETIRED_STATES
                or record.get("superseded_by")):
            continue
        cap_id = record.get("capability_id")
        if not isinstance(cap_id, str) or not cap_id:
            continue
        implementation = set(_registry_locations(record.get("implementation_location")))
        registered = set(implementation)
        for field in ("identifiers", "public_interface"):
            registered.update(_registry_locations(record.get(field)))
        for evidence in record.get("evidence") or []:
            if isinstance(evidence, dict):
                registered.update(_registry_locations(evidence.get("path")))
        owner = str(record.get("owning_project", "")).lower().replace("-", "_")
        yield cap_id, owner, implementation, registered


def _registry_capability_for_paths(project: str, paths: set[str], registry_path: str,
                                   *, repo: str = "") -> str:
    """Find the one active, project-owned capability best supported by changed paths."""
    if not paths:
        return ""
    records = _registry_records(registry_path)
    if records is None:
        return ""
    norm_project = project.lower().replace("-", "_")
    scored = []
    for cap_id, owner, _, registered_paths in _active_registry_records(records):
        if owner != norm_project:
            continue
        score = sum(any(_registry_location_matches(path, registered, repo)
                        for registered in registered_paths)
                    for path in paths)
        if score:
            scored.append((score, cap_id))
    if not scored:
        return ""
    scored.sort(reverse=True)
    return scored[0][1] if len(scored) == 1 or scored[0][0] > scored[1][0] else ""


def _is_support_path(path: str) -> bool:
    """Tests and docs never make a change unregistered (#1341)."""
    parts = path.replace("\\", "/").removeprefix("./").split("/")
    return (parts[0] in {"tests", "test", "docs"}
            or parts[-1].lower().endswith((".md", ".rst")))


def _norm_project(project: object) -> str:
    return str(project or "").lower().split("/")[-1].replace("-", "_")


def _implementation_covers(changed: str, location: str, owner: str, project: str,
                           repo: str) -> bool:
    """The gate's path rule (contract_registry._changed_path_in_location).

    A ``proj:`` entry belongs to that project's repository and an unscoped one to
    the record owner's, so only entries resolving to ``project`` can name a
    changed file. ``owner/repo:`` entries must name ``repo``. Matches are exact
    files or directory prefixes; never a basename suffix.
    """
    changed = os.path.normpath(changed.strip().replace("\\", "/").removeprefix("./"))
    qualified = re.match(r"^([^/:\s]+/[^/:\s]+):(.*)$", location)
    scoped = None if qualified else re.match(r"^([A-Za-z0-9_-]+):(.*)$", location)
    if qualified:
        if not repo or qualified.group(1).lower() != repo.lower():
            return False
        location = qualified.group(2)
    elif _norm_project(scoped.group(1) if scoped else owner) != _norm_project(project):
        return False
    elif scoped:
        location = scoped.group(2)
    location = re.sub(r"/\s+\([^)]*\)$", "/", location.strip()).removeprefix("./")
    if not location or location.startswith(("/", "~")):
        return False
    directory = location.endswith("/")
    location = os.path.normpath(location)
    return changed == location or (directory and changed.startswith(location + "/"))


def _registry_capabilities_by_path(project: str, paths: set[str], registry_path: str,
                                   *, repo: str = "") -> dict | None:
    """#1341: attribute every changed path to the records whose
    ``implementation_location`` covers it, by the gate's repository rules.

    Returns None when the registry cannot be read. Otherwise:

    * ``foreign_paths`` — paths an active record of another owner implements.
      The caller must not declare an own capability then: a found own
      declaration narrows the gate's foreign matches and would hide OWNER_CONFLICT.
    * ``unregistered_paths`` — non-test, non-doc paths no own record implements.
      Identifiers, interfaces and evidence paths are not implementation coverage.
    * ``capability_id`` — the one own record implementing every non-support path.
    * ``split_capabilities`` — set instead when no single record implements every
      non-support path. The gate evaluates one declaration, so a split is not
      declared and must be reviewed.
    * ``support_only`` — every path is a test/doc and none maps to a record.
    * ``own_capabilities`` — the project's active records.
    * ``inactive_capabilities`` — IDs known only as retired, withdrawn or
      superseded records, with their state. Unknown IDs are not listed.

    Retired, withdrawn or superseded records are never selected.
    """
    records = _registry_records(registry_path)
    if records is None:
        return None
    norm_project = _norm_project(project)
    own, foreign = [], []
    for cap_id, owner, implementation, _ in _active_registry_records(records):
        (own if owner == norm_project else foreign).append((cap_id, owner, implementation))
    active = {cap_id for cap_id, _, _ in own + foreign}
    inactive = {
        r["capability_id"]: str(r.get("lifecycle_state") or "").lower()
        or ("superseded" if r.get("superseded_by") else "inactive")
        for r in records
        if isinstance(r, dict) and isinstance(r.get("capability_id"), str)
        and r["capability_id"] and r["capability_id"] not in active}

    def covering(path, entries):
        hits = {}
        for cap_id, owner, implementation in entries:
            matched = [loc for loc in implementation
                       if _implementation_covers(path, loc, owner, project, repo)]
            if matched:
                hits[cap_id] = max(len(loc) for loc in matched)
        return hits

    by_path: dict[str, dict[str, int]] = {}
    foreign_paths: dict[str, list[str]] = {}
    unregistered, excluded = [], []
    breadth = {cap_id: len(implementation) for cap_id, _, implementation in own}
    suite = sorted(cap for cap, _, _ in own if cap.endswith(".test-suite"))
    core = sorted(p for p in paths if not _is_support_path(p))
    for path in sorted(paths):
        foreign_hits = covering(path, foreign)
        if foreign_hits:
            foreign_paths[path] = sorted(foreign_hits)
        hits = covering(path, own)
        if not hits and _is_support_path(path):
            if suite:
                hits = {suite[0]: 0}
            else:
                excluded.append(path)
                continue
        if not hits:
            unregistered.append(path)
            continue
        by_path[path] = hits
    primary, split = "", []
    attributed = [by_path[p] for p in (core or sorted(by_path)) if p in by_path]
    if attributed and not unregistered and not foreign_paths:
        common = set.intersection(*(set(hits) for hits in attributed))
        if common:
            # The longer matched locations, then the narrower record; id last.
            primary = min(common, key=lambda cap: (
                -sum(hits[cap] for hits in attributed), breadth.get(cap, 0), cap))
        elif core:
            split = sorted({cap for hits in attributed for cap in hits})
        elif suite:
            primary = suite[0]
    return {"capability_id": primary,
            "capabilities": sorted({cap for hits in by_path.values() for cap in hits}),
            "path_capabilities": {p: sorted(hits) for p, hits in by_path.items()},
            "split_capabilities": split,
            "support_only": bool(paths) and not by_path and not unregistered
                            and not foreign_paths,
            "unregistered_paths": unregistered,
            "foreign_paths": foreign_paths,
            "excluded_paths": excluded,
            "own_capabilities": sorted(breadth),
            "inactive_capabilities": inactive}


def test_pass_for_head(queue, review_task_id: str, pr_number: int,
                       head_sha: str, *, expected=None, refusal=None,
                       head_only: bool = False) -> bool:
    """Require a persisted, structured test PASS for the approved PR revision.

    ``head_only`` is the pre-receipt rule for destinations outside the receipt
    path (proven non-strict, unprotected, or review check not required; #1116).
    Unknown protection must be refused by the caller, never passed as head_only.
    """
    from agent_crew.script_tester import validate_receipt, RECEIPT_ROLLBACK_ENV
    rollback = head_only or os.getenv(RECEIPT_ROLLBACK_ENV) == "1"
    if refusal is not None:
        refusal["reason"] = "receipt_missing"
    if not rollback and expected is None:
        if refusal is not None:
            refusal["reason"] = "receipt_inputs_missing"
        return False
    if not review_task_id or not head_sha:
        return False
    review = queue.get_eligible_task(review_task_id)
    if review is None or review.task_type != "review":
        return False
    review_ctx = review.context if isinstance(review.context, dict) else {}
    if (review_ctx.get("pr_number") != pr_number
            or (review_ctx.get("reviewed_sha") or review_ctx.get("expected_head_sha")) != head_sha):
        return False
    for task in queue.list_test_tasks_for_pr(pr_number, review_task_id, head_sha):
        if task.task_type != "test":
            continue
        ctx = task.context if isinstance(task.context, dict) else {}
        if (ctx.get("prev_task_id") != review_task_id
                or ctx.get("pr_number") != pr_number
                or (ctx.get("reviewed_sha") or ctx.get("expected_head_sha")) != head_sha):
            continue
        info = task.error_info if isinstance(task.error_info, dict) else {}
        record = info.get("script_test")
        if (task.status == "completed" and task.pr_number == pr_number
                and isinstance(record, dict)
                and record.get("outcome") == "PASSED"
                and record.get("head_sha") == head_sha):
            reason = "" if rollback else validate_receipt(record, expected)
            if refusal is not None:
                refusal["reason"] = reason
            if not reason:
                return True
    return False


@dataclass(frozen=True)
class ConformancePersistenceFailure:
    """No durable verdict. Preserve the original exception for leased replay."""

    error: Exception

    def __bool__(self) -> bool:
        return False


def _record_conformance_gate(queue, task_id: str, record: dict,
                             block_reason: str = "") -> bool | ConformancePersistenceFailure:
    from agent_crew.queue import retry_on_sqlite_lock

    extra = {"conformance_gate": record}
    try:
        if record["merge_allowed"]:
            written = retry_on_sqlite_lock(queue.patch_context, task_id, extra)
        else:
            written = retry_on_sqlite_lock(queue.mark_needs_human, task_id, block_reason, extra)
        if not written:
            raise RuntimeError(f"conformance receipt not saved for {task_id}")
    except Exception as exc:
        return ConformancePersistenceFailure(exc)
    return record["merge_allowed"]


def _conformance_gate_allows_merge(queue, task_id: str, *, project: str,
                                   pr_number: int, title: str, task_desc: str,
                                   issue: int | None, receipt_dir: str,
                                   repo: str) -> bool | ConformancePersistenceFailure:
    """#588: run the ADR-004 conformance gate (``--enforce``) before auto-merge.

    ``AGENT_CREW_CONFORMANCE_GATE_CMD`` must name the gate command prefix;
    an absent command blocks automatic merge.
    The verdict, receipt path and sha are recorded on ``task_id``:

    * ALLOW  — merge.
    * REVIEW — merge, and post the receipt as a PR comment for the reviewer.
      Gate errors, timeouts, and unavailable evidence block merge.
    * BLOCK (exit 10) — do not merge; the task goes to ``needs_human``.

    Pass the raw queue. This helper owns the SQLite retry budget. Only a
    recorded decision returns a bool, so a failed write cannot imply BLOCK.
    """
    from agent_crew.queue import is_sqlite_locked_error, retry_on_sqlite_lock

    prefix = os.environ.get("AGENT_CREW_CONFORMANCE_GATE_CMD", "").strip()
    if not prefix:
        reason = "conformance gate not configured"
        return _record_conformance_gate(queue, task_id, {
            "error": reason, "merge_allowed": False, "pr_number": pr_number}, reason)
    import hashlib
    import shlex
    from agent_crew import github
    ctx: dict = {}
    evidence_error = ""
    unregistered_paths: list[str] = []
    split_capabilities: list[str] = []
    foreign_paths: dict = {}
    rejected_declaration: dict = {}
    support_only = False
    inactive_declaration = ""
    try:
        ctx = retry_on_sqlite_lock(queue.get_task_context, task_id, compact=True) or {}
    except Exception as exc:
        if is_sqlite_locked_error(exc):
            return ConformancePersistenceFailure(exc)
        evidence_error = f"task context unavailable: {exc}"
    try:
        head_sha = github.pr_head_sha(pr_number, repo=repo, timeout=5)
    except Exception as exc:
        head_sha = ""
        evidence_error = f"PR head unavailable: {exc}"
    if not head_sha:
        evidence_error = "PR head unavailable"
    prior = ctx.get("conformance_gate") if isinstance(ctx, dict) else None
    if (head_sha and isinstance(prior, dict)
            and prior.get("pr_number") == pr_number
            and prior.get("head_sha") == head_sha
            and prior.get("verdict") in ("ALLOW", "REVIEW", "BLOCK")):
        receipt_path = prior.get("receipt_path")
        try:
            with open(receipt_path, "rb") as fh:
                receipt_bytes = fh.read()
            receipt = json.loads(receipt_bytes)
            receipt_matches = (
                hashlib.sha256(receipt_bytes).hexdigest() == prior.get("receipt_sha256")
                and isinstance(receipt, dict) and not receipt.get("error")
                and str(receipt.get("verdict") or receipt.get("decision") or "").upper()
                == (prior.get("gate_verdict") or prior.get("verdict"))
                and prior.get("verdict") in ("ALLOW", "REVIEW"))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            receipt_matches = False
        if receipt_matches and not prior.get("error"):
            return bool(prior.get("merge_allowed") is True)
    change = {
        "stage": "PRE_MERGE",
        "project": project,
        "text": "\n".join([title, *task_desc.splitlines()[:5]]).strip(),
        "change_type": ctx.get("change_type") if ctx.get("change_type") in ("create", "modify") else "modify",
        "owner_evidence": {"project": project,
                           "ref": f"issue#{issue}" if issue else f"pr#{pr_number}"},
        "evidence_source": {},
    }
    derived_capability = (project.replace("_", "-") +
                          (f".issue-{issue}" if issue else f".pr-{pr_number}"))
    if isinstance(ctx.get("capability_id"), str) and ctx["capability_id"].strip():
        change["capability_id"] = ctx["capability_id"].strip()
        change["evidence_source"]["capability_id"] = "context"
    else:
        change["capability_id"] = derived_capability
        change["evidence_source"]["capability_id"] = "derived"
        if issue:
            try:
                issue_result = subprocess.run(
                    ["gh", "issue", "view", str(issue), "--repo", repo,
                     "--json", "body", "--jq", ".body"],
                    capture_output=True, text=True, timeout=5)
                if issue_result.returncode == 0:
                    declared = re.search(
                        r"^capability(?:_id)?:\s*([A-Za-z0-9][A-Za-z0-9_.:-]*)",
                        issue_result.stdout or "", re.IGNORECASE | re.MULTILINE)
                    if declared:
                        change["capability_id"] = declared.group(1)
                        change["evidence_source"]["capability_id"] = "issue"
            except Exception:
                pass
    if isinstance(ctx.get("role"), str) and ctx["role"].strip():
        change["role"] = ctx["role"].strip()
        change["evidence_source"]["role"] = "context"
    else:
        change["role"] = "implementer"
        change["evidence_source"]["role"] = "derived"
    if isinstance(ctx.get("portable_core"), bool):
        change["portable_core"] = ctx["portable_core"]
        change["evidence_source"]["portable_core"] = "context"
    if isinstance(ctx.get("dependencies"), list):
        change["dependencies"] = ctx["dependencies"]
        change["evidence_source"]["dependencies"] = "context"
    try:
        diff = subprocess.run(
            ["gh", "pr", "diff", str(pr_number), "--repo", repo, "--patch"],
            capture_output=True, text=True, timeout=30)
        if diff.returncode == 0 and diff.stdout.strip():
            paths, private_files = set(), set()
            path = ""
            for line in diff.stdout.splitlines():
                if line.startswith("diff --git "):
                    parts = shlex.split(line[len("diff --git "):])
                    path = parts[1][2:] if len(parts) == 2 and parts[1].startswith("b/") else ""
                    if path:
                        paths.add(path)
                elif line.startswith("+++ b/"):
                    path = line[6:]
                    paths.add(path)
                elif line.startswith("+") and not line.startswith("+++") and path.startswith("src/agent_crew/"):
                    added = line[1:]
                    if not added.lstrip().startswith("#") and (
                            _PRIVATE_FLEET_IMPORT.search(added) or
                            _PRIVATE_HOME_LITERAL.search(added)):
                        private_files.add(path)
            if paths:
                change["changed_paths"] = sorted(paths)
                # Core paths first: docs sorting ahead of src/ must not push
                # the implementation files out of the gate's matched text.
                change["text"] += "\n" + "\n".join(
                    sorted(paths, key=lambda p: (_is_support_path(p), p))[:20])
            mapping = _registry_capabilities_by_path(
                project, paths, capability_registry_path(os.environ), repo=repo)
            if mapping is not None:
                change["path_capabilities"] = mapping["path_capabilities"]
                for key in ("unregistered_paths", "foreign_paths", "excluded_paths",
                            "split_capabilities"):
                    if mapping[key]:
                        change[key] = mapping[key]
                unregistered_paths = mapping["unregistered_paths"]
                split_capabilities = mapping["split_capabilities"]
                foreign_paths = mapping["foreign_paths"]
                support_only = mapping["support_only"]
                if support_only:
                    change["support_only"] = True
                if foreign_paths:
                    # The gate finds owners by text, so a neutral title hid the
                    # foreign record its path overlap check needs (#1341).
                    change["text"] += "\n" + "\n".join(
                        sorted({c for caps in foreign_paths.values() for c in caps}))
                source = change["evidence_source"]["capability_id"]
                declared = change["capability_id"]
                inactive_state = mapping["inactive_capabilities"].get(declared, "")
                if source != "derived" and inactive_state in _GATE_RETIRED_STATES:
                    # The gate blocks this declaration as RETIRED_COMPONENT itself.
                    inactive_declaration = inactive_state
                elif source != "derived" and inactive_state:
                    # The gate reads this state as live: found and own, the
                    # declaration would narrow its foreign matches and authorize.
                    change["rejected_declaration"] = {
                        "capability_id": declared, "source": source,
                        "lifecycle_state": mapping["inactive_capabilities"][declared],
                        "foreign_paths": sorted(foreign_paths), "uncovered_paths": []}
                    rejected_declaration = change["rejected_declaration"]
                    change["capability_id"] = derived_capability
                    change["evidence_source"]["capability_id"] = "derived"
                elif source != "derived" and declared in mapping["own_capabilities"]:
                    # An explicit declaration wins only when the paths agree:
                    # found and own, the gate narrows foreign matches to it and
                    # never sees an uncovered or split path. An unknown ID is
                    # UNREGISTERED_MODIFY at the gate already.
                    rejected = [p for p in sorted(paths) if not _is_support_path(p)
                                and declared not in mapping["path_capabilities"].get(p, ())]
                    if foreign_paths or rejected:
                        change["rejected_declaration"] = {
                            "capability_id": declared, "source": source,
                            "foreign_paths": sorted(foreign_paths), "uncovered_paths": rejected}
                        rejected_declaration = change["rejected_declaration"]
                        change["capability_id"] = derived_capability
                        change["evidence_source"]["capability_id"] = "derived"
                elif source == "derived" and mapping["capability_id"]:
                    change["capability_id"] = mapping["capability_id"]
                    change["evidence_source"]["capability_id"] = "registry_path"
            if "portable_core" not in change:
                change["portable_core"] = any(p.startswith("src/agent_crew/") for p in paths)
                change["evidence_source"]["portable_core"] = "derived"
            if "dependencies" not in change:
                change["dependencies"] = [
                    {"kind": "private_fleet", "project": "alfred", "file": p}
                    for p in sorted(private_files)]
                change["evidence_source"]["dependencies"] = "derived"
        else:
            evidence_error = "PR diff unavailable"
    except Exception as exc:
        evidence_error = f"PR diff unavailable: {exc}"
    stem = os.path.join(receipt_dir, f"{task_id}-pr{pr_number}")
    change_path, receipt_path = f"{stem}.change.json", f"{stem}.receipt.json"
    verdict, error, exit_code = "REVIEW", evidence_error, None
    gate_verdict, gate_reason, effective_reason = "", "", ""
    try:
        os.makedirs(receipt_dir, exist_ok=True)
        with open(change_path, "w") as fh:
            json.dump(change, fh, indent=2)
        if os.path.exists(receipt_path):
            os.remove(receipt_path)
        cmd = shlex.split(prefix) + ["capability-conformance-check", "--input", change_path,
                                     "--receipt", receipt_path, "--enforce"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        exit_code = r.returncode
        if exit_code == 10:
            verdict = "BLOCK"
        elif exit_code != 0:
            error = f"gate exit {exit_code}: {(r.stderr or r.stdout).strip()[-500:]}"
        else:
            with open(receipt_path) as fh:
                raw = json.load(fh)
            if not isinstance(raw, dict):
                raise ValueError("gate receipt is not an object")
            if raw.get("error"):
                error = f"gate receipt error: {raw['error']}"
            reported = str(raw.get("verdict") or raw.get("decision") or "").upper()
            if reported in ("ALLOW", "REVIEW"):
                verdict = reported
            else:
                error = f"gate verdict {reported!r} with exit 0"
            reason = str(raw.get("reason") or "")
            if not error and foreign_paths:
                # Confirmed by the gate's own path rules. The gate cannot resolve
                # owner/repo: locations and falls back to keyword overlap (#1341).
                gate_verdict, gate_reason, verdict = verdict, reason, "BLOCK"
                effective_reason = "OWNER_CONFLICT"
            elif not error and (inactive_declaration
                                or rejected_declaration.get("lifecycle_state")):
                # The gate blocks a retired declaration only when its text names
                # it; the registry already says it is not live.
                gate_verdict, gate_reason, verdict = verdict, reason, "BLOCK"
                effective_reason = "RETIRED_COMPONENT"
            elif not error and split_capabilities and verdict == "ALLOW":
                # The gate reads one declaration; a split never earns ALLOW.
                gate_verdict, gate_reason, verdict = verdict, reason, "REVIEW"
            elif (not error and support_only and verdict == "REVIEW"
                  and reason == "UNREGISTERED_MODIFY" and not raw.get("retired_matches")):
                # Tests/docs alone with no suite record: every BLOCK check ran
                # before UNREGISTERED_MODIFY, and there is no capability to register.
                gate_verdict, gate_reason, verdict = verdict, reason, "ALLOW"
    except subprocess.TimeoutExpired:
        error = "gate timeout after 30s"
    except Exception as exc:
        error = f"gate error: {exc}"
    receipt_error = False
    try:
        if error or not os.path.exists(receipt_path):
            with open(receipt_path, "w") as fh:
                json.dump({"verdict": verdict, "error": error, "source": "agent_crew"}, fh, indent=2)
        with open(receipt_path, "rb") as fh:
            receipt_bytes = fh.read()
    except OSError as exc:
        # Keep failure evidence at a usable fallback path; merge stays blocked.
        import tempfile
        error = f"{error}; receipt error: {exc}".strip("; ")
        receipt_error = True
        fd, receipt_path = tempfile.mkstemp(prefix="agent_crew_conformance_", suffix=".json")
        with os.fdopen(fd, "w") as fh:
            json.dump({"verdict": verdict, "error": error, "source": "agent_crew"}, fh, indent=2)
        with open(receipt_path, "rb") as fh:
            receipt_bytes = fh.read()
    merge_allowed = verdict != "BLOCK" and not error and not receipt_error
    record = {"verdict": verdict, "receipt_path": receipt_path,
              "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
              "exit_code": exit_code, "pr_number": pr_number,
              "merge_allowed": merge_allowed}
    if head_sha:
        record["head_sha"] = head_sha
    if error:
        record["error"] = error
    if unregistered_paths:
        record["unregistered_paths"] = unregistered_paths
    if split_capabilities:
        record["split_capabilities"] = split_capabilities
    if foreign_paths:
        record["foreign_paths"] = foreign_paths
    if rejected_declaration:
        record["rejected_declaration"] = rejected_declaration
    if support_only:
        record["support_only"] = True
    if gate_verdict:
        record["gate_verdict"], record["gate_reason"] = gate_verdict, gate_reason
    if effective_reason:
        record["effective_reason"] = effective_reason
    click.echo(f"  Conformance gate: {verdict} — receipt {receipt_path}")
    decision = _record_conformance_gate(
        queue, task_id, record,
        f"conformance gate {error or verdict}"
        + (f" ({effective_reason}; gate said {gate_verdict}/{gate_reason})"
           if effective_reason else "")
        + f" on PR #{pr_number}; receipt {receipt_path}")
    if verdict == "REVIEW" and decision:
        body = (f"**Conformance gate (ADR-004, PRE_MERGE): REVIEW** — merging, "
                f"reviewer must address this receipt.\n\n"
                f"task `{task_id}` · receipt `{receipt_path}` · sha256 `{record['receipt_sha256']}`"
                + (f"\n\nerror: {error}" if error else "")
                + (f"\n\nunregistered paths (no registry record covers them): "
                   + ", ".join(f"`{p}`" for p in unregistered_paths)
                   if unregistered_paths else "")
                + (f"\n\nsplit change: no single registry record implements every "
                   f"changed path and the gate reads one declaration, so none was declared. Records: "
                   + ", ".join(f"`{c}`" for c in split_capabilities)
                   if split_capabilities else "")
                + (f"\n\ndeclared capability `{rejected_declaration['capability_id']}` "
                   f"({rejected_declaration['source']}) was not sent: the changed paths "
                   f"do not all belong to it"
                   if rejected_declaration else "")
                + f"\n\n```json\n{receipt_bytes.decode('utf-8', 'replace')[:6000]}\n```")
        if not github.post_pr_comment(pr_number, body, repo=repo):
            click.echo("Warning: could not post conformance gate receipt to the PR")
    return decision
