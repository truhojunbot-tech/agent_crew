"""Shared ADR-004 conformance gate for CLI and server auto-merge."""

import json
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Optional

import click

from agent_crew.cea.wiring import capability_registry_path


_PRIVATE_FLEET_IMPORT = re.compile(r"^\s*(?:from|import)\s+alfred(?:\.|\s|$)")
# Split the project name so an added line containing this detector is not evidence.
_PRIVATE_HOME_LITERAL = re.compile(
    r"""(['"])[^'"\n]*?/home/[^/'"\s]+/""" + "alf" + r"""red/[^'"\n]*?\1""")


def _registry_capability_for_paths(project: str, paths: set[str], registry_path: str,
                                   *, repo: str = "") -> str:
    """Find the one active, project-owned capability best supported by changed paths."""
    if not paths or not registry_path:
        return ""
    try:
        with open(registry_path, encoding="utf-8") as fh:
            records = json.load(fh)["records"]
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    if not isinstance(records, list):
        return ""

    def locations(value: object) -> list[str]:
        if isinstance(value, list):
            return [path for item in value for path in locations(item)]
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

    def matches(changed: str, registered: str) -> bool:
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

    norm_project = project.lower().replace("-", "_")
    scored = []
    for record in records:
        if not isinstance(record, dict):
            continue
        if str(record.get("owning_project", "")).lower().replace("-", "_") != norm_project:
            continue
        if str(record.get("lifecycle_state", "")).lower() in {
                "withdrawn", "deprecated", "superseded"}:
            continue
        cap_id = record.get("capability_id")
        if not isinstance(cap_id, str) or not cap_id:
            continue
        registered_paths = set(locations(record.get("implementation_location")))
        for field in ("identifiers", "public_interface"):
            registered_paths.update(locations(record.get(field)))
        for evidence in record.get("evidence") or []:
            if isinstance(evidence, dict):
                registered_paths.update(locations(evidence.get("path")))
        score = sum(any(matches(path, registered) for registered in registered_paths)
                    for path in paths)
        if score:
            scored.append((score, cap_id))
    if not scored:
        return ""
    scored.sort(reverse=True)
    return scored[0][1] if len(scored) == 1 or scored[0][0] > scored[1][0] else ""


def validate_recorded_pass_receipt(
    record,
    head_sha: str,
    *,
    pinned_receipt: Optional[dict] = None,
) -> tuple[Optional[dict], str]:
    """Validate a test task's persisted PASS receipt structure and optional pin.

    Unlike head-only fallback, this always requires a complete, intact receipt
    with a non-empty tested ``base_sha`` matching ``head_sha`` (and ``pinned_receipt``
    when provided). Returns ``(receipt_dict, "")`` or ``(None, reason)``.
    """
    from agent_crew.script_tester import validate_receipt

    if not isinstance(record, dict) or record.get("outcome") != "PASSED":
        return None, "test_not_passed"
    if not isinstance(head_sha, str) or not head_sha.strip() or record.get("head_sha") != head_sha:
        return None, "head_changed"
    receipt = record.get("receipt")
    if not isinstance(receipt, dict):
        return None, "receipt_missing"
    base_sha = receipt.get("base_sha")
    if not isinstance(base_sha, str) or not base_sha.strip():
        return None, "missing_tested_base"
    rec_base = record.get("base_sha")
    if rec_base is not None and rec_base != base_sha:
        return None, "receipt_corrupt"
    if receipt.get("head_sha") != head_sha:
        return None, "head_changed"
    reason = validate_receipt(record, receipt)
    if reason:
        return None, reason
    if pinned_receipt is not None:
        if not isinstance(pinned_receipt, dict) or receipt != pinned_receipt:
            return None, "receipt_mismatch"
    return dict(receipt), ""


def test_pass_for_head(queue, review_task_id: str, pr_number: int,
                       head_sha: str, *, expected=None, refusal=None,
                       head_only: bool = False,
                       test_task_id: Optional[str] = None,
                       pinned_receipt: Optional[dict] = None,
                       require_receipt_base: bool = False) -> bool:
    """Require a persisted, structured test PASS for the approved PR revision.

    ``head_only`` is the pre-receipt rule for destinations outside the receipt
    path (proven non-strict, unprotected, or review check not required; #1116).
    Unknown protection must be refused by the caller, never passed as head_only.

    When ``test_task_id`` is provided (republish path), only that exact test
    task is validated (siblings under the same review/PR/head are never
    substituted). When ``require_receipt_base`` or ``pinned_receipt`` is set,
    a missing base or mismatched recorded receipt is refused even under
    ``head_only`` fallback.
    """
    from agent_crew.script_tester import validate_receipt, RECEIPT_ROLLBACK_ENV
    strict_pin = require_receipt_base or pinned_receipt is not None
    rollback = (not strict_pin) and (head_only or os.getenv(RECEIPT_ROLLBACK_ENV) == "1")
    if refusal is not None:
        refusal["reason"] = "receipt_missing"
    if not rollback and not strict_pin and expected is None:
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
    if test_task_id is not None:
        pinned_task = queue.get_eligible_task(test_task_id)
        candidates = [pinned_task] if pinned_task is not None else []
    else:
        candidates = queue.list_test_tasks_for_pr(pr_number, review_task_id, head_sha)
    for task in candidates:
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
            if strict_pin:
                valid_receipt, rec_reason = validate_recorded_pass_receipt(
                    record, head_sha, pinned_receipt=pinned_receipt)
                if rec_reason:
                    if refusal is not None:
                        refusal["reason"] = rec_reason
                    return False
                if head_only or os.getenv(RECEIPT_ROLLBACK_ENV) == "1":
                    if refusal is not None:
                        refusal["reason"] = "strict_receipt_required"
                    return False
                if expected is None:
                    if refusal is not None:
                        refusal["reason"] = "receipt_inputs_missing"
                    return False
                reason = validate_receipt(record, expected)
                if not reason and pinned_receipt is not None:
                    reason = validate_receipt(
                        {"outcome": "PASSED", "head_sha": head_sha, "receipt": pinned_receipt},
                        expected)
                if refusal is not None:
                    refusal["reason"] = reason
                return not reason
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
                == prior.get("verdict")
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
    if isinstance(ctx.get("capability_id"), str) and ctx["capability_id"].strip():
        change["capability_id"] = ctx["capability_id"].strip()
        change["evidence_source"]["capability_id"] = "context"
    else:
        change["capability_id"] = (project.replace("_", "-") +
                                   (f".issue-{issue}" if issue else f".pr-{pr_number}"))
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
                change["text"] += "\n" + "\n".join(sorted(paths)[:20])
            if change["evidence_source"]["capability_id"] == "derived":
                cap_id = _registry_capability_for_paths(
                    project, paths, capability_registry_path(os.environ), repo=repo)
                if cap_id:
                    change["capability_id"] = cap_id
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
    click.echo(f"  Conformance gate: {verdict} — receipt {receipt_path}")
    decision = _record_conformance_gate(
        queue, task_id, record,
        f"conformance gate {error or verdict} on PR #{pr_number}; receipt {receipt_path}")
    if verdict == "REVIEW" and decision:
        body = (f"**Conformance gate (ADR-004, PRE_MERGE): REVIEW** — merging, "
                f"reviewer must address this receipt.\n\n"
                f"task `{task_id}` · receipt `{receipt_path}` · sha256 `{record['receipt_sha256']}`"
                + (f"\n\nerror: {error}" if error else "")
                + f"\n\n```json\n{receipt_bytes.decode('utf-8', 'replace')[:6000]}\n```")
        if not github.post_pr_comment(pr_number, body, repo=repo):
            click.echo("Warning: could not post conformance gate receipt to the PR")
    return decision
