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
_SHA40_RE = re.compile(r"[0-9a-fA-F]{40}")
_DESIGN_CONFORMANCE_HEADING = re.compile(
    r"^[ \t]*#{1,6}[ \t]+Design[ \t]+conformance\b[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)
_MARKDOWN_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+\S", re.MULTILINE)
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([^\s`~]*)[ \t]*$")
_INVALID_DESIGN_CONFORMANCE = object()


def _task_bound_to_pr(task, pr_number: int) -> bool:
    """Return True when ``task`` is bound exclusively to ``pr_number``."""
    ctx = task.context if isinstance(task.context, dict) else {}
    values: list[int] = []
    for raw in (getattr(task, "pr_number", None), ctx.get("pr_number")):
        if raw is None or raw == "":
            continue
        if isinstance(raw, bool):
            return False
        if isinstance(raw, int):
            values.append(raw)
        elif isinstance(raw, str) and raw.isdigit():
            values.append(int(raw))
        else:
            return False
    return bool(values) and all(val == int(pr_number) for val in values)


@dataclass(frozen=True)
class ConformancePersistenceFailure:
    """No durable verdict. Preserve the original exception for leased replay."""

    error: Exception

    def __bool__(self) -> bool:
        return False


@dataclass(frozen=True)
class MergeLineage:
    """Resolved merge gate lineage (implement-rooted or review-rooted; #1456)."""

    kind: str
    root_task: object
    review_task: object
    ancestors: dict
    error: str = ""


def resolve_merge_lineage(queue, review_task_id: str, pr_number: int,
                          head_sha: str = "", *, head_sha_fn=None) -> MergeLineage:
    """Resolve the lineage for auto-merge: implement-rooted (unchanged) or review-rooted (#1456).

    A review-rooted lineage is accepted only when its root is a crew review row
    with no predecessor (``prev_task_id``/``retry_of``/``original_task_id``),
    every task in the review chain is bound to ``pr_number``, and ``review_task``
    (the root or its r-successor) has verdict ``approve`` at the current PR head.
    """
    from agent_crew.pipeline import _ancestor_tasks_by_id, _lineage_root_task_id

    review_task = queue.get_eligible_task(review_task_id) if review_task_id else None
    tasks_by_id = _ancestor_tasks_by_id(queue, review_task, eligible_only=True)
    root_task = (tasks_by_id.get(_lineage_root_task_id(tasks_by_id, review_task))
                 if review_task else None)
    root_ctx = (root_task.context
                if root_task is not None and isinstance(root_task.context, dict) else {})

    # Implement-rooted path (unchanged). A nonempty predecessor at the stopping
    # point means a missing, quarantined or cyclic edge.
    if (root_task is not None and root_task.task_type == "implement"
            and not root_ctx.get("prev_task_id")):
        return MergeLineage(
            kind="implement", root_task=root_task,
            review_task=review_task, ancestors=tasks_by_id,
        )

    # Review-rooted path (#1456): externally built PRs whose lineage starts at
    # a crew review row with no predecessor.
    if (review_task is None or review_task.task_type != "review"
            or root_task is None or root_task.task_type != "review"
            or any(root_ctx.get(key) for key in ("prev_task_id", "retry_of", "original_task_id"))
            or not all(t.task_type == "review" for t in tasks_by_id.values())):
        return MergeLineage(
            kind="", root_task=root_task, review_task=review_task, ancestors=tasks_by_id,
            error=f"conformance gate lineage unresolved for review {review_task_id}",
        )

    if not all(_task_bound_to_pr(t, pr_number) for t in tasks_by_id.values()):
        return MergeLineage(
            kind="", root_task=root_task, review_task=review_task, ancestors=tasks_by_id,
            error=f"review-rooted lineage not bound to PR #{pr_number} for review {review_task_id}",
        )

    resolved_head = head_sha or (head_sha_fn() if head_sha_fn is not None else "")
    if not resolved_head:
        return MergeLineage(
            kind="", root_task=root_task, review_task=review_task, ancestors=tasks_by_id,
            error="PR head unavailable",
        )

    review_ctx = review_task.context if isinstance(review_task.context, dict) else {}
    reviewed_sha = review_ctx.get("reviewed_sha") or review_ctx.get("expected_head_sha")
    if not isinstance(reviewed_sha, str) or not _SHA40_RE.fullmatch(reviewed_sha):
        return MergeLineage(
            kind="", root_task=root_task, review_task=review_task, ancestors=tasks_by_id,
            error=f"review {review_task_id} lacks reviewed_sha",
        )
    if reviewed_sha.lower() != resolved_head.lower():
        return MergeLineage(
            kind="", root_task=root_task, review_task=review_task, ancestors=tasks_by_id,
            error=f"PR head {resolved_head[:7]} differs from reviewed SHA {reviewed_sha[:7]}",
        )
    if review_task.status != "completed" or review_task.verdict != "approve":
        return MergeLineage(
            kind="", root_task=root_task, review_task=review_task, ancestors=tasks_by_id,
            error=(f"review {review_task_id} is "
                   f"{review_task.verdict or review_task.status or 'without verdict'}"),
        )

    return MergeLineage(
        kind="review", root_task=root_task, review_task=review_task, ancestors=tasks_by_id,
    )


def _lineage_chain(lineage: MergeLineage) -> list:
    """Return review tasks ordered from ``review_task`` back to ``root_task``."""
    chain = []
    current = lineage.review_task
    seen = set()
    while current is not None and current.task_id not in seen:
        seen.add(current.task_id)
        chain.append(current)
        ctx = current.context if isinstance(current.context, dict) else {}
        prev = ctx.get("prev_task_id")
        current = lineage.ancestors.get(prev) if isinstance(prev, str) else None
    return chain


@dataclass(frozen=True)
class _ReviewDesignConformanceDeclaration:
    """One design conformance declaration extracted from a review context or description."""

    source_kind: str  # "context" or "description"
    source_task_id: str
    payload: object
    parse_error: str = ""


def _decode_conformance_object(pairs: list[tuple[str, object]]) -> dict:
    """Reject ambiguous decisions before JSON decoding can discard a value."""
    result = {}
    for key, value in pairs:
        if key in ("verdict", "conforms") and key in result:
            raise ValueError(f"duplicate decision key {key}")
        result[key] = value
    return result


def _extract_description_design_conformance_blocks(
    desc: str,
    task_id: str,
) -> list[_ReviewDesignConformanceDeclaration]:
    """Extract all Design conformance JSON blocks from ``desc``.

    Returns one declaration per parsed JSON block or malformed
    ``## Design conformance`` section. An empty list means no Design
    conformance section was present in ``desc``.
    """
    if not desc:
        return []
    declarations: list[_ReviewDesignConformanceDeclaration] = []
    for heading in _DESIGN_CONFORMANCE_HEADING.finditer(desc):
        section_start = heading.end()
        next_heading = _MARKDOWN_HEADING.search(desc, section_start)
        section_end = next_heading.start() if next_heading else len(desc)
        lines = desc[section_start:section_end].splitlines()

        idx = 0
        found_in_section = False
        while idx < len(lines):
            line = lines[idx]
            if not line.strip():
                idx += 1
                continue
            fence_match = _FENCE_OPEN_RE.match(line)
            if not fence_match:
                if not found_in_section:
                    declarations.append(_ReviewDesignConformanceDeclaration(
                        source_kind="description",
                        source_task_id=task_id,
                        payload=_INVALID_DESIGN_CONFORMANCE,
                        parse_error=(
                            f"malformed design_conformance section on review {task_id}: "
                            "expected json fence"
                        ),
                    ))
                    found_in_section = True
                    break
                # Allow trailing non-fenced review instructions after a valid closed block.
                idx += 1
                continue

            found_in_section = True
            fence_marker = fence_match.group(1)
            fence_lang = fence_match.group(2).lower()
            fence_char = fence_marker[0]
            close_re = re.compile(
                rf"^[ \t]*{re.escape(fence_char)}{{{len(fence_marker)},}}[ \t]*$"
            )
            idx += 1
            body_lines: list[str] = []
            closed = False
            while idx < len(lines):
                if close_re.match(lines[idx]):
                    closed = True
                    idx += 1
                    break
                body_lines.append(lines[idx])
                idx += 1
            if not closed:
                declarations.append(_ReviewDesignConformanceDeclaration(
                    source_kind="description",
                    source_task_id=task_id,
                    payload=_INVALID_DESIGN_CONFORMANCE,
                    parse_error=(
                        f"malformed design_conformance on review {task_id}: "
                        "unclosed json fence"
                    ),
                ))
                break
            if fence_lang != "json":
                declarations.append(_ReviewDesignConformanceDeclaration(
                    source_kind="description",
                    source_task_id=task_id,
                    payload=_INVALID_DESIGN_CONFORMANCE,
                    parse_error=(
                        f"malformed design_conformance on review {task_id}: "
                        "expected json fence"
                    ),
                ))
                continue
            raw_json = "\n".join(body_lines).strip()
            if not raw_json:
                declarations.append(_ReviewDesignConformanceDeclaration(
                    source_kind="description",
                    source_task_id=task_id,
                    payload=_INVALID_DESIGN_CONFORMANCE,
                    parse_error=(
                        f"malformed design_conformance on review {task_id}: "
                        "empty json fence"
                    ),
                ))
                continue
            try:
                parsed = json.loads(raw_json, object_pairs_hook=_decode_conformance_object)
            except ValueError as exc:
                declarations.append(_ReviewDesignConformanceDeclaration(
                    source_kind="description",
                    source_task_id=task_id,
                    payload=_INVALID_DESIGN_CONFORMANCE,
                    parse_error=(
                        f"malformed design_conformance on review {task_id}: "
                        f"invalid json ({exc})"
                    ),
                ))
                continue
            declarations.append(_ReviewDesignConformanceDeclaration(
                source_kind="description",
                source_task_id=task_id,
                payload=parsed,
            ))
        if not found_in_section:
            declarations.append(_ReviewDesignConformanceDeclaration(
                source_kind="description",
                source_task_id=task_id,
                payload=_INVALID_DESIGN_CONFORMANCE,
                parse_error=(
                    f"malformed design_conformance section on review {task_id}: "
                    "empty section"
                ),
            ))
    return declarations


def _extract_review_design_conformance(
    lineage: MergeLineage,
) -> list[_ReviewDesignConformanceDeclaration]:
    """Collect all ``design_conformance`` declarations from context and description on the chain."""
    declarations: list[_ReviewDesignConformanceDeclaration] = []
    for task in _lineage_chain(lineage):
        ctx = task.context if isinstance(task.context, dict) else {}
        if "design_conformance" in ctx:
            declarations.append(_ReviewDesignConformanceDeclaration(
                source_kind="context",
                source_task_id=task.task_id,
                payload=ctx["design_conformance"],
            ))
        desc = task.description if isinstance(getattr(task, "description", None), str) else ""
        declarations.extend(_extract_description_design_conformance_blocks(desc, task.task_id))
    return declarations


def _evaluate_review_design_conformance_declaration(
    decl: _ReviewDesignConformanceDeclaration,
    *,
    pr_number: int,
) -> tuple[bool, str, bool | None, str]:
    """Validate one review design_conformance declaration -> (merge_allowed, verdict, conforms, error)."""
    if decl.parse_error:
        return False, "BLOCK", None, decl.parse_error
    payload = decl.payload
    if payload is _INVALID_DESIGN_CONFORMANCE or not isinstance(payload, dict):
        return (
            False, "BLOCK", None,
            f"invalid design_conformance ({decl.source_kind}) on review {decl.source_task_id}",
        )
    has_conforms = "conforms" in payload
    has_verdict = "verdict" in payload
    if not has_conforms and not has_verdict:
        return (
            False, "BLOCK", None,
            f"invalid design_conformance ({decl.source_kind}) on review {decl.source_task_id}: "
            "missing conforms/verdict",
        )
    conforms: bool | None = None
    if has_conforms:
        if not isinstance(payload["conforms"], bool):
            return (
                False, "BLOCK", None,
                f"invalid design_conformance.conforms ({decl.source_kind}) on review "
                f"{decl.source_task_id}",
            )
        conforms = payload["conforms"]
    reported: str | None = None
    if has_verdict:
        raw_verdict = payload["verdict"]
        if not isinstance(raw_verdict, str):
            return (
                False, "BLOCK", conforms,
                f"invalid design_conformance.verdict ({decl.source_kind}) on review "
                f"{decl.source_task_id}: {raw_verdict!r}",
            )
        reported = raw_verdict.strip().upper()
        if reported not in ("ALLOW", "REVIEW", "BLOCK"):
            return (
                False, "BLOCK", conforms,
                f"invalid design_conformance.verdict ({decl.source_kind}) on review "
                f"{decl.source_task_id}: {reported!r}",
            )
    if conforms is False and reported in ("ALLOW", "REVIEW"):
        return (
            False, "BLOCK", False,
            f"conflicting design_conformance ({decl.source_kind}) on review {decl.source_task_id}: "
            f"conforms=false with verdict={reported}",
        )
    if conforms is True and reported == "BLOCK":
        return (
            False, "BLOCK", True,
            f"conflicting design_conformance ({decl.source_kind}) on review {decl.source_task_id}: "
            "conforms=true with verdict=BLOCK",
        )
    if conforms is False:
        why = str(payload.get("why") or "conforms=false").strip()
        return (
            False, "BLOCK", False,
            f"design_conformance rejected ({decl.source_kind} on review {decl.source_task_id}): {why}",
        )
    if reported == "BLOCK":
        return (
            False, "BLOCK", conforms,
            f"design_conformance verdict BLOCK ({decl.source_kind} on review {decl.source_task_id}) "
            f"on PR #{pr_number}",
        )
    return True, reported or "ALLOW", conforms, ""


def _review_design_conformance_allows_merge(
    queue,
    lineage: MergeLineage,
    *,
    pr_number: int,
    head_sha: str,
) -> bool | ConformancePersistenceFailure:
    """Check review-rooted design conformance or record external skip (#1456).

    When ``design_conformance`` is present anywhere on the review lineage
    (context or description), reconcile every declaration fail-closed. When
    genuinely absent, skip with recorded ``conformance: external_pr_no_implement``.
    Never mutates the completed review row's status to ``needs_human``.
    """
    from agent_crew.queue import retry_on_sqlite_lock

    task_id = lineage.review_task.task_id
    declarations = _extract_review_design_conformance(lineage)
    if not declarations:
        record = {
            "conformance": "external_pr_no_implement",
            "pr_number": int(pr_number),
            "head_sha": head_sha,
            "merge_allowed": True,
            "skipped": True,
        }
        extra = {
            "conformance": "external_pr_no_implement",
            "conformance_gate": record,
        }
        try:
            written = retry_on_sqlite_lock(queue.patch_context, task_id, extra)
            if not written:
                raise RuntimeError(f"conformance skip record not saved for {task_id}")
        except Exception as exc:
            return ConformancePersistenceFailure(exc)
        return True

    evaluated = [
        (decl, *_evaluate_review_design_conformance_declaration(decl, pr_number=pr_number))
        for decl in declarations
    ]
    failures = [item for item in evaluated if not item[1]]
    allowances = [item for item in evaluated if item[1]]

    if failures:
        primary_decl, _, _, conforms, primary_error = failures[0]
        error = (
            f"conflicting design_conformance across review lineage: {primary_error}"
            if allowances else primary_error
        )
        verdict = "BLOCK"
        source_task_id = primary_decl.source_task_id
        merge_allowed = False
    else:
        primary_decl = allowances[0][0]
        verdict = "REVIEW" if any(item[2] == "REVIEW" for item in allowances) else "ALLOW"
        conforms = True if any(item[3] is True for item in allowances) else None
        source_task_id = primary_decl.source_task_id
        error = ""
        merge_allowed = True

    record = {
        "verdict": verdict,
        "source": "review_design_conformance",
        "source_kind": primary_decl.source_kind,
        "source_task_id": source_task_id,
        "pr_number": int(pr_number),
        "head_sha": head_sha,
        "merge_allowed": merge_allowed,
    }
    if conforms is not None:
        record["conforms"] = conforms
    if error:
        record["error"] = error
    try:
        written = retry_on_sqlite_lock(queue.patch_context, task_id, {"conformance_gate": record})
        if not written:
            raise RuntimeError(f"conformance record not saved for {task_id}")
    except Exception as exc:
        return ConformancePersistenceFailure(exc)
    return merge_allowed


_UNSET = object()


def _valid_registry_record(record: object) -> bool:
    return (isinstance(record, dict)
            and isinstance(record.get("capability_id"), str)
            and bool(record["capability_id"].strip()))


def _registry_records(registry_path: str) -> list[dict] | None:
    """Usable registry records in any lifecycle state, or None when unusable."""
    if not registry_path:
        return None
    try:
        with open(registry_path, encoding="utf-8") as fh:
            records = json.load(fh)["records"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(records, list):
        return None
    usable = [record for record in records if _valid_registry_record(record)]
    return usable or None


def _registry_capability_for_paths(project: str, paths: set[str], registry_path: str,
                                   *, repo: str = "", records: object = _UNSET) -> str:
    """Find the one active, project-owned capability best supported by changed paths.

    ``records`` reuses an already loaded registry instead of reading the file.
    """
    if not paths or (records is _UNSET and not registry_path):
        return ""
    if records is _UNSET:
        records = _registry_records(registry_path)
    if not isinstance(records, list) or not records:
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
        if not isinstance(cap_id, str) or not cap_id.strip():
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
            reason = "" if rollback else validate_receipt(record, expected, task=task)
            if refusal is not None:
                refusal["reason"] = reason
            if not reason:
                return True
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
    registry_path = capability_registry_path(os.environ)
    registry_records: object = _UNSET

    def _loaded_registry_records() -> list[dict] | None:
        nonlocal registry_records
        if registry_records is _UNSET:
            registry_records = _registry_records(registry_path)
        return registry_records

    declared_id = ctx.get("capability_id")
    declared_id = declared_id.strip() if isinstance(declared_id, str) else ""
    # #1535: an id with no record has no owner, so every foreign match would be a
    # false OWNER_CONFLICT. Retired records still count (RETIRED_COMPONENT must
    # BLOCK), a create declares a new id, and an unreadable, empty, or
    # record-less registry proves nothing.
    if declared_id and change["change_type"] == "modify":
        usable_records = _loaded_registry_records()
        if usable_records and not any(
                record["capability_id"] == declared_id for record in usable_records):
            change["evidence_source"]["capability_id_ignored"] = declared_id
            change["evidence_source"]["capability_id_ignored_reason"] = "not_in_registry"
            declared_id = ""
    if declared_id:
        change["capability_id"] = declared_id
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
                    project, paths, registry_path, repo=repo,
                    records=_loaded_registry_records())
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
