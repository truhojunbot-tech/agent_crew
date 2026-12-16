"""Same-round source inventory for a ChatGPT correction (#1234)."""
import hashlib
import json
import re

# GitHub issue comment body ceiling. Never clip a source to fit.
MAX_COMMENT_CHARS = 65536
INCOMPLETE = "INCOMPLETE_HANDOFF"
FOLLOW_UP = "SAME_ROUND_FOLLOW_UP"
UNRESOLVED_AFTER_CLOSE = "UNRESOLVED_AFTER_CLOSE"

_TASK = re.compile(r"\btask\s*[:=]\s*([^\s,;]+)", re.IGNORECASE)
_HEAD = re.compile(r"\b(?:H|sha|head)\s*[:=]\s*([a-f0-9]{40})\b", re.IGNORECASE)
_ITEM = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?([FC]\d+\b|\d+[.)](?=\s))", re.MULTILINE)


def newest(rows):
    """GitHub timestamps are UTC ISO strings. Preserve first delivery order."""
    by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), int):
            continue
        old = by_id.get(row["id"])
        if old is None or (row.get("updated_at") or "") > (old.get("updated_at") or ""):
            by_id[row["id"]] = row
    return list(by_id.values())


def _addendum(row, task_id, sha, fetch):
    """Return scope and a verified replacement for an ambiguous projection."""
    body = row.get("body") or ""
    prefix = body.lstrip()
    partial = row.get("truncated") or row.get("body_length", len(body)) != len(body)
    if not prefix.startswith("[CHATGPT]") and not (
            (partial or ("body_length" in row and prefix)) and "[CHATGPT]".startswith(prefix)):
        return "foreign", None
    replacement = None
    tag = _TASK.search(body)
    ambiguous = (not _HEAD.search(body) or not tag
                 or (tag[1] != task_id and task_id.startswith(tag[1]) and tag.end() == len(body)))
    if partial or ("body_length" in row and ambiguous):
        full = fetch(row)
        if (not full or not full["body"].startswith(body)
                or (partial and len(full["body"]) <= len(body))):
            return "incomplete", None
        body = replacement = full["body"]
    task, head = _TASK.search(body), _HEAD.search(body)
    if (not body.lstrip().startswith("[CHATGPT]")
            or body.lstrip().startswith("[CHATGPT][DUPLICATE_REQUEST_DISPOSITION]")
            or not task or task[1] != task_id or not head
            or re.search(r"(?im)^\s*VERDICT:", body)):
        return "foreign", None
    if head[1].lower() != sha.lower():
        return "other_head", None
    return "bound", replacement


def collect(rows, verdict, text, task_id, sha, boundary, *, fetch, previous=None):
    """Index complete sources, keeping prior evidence while a read is unresolved."""
    previous = previous or {}
    prior = {}
    for item in previous.get("items", []):
        prior.setdefault(item["comment_id"], []).append(item)
    items, outside, incomplete, findings = [], [], [], []
    manifest = {"task_id": task_id, "reviewed_sha": sha, "boundary": boundary,
                "items": items, "out_of_scope": outside, "incomplete": incomplete}
    candidates = {r["id"]: r for r in rows if r["id"] > boundary["request_id"]
                  and r["id"] not in boundary.get("consumed", [])}
    candidates[verdict["id"]] = verdict
    ids = set(candidates) | set(prior) | set(previous.get("incomplete", []))
    used = set()
    for cid in [verdict["id"], *sorted(ids - {verdict["id"]})]:
        row = candidates.get(cid, {})
        body = row.get("body") or ""
        version = row.get("updated_at", row.get("created_at"))
        old = prior.get(cid, [])
        decision = cid == verdict["id"]
        partial = row.get("truncated") or row.get("body_length", len(body)) != len(body)
        checked = False
        if not decision and row:
            scope, replacement = _addendum(row, task_id, sha, fetch)
            if scope == "other_head":
                outside.append(cid)
            if scope in ("foreign", "other_head") and not old:
                continue
            partial = scope != "bound"
            if replacement is not None:
                body = replacement
                checked = True
        finding = text if decision else body
        digest = hashlib.sha256(body.encode()).hexdigest()
        known = old and old[0]["updated_at"] == version and old[0]["sha256"] == digest
        if (not version or partial or not finding.strip() or len(body) > MAX_COMMENT_CHARS
                or (old and version < old[0]["updated_at"])
                or (decision and old and digest != old[0]["sha256"])
                or ("body_length" in row and not checked and not known
                    and (fetch(row) or {}).get("body") != body)):
            incomplete.append(cid)
            items.extend(old)
            used.update(i["finding_id"] for i in old)
            continue
        for label in _ITEM.findall(finding) or ["1."]:
            key = label if label[0].isalpha() else f"c{cid}.{label[:-1]}"
            if key in used:
                base = f"c{cid}.{label.rstrip('.)')}"
                key = base
                n = 2
                while key in used:
                    key = f"{base}.{n}"
                    n += 1
            used.add(key)
            items.append({"finding_id": key, "comment_id": cid, "updated_at": version, "sha256": digest})
        findings.append(finding)
    if incomplete:
        manifest["status"] = INCOMPLETE
        findings = [f"{INCOMPLETE}: verify full source comments {incomplete} before implementation."]
    return manifest, findings


def render(manifest):
    return "Findings manifest: " + json.dumps(manifest, ensure_ascii=False, sort_keys=True)


def _item_key(item):
    return (
        item.get("comment_id"),
        item.get("updated_at") or "",
        item.get("sha256") or "",
        item.get("finding_id") or "",
    )


def _conflict_key(conflict):
    existing = conflict.get("existing") or {}
    incoming = conflict.get("incoming") or {}
    return (
        conflict.get("comment_id"),
        conflict.get("kind") or "",
        existing.get("updated_at") or "",
        existing.get("sha256") or "",
        incoming.get("updated_at") or "",
        incoming.get("sha256") or "",
    )


def merge_unresolved(consumed, existing, existing_findings, candidate, candidate_findings, *,
                     consumed_findings=None):
    """Monotonically union an incoming manifest/findings into the retained unresolved set.

    Guarantees:
    - Already-recorded items and findings are never dropped or reordered.
    - Same comment_id with a divergent sha256 at the same updated_at, or an older
      updated_at arriving late, keeps both versions and records an explicit conflict.
    - An identical duplicate or strict subset is a no-op (changed=False).
    """
    existing_dict = existing if isinstance(existing, dict) else None
    existing_findings_list = list(existing_findings or [])

    merged_items = [dict(i) for i in ((existing_dict or {}).get("items") or [])]
    merged_incomplete = list((existing_dict or {}).get("incomplete") or [])
    merged_outside = list((existing_dict or {}).get("out_of_scope") or [])
    merged_conflicts = [dict(c) for c in ((existing_dict or {}).get("conflicts") or [])]
    merged_findings = list(existing_findings_list)

    seen_items = {_item_key(i) for i in merged_items}
    seen_conflicts = {_conflict_key(c) for c in merged_conflicts}
    seen_findings = set(merged_findings)

    consumed_by_cid = {}
    for item in (consumed or {}).get("items") or []:
        cid = item.get("comment_id")
        if cid is not None:
            consumed_by_cid.setdefault(cid, []).append(dict(item))

    known_versions = {}
    seed_items = merged_items if existing_dict is not None else ((consumed or {}).get("items") or [])
    for item in seed_items:
        cid = item.get("comment_id")
        if cid is None:
            continue
        ver = (item.get("updated_at") or "", item.get("sha256") or "")
        versions = known_versions.setdefault(cid, [])
        if ver not in versions:
            versions.append(ver)

    def _add_conflict(cid, kind, ex_ver, ex_sha, cand_ver, cand_sha):
        conflict = {
            "comment_id": cid,
            "kind": kind,
            "existing": {"updated_at": ex_ver, "sha256": ex_sha},
            "incoming": {"updated_at": cand_ver, "sha256": cand_sha},
        }
        key = _conflict_key(conflict)
        if key not in seen_conflicts:
            merged_conflicts.append(conflict)
            seen_conflicts.add(key)
        if cid not in merged_incomplete:
            merged_incomplete.append(cid)

    # Group candidate items by (comment_id, updated_at, sha256) preserving arrival order.
    grouped = []
    group_map = {}
    for item in (candidate or {}).get("items") or []:
        cid = item.get("comment_id")
        cand_ver = item.get("updated_at") or ""
        cand_sha = item.get("sha256") or ""
        gkey = (cid, cand_ver, cand_sha)
        if gkey not in group_map:
            group_map[gkey] = []
            grouped.append((cid, cand_ver, cand_sha, group_map[gkey]))
        group_map[gkey].append(dict(item))

    consumed_conflict_cids = set()
    for cid, cand_ver, cand_sha, items in grouped:
        prior_versions = known_versions.get(cid, [])
        if (cand_ver, cand_sha) not in prior_versions:
            same_ver_diff = [(v, s) for v, s in prior_versions if v == cand_ver and s != cand_sha]
            newer_versions = [(v, s) for v, s in prior_versions if v > cand_ver]
            if (same_ver_diff or newer_versions) and existing_dict is None:
                consumed_conflict_cids.add(cid)
                for c_item in consumed_by_cid.get(cid, []):
                    ckey = _item_key(c_item)
                    if ckey not in seen_items:
                        merged_items.append(c_item)
                        seen_items.add(ckey)
            for ex_ver, ex_sha in same_ver_diff:
                _add_conflict(cid, "divergent_hash_same_version", ex_ver, ex_sha, cand_ver, cand_sha)
            if newer_versions:
                ex_ver, ex_sha = max(newer_versions, key=lambda pair: pair[0])
                _add_conflict(cid, "older_edit_arrived_late", ex_ver, ex_sha, cand_ver, cand_sha)
            known_versions.setdefault(cid, []).append((cand_ver, cand_sha))
        for item in items:
            ikey = _item_key(item)
            if ikey not in seen_items:
                merged_items.append(item)
                seen_items.add(ikey)

    for cid in (candidate or {}).get("incomplete") or []:
        if cid not in merged_incomplete:
            merged_incomplete.append(cid)
    for cid in (candidate or {}).get("out_of_scope") or []:
        if cid not in merged_outside:
            merged_outside.append(cid)

    if consumed_conflict_cids and consumed_findings:
        for text in consumed_findings:
            if text and text not in seen_findings:
                merged_findings.append(text)
                seen_findings.add(text)
    for text in candidate_findings or []:
        if text and text not in seen_findings:
            merged_findings.append(text)
            seen_findings.add(text)

    base_meta = existing_dict if existing_dict is not None else (candidate or {})
    merged_manifest = {
        "task_id": base_meta.get("task_id", (candidate or {}).get("task_id")),
        "reviewed_sha": base_meta.get("reviewed_sha", (candidate or {}).get("reviewed_sha")),
        "boundary": base_meta.get("boundary", (candidate or {}).get("boundary")),
        "items": merged_items,
        "out_of_scope": merged_outside,
        "incomplete": merged_incomplete,
    }
    if merged_conflicts:
        merged_manifest["conflicts"] = merged_conflicts
    if (merged_incomplete or merged_conflicts
            or (existing_dict or {}).get("status") == INCOMPLETE
            or (candidate or {}).get("status") == INCOMPLETE):
        merged_manifest["status"] = INCOMPLETE

    if existing_dict is None:
        changed = True
    else:
        changed = (
            merged_manifest != existing_dict
            or merged_findings != existing_findings_list
        )
    return merged_manifest, merged_findings, merged_conflicts, changed
