"""Same-round source inventory for a ChatGPT correction (#1234)."""
import hashlib
import json
import re

# GitHub issue comment body ceiling. Never clip a source to fit.
MAX_COMMENT_CHARS = 65536
INCOMPLETE = "INCOMPLETE_HANDOFF"
FOLLOW_UP = "SAME_ROUND_FOLLOW_UP"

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
