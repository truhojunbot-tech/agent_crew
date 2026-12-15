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
_ITEM = re.compile(r"^[ \t]*(?:[-*]\s+)?(?:\*\*)?(F\d+\b|\d+[.)](?=\s))", re.MULTILINE)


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


def collect(rows, verdict, text, task_id, sha, request_id, *, verify, verified=()):
    """Index individual findings, retaining each complete source once, tails included."""
    items, outside, incomplete, findings = [], [], [], []
    known = {(i["comment_id"], i["updated_at"], i["sha256"]) for i in verified}
    manifest = {"task_id": task_id, "reviewed_sha": sha, "items": items,
                "out_of_scope": outside, "incomplete": incomplete}
    others = (r for r in rows if r["id"] != verdict["id"] and r["id"] > request_id)
    for row in [verdict, *sorted(others, key=lambda r: r["id"])]:
        cid = row["id"]
        body = row.get("body") or ""
        if row is verdict:
            finding = text
        else:
            if (not body.lstrip().startswith("[CHATGPT]")
                    or body.lstrip().startswith("[CHATGPT][DUPLICATE_REQUEST_DISPOSITION]")):
                continue
            task, head = _TASK.search(body), _HEAD.search(body)
            if not task or task[1] != task_id or not head:
                continue
            if head[1].lower() != sha.lower():
                outside.append(cid)
                continue
            # Never turn another decision into instructions or replace the verdict.
            if re.search(r"(?im)^\s*VERDICT:", body):
                continue
            finding = body
        version = row.get("updated_at", row.get("created_at"))
        if (not version or not finding.strip() or len(body) > MAX_COMMENT_CHARS
                or row.get("body_length", len(body)) != len(body) or row.get("truncated")):
            incomplete.append(cid)
            continue
        digest = hashlib.sha256(body.encode()).hexdigest()
        if ("body_length" in row and (cid, version, digest) not in known
                and not verify(row)):
            incomplete.append(cid)
            continue
        labels = _ITEM.findall(finding) or ["1."]
        for label in labels:
            key = label if label.startswith("F") else f"c{cid}.{label[:-1]}"
            items.append({"finding_id": key, "comment_id": cid, "updated_at": version, "sha256": digest})
        findings.append(finding)
    if incomplete:
        manifest["status"] = INCOMPLETE
        findings = [f"{INCOMPLETE}: verify full source comments {incomplete} before implementation."]
    return manifest, findings


def render(manifest):
    return "Findings manifest: " + json.dumps(manifest, ensure_ascii=False, sort_keys=True)
