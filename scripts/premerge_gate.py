#!/usr/bin/env python3
"""Cron consumer of the canonical agent_crew suite receipt (#1100).

Run this from any directory. Only this repository's approved, ungated PR heads
are checked. Optional --blackboard-command (or AGENT_CREW_PREMERGE_BLACKBOARD_COMMAND)
receives one JSON result on stdin after the PR comment is posted.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile


REPO = "truhojunbot-tech/agent_crew"
ROOT = Path(__file__).resolve().parent.parent
# This entry point also runs from cron without an installed package.
sys.path.insert(0, str(ROOT / "src"))
from agent_crew.host_suite import host_suite_slot, HostSuiteDeferred
from agent_crew import script_tester

BASETEMP_ROOT = Path("/dev/shm")
REVIEW = "[agent_crew review] verdict:"
MARKER = "[agent_crew premerge gate]"
BLACKBOARD_MARKER = "[agent_crew premerge blackboard]"
BLOCKER_MARKER = "[agent_crew premerge blocker]"
SHA = re.compile(r"\b[0-9a-f]{40}\b", re.I)
SUMMARY = re.compile(r"^(?:=+\s*)?\d+ (?:passed|failed|error|skipped|xfailed|xpassed).*", re.I)
TRUSTED_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
safe_rmtree = shutil.rmtree


class AlreadyRunning(RuntimeError):
    """A previous cron run still owns the lock."""


def run(args, **kwargs):
    kwargs.setdefault("timeout", 60)
    return subprocess.run(args, capture_output=True, text=True, **kwargs)


def checked(args, **kwargs):
    result = run(args, **kwargs)
    if result.returncode:
        raise RuntimeError(f"{' '.join(map(str, args))}: {result.stderr.strip()}")
    return result.stdout


@contextmanager
def single_run_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AlreadyRunning(str(path)) from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _api_list(endpoint):
    rows = []
    page = 1
    while True:
        separator = "&" if "?" in endpoint else "?"
        text = checked(["gh", "api", f"{endpoint}{separator}page={page}"], cwd=ROOT)
        batch = json.loads(text)
        rows.extend(batch)
        if len(batch) < 100:
            return rows
        page += 1


def same_repo_pr(pr):
    return (pr.get("head", {}).get("repo") or {}).get("full_name", "").lower() == REPO.lower()


def trusted_comments(comments):
    return [c for c in comments if c.get("author_association") in TRUSTED_ASSOCIATIONS]


HEAD_TRAILER = "> reviewed head:"


def reviewed_head(body):
    """Read only the server's final structured head line, never review prose."""
    lines = body.splitlines()
    # Count trailer lines, not inline mentions of the marker inside prose (#1368).
    if (sum(line.startswith(HEAD_TRAILER) for line in lines) != 1 or len(lines) < 2
            or not lines[-1].startswith("> reviewer: ")):
        return ""
    match = re.fullmatch(r"> reviewed head: ([0-9a-f]{40})", lines[-2], re.I)
    return match.group(1).lower() if match else ""


VERDICT_LINE = re.compile(
    r"\[agent_crew review\] verdict:\s*(?:(?:✅\s*)?(approve)|(?:🔄\s*)?(request_changes))\s*")
RESULT_LINE = "[agent_crew review] result"
RESULT_VERDICT = re.compile(r"\*\*Verdict\*\* `(approve|request_changes)`\s*")
# Only these states are a reviewer's submitted, standing decision. PENDING is an
# unsubmitted draft and DISMISSED was withdrawn; neither may authorize the gate.
SUBMITTED_REVIEW_STATES = frozenset({"APPROVED", "CHANGES_REQUESTED", "COMMENTED"})


def _verdict(body):
    """Read only the structured verdict line of either review result format."""
    lines = body.splitlines()
    if not lines:
        return None
    match = VERDICT_LINE.fullmatch(lines[0])
    if match:
        return match.group(1) or match.group(2)
    if len(lines) >= 2 and lines[0].strip() == RESULT_LINE:
        match = RESULT_VERDICT.fullmatch(lines[1].strip())
        return match.group(1) if match else None
    return None


def _bound_head(body, commit_id=""):
    """The structured head trailer; a body without any trailer line falls back to commit_id."""
    if any(line.startswith(HEAD_TRAILER) for line in body.splitlines()):
        return reviewed_head(body)
    commit_id = str(commit_id or "").lower()
    return commit_id if SHA.fullmatch(commit_id) else ""


LEGACY_GATE = "Coordinator merge gate:"


def _record_marker(body):
    """The marker a standalone coordinator record starts with, else None.

    Only the first line counts: a review or any other comment that quotes a
    marker further down is never a record (#1368).
    """
    lines = body.splitlines()
    if not lines:
        return None
    first = lines[0].strip()
    if first in (MARKER, BLACKBOARD_MARKER, BLOCKER_MARKER):
        return first
    # Legacy coordinator comments read "**Coordinator merge gate:** ... <head>".
    return LEGACY_GATE if first.lstrip("*").startswith(LEGACY_GATE) else None


def is_gate_record(body):
    """A gate result comment (current or legacy), for any head."""
    return _record_marker(body) in (MARKER, LEGACY_GATE)


def posted_record(comments, marker, head):
    """The trusted standalone record with this marker for exactly this head, else None.

    Current markers name the head on their structured second line ("HEAD <sha>");
    a legacy gate names it on its first line.
    """
    head = str(head or "").lower()
    if not SHA.fullmatch(head):
        return None
    for comment in trusted_comments(comments):
        body = comment.get("body") or ""
        if _record_marker(body) != marker:
            continue
        lines = body.splitlines()
        if marker == LEGACY_GATE:
            bound = re.search(rf"\b{head}\b", lines[0].lower())
        else:
            bound = len(lines) > 1 and lines[1].strip().lower() == f"head {head}"
        if bound:
            return comment
    return None


def review_verdicts(comments, reviews=()):
    """Trusted crew verdicts from issue comments and PR reviews, oldest first (#1368).

    Both sources use the same parser. Issue-comment approvals bind only to the
    structured trailer; a PR review whose body has no trailer binds to its commit_id.
    """
    verdicts = []
    for comment in trusted_comments(comments):
        body = comment.get("body") or ""
        verdict = _verdict(body)
        if verdict:
            verdicts.append({"at": comment.get("created_at", ""), "id": comment.get("id", 0),
                             "verdict": verdict, "head": reviewed_head(body),
                             "source": f"comment {comment.get('id')}"})
    for review in trusted_comments(reviews):
        body = review.get("body") or ""
        verdict = _verdict(body)
        if (not verdict or not review.get("submitted_at")
                or review.get("state") not in SUBMITTED_REVIEW_STATES):
            continue
        verdicts.append({"at": review["submitted_at"], "id": review.get("id", 0),
                         "verdict": verdict, "head": _bound_head(body, review.get("commit_id")),
                         "source": f"PR review {review.get('id')}"})
    return sorted(verdicts, key=lambda v: (v["at"], v["id"]))


def gate_decision(pr, comments, reviews=()):
    """Return (needs_gate, skip reason). The reason is None when no verdict exists."""
    if not same_repo_pr(pr):
        return False, "fork head"
    head = pr.get("head", {}).get("sha", "").lower()
    if not SHA.fullmatch(head):
        return False, "head SHA unavailable"
    if gate_for_head(comments, head) or legacy_gate_for_head(comments, head):
        return False, "gate already posted for head"
    verdicts = review_verdicts(comments, reviews)
    if not verdicts:
        if any(_verdict(r.get("body") or "") for r in trusted_comments(reviews)):
            return False, "only pending or dismissed review verdicts"
        untrusted = [c for c in [*comments, *reviews] if _verdict(c.get("body") or "")]
        return False, ("only untrusted review verdicts" if untrusted else None)
    latest = verdicts[-1]
    if latest["verdict"] != "approve":
        return False, f"latest verdict {latest['verdict']} ({latest['source']})"
    if latest["head"] != head:
        bound = latest["head"] or "no head"
        return False, f"latest approve ({latest['source']}) bound to {bound}, head {head}"
    return True, None


def needs_gate(pr, comments, reviews=()):
    """Require the latest review verdict to approve this exact head."""
    return gate_decision(pr, comments, reviews)[0]


def unbound_approval(pr, comments, reviews=()):
    """An approval exists, but this script cannot safely tie it to the head."""
    if not same_repo_pr(pr):
        return False
    head = pr.get("head", {}).get("sha", "").lower()
    if gate_for_head(comments, head) or legacy_gate_for_head(comments, head):
        return False
    verdicts = review_verdicts(comments, reviews)
    if not verdicts:
        return False
    latest = verdicts[-1]
    return latest["verdict"] == "approve" and latest["head"] != head


def gate_for_head(comments, head):
    return posted_record(comments, MARKER, head)


def legacy_gate_for_head(comments, head):
    return posted_record(comments, LEGACY_GATE, head) is not None


def blackboard_posted(comments, head):
    return posted_record(comments, BLACKBOARD_MARKER, head) is not None


def blocker_posted(comments, head):
    return posted_record(comments, BLOCKER_MARKER, head) is not None


def deliver_unbound_blocker(command, number, head):
    if not command:
        raise RuntimeError("approval_unbound: blackboard command is not configured")
    post_blackboard(command, {"repo": REPO, "pr_number": number,
                              "head_sha": head, "reason": "approval_unbound"})
    checked(["gh", "pr", "comment", str(number), "--repo", REPO,
             "--body", f"{BLOCKER_MARKER}\nHEAD {head}\nreason=approval_unbound\n"],
            cwd=ROOT)


def gate_payload(number, body):
    fields = {}
    for line in body.splitlines():
        if line.startswith("HEAD "):
            fields["head_sha"] = line[5:]
        elif line.startswith("MAIN "):
            fields["main_sha"] = line[5:]
        elif line.startswith("pytest: "):
            fields["summary"] = line[8:]
        elif line.startswith("host_suite: "):
            fields["host_suite"] = json.loads(line[len("host_suite: "):])
        elif line.startswith("EXIT "):
            fields["exit_code"] = int(line[5:])
    return {"repo": REPO, "pr_number": number, **fields}


def deliver_blackboard(command, number, gate_body):
    if not command:
        return
    payload = gate_payload(number, gate_body)
    post_blackboard(command, payload)
    checked(["gh", "pr", "comment", str(number), "--repo", REPO,
             "--body", f"{BLACKBOARD_MARKER}\nHEAD {payload['head_sha']}\nposted\n"], cwd=ROOT)


def pytest_summary(output):
    summary = "pytest summary unavailable"
    for line in reversed(output.splitlines()):
        stripped = line.strip().strip("= ")
        if SUMMARY.match(stripped):
            summary = stripped
            break
    failures = []
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(("FAILED ", "ERROR ")):
            node = stripped.split(" ", 1)[1].split(" - ", 1)[0].strip()
            if node and node not in failures:
                failures.append(node)
            if len(failures) == 3:
                break
    if failures:
        summary += " | failed: " + ", ".join(failures)
    return summary[:300]


def gate_comment(head, main, summary, exit_code, record=None):
    return (f"{MARKER}\n"
            f"HEAD {head}\nMAIN {main}\n"
            f"pytest: {summary}\nEXIT {exit_code}\n"
            + (f"host_suite: {json.dumps(record['host_suite'])}\n"
               if record and "host_suite" in record else ""))


def _legacy_test_pr(number, head, main, work_dir, record=None):
    scratch = Path(tempfile.mkdtemp(prefix=f"ac_gate_{number}_", dir=work_dir))
    worktree = scratch / "worktree"
    basetemp = BASETEMP_ROOT / f"ac_gate_{number}"
    added = False
    try:
        # A crashed previous run can leave the pytest basetemp behind.
        if basetemp.exists():
            safe_rmtree(basetemp)
        checked(["git", "worktree", "add", "--detach", str(worktree), main], cwd=ROOT)
        added = True
        squash = run(["git", "-C", str(worktree), "merge", "--squash", head], cwd=ROOT)
        if squash.returncode:
            return "pytest not run: squash conflict", squash.returncode
        cmd = ["timeout", "7200", "python3", "-m", "pytest", "-q", "--timeout=180",
               "-p", "no:cacheprovider", f"--basetemp={basetemp}", "-rf", "tests"]
        env = dict(os.environ, PYTHONPATH="src")
        try:
            with host_suite_slot(kind="premerge_gate") as receipt:
                if record is not None:
                    record["host_suite"] = receipt
                print(json.dumps({"pr_number": number, "host_suite": receipt}), flush=True)
                result = run(cmd, cwd=worktree, env=env, timeout=7300)
        except HostSuiteDeferred:
            return "DEFERRED: host_suite_contended; owner=crew script tester", 75
        except subprocess.TimeoutExpired:
            return "pytest timed out after 7200s", 124
        return pytest_summary(result.stdout + "\n" + result.stderr), result.returncode
    finally:
        try:
            if added:
                checked(["git", "worktree", "remove", "--force", str(worktree)], cwd=ROOT)
        finally:
            try:
                if basetemp.exists():
                    safe_rmtree(basetemp)
            finally:
                safe_rmtree(scratch)


def test_pr(number, head, main, work_dir, record=None):
    if os.getenv(script_tester.RECEIPT_ROLLBACK_ENV) == "1":
        return _legacy_test_pr(number, head, main, work_dir, record)
    # Read the canonical task store, never a second receipt store or a PR comment.
    from agent_crew.queue import TaskQueue
    db = Path(os.getenv("AGENT_CREW_PREMERGE_DB",
                         "~/.agent_crew/agent_crew/tasks.db")).expanduser()
    reason = "receipt_missing"
    try:
        with (db.parent / "state.json").open() as stream:
            state = json.load(stream)
        expected = script_tester.expected_receipt(
            str(ROOT), main, head, state, str(db.parent / "script_test_cache"), number, "agent_crew")
        queue = TaskQueue(str(db), read_only=True)
        for task in queue.list_test_tasks_for_pr(number):
            if task.task_type != "test" or (task.context or {}).get("pr_number") != number:
                continue
            if task.status != "completed" or task.pr_number != number:
                continue
            evidence = (task.error_info or {}).get("script_test")
            reason = script_tester.validate_receipt(evidence, expected, task=task)
            if not reason:
                if record is not None:
                    record["receipt"] = evidence["receipt"]
                counts = evidence["receipt"]["counts"]
                return f"PASS: {counts['passed']} passed; canonical script_test receipt", 0
    except Exception as exc:
        reason = "receipt_unavailable"
        print(f"receipt lookup: {exc}", file=sys.stderr)
    return f"WAITING: {reason}; owner=agent_crew script tester", 75


def post_blackboard(command, payload):
    if not command:
        return
    checked(shlex.split(command), input=json.dumps(payload), cwd=ROOT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-file", default="/tmp/agent_crew_premerge_gate.lock")
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--blackboard-command",
                        default=os.getenv("AGENT_CREW_PREMERGE_BLACKBOARD_COMMAND"))
    args = parser.parse_args(argv)
    try:
        with single_run_lock(args.lock_file):
            print(f"premerge gate: run start {datetime.now(timezone.utc).isoformat()}",
                  flush=True)
            if args.work_dir:
                Path(args.work_dir).mkdir(parents=True, exist_ok=True)
            try:
                prs = _api_list(f"repos/{REPO}/pulls?state=open&per_page=100")
            except RuntimeError as exc:
                if not re.search(
                    r"TLS handshake timeout|i/o timeout|connection (?:reset|refused)"
                    r"|could not resolve host|HTTP\s+5\d\d\b",
                    str(exc), re.IGNORECASE,
                ):
                    raise
                message = " ".join(str(exc).split())
                print(f"premerge gate: skipped run, GitHub unreachable: {message}",
                      file=sys.stderr)
                return 0
            main = None
            errors = False
            for pr in prs:
                number = pr.get("number", "unknown")
                try:
                    if not same_repo_pr(pr):
                        continue
                    head = pr["head"]["sha"]
                    comments = _api_list(f"repos/{REPO}/issues/{number}/comments?per_page=100")
                    prior_gate = (gate_for_head(comments, head)
                                  if os.getenv(script_tester.RECEIPT_ROLLBACK_ENV) == "1" else None)
                    if prior_gate:
                        if args.blackboard_command and not blackboard_posted(comments, head):
                            deliver_blackboard(args.blackboard_command, number, prior_gate["body"])
                        continue
                    if (os.getenv(script_tester.RECEIPT_ROLLBACK_ENV) == "1"
                            and legacy_gate_for_head(comments, head)):
                        continue
                    selection_comments = comments
                    if os.getenv(script_tester.RECEIPT_ROLLBACK_ENV) != "1":
                        selection_comments = [c for c in comments
                                              if not is_gate_record(c.get("body") or "")]
                    reviews = _api_list(f"repos/{REPO}/pulls/{number}/reviews?per_page=100")
                    selected, reason = gate_decision(pr, selection_comments, reviews)
                    if not selected:
                        if unbound_approval(pr, comments, reviews):
                            if not blocker_posted(comments, head):
                                deliver_unbound_blocker(args.blackboard_command, number, head)
                            raise ValueError("latest approval cannot be bound to current head SHA")
                        if reason:
                            print(f"PR #{number}: skipped: {reason}", flush=True)
                        continue
                    if main is None or os.getenv(script_tester.RECEIPT_ROLLBACK_ENV) != "1":
                        checked(["git", "fetch", "origin", "main"], cwd=ROOT)
                        main = checked(["git", "rev-parse", "origin/main"], cwd=ROOT).strip()
                    checked(["git", "fetch", "origin", f"pull/{number}/head"], cwd=ROOT)
                    fetched = checked(["git", "rev-parse", "FETCH_HEAD"], cwd=ROOT).strip()
                    if fetched != head:
                        raise RuntimeError("head changed during selection; skipping")
                    record = {}
                    summary, exit_code = test_pr(number, head, main, args.work_dir, record)
                    if exit_code == 75:
                        print(f"PR #{number}: {summary}", flush=True)
                        continue
                    body = gate_comment(head, main, summary, exit_code, record)
                    if any(c.get("body") == body for c in trusted_comments(comments)):
                        if args.blackboard_command and not blackboard_posted(comments, head):
                            deliver_blackboard(args.blackboard_command, number, body)
                        continue
                    checked(["gh", "pr", "comment", str(number), "--repo", REPO,
                             "--body", body], cwd=ROOT)
                    deliver_blackboard(args.blackboard_command, number, body)
                    print(f"PR #{number}: {summary}; EXIT {exit_code}", flush=True)
                except Exception as exc:
                    errors = True
                    print(f"PR #{number}: {exc}", file=sys.stderr)
            return 1 if errors else 0
    except AlreadyRunning:
        print("premerge gate already running", file=sys.stderr)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
