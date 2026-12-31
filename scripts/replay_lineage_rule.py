"""Read-only #1092 replay. Run with OUTPUT [--home ~/.agent_crew] [--until ISO].

Use checkpointed copies in HOME/<crew>/tasks.db and local worktrees in
HOME/worktrees/<crew>/codex. Optional JSON files are keyed by crew. The
landings file is a complete GitHub snapshot of direct and integration merges
(pr, at, base, head, carrier). A missing snapshot differs from an empty list.
Evidence maps task IDs to as-of facts, including verified signatures, designs,
known PRs (exists or absent), coordinator, poster, head and open_pr. Saved
commands are parsed as data. No shell, network, checkout or cache writes.
"""

import argparse
import ast
import collections
import datetime as dt
import json
import re
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_crew.lineage import Landing
from agent_crew.lineage_reader import (
    NA,
    WINDOW,
    Git,
    History,
    MissingFact,
    comparison,
    hold_at,
    read_rows,
    request,
    timestamp,
)

__all__ = ["Git", "History", "comparison", "hold_at", "read_rows", "replay", "request", "timestamp"]

CREWS = (
    "athena",
    "alfred",
    "agent_crew",
    "alpha_engine",
    "apify-forge",
    "claude_autonomous_trader",
    "halla",
    "quota-core",
    "quota-ops",
)


def saved_request(record):
    """Only static, unambiguous JSON. Never interpolate variables or execute a writer."""
    command = record.get("command", "")
    sources = [command]
    for entry in (record.get("disk") or {}).values():
        if entry["mtime"] <= timestamp(record["at"]):
            sources.append(entry["text"])
    for raw in record.get("writers", []):
        try:
            writer = json.loads(raw)
        except ValueError:
            continue
        if isinstance(writer, dict):
            sources.extend(writer.get(key, "") for key in ("command", "content"))
    candidates = {}
    decoder = json.JSONDecoder()
    for source in sources:
        for match in re.finditer(r'\{\s*"(?:task_id|task_type|project|branch|priority|description)"', source):
            try:
                obj, _ = decoder.raw_decode(source[match.start() :])
            except ValueError:
                continue
            if obj.get("task_type") == "implement" and obj.get("task_id") and obj.get("context"):
                candidates[json.dumps(obj, sort_keys=True)] = obj
    if not candidates:
        # Accept literal Python dictionaries from heredocs, never calls or expressions.
        for source in sources:
            if len(source) > 100000:
                continue
            for block in re.findall(r"<<['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\1\b", source, re.DOTALL):
                try:
                    tree = ast.parse(block[1])
                except (SyntaxError, ValueError, RecursionError):
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.Dict):
                        try:
                            obj = ast.literal_eval(node)
                            if (
                                obj.get("task_type") == "implement"
                                and obj.get("task_id")
                                and obj.get("context")
                            ):
                                candidates[json.dumps(obj, sort_keys=True)] = obj
                        except (TypeError, ValueError, RecursionError):
                            continue
    if len(candidates) == 1:
        # A saved command carries no server proof or admission metadata.
        payload = next(iter(candidates.values()))
        return {k: v for k, v in payload.items() if k not in ("old", "proof", "automatic")}


def replay(path, clone, saved, end, landings=(), posters=(), evidence=None):
    default = "master" if path.parent.name in ("alfred", "apify-forge", "claude_autonomous_trader") else "main"
    history = History(clone, default, end, landings=landings, posters=posters, evidence=evidence)
    rows = read_rows(path, end)
    events = [(r["created_at"], True, r) for r in rows]
    for item in saved:
        if not item.get("at"):
            events.append((end, False, item))
        elif end - WINDOW <= timestamp(item["at"]) < end:
            events.append((timestamp(item["at"]), False, item))
    report = []
    for at, stored, r in sorted(events, key=lambda e: e[0]):
        if stored and r["task_type"] != "implement":
            history.add(r)
            continue
        identifier = r["task_id"] if stored else f"saved-{r.get('number', 0)}"
        a = None
        try:
            if not stored and not r.get("at"):
                raise MissingFact("timestamp")
            if stored:
                p = r
            elif r.get("answer", "").count("LINEAGE_HUMAN_GATE") == 1:
                p = saved_request(r)
            else:
                p = None
            if not p or p.get("invalid"):
                raise MissingFact("request")
            a = history.ask(dict(p, created_at=at), stored)
            item = comparison(a, stored)
            item.update(task=p["task_id"], inferred=bool(stored and r.get("inferred")))
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
            reason = str(exc) if isinstance(exc, MissingFact) else "invalid request facts"
            item = {
                "outcome": "not_available",
                "code": NA,
                "block": identifier,
                "reason": f"{identifier}: {reason}",
            }
            if stored:
                r["invalid"] = reason
        if stored:
            history.add(r, a)
        if at >= end - WINDOW:
            report.append(dict(item, id=identifier, stored=stored))
    history.advance(end)
    mismatches = [
        {
            "id": r["task_id"],
            "column": r["pr_number"],
            "context": r["context"]["pr_number"],
            "build": history.rows[r["task_id"]].build,
        }
        for r in rows
        if r.get("pr_number") and r["context"].get("pr_number") and r["pr_number"] != r["context"]["pr_number"]
    ]
    counts = collections.Counter(r["outcome"] for r in report)
    return {
        "same": counts["same"],
        "newly_refused": counts["newly_refused"],
        "newly_admitted": counts["newly_admitted"],
        "not_available": counts["not_available"],
        "asked": counts["asked"],
        "compared": len(report) - counts["not_available"] - counts["asked"],
        "inferred_automatic": sum(bool(r.get("inferred")) for r in report),
        "pr_mismatches": mismatches,
        "rows": report,
    }


def inputs(path, name, default):
    return json.loads(path.read_text()).get(name, default) if path else default


def github(items, repo, base):
    for item in items:
        if item.get("repo", repo) != repo or not item.get("verified", True) or not item.get("on_base", True):
            continue
        if item.get("base", base) != base or (item.get("carrier") and not item.get("head")):
            continue
        yield Landing(item["pr"], timestamp(item["at"]), item.get("head", ""), item.get("carrier"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSON report file")
    parser.add_argument(
        "--home",
        type=Path,
        default=Path.home() / ".agent_crew",
        help="checkpointed copies and local worktrees",
    )
    parser.add_argument("--until", default=dt.datetime.now(dt.timezone.utc).isoformat())
    parser.add_argument(
        "--landings", type=Path, help="verified GitHub merges by crew [{pr,at,base,head,carrier}]"
    )
    parser.add_argument("--posters", type=Path, help="verified coordinator task IDs by crew")
    parser.add_argument(
        "--evidence",
        type=Path,
        help="as-of evidence by crew and task ID (at, design, signature, coordinator, poster)",
    )
    args = parser.parse_args()
    end = timestamp(args.until)
    saved = collections.defaultdict(list)
    corpus = args.home / "replay_payloads_1092/refused.jsonl"
    if corpus.is_file():
        with corpus.open() as source:
            for i, line in enumerate(source, 1):
                item = json.loads(line)
                project = re.search(r"--project[= ]+([\w-]+)", item.get("command", ""))
                name = project[1] if project else item.get("project_dir", "").split("-instances-")[-1]
                name = {
                    "agent-crew": "agent_crew",
                    "athena-ops": "athena",
                    "-home-truhojun-work-alpha-engine": "alpha_engine",
                    "-home-truhojun-alfred": "alfred",
                }.get(name, name)
                saved[name].append(dict(item, number=i))
    results = {}
    for name in CREWS:
        path = args.home / name / "tasks.db"
        if not path.exists():
            continue
        clone = args.home / "worktrees" / name / "codex"
        base = "master" if name in ("alfred", "apify-forge", "claude_autonomous_trader") else "main"
        merges = inputs(args.landings, name, None)
        events = tuple(github(merges, Git(clone).repository(), base)) if merges is not None else None
        results[name] = replay(
            path,
            clone,
            saved[name],
            end,
            events,
            inputs(args.posters, name, []),
            inputs(args.evidence, name, {}),
        )
    if not results:
        parser.error("no crew database copies found")
    results["_meta"] = {
        "until": args.until,
        "missing_crews": sorted(set(CREWS) - results.keys()),
        "unidentified": sum(len(v) for k, v in saved.items() if k not in CREWS),
    }
    with args.output.open("x") as out:
        json.dump(results, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
