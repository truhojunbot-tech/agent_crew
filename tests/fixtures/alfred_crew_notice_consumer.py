"""Read-only consumer contract excerpt from truhojunbot-tech/alfred.

Source: tools/silent_failure_check.py at c26680bda86d445ace498047c0eebd22fcb57b7f.
Functions/constants copied verbatim with their pure dependencies so producer
regressions exercise the real parser/matcher without an Alfred checkout or I/O.
"""
import json
import re
import sys
from datetime import datetime, timezone

TERMINAL_STATUSES = ('failed', 'timed_out', 'needs_human')


def _link_time(value) -> datetime | None:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else None
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, '%Y%m%dt%H%M%Sz').replace(tzinfo=timezone.utc)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
            return parsed.astimezone(timezone.utc) if parsed.tzinfo else None
        except ValueError:
            return None


def _task_error(raw) -> dict:
    try:
        value = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _task_context(row: dict) -> dict:
    return _task_error(row.get('context'))


def _task_changed(row: dict) -> float:
    return float(row.get('status_changed_at') or row.get('result_posted_at')
                 or row.get('created_at') or 0)


CREW_NOTICE_TASK = re.compile(r'\btask(?:_id)?=(\S*)')


CREW_NOTICE_KIND = re.compile(r'\bkind=(\S*)')


CREW_NOTICE_TASK_VALUE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}')


CREW_NOTICE_KIND_VALUE = re.compile(r'[\w.-]+')


CREW_NOTICE_REPO = re.compile(r'\brepo=(\S*)')


CREW_NOTICE_FOR = re.compile(r'__for-([\w.-]+?)__')


def _terminal_notice_kind(kind: str) -> bool:
    """Notice kinds that report a task's terminal (lineage_end, review_timed_out,
    task_failed, needs_human...); delivery/probe kinds never close a terminal."""
    return (kind == 'lineage_end' or kind.startswith('needs_human')
            or kind.endswith(('timed_out', 'task_failed')) or kind in TERMINAL_STATUSES)


def _crew_notices(entries) -> list[dict]:
    """alfred#571: agent_crew coordinator notices on the blackboard, any status.

    ``entries`` is None when the blackboard read failed: nothing then."""
    notices = []
    for entry in entries or ():
        if not isinstance(entry, dict):
            continue
        entry_id = str(entry.get('id') or '')
        poster = str(entry.get('from') or '').lower().replace('_', '-')
        if poster != 'agent-crew-notice' and '__from-agent-crew-notice__' not in entry_id:
            continue
        topic = str(entry.get('topic') or '')
        task, kind = CREW_NOTICE_TASK.search(topic), CREW_NOTICE_KIND.search(topic)
        malformed = [name for name, match, grammar in (
            ('task_id', task, CREW_NOTICE_TASK_VALUE),
            ('kind', kind, CREW_NOTICE_KIND_VALUE),
        ) if match is not None and not grammar.fullmatch(match.group(1))]
        if malformed:
            print(f'CREW_NOTICE_MALFORMED entry={entry_id!r} fields={",".join(malformed)} '
                  f'topic={topic!r}', file=sys.stderr)
            continue
        target = str(entry.get('for') or '') or next(iter(CREW_NOTICE_FOR.findall(entry_id)), '')
        at = _link_time(entry.get('ts') or entry_id[:15])
        if not task or at is None or not target:
            continue
        repo = CREW_NOTICE_REPO.search(topic)
        notices.append({'task_id': task.group(1), 'kind': kind.group(1) if kind else '',
                        'target': target.lower(), 'at': at,
                        'repo': repo.group(1).lower() if repo else '',
                        'done': entry.get('status') == 'done'})
    return notices


def _closed_by_crew_notice(row: dict, notices: list[dict], shared_targets=frozenset()) -> bool:
    """alfred#571: the crew delivered THIS terminal to its coordinator as a
    notice the coordinator then closed (only `blackboard.py done` sets
    status=done; athena-62079 11-25 fired 4x after its notice closed 13:49Z).

    A notice binds to the row only when it is for this lane's coordinator (or
    its crew_notice_owner), names this task id, is a terminal kind, was posted
    at or after this terminal (an older one belongs to an earlier terminal of a
    retried id), and names this repo -- a repo-less notice is ambiguous when the
    coordinator runs several crews (``shared_targets``). Every notice at the
    newest bound second must be closed: notice ts is whole seconds, so an open
    one sharing that second, or after it, keeps the alert.

    Whole-second notice ts cannot order a notice within the terminal's own
    second (review r1 of PR 584: a receipt at 12:00:00 may belong to an earlier
    terminal of a retried id at 12:00:00.9), so such a notice binds only when
    the terminal itself is on a whole second; otherwise it stays visible."""
    targets = {str(row.get('owner') or '').lower(), str(row.get('notice_owner') or '').lower()}
    targets.discard('')
    repo = str(_task_context(row).get('repo') or row.get('repo') or '').lower()
    terminal_at = _task_changed(row)
    bound = [notice for notice in notices
             if notice['task_id'] == row['task_id'] and notice['target'] in targets
             and _terminal_notice_kind(notice['kind'])
             and notice['at'].timestamp() >= terminal_at
             and (notice['repo'] == repo if notice['repo']
                  else not targets & set(shared_targets))]
    if not bound:
        return False
    newest = max(notice['at'] for notice in bound)
    return all(notice['done'] for notice in bound if notice['at'] == newest)
