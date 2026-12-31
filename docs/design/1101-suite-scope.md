# One kernel group per test suite (#1101, Refs #1377)

Status: design for the next build round on PR #1560. It replaces that PR's search
for a suite's processes. The rest of the approved text v2.1 (#1101 c8217701747 and its
two additions c8220508346, c8229043771) stays valid.

## Why

A test row that is cancelled, or whose PR is closed, must end its suite and free the host
slot. After a server restart no second suite may start beside an old one.

PR #1560 finds the processes afterwards: by parent, session and environment marker. Two
reviews in a row found members that this search loses (reviews at e0922e6c and 41aad917):
a shell between server and pytest; a child with a new session and an empty environment.
The block on new launches also lives in the memory of one path, so the dispatcher starts a
suite beside a surviving one. More checks would be the same mistake again.

## Measured on the crew host (2026-12-31, systemd 249, cgroup v2, linger on)

| Check | Result |
|---|---|
| Leader exits; one child with `setsid` and an empty environment, one that ignores SIGTERM | both still in `cgroup.procs` |
| `echo 1 > cgroup.kill` | both gone, the scope's folder is gone |
| Exit code 3, and death by SIGKILL | passed through (3, 137) |
| Cost of one start | 20 to 70 ms; 10 at once 65 ms |
| Second scope with a name in use | refused by systemd |
| Start from the servers' own cgroup, `XDG_RUNTIME_DIR=/run/user/<uid>` | works |
| Child that has ended but is not reaped yet: `/proc/<pid>/cgroup` | still names its scope; a failed `systemd-run` (also exit code 1) names another group |
| `git worktree add` killed by its pid alone | a git child goes on writing; the entry stays `locked`, `prune` skips it, `remove -f -f` fails; `unlock` then `prune` clears it |
| Scope with `BindsTo=` and `After=` an outer scope; the outer one is killed, or ends normally | systemd ends the inner one: in 0.05 s, or after `TimeoutStopSec` if its child ignores SIGTERM. Outer scope missing: start refused |
| `RuntimeMaxSec` on a scope | not honoured: not used |

## Part 1: start and stop

1. **One launcher.** Every command that a test row runs while it holds the host slot goes through
   it: the suite, a collection, a rerun, and each git step of a checkout. It uses
   `systemd-run --user --scope -q --collect --unit=<name>`, then the command as today. Name:
   `agent-crew-suite-<database hash>-<server token>-<task hash>-<counter>.scope`. The token is random
   and new for each server process. Nothing about processes is stored in the database.
2. `XDG_RUNTIME_DIR` is set for `systemd-run` only. The command sees exactly the environment it
   sees today.
3. **Contained or not run.** If no scope can be made (no user manager, no cgroup v2, no
   `cgroup.kill`), the command does not run. The row goes back to pending without a result and
   without a used round, and the next pass tries again. One event when this begins, not per tick.
   An end counts as a result only if the ended, not yet reaped child was in its scope: `systemd-run`
   itself also fails with exit code 1.
4. **The launch of main** is used in two cases only, each decided before the row is claimed: the
   switch is off (case 11), or a unit test passes its own runner. Never as an answer to an error.
   **A crew started inside a suite** is no exception. If `/proc/self/cgroup` names a suite scope, the
   launcher adds `-p BindsTo=<outer> -p After=<outer> -p TimeoutStopSec=2`. The inner scope carries
   the hash of its own database, so a second inner server finds it like any other, and systemd ends
   it when the outer scope ends.
5. **Stop** on a cancel, a closed PR, or processes left after a normal end: SIGTERM to the members,
   wait up to the grace, `cgroup.kill`, then wait until the scope is gone or `cgroup.events` says
   `populated 0`. A timeout and a git step go straight to `cgroup.kill`. SIGTERM goes through a
   process handle: open a pidfd, read `cgroup.procs` again, send only if the pid is still listed.
   `cgroup.kill` needs no pid.
6. **Folders are removed after the slot is free,** also after a normal end: `worktree remove`, delete
   the folder, `worktree unlock`, `worktree prune`. After a cancel no further checkout, merge or
   suite starts; only this removal does, on the run's own folders, and it can be repeated safely.
   The squash merge before the slot is taken goes through the launcher too and ends on a cancel.
7. Removed: the Python leader, the parent-death signal, the environment marker, the `/proc`
   search with its remembered sessions, `script_pgid` with its start time, and the change to
   schema 17. The PR ends with schema 16.

## Part 2: nothing starts beside an old suite

1. **One owner per database.** A server takes an exclusive `flock` on a file beside the database and
   keeps it until it ends; the kernel releases it also after SIGKILL. Without the lock a server
   requeues, claims, launches and stops no script test, and tries again at each pass.
2. One function lists the scopes with this database's hash. It has no memory, so a second pass or a
   restart gives the same answer. If the list cannot be read, the answer is "unknown".
3. What the owner may do with a scope it finds:

   | Token | Where | Action |
   |---|---|---|
   | another | anywhere | old, because its server no longer holds the lock: stop it |
   | its own | outside `_script_test_lock` | may be the live run: claim nothing, no signal |
   | its own | under that lock, before a launch | no run is live there: old, stop it |

4. It is asked after the lock is taken (stop the old ones, then requeue the rows once), before the
   drain claims, before the dispatcher claims a script test, and under `_script_test_lock` right
   before each launch.
5. Still alive after the stop, or unknown: claim nothing. A row claimed in between goes back to
   pending without a result and without a used round. One event per blocked scope, not per tick.

## Part 3: a cancel does not wait for GitHub or git

1. The PR state is read in one background thread per run, one read at a time. The launcher looks at
   the cancel event every 250 ms, during every command and during the first read when the slot is taken.
2. An answer that arrives after its run has ended is dropped. Two closed reads 60 s apart end
   the run, as in v2.1. The first read comes every 240 s instead of 300 s, and a read is given up
   after 15 s. So the slot is free at most 240 + 15 + 60 + 15 + 15 = 345 s after the closure, inside
   the 6 minutes of v2.1 case 36. A read without an answer counts as neither open nor closed; the
   6 minutes then count from the first read that is answered.

Unchanged: the slot for the whole row, the first enqueue time, head, base, reruns, `HEAD_FAILED`.

## Cases (real processes and real scopes; the kill is never mocked)

| # | Case | Expected |
|---|---|---|
| 1 | Leader gone; child with `setsid` and empty environment; child that ignores SIGTERM; cancel | scope empty within grace + 5 s |
| 2 | Server killed with SIGKILL during plain, `-n 2`, compound and `exec` commands | next start stops all; row requeued only after that |
| 3 | Old suite alive, dispatcher on, another test queued; the same for the drain | no launch until it is gone, then exactly one |
| 4 | The stop fails on the first pass (injected) | blocked, one event; second pass and a new server still see it; released once gone |
| 5 | Scope of another database, also one started by a test, while this server stops its own old suites | never signalled |
| 6 | Row cancelled while the server was down | suite stopped, row stays cancelled |
| 7 | Cancel while a PR read hangs 20 s, at the slot and during the run; suite ignores SIGTERM | slot free within 15 s |
| 8 | Late "closed" answer of an ended run | does not end the next run |
| 9 | Exit codes 0, 1, 3, 5; output; timeout; environment | as with the launch of main; environment identity hash unchanged |
| 10 | User manager away while the switch is on; the server is killed and started again; the manager returns | no process was ever started, row pending, one event; then exactly one suite. `systemd-run` failing with exit code 1 is never a test result. Unit tests pass without a user manager (only those that need a real scope skip, with the reason) |
| 11 | `AGENT_CREW_TEST_CANCEL_KILL=0` | launch of main, no scope, no stop at start |
| 12 | Inside an outer suite: crew A (own database, own lock path) runs a quiet child; only A is killed; crew B starts on A's database; a sentinel process of the outer suite runs. Then the outer suite is cancelled | B stops A's child before it launches, never two; the sentinel gets no signal. After the cancel all of them are gone, also a child that ignores SIGTERM |
| 13 | The scope list cannot be read | nothing claimed, one event; claims go on when it can be read |
| 14 | Server B starts on the database of the live server A with a running suite; then A is killed | B signals, requeues and claims nothing; after A's death B stops the suite and requeues the row, once |
| 15 | The drain runs a suite; the dispatcher checks for its next claim at the same time | no signal, no second launch, the suite ends normally |
| 16 | A pid read from `cgroup.procs` ends before the SIGTERM, and a real process outside the scope stands in for it | that process gets no signal |
| 17a | Cancel during `worktree add` of the base (checkout made to take 25 s, lock already written), and during the squash merge | slot free within 15 s or never taken; no suite launched after the cancel; no result, no git process; after the removal no folder and no locked entry |
| 17b | Head failed, base has run, `worktree remove` made slow; cancel during the removal | slot already free; no launch after the cancel, no second result, nothing left |
| 18 | PR closed just after a read, suite ignores SIGTERM, each read takes 14 s | both times recorded: second closed read, and slot free within 6 min of the closure |
| 19 | PR closed and open again before the second read | the run goes on |

Cases 3, 4, 7 and 17a must fail at 41aad917.

## Known limits

- A server that dies and is never started again leaves its suite running to its own end.
- A server killed in the 20 to 70 ms before the scope exists leaves a start that the first check
  can miss. The check before each later claim and launch finds it.
- A suite started with the launch of main (switch off, or an older build) has no scope. The switch is
  therefore changed, and this build is first rolled, only with no script test in progress. The roll
  procedure already requires that.
- A command that itself asks systemd for a new unit leaves the scope. No crew command does this.

## Limits of the build, rollback, measure

- The PR gets smaller in production lines than at 41aad917.
- Rollback: the switch of case 11, or a revert. No schema change to undo.
- Done: 7 days with 0 suites still running 60 s after their row was cancelled or after the second
  closed read of their PR, and 0 minutes with two suites of one database.

Prior art: ADOPT systemd scopes and cgroup v2 `cgroup.kill`, the way systemd, Podman and
Kubernetes end a unit with all its children. No new dependency.
