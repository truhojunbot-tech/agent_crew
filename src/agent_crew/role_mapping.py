"""Provider-neutral, durable project role assignment (#337)."""

from __future__ import annotations

import logging
from collections.abc import Mapping


logger = logging.getLogger(__name__)

ROLE_ORDER = ("implementer", "reviewer", "tester")
DEFAULT_ROLE_TO_AGENT = {
    "implementer": "codex",
    "reviewer": "claude",
    # #772: the test stage is a deterministic script run (script_tester.py),
    # not a provider. The Gemini provider code remains for Athena work.
    "tester": "script",
}
#: Agent-keyed legacy state (``worktrees: {agent: path}``) names a worktree's
#: role by its agent. This is a schema reading, not the default provider: a
#: A legacy gemini worktree can still be read as a tester worktree; the
#: effective role mapping refuses that provider for general test work (#924).
LEGACY_AGENT_TO_ROLE = {"codex": "implementer", "claude": "reviewer", "gemini": "tester"}
#: Provider alias running Antigravity's Claude models on the existing ``agy``
#: binary (#1249). Claude family for review independence, Gemini pane/worktree
#: and ``agy`` runner for execution.
AGY_CLAUDE_AGENT = "agy-claude"
KNOWN_ROLE_AGENTS = frozenset((
    *LEGACY_AGENT_TO_ROLE, "claude_cloud", "script", "agy", AGY_CLAUDE_AGENT, "chatgpt",
))
#: Backends that can only ever review (#1000). ``chatgpt`` answers a GitHub
#: review request; it has no checkout to implement or test in.
REVIEWER_ONLY_AGENTS = frozenset(("chatgpt",))
EXPLICIT_SOURCE = "explicit project config"
LEGACY_SOURCE = "legacy state.json.roles"
DEFAULT_SOURCE = "hardcoded default"


class RoleResolutionError(ValueError):
    """Typed refusal to select a provider from unusable role configuration."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


def default_role_mapping() -> dict[str, str]:
    """The baseline map, used only when a project has no role configuration."""
    return dict(DEFAULT_ROLE_TO_AGENT)


def default_agent_for_role(role: str) -> str:
    try:
        return DEFAULT_ROLE_TO_AGENT[role]
    except KeyError as exc:
        raise RoleResolutionError("unknown_agent", f"unknown role {role!r}") from exc


def resolve_agent_role(agent: str) -> str:
    """Resolve a legacy agent worktree key without guessing its role."""
    try:
        return LEGACY_AGENT_TO_ROLE[agent]
    except KeyError as exc:
        raise RoleResolutionError("unknown_agent", f"unknown agent {agent!r}") from exc


def provider_family(agent: object) -> str:
    """Model family of an agent name, for review-independence checks (#871).

    ``claude_cloud`` is the same model as ``claude``; comparing raw strings let
    a claude-implemented PR pass a claude_cloud review. ``agy-claude`` runs
    Claude models on the ``agy`` binary, so it belongs to the ``claude``
    family for review independence (#1249).
    """
    name = str(agent or "").strip().lower()
    if name == "claude" or name.startswith(("claude-", "claude_")) or name == AGY_CLAUDE_AGENT:
        return "claude"
    for family in ("codex", "gemini"):
        if name.startswith(family):
            return family
    if name == "agy" or name.startswith(("agy-", "agy_")):
        return "gemini"  # the gemini tester binary (#236)
    return name


#: Providers that own a tmux pane / worktree key (#930). ``agy`` and
#: ``agy-claude`` share the ``gemini`` pane and worktree; neither is a pane
#: key of its own.
PANE_PROVIDERS = ("claude", "codex", "gemini")


def is_gemini_family(agent: object) -> bool:
    """True for gemini and its ``agy`` binary aliases (#930)."""
    return provider_family(agent) == "gemini"


def is_agy_claude(agent: object) -> bool:
    """True for ``agy-claude`` (Claude models on the ``agy`` runner, #1249)."""
    return str(agent or "").strip().lower() == AGY_CLAUDE_AGENT


def is_agy_runner(agent: object) -> bool:
    """True for providers dispatched through the ``agy`` CLI runner (#236, #1249)."""
    return is_gemini_family(agent) or is_agy_claude(agent)


def pane_provider(agent: object) -> str:
    """The tmux pane / worktree key hosting ``agent``, or ``""`` (#930, #1249)."""
    name = str(agent or "").strip().lower()
    if name in PANE_PROVIDERS:
        return name
    if is_agy_runner(name):
        return "gemini"
    return ""


#: Owner rule (#924, owner 10766/10769): Only Athena may use Gemini outside implementation. The
#: guard is mechanical (owner 15765): every route that could hand work to a
#: gemini-family agent asks :func:`gemini_athena_only_refusal` first.
GEMINI_ATHENA_ONLY = "gemini_athena_only"
#: The whole allowlist. A module constant on purpose: no env var or config
#: file may widen it (#924c). Read only through :func:`gemini_allowed_for_project`.
GEMINI_ALLOWED_PROJECTS = frozenset({"athena"})
#: #1171, owner 19320: every named crew may implement. No config opt-in.
GEMINI_IMPLEMENT_PROJECTS = frozenset({"*"})
#: Owner 19578 (12-17 10:18Z, #1281) widens the review role fleet-wide across
#: every live crew project until the Codex return (12-19 09:37Z). Every other
#: non-implement role stays on :data:`GEMINI_ALLOWED_PROJECTS`. Also a module
#: constant no env var or config file may widen (#924c).
GEMINI_REVIEW_PROJECTS = frozenset({
    "agent_council",
    "agent_crew",
    "ai-general-research",
    "alfred",
    "alpha_engine",
    "apify-forge",
    "athena",
    "btc-quant-engine",
    "claude_autonomous_trader",
    "context-forge-core",
    "digital-seller",
    "estate-intel",
    "halla",
    "quota-core",
    "quota-ops",
    "smart-money-alpha",
})
#: Context keys that name who runs a task (#924b). ``agent`` is the discuss
#: panel member; the list keys are explicit panels and fallback chains.
_AGENT_CONTEXT_KEYS = ("agent_override", "agent", "agents", "panel",
                       "panel_agents", "fallback_chain", "fallback_agents")


def gemini_allowed_for_project(project: object, *, task_type: object = None) -> bool:
    """Gemini may serve ``project`` only when it is Athena (#924b), implement
    on :data:`GEMINI_IMPLEMENT_PROJECTS` (#1171), or review on
    :data:`GEMINI_REVIEW_PROJECTS` (#1281).

    ``project`` must be the server's / queue's own identity, never a value
    read from task context: a caller does not get to name itself Athena.
    ``task_type`` must be the stored task row's own type, never context.
    """
    name = str(project or "").strip().lower()
    if task_type == "implement":
        return bool(name) and (
            "*" in GEMINI_IMPLEMENT_PROJECTS or name in GEMINI_IMPLEMENT_PROJECTS
        )
    if task_type == "review":
        return name in GEMINI_REVIEW_PROJECTS
    return name in GEMINI_ALLOWED_PROJECTS


def _agent_names(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [name for item in value.values() for name in _agent_names(item)]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [name for item in value for name in _agent_names(item)]
    return []


def gemini_agents_in_context(context: object) -> list[str]:
    """Gemini-family agents a task context names as its runner (#924b)."""
    if not isinstance(context, Mapping):
        return []
    names = []
    for key in (*_AGENT_CONTEXT_KEYS, "role_agents"):
        names.extend(_agent_names(context.get(key)))
    return [name.strip() for name in names if is_gemini_family(name)]


def gemini_athena_only_refusal(project: object, agents: object, *,
                               task_type: object = None) -> str | None:
    """Detail of a gemini_athena_only refusal, or ``None`` when allowed.

    ``task_type`` is the task's own stored type (#1171, #1281): ``"implement"``
    reads :data:`GEMINI_IMPLEMENT_PROJECTS`; ``"review"`` reads
    :data:`GEMINI_REVIEW_PROJECTS`; anything else, or ``None`` for panels,
    fallback chains and role configs, reads :data:`GEMINI_ALLOWED_PROJECTS`.
    """
    if gemini_allowed_for_project(project, task_type=task_type):
        return None
    gemini = sorted({name.strip() for name in _agent_names(agents) if is_gemini_family(name)})
    if not gemini:
        return None
    if task_type == "implement":
        if "*" in GEMINI_IMPLEMENT_PROJECTS:
            return f"gemini-family agent(s) {gemini} need a named project to implement"
        return (f"gemini-family agent(s) {gemini} may only implement on projects "
                f"{sorted(GEMINI_IMPLEMENT_PROJECTS)}; this server is {str(project or '')!r}")
    if task_type == "review":
        return (f"gemini-family agent(s) {gemini} may only review on projects "
                f"{sorted(GEMINI_REVIEW_PROJECTS)}; this server is {str(project or '')!r}")
    return (f"gemini-family agent(s) {gemini} may only serve projects "
            f"{sorted(GEMINI_ALLOWED_PROJECTS)}; this server is {str(project or '')!r}")


def refuse_gemini_outside_athena(project: object, agents: object, *,
                                 task_type: object = None) -> None:
    """Raise the typed ``gemini_athena_only`` refusal when it applies."""
    detail = gemini_athena_only_refusal(project, agents, task_type=task_type)
    if detail is not None:
        raise RoleResolutionError(GEMINI_ATHENA_ONLY, detail)


def gemini_context_refusal(project: object, context: object, *,
                           task_type: object = None) -> str | None:
    """#924b/#1171: refusal for the gemini agents a task context names.

    Only ``agent_override`` -- the per-task runner binding -- is judged with
    the task's own ``task_type``. Panels, fallback chains and ``role_agents``
    in the same context name other runs and stay Athena-only.
    """
    if not isinstance(context, Mapping):
        return None
    runner = _agent_names(context.get("agent_override"))
    others = [name for key in (*_AGENT_CONTEXT_KEYS, "role_agents")
              if key != "agent_override" for name in _agent_names(context.get(key))]
    return (gemini_athena_only_refusal(project, runner, task_type=task_type)
            or gemini_athena_only_refusal(project, others))


#: Which provider families may hold each role (#889). The one policy every
#: route reads: explicit override, ``implementer_agent``, role assignment, fix
#: rounds, retries. ``None`` means no family restriction — review independence
#: is the separate #871 rule. ``claude_cloud`` is in the ``claude`` family.
ROLE_PROVIDER_POLICY: dict[str, tuple[str, ...] | None] = {
    "implementer": ("claude", "codex"),
    "reviewer": None,
    "tester": ("script",),
}
TASK_TYPE_TO_ROLE = {"implement": "implementer", "review": "reviewer", "test": "tester"}
#: The pull routes also accept ``coder`` (an implementer alias) and ``panel``
#: (discussion work, which no provider family is barred from). Without them an
#: anonymous discussion pull was refused as if it were restricted work.
_PULL_ROLE_POLICY: dict[str, tuple[str, ...] | None] = {
    **ROLE_PROVIDER_POLICY,
    "coder": ROLE_PROVIDER_POLICY["implementer"],
    "panel": None,
}


#: Roles the Athena gemini opt-in widens (#1102): the implementer and its pull
#: alias. Reviewer and tester policy are untouched by it.
_GEMINI_IMPLEMENTER_ROLES = frozenset(("implementer", "coder"))


def _gemini_may_implement(project: object) -> bool:
    """The #1102 opt-in reads the implement allowlist (#1171) and nothing else."""
    return gemini_allowed_for_project(project, task_type="implement")


def _project_families(role: object, families: tuple[str, ...] | None,
                      project: object) -> tuple[str, ...] | None:
    """``families`` for ``role`` on ``project``'s server (#1102).

    :data:`ROLE_PROVIDER_POLICY` stays the base. Every named crew may also bind a Gemini
    implementer per task (#1171).
    """
    if (families is not None and role in _GEMINI_IMPLEMENTER_ROLES
            and _gemini_may_implement(project) and "gemini" not in families):
        return (*families, "gemini")
    return families


def role_policy(project: object = None) -> dict[str, list[str] | None]:
    """JSON view of the role policy effective on ``project``'s server, for
    enqueue-side pre-checks (#889, #1102)."""
    effective = {role: _project_families(role, families, project)
                 for role, families in ROLE_PROVIDER_POLICY.items()}
    return {role: (list(families) if families is not None else None)
            for role, families in effective.items()}


def role_policy_refusal(role: object, agent: object, project: object = None) -> str | None:
    """Reason ``agent`` may not hold ``role``, or ``None`` when allowed.

    ``project`` is the server's / queue's own identity (#1102); a gemini-family
    implementer is allowed exactly when :func:`gemini_allowed_for_project` is.
    """
    # #1249: Claude family determines independence, not spend authority.
    # No separate Antigravity implement/fix pool has been admitted.
    if is_agy_claude(agent):
        if role in ("reviewer", "tester"):
            return None
        return f"role_policy: agy-claude may only review or test, refused role {role!r}"
    allowed = ROLE_PROVIDER_POLICY.get(role) if isinstance(role, str) else None
    allowed = _project_families(role, allowed, project)
    if allowed is None or not str(agent or "").strip():
        return None
    if provider_family(agent) in allowed:
        return None
    return (f"role_policy: {str(agent).strip()!r} (family "
            f"{provider_family(agent)!r}) may not hold role {role!r}; "
            f"allowed families: {list(allowed)}")


AGY_CLAUDE_ROLE_REFUSAL = "agy_claude_review_test_only"


def enforce_agy_claude_role(role: object, agent: object) -> None:
    """Reject unsupported bindings, including legacy settings that would silently fall back."""
    if is_agy_claude(agent):
        reason = role_policy_refusal(role, agent)
        if reason:
            raise RoleResolutionError(AGY_CLAUDE_ROLE_REFUSAL, reason)


#: #1123: a gemini implementer is bound by a per-task ``agent_override`` only.
GEMINI_IMPLEMENTER_UNBOUND = "gemini_implementer_unbound"


def gemini_implementer_binding_refusal(task_type: object, context: object) -> str | None:
    """Reason an implement task naming a gemini ``implementer_agent`` is refused.

    Routing reads ``agent_override``, not ``implementer_agent`` (#1102). Without
    a matching override the task would be admitted for gemini and then run on
    the default implementer, so it is refused rather than normalized (#1123).
    """
    if task_type != "implement" or not isinstance(context, Mapping):
        return None
    implementer = context.get("implementer_agent")
    if not isinstance(implementer, str) or not is_gemini_family(implementer):
        return None
    override = context.get("agent_override")
    if isinstance(override, str) and override.strip() == implementer.strip():
        return None
    return (f"{GEMINI_IMPLEMENTER_UNBOUND}: implementer_agent {implementer.strip()!r} "
            f"needs a matching agent_override (got {override!r}); gemini implements "
            "only tasks bound to it per task")


def refuse_gemini_implementer_unbound(task_type: object, context: object) -> None:
    """Raise the typed ``gemini_implementer_unbound`` refusal when it applies."""
    detail = gemini_implementer_binding_refusal(task_type, context)
    if detail is not None:
        raise RoleResolutionError(GEMINI_IMPLEMENTER_UNBOUND, detail)


#: #1421: typed refusal prefix for invalid or conflicting ``context.provider_pin``.
INVALID_PROVIDER_PIN = "invalid_provider_pin"


def provider_pin_refusal(task_type: object, context: object) -> str | None:
    """Reason ``context.provider_pin`` must be refused at admission (#1421).

    ``provider_pin`` opts a row out of pool-hold rerouting. When present it
    must be one of ``claude``, ``codex``, or ``gemini``, and must match any
    explicit ``agent_override`` (and ``implementer_agent`` on implement/fix
    rows) set on the same row.
    """
    if not isinstance(context, Mapping) or "provider_pin" not in context:
        return None
    pin = context["provider_pin"]
    if not isinstance(pin, str) or pin not in PANE_PROVIDERS:
        if isinstance(pin, str) and pin and len(pin) <= 40 and all(
                c.isalnum() or c in "._-" for c in pin):
            return f"{INVALID_PROVIDER_PIN}:{pin}"
        return f"{INVALID_PROVIDER_PIN}:value"
    fields = (("agent_override", "implementer_agent")
              if task_type in ("implement", "fix") else ("agent_override",))
    for field in fields:
        choice = context.get(field)
        if choice is not None and choice != pin:
            return f"{INVALID_PROVIDER_PIN}:mismatch:{field}"
    return None


def anonymous_pull_refusal(role: object, agent: object) -> str | None:
    """Reason a pull by ``agent`` must be refused before it claims (#889).

    A blank agent has no provider family, so :func:`role_policy_refusal` cannot
    judge it. On a pull route that is a bypass: an unnamed caller would receive
    restricted work. Only a role with no family restriction may be pulled
    anonymously; a blank role could match any task type, so it is refused too.
    """
    if str(agent or "").strip():
        return None
    role = role.strip() if isinstance(role, str) else ""
    if role and role in _PULL_ROLE_POLICY and _PULL_ROLE_POLICY[role] is None:
        return None
    return (f"role_policy: an unnamed agent may not pull role {role or '(any)'!r}; "
            "name the provider so the role policy can check its family")


#: Role-mapped backends with no checkout of their own. A task bound to one is
#: dispatchable only while that backend still holds the task's role (#891).
ROLE_BOUND_PROVIDERS = ("claude_cloud", "chatgpt")


def provider_task_types(provider: str, role_to_agent: Mapping[str, str]) -> tuple[str, ...]:
    """Task types ``provider`` holds under the CURRENT role map (#891).

    A binding stored on a task (``agent_override``) is only as current as the
    role map it was written under; claim and dispatch re-read the map here.
    """
    return tuple(sorted(task_type for task_type, role in TASK_TYPE_TO_ROLE.items()
                        if role_to_agent.get(role) == provider))


def validate_explicit_role_agents(mapping: Mapping[str, object],
                                  project: object = None) -> dict[str, str]:
    """Validate a complete explicit mapping and its tester provider policy."""
    if set(mapping) != set(ROLE_ORDER):
        raise ValueError("role_agents must set implementer, reviewer, and tester exactly once")
    result = {}
    for role in ROLE_ORDER:
        agent = mapping[role]
        if not isinstance(agent, str) or not agent.strip():
            raise ValueError(f"agent for {role!r} must be a non-empty string")
        if agent.strip() not in KNOWN_ROLE_AGENTS:
            raise ValueError(f"unknown agent {agent!r} for {role!r}")
        enforce_agy_claude_role(role, agent)
        if role == "tester" and role_policy_refusal(role, agent, project):
            raise ValueError(role_policy_refusal(role, agent, project))
        if role != "reviewer" and agent.strip() in REVIEWER_ONLY_AGENTS:
            raise ValueError(f"agent {agent.strip()!r} is reviewer-only and may not hold {role!r}")
        result[role] = agent.strip()
    return result


def effective_role_mapping(
    state: Mapping[str, object] | None, *, project: str = "unknown",
) -> tuple[dict[str, str], str]:
    """Resolve a project role map, refusing malformed declared assignments.

    ``project`` is the server's own identity (its ``state.json``). A role
    config that would select a gemini-family agent outside Athena is refused
    whole with ``gemini_athena_only`` (#924b), never trimmed to a substitute.
    """
    if not isinstance(state, Mapping):
        return default_role_mapping(), DEFAULT_SOURCE

    explicit = state.get("role_agents")
    if "role_agents" in state:
        # Before validation, so a gemini tester is refused as gemini_athena_only
        # rather than as a generic invalid_role_agents.
        refuse_gemini_outside_athena(project, explicit)
        try:
            if not isinstance(explicit, Mapping):
                raise ValueError("role_agents must be an object")
            mapping = validate_explicit_role_agents(explicit, project)
        except RoleResolutionError:
            raise
        except ValueError as exc:
            raise RoleResolutionError("invalid_role_agents", str(exc)) from exc
        refuse_gemini_outside_athena(project, mapping)
        return mapping, EXPLICIT_SOURCE

    result = default_role_mapping()
    legacy = state.get("roles")
    if isinstance(legacy, list):
        refuse_gemini_outside_athena(
            project, [e.get("agent") for e in legacy if isinstance(e, Mapping)])
        found = False
        for entry in legacy:
            if not isinstance(entry, Mapping):
                continue
            role, agent = entry.get("role"), entry.get("agent")
            enforce_agy_claude_role(role, agent)
            if (role in ROLE_ORDER and isinstance(agent, str) and agent.strip()
                    and role_policy_refusal(role, agent, project) is None):
                result[role] = agent.strip()
                found = True
        if found:
            return result, LEGACY_SOURCE
    return result, DEFAULT_SOURCE
