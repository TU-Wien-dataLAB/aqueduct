"""Who may use which model or MCP server.

A resource is usable only while it is approved and present in the connection files.
Then the first explicit rule along the principal's chain wins, falling back to the
resource's ``*`` rule:

- personal token: token -> user -> org -> *
- service-account token: token -> team -> org -> *
- website user: user -> org -> *

Rules are read from the database on every check, so admin changes apply immediately.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from django.contrib.auth.models import AbstractBaseUser
from django.core.exceptions import ObjectDoesNotExist
from django.db.models import Q

from gateway import config
from gateway.config import MCPServerConfig
from management.models import AccessEffect, AccessRule, Resource, ResourceKind, Token
from management.models.resource import SUBJECT_LABEL_RELATIONS

Principal = Token | AbstractBaseUser
Chain = list[tuple[str, int]]


@dataclass(frozen=True)
class ResourceAccess:
    resource: Resource
    allowed: bool
    explanation: str


def _org_id(user: AbstractBaseUser) -> int | None:
    try:
        org_id: int = user.profile.org_id  # type: ignore[attr-defined]
    except ObjectDoesNotExist:
        return None
    return org_id


def _chain(principal: Principal) -> Chain:
    """Subjects whose rules apply to the principal, most specific first."""
    user: AbstractBaseUser
    if isinstance(principal, Token):
        if principal.service_account_id is not None:
            team = principal.service_account.team  # type: ignore[union-attr]
            return [("token", principal.pk), ("team", team.pk), ("org", team.org_id)]
        chain = [("token", principal.pk), ("user", principal.user_id)]
        user = principal.user
    else:
        chain = [("user", principal.pk)]
        user = principal
    org_id = _org_id(user)
    if org_id is not None:
        chain.append(("org", org_id))
    return chain


def _decide(resource: Resource, rules: dict[str, AccessRule], chain: Chain) -> ResourceAccess:
    if not resource.in_config:
        return ResourceAccess(
            resource, False, "Unavailable: missing from the connection files at the last sync."
        )
    if not resource.approved:
        return ResourceAccess(resource, False, "Unavailable: not approved by an admin.")
    for field, _pk in chain:
        if (rule := rules.get(field)) is not None:
            allowed = rule.effect == AccessEffect.ALLOW
            verb = "Allowed" if allowed else "Denied"
            return ResourceAccess(
                resource, allowed, f"{verb} by the rule for {rule.subject_label}."
            )
    allowed = resource.default_effect == AccessEffect.ALLOW
    levels = ", ".join(field for field, _pk in chain)
    return ResourceAccess(
        resource,
        allowed,
        f"{'Allowed' if allowed else 'Denied'} by the * rule: no {levels} rule matched.",
    )


def resource_access(
    principal: Principal, kind: ResourceKind | None = None, config_ids: Iterable[str] | None = None
) -> list[ResourceAccess]:
    """Decide and explain the principal's access to each matching resource."""
    resources = Resource.objects.all()
    if kind is not None:
        resources = resources.filter(kind=kind)
    if config_ids is not None:
        resources = resources.filter(config_id__in=list(config_ids))

    chain = _chain(principal)
    subjects = Q()
    for field, pk in chain:
        subjects |= Q(**{f"{field}_id": pk})
    rules: dict[int, dict[str, AccessRule]] = defaultdict(dict)
    for rule in AccessRule.objects.filter(subjects, resource__in=resources).select_related(
        *SUBJECT_LABEL_RELATIONS
    ):
        rules[rule.resource_id][rule.subject_field] = rule  # type: ignore[index]

    return [_decide(resource, rules[resource.pk], chain) for resource in resources]


def allowed_config_ids(principal: Principal, kind: ResourceKind) -> set[str]:
    """Stable IDs of the resources of one kind the principal may use."""
    return {a.resource.config_id for a in resource_access(principal, kind) if a.allowed}


def available_models(principal: Principal) -> list[dict[str, Any]]:
    """Router config entries of the models the principal may use."""
    allowed = allowed_config_ids(principal, ResourceKind.MODEL)
    return [
        model
        for model in config.get_router_config().get("model_list", [])
        if model.get("model_info", {}).get("id") in allowed
    ]


def available_mcp_servers(principal: Principal) -> dict[str, MCPServerConfig]:
    """Configured MCP servers the principal may use, by name.

    Raises ``RuntimeError`` when the MCP config cannot be loaded.
    """
    allowed = allowed_config_ids(principal, ResourceKind.MCP_SERVER)
    return {name: s for name, s in config.get_mcp_config().items() if s["id"] in allowed}


def _allowed(principal: Principal, kind: ResourceKind, config_id: str) -> bool:
    decisions = resource_access(principal, kind, [config_id])
    return bool(decisions) and decisions[0].allowed


def model_blocked(token: Token, name: str) -> bool:
    """Whether a name, alias or deployment ID resolves to a configured model the token may
    not use. Names matching no configured model are not blocked here: routing rejects them.
    """
    config_id = config.get_model_resource_id(name)
    return config_id is not None and not _allowed(token, ResourceKind.MODEL, config_id)


def mcp_server_for(token: Token, name: str) -> MCPServerConfig | None:
    """The configured MCP server the token may use under this name, else ``None``.

    Raises ``RuntimeError`` when the MCP config cannot be loaded.
    """
    server = config.get_mcp_config().get(name)
    if server is None or not _allowed(token, ResourceKind.MCP_SERVER, server["id"]):
        return None
    return server
