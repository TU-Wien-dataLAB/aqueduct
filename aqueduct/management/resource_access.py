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
from django.db.models import Q
from django.urls import reverse

from gateway import config
from gateway.config import MCPServerConfig
from management.models import (
    AccessEffect,
    AccessRule,
    MCPServerResource,
    ModelResource,
    Resource,
    ResourceKind,
    Token,
    UserProfile,
)
from management.models.resource import SUBJECT_LABEL_RELATIONS, RuleSubject, SubjectField

Principal = Token | AbstractBaseUser


@dataclass(frozen=True)
class ResourceAccess:
    resource: Resource
    allowed: bool
    explanation: str


def _chain(principal: Principal) -> list[tuple[SubjectField, RuleSubject]]:
    if isinstance(principal, Token):
        return principal.rule_subjects()
    return UserProfile.rule_subjects_of(principal)


def _decide(
    resource: Resource, rules: dict[SubjectField, AccessRule], levels: list[SubjectField]
) -> ResourceAccess:
    if not resource.in_config:
        return ResourceAccess(
            resource, False, "Unavailable: missing from the connection files at the last sync."
        )
    if not resource.approved:
        return ResourceAccess(resource, False, "Unavailable: not approved by an admin.")
    for level in levels:
        if (rule := rules.get(level)) is not None:
            allowed = rule.effect == AccessEffect.ALLOW
            verb = "Allowed" if allowed else "Denied"
            return ResourceAccess(
                resource, allowed, f"{verb} by the rule for {rule.subject_label}."
            )
    allowed = resource.default_effect == AccessEffect.ALLOW
    return ResourceAccess(
        resource,
        allowed,
        f"{'Allowed' if allowed else 'Denied'} by the * rule: no {', '.join(levels)} rule matched.",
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
    levels = [level for level, _ in chain]
    subjects = Q()
    for level, subject in chain:
        subjects |= Q((level, subject))
    rules: dict[int, dict[SubjectField, AccessRule]] = defaultdict(dict)
    for rule in AccessRule.objects.filter(subjects, resource__in=resources).select_related(
        *SUBJECT_LABEL_RELATIONS
    ):
        rules[rule.resource_id][rule.subject_field] = rule

    return [_decide(resource, rules[resource.pk], levels) for resource in resources]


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


def awaiting_approval(user: AbstractBaseUser, kind: ResourceKind) -> list[tuple[str, str]]:
    """Name and admin change URL of each configured resource of one kind that awaits
    approval. Empty unless the user is a superuser, who approves resources in the admin."""
    if not user.is_superuser:  # type: ignore[attr-defined]
        return []
    opts = (ModelResource if kind == ResourceKind.MODEL else MCPServerResource)._meta
    return [
        (
            resource.name,
            reverse(f"admin:{opts.app_label}_{opts.model_name}_change", args=[resource.pk]),
        )
        for resource in Resource.objects.filter(kind=kind, approved=False, in_config=True)
    ]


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
