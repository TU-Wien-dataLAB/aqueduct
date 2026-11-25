"""Synchronize the models and MCP servers of the connection files into access records.

Run after migrations and before serving traffic. Invalid connection files make the
command fail, which blocks startup. New resources start unapproved; resources missing
from the files become unavailable but keep their approval and rules, which apply again
when a resource with the same ID returns.
"""

from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from gateway.config import get_mcp_config, get_router_config, mcp_config_exists
from management.models import Resource, ResourceKind


class Command(BaseCommand):
    help = "Synchronize models and MCP servers from the connection files into access records."

    def handle(self, *args: Any, **options: Any) -> None:
        configured = self._configured_resources()
        with transaction.atomic():
            for kind, resources in configured.items():
                self._sync(kind, resources)

    def _configured_resources(self) -> dict[ResourceKind, dict[str, str]]:
        """Stable ID -> name of each configured resource, by kind."""
        get_router_config.cache_clear()
        get_mcp_config.cache_clear()
        try:
            models = {
                model["model_info"]["id"]: model["model_name"]
                for model in get_router_config().get("model_list", [])
            }
            if not mcp_config_exists():
                self.stderr.write(
                    f"MCP config file {settings.MCP_CONFIG_FILE_PATH} not found; "
                    "no MCP servers are configured."
                )
            servers = {server["id"]: name for name, server in get_mcp_config().items()}
        except RuntimeError as e:
            raise CommandError(str(e)) from e
        return {ResourceKind.MODEL: models, ResourceKind.MCP_SERVER: servers}

    def _sync(self, kind: ResourceKind, configured: dict[str, str]) -> None:
        existing = {r.config_id: r for r in Resource.objects.filter(kind=kind)}
        new = []
        for config_id, name in configured.items():
            resource = existing.get(config_id)
            if resource is None:
                Resource.objects.create(kind=kind, config_id=config_id, name=name)
                new.append(name)
            elif resource.name != name or not resource.in_config:
                resource.name = name
                resource.in_config = True
                resource.save(update_fields=["name", "in_config"])

        missing = Resource.objects.filter(kind=kind, in_config=True).exclude(
            config_id__in=configured
        )
        missing_names = sorted(missing.values_list("name", flat=True))
        missing.update(in_config=False)

        label = ResourceKind(kind).label
        self.stdout.write(f"{label}s: {len(configured)} configured.")
        if new:
            self.stdout.write(f"  New, awaiting admin approval: {', '.join(sorted(new))}")
        if missing_names:
            self.stdout.write(f"  Missing, now unavailable: {', '.join(missing_names)}")
