"""Startup synchronization of connection-file resources into access records."""

import json
import tempfile
from io import StringIO
from pathlib import Path

import yaml
from django.core.management import CommandError, call_command
from django.test import TestCase, override_settings

from gateway.config import get_mcp_config, get_router, get_router_config
from management.models import AccessEffect, AccessRule, Org, Resource, ResourceKind


def model(name: str, model_id: str | None) -> dict:
    info = {} if model_id is None else {"id": model_id}
    return {"model_name": name, "litellm_params": {"model": f"openai/{name}"}, "model_info": info}


def server(server_id: str | None) -> dict:
    entry = {"type": "streamable-http", "url": "http://mcp.internal/mcp"}
    if server_id is not None:
        entry["id"] = server_id
    return entry


class SyncResourcesTest(TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.router_path = Path(directory.name) / "router.yaml"
        self.mcp_path = Path(directory.name) / "mcp.json"
        self.enterContext(
            override_settings(
                LITELLM_ROUTER_CONFIG_FILE_PATH=self.router_path,
                MCP_CONFIG_FILE_PATH=str(self.mcp_path),
            )
        )
        for cache in (get_router_config, get_router, get_mcp_config):
            self.addCleanup(cache.cache_clear)
        self.org = Org.objects.create(name="Sync org")

    def configure(self, models: list[dict], servers: dict | None = None) -> None:
        self.router_path.write_text(yaml.safe_dump({"model_list": models}))
        if servers is None:
            self.mcp_path.unlink(missing_ok=True)
        else:
            self.mcp_path.write_text(json.dumps({"mcpServers": servers}))

    def sync(self) -> str:
        out = StringIO()
        call_command("sync_resources", stdout=out, stderr=out)
        return out.getvalue()

    def state(self) -> set[tuple[str, str, str, bool, bool]]:
        return {
            (r.kind, r.config_id, r.name, r.approved, r.in_config) for r in Resource.objects.all()
        }

    def test_first_import_creates_every_resource_unapproved(self):
        self.configure([model("nano", "nano-id")], {"search": server("search-id")})

        output = self.sync()

        self.assertEqual(
            self.state(),
            {
                (ResourceKind.MODEL, "nano-id", "nano", False, True),
                (ResourceKind.MCP_SERVER, "search-id", "search", False, True),
            },
        )
        self.assertEqual({r.default_effect for r in Resource.objects.all()}, {AccessEffect.ALLOW})
        self.assertIn("nano", output)
        self.assertIn("approval", output)

    def test_renaming_keeps_approval_and_rules(self):
        self.configure([model("nano", "nano-id")])
        self.sync()
        resource = Resource.objects.get(config_id="nano-id")
        resource.approved = True
        resource.save()
        AccessRule.objects.create(resource=resource, effect=AccessEffect.DENY, org=self.org)

        self.configure([model("nano-v2", "nano-id")])
        self.sync()

        self.assertEqual(self.state(), {(ResourceKind.MODEL, "nano-id", "nano-v2", True, True)})
        self.assertTrue(AccessRule.objects.filter(resource=resource, org=self.org).exists())

    def test_missing_resource_keeps_its_state_until_it_returns(self):
        self.configure([model("nano", "nano-id")], {"search": server("search-id")})
        self.sync()
        Resource.objects.update(approved=True)
        search = Resource.objects.get(config_id="search-id")
        AccessRule.objects.create(resource=search, effect=AccessEffect.DENY, org=self.org)

        self.configure([model("nano", "nano-id")], {})
        self.sync()
        self.assertIn((ResourceKind.MCP_SERVER, "search-id", "search", True, False), self.state())

        self.configure([model("nano", "nano-id")], {"search": server("search-id")})
        self.sync()
        self.assertIn((ResourceKind.MCP_SERVER, "search-id", "search", True, True), self.state())
        self.assertTrue(AccessRule.objects.filter(resource=search, org=self.org).exists())

    def test_missing_mcp_config_file_means_no_servers(self):
        self.configure([model("nano", "nano-id")], {"search": server("search-id")})
        self.sync()

        self.configure([model("nano", "nano-id")], None)
        output = self.sync()

        self.assertIn((ResourceKind.MCP_SERVER, "search-id", "search", False, False), self.state())
        self.assertIn(str(self.mcp_path), output)

    def test_invalid_connection_files_fail_without_changes(self):
        self.configure([model("nano", "nano-id")], {"search": server("search-id")})
        self.sync()
        before = self.state()

        invalid = [
            ([model("nano", None)], {"search": server("search-id")}),
            ([model("nano", "same"), model("mini", "same")], {}),
            ([model("nano", "nano-id"), model("nano", "other-id")], {}),
            ([model("nano", "nano-id")], {"search": server(None)}),
            ([model("nano", "nano-id")], {"a": server("same"), "b": server("same")}),
        ]
        for models, servers in invalid:
            with self.subTest(models=models, servers=servers):
                self.configure(models, servers)
                with self.assertRaises(CommandError):
                    self.sync()
                self.assertEqual(self.state(), before)

    def test_malformed_mcp_config_file_fails(self):
        self.configure([model("nano", "nano-id")])
        self.mcp_path.write_text("{not json")

        with self.assertRaises(CommandError):
            self.sync()
