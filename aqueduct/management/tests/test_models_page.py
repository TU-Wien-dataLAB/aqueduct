from typing import ClassVar
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

from management.models import AccessEffect, AccessRule, Org, Resource, ResourceKind, Team


def configured_models(*models: dict) -> dict:
    """A router config whose models all have approved access records."""
    for model in models:
        name = model["model_name"]
        model.setdefault("model_info", {})["id"] = name
        Resource.objects.update_or_create(
            kind=ResourceKind.MODEL, config_id=name, defaults={"name": name, "approved": True}
        )
    return {"model_list": list(models)}


plain_static_files = override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    }
)


@plain_static_files
class ModelsPageTest(TestCase):
    fixtures: ClassVar[list[str]] = ["gateway_data.json"]

    def test_displays_configured_model_metadata(self):
        self.client.force_login(get_user_model().objects.get(pk=1))
        config = configured_models(
            {
                "model_name": "example",
                "model_info": {
                    "contextWindow": 131072,
                    "maxTokens": 8192,
                    "thinkingLevels": ["low", "high", "max"],
                },
            }
        )
        with patch("gateway.config.get_router_config", return_value=config):
            response = self.client.get(reverse("models"))
        self.assertContains(response, "Context window")
        self.assertContains(response, "131,072")
        self.assertContains(response, "Max output tokens")
        self.assertContains(response, "8,192")
        self.assertContains(response, "Thinking levels")
        for level in ("low", "high", "max"):
            self.assertContains(response, level)

    def test_existing_litellm_context_limit_and_missing_metadata(self):
        self.client.force_login(get_user_model().objects.get(pk=1))
        config = configured_models(
            {"model_name": "legacy", "model_info": {"max_tokens": 32768}},
            {"model_name": "no-metadata"},
        )
        with patch("gateway.config.get_router_config", return_value=config):
            response = self.client.get(reverse("models"))
        self.assertContains(response, "Context window", count=1)
        self.assertContains(response, "32,768")
        self.assertNotContains(response, "Max output tokens")
        self.assertNotContains(response, "Thinking levels")

    def test_model_card_link_requires_http_url(self):
        self.client.force_login(get_user_model().objects.get(pk=1))
        config = configured_models(
            {
                "model_name": "safe",
                "model_info": {"model_card_url": "https://huggingface.co/example/model"},
            },
            {"model_name": "unsafe", "model_info": {"model_card_url": "javascript:alert(1)"}},
        )
        with patch("gateway.config.get_router_config", return_value=config):
            response = self.client.get(reverse("models"))
        self.assertContains(response, 'href="https://huggingface.co/example/model"')
        self.assertContains(response, "Model card", count=1)
        self.assertNotContains(response, 'href="javascript:')

    def test_lists_only_models_available_to_the_user(self):
        user = get_user_model().objects.get(pk=1)
        self.client.force_login(user)
        config = configured_models(
            {"model_name": "open-model"},
            {"model_name": "org-denied"},
            {"model_name": "user-allowed"},
            {"model_name": "team-allowed"},
            {"model_name": "unapproved"},
        )
        org = Org.objects.get(name="E060")
        Resource.objects.filter(name="unapproved").update(approved=False)
        for name in ("org-denied", "user-allowed", "team-allowed"):
            AccessRule.objects.create(
                resource=Resource.objects.get(name=name), effect=AccessEffect.DENY, org=org
            )
        AccessRule.objects.create(
            resource=Resource.objects.get(name="user-allowed"), effect=AccessEffect.ALLOW, user=user
        )
        AccessRule.objects.create(
            resource=Resource.objects.get(name="team-allowed"),
            effect=AccessEffect.ALLOW,
            team=Team.objects.get(name="Whale"),
        )

        with patch("gateway.config.get_router_config", return_value=config):
            response = self.client.get(reverse("models"))

        names = [model["model_name"] for model in response.context["model_list"]]
        self.assertEqual(names, ["open-model", "user-allowed"])


@plain_static_files
class MCPServersPageTest(TestCase):
    fixtures: ClassVar[list[str]] = ["gateway_data.json"]

    def test_lists_only_servers_available_to_the_user(self):
        self.client.force_login(get_user_model().objects.get(pk=1))
        hidden = Resource.objects.create(
            kind=ResourceKind.MCP_SERVER, config_id="hidden", name="hidden", approved=True
        )
        AccessRule.objects.create(
            resource=hidden, effect=AccessEffect.DENY, org=Org.objects.get(name="E060")
        )
        servers = {
            name: {"id": name, "type": "streamable-http", "url": f"http://{name}/mcp"}
            for name in ("test-server", "hidden", "unsynced")
        }

        with patch("gateway.config.get_mcp_config", return_value=servers):
            response = self.client.get(reverse("mcp_servers"))

        self.assertEqual(list(response.context["mcp_servers"]), ["test-server"])
