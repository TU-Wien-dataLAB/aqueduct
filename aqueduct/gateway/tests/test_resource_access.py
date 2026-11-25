"""Model and MCP server access: approval, availability and allow/deny rule precedence."""

import json
import tempfile
from pathlib import Path

import yaml
from django.contrib.auth import get_user_model
from django.test import override_settings

from gateway.config import get_router, get_router_config
from gateway.tests.utils import _build_chat_headers
from gateway.tests.utils.base import ChatCompletionsBase
from management.models import (
    AccessEffect,
    AccessRule,
    Org,
    Resource,
    ResourceKind,
    ServiceAccount,
    Team,
    Token,
)

ALLOW, DENY = AccessEffect.ALLOW, AccessEffect.DENY


def model_rule(name: str, effect: str, **subject) -> AccessRule:
    resource = Resource.objects.get(kind=ResourceKind.MODEL, name=name)
    return AccessRule.objects.create(resource=resource, effect=effect, **subject)


class ModelAccessTest(ChatCompletionsBase):
    def setUp(self):
        super().setUp()
        self.org = Org.objects.get(name="E060")
        self.team = Team.objects.get(name="Whale")
        self.user = get_user_model().objects.get(username="Me")
        self.token = Token.objects.get(name="My Token")

    def chat(self, headers=None, model=None):
        payload = {"model": model or self.model, "messages": self.MESSAGES}
        return self.client.post(
            self.url,
            data=json.dumps(payload),
            headers=headers or self.headers,
            content_type="application/json",
        )

    def service_account_headers(self) -> dict[str, str]:
        account = ServiceAccount.objects.create(team=self.team, name="access test account")
        token = Token(name="SA token", user=self.user, service_account=account)
        key = token._set_new_key()
        token.save()
        return _build_chat_headers(key)

    def use_router_config(self, model_list: list[dict]) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "router.yaml"
        path.write_text(yaml.safe_dump({"model_list": model_list}))
        self.enterContext(override_settings(LITELLM_ROUTER_CONFIG_FILE_PATH=path))
        for cache in (get_router_config, get_router):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)

    def set_default(self, effect: str, name: str | None = None) -> None:
        Resource.objects.filter(kind=ResourceKind.MODEL, name=name or self.model).update(
            default_effect=effect
        )

    def test_unapproved_model_is_not_found(self):
        Resource.objects.filter(kind=ResourceKind.MODEL, name=self.model).update(approved=False)

        self.assertEqual(self.chat().status_code, 404)

    def test_missing_model_is_not_found_despite_allow_rule(self):
        Resource.objects.filter(kind=ResourceKind.MODEL, name=self.model).update(in_config=False)
        model_rule(self.model, ALLOW, token=self.token)

        self.assertEqual(self.chat().status_code, 404)

    def test_org_deny_blocks_the_model(self):
        model_rule(self.model, DENY, org=self.org)

        response = self.chat()

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["message"], "Model not found!")

    def test_user_allow_overrides_org_deny(self):
        model_rule(self.model, DENY, org=self.org)
        model_rule(self.model, ALLOW, user=self.user)

        self.assertEqual(self.chat().status_code, 200)

    def test_token_rule_overrides_user_rule(self):
        model_rule(self.model, ALLOW, user=self.user)
        model_rule(self.model, DENY, token=self.token)

        self.assertEqual(self.chat().status_code, 404)

    def test_wildcard_deny_blocks_everyone_except_allowed_org(self):
        self.set_default(DENY)
        self.assertEqual(self.chat().status_code, 404)

        model_rule(self.model, ALLOW, org=self.org)
        self.assertEqual(self.chat().status_code, 200)

    def test_team_allow_overrides_org_deny_for_service_account_token(self):
        headers = self.service_account_headers()
        model_rule(self.model, DENY, org=self.org)
        self.assertEqual(self.chat(headers).status_code, 404)

        model_rule(self.model, ALLOW, team=self.team)
        self.assertEqual(self.chat(headers).status_code, 200)

    def test_personal_token_ignores_team_rules(self):
        self.set_default(DENY)
        model_rule(self.model, ALLOW, team=self.team)

        self.assertEqual(self.chat().status_code, 404)

    def test_service_account_token_ignores_its_creators_user_rule(self):
        headers = self.service_account_headers()
        model_rule(self.model, DENY, user=self.user)

        self.assertEqual(self.chat(headers).status_code, 200)

    def test_alias_resolves_to_the_configured_model(self):
        model_rule(self.model, DENY, org=self.org)

        self.assertEqual(self.chat(model="main").status_code, 404)

    def test_rules_follow_the_stable_id_when_the_model_is_renamed(self):
        model_rule(self.model, DENY, org=self.org)
        self.use_router_config(
            [
                {
                    "model_name": "renamed-nano",
                    "litellm_params": {"model": "openai/gpt-4.1-nano"},
                    "model_info": {"id": "gpt-4.1-nano", "aliases": ["nano"]},
                }
            ]
        )

        for name in ("renamed-nano", "nano", "gpt-4.1-nano"):
            with self.subTest(name=name):
                self.assertEqual(self.chat(model=name).status_code, 404)

    def test_rules_of_other_models_do_not_apply(self):
        model_rule("dall-e-2", DENY, org=self.org)

        self.assertEqual(self.chat().status_code, 200)
