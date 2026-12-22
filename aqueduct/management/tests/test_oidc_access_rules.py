"""Tests for OIDC claims-driven model and MCP access rules (#268)."""

import json
from typing import ClassVar
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.db import IntegrityError
from django.test import TestCase, override_settings
from django.urls import reverse

from management.auth import OIDCBackend
from management.models import (
    AccessEffect,
    AccessRule,
    AccessRuleSource,
    Org,
    Resource,
    ResourceKind,
    ServiceAccount,
    Team,
    UserProfile,
)
from management.resource_access import resource_access
from management.snippets import ConfigSnippet, compile_snippet
from management.tests.helpers import make_token, seed_active_config

User = get_user_model()

OIDC_SETTINGS = {
    "OIDC_RP_SIGN_ALGO": "HS256",
    "OIDC_RP_IDP_SIGN_KEY": "test-key",
    "ENABLE_OAUTH_GROUP_MANAGEMENT": False,
}

_RENDER_HTML = override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    }
)


SNIPPET_CLAIMS_ACCESS_RULES = """\
class MyConfig(ConfigSnippet):
    def access_rules(self, claims) -> AccessRules | None:
        return claims.get("access_rules")
"""


SNIPPET_ACCESS_RULES_RAISES = """\
class MyConfig(ConfigSnippet):
    def access_rules(self, claims):
        raise RuntimeError("boom")
"""


class AccessRulesSnippetTestCase(TestCase):
    def test_default_access_rules_returns_none(self):
        self.assertIsNone(ConfigSnippet().access_rules({"roles": ["admin"]}))

    def test_snippet_with_access_rules_type_annotation_compiles(self):
        snippet = compile_snippet(SNIPPET_CLAIMS_ACCESS_RULES)
        payload = {"access_rules": {"allow": {"models": ["gpt-4.1-nano"]}}}
        self.assertEqual(snippet.access_rules(payload), payload["access_rules"])

    def test_wrong_access_rules_signature_rejected(self):
        code = """\
class C(ConfigSnippet):
    def access_rules(self):
        return None
"""
        with self.assertRaises(ValidationError) as ctx:
            compile_snippet(code)
        self.assertIn("access_rules", str(ctx.exception))

    def test_console_runs_access_rules_method(self):
        superuser = User.objects.create_superuser(
            username="admin", email="admin@example.com", password="pw"
        )
        self.client.force_login(superuser)
        url = reverse("admin:management_snippet_test_console")
        payload = {"access_rules": {"allow": {"models": ["gpt-4.1-nano"], "mcp": ["test-server"]}}}

        resp = self.client.post(
            url, {"code": SNIPPET_CLAIMS_ACCESS_RULES, "payload": json.dumps(payload)}
        )

        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "access_rules(claims)")
        self.assertContains(resp, "gpt-4.1-nano")
        self.assertContains(resp, "test-server")


@override_settings(**OIDC_SETTINGS)
class OIDCAccessRulesSyncTestCase(TestCase):
    fixtures: ClassVar[list[str]] = ["gateway_data.json"]

    def setUp(self):
        self.backend = OIDCBackend()
        self.org = Org.objects.get(name="E060")
        self.user = User.objects.get(username="Else")
        self.nano = Resource.objects.get(kind=ResourceKind.MODEL, config_id="gpt-4.1-nano")
        self.dalle = Resource.objects.get(kind=ResourceKind.MODEL, config_id="dall-e-2")
        self.mcp = Resource.objects.get(kind=ResourceKind.MCP_SERVER, config_id="test-server")
        seed_active_config(SNIPPET_CLAIMS_ACCESS_RULES)

    def _login(self, claims: dict, user=None):
        target = user or self.user
        with patch.object(OIDCBackend, "_org", return_value=self.org):
            return self.backend.update_user(target, claims)

    def test_create_user_syncs_idp_model_and_mcp_rules(self):
        new_user = User.objects.create_user(username="fresh", email="fresh@example.com")
        claims = {
            "email": "fresh@example.com",
            "access_rules": {
                "allow": {"models": ["gpt-4.1-nano"], "mcp": ["test-server"]},
                "deny": {"models": ["dall-e-2"]},
            },
        }
        with (
            patch.object(OIDCBackend, "_org", return_value=self.org),
            patch(
                "mozilla_django_oidc.auth.OIDCAuthenticationBackend.create_user",
                return_value=new_user,
            ),
        ):
            self.backend.create_user(claims)

        rules = {
            (r.resource.kind, r.resource.config_id): (r.effect, r.source)
            for r in AccessRule.objects.filter(user=new_user).select_related("resource")
        }
        self.assertEqual(
            rules,
            {
                (ResourceKind.MODEL, "gpt-4.1-nano"): (AccessEffect.ALLOW, AccessRuleSource.IDP),
                (ResourceKind.MODEL, "dall-e-2"): (AccessEffect.DENY, AccessRuleSource.IDP),
                (ResourceKind.MCP_SERVER, "test-server"): (
                    AccessEffect.ALLOW,
                    AccessRuleSource.IDP,
                ),
            },
        )

    def test_update_user_adds_updates_and_removes_idp_rules_across_logins(self):
        self._login(
            {
                "access_rules": {
                    "allow": {"models": ["gpt-4.1-nano"], "mcp": ["test-server"]},
                    "deny": {"models": ["dall-e-2"]},
                }
            }
        )
        # Re-login flips gpt-4.1-nano to deny and drops dall-e-2 and test-server.
        self._login({"access_rules": {"deny": {"models": ["gpt-4.1-nano"]}}})

        rules = list(AccessRule.objects.filter(user=self.user).select_related("resource"))
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].resource, self.nano)
        self.assertEqual(rules[0].effect, AccessEffect.DENY)
        self.assertEqual(rules[0].source, AccessRuleSource.IDP)

    def test_none_leaves_existing_idp_rules_unchanged(self):
        self._login({"access_rules": {"allow": {"models": ["gpt-4.1-nano"]}}})

        self._login({"access_rules": None})

        rule = AccessRule.objects.get(user=self.user)
        self.assertEqual(rule.resource, self.nano)
        self.assertEqual(rule.effect, AccessEffect.ALLOW)
        self.assertEqual(rule.source, AccessRuleSource.IDP)

    def test_empty_result_removes_all_idp_rules_without_touching_admin_or_other_users(self):
        other = User.objects.get(username="Me")
        AccessRule.objects.create(
            resource=self.dalle,
            user=self.user,
            effect=AccessEffect.DENY,
            source=AccessRuleSource.ADMIN,
        )
        AccessRule.objects.create(
            resource=self.nano, user=other, effect=AccessEffect.ALLOW, source=AccessRuleSource.IDP
        )
        self._login(
            {"access_rules": {"allow": {"models": ["gpt-4.1-nano"], "mcp": ["test-server"]}}}
        )

        self._login({"access_rules": {}})

        self.assertFalse(
            AccessRule.objects.filter(user=self.user, source=AccessRuleSource.IDP).exists()
        )
        self.assertTrue(
            AccessRule.objects.filter(
                user=self.user, resource=self.dalle, source=AccessRuleSource.ADMIN
            ).exists()
        )
        self.assertTrue(
            AccessRule.objects.filter(
                user=other, resource=self.nano, source=AccessRuleSource.IDP
            ).exists()
        )

    def test_admin_user_rule_wins_over_idp_and_logs(self):
        AccessRule.objects.create(
            resource=self.nano,
            user=self.user,
            effect=AccessEffect.DENY,
            source=AccessRuleSource.ADMIN,
        )

        with self.assertLogs("aqueduct", level="INFO") as logs:
            self._login({"access_rules": {"allow": {"models": ["gpt-4.1-nano", "dall-e-2"]}}})

        nano_rule = AccessRule.objects.get(user=self.user, resource=self.nano)
        self.assertEqual(nano_rule.effect, AccessEffect.DENY)
        self.assertEqual(nano_rule.source, AccessRuleSource.ADMIN)
        dalle_rule = AccessRule.objects.get(user=self.user, resource=self.dalle)
        self.assertEqual(dalle_rule.effect, AccessEffect.ALLOW)
        self.assertEqual(dalle_rule.source, AccessRuleSource.IDP)
        self.assertTrue(any("gpt-4.1-nano" in msg for msg in logs.output))

    def test_same_id_in_allow_and_deny_lets_deny_win_with_warning(self):
        with self.assertLogs("aqueduct", level="WARNING") as logs:
            self._login(
                {
                    "access_rules": {
                        "allow": {"models": ["gpt-4.1-nano"]},
                        "deny": {"models": ["gpt-4.1-nano"]},
                    }
                }
            )

        rule = AccessRule.objects.get(user=self.user, resource=self.nano)
        self.assertEqual(rule.effect, AccessEffect.DENY)
        self.assertEqual(rule.source, AccessRuleSource.IDP)
        self.assertTrue(any("gpt-4.1-nano" in msg for msg in logs.output))

    def test_same_config_id_across_model_and_mcp_is_not_a_conflict(self):
        shared_mcp = Resource.objects.create(
            kind=ResourceKind.MCP_SERVER,
            config_id="gpt-4.1-nano",
            name="Shared ID MCP",
            approved=True,
            in_config=True,
        )

        self._login(
            {
                "access_rules": {
                    "allow": {"models": ["gpt-4.1-nano"]},
                    "deny": {"mcp": ["gpt-4.1-nano"]},
                }
            }
        )

        model_rule = AccessRule.objects.get(user=self.user, resource=self.nano)
        mcp_rule = AccessRule.objects.get(user=self.user, resource=shared_mcp)
        self.assertEqual(model_rule.effect, AccessEffect.ALLOW)
        self.assertEqual(mcp_rule.effect, AccessEffect.DENY)

    def test_unknown_config_ids_are_logged_and_skipped(self):
        with self.assertLogs("aqueduct", level="WARNING") as logs:
            self._login(
                {
                    "access_rules": {
                        "allow": {"models": ["no-such-model", "gpt-4.1-nano"]},
                        "deny": {"mcp": ["no-such-mcp"]},
                    }
                }
            )

        rules = list(AccessRule.objects.filter(user=self.user))
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].resource, self.nano)
        self.assertTrue(any("no-such-model" in msg for msg in logs.output))
        self.assertTrue(any("no-such-mcp" in msg for msg in logs.output))

    def test_exception_or_malformed_return_preserves_existing_idp_rules(self):
        self._login({"access_rules": {"allow": {"models": ["gpt-4.1-nano"]}}})

        for bad_return in (
            "not-a-dict",
            ["gpt-4.1-nano"],
            {"allow": "not-a-dict"},
            {"allow": {"models": "gpt-4.1-nano"}},
            {"allow": {"models": [123]}},
        ):
            with self.subTest(bad_return=bad_return), self.assertLogs("aqueduct", level="ERROR"):
                self._login({"access_rules": bad_return})
                self.assertTrue(
                    AccessRule.objects.filter(
                        user=self.user, resource=self.nano, source=AccessRuleSource.IDP
                    ).exists()
                )

        with self.assertLogs("aqueduct", level="WARNING") as logs:
            self._login(
                {
                    "access_rules": {
                        "extra": {},
                        "allow": {"models": ["gpt-4.1-nano"], "other": ["x"]},
                    }
                }
            )
        self.assertTrue(any("extra" in msg for msg in logs.output))
        self.assertTrue(any("other" in msg for msg in logs.output))
        self.assertTrue(
            AccessRule.objects.filter(
                user=self.user, resource=self.nano, source=AccessRuleSource.IDP
            ).exists()
        )

        seed_active_config(SNIPPET_ACCESS_RULES_RAISES)
        with self.assertLogs("aqueduct", level="ERROR"):
            self._login({})
        self.assertTrue(
            AccessRule.objects.filter(
                user=self.user, resource=self.nano, source=AccessRuleSource.IDP
            ).exists()
        )

    def test_idp_sync_recreates_rule_after_admin_rule_is_removed(self):
        admin_rule = AccessRule.objects.create(
            resource=self.nano,
            user=self.user,
            effect=AccessEffect.DENY,
            source=AccessRuleSource.ADMIN,
        )
        self._login({"access_rules": {"allow": {"models": ["gpt-4.1-nano"]}}})
        self.assertEqual(
            AccessRule.objects.get(user=self.user, resource=self.nano).pk, admin_rule.pk
        )

        admin_rule.delete()
        self._login({"access_rules": {"allow": {"models": ["gpt-4.1-nano"]}}})
        synced = AccessRule.objects.get(user=self.user, resource=self.nano)
        self.assertEqual(synced.effect, AccessEffect.ALLOW)
        self.assertEqual(synced.source, AccessRuleSource.IDP)

    def test_precedence_explanations_and_unapproved_or_missing_blocks_unchanged(self):
        token = make_token(self.user, "Else key")
        # Org denies gpt-4.1-nano; IdP allow overrides org deny.
        AccessRule.objects.create(resource=self.nano, effect=AccessEffect.DENY, org=self.org)
        # Org allows dall-e-2; IdP deny overrides org allow.
        AccessRule.objects.create(resource=self.dalle, effect=AccessEffect.ALLOW, org=self.org)
        # Unapproved & missing models stay blocked even with IdP allow.
        unapproved = Resource.objects.get(kind=ResourceKind.MODEL, config_id="whisper-1")
        unapproved.approved = False
        unapproved.save()
        missing = Resource.objects.get(kind=ResourceKind.MODEL, config_id="gpt-image-1")
        missing.in_config = False
        missing.save()

        self._login(
            {
                "access_rules": {
                    "allow": {"models": ["gpt-4.1-nano", "whisper-1", "gpt-image-1"]},
                    "deny": {"models": ["dall-e-2"]},
                }
            }
        )

        decisions = {d.resource.config_id: d for d in resource_access(token, ResourceKind.MODEL)}
        self.assertTrue(decisions["gpt-4.1-nano"].allowed)
        self.assertEqual(
            decisions["gpt-4.1-nano"].explanation, "Allowed by the rule for user else@example.com."
        )
        self.assertFalse(decisions["dall-e-2"].allowed)
        self.assertEqual(
            decisions["dall-e-2"].explanation, "Denied by the rule for user else@example.com."
        )
        self.assertFalse(decisions["whisper-1"].allowed)
        self.assertEqual(
            decisions["whisper-1"].explanation, "Unavailable: not approved by an admin."
        )
        self.assertFalse(decisions["gpt-image-1"].allowed)
        self.assertIn("missing from the connection files", decisions["gpt-image-1"].explanation)

        # Token rule beats IdP user rule.
        AccessRule.objects.create(resource=self.nano, effect=AccessEffect.DENY, token=token)
        token_decision = resource_access(token, ResourceKind.MODEL, ["gpt-4.1-nano"])[0]
        self.assertFalse(token_decision.allowed)

        # Website resource_access(user) also honors IdP rules with the same explanation.
        user_decisions = {
            d.resource.config_id: d for d in resource_access(self.user, ResourceKind.MODEL)
        }
        self.assertTrue(user_decisions["gpt-4.1-nano"].allowed)
        self.assertEqual(
            user_decisions["gpt-4.1-nano"].explanation,
            "Allowed by the rule for user else@example.com.",
        )
        self.assertFalse(user_decisions["dall-e-2"].allowed)

        # Service-account token ignores user IdP rules.
        team = Team.objects.get(name="Whale")
        account = ServiceAccount.objects.create(team=team, name="sa-bot")
        sa_token = make_token(self.user, "SA key", service_account=account)
        sa_decision = resource_access(sa_token, ResourceKind.MODEL, ["gpt-4.1-nano"])[0]
        self.assertFalse(sa_decision.allowed)
        self.assertEqual(sa_decision.explanation, "Denied by the rule for org E060.")

    def test_db_constraint_rejects_idp_source_on_non_user_rule(self):
        with self.assertRaises(IntegrityError):
            AccessRule.objects.create(
                resource=self.nano,
                effect=AccessEffect.ALLOW,
                org=self.org,
                source=AccessRuleSource.IDP,
            )


@_RENDER_HTML
class IdPAccessRulesAdminTestCase(TestCase):
    fixtures: ClassVar[list[str]] = ["gateway_data.json"]

    def setUp(self):
        self.admin_user = User.objects.get(username="Me")
        self.else_user = User.objects.get(username="Else")
        self.org = Org.objects.get(name="E060")
        self.nano = Resource.objects.get(kind=ResourceKind.MODEL, config_id="gpt-4.1-nano")
        self.dalle = Resource.objects.get(kind=ResourceKind.MODEL, config_id="dall-e-2")
        self.client.force_login(self.admin_user)

    def test_resource_admin_shows_idp_source_and_keeps_idp_rule_read_only(self):
        idp_rule = AccessRule.objects.create(
            resource=self.nano,
            user=self.else_user,
            effect=AccessEffect.ALLOW,
            source=AccessRuleSource.IDP,
        )
        changelist = self.client.get(reverse("admin:management_modelresource_changelist"))
        self.assertContains(changelist, "allow user else@example.com (IdP)")

        change_url = reverse("admin:management_modelresource_change", args=[self.nano.pk])
        page = self.client.get(change_url)
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "IdP")
        self.assertNotContains(page, 'name="rules-0-effect"')
        self.assertNotContains(page, 'name="rules-0-DELETE"')

        # Submitting the page to add an org rule (and forging an edit/delete on the IdP row)
        # saves the org rule and keeps the IdP rule untouched.
        response = self.client.post(
            change_url,
            {
                "approved": "on",
                "default_effect": AccessEffect.ALLOW,
                "rules-TOTAL_FORMS": "2",
                "rules-INITIAL_FORMS": "1",
                "rules-MIN_NUM_FORMS": "0",
                "rules-MAX_NUM_FORMS": "1000",
                "rules-0-id": str(idp_rule.pk),
                "rules-0-resource": str(self.nano.pk),
                "rules-0-subject_type": "user",
                "rules-0-user": str(self.else_user.pk),
                "rules-0-effect": AccessEffect.DENY,
                "rules-0-DELETE": "on",
                "rules-1-id": "",
                "rules-1-resource": str(self.nano.pk),
                "rules-1-subject_type": "org",
                "rules-1-org": str(self.org.pk),
                "rules-1-team": "",
                "rules-1-user": "",
                "rules-1-token": "",
                "rules-1-effect": AccessEffect.DENY,
            },
        )
        self.assertEqual(response.status_code, 302)
        idp_rule.refresh_from_db()
        self.assertEqual(idp_rule.effect, AccessEffect.ALLOW)
        self.assertEqual(idp_rule.source, AccessRuleSource.IDP)
        self.assertTrue(
            AccessRule.objects.filter(
                resource=self.nano, org=self.org, effect=AccessEffect.DENY
            ).exists()
        )

    def test_user_admin_shows_idp_source_and_keeps_idp_rule_read_only(self):
        idp_rule = AccessRule.objects.create(
            resource=self.nano,
            user=self.else_user,
            effect=AccessEffect.ALLOW,
            source=AccessRuleSource.IDP,
        )
        user_url = reverse("admin:auth_user_change", args=[self.else_user.pk])
        page = self.client.get(user_url)
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "IdP")
        self.assertNotContains(page, 'name="model_access_rules-0-effect"')
        self.assertNotContains(page, 'name="model_access_rules-0-DELETE"')

        profile = UserProfile.objects.get(user=self.else_user)
        response = self.client.post(
            user_url,
            {
                "username": self.else_user.username,
                "email": self.else_user.email,
                "first_name": self.else_user.first_name,
                "last_name": self.else_user.last_name,
                "is_active": "on",
                "date_joined_0": self.else_user.date_joined.strftime("%Y-%m-%d"),
                "date_joined_1": self.else_user.date_joined.strftime("%H:%M:%S"),
                "profile-TOTAL_FORMS": "1",
                "profile-INITIAL_FORMS": "1",
                "profile-MIN_NUM_FORMS": "0",
                "profile-MAX_NUM_FORMS": "1",
                "profile-0-id": str(profile.pk),
                "profile-0-user": str(self.else_user.pk),
                "profile-0-org": str(profile.org_id),
                "profile-0-group": profile.group,
                "model_access_rules-TOTAL_FORMS": "2",
                "model_access_rules-INITIAL_FORMS": "1",
                "model_access_rules-MIN_NUM_FORMS": "0",
                "model_access_rules-MAX_NUM_FORMS": "1000",
                "model_access_rules-0-id": str(idp_rule.pk),
                "model_access_rules-0-user": str(self.else_user.pk),
                "model_access_rules-0-resource": str(self.nano.pk),
                "model_access_rules-0-effect": AccessEffect.DENY,
                "model_access_rules-0-DELETE": "on",
                "model_access_rules-1-id": "",
                "model_access_rules-1-user": str(self.else_user.pk),
                "model_access_rules-1-resource": str(self.dalle.pk),
                "model_access_rules-1-effect": AccessEffect.DENY,
                "mcp_server_access_rules-TOTAL_FORMS": "0",
                "mcp_server_access_rules-INITIAL_FORMS": "0",
                "mcp_server_access_rules-MIN_NUM_FORMS": "0",
                "mcp_server_access_rules-MAX_NUM_FORMS": "1000",
            },
        )
        self.assertEqual(response.status_code, 302)
        idp_rule.refresh_from_db()
        self.assertEqual(idp_rule.effect, AccessEffect.ALLOW)
        self.assertEqual(idp_rule.source, AccessRuleSource.IDP)
        admin_rule = AccessRule.objects.get(user=self.else_user, resource=self.dalle)
        self.assertEqual(admin_rule.effect, AccessEffect.DENY)
        self.assertEqual(admin_rule.source, AccessRuleSource.ADMIN)

    def test_browser_submit_without_idp_inputs_preserves_idp_and_edits_admin_sibling(self):
        idp_rule = AccessRule.objects.create(
            resource=self.nano,
            user=self.else_user,
            effect=AccessEffect.ALLOW,
            source=AccessRuleSource.IDP,
        )
        admin_org_rule = AccessRule.objects.create(
            resource=self.nano,
            org=self.org,
            effect=AccessEffect.ALLOW,
            source=AccessRuleSource.ADMIN,
        )
        change_url = reverse("admin:management_modelresource_change", args=[self.nano.pk])

        # Normal browser submit omits form controls for the read-only IdP row (index 0)
        # while deleting the sibling admin org rule (index 1).
        response = self.client.post(
            change_url,
            {
                "approved": "on",
                "default_effect": AccessEffect.ALLOW,
                "rules-TOTAL_FORMS": "2",
                "rules-INITIAL_FORMS": "2",
                "rules-MIN_NUM_FORMS": "0",
                "rules-MAX_NUM_FORMS": "1000",
                "rules-0-id": str(idp_rule.pk),
                "rules-0-resource": str(self.nano.pk),
                "rules-1-id": str(admin_org_rule.pk),
                "rules-1-resource": str(self.nano.pk),
                "rules-1-subject_type": "org",
                "rules-1-org": str(self.org.pk),
                "rules-1-team": "",
                "rules-1-user": "",
                "rules-1-token": "",
                "rules-1-effect": AccessEffect.ALLOW,
                "rules-1-DELETE": "on",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertTrue(AccessRule.objects.filter(pk=idp_rule.pk).exists())
        self.assertFalse(AccessRule.objects.filter(pk=admin_org_rule.pk).exists())

        # Adding a duplicate user rule for the same user who already has an IdP rule is rejected.
        dup_resp = self.client.post(
            change_url,
            {
                "approved": "on",
                "default_effect": AccessEffect.ALLOW,
                "rules-TOTAL_FORMS": "2",
                "rules-INITIAL_FORMS": "1",
                "rules-MIN_NUM_FORMS": "0",
                "rules-MAX_NUM_FORMS": "1000",
                "rules-0-id": str(idp_rule.pk),
                "rules-0-resource": str(self.nano.pk),
                "rules-1-id": "",
                "rules-1-resource": str(self.nano.pk),
                "rules-1-subject_type": "user",
                "rules-1-org": "",
                "rules-1-team": "",
                "rules-1-user": str(self.else_user.pk),
                "rules-1-token": "",
                "rules-1-effect": AccessEffect.DENY,
            },
        )
        self.assertEqual(dup_resp.status_code, 200)
        self.assertContains(dup_resp, "This user already has a rule for this resource.", count=1)
        idp_rule.refresh_from_db()
        self.assertEqual(idp_rule.effect, AccessEffect.ALLOW)
        self.assertEqual(idp_rule.source, AccessRuleSource.IDP)
