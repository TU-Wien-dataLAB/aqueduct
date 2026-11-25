"""Django admin: resource approval, rule editing and the token access checker."""

from typing import ClassVar

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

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

User = get_user_model()

_RENDER_HTML = override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    }
)


def rule_form(index: int, **fields) -> dict[str, str]:
    data = {f"rules-{index}-{key}": "" for key in ("id", "effect", "org", "team", "user", "token")}
    data.update({f"rules-{index}-{key}": str(value) for key, value in fields.items()})
    return data


@_RENDER_HTML
class ResourceAdminTest(TestCase):
    fixtures: ClassVar[list[str]] = ["gateway_data.json"]

    def setUp(self):
        self.client.force_login(User.objects.get(username="Me"))
        self.org = Org.objects.get(name="E060")
        self.nano = Resource.objects.get(kind=ResourceKind.MODEL, config_id="gpt-4.1-nano")
        self.change_url = reverse("admin:management_modelresource_change", args=[self.nano.pk])

    def post_change(self, rules: list[dict], **fields):
        data = {
            "approved": "on",
            "default_effect": AccessEffect.ALLOW,
            "rules-TOTAL_FORMS": str(len(rules)),
            "rules-INITIAL_FORMS": "0",
            "rules-MIN_NUM_FORMS": "0",
            "rules-MAX_NUM_FORMS": "1000",
            **fields,
        }
        for index, rule in enumerate(rules):
            data.update(rule_form(index, **rule))
        return self.client.post(self.change_url, data)

    def test_approve_action_approves_only_selected_resources(self):
        Resource.objects.update(approved=False)

        self.client.post(
            reverse("admin:management_modelresource_changelist"),
            {"action": "approve", "_selected_action": [self.nano.pk]},
        )

        self.assertEqual(
            set(Resource.objects.filter(approved=True).values_list("config_id", flat=True)),
            {"gpt-4.1-nano"},
        )

    def test_models_and_mcp_servers_are_listed_separately_with_their_status(self):
        Resource.objects.filter(config_id="dall-e-2").update(approved=False)
        Resource.objects.filter(config_id="whisper-1").update(in_config=False)

        models = self.client.get(reverse("admin:management_modelresource_changelist"))
        servers = self.client.get(reverse("admin:management_mcpserverresource_changelist"))

        self.assertContains(models, "gpt-4.1-nano")
        self.assertContains(models, "Awaiting approval")
        self.assertContains(models, "Missing from connection files")
        self.assertNotContains(models, "test-server")
        self.assertContains(servers, "test-server")

    def test_rules_are_edited_inline_and_summarized(self):
        token = Token.objects.get(name="Initial token for TUna")
        response = self.post_change(
            [
                {"effect": AccessEffect.ALLOW, "org": self.org.pk},
                {"effect": AccessEffect.DENY, "user": User.objects.get(username="Else").pk},
                {"effect": AccessEffect.ALLOW, "token": token.pk},
            ],
            default_effect=AccessEffect.DENY,
        )

        self.assertEqual(response.status_code, 302)
        self.nano.refresh_from_db()
        self.assertEqual(self.nano.default_effect, AccessEffect.DENY)
        self.assertEqual(
            {(r.effect, r.org_id, r.user_id, r.token_id) for r in self.nano.rules.all()},
            {
                (AccessEffect.ALLOW, self.org.pk, None, None),
                (AccessEffect.DENY, None, 3, None),
                (AccessEffect.ALLOW, None, None, token.pk),
            },
        )
        changelist = self.client.get(reverse("admin:management_modelresource_changelist"))
        self.assertContains(
            changelist,
            "* deny; allow org E060; deny user else@example.com; "
            "allow token &#x27;Initial token for TUna&#x27; (TUna) of me@example.com",
        )

    def test_rule_must_name_exactly_one_subject(self):
        team = Team.objects.get(name="Whale")
        for rule in (
            {"effect": AccessEffect.DENY, "org": self.org.pk, "team": team.pk},
            {"effect": AccessEffect.DENY},
        ):
            with self.subTest(rule=rule):
                response = self.post_change([rule])

                self.assertEqual(response.status_code, 200)
                self.assertContains(response, "Choose exactly one org, team, user or token")
                self.assertFalse(AccessRule.objects.exists())

    def test_each_subject_has_at_most_one_rule_per_resource(self):
        response = self.post_change(
            [
                {"effect": AccessEffect.ALLOW, "org": self.org.pk},
                {"effect": AccessEffect.DENY, "org": self.org.pk},
            ]
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Only one rule per org, team, user or token")
        self.assertFalse(AccessRule.objects.exists())

    def test_resources_come_only_from_the_startup_sync(self):
        response = self.client.get(reverse("admin:management_modelresource_add"))

        self.assertEqual(response.status_code, 403)


@_RENDER_HTML
class TokenAccessCheckerTest(TestCase):
    fixtures: ClassVar[list[str]] = ["gateway_data.json"]

    def setUp(self):
        self.client.force_login(User.objects.get(username="Me"))
        self.token = Token.objects.get(name="My Token")

    def access_page(self, token: Token):
        return self.client.get(reverse("admin:management_token_access", args=[token.pk]))

    def test_explains_the_winning_rule_and_availability_blocks(self):
        def model(config_id: str) -> Resource:
            return Resource.objects.get(kind=ResourceKind.MODEL, config_id=config_id)

        AccessRule.objects.create(
            resource=model("gpt-4.1-nano"),
            effect=AccessEffect.DENY,
            org=Org.objects.get(name="E060"),
        )
        AccessRule.objects.create(
            resource=model("gpt-4.1-nano"), effect=AccessEffect.ALLOW, token=self.token
        )
        AccessRule.objects.create(
            resource=model("dall-e-2"), effect=AccessEffect.DENY, org=Org.objects.get(name="E060")
        )
        Resource.objects.filter(config_id="whisper-1").update(approved=False)
        Resource.objects.filter(config_id="gpt-image-1").update(in_config=False)

        response = self.access_page(self.token)

        self.assertContains(
            response, "Allowed by the rule for token &#x27;My Token&#x27; of me@example.com."
        )
        self.assertContains(response, "Denied by the rule for org E060.")
        self.assertContains(response, "Unavailable: not approved by an admin.")
        self.assertContains(response, "Unavailable: missing from the connection files")
        self.assertContains(response, "Allowed by the * rule: no token, user, org rule matched.")
        self.assertContains(response, "test-server")

    def test_service_account_tokens_check_their_team(self):
        team = Team.objects.get(name="Whale")
        account = ServiceAccount.objects.create(team=team, name="checker account")
        token = Token(
            name="SA token", user=User.objects.get(username="Me"), service_account=account
        )
        token._set_new_key()
        token.save()
        AccessRule.objects.create(
            resource=Resource.objects.get(kind=ResourceKind.MODEL, config_id="gpt-4.1-nano"),
            effect=AccessEffect.DENY,
            team=team,
        )

        response = self.access_page(token)

        self.assertContains(response, "Denied by the rule for team Whale (E060).")
        self.assertContains(response, "no token, team, org rule matched.")

    def test_token_change_page_links_to_the_checker(self):
        response = self.client.get(reverse("admin:management_token_change", args=[self.token.pk]))

        self.assertContains(
            response, reverse("admin:management_token_access", args=[self.token.pk])
        )
