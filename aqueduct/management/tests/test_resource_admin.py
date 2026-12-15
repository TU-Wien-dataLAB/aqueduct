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


SUBJECTS = ("token", "user", "team", "org")


def rule_form(index: int, **fields) -> dict[str, str]:
    """One rule row; its "Applies to" type defaults to the subject given."""
    keys = ("id", "subject_type", "effect", *SUBJECTS)
    data = {f"rules-{index}-{key}": "" for key in keys}
    subject_type = next((field for field in SUBJECTS if field in fields), "")
    data[f"rules-{index}-subject_type"] = subject_type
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
            "allow token &#x27;Initial token for TUna&#x27; (TUna) of me@example.com; "
            "deny user else@example.com; allow org E060; * deny",
        )

    def test_a_rule_applies_to_the_picker_of_its_type(self):
        team = Team.objects.get(name="Whale")
        # A value left in another type's hidden picker is ignored.
        response = self.post_change(
            [
                {
                    "subject_type": "team",
                    "effect": AccessEffect.DENY,
                    "org": self.org.pk,
                    "team": team.pk,
                }
            ]
        )

        self.assertEqual(response.status_code, 302)
        rule = AccessRule.objects.get()
        self.assertEqual((rule.org_id, rule.team_id), (None, team.pk))

    def test_a_rule_needs_a_type_and_a_subject_of_that_type(self):
        for rule, error in (
            ({"subject_type": "org", "effect": AccessEffect.DENY}, "Choose the org this rule"),
            (
                {"subject_type": "team", "effect": AccessEffect.DENY, "org": self.org.pk},
                "Choose the team this rule",
            ),
            ({"effect": AccessEffect.DENY}, "This field is required."),
        ):
            with self.subTest(rule=rule):
                response = self.post_change([rule])

                self.assertEqual(response.status_code, 200)
                self.assertContains(response, error)
                self.assertFalse(AccessRule.objects.exists())

    def test_each_subject_has_at_most_one_rule_per_resource(self):
        response = self.post_change(
            [
                {"effect": AccessEffect.ALLOW, "org": self.org.pk},
                {"effect": AccessEffect.DENY, "org": self.org.pk},
            ]
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Please correct the duplicate data for org.")
        self.assertFalse(AccessRule.objects.exists())

    def test_a_new_rule_for_a_subject_with_a_saved_rule_says_so_once(self):
        AccessRule.objects.create(resource=self.nano, effect=AccessEffect.ALLOW, org=self.org)

        response = self.post_change([{"effect": AccessEffect.DENY, "org": self.org.pk}])

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "This org already has a rule for this resource.", count=1)
        self.assertNotContains(response, "Please correct the duplicate data")
        self.assertEqual(AccessRule.objects.get().effect, AccessEffect.ALLOW)

    def test_rules_are_listed_in_check_order_and_end_with_everyone(self):
        user = User.objects.get(username="Else")
        for field, subject in (
            ("org", self.org),
            ("team", Team.objects.get(name="Whale")),
            ("user", user),
            ("token", Token.objects.get(name="Initial token for TUna")),
        ):
            AccessRule.objects.create(
                resource=self.nano, effect=AccessEffect.DENY, **{field: subject}
            )

        response = self.client.get(self.change_url)

        formset = response.context["inline_admin_formsets"][0].formset
        self.assertEqual([form.instance.subject_field for form in formset.forms], list(SUBJECTS))
        html = response.content.decode()
        self.assertLess(html.index('id="rules-empty"'), html.index("Everyone (*)"))
        self.assertEqual(html.count('name="default_effect"'), 1)
        # Each row shows only the picker of its type.
        self.assertIn('data-subject="user">', html)
        self.assertIn('data-subject="team" hidden>', html)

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


@_RENDER_HTML
class SubjectAccessRulesTest(TestCase):
    """The rules of one org, team, user or token, edited on its own admin page."""

    fixtures: ClassVar[list[str]] = ["gateway_data.json"]

    def setUp(self):
        self.client.force_login(User.objects.get(username="Me"))
        self.org = Org.objects.get(name="E060")
        self.url = reverse("admin:management_org_change", args=[self.org.pk])

    def model(self, config_id: str) -> Resource:
        return Resource.objects.get(kind=ResourceKind.MODEL, config_id=config_id)

    def post_org(self, models: list[dict] = (), servers: list[dict] = ()):
        """Post the org page with these new rows in its model and MCP server tables."""
        data = {"name": self.org.name}
        for prefix, rules in (("model_access_rules", models), ("mcp_server_access_rules", servers)):
            data.update(
                {
                    f"{prefix}-TOTAL_FORMS": str(len(rules)),
                    f"{prefix}-INITIAL_FORMS": "0",
                    f"{prefix}-MIN_NUM_FORMS": "0",
                    f"{prefix}-MAX_NUM_FORMS": "1000",
                }
            )
            for index, rule in enumerate(rules):
                data.update({f"{prefix}-{index}-{k}": str(v) for k, v in rule.items()})
        return self.client.post(self.url, data)

    def test_rules_added_on_the_org_page_name_the_org(self):
        server = Resource.objects.get(kind=ResourceKind.MCP_SERVER, config_id="test-server")
        response = self.post_org(
            models=[
                {"resource": self.model("dall-e-2").pk, "effect": AccessEffect.DENY},
                {"resource": self.model("gpt-4.1-nano").pk, "effect": AccessEffect.ALLOW},
            ],
            servers=[{"resource": server.pk, "effect": AccessEffect.DENY}],
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            {
                (r.resource.config_id, r.effect, r.org_id, r.team_id)
                for r in AccessRule.objects.all()
            },
            {
                ("dall-e-2", AccessEffect.DENY, self.org.pk, None),
                ("gpt-4.1-nano", AccessEffect.ALLOW, self.org.pk, None),
                ("test-server", AccessEffect.DENY, self.org.pk, None),
            },
        )
        # The model's own page shows the same rule.
        model_page = self.client.get(
            reverse("admin:management_modelresource_change", args=[self.model("dall-e-2").pk])
        )
        rules = model_page.context["inline_admin_formsets"][0].formset.forms
        self.assertEqual([form.instance.org_id for form in rules], [self.org.pk])

    def test_each_table_lists_and_offers_only_its_kind(self):
        server = Resource.objects.get(kind=ResourceKind.MCP_SERVER, config_id="test-server")
        AccessRule.objects.create(resource=server, effect=AccessEffect.DENY, org=self.org)
        AccessRule.objects.create(
            resource=self.model("dall-e-2"), effect=AccessEffect.DENY, org=self.org
        )
        Resource.objects.filter(config_id="dall-e-2").update(approved=False)
        Resource.objects.filter(config_id="whisper-1").update(in_config=False)

        response = self.client.get(self.url)

        tables = {
            formset.formset.prefix: formset for formset in response.context["inline_admin_formsets"]
        }
        models, servers = tables["model_access_rules"], tables["mcp_server_access_rules"]
        self.assertEqual(models.opts.verbose_name_plural, "Model access rules")
        self.assertEqual(servers.opts.verbose_name_plural, "MCP server access rules")
        self.assertEqual(
            [form.instance.resource.config_id for form in models.formset.forms], ["dall-e-2"]
        )
        self.assertEqual(
            [form.instance.resource.config_id for form in servers.formset.forms], ["test-server"]
        )
        model_choices = models.formset.empty_form.fields["resource"]
        server_choices = servers.formset.empty_form.fields["resource"]
        self.assertEqual(model_choices.label, "Model")
        self.assertEqual(server_choices.label, "MCP server")
        self.assertEqual(
            {resource.kind for resource in model_choices.queryset}, {ResourceKind.MODEL}
        )
        self.assertEqual(
            {resource.kind for resource in server_choices.queryset}, {ResourceKind.MCP_SERVER}
        )
        self.assertContains(response, "dall-e-2 (awaiting approval)")
        self.assertContains(response, "whisper-1 (missing from connection files)")

    def test_a_model_table_rejects_an_mcp_server(self):
        server = Resource.objects.get(kind=ResourceKind.MCP_SERVER, config_id="test-server")

        response = self.post_org(models=[{"resource": server.pk, "effect": AccessEffect.DENY}])

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Select a valid choice.")
        self.assertFalse(AccessRule.objects.exists())

    def test_one_rule_per_resource(self):
        nano = self.model("gpt-4.1-nano").pk
        response = self.post_org(
            [
                {"resource": nano, "effect": AccessEffect.DENY},
                {"resource": nano, "effect": AccessEffect.ALLOW},
            ]
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Please correct the duplicate data for resource.")
        self.assertFalse(AccessRule.objects.exists())

    def test_a_new_rule_for_a_resource_with_a_saved_rule_says_so_once(self):
        nano = self.model("gpt-4.1-nano")
        AccessRule.objects.create(resource=nano, effect=AccessEffect.ALLOW, org=self.org)

        response = self.post_org([{"resource": nano.pk, "effect": AccessEffect.DENY}])

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "This org already has a rule for this resource.", count=1)
        self.assertEqual(AccessRule.objects.get().effect, AccessEffect.ALLOW)

    def test_every_subject_page_has_both_tables_but_add_pages_do_not(self):
        team = Team.objects.get(name="Whale")
        team.oauth_group_name = "whales"
        team.save()
        pages = {
            "org": reverse("admin:management_org_change", args=[self.org.pk]),
            "team": reverse("admin:management_team_change", args=[team.pk]),
            "user": reverse("admin:auth_user_change", args=[User.objects.get(username="Me").pk]),
            "token": reverse(
                "admin:management_token_change", args=[Token.objects.get(name="My Token").pk]
            ),
        }
        for subject, url in pages.items():
            with self.subTest(subject=subject):
                # An OAuth-managed team keeps its rules editable.
                page = self.client.get(url)
                self.assertContains(page, "Model access rules")
                self.assertContains(page, "MCP server access rules")
        self.assertContains(
            self.client.get(pages["team"]), "MCP server access rules (service-account tokens only)"
        )
        for url in (
            reverse("admin:management_org_add"),
            reverse("admin:management_team_add"),
            reverse("admin:management_token_add"),
        ):
            with self.subTest(url=url):
                self.assertNotContains(self.client.get(url), "access_rules-TOTAL_FORMS")
