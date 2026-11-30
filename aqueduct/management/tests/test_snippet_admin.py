"""Tests for the Snippet admin surface (validation, superuser gating, console)."""

import json

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

from management.admin import SnippetAdminForm
from management.auth import OIDCBackend
from management.models import Snippet, SnippetType
from management.tests.helpers import (
    SNIPPET_ORG_CUSTOM,
    SNIPPET_ORG_FROM_FIRST_GROUP,
    seed_active_config,
)

User = get_user_model()

SUPERUSER_EMAIL = "you@example.com"

VALID_CODE = """
class C(ConfigSnippet):
    def org_name(self, claims):
        return claims.get("org")
"""

SNIPPET_ALL_CLAIM_GROUPS = """
class MyConfig(ConfigSnippet):
    def team_names(self, claims):
        return claims.get("groups") or []
"""


@override_settings(ADMIN_SUPERUSER_EMAILS=[SUPERUSER_EMAIL])
class SnippetAdminFormTestCase(TestCase):
    def test_valid_code_passes(self):
        form = SnippetAdminForm(
            data={"name": "c", "type": "config", "active": True, "code": SNIPPET_ORG_CUSTOM}
        )
        self.assertTrue(form.is_valid(), form.errors)

    def test_syntax_error_not_rejected(self):
        form = SnippetAdminForm(
            data={
                "name": "c",
                "type": "config",
                "active": True,
                "code": "class C(ConfigSnippet):\n  def bad(self",
            }
        )
        self.assertTrue(form.is_valid(), form.errors)

    def test_wrong_signature_not_rejected(self):
        form = SnippetAdminForm(
            data={
                "name": "c",
                "type": "config",
                "active": True,
                "code": "class C(ConfigSnippet):\n    def org_name(self):\n        return 'x'\n",
            }
        )
        self.assertTrue(form.is_valid(), form.errors)

    def test_second_active_config_demotes_previous(self):
        seed_active_config(SNIPPET_ORG_CUSTOM)

        form = SnippetAdminForm(
            data={"name": "c2", "type": "config", "active": True, "code": VALID_CODE}
        )
        self.assertTrue(form.is_valid(), form.errors)
        form.save()

        self.assertTrue(
            Snippet.objects.filter(name="c2", type=SnippetType.CONFIG, active=True).exists()
        )
        self.assertFalse(
            Snippet.objects.filter(type=SnippetType.CONFIG, active=True).exclude(name="c2").exists()
        )

    def test_editing_active_config_kept_active_is_ok(self):
        # Start from a genuine multi-active state: bulk_create skips save(), so the
        # model's auto-demotion does not fire and both configs are active.
        existing = Snippet.objects.create(
            name="c1", type=SnippetType.CONFIG, active=True, code=SNIPPET_ORG_CUSTOM
        )
        Snippet.objects.bulk_create(
            [Snippet(name="c2", type=SnippetType.CONFIG, active=True, code=VALID_CODE)]
        )
        self.assertEqual(Snippet.objects.filter(type=SnippetType.CONFIG, active=True).count(), 2)

        form = SnippetAdminForm(
            data={"name": existing.name, "type": "config", "active": True, "code": VALID_CODE},
            instance=existing,
        )
        self.assertTrue(form.is_valid(), form.errors)
        form.save()
        # Keeping the edited config active demotes its active sibling: only one stays.
        self.assertEqual(Snippet.objects.filter(type=SnippetType.CONFIG, active=True).count(), 1)
        existing.refresh_from_db()
        self.assertTrue(existing.active)

    def test_inactive_config_allowed_alongside_active(self):
        seed_active_config(SNIPPET_ORG_CUSTOM)

        form = SnippetAdminForm(
            data={"name": "c2", "type": "config", "active": False, "code": VALID_CODE}
        )
        self.assertTrue(form.is_valid(), form.errors)
        form.save()
        self.assertEqual(Snippet.objects.filter(type=SnippetType.CONFIG, active=True).count(), 1)

    def test_promoting_config_demotes_all_previous_active(self):
        seed_active_config(SNIPPET_ORG_CUSTOM)
        Snippet.objects.create(name="old1", type=SnippetType.CONFIG, active=True, code=VALID_CODE)
        Snippet.objects.create(name="old2", type=SnippetType.CONFIG, active=True, code=VALID_CODE)

        form = SnippetAdminForm(
            data={"name": "c2", "type": "config", "active": True, "code": VALID_CODE}
        )
        self.assertTrue(form.is_valid(), form.errors)
        form.save()

        active = Snippet.objects.filter(type=SnippetType.CONFIG, active=True)
        self.assertEqual(active.count(), 1)
        self.assertEqual(active.get().name, "c2")

    def test_two_active_plugins_same_name_allowed(self):
        Snippet.objects.create(name="plug", type=SnippetType.PLUGIN, active=True, code=VALID_CODE)
        form = SnippetAdminForm(
            data={"name": "plug", "type": "plugin", "active": True, "code": VALID_CODE}
        )
        self.assertTrue(form.is_valid(), form.errors)

    def test_plugin_does_not_require_config_snippet_subclass(self):
        form = SnippetAdminForm(
            data={
                "name": "p",
                "type": "plugin",
                "active": True,
                "code": "class Anything:\n    pass\n",
            }
        )
        self.assertTrue(form.is_valid(), form.errors)

    def test_plugin_syntax_error_not_rejected(self):
        form = SnippetAdminForm(
            data={"name": "p", "type": "plugin", "active": True, "code": "def broken("}
        )
        self.assertTrue(form.is_valid(), form.errors)

    def test_order_locked_for_config_only(self):
        form = SnippetAdminForm(
            data={"name": "c", "type": "config", "active": True, "code": VALID_CODE}
        )
        self.assertTrue(form.fields["order"].widget.attrs.get("readonly"))

        plugin = Snippet(type=SnippetType.PLUGIN)
        form2 = SnippetAdminForm(
            data={"name": "p", "type": "plugin", "active": True, "code": VALID_CODE},
            instance=plugin,
        )
        self.assertFalse(form2.fields["order"].widget.attrs.get("readonly"))

    def test_plugin_order_is_saved(self):
        form = SnippetAdminForm(
            data={
                "name": "p",
                "type": "plugin",
                "active": True,
                "order": "7",
                "code": "class P(PluginSnippet):\n    pass\n",
            }
        )
        self.assertTrue(form.is_valid(), form.errors)
        obj = form.save()
        obj.refresh_from_db()
        self.assertEqual(obj.order, 7)

    def test_orm_create_active_config_demotes_previous(self) -> None:
        seed_active_config(SNIPPET_ORG_CUSTOM)
        Snippet.objects.create(name="c2", type=SnippetType.CONFIG, active=True, code=VALID_CODE)

        active = Snippet.objects.filter(type=SnippetType.CONFIG, active=True)
        self.assertEqual(active.count(), 1)
        self.assertEqual(active.get().name, "c2")

    def test_updating_config_to_active_demotes_previous(self) -> None:
        seed_active_config(SNIPPET_ORG_CUSTOM)
        existing = Snippet.objects.create(
            name="c2", type=SnippetType.CONFIG, active=False, code=VALID_CODE
        )

        existing.active = True
        existing.save()

        active = Snippet.objects.filter(type=SnippetType.CONFIG, active=True)
        self.assertEqual(active.count(), 1)
        self.assertEqual(active.get().name, "c2")

    def test_activating_config_does_not_touch_active_plugins(self) -> None:
        seed_active_config(SNIPPET_ORG_CUSTOM)
        plugin1 = Snippet.objects.create(
            name="p1", type=SnippetType.PLUGIN, active=True, code=VALID_CODE
        )
        plugin2 = Snippet.objects.create(
            name="p2", type=SnippetType.PLUGIN, active=True, code=VALID_CODE
        )

        config = Snippet.objects.create(
            name="new-config", type=SnippetType.CONFIG, active=True, code=VALID_CODE
        )

        self.assertTrue(config.active)
        # The newly-activated config demoted the old one (only 1 active config).
        self.assertEqual(Snippet.objects.filter(type=SnippetType.CONFIG, active=True).count(), 1)
        # Active plugins are left untouched: both remain active.
        plugin1.refresh_from_db()
        plugin2.refresh_from_db()
        self.assertTrue(plugin1.active)
        self.assertTrue(plugin2.active)
        self.assertEqual(Snippet.objects.filter(type=SnippetType.PLUGIN, active=True).count(), 2)


@override_settings(ADMIN_SUPERUSER_EMAILS=[SUPERUSER_EMAIL])
class SnippetAdminAuthorizationTestCase(TestCase):
    def setUp(self):
        self.superuser = User.objects.create_superuser(
            username="admin", email=SUPERUSER_EMAIL, password="pw"
        )
        self.staff = User.objects.create_user(
            username="staff", email="staff@example.com", password="pw", is_staff=True
        )
        self.changelist_url = reverse("admin:management_snippet_changelist")
        self.console_url = reverse("admin:management_snippet_test_console")

    def test_superuser_can_view_changelist(self):
        self.client.force_login(self.superuser)
        resp = self.client.get(self.changelist_url)
        self.assertEqual(resp.status_code, 200)

    def test_superuser_add_form_renders_code_editor(self):
        self.client.force_login(self.superuser)
        resp = self.client.get(reverse("admin:management_snippet_add"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "snippet-code-input")
        self.assertContains(resp, "@codemirror/lang-python")

    def test_superuser_add_form_includes_both_default_code_templates(self):
        self.client.force_login(self.superuser)
        resp = self.client.get(reverse("admin:management_snippet_add"))
        self.assertEqual(resp.status_code, 200)
        # Plugin default is exposed for prefill when the type is set to plugin.
        self.assertContains(resp, 'id="plugin-default-code"')
        self.assertContains(resp, "class MyPlugin(PluginSnippet)")
        # Config default is exposed for prefill when the type is set to config.
        self.assertContains(resp, 'id="config-default-code"')
        self.assertContains(resp, "class Test(ConfigSnippet)")

    def test_change_form_includes_console_buttons_next_to_type(self):
        # The config / plugin test console buttons are wired into the change form
        # beside the type field. The buttons are injected client-side via JS, so we
        # assert on the markup (CSS hook + the console URLs and labels) that drives
        # them.
        self.client.force_login(self.superuser)
        resp = self.client.get(reverse("admin:management_snippet_add"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "snippet-type-console-buttons")
        self.assertContains(resp, "Config test console")
        self.assertContains(resp, "Plugin test console")
        self.assertContains(resp, reverse("admin:management_snippet_test_console"))
        self.assertContains(resp, reverse("admin:management_snippet_plugin_test_console"))

    def test_non_superuser_staff_forbidden_on_changelist(self):
        self.client.force_login(self.staff)
        resp = self.client.get(self.changelist_url)
        self.assertEqual(resp.status_code, 403)

    def test_non_superuser_forbidden_on_console(self):
        self.client.force_login(self.staff)
        resp = self.client.get(self.console_url)
        self.assertEqual(resp.status_code, 403)

    def test_anonymous_forbidden_on_console(self):
        resp = self.client.get(self.console_url)
        # Anonymous users are redirected to the login page (or 403), never 200.
        self.assertNotEqual(resp.status_code, 200)

    def test_superuser_not_in_allowlist_forbidden_on_changelist(self):
        other = User.objects.create_superuser(
            username="other", email="other@example.com", password="pw"
        )
        self.client.force_login(other)
        resp = self.client.get(self.changelist_url)
        self.assertEqual(resp.status_code, 403)

    @override_settings(ADMIN_SUPERUSER_EMAILS=["someone-else@example.com"])
    def test_admin_group_superuser_requires_allowlisted_email(self):
        # Drive a real OIDC login flow: the active snippet's team_names() surfaces the
        # "admins" group, so ADMIN_GROUP promotes this user to superuser on login.
        # Being a superuser alone is NOT sufficient — their email must also be on
        # ADMIN_SUPERUSER_EMAILS to use the snippet admin.
        seed_active_config(SNIPPET_ALL_CLAIM_GROUPS)
        user = User.objects.create_user(username="you", email="you@example.com")
        with override_settings(
            ADMIN_GROUP="admins",
            ENABLE_OAUTH_GROUP_MANAGEMENT=True,
            OIDC_RP_SIGN_ALGO="HS256",
            OIDC_RP_IDP_SIGN_KEY="test-key",
        ):
            OIDCBackend().update_user(user, {"groups": ["admins"]})
        user.refresh_from_db()
        self.assertTrue(user.is_superuser)  # promoted via admin-group membership
        self.client.force_login(user)
        resp = self.client.get(self.changelist_url)
        self.assertEqual(resp.status_code, 403)


@override_settings(ADMIN_SUPERUSER_EMAILS=[SUPERUSER_EMAIL])
class SnippetConsoleTestCase(TestCase):
    def setUp(self):
        self.superuser = User.objects.create_superuser(
            username="admin", email=SUPERUSER_EMAIL, password="pw"
        )
        self.client.force_login(self.superuser)
        self.url = reverse("admin:management_snippet_test_console")

    def test_get_shows_console(self):
        resp = self.client.get(self.url)
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Config test console")
        self.assertContains(resp, "executes real server code")
        self.assertContains(resp, "restricted to superusers")

    def test_get_prefills_example_code_and_payload(self):
        resp = self.client.get(self.url)
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "class Test(ConfigSnippet)")
        self.assertContains(resp, "display_team_names")
        self.assertContains(resp, '"email"')
        self.assertContains(resp, "you@example.com")
        self.assertContains(resp, '"groups"')
        self.assertContains(resp, "E123-Students")
        self.assertNotContains(resp, "snippet-console-example")
        self.assertContains(resp, "snippet-console-code")

    def test_runs_methods_against_payload(self):
        resp = self.client.post(
            self.url,
            {"code": SNIPPET_ORG_FROM_FIRST_GROUP, "payload": json.dumps({"groups": ["acme"]})},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Compilation succeeded.")
        self.assertContains(resp, "org_name(claims)")
        self.assertContains(resp, "acme")
        self.assertContains(resp, "user_group(claims)")

    def test_rejects_invalid_code(self):
        resp = self.client.post(
            self.url, {"code": "class C(ConfigSnippet):\n  oops", "payload": "{}"}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "failed to compile")

    def test_rejects_invalid_json(self):
        resp = self.client.post(
            self.url, {"code": SNIPPET_ORG_FROM_FIRST_GROUP, "payload": "{not json"}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Invalid JSON test input")


PLUGIN_CODE = """\
class MyPlugin(PluginSnippet):
    def before_request(self, request, token, body):
        body["flagged"] = True
        return body

    def after_response(self, response):
        response.data["audited"] = True
"""


@override_settings(ADMIN_SUPERUSER_EMAILS=[SUPERUSER_EMAIL])
class PluginConsoleTestCase(TestCase):
    def setUp(self):
        self.superuser = User.objects.create_superuser(
            username="admin", email=SUPERUSER_EMAIL, password="pw"
        )
        self.client.force_login(self.superuser)
        self.url = reverse("admin:management_snippet_plugin_test_console")

    def test_get_shows_console_with_example_data(self):
        resp = self.client.get(self.url)
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Plugin test console")
        self.assertContains(resp, "Plugin code")
        self.assertContains(resp, "class MyPlugin(PluginSnippet)")
        self.assertContains(resp, '"model"')

    def test_runs_plugin_hooks_against_payload(self):
        resp = self.client.post(
            self.url,
            {"code": PLUGIN_CODE, "payload": json.dumps({"model": "gpt-4.1-nano", "messages": []})},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Plugin compiled and ran.")
        self.assertContains(resp, "before_request returned transformed body")
        self.assertContains(resp, "after_response ran")

    def test_rejects_invalid_code(self):
        resp = self.client.post(
            self.url, {"code": "class P(PluginSnippet):\n  oops", "payload": "{}"}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "failed to compile")

    def test_rejects_invalid_json(self):
        resp = self.client.post(self.url, {"code": PLUGIN_CODE, "payload": "{not json"})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Invalid JSON test input")

    def test_plugin_change_form_has_no_endpoint_registry(self):
        snippet = Snippet.objects.create(
            name="ep-guard",
            type=SnippetType.PLUGIN,
            active=True,
            code="class P(PluginSnippet):\n    pass\n",
        )
        resp = self.client.get(reverse("admin:management_snippet_change", args=[snippet.pk]))
        self.assertEqual(resp.status_code, 200)
        self.assertNotContains(resp, "plugin-endpoint-panel")
        self.assertNotContains(resp, 'data-key="chat/completions"')
        self.assertNotContains(resp, "plugin-generate-stub")

    def test_plugin_console_has_no_endpoint_registry(self):
        # The manually-maintained endpoint/checkbox list was removed to avoid
        # drift when new endpoints are added. The plugin test console should no
        # longer render it.
        resp = self.client.get(self.url)
        self.assertEqual(resp.status_code, 200)
        self.assertNotContains(resp, "plugin-endpoint-checkboxes")
        self.assertNotContains(resp, 'data-key="chat/completions"')
        self.assertNotContains(resp, "plugin-generate-stub")

    def test_api_list_picker_renders_registry_endpoints(self):
        # The picker is populated from the live @run_plugins registry, so it must
        # expose known endpoints without re-introducing a static checkbox list.
        resp = self.client.get(self.url)
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'id="id_api"')
        self.assertContains(resp, 'id="api-examples"')
        self.assertContains(resp, 'id="api-list-data"')
        # Options are injected client-side from the embedded registry data, so
        # assert on the data rather than server-rendered <option> tags.
        keys = [item["key"] for item in json.loads(self._api_list_json(resp))]
        self.assertIn("chat/completions", keys)
        self.assertIn("embeddings", keys)
        self.assertIn("audio/speech", keys)
        self.assertNotContains(resp, "plugin-endpoint-checkboxes")
        self.assertNotContains(resp, 'data-key="chat/completions"')

    @staticmethod
    def _api_list_json(resp) -> str:
        html = resp.content.decode()
        start = html.index('id="api-list-data"') + len('id="api-list-data"')
        start = html.index(">", start) + 1
        end = html.index("</script>", start)
        return html[start:end]

    def test_api_list_data_includes_request_and_response_examples(self):
        resp = self.client.get(self.url)
        self.assertEqual(resp.status_code, 200)
        payload = json.loads(self._api_list_json(resp))
        chat = next(item for item in payload if item["key"] == "chat/completions")
        self.assertIn("messages", chat["request_example"])
        kinds = {ex["kind"] for ex in chat["response_examples"]}
        self.assertEqual(kinds, {"json", "streaming"})
        # JSON-only endpoints expose only a JSON example.
        embeddings = next(item for item in payload if item["key"] == "embeddings")
        self.assertEqual([ex["kind"] for ex in embeddings["response_examples"]], ["json"])
