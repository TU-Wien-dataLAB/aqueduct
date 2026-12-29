from pathlib import Path

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.db import connection, transaction
from django.test import TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.urls import reverse

from management.auth import OIDCBackend
from management.models import Org, ServiceAccount, Team, TeamMembership, UserGroup, UserProfile
from management.tests.helpers import join, make_token, make_user, seed_active_config
from management.tests.test_oauth_team_creation import BASE_SETTINGS

User = get_user_model()

ROUTER_CONFIG = Path(__file__).resolve().parents[3] / "example_router_config.yaml"

ORG_THEN_TEAMS = """\
class MyConfig(ConfigSnippet):
    def org_name(self, claims):
        return claims["groups"][0]

    def team_names(self, claims):
        return claims["groups"][1:]
"""


class OrgMoveTest(TestCase):
    def setUp(self):
        self.north = Org.objects.create(name="north")
        self.south = Org.objects.create(name="south")
        self.north_team = Team.objects.create(name="E123", org=self.north)
        self.user = make_user("ana", self.north)
        join(self.user, self.north_team, is_admin=True)

    def teams_of(self, user) -> set[Team]:
        return set(Team.objects.filter(member_profiles__user=user))

    def test_an_org_move_ends_the_memberships_of_the_old_org_and_logs_them(self):
        south_team = Team.objects.create(name="Robotics", org=self.south)
        pipeline = ServiceAccount.objects.create(name="pipeline", team=self.north_team)
        make_token(self.user, "pipeline", service_account=pipeline)
        profile = UserProfile.objects.get(user=self.user)
        profile.org = self.south
        with self.assertLogs("aqueduct", "INFO") as logs:
            profile.save()
        join(self.user, south_team)
        profile.save()
        self.assertEqual(self.teams_of(self.user), {south_team})
        team = self.north_team.pk
        self.assertEqual(
            logs.output,
            [
                f"INFO:aqueduct:Org move of ana@example.com ends their membership in team {team} "
                "(E123), admin: True.",
                f"WARNING:aqueduct:ana@example.com left team {team} but owns its service account "
                f"{pipeline.pk} (pipeline); transfer it.",
            ],
        )

    def test_a_save_without_an_org_move_deletes_nothing(self):
        profile = UserProfile.objects.get(user=self.user)
        with CaptureQueriesContext(connection) as queries:
            profile.save()
            profile.org = self.south
            profile.save(update_fields=["requests_per_minute"])
        self.assertFalse([q for q in queries if q["sql"].startswith("DELETE")])
        self.assertEqual(self.teams_of(self.user), {self.north_team})

    def test_a_save_compares_with_the_stored_org_not_the_loaded_one(self):
        stale = UserProfile.objects.get(user=self.user)
        UserProfile.objects.filter(user=self.user).update(org=self.south)
        stale.refresh_from_db()
        stale.save()
        UserProfile.objects.only("id", "user").get(user=self.user).save()
        self.assertEqual(self.teams_of(self.user), {self.north_team})

    def test_a_move_retried_after_a_rollback_still_ends_the_old_memberships(self):
        profile = UserProfile.objects.get(user=self.user)
        profile.org = self.south
        with self.assertRaises(RuntimeError), transaction.atomic():
            profile.save()
            raise RuntimeError
        profile.save()
        self.assertEqual(self.teams_of(self.user), set())

    @override_settings(**BASE_SETTINGS)
    def test_a_sign_in_from_another_org_moves_the_user_with_their_oauth_teams(self):
        seed_active_config(ORG_THEN_TEAMS)
        self.north_team.oauth_group_name = "E123"
        self.north_team.save()
        south_team = Team.objects.create(name="E123", org=self.south, oauth_group_name="E123")

        OIDCBackend().update_user(self.user, {"groups": ["south", "E123"]})

        self.assertEqual(UserProfile.objects.get(user=self.user).org, self.south)
        self.assertEqual(self.teams_of(self.user), {south_team})


@override_settings(LITELLM_ROUTER_CONFIG_FILE_PATH=ROUTER_CONFIG)
class TeamAdminTest(TestCase):
    def setUp(self):
        self.north = Org.objects.create(name="north")
        self.south = Org.objects.create(name="south")
        self.team = Team.objects.create(name="NLP", org=self.north)
        self.member = make_user("member", self.north)
        self.foreigner = make_user("foreigner", self.south)
        join(self.member, self.team)
        admin = make_user("admin", self.north)
        admin.is_staff = admin.is_superuser = True
        admin.save()
        self.client.force_login(admin)
        self.url = reverse("admin:management_team_change", args=[self.team.pk])

    def post(self, **changes):
        """Submit the change form as rendered, with `changes` applied."""
        page = self.client.get(self.url).context
        forms = [page["adminform"].form]
        for formset in page["inline_admin_formsets"]:
            forms += [formset.formset.management_form, *formset.formset.forms]
        data = {}
        for form in forms:
            for name in form.fields:
                value = form[name].value()
                if value is None or value is False:
                    continue
                data[form.add_prefix(name)] = (
                    [str(v) for v in value] if isinstance(value, list) else str(value)
                )
        data.update(changes)
        return self.client.post(self.url, data)

    def test_refuses_a_member_from_another_org(self):
        response = self.post(**{"teammembership_set-1-user_profile": self.foreigner.profile.pk})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "foreigner@example.com is in another organization.")
        self.assertEqual(set(self.team.member_profiles.all()), {self.member.profile})

    def test_refuses_to_move_a_team_with_members_to_another_org(self):
        response = self.post(org=self.south.pk)
        self.assertContains(response, "member@example.com is in another organization.")
        self.team.refresh_from_db()
        self.assertEqual(self.team.org, self.north)

    def test_moves_a_team_once_its_members_are_removed(self):
        response = self.post(org=self.south.pk, **{"teammembership_set-0-DELETE": "on"})
        self.assertEqual(response.status_code, 302)
        self.team.refresh_from_db()
        self.assertEqual(self.team.org, self.south)
        self.assertFalse(TeamMembership.objects.filter(team=self.team).exists())

    def test_adds_a_member_from_a_hosted_org(self):
        """A team that hosts another org may take a member from it."""
        self.team.additional_orgs.add(self.south)
        response = self.post(**{"teammembership_set-1-user_profile": self.foreigner.profile.pk})
        self.assertEqual(response.status_code, 302)
        self.assertIn(self.foreigner.profile, self.team.member_profiles.all())


class StopHostingTest(TeamAdminTest):
    """Taking an org off a team's additional orgs removes its members, after asking."""

    def setUp(self):
        super().setUp()
        self.team.additional_orgs.add(self.south)
        join(self.foreigner, self.team, is_admin=True)

    test_refuses_a_member_from_another_org = None  # The foreigner is a member here.
    test_adds_a_member_from_a_hosted_org = None
    test_moves_a_team_once_its_members_are_removed = None

    def test_asks_before_removing_the_members_of_a_dropped_org(self):
        response = self.post(additional_orgs=[])
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "admin/management/team/unhost_confirmation.html")
        self.assertContains(response, "foreigner@example.com (south), team admin")
        self.assertNotContains(response, "member@example.com")
        self.assertEqual(list(self.team.additional_orgs.all()), [self.south])
        self.assertIn(self.foreigner.profile, self.team.member_profiles.all())

    def test_confirming_drops_the_org_and_its_members(self):
        pipeline = ServiceAccount.objects.create(name="pipeline", team=self.team)
        make_token(self.foreigner, "pipeline", service_account=pipeline)
        with self.assertLogs("aqueduct", "INFO") as logs:
            response = self.post(additional_orgs=[], _confirm_unhosting="1")
        self.assertEqual(response.status_code, 302)
        self.assertFalse(self.team.additional_orgs.exists())
        self.assertEqual(set(self.team.member_profiles.all()), {self.member.profile})
        team = self.team.pk
        self.assertEqual(
            logs.output,
            [
                f"INFO:aqueduct:Team {team} (NLP) no longer hosts the org of "
                "foreigner@example.com.",
                f"WARNING:aqueduct:foreigner@example.com left team {team} but owns its service "
                f"account {pipeline.pk} (pipeline); transfer it.",
            ],
        )

    def test_the_confirmed_form_carries_the_submitted_change(self):
        fields = dict(self.post(additional_orgs=[], description="smaller").context["fields"])
        self.assertEqual(fields["description"], "smaller")
        self.assertNotIn("additional_orgs", fields)
        self.assertNotIn("csrfmiddlewaretoken", fields)

    def test_saves_without_asking_when_no_member_is_affected(self):
        TeamMembership.objects.filter(team=self.team, user_profile=self.foreigner.profile).delete()
        response = self.post(additional_orgs=[])
        self.assertEqual(response.status_code, 302)
        self.assertFalse(self.team.additional_orgs.exists())

    def test_other_changes_save_without_asking(self):
        response = self.post(description="unchanged hosts")
        self.assertEqual(response.status_code, 302)
        self.assertIn(self.foreigner.profile, self.team.member_profiles.all())


class CrossOrgMembershipTest(TestCase):
    """A team may host other orgs: members come from any hosted org, not only its own."""

    def setUp(self):
        self.north = Org.objects.create(name="north")
        self.south = Org.objects.create(name="south")
        self.team = Team.objects.create(name="NLP", org=self.north)
        self.north_user = make_user("north", self.north)
        self.south_user = make_user("south", self.south)

    def test_a_user_from_a_hosted_org_can_be_added(self):
        self.team.additional_orgs.add(self.south)
        join(self.south_user, self.team)
        self.assertIn(self.south_user.profile, self.team.member_profiles.all())

    def test_a_user_from_a_non_hosted_org_is_refused_by_clean(self):
        membership = TeamMembership(user_profile=self.south_user.profile, team=self.team)
        with self.assertRaises(ValidationError):
            membership.full_clean()

    def test_the_own_org_is_always_hosted(self):
        join(self.north_user, self.team)
        self.assertIn(self.north_user.profile, self.team.member_profiles.all())

    def test_user_profile_clean_allows_a_hosted_team(self):
        self.team.additional_orgs.add(self.south)
        join(self.south_user, self.team)
        self.south_user.profile.clean()  # No ValidationError

    def test_user_profile_clean_refuses_a_non_hosted_team(self):
        join(self.south_user, self.team)
        with self.assertRaises(ValidationError):
            self.south_user.profile.clean()

    def test_member_teams_includes_a_hosted_team(self):
        self.team.additional_orgs.add(self.south)
        join(self.south_user, self.team)
        self.assertIn(self.team, self.south_user.profile.member_teams())

    def test_member_teams_excludes_a_non_hosted_team(self):
        join(self.south_user, self.team)
        self.assertNotIn(self.team, self.south_user.profile.member_teams())

    def test_member_teams_admin_includes_a_hosted_team_where_admin(self):
        self.team.additional_orgs.add(self.south)
        join(self.south_user, self.team, is_admin=True)
        self.assertIn(self.team, self.south_user.profile.member_teams(admin=True))

    def test_is_team_admin_true_for_a_hosted_team_admin(self):
        self.team.additional_orgs.add(self.south)
        join(self.south_user, self.team, is_admin=True)
        self.assertTrue(self.south_user.profile.is_team_admin(self.team))

    def test_managed_teams_includes_a_hosted_team_where_team_admin(self):
        self.team.additional_orgs.add(self.south)
        join(self.south_user, self.team, is_admin=True)
        self.assertIn(self.team, self.south_user.profile.managed_teams())

    def test_an_org_admin_manages_hosted_teams_where_team_admin(self):
        self.team.additional_orgs.add(self.south)
        org_admin = make_user("org-admin", self.south, UserGroup.ORG_ADMIN)
        join(org_admin, self.team, is_admin=True)
        self.assertIn(self.team, org_admin.profile.managed_teams())

    def test_a_member_of_a_hosted_team_sees_it(self):
        self.team.additional_orgs.add(self.south)
        join(self.south_user, self.team)
        self.assertIn(self.team, self.south_user.profile.visible_teams())


@override_settings(LITELLM_ROUTER_CONFIG_FILE_PATH=ROUTER_CONFIG)
class CrossOrgLimitTest(TestCase):
    """Limits resolve by the token's own hierarchy, never by the creator's org."""

    def setUp(self):
        self.north = Org.objects.create(name="north", requests_per_minute=100)
        self.south = Org.objects.create(name="south", requests_per_minute=7)
        self.team = Team.objects.create(name="NLP", org=self.north, requests_per_minute=5)
        self.team.additional_orgs.add(self.south)
        self.south_user = make_user("south", self.south)
        join(self.south_user, self.team, is_admin=True)
        self.sa = ServiceAccount.objects.create(name="pipeline", team=self.team)

    def test_a_service_account_token_uses_team_org_limits(self):
        token = make_token(self.south_user, "pipeline", service_account=self.sa)
        self.assertEqual(token.get_limits().requests_per_minute, 5)  # team, then north org

    def test_a_service_account_token_ignores_the_creators_org(self):
        self.team.requests_per_minute = None
        self.team.save(update_fields=["requests_per_minute"])
        token = make_token(self.south_user, "pipeline", service_account=self.sa)
        # Falls to the team's org (north=100), never the creator's org (south=7).
        self.assertEqual(token.get_limits().requests_per_minute, 100)

    def test_a_personal_token_uses_the_users_own_org_limits(self):
        token = make_token(self.south_user, "laptop")
        # Team limits never apply to a user's personal key: own org (south=7) wins.
        self.assertEqual(token.get_limits().requests_per_minute, 7)


class CrossOrgTeamDetailTest(TestCase):
    def setUp(self):
        self.north = Org.objects.create(name="north")
        self.south = Org.objects.create(name="south")
        self.team = Team.objects.create(name="NLP", org=self.north)
        self.team.additional_orgs.add(self.south)
        self.admin = make_user("admin", self.north, UserGroup.ORG_ADMIN)
        self.south_user = make_user("south", self.south)
        self.east_user = make_user("east", Org.objects.create(name="east"))

    def test_available_profiles_include_users_from_hosted_orgs(self):
        page = self.as_user(self.admin).get(reverse("team", args=[self.team.id]))
        ids = [profile.pk for profile in page.context["available_profiles"]]
        self.assertIn(self.south_user.profile.pk, ids)
        self.assertNotIn(self.east_user.profile.pk, ids)

    def test_adding_a_member_from_a_hosted_org(self):
        self.as_user(self.admin)
        self.client.post(
            reverse("team", args=[self.team.id]),
            {"user_profile_to_add_id": self.south_user.profile.id},
        )
        self.assertIn(self.south_user.profile, self.team.member_profiles.all())

    def test_adding_a_member_from_a_non_hosted_org_is_refused(self):
        self.as_user(self.admin)
        self.client.post(
            reverse("team", args=[self.team.id]),
            {"user_profile_to_add_id": self.east_user.profile.id},
        )
        self.assertNotIn(self.east_user.profile, self.team.member_profiles.all())

    def test_removing_a_member_whose_org_is_no_longer_hosted(self):
        join(self.south_user, self.team)
        self.team.additional_orgs.remove(self.south)
        self.as_user(self.admin)
        self.client.post(
            reverse("team", args=[self.team.id]),
            {"user_profile_to_remove_id": self.south_user.profile.id},
        )
        self.assertNotIn(self.south_user.profile, self.team.member_profiles.all())

    def as_user(self, user):
        self.client.force_login(user)
        return self.client
