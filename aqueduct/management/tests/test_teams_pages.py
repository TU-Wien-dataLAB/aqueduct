from datetime import timedelta

from django.urls import reverse
from django.utils import timezone

from management.models import Request, Team
from management.tests.helpers import RoleWorld, make_user
from management.views.base import ORG_SESSION_KEY


class TeamsListTest(RoleWorld):
    def test_org_admins_get_every_team_and_the_delete_dialog(self):
        page = self.as_user(self.org_admin).get(reverse("org"))
        for team in (self.team, self.side_team):
            self.assertContains(page, reverse("team", args=[team.id]))
        self.assertNotContains(page, reverse("team", args=[self.foreign_team.id]))
        self.assertContains(page, 'data-confirm="Delete NLP Lab?"')
        self.assertContains(page, reverse("team_create"))

    def test_members_get_their_teams_without_actions(self):
        page = self.as_user(self.member).get(reverse("org"))
        self.assertContains(page, reverse("team", args=[self.team.id]))
        self.assertNotContains(page, reverse("team", args=[self.side_team.id]))
        self.assertNotContains(page, "data-confirm=")
        self.assertNotContains(page, reverse("team_create"))

    def test_the_dialog_posts_to_the_delete_view(self):
        self.as_user(self.org_admin)
        response = self.client.post(reverse("team_delete", args=[self.side_team.id]))
        self.assertRedirects(response, reverse("org"))
        self.assertFalse(Team.objects.filter(pk=self.side_team.pk).exists())

    def test_teams_show_their_service_accounts_requests_of_the_last_week(self):
        Request.objects.create(token=self.pipeline_key, input_tokens=100, output_tokens=20)
        Request.objects.create(token=self.pipeline_key, output_tokens=7)
        Request.objects.create(
            token=self.pipeline_key, timestamp=timezone.now() - timedelta(days=8), input_tokens=1
        )
        Request.objects.create(token=self.member_key, input_tokens=1000)
        page = self.as_user(self.org_admin).get(reverse("org"))
        weeks = {team.name: team.week for team in page.context["teams"]}
        self.assertEqual(
            weeks["NLP Lab"],
            {"token__service_account__team": self.team.id, "requests": 2, "tokens": 127},
        )
        self.assertIsNone(weeks["Robotics"])
        self.assertContains(page, "Requests, 7 days")
        self.assertContains(page, ">127</td>")


class TeamPageTest(RoleWorld):
    def page(self, user):
        return self.as_user(user).get(reverse("team", args=[self.team.id]))

    def test_a_member_sees_service_accounts_and_members_only(self):
        page = self.page(self.member)
        self.assertContains(page, reverse("token_detail", args=[self.pipeline_key.id]))
        self.assertContains(page, "member@example.com")
        self.assertNotContains(page, reverse("service_account_edit", args=[self.pipeline.id]))
        self.assertNotContains(page, "user_profile_to_add_id")
        self.assertNotContains(page, "Make team admin")

    def test_a_team_admin_manages_service_accounts_and_members(self):
        page = self.page(self.team_admin)
        self.assertContains(page, reverse("service_account_edit", args=[self.pipeline.id]))
        self.assertContains(page, reverse("service_account_transfer", args=[self.pipeline.id]))
        self.assertContains(page, 'name="user_profile_to_add_id"')
        self.assertContains(
            page, f'<option value="{self.solo.profile.id}">solo@example.com</option>'
        )
        self.assertNotContains(page, "Make team admin")

    def test_an_org_admin_appoints_team_admins(self):
        self.assertContains(self.page(self.org_admin), "Make team admin")

    def test_adding_a_member_from_the_list(self):
        self.as_user(self.team_admin)
        self.client.post(
            reverse("team", args=[self.team.id]), {"user_profile_to_add_id": self.solo.profile.id}
        )
        self.assertTrue(self.team.member_profiles.filter(pk=self.solo.profile.pk).exists())

    def test_reads_the_people_without_a_query_per_person(self):
        client = self.as_user(self.org_admin)
        client.get(reverse("team", args=[self.team.id]))
        for name in ("", "newcomer", "latecomer"):
            if name:  # Each one more person to add to the team.
                make_user(name, self.org)
            with self.subTest(newcomer=name), self.assertNumQueries(22):
                page = self.page(self.org_admin)
        self.assertContains(page, "latecomer@example.com")
        self.assertContains(page, "member@example.com")
        # Without an order the rows would come in whatever order the query plan reads them.
        members = [badge["profile"].pk for badge in page.context["member_badges"]]
        candidates = [profile.pk for profile in page.context["available_profiles"]]
        self.assertEqual((members, candidates), (sorted(members), sorted(candidates)))

    def test_limits_show_the_team_and_the_org_default(self):
        self.org.requests_per_minute = 1000
        self.org.input_tokens_per_minute = 2000
        self.org.save()
        self.team.requests_per_minute = 5
        self.team.save()
        rows = self.page(self.member).context["limit_rows"]
        minute, hour, _day, concurrent = (row["cells"] for row in rows)
        self.assertEqual((minute[0]["limit"], minute[0]["source"]), (5, []))
        self.assertEqual((hour[0]["limit"], hour[0]["source"]), (300, []))
        self.assertEqual(minute[1]["limit"], 2000)
        self.assertEqual([s["kind"] for s in minute[1]["source"]], ["org"])
        self.assertEqual([s["kind"] for s in concurrent[0]["source"]], ["default"])
        page = self.page(self.member)
        self.assertContains(page, "2,000")
        self.assertContains(page, '<span class="muted block text-xs">organization</span>')
        self.assertNotContains(page, "1,000")  # The team's own 5 a minute wins.

    def test_a_platform_admin_switched_to_another_org_opens_an_own_org_team(self):
        self.as_user(self.admin)
        session = self.client.session
        session[ORG_SESSION_KEY] = self.other_org.pk
        session.save()
        page = self.client.get(reverse("team", args=[self.team.id]))
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.context["team"], self.team)

    def test_a_platform_admin_opens_a_team_of_another_org(self):
        page = self.as_user(self.admin).get(reverse("team", args=[self.foreign_team.id]))
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.context["team"], self.foreign_team)

    def test_an_org_admin_cannot_open_a_team_of_another_org(self):
        page = self.as_user(self.org_admin).get(reverse("team", args=[self.foreign_team.id]))
        self.assertRedirects(page, reverse("org"))

    def test_a_member_cannot_open_a_team_they_are_not_in(self):
        page = self.as_user(self.member).get(reverse("team", args=[self.side_team.id]))
        self.assertRedirects(page, reverse("org"))


class TeamFormsTest(RoleWorld):
    def test_forms_render_in_the_form_page(self):
        self.as_user(self.team_admin)
        for url in (
            reverse("team_edit", args=[self.team.id]),
            reverse("service_account_create", args=[self.team.id]),
            reverse("service_account_edit", args=[self.pipeline.id]),
            reverse("service_account_transfer", args=[self.pipeline.id]),
        ):
            with self.subTest(url=url):
                page = self.client.get(url)
                self.assertContains(page, '<form method="post" class="card max-w-2xl bg-base-200">')
        page = self.client.get(reverse("service_account_create", args=[self.team.id]))
        self.assertContains(page, 'class="input w-full"')
        self.assertContains(page, "data-min-expiration=")
