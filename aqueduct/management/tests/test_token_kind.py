"""A key's kind is set from what the key belongs to, and the database keeps the two in step."""

from django.core.management import call_command
from django.db import IntegrityError, transaction

from management.models import ServiceAccount, Token
from management.tests.helpers import RoleWorld, make_token


class TokenKindTest(RoleWorld):
    def test_a_personal_key_is_a_user_key(self):
        self.assertEqual(make_token(self.member, "laptop").kind, Token.Kind.USER)

    def test_a_service_account_key_is_a_workspace_key(self):
        account = ServiceAccount.objects.create(name="robot", team=self.team)
        key = make_token(self.member, "robot", service_account=account)
        key.refresh_from_db()
        self.assertEqual(key.kind, Token.Kind.WORKSPACE)

    def test_the_kind_given_for_a_service_account_key_is_overruled(self):
        account = ServiceAccount.objects.create(name="robot", team=self.team)
        key = make_token(self.member, "robot", service_account=account, kind=Token.Kind.USER)
        self.assertEqual(key.kind, Token.Kind.WORKSPACE)

    def test_a_key_without_a_service_account_is_no_workspace_key(self):
        key = make_token(self.member, "laptop", kind=Token.Kind.WORKSPACE)
        self.assertEqual(key.kind, Token.Kind.USER)

    def test_a_service_key_stays_a_service_key(self):
        key = make_token(self.member, "service", kind=Token.Kind.SERVICE)
        key.name = "renamed"
        key.save()
        key.refresh_from_db()
        self.assertEqual(key.kind, Token.Kind.SERVICE)

    def test_saving_only_the_service_account_saves_the_kind_too(self):
        key = make_token(self.member, "laptop")
        key.service_account = ServiceAccount.objects.create(name="robot", team=self.team)
        key.save(update_fields=["service_account"])
        key.refresh_from_db()
        self.assertEqual(key.kind, Token.Kind.WORKSPACE)

    def test_the_database_refuses_a_kind_that_does_not_fit_the_service_account(self):
        account = ServiceAccount.objects.create(name="robot", team=self.team)
        workspace_key = make_token(self.member, "robot", service_account=account)
        user_key = make_token(self.member, "laptop")
        for key, kind in ((workspace_key, Token.Kind.USER), (user_key, Token.Kind.WORKSPACE)):
            with self.subTest(kind=kind), self.assertRaises(IntegrityError), transaction.atomic():
                Token.objects.filter(pk=key.pk).update(kind=kind)

    def test_the_fixtures_load(self):
        Token.objects.all().delete()
        for fixture in ("gateway/fixtures/gateway_data.json", "locustfiles/locust_fixture.json"):
            with self.subTest(fixture=fixture), transaction.atomic():
                call_command("loaddata", fixture, verbosity=0)
                kinds = dict(Token.objects.values_list("service_account_id", "kind"))
                self.assertEqual(kinds, {None: "user", 1: "workspace"})
                transaction.set_rollback(True)
