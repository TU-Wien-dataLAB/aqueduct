import logging

from django.db import models

from management.models.mixins import LimitMixin
from management.models.org import Org

log = logging.getLogger("aqueduct")


class Team(LimitMixin, models.Model):
    """Represents a Team within an Organization."""

    name = models.CharField(verbose_name="Team name", max_length=255)
    description = models.TextField(blank=True)

    org = models.ForeignKey(Org, on_delete=models.CASCADE, related_name="teams")

    additional_orgs = models.ManyToManyField(
        Org,
        blank=True,
        related_name="hosted_teams",
        help_text="Other organizations this team takes members from. Save a newly added "
        "organization before adding its members.",
    )

    oauth_group_name = models.CharField(
        verbose_name="OAuth group name",
        max_length=255,
        blank=True,
        default="",
        db_index=True,
        help_text="The OAuth group that created this team (auto-managed, not user-editable)",
    )

    class Meta:
        unique_together = ("name", "org")

    def __str__(self) -> str:
        return f"{self.name} ({self.org.name})"

    @property
    def managed_by_oauth(self) -> bool:
        """Returns True if this team is managed by OAuth group synchronization."""
        return bool(self.oauth_group_name)

    def hosted_org_ids(self) -> list[int]:
        """The orgs whose users this team hosts: its own org plus ``additional_orgs``."""
        return [self.org_id, *self.additional_orgs.values_list("id", flat=True)]

    def hosts_org(self, org_id: int) -> bool:
        """Whether this team hosts users of ``org_id`` (its own org or an ``additional_org``)."""
        return self.org_id == org_id or self.additional_orgs.filter(id=org_id).exists()

    def end_unhosted_memberships(self) -> list[str]:
        """End the memberships of users whose org the team no longer hosts; returns their
        emails. An org taken off ``additional_orgs`` leaves such members behind."""
        dropped = self.teammembership_set.exclude(user_profile__org_id__in=self.hosted_org_ids())
        emails = sorted(dropped.values_list("user_profile__user__email", flat=True))
        for email in emails:
            log.info("Team %s (%s) no longer hosts the org of %s.", self.pk, self.name, email)
        owned = self.service_accounts.filter(
            token__user__profile__in=dropped.values("user_profile")
        ).select_related("token__user")
        for account in owned:
            log.warning(
                "%s left team %s but owns its service account %s (%s); transfer it.",
                account.token.user.email,
                self.pk,
                account.pk,
                account.name,
            )
        dropped.delete()
        return emails
