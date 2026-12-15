from django.db import models

from management.models.mixins import LimitMixin, MCPServerExclusionMixin, ModelExclusionMixin
from management.models.org import Org


class Team(LimitMixin, ModelExclusionMixin, MCPServerExclusionMixin, models.Model):
    """Represents a Team within an Organization."""

    name = models.CharField(verbose_name="Team name", max_length=255)
    description = models.TextField(blank=True)

    org = models.ForeignKey(Org, on_delete=models.CASCADE, related_name="teams")

    additional_orgs = models.ManyToManyField(Org, blank=True, related_name="hosted_teams")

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
