from functools import cache
from typing import ClassVar, Literal, cast

from django.conf import settings
from django.contrib.auth.models import AbstractBaseUser
from django.core.exceptions import ValidationError
from django.db import models
from django.db.models import Q

from management.models.org import Org
from management.models.team import Team
from management.models.token import Token


class ResourceKind(models.TextChoices):
    MODEL = "model", "Model"
    MCP_SERVER = "mcp_server", "MCP server"


class AccessEffect(models.TextChoices):
    ALLOW = "allow", "Allow"
    DENY = "deny", "Deny"


class Resource(models.Model):
    """A model or MCP server defined in the connection files, with its access policy.

    The connection files define how to reach the resource and give it a stable ID;
    this record holds the admin's approval and the allow/deny rules for it.
    """

    kind = models.CharField(max_length=20, choices=ResourceKind.choices, editable=False)
    config_id = models.CharField(
        verbose_name="ID",
        max_length=255,
        editable=False,
        help_text="Stable ID from the connection file (model_info.id or the MCP server's id).",
    )
    name = models.CharField(
        max_length=255, editable=False, help_text="Name in the connection file at the last sync."
    )
    approved = models.BooleanField(
        default=False, help_text="Only approved resources can be used by anyone."
    )
    in_config = models.BooleanField(
        verbose_name="Configured",
        default=True,
        editable=False,
        help_text="Whether the connection files contained this resource at the last startup "
        "sync. Missing resources are unavailable but keep their approval and rules.",
    )
    default_effect = models.CharField(
        verbose_name="Everyone (*)",
        max_length=5,
        choices=AccessEffect.choices,
        default=AccessEffect.ALLOW,
        help_text="Applies when no org, team, user or token rule matches.",
    )

    class Meta:
        ordering = ("kind", "name")
        constraints: ClassVar[list[models.BaseConstraint]] = [
            models.UniqueConstraint(fields=["kind", "config_id"], name="unique_resource_config_id")
        ]

    def __str__(self) -> str:
        return self.name


class ModelResource(Resource):
    """Models in the admin; the admin lists only records of this kind."""

    class Meta:
        proxy = True
        verbose_name = "model"


class MCPServerResource(Resource):
    """MCP servers in the admin; the admin lists only records of this kind."""

    class Meta:
        proxy = True
        verbose_name = "MCP server"


SubjectField = Literal["org", "team", "user", "token"]
SUBJECT_FIELDS: tuple[SubjectField, ...] = ("org", "team", "user", "token")
# What an access rule can name, one per subject field.
RuleSubject = Org | Team | AbstractBaseUser | Token
# Relations each rule subject's label shows, for select_related/prefetch_related.
SUBJECT_LABEL_RELATIONS = ("org", "team__org", "user", "token__user", "token__service_account")


def _only_subject(field: str) -> Q:
    """Rules that name the given subject field and no other."""
    return Q(**{f"{f}__isnull": f != field for f in SUBJECT_FIELDS})


class AccessRule(models.Model):
    """Allows or denies one org, team, user or token access to a resource."""

    resource = models.ForeignKey(Resource, on_delete=models.CASCADE, related_name="rules")
    effect = models.CharField(max_length=5, choices=AccessEffect.choices)
    org = models.ForeignKey(
        Org, on_delete=models.CASCADE, null=True, blank=True, related_name="access_rules"
    )
    team = models.ForeignKey(
        Team, on_delete=models.CASCADE, null=True, blank=True, related_name="access_rules"
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="access_rules",
    )
    token = models.ForeignKey(
        Token, on_delete=models.CASCADE, null=True, blank=True, related_name="access_rules"
    )

    class Meta:
        constraints: ClassVar[list[models.BaseConstraint]] = [
            models.CheckConstraint(
                condition=_only_subject("org")
                | _only_subject("team")
                | _only_subject("user")
                | _only_subject("token"),
                name="access_rule_exactly_one_subject",
            ),
            *(
                models.UniqueConstraint(
                    fields=["resource", field],
                    condition=Q(**{f"{field}__isnull": False}),
                    name=f"unique_access_rule_per_{field}",
                    violation_error_message=f"This {field} already has a rule for this resource.",
                )
                for field in SUBJECT_FIELDS
            ),
        ]

    def __str__(self) -> str:
        return f"{self.subject_label}: {self.effect}"

    @property
    def subject_field(self) -> SubjectField | None:
        return next((f for f in SUBJECT_FIELDS if getattr(self, f"{f}_id") is not None), None)

    @property
    def subject_label(self) -> str:
        field = self.subject_field
        if field is None:
            return "(no subject)"
        subject = getattr(self, field)
        if field == "user":
            return f"user {subject.email or subject.username}"
        if field == "token":
            return f"token {subject} of {subject.user.email or subject.user.username}"
        return f"{field} {subject}"

    def clean(self) -> None:
        super().clean()
        chosen = [f for f in SUBJECT_FIELDS if getattr(self, f"{f}_id") is not None]
        if len(chosen) != 1:
            raise ValidationError("Choose exactly one org, team, user or token for each rule.")


@cache
def _subject_fields() -> dict[type[models.Model], SubjectField]:
    return {
        cast("type[models.Model]", AccessRule._meta.get_field(field).related_model): field
        for field in SUBJECT_FIELDS
    }


def subject_field_of(subject: RuleSubject) -> SubjectField:
    """The AccessRule foreign key that names this subject, found by the key's target model.
    Reads the model from ``_meta``, which also sees through ``request.user``'s lazy wrapper."""
    return _subject_fields()[cast("type[models.Model]", subject._meta.concrete_model)]
