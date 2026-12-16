import hashlib
import secrets
import typing
from datetime import datetime, timedelta
from typing import Any, ClassVar, Optional

from django.conf import settings
from django.db import models
from django.utils import timezone

from management.models.mixins import LimitMixin, LimitSet
from management.models.service_account import ServiceAccount
from management.models.user_profile import UserProfile

if typing.TYPE_CHECKING:
    from management.models import Org, Team
    from management.models.resource import RuleSubject, SubjectField


class Token(LimitMixin, models.Model):
    """
    Represents an authentication token (e.g., API Key), associated with a User
    and optionally a Service Account.
    """

    class Kind(models.TextChoices):
        """What a key belongs to: a user, a workspace (today: a team's service account) or a
        service. Nothing creates service keys yet."""

        USER = "user", "User"
        WORKSPACE = "workspace", "Workspace"
        SERVICE = "service", "Service"

    name = models.CharField(verbose_name="Token name", max_length=255, null=False)
    kind = models.CharField(
        max_length=16,
        choices=Kind.choices,
        default=Kind.USER,
        editable=False,
        help_text="Set on save: workspace for a service account's key.",
    )
    # Link to the standard Django User model
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="custom_auth_tokens",  # Changed related_name to avoid potential clashes
    )
    # This structure implies the Token is *created by* a User, potentially *for* a Service Account.
    service_account = models.OneToOneField(
        ServiceAccount, on_delete=models.CASCADE, related_name="token", null=True, blank=True
    )
    # Store hash and preview, not the original key
    key_hash = models.CharField(
        max_length=64,  # SHA-256 hash length
        unique=True,
        editable=False,
        help_text="SHA-256 hash of the token key.",
    )
    key_preview = models.CharField(
        max_length=12,  # e.g., "T0K3..."
        editable=False,
        help_text="First few characters of the original token key for display.",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField(null=True, blank=True)  # Optional expiry

    class Meta:
        constraints: ClassVar[list[models.BaseConstraint]] = [
            models.CheckConstraint(
                condition=models.Q(kind="workspace", service_account__isnull=False)
                | (~models.Q(kind="workspace") & models.Q(service_account__isnull=True)),
                name="token_kind_matches_service_account",
            )
        ]

    def __str__(self) -> str:
        if self.service_account:
            return f"'{self.name}' ({self.service_account.name})"
        return f"'{self.name}'"

    def save(self, *args: Any, **kwargs: Any) -> None:
        """
        Ensures key_hash and key_preview are set before the first save, and sets the kind.
        """
        if not self.pk and (not self.key_hash or not self.key_preview):
            # This check ensures _set_new_key() was called before the first save.
            raise ValueError(
                "Token cannot be saved without key_hash and key_preview. "
                "Call _set_new_key() before saving."
            )
        if self.service_account_id is not None:
            self.kind = self.Kind.WORKSPACE
        elif self.kind == self.Kind.WORKSPACE:
            self.kind = self.Kind.USER
        update_fields = kwargs.get("update_fields")
        if update_fields is not None and "service_account" in update_fields:
            kwargs["update_fields"] = update_fields = {*update_fields, "kind"}
        if update_fields is None or "expires_at" in update_fields:
            deadline = self.max_expiration()
            if deadline is not None and (self.expires_at is None or self.expires_at > deadline):
                self.expires_at = deadline
        super().save(*args, **kwargs)

    @classmethod
    def max_expiration(cls) -> datetime | None:
        """Return the latest allowed expiration, or ``None`` when unlimited."""
        days = settings.MAX_ACCESS_KEY_EXPIRATION_DAYS
        if days == -1:
            return None
        return timezone.now() + timedelta(days=days)

    @property
    def is_expired(self) -> bool:
        return self.expires_at is not None and self.expires_at <= timezone.now()

    # The clean method checking for self.user is implicitly handled by the ForeignKey
    # unless null=True is added to the user field, which doesn't seem intended here.

    @staticmethod
    def _generate_secret_key(prefix: str = "sk-") -> str:
        """Generates a unique secret token key."""
        return prefix + secrets.token_urlsafe(nbytes=32)

    @staticmethod
    def _hash_key(key: str) -> str:
        """Hashes the key using SHA-256."""
        return hashlib.sha256(key.encode()).hexdigest()

    @staticmethod
    def _generate_preview(key: str, start: int = 3, end: int = 4) -> str:
        """Generates a preview string for the token key."""
        if not key:
            return ""
        return f"{key[:start]}...{key[-end:]}"

    def _set_new_key(self) -> str:
        """
        Generates a new secret key, sets the instance's hash and preview fields.
        Returns the generated secret key. Does NOT save the instance.
        """
        secret_key = self._generate_secret_key()
        self.key_hash = self._hash_key(secret_key)
        self.key_preview = self._generate_preview(secret_key)
        return secret_key

    def regenerate_key(self) -> str:
        """
        Generates a new secret key, updates the hash and preview, saves the instance,
        and returns the *new secret key*.
        """
        new_secret_key = self._set_new_key()  # Use the helper method
        self.save(update_fields=["key_hash", "key_preview"])  # Save the changes
        return new_secret_key  # Return the original new key

    def clean(self) -> None:
        """
        Model-level validation. The user-specific token limit is checked in the form.
        """
        super().clean()

    def rule_subjects(self) -> list[tuple["SubjectField", "RuleSubject"]]:
        """The rule subjects that apply to the token with the AccessRule field naming each,
        most specific first:
        token -> team -> org for a service account, else token -> user -> org."""
        if self.service_account is not None:
            team = self.service_account.team
            return [("token", self), ("team", team), ("org", team.org)]
        return [("token", self), *UserProfile.rule_subjects_of(self.user)]

    def _get_obj_hierarchy(self) -> "tuple[UserProfile | Team, Org]":
        token_instance = Token.objects.select_related(
            "user__profile__org", "service_account__team__org"
        ).get(pk=self.pk)

        if token_instance.service_account:
            team = token_instance.service_account.team
            org = team.org
            return team, org
        profile = token_instance.user.profile
        org = profile.org
        return profile, org

    def get_limits(self) -> "LimitSet":
        """
        Determines the effective limits (rate and concurrency) for this token.

        Assumes database integrity for related objects.

        Hierarchy Rules:
        Limits set on the token itself override any limits from its related objects.
        If no limits are set, the following fallbacks are considered:
        - Service Account Token: Uses Team limits, falls back to Org limits.
        - User Token: Uses UserProfile limits, falls back to Org limits.
        """
        hierarchy = self._get_obj_hierarchy()
        return LimitSet.from_objects(self, hierarchy)

    @classmethod
    def find_by_key(cls, key_value: str) -> Optional["Token"]:
        """
        Finds a token by its original (unhashed) key value.
        Returns the Token instance or None if not found.
        """
        if not key_value:
            return None
        try:
            hashed_key = cls._hash_key(key_value)
            # Use select_related for efficiency if you often need related objects after lookup
            return cls.objects.select_related(
                "user__profile__org", "service_account__team__org"
            ).get(key_hash=hashed_key)
        except cls.DoesNotExist:
            return None
