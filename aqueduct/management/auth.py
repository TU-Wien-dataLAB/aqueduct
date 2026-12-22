import logging
from typing import Any

from django.conf import settings
from django.contrib.auth import get_user_model
from django.db import transaction
from mozilla_django_oidc.auth import OIDCAuthenticationBackend

from management.models import (
    AccessEffect,
    AccessRule,
    AccessRuleSource,
    Org,
    Resource,
    ResourceKind,
    Team,
    TeamMembership,
    UserGroup,
    UserProfile,
)
from management.snippets import get_config_snippet

User = get_user_model()

log = logging.getLogger("aqueduct")

_ACCESS_RULE_EFFECT_KEYS = (("allow", AccessEffect.ALLOW), ("deny", AccessEffect.DENY))
_ACCESS_RULE_KIND_KEYS = (("models", ResourceKind.MODEL), ("mcp", ResourceKind.MCP_SERVER))
_VALID_ACCESS_RULE_EFFECTS = frozenset(key for key, _ in _ACCESS_RULE_EFFECT_KEYS)
_VALID_ACCESS_RULE_KINDS = frozenset(key for key, _ in _ACCESS_RULE_KIND_KEYS)


class OIDCBackend(OIDCAuthenticationBackend):
    def _org(self, claims: dict[str, Any]) -> Org | None:
        if not (org_name := get_config_snippet().org_name(claims)):
            return None
        org, _ = Org.objects.get_or_create(name=org_name)
        return org

    def _get_team_names(self, claims: dict[str, Any]) -> list[str]:
        """
        Extract the raw team (group) names from OAuth claims.

        Returns:
            List of team names, or empty list if none/extraction fails.
        """
        if not getattr(settings, "ENABLE_OAUTH_GROUP_MANAGEMENT", False):
            return []

        try:
            team_names = get_config_snippet().team_names(claims)
        except Exception as e:
            log.exception("Error calling config snippet team_names(): %s", e)
            return []

        if not isinstance(team_names, list):
            log.error(
                "Config snippet team_names() must return a list of strings; got %r",
                type(team_names).__name__,
            )
            return []

        return team_names

    def _get_teams(self, team_names: list[str]) -> list[tuple[str, str]]:
        """
        Map raw team names to (display_team_name, team_name) tuples.

        Returns:
            List of (display_team_name, team_name) tuples, or empty list if none.
        """
        try:
            result = get_config_snippet().display_team_names(team_names)
        except Exception as e:
            log.exception("Error calling config snippet display_team_names(): %s", e)
            return []

        if not isinstance(result, list):
            log.error(
                "Config snippet display_team_names() must return a list of tuples; got %r",
                type(result).__name__,
            )
            return []

        team_mappings = []
        for item in result:
            if not isinstance(item, tuple) or len(item) != 2:  # noqa: PLR2004
                continue
            display_team_name, team_name = item
            if not (display_team_name and isinstance(display_team_name, str) and team_name):
                continue
            team_mappings.append((display_team_name.strip(), team_name.strip()))

        return team_mappings

    def _update_user_role(
        self, user: User, profile: UserProfile, team_names: list[str], claims: dict[str, Any]
    ) -> None:
        snippet = get_config_snippet()

        try:
            group = snippet.user_group(claims)
        except Exception as e:
            log.exception("Error calling config snippet user_group(): %s", e)
            group = UserGroup.USER

        if group not in UserGroup.values:
            log.error(
                "Config snippet user_group() returned invalid group %r; falling back to 'user'",
                group,
            )
            group = UserGroup.USER

        admin_group = getattr(settings, "ADMIN_GROUP", "")
        if admin_group and admin_group in team_names:
            group = UserGroup.ADMIN

        admin_superuser_emails = getattr(settings, "ADMIN_SUPERUSER_EMAILS", [])
        is_superuser_email = user.email and user.email.lower() in admin_superuser_emails

        profile.group = group
        profile.save()

        is_superuser = (group == UserGroup.ADMIN) or is_superuser_email
        user.is_staff = is_superuser
        user.is_superuser = is_superuser
        user.save()

    @staticmethod
    def _update_team_membership(
        profile: UserProfile,
        teams_to_update: list[tuple[Team, str, str]],
        teams_by_name: dict[str, Team],
    ):
        """Rename OAuth teams to match current group names and ensure membership."""
        org = profile.org
        added = []

        for team, team_name, original_group_name in teams_to_update:
            if team.name != team_name:
                existing = teams_by_name.get(team_name)
                collision = existing is not None and existing.pk != team.pk

                if collision:
                    log.warning(
                        "Cannot rename team '%s' -> '%s': name collision (org: %s, "
                        "oauth_group: '%s'). Reusing existing team as-is.",
                        team.name,
                        team_name,
                        org.name,
                        original_group_name,
                    )
                else:
                    log.info(
                        "Renaming team '%s' -> '%s' (org: %s, oauth_group: '%s')",
                        team.name,
                        team_name,
                        org.name,
                        original_group_name,
                    )

                    old_name = team.name
                    team.name = team_name
                    team.save(update_fields=["name"])

                    teams_by_name.pop(old_name, None)
                    teams_by_name[team_name] = team

            added.append(team)

        TeamMembership.objects.bulk_create(
            [TeamMembership(user_profile=profile, team=team) for team in added],
            ignore_conflicts=True,
        )

        for team in added:
            log.info("Added user '%s' to team '%s' (%s)", profile.user.email, team.name, org.name)

    @staticmethod
    def _add_team_membership(profile: UserProfile, teams_to_add: list[tuple[str, str]]):
        """Create OAuth teams (or reuse an existing team by name) and ensure membership."""
        org = profile.org
        added = []

        for team_name, original_group_name in teams_to_add:
            team, created = Team.objects.get_or_create(
                name=team_name, org=org, defaults={"oauth_group_name": original_group_name}
            )
            if created:
                log.info("Created team '%s' for org '%s'", team_name, org.name)
            else:
                log.info("Reused existing team '%s' for org '%s'", team_name, org.name)
            added.append((team_name, team))

        TeamMembership.objects.bulk_create(
            [TeamMembership(user_profile=profile, team=team) for _, team in added],
            ignore_conflicts=True,
        )

        for team_name, _ in added:
            log.info("Added user '%s' to team '%s' (%s)", profile.user.email, team_name, org.name)

    @staticmethod
    def _remove_team_membership(profile: UserProfile, team_names: set[str]):
        """Remove the user from teams no longer present in their OAuth groups."""
        enable_removal = getattr(settings, "ENABLE_OAUTH_GROUP_REMOVAL", True)
        org = profile.org

        teams = Team.objects.filter(name__in=team_names, org=org)
        for team in teams:
            is_oauth_managed = bool(team.oauth_group_name)

            if is_oauth_managed or enable_removal:
                TeamMembership.objects.filter(user_profile=profile, team=team).delete()
                log.info(
                    "Removed user '%s' from team '%s' (%s)", profile.user.email, team.name, org.name
                )
            else:
                log.info(
                    "Skipping removal from non-OAuth team '%s' for user '%s'",
                    team.name,
                    profile.user.email,
                )

    def _sync_team_membership(self, user: User, profile: UserProfile, team_names: list[str]):
        """
        Synchronize team membership based on OAuth claims.

        - Creates teams if ENABLE_OAUTH_GROUP_CREATION=True and team doesn't exist
        - Adds user to teams via TeamMembership
        - Removes user from teams no longer in their groups
        - Uses transactions for atomicity
        - Logs all changes
        - Respects org boundaries (teams must belong to user's org)
        """
        if not getattr(settings, "ENABLE_OAUTH_GROUP_MANAGEMENT", False):
            log.info(
                "Skipping synchronization of teams %s (ENABLE_OAUTH_GROUP_MANAGEMENT=False)",
                sorted(team_names),
            )
            return

        if not team_names:
            return

        team_mappings = self._get_teams(team_names=team_names)
        enable_creation = getattr(settings, "ENABLE_OAUTH_GROUP_CREATION", True)

        with transaction.atomic():
            existing_memberships = set(
                TeamMembership.objects.filter(user_profile=profile)
                .exclude(team__oauth_group_name__in=["", None])
                .values_list("team__name", flat=True)
            )

            target_team_names = {team_name for team_name, _ in team_mappings}

            org_teams = list(Team.objects.filter(org=profile.org))
            teams_by_oauth = {
                org_team.oauth_group_name: org_team
                for org_team in org_teams
                if org_team.oauth_group_name
            }
            teams_by_name = {org_team.name: org_team for org_team in org_teams}

            to_update, to_add = [], []
            for team_name, original_group_name in team_mappings:
                if team_name in existing_memberships:
                    continue
                team = teams_by_oauth.get(original_group_name)
                if team is not None:
                    to_update.append((team, team_name, original_group_name))
                elif enable_creation or team_name in teams_by_name:
                    to_add.append((team_name, original_group_name))
                else:
                    log.info("Skipping team '%s' (ENABLE_OAUTH_GROUP_CREATION=False)", team_name)

            self._update_team_membership(
                profile=profile, teams_to_update=to_update, teams_by_name=teams_by_name
            )
            self._add_team_membership(profile=profile, teams_to_add=to_add)

            teams_to_remove = existing_memberships - target_team_names
            self._remove_team_membership(profile=profile, team_names=teams_to_remove)

    @staticmethod
    def _parse_access_rules(
        raw_rules: Any, user_label: str
    ) -> dict[tuple[ResourceKind, str], AccessEffect] | None:
        """Validate and normalize access_rules() output into ``{(kind, config_id): effect}``.

        Returns ``None`` if the payload is malformed so the caller preserves existing IdP rules.
        """
        if not isinstance(raw_rules, dict):
            log.error(
                "Config snippet access_rules() must return a dict or None; got %r",
                type(raw_rules).__name__,
            )
            return None

        for extra_key in sorted(set(raw_rules) - _VALID_ACCESS_RULE_EFFECTS):
            log.warning(
                "Config snippet access_rules() returned unknown top-level key %r for user '%s'; "
                "ignoring.",
                extra_key,
                user_label,
            )

        desired: dict[tuple[ResourceKind, str], AccessEffect] = {}
        for effect_key, effect in _ACCESS_RULE_EFFECT_KEYS:
            section = raw_rules.get(effect_key)
            if section is None:
                continue
            if not isinstance(section, dict):
                log.error(
                    "Config snippet access_rules()[%r] must be a dict; got %r",
                    effect_key,
                    type(section).__name__,
                )
                return None

            for extra_kind in sorted(set(section) - _VALID_ACCESS_RULE_KINDS):
                log.warning(
                    "Config snippet access_rules()[%r] returned unknown key %r for user '%s'; "
                    "ignoring.",
                    effect_key,
                    extra_kind,
                    user_label,
                )

            for kind_key, kind in _ACCESS_RULE_KIND_KEYS:
                ids = section.get(kind_key)
                if ids is None:
                    continue
                if not isinstance(ids, (list, tuple, set)):
                    log.error(
                        "Config snippet access_rules()[%r][%r] must be a sequence of strings; "
                        "got %r",
                        effect_key,
                        kind_key,
                        type(ids).__name__,
                    )
                    return None

                for config_id in ids:
                    if not isinstance(config_id, str):
                        log.error(
                            "Config snippet access_rules()[%r][%r] entries must be strings; got %r",
                            effect_key,
                            kind_key,
                            type(config_id).__name__,
                        )
                        return None
                    key = (kind, config_id)
                    if effect == AccessEffect.DENY and desired.get(key) == AccessEffect.ALLOW:
                        log.warning(
                            "Config snippet access_rules() returned %s '%s' in both allow and "
                            "deny for user '%s'; applying deny.",
                            kind.label.lower(),
                            config_id,
                            user_label,
                        )
                    desired[key] = effect

        return desired

    def _sync_access_rules(self, user: User, claims: dict[str, Any]) -> None:
        """Reconcile IdP-managed user access rules from the active config snippet."""
        try:
            raw_rules = get_config_snippet().access_rules(claims)
        except Exception as e:
            log.exception("Error calling config snippet access_rules(): %s", e)
            return

        if raw_rules is None:
            return

        user_label = user.email or user.username
        desired_by_key = self._parse_access_rules(raw_rules, user_label)
        if desired_by_key is None:
            return

        desired_by_resource_id: dict[int, tuple[Resource, AccessEffect]] = {}
        if desired_by_key:
            config_ids = {config_id for _, config_id in desired_by_key}
            resources_by_key = {
                (ResourceKind(resource.kind), resource.config_id): resource
                for resource in Resource.objects.filter(config_id__in=config_ids)
            }
            for (kind, config_id), effect in desired_by_key.items():
                resource = resources_by_key.get((kind, config_id))
                if resource is None:
                    log.warning(
                        "Config snippet access_rules() referenced unknown %s '%s' for user '%s'; "
                        "skipping.",
                        kind.label.lower(),
                        config_id,
                        user_label,
                    )
                    continue
                desired_by_resource_id[resource.pk] = (resource, effect)

        with transaction.atomic():
            existing_rules = {
                rule.resource_id: rule
                for rule in AccessRule.objects.filter(user=user).select_related("resource")
            }

            to_create: list[AccessRule] = []
            to_update: list[AccessRule] = []
            for resource_id, (resource, effect) in desired_by_resource_id.items():
                existing = existing_rules.get(resource_id)
                if existing is None:
                    to_create.append(
                        AccessRule(
                            resource=resource, user=user, effect=effect, source=AccessRuleSource.IDP
                        )
                    )
                elif existing.source == AccessRuleSource.ADMIN:
                    log.info(
                        "Skipping IdP %s rule for %s '%s' on user '%s': admin rule takes "
                        "precedence.",
                        effect,
                        resource.get_kind_display().lower(),
                        resource.config_id,
                        user_label,
                    )
                elif existing.effect != effect:
                    existing.effect = effect
                    to_update.append(existing)

            stale_idp_ids = [
                rule.pk
                for resource_id, rule in existing_rules.items()
                if rule.source == AccessRuleSource.IDP and resource_id not in desired_by_resource_id
            ]

            if stale_idp_ids:
                AccessRule.objects.filter(pk__in=stale_idp_ids).delete()
            if to_update:
                AccessRule.objects.bulk_update(to_update, ["effect"])
            if to_create:
                AccessRule.objects.bulk_create(to_create)

        if to_create or to_update or stale_idp_ids:
            log.info(
                "Synced IdP access rules for user '%s' (created=%d, updated=%d, removed=%d)",
                user_label,
                len(to_create),
                len(to_update),
                len(stale_idp_ids),
            )

    def create_user(self, claims: dict[str, Any]) -> User | None:
        org = self._org(claims)
        if not org:
            return None  # Authentication fails if no org can be determined

        user = super().create_user(claims)
        profile = UserProfile.objects.create(user=user, org=org)

        team_names = self._get_team_names(claims)

        self._update_user_role(user, profile, team_names, claims)

        log.info("Created user '%s' (%s)", user.email, profile.group)

        self._sync_team_membership(user, profile, team_names)
        self._sync_access_rules(user, claims)

        return user

    def update_user(self, user, claims: dict[str, Any]) -> User:
        """Update existing user with new claims, if necessary save, and return user"""
        org = self._org(claims)
        if not org:
            return user  # Authentication fails if no org can be determined

        profile, _ = UserProfile.objects.update_or_create(user=user, defaults={"org": org})

        team_names = self._get_team_names(claims)

        self._update_user_role(user, profile, team_names, claims)

        log.info("Updated user '%s' (%s)", user.email, profile.group)

        self._sync_team_membership(user, profile, team_names)
        self._sync_access_rules(user, claims)

        return user
