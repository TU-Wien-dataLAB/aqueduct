from io import StringIO

from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.test import TestCase, override_settings

from gateway.config import get_router_config
from gateway.tests.utils.base import ROUTER_CONFIG_PATH
from management.models import (
    Org,
    Resource,
    ResourceKind,
    ServiceAccount,
    Snippet,
    SnippetType,
    Team,
    TeamMembership,
    Token,
    UserGroup,
    UserProfile,
)

User = get_user_model()


def make_user(name: str, org: Org, group: UserGroup = UserGroup.USER):
    user = User.objects.create_user(username=name, email=f"{name}@example.com")
    UserProfile.objects.create(user=user, org=org).group = group
    return user


def make_token(user, name: str, **kwargs) -> Token:
    token = Token(name=name, user=user, **kwargs)
    token._set_new_key()
    token.save()
    return token


def approve_configured_resources() -> None:
    """Sync the connection files' models and MCP servers and approve them all."""
    call_command("sync_resources", stdout=StringIO(), stderr=StringIO())
    Resource.objects.update(approved=True)


def make_model_records() -> None:
    """A record for each model of the router config, as the startup sync makes them. Unlike
    `sync_resources`, this leaves the config caches alone: the live server of the MCP tests is
    forked on Linux and would inherit an MCP config cached here."""
    Resource.objects.bulk_create(
        Resource(
            kind=ResourceKind.MODEL,
            config_id=model["model_info"]["id"],
            name=model["model_name"],
            approved=True,
        )
        for model in get_router_config().get("model_list", [])
    )


def join(user, team: Team, is_admin: bool = False) -> None:
    TeamMembership.objects.create(user_profile=user.profile, team=team, is_admin=is_admin)


@override_settings(LITELLM_ROUTER_CONFIG_FILE_PATH=ROUTER_CONFIG_PATH)
class RoleWorld(TestCase):
    """lab-org has the teams NLP Lab and Robotics, other-org the team Foreign. One user per
    role, a personal key for solo, member and foreigner, and NLP Lab's service account
    pipeline with a key."""

    @classmethod
    def setUpTestData(cls):
        cls.org = Org.objects.create(name="lab-org")
        cls.other_org = Org.objects.create(name="other-org")
        cls.team = Team.objects.create(name="NLP Lab", org=cls.org, description="Language tech")
        cls.side_team = Team.objects.create(name="Robotics", org=cls.org)
        cls.foreign_team = Team.objects.create(name="Foreign", org=cls.other_org)

        cls.admin = make_user("admin", cls.org, UserGroup.ADMIN)
        cls.org_admin = make_user("org-admin", cls.org, UserGroup.ORG_ADMIN)
        cls.team_admin = make_user("team-admin", cls.org)
        cls.member = make_user("member", cls.org)
        cls.solo = make_user("solo", cls.org)
        cls.other_org_admin = make_user("other-org-admin", cls.other_org, UserGroup.ORG_ADMIN)
        cls.foreigner = make_user("foreigner", cls.other_org)
        join(cls.team_admin, cls.team, is_admin=True)
        join(cls.member, cls.team)

        cls.solo_key = make_token(cls.solo, "solo-laptop")
        cls.member_key = make_token(cls.member, "member-laptop")
        cls.pipeline = ServiceAccount.objects.create(name="pipeline", team=cls.team)
        cls.pipeline_key = make_token(cls.team_admin, "pipeline", service_account=cls.pipeline)
        cls.foreign_key = make_token(cls.foreigner, "foreign-laptop")

    def as_user(self, user):
        self.client.force_login(user)
        return self.client


def seed_active_config(code: str, name: str = "test-config") -> Snippet:
    Snippet.objects.filter(type=SnippetType.CONFIG, active=True).update(active=False)
    snippet, _ = Snippet.objects.update_or_create(
        name=name, type=SnippetType.CONFIG, defaults={"active": True, "code": code}
    )
    return snippet


SNIPPET_DEFAULT = """\
class MyConfig(ConfigSnippet):
    pass
"""


SNIPPET_ORG_FROM_FIRST_GROUP = """\
class MyConfig(ConfigSnippet):
    def org_name(self, claims):
        groups = claims.get("groups") or []
        return groups[0] if groups else None
"""


SNIPPET_ORG_CUSTOM = """\
class MyConfig(ConfigSnippet):
    def org_name(self, claims):
        return claims.get("custom_org")
"""


SNIPPET_ORG_LAST_GROUP = """\
class MyConfig(ConfigSnippet):
    def org_name(self, claims):
        return (claims.get("groups") or [""])[-1]
"""


SNIPPET_TEAM_NAMES_AND_MAP = """\
class MyConfig(ConfigSnippet):
    def org_name(self, claims):
        return "default"

    def team_names(self, claims):
        groups = claims.get("groups") or []
        return [g for g in groups if g.startswith("E")]

    def display_team_names(self, team_names):
        return [(t.split("-", maxsplit=1)[0], t) for t in team_names]
"""


SNIPPET_TEAM_NAMES_KEEP_FULL = """\
class MyConfig(ConfigSnippet):
    def org_name(self, claims):
        return "default"

    def team_names(self, claims):
        groups = claims.get("groups") or []
        return [g for g in groups if g.startswith("E")]

    def display_team_names(self, team_names):
        return [(t, t) for t in team_names]
"""


SNIPPET_TEAM_NAMES_PREFIX = """\
class MyConfig(ConfigSnippet):
    def team_names(self, claims):
        return ["E123", "E456"]

    def display_team_names(self, team_names):
        return [(n, n) for n in team_names]
"""


SNIPPET_TEAM_NAMES_NON_LIST = """\
class MyConfig(ConfigSnippet):
    def team_names(self, claims):
        return "not-a-list"
"""


SNIPPET_TEAM_NAMES_NONE = """\
class MyConfig(ConfigSnippet):
    def team_names(self, claims):
        return None
"""


SNIPPET_TEAM_NAMES_RAISES = """\
class MyConfig(ConfigSnippet):
    def team_names(self, claims):
        raise RuntimeError("boom")
"""


SNIPPET_DISPLAY_MAP_NONE = """\
class MyConfig(ConfigSnippet):
    def team_names(self, claims):
        groups = claims.get("groups") or []
        return [g for g in groups if g.startswith("E")]

    def display_team_names(self, team_names):
        return None
"""


SNIPPET_DISPLAY_MAP_NON_LIST = """\
class MyConfig(ConfigSnippet):
    def team_names(self, claims):
        groups = claims.get("groups") or []
        return [g for g in groups if g.startswith("E")]

    def display_team_names(self, team_names):
        return "nope"
"""


SNIPPET_DISPLAY_MAP_BAD_ENTRIES = """\
class MyConfig(ConfigSnippet):
    def team_names(self, claims):
        groups = claims.get("groups") or []
        return [g for g in groups if g.startswith("E")]

    def display_team_names(self, team_names):
        return [("E123", "E123-Students"), ("bad",), (None, "x"), 42]
"""


SNIPPET_NO_TEAMS = """\
class MyConfig(ConfigSnippet):
    def team_names(self, claims):
        return []

    def display_team_names(self, team_names):
        return []
"""


SNIPPET_USER_GROUP_BASIC = """\
class MyConfig(ConfigSnippet):
    def user_group(self, claims):
        groups = claims.get("groups") or []
        if "E123-Students" in groups:
            return "admin"
        if "E456-OrgAdmins" in groups:
            return "org-admin"
        return "user"
"""


SNIPPET_USER_GROUP_INVALID = """\
class MyConfig(ConfigSnippet):
    def user_group(self, claims):
        return "superadmin"
"""


SNIPPET_USER_GROUP_RAISES = """\
class MyConfig(ConfigSnippet):
    def user_group(self, claims):
        raise RuntimeError("boom")
"""


def sample_extract_teams(claims) -> list[str]:
    """
    Sample implementation that extracts team names from claims.
    Filters groups starting with 'E'.
    Example: {'groups': ['E123-Students', 'Other']} -> ['E123-Students']
    """
    groups = claims.get("groups") or []
    return [group for group in groups if group.startswith("E")]


def sample_map_team_names(team_names: list[str]) -> list[tuple[str, str]]:
    """
    Sample implementation that maps team names to display team names.
    Extracts team names (removes suffix after dash).
    Example: ['E123-Students'] -> [('E123', 'E123-Students')]
    """
    result = []
    for team_name in team_names:
        display_team_name = team_name.split("-", maxsplit=1)[0]
        result.append((display_team_name, team_name))
    return result


def sample_team_names(claims) -> list[tuple[str, str]]:
    """
    Backward compatibility wrapper. Use sample_extract_teams + sample_map_team_names instead.
    """
    team_names = sample_extract_teams(claims)
    return sample_map_team_names(team_names)


def extract_teams_keep_full(claims) -> list[str]:
    """
    Extract team names, keeping full group name.
    Example: {'groups': ['E123-Students']} -> ['E123-Students']
    """
    groups = claims.get("groups") or []
    return [group for group in groups if group.startswith("E")]


def map_team_names_keep_full(team_names: list[str]) -> list[tuple[str, str]]:
    """
    Map team names keeping full name as display team name.
    Example: ['E123-Students'] -> [('E123-Students', 'E123-Students')]
    """
    return [(group, group) for group in team_names]


def extract_teams_with_prefix(claims) -> list[str]:
    """
    Extract team names starting with 'E'.
    Example: {'groups': ['E123-Students']} -> ['E123-Students']
    """
    groups = claims.get("groups") or []
    return [group for group in groups if group.startswith("E")]


def map_team_names_with_prefix(team_names: list[str]) -> list[tuple[str, str]]:
    """
    Map team names adding 'Team-' prefix.
    Example: ['E123-Students'] -> [('Team-E123-Students', 'E123-Students')]
    """
    return [(f"Team-{group}", group) for group in team_names]


def extract_teams_strip_suffix(claims) -> list[str]:
    """
    Extract team names starting with 'E'.
    Example: {'groups': ['E123-Students']} -> ['E123-Students']
    """
    groups = claims.get("groups") or []
    return [group for group in groups if group.startswith("E")]


def map_team_names_strip_suffix(team_names: list[str]) -> list[tuple[str, str]]:
    """
    Map team names stripping suffix after dash.
    Example: ['E123-Students'] -> [('E123', 'E123-Students')]
    """
    return [(group.split("-", maxsplit=1)[0], group) for group in team_names]


def extract_teams_empty(claims) -> list[str]:
    """
    Extract no team names (causes deletion).
    """
    return []


def map_team_names_empty(team_names: list[str]) -> list[tuple[str, str]]:
    """
    Map to empty list (causes deletion).
    """
    return []


def team_names_keep_full(claims) -> list[tuple[str, str]]:
    return map_team_names_keep_full(extract_teams_keep_full(claims))


def team_names_with_prefix(claims) -> list[tuple[str, str]]:
    return map_team_names_with_prefix(extract_teams_with_prefix(claims))


def team_names_strip_suffix(claims) -> list[tuple[str, str]]:
    return map_team_names_strip_suffix(extract_teams_strip_suffix(claims))


def team_names_empty(claims) -> list[tuple[str, str]]:
    return []
