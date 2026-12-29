import asyncio
import inspect
import json
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, ClassVar

from asgiref.sync import async_to_sync
from django import forms
from django.contrib import admin, messages
from django.contrib.admin.widgets import RelatedFieldWidgetWrapper
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from django.contrib.auth.models import Group, User
from django.core.exceptions import ImproperlyConfigured, PermissionDenied, ValidationError
from django.db.models import Case, Q, QuerySet, When
from django.http import HttpResponse
from django.template.response import TemplateResponse
from django.urls import path, reverse
from django.urls.resolvers import URLPattern
from django.utils.html import format_html

from gateway.config import get_files_api_client
from gateway.plugin_examples import build_api_examples
from gateway.rate_limiting import get_per_token_usage
from gateway.response_type import RawJsonResponse, RawStreamingResponse
from management.models import (
    AccessRule,
    Batch,
    FileObject,
    LimitSet,
    MCPServerResource,
    ModelResource,
    Org,
    Request,
    Resource,
    ResourceKind,
    ServiceAccount,
    Snippet,
    SnippetType,
    Team,
    TeamMembership,
    Token,
    UserProfile,
    VectorStore,
    VectorStoreFile,
    VectorStoreFileBatch,
)
from management.models.resource import SUBJECT_FIELDS, SUBJECT_LABEL_RELATIONS
from management.plugins import PluginSnippet, compile_plugin_class
from management.resource_access import resource_access
from management.snippets import CONFIG_METHODS, ConfigSnippet, compile_snippet, get_config_snippet

log = logging.getLogger("aqueduct")


@dataclass
class TeamSyncResult:
    """Result of classifying teams for OAuth sync."""

    teams_to_update: list[tuple[Team, str]]
    teams_to_delete: list[Team]
    teams_skipped: list[tuple[Team, str]]


def format_unix_timestamp(timestamp: int | None) -> str:
    """Convert a Unix timestamp (seconds) to a readable datetime string."""
    if timestamp is None:
        return "-"
    try:
        dt = datetime.fromtimestamp(timestamp, tz=UTC)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OSError):
        return str(timestamp)


class UserProfileAdminForm(forms.ModelForm):
    class Meta:
        model = UserProfile
        fields: ClassVar[list[str]] = [
            "user",
            "org",
            "teams",
            "requests_per_minute",
            "input_tokens_per_minute",
            "output_tokens_per_minute",
            "hourly_limit_multiplier",
            "daily_limit_multiplier",
            "concurrent_requests_limit",
        ]


# Define an inline admin descriptor for UserProfile model
# which acts a bit like a singleton
class ProfileInline(admin.StackedInline):
    model = UserProfile
    can_delete = False
    verbose_name_plural = "Profiles"
    fk_name = "user"
    form = UserProfileAdminForm


def set_user_group(queryset, group_name):
    group, _ = Group.objects.get_or_create(name=group_name)
    is_admin = group_name == "admin"
    for user in queryset:
        user.groups.clear()
        user.groups.add(group)
        if is_admin:
            user.is_staff = True
            user.is_superuser = True
        else:
            user.is_staff = False
            user.is_superuser = False
        user.save()


@admin.action(description="Make Admin")
def make_admin(modeladmin, request, queryset):
    set_user_group(queryset, "admin")


@admin.action(description="Make Org-Admin")
def make_org_admin(modeladmin, request, queryset):
    set_user_group(queryset, "org-admin")


@admin.action(description="Make User")
def make_user(modeladmin, request, queryset):
    set_user_group(queryset, "user")


@admin.action(description="Delete Terms of Service cache")
def delete_tos_cache(modeladmin, request, queryset):
    from tos.middleware import cache

    key_version = cache.get("django:tos:key_version")

    for user in queryset:
        cache.delete(f"django:tos:skip_tos_check:{user.id}", version=key_version)
        cache.delete(f"django:tos:agreed:{user.id}", version=key_version)


def _get_new_mapping() -> dict[str, str]:
    all_oauth_groups = list(
        Team.objects.exclude(oauth_group_name="")
        .values_list("oauth_group_name", flat=True)
        .distinct()
    )

    try:
        result = get_config_snippet().display_team_names(all_oauth_groups)
    except Exception as e:
        raise ImproperlyConfigured(f"Error calling config snippet display_team_names(): {e}") from e

    if not isinstance(result, list):
        raise ImproperlyConfigured(
            "Config snippet display_team_names() must return a list of tuples"
        )

    new_mapping = {}
    for item in result:
        if isinstance(item, tuple) and len(item) == 2:  # noqa: PLR2004
            display_team_name, team_name = item
            new_mapping[team_name.strip()] = display_team_name.strip()

    return new_mapping


def _classify_teams_for_sync(
    oauth_teams: QuerySet[Team], new_mapping: dict[str, str]
) -> TeamSyncResult:
    """Classify teams into update/delete/skip categories."""
    teams_to_update: list[tuple[Team, str]] = []
    teams_to_delete: list[Team] = []
    teams_skipped: list[tuple[Team, str]] = []

    for team in oauth_teams:
        original_group = team.oauth_group_name

        if not (new_team_name := new_mapping.get(original_group)):
            teams_to_delete.append(team)
            continue

        if new_team_name == team.name:
            teams_skipped.append((team, "Name unchanged"))
            continue

        collision = Team.objects.filter(name=new_team_name, org=team.org).exclude(pk=team.pk)
        if collision.exists():
            teams_skipped.append((team, f"Name collision: '{new_team_name}' already exists"))
            continue

        teams_to_update.append((team, new_team_name))

    return TeamSyncResult(teams_to_update, teams_to_delete, teams_skipped)


@admin.action(description="Sync OAuth team names")
def sync_oauth_team_names_action(modeladmin, request, queryset: QuerySet[Team]):
    """
    Admin action to sync team names from OAuth group mappings.
    Only affects OAuth-managed teams (those with oauth_group_name set).
    """

    # Only process OAuth-managed teams
    oauth_teams = queryset.exclude(oauth_group_name="")
    if not oauth_teams.exists():
        modeladmin.message_user(request, "No OAuth-managed teams selected", level=messages.INFO)
        return

    try:
        new_mapping = _get_new_mapping()
    except Exception as e:
        modeladmin.message_user(request, str(e), level=messages.ERROR)
        return

    result = _classify_teams_for_sync(oauth_teams, new_mapping)

    message, level = None, None

    if result.teams_to_delete:
        message = (
            f"Warning: {len(result.teams_to_delete)} team(s) would be deleted. "
            f"Deletion is not performed automatically. "
            f"Please delete these teams manually if needed."
        )
        level = messages.WARNING

    if result.teams_to_update:
        for team, new_name in result.teams_to_update:
            team.name = new_name

        Team.objects.bulk_update([t for t, _ in result.teams_to_update], ["name"])

        message = f"Successfully updated {len(result.teams_to_update)} team(s)"
        level = messages.SUCCESS

    if result.teams_skipped:
        max_display = 5
        skip_details = "; ".join(
            f"{team.name}: {reason}" for team, reason in result.teams_skipped[:max_display]
        )

        if len(result.teams_skipped) > max_display:
            skip_details += f" and {len(result.teams_skipped) - max_display} more"

        message = f"Skipped {len(result.teams_skipped)} team(s): {skip_details}"
        level = messages.WARNING

    if message and level:
        modeladmin.message_user(request, message, level=level)


@admin.action(description="Reload from upstream")
def reload_from_upstream(modeladmin, request, queryset):
    objects = list(queryset)
    errors = []

    async def reload_all():
        async def reload_obj(obj) -> None:
            try:
                await obj.areload_from_upstream(raise_on_error=True)
            except Exception as e:
                return str(e)
            else:
                return None

        results = await asyncio.gather(*[reload_obj(obj) for obj in objects])
        errors.extend(r for r in results if r)

    # Not asyncio.run: under ASGI this view runs in asgiref's thread-sensitive executor, and
    # the async ORM calls in the reload must be sent back to it, which only async_to_sync does.
    async_to_sync(reload_all)()

    if errors:
        for error in errors:
            messages.error(request, f"Reload failed: {error}")
    else:
        messages.success(request, f"Successfully reloaded {len(objects)} object(s).")


class HasLimitSetFilter(admin.SimpleListFilter):
    title = "has limit set"
    parameter_name = "has_limit"

    def lookups(self, request, model_admin) -> list[tuple[str, str]]:
        return [("yes", "Yes"), ("no", "No")]

    def queryset(self, request, queryset: QuerySet) -> QuerySet:
        has_any = Q(
            Q(profile__requests_per_minute__isnull=False)
            | Q(profile__input_tokens_per_minute__isnull=False)
            | Q(profile__output_tokens_per_minute__isnull=False)
        )
        if self.value() == "yes":
            return queryset.filter(has_any)
        if self.value() == "no":
            return queryset.exclude(has_any)
        return queryset


RULE_ORDER = ("token", "user", "team", "org")
"""Rule subjects in the order access checks reach them: a token reaches its user's or its
team's rules, never both."""

SUBJECT_TYPE_LABELS = {
    "token": "Token",
    "user": "User",
    "team": "Team (service-account tokens only)",
    "org": "Org",
}


def _rule_order() -> Case:
    return Case(
        *(When(**{f"{field}__isnull": False}, then=i) for i, field in enumerate(RULE_ORDER)),
        default=len(RULE_ORDER),
    )


class AccessRuleForm(forms.ModelForm):
    """A rule names its subject with a type and one picker; JS shows the picker of that type,
    and the other pickers' values are ignored."""

    subject_type = forms.ChoiceField(
        label="Applies to", choices=[("", "---------"), *SUBJECT_TYPE_LABELS.items()]
    )

    class Meta:
        model = AccessRule
        fields = ("subject_type", "org", "team", "user", "token", "effect")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.instance.pk:
            self.initial["subject_type"] = self.instance.subject_field

    def clean(self) -> dict[str, Any]:
        cleaned = super().clean()
        if subject_type := cleaned.get("subject_type"):
            if cleaned.get(subject_type) is None:
                self.add_error(subject_type, f"Choose the {subject_type} this rule applies to.")
            for field in SUBJECT_FIELDS:
                if field != subject_type:
                    cleaned[field] = None
        return cleaned


class AccessRuleInline(admin.TabularInline):
    """A resource's rules in the order they are checked, ending with the * rule."""

    model = AccessRule
    form = AccessRuleForm
    extra = 0
    autocomplete_fields = ("org", "team", "user", "token")
    template = "admin/management/resource/rules_inline.html"
    verbose_name = "rule"
    verbose_name_plural = "Rules"

    class Media:
        js = ("js/admin_access_rules.js",)

    def formfield_for_dbfield(self, db_field, request, **kwargs) -> forms.Field | None:
        field = super().formfield_for_dbfield(db_field, request, **kwargs)
        # The edit/add/view icons beside each picker open other admin pages; leave them out.
        if field is not None and isinstance(field.widget, RelatedFieldWidgetWrapper):
            field.widget.can_add_related = False
            field.widget.can_change_related = False
            field.widget.can_view_related = False
        return field

    def get_queryset(self, request) -> QuerySet:
        return (
            super()
            .get_queryset(request)
            .select_related(*SUBJECT_LABEL_RELATIONS)
            .order_by(_rule_order(), "token__name", "user__email", "team__name", "org__name")
        )


class ResourceChoiceField(forms.ModelChoiceField):
    def label_from_instance(self, obj: Resource) -> str:
        if not obj.in_config:
            return f"{obj.name} (missing from connection files)"
        if not obj.approved:
            return f"{obj.name} (awaiting approval)"
        return obj.name


class SubjectAccessRuleInline(admin.TabularInline):
    """The rules naming one org, team, user or token for one kind of resource."""

    model = AccessRule
    fields = ("resource", "effect")
    extra = 0
    classes = ("aq-subject-rules",)
    kind: ResourceKind

    def get_queryset(self, request) -> QuerySet:
        return (
            super()
            .get_queryset(request)
            .filter(resource__kind=self.kind)
            .select_related("resource")
            .order_by("resource__name")
        )

    def get_formset(self, request, obj=None, **kwargs) -> type[forms.BaseInlineFormSet]:
        formset = super().get_formset(request, obj, **kwargs)
        # Both kinds' tables edit the same rules, so each needs its own form prefix.
        prefix = f"{self.kind}_access_rules"
        return type(
            formset.__name__, (formset,), {"get_default_prefix": classmethod(lambda cls: prefix)}
        )

    def formfield_for_foreignkey(self, db_field, request, **kwargs) -> forms.Field | None:
        if db_field.name == "resource":
            kwargs["form_class"] = ResourceChoiceField
            kwargs["queryset"] = Resource.objects.filter(kind=self.kind).order_by("name")
            kwargs["label"] = self.kind.label
        return super().formfield_for_foreignkey(db_field, request, **kwargs)


def subject_rule_inlines(subject: str, note: str = "") -> list[type[SubjectAccessRuleInline]]:
    """A model rules table and an MCP server rules table for one subject type."""
    return [
        type(
            f"{subject.capitalize()}{kind.name.title().replace('_', '')}AccessRuleInline",
            (SubjectAccessRuleInline,),
            {
                "fk_name": subject,
                "kind": kind,
                "verbose_name": f"{kind.label} rule",
                "verbose_name_plural": f"{kind.label} access rules{note}",
            },
        )
        for kind in ResourceKind
    ]


class AccessRuleInlinesMixin:
    """Adds the rules tables on change pages: a rule needs its subject saved first."""

    access_rule_inlines: ClassVar[list[type[SubjectAccessRuleInline]]]

    def get_inlines(self, request, obj) -> list:
        inlines = list(super().get_inlines(request, obj))  # type: ignore[misc]
        return [*inlines, *self.access_rule_inlines] if obj is not None else inlines


# Define a new User admin
class UserAdmin(AccessRuleInlinesMixin, BaseUserAdmin):
    inlines: ClassVar[tuple] = (ProfileInline,)
    access_rule_inlines = subject_rule_inlines("user", " (personal tokens and the website)")
    list_display: ClassVar[tuple] = (
        "email",
        "is_staff",
        "get_groups",
        "request_limit",
        "input_limit",
        "output_limit",
    )
    list_select_related: ClassVar[list] = ["profile"]
    list_filter: ClassVar[list] = ["is_staff", HasLimitSetFilter]
    actions: ClassVar[list] = [make_admin, make_org_admin, make_user, delete_tos_cache]

    def get_groups(self, obj) -> str:
        return ", ".join([g.name for g in obj.groups.all()])

    get_groups.short_description = "Groups"

    def request_limit(self, obj) -> int:
        return obj.profile.requests_per_minute

    request_limit.short_description = "Requests/min (per API key)"

    def input_limit(self, obj) -> int:
        return obj.profile.input_tokens_per_minute

    input_limit.short_description = "Input tokens/min (per API key)"

    def output_limit(self, obj) -> int:
        return obj.profile.output_tokens_per_minute

    output_limit.short_description = "Output tokens/min (per API key)"


# Re-register UserAdmin
admin.site.unregister(User)
admin.site.register(User, UserAdmin)


# Inline class for Membership
class TeamMembershipInline(admin.TabularInline):
    model = TeamMembership
    extra = 1
    fields = ("user_profile", "is_admin", "date_added")
    readonly_fields = ("date_added",)  # Make date_joined read-only as it's auto-set


class TeamAdminForm(forms.ModelForm):
    class Meta:
        model = Team
        fields: ClassVar[list[str]] = [
            "name",
            "description",
            "org",
            "requests_per_minute",
            "input_tokens_per_minute",
            "output_tokens_per_minute",
            "hourly_limit_multiplier",
            "daily_limit_multiplier",
            "concurrent_requests_limit",
        ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


# Customize Team Admin
@admin.register(Team)
class TeamAdmin(AccessRuleInlinesMixin, admin.ModelAdmin):
    access_rule_inlines = subject_rule_inlines("team", " (service-account tokens only)")
    list_display: ClassVar[tuple] = (
        "name",
        "org_link",
        "managed_by_oauth",
        "requests_per_minute",
        "input_tokens_per_minute",
        "output_tokens_per_minute",
    )
    list_select_related: ClassVar[list] = ["org"]
    search_fields: ClassVar[tuple] = ("name",)
    inlines: ClassVar[list] = [TeamMembershipInline]
    list_filter: ClassVar[list] = ["org__name", "oauth_group_name"]
    form = TeamAdminForm
    readonly_fields: ClassVar[tuple] = ("oauth_group_name", "managed_by_oauth_display")
    actions: ClassVar[list] = [sync_oauth_team_names_action]

    fieldsets: ClassVar[tuple] = (
        (None, {"fields": ("name", "description", "org")}),
        (
            "Rate Limits",
            {
                "fields": (
                    "requests_per_minute",
                    "input_tokens_per_minute",
                    "output_tokens_per_minute",
                    "hourly_limit_multiplier",
                    "daily_limit_multiplier",
                    "concurrent_requests_limit",
                )
            },
        ),
        (
            "OAuth Management",
            {"fields": ("oauth_group_name", "managed_by_oauth_display"), "classes": ("collapse",)},
        ),
    )

    def org_link(self, obj) -> str:
        link = reverse("admin:management_org_change", args=[obj.org.id])
        return format_html('<a href="{}">{}</a>', link, obj.org.name)

    org_link.short_description = "Org"

    def managed_by_oauth(self, obj) -> str:
        return "Yes" if obj.managed_by_oauth else "No"

    managed_by_oauth.short_description = "OAuth Managed"
    managed_by_oauth.admin_order_field = "oauth_group_name"

    def managed_by_oauth_display(self, obj) -> str:
        return "Yes" if obj.managed_by_oauth else "No"

    managed_by_oauth_display.short_description = "Managed by OAuth"

    def get_readonly_fields(self, request, obj=None) -> tuple:
        readonly = list(self.readonly_fields)
        if obj and obj.managed_by_oauth:
            readonly.append("name")
            readonly.append("org")
        return tuple(readonly)

    def get_fieldsets(self, request, obj=None) -> tuple:
        if obj and obj.managed_by_oauth:
            return (
                (
                    None,
                    {
                        "fields": ("name", "description", "org"),
                        "description": "This team is managed by OAuth synchronization. "
                        "To update the team name, adjust the config snippet's "
                        "display_team_names() method and use the 'Sync OAuth team names' "
                        "action above.",
                    },
                ),
                (
                    "Rate Limits",
                    {
                        "fields": (
                            "requests_per_minute",
                            "input_tokens_per_minute",
                            "output_tokens_per_minute",
                            "hourly_limit_multiplier",
                            "daily_limit_multiplier",
                        )
                    },
                ),
                (
                    "OAuth Management",
                    {
                        "fields": ("oauth_group_name", "managed_by_oauth_display"),
                        "classes": ("collapse",),
                    },
                ),
            )
        return super().get_fieldsets(request, obj)

    def get_inline_instances(self, request, obj=None) -> list:
        inlines = super().get_inline_instances(request, obj)
        if obj and obj.managed_by_oauth:
            # OAuth sync manages the members; access rules stay editable.
            return [i for i in inlines if not isinstance(i, TeamMembershipInline)]
        return inlines


class OrgAdminForm(forms.ModelForm):
    class Meta:
        model = Org
        fields: ClassVar[list[str]] = [
            "name",
            "requests_per_minute",
            "input_tokens_per_minute",
            "output_tokens_per_minute",
            "hourly_limit_multiplier",
            "daily_limit_multiplier",
            "concurrent_requests_limit",
        ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


@admin.register(Org)
class OrgAdmin(AccessRuleInlinesMixin, admin.ModelAdmin):
    access_rule_inlines = subject_rule_inlines("org")
    list_display = (
        "name",
        "requests_per_minute",
        "input_tokens_per_minute",
        "output_tokens_per_minute",
    )
    search_fields = ("name",)
    form = OrgAdminForm


@admin.register(Request)
class RequestAdmin(admin.ModelAdmin):
    list_select_related: ClassVar[list] = ["token"]
    list_display: ClassVar[tuple] = (
        "id",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "status_code",
        "response_time_ms",
        "processing_time_ms",
        "model",
        "token__name",
        "user_id",
    )
    list_filter: ClassVar[list] = ["status_code", "model", "token"]


@admin.register(ServiceAccount)
class ServiceAccountAdmin(admin.ModelAdmin):
    list_display: ClassVar[tuple] = ("name", "description", "team_link")
    list_select_related: ClassVar[list] = ["team"]
    list_filter: ClassVar[list] = ["team__name"]

    def team_link(self, obj) -> str:
        link = reverse("admin:management_team_change", args=[obj.team.id])
        return format_html('<a href="{}">{}</a>', link, obj.team.name)

    team_link.short_description = "Team"


class TokenAdminForm(forms.ModelForm):
    class Meta:
        model = Token
        fields: ClassVar[list[str]] = [
            "name",
            "user",
            "service_account",
            "expires_at",
            "requests_per_minute",
            "input_tokens_per_minute",
            "output_tokens_per_minute",
            "hourly_limit_multiplier",
            "daily_limit_multiplier",
            "concurrent_requests_limit",
        ]


@admin.register(Token)
class TokenAdmin(AccessRuleInlinesMixin, admin.ModelAdmin):
    access_rule_inlines = subject_rule_inlines("token")
    list_display: ClassVar[tuple] = (
        "name",
        "expires_at",
        "user_link",
        "sa_link",
        "hourly_usage",
        "daily_usage",
    )
    list_select_related: ClassVar[list] = [
        "user",
        "service_account",
        "service_account__team",
        "user__profile__org",
        "service_account__team__org",
    ]
    list_filter: ClassVar[list] = ["service_account__team__name"]
    search_fields: ClassVar[tuple] = ("name", "user__email", "service_account__name")
    form = TokenAdminForm
    change_form_template = "admin/management/token/change_form.html"
    fieldsets: ClassVar[tuple] = (
        (None, {"fields": ("name", "user", "service_account", "expires_at")}),
        (
            "Rate Limits",
            {
                "fields": (
                    "requests_per_minute",
                    "input_tokens_per_minute",
                    "output_tokens_per_minute",
                    "hourly_limit_multiplier",
                    "daily_limit_multiplier",
                    "concurrent_requests_limit",
                )
            },
        ),
    )

    def get_urls(self) -> list[URLPattern]:
        custom_urls = [
            path(
                "<path:object_id>/access/",
                self.admin_site.admin_view(self.access_view),
                name=f"{self.opts.app_label}_{self.opts.model_name}_access",
            )
        ]
        return custom_urls + super().get_urls()

    def access_view(self, request, object_id: str) -> HttpResponse:
        """Explain which models and MCP servers the token may use, and why."""
        token = self.get_object(request, object_id)
        if token is None:
            return self._get_obj_does_not_exist_redirect(request, self.opts, object_id)
        if not self.has_view_or_change_permission(request, token):
            raise PermissionDenied
        decisions = resource_access(token)
        context = {
            **self.admin_site.each_context(request),
            "title": f"Model and MCP server access for {token}",
            "opts": self.opts,
            "original": token,
            "sections": [
                (kind.label + "s", [d for d in decisions if d.resource.kind == kind])
                for kind in ResourceKind
            ],
        }
        request.current_app = self.admin_site.name
        return TemplateResponse(request, "admin/management/token/access.html", context)

    def changelist_view(self, request, extra_context=None) -> HttpResponse:
        # Stash the request so list_display methods can lazily build a single
        # batched per-token usage map for the whole page (see ``_usage_map``).
        self._request = request
        return super().changelist_view(request, extra_context)

    def _usage_map(self) -> dict[int, dict[str, dict[str, float]]]:
        """Per-token current rate-limit usage, batch-fetched once per changelist render.

        Mirrors ``gateway.rate_limiting.get_per_token_usage``: a single
        ``cache.get_many`` over every ``(token, window)`` bucket. Cached on the
        request object so the per-row ``list_display`` methods share one fetch.
        """
        request = self._request
        usage_map = getattr(request, "_aqueduct_usage_map", None)
        if usage_map is None:
            token_ids = list(Token.objects.values_list("pk", flat=True))
            usage_map = get_per_token_usage(token_ids) if token_ids else {}
            request._aqueduct_usage_map = usage_map
        return usage_map

    def _token_limits(self, token: Token) -> LimitSet:
        """Resolve the effective ``LimitSet`` from already-selected-related data.

        Equivalent to ``token.get_limits()`` (key, then team or person, then org)
        but reuses the prefetched ``user__profile__org`` /
        ``service_account__team__org`` relations instead of re-fetching them
        (avoids an N+1 on the changelist).
        """
        if token.service_account:
            team = token.service_account.team
            return LimitSet.from_objects(token, [team, team.org])
        profile = token.user.profile
        return LimitSet.from_objects(token, [profile, profile.org])

    def _usage_percent(self, token: Token, window_name: str, window_index: int) -> str:
        limits = self._token_limits(token)
        # windows()[window_index] = (name, secs, rpm, itpm, otpm); [2] = requests-per-minute.
        limit = limits.windows()[window_index][2]
        used = self._usage_map().get(token.id, {}).get(window_name, {}).get("req", 0.0)
        if limit is None:
            return "—"
        pct = round(used / limit * 100) if limit else 0
        return format_html(
            '<span title="{} / {} requests">{}%</span>', f"{used:.0f}", f"{limit}", pct
        )

    def hourly_usage(self, token: Token) -> str:
        return self._usage_percent(token, "hour", 1)

    hourly_usage.short_description = "Hourly"

    def daily_usage(self, token: Token) -> str:
        return self._usage_percent(token, "day", 2)

    daily_usage.short_description = "Daily"

    def sa_link(self, obj) -> str:
        if obj.service_account is None:
            return "-"
        link = reverse("admin:management_serviceaccount_change", args=[obj.service_account.id])
        return format_html(
            '<a href="{}">{}</a>',
            link,
            f"{obj.service_account.name} ({obj.service_account.team.name})",
        )

    sa_link.short_description = "Service Account"

    def user_link(self, obj) -> str:
        link = reverse("admin:auth_user_change", args=[obj.user.id])
        return format_html('<a href="{}">{}</a>', link, obj.user.email)

    user_link.short_description = "User"


@admin.action(description="Approve selected resources")
def approve(modeladmin, request, queryset: QuerySet[Resource]) -> None:
    count = queryset.update(approved=True)
    modeladmin.message_user(request, f"Approved {count} resource(s).", messages.SUCCESS)


@admin.action(description="Revoke approval of selected resources")
def revoke_approval(modeladmin, request, queryset: QuerySet[Resource]) -> None:
    count = queryset.update(approved=False)
    modeladmin.message_user(request, f"Revoked approval of {count} resource(s).", messages.SUCCESS)


class ResourceAdmin(admin.ModelAdmin):
    """Approval and access rules of resources created by the startup sync."""

    list_display: ClassVar[tuple] = ("name", "config_id", "status", "rule_summary")
    list_filter: ClassVar[tuple] = ("approved", "in_config", "default_effect")
    search_fields: ClassVar[tuple] = ("name", "config_id")
    actions: ClassVar[list] = [approve, revoke_approval]
    readonly_fields: ClassVar[tuple] = ("name", "config_id", "status")
    fieldsets: ClassVar[tuple] = ((None, {"fields": ("name", "config_id", "status", "approved")}),)
    inlines: ClassVar[list] = [AccessRuleInline]
    kind: ResourceKind

    def get_form(self, request, obj=None, change=False, **kwargs) -> type[forms.ModelForm]:
        # The rules table shows the * rule as its last row.
        kwargs["fields"] = ("approved", "default_effect")
        return super().get_form(request, obj, change, **kwargs)

    def get_queryset(self, request) -> QuerySet:
        return (
            super()
            .get_queryset(request)
            .filter(kind=self.kind)
            .prefetch_related(*(f"rules__{relation}" for relation in SUBJECT_LABEL_RELATIONS))
        )

    def has_add_permission(self, request) -> bool:
        return False

    @admin.display(description="Status")
    def status(self, obj: Resource) -> str:
        if not obj.in_config:
            return "Missing from connection files"
        if not obj.approved:
            return "Awaiting approval"
        return "Available"

    @admin.display(description="Rules")
    def rule_summary(self, obj: Resource) -> str:
        order = {field: index for index, field in enumerate(RULE_ORDER)}
        rules = sorted(obj.rules.all(), key=lambda r: (order[r.subject_field], r.subject_label))
        return "; ".join(
            [*(f"{r.effect} {r.subject_label}" for r in rules), f"* {obj.default_effect}"]
        )


@admin.register(ModelResource)
class ModelResourceAdmin(ResourceAdmin):
    kind = ResourceKind.MODEL


@admin.register(MCPServerResource)
class MCPServerResourceAdmin(ResourceAdmin):
    kind = ResourceKind.MCP_SERVER


@admin.register(FileObject)
class FileObjectAdmin(admin.ModelAdmin):
    """Admin panel registration for FileObject model."""

    list_display: ClassVar[tuple] = (
        "id",
        "filename",
        "purpose",
        "bytes_formatted",
        "created_at_formatted",
        "expires_at_formatted",
    )
    list_filter: ClassVar[tuple] = ("purpose", "token__user__email")
    search_fields: ClassVar[tuple] = ("id", "filename")
    actions: ClassVar[list] = [reload_from_upstream]

    def bytes_formatted(self, obj) -> str:
        from django.template.defaultfilters import filesizeformat

        return filesizeformat(obj.bytes)

    bytes_formatted.short_description = "Size"
    bytes_formatted.admin_order_field = "bytes"

    def created_at_formatted(self, obj) -> str:
        return format_unix_timestamp(obj.created_at)

    created_at_formatted.short_description = "Created At"
    created_at_formatted.admin_order_field = "created_at"

    def expires_at_formatted(self, obj) -> str:
        return format_unix_timestamp(obj.expires_at)

    expires_at_formatted.short_description = "Expires At"
    expires_at_formatted.admin_order_field = "expires_at"


@admin.register(Batch)
class BatchAdmin(admin.ModelAdmin):
    """Admin panel registration for Batch model."""

    list_display: ClassVar[tuple] = (
        "id",
        "status",
        "created_at_formatted",
        "completion_window",
        "endpoint",
        "input_file",
    )
    list_filter: ClassVar[tuple] = ("status", "token__user__email")
    search_fields: ClassVar[tuple] = ("id",)
    actions: ClassVar[list] = [reload_from_upstream]

    def created_at_formatted(self, obj) -> str:
        return format_unix_timestamp(obj.created_at)

    created_at_formatted.short_description = "Created At"
    created_at_formatted.admin_order_field = "created_at"


_UPSTREAM_DELETE_CONCURRENCY = 10


def _format_failed_upstream_ids(ids: list[str], max_display: int = 5) -> str:
    shown = ", ".join(ids[:max_display])
    if len(ids) > max_display:
        return f"{shown} and {len(ids) - max_display} more"
    return shown


def _warn_upstream_delete_failures(
    request: Any, failed_files: list[str], failed_stores: list[str] | None = None
) -> None:
    if failed_files:
        messages.warning(
            request,
            f"Failed to delete {len(failed_files)} vector store file(s) from upstream: "
            f"{_format_failed_upstream_ids(failed_files)}",
        )
    if failed_stores:
        messages.warning(
            request,
            f"Failed to delete {len(failed_stores)} vector store(s) from upstream: "
            f"{_format_failed_upstream_ids(failed_stores)}",
        )


async def _adelete_one_upstream(
    obj: VectorStore | VectorStoreFile, client: Any, limit: asyncio.Semaphore
) -> bool:
    async with limit:
        return await obj.adelete_upstream(client, raise_on_error=False)


def _delete_vector_store_files_upstream(vs_files: list[VectorStoreFile]) -> list[str]:
    """Delete vector store files upstream in one event loop; return IDs that failed."""
    if not vs_files:
        return []
    try:
        client = get_files_api_client()
    except ValueError:
        return []

    async def _run() -> list[str]:
        limit = asyncio.Semaphore(_UPSTREAM_DELETE_CONCURRENCY)
        async with client:
            results = await asyncio.gather(
                *(_adelete_one_upstream(vs_file, client, limit) for vs_file in vs_files)
            )
            return [vs_file.id for vs_file, ok in zip(vs_files, results, strict=True) if not ok]

    return async_to_sync(_run)()


def _delete_vector_stores_upstream(
    stores_with_files: list[tuple[VectorStore, list[VectorStoreFile]]],
) -> tuple[list[str], list[str]]:
    """Delete vector stores and their files upstream in one event loop.

    Each store's files are deleted before the store itself. Returns
    ``(failed_file_ids, failed_store_ids)``.
    """
    if not stores_with_files:
        return [], []
    try:
        client = get_files_api_client()
    except ValueError:
        return [], []

    async def _run() -> tuple[list[str], list[str]]:
        limit = asyncio.Semaphore(_UPSTREAM_DELETE_CONCURRENCY)
        async with client:

            async def _delete_store(
                store: VectorStore, files: list[VectorStoreFile]
            ) -> tuple[list[str], str | None]:
                file_results = await asyncio.gather(
                    *(_adelete_one_upstream(vs_file, client, limit) for vs_file in files)
                )
                failed_files = [
                    vs_file.id for vs_file, ok in zip(files, file_results, strict=True) if not ok
                ]
                store_ok = await _adelete_one_upstream(store, client, limit)
                return failed_files, None if store_ok else store.id

            outcomes = await asyncio.gather(
                *(_delete_store(store, files) for store, files in stores_with_files)
            )
            failed_files: list[str] = []
            failed_stores: list[str] = []
            for store_failed_files, failed_store_id in outcomes:
                failed_files.extend(store_failed_files)
                if failed_store_id is not None:
                    failed_stores.append(failed_store_id)
            return failed_files, failed_stores

    return async_to_sync(_run)()


@admin.register(VectorStore)
class VectorStoreAdmin(admin.ModelAdmin):
    """Admin panel registration for VectorStore model."""

    list_display: ClassVar[tuple] = (
        "id",
        "name",
        "status",
        "usage_bytes_formatted",
        "file_count",
        "token_link",
        "created_at_formatted",
    )
    list_filter: ClassVar[tuple] = ("status", "token__user__email")
    search_fields: ClassVar[tuple] = ("id", "name", "remote_id")
    list_select_related: ClassVar[list] = ["token", "token__user"]
    readonly_fields: ClassVar[tuple] = ("id", "created_at_formatted")
    actions: ClassVar[list] = [reload_from_upstream]

    def get_queryset(self, request) -> QuerySet:
        from django.db.models import Count

        return super().get_queryset(request).annotate(file_count=Count("files"))

    def file_count(self, obj) -> int:
        return obj.file_count

    file_count.short_description = "Files"
    file_count.admin_order_field = "file_count"

    def usage_bytes_formatted(self, obj) -> str:
        from django.template.defaultfilters import filesizeformat

        return filesizeformat(obj.usage_bytes)

    usage_bytes_formatted.short_description = "Usage"
    usage_bytes_formatted.admin_order_field = "usage_bytes"

    def created_at_formatted(self, obj) -> str:
        return format_unix_timestamp(obj.created_at)

    created_at_formatted.short_description = "Created At"
    created_at_formatted.admin_order_field = "created_at"

    def token_link(self, obj) -> str:
        link = reverse("admin:management_token_change", args=[obj.token.id])
        if obj.token.service_account:
            return format_html(
                '<a href="{}">{} ({})</a>', link, obj.token.name, obj.token.service_account.name
            )
        return format_html('<a href="{}">{}</a>', link, obj.token.name)

    token_link.short_description = "API Key"

    def delete_model(self, request, obj):
        """Delete from upstream API before deleting local record."""
        failed_files, failed_stores = _delete_vector_stores_upstream([(obj, list(obj.files.all()))])
        _warn_upstream_delete_failures(request, failed_files, failed_stores)

        # Now delete the local record (this will cascade to files)
        super().delete_model(request, obj)

    def delete_queryset(self, request, queryset):
        """Delete from upstream API before deleting local records."""
        stores_with_files = [
            (obj, list(obj.files.all())) for obj in queryset.prefetch_related("files")
        ]
        failed_files, failed_stores = _delete_vector_stores_upstream(stores_with_files)
        _warn_upstream_delete_failures(request, failed_files, failed_stores)

        # Now delete local records
        super().delete_queryset(request, queryset)


@admin.register(VectorStoreFile)
class VectorStoreFileAdmin(admin.ModelAdmin):
    """Admin panel registration for VectorStoreFile model."""

    list_display = (
        "id",
        "vector_store_link",
        "file_obj_link",
        "status",
        "usage_bytes_formatted",
        "created_at_formatted",
    )
    list_filter: ClassVar[tuple] = ("status", "vector_store__name")
    search_fields: ClassVar[tuple] = ("id", "remote_id")
    list_select_related: ClassVar[list] = ["vector_store", "file_obj"]
    readonly_fields: ClassVar[tuple] = ("id", "created_at_formatted")
    actions: ClassVar[list] = [reload_from_upstream]

    def usage_bytes_formatted(self, obj) -> str:
        from django.template.defaultfilters import filesizeformat

        return filesizeformat(obj.usage_bytes)

    usage_bytes_formatted.short_description = "Size"
    usage_bytes_formatted.admin_order_field = "usage_bytes"

    def created_at_formatted(self, obj) -> str:
        return format_unix_timestamp(obj.created_at)

    created_at_formatted.short_description = "Created At"
    created_at_formatted.admin_order_field = "created_at"

    def vector_store_link(self, obj) -> str:
        link = reverse("admin:management_vectorstore_change", args=[obj.vector_store.id])
        return format_html('<a href="{}">{}</a>', link, obj.vector_store.name)

    vector_store_link.short_description = "Vector Store"

    def file_obj_link(self, obj) -> str:
        link = reverse("admin:management_fileobject_change", args=[obj.file_obj.id])
        return format_html('<a href="{}">{}</a>', link, obj.file_obj.filename)

    file_obj_link.short_description = "File"

    def delete_model(self, request, obj):
        """Delete from upstream API before deleting local record."""
        failed_files = _delete_vector_store_files_upstream([obj])
        _warn_upstream_delete_failures(request, failed_files)

        # Now delete the local record
        super().delete_model(request, obj)

    def delete_queryset(self, request, queryset):
        """Delete from upstream API before deleting local records."""
        failed_files = _delete_vector_store_files_upstream(list(queryset))
        _warn_upstream_delete_failures(request, failed_files)

        # Now delete local records
        super().delete_queryset(request, queryset)


@admin.register(VectorStoreFileBatch)
class VectorStoreFileBatchAdmin(admin.ModelAdmin):
    """Admin panel registration for VectorStoreFileBatch model."""

    list_display: ClassVar[tuple] = (
        "id",
        "vector_store_link",
        "status",
        "file_counts_formatted",
        "created_at_formatted",
    )
    list_filter: ClassVar[tuple] = ("status", "vector_store__name")
    search_fields: ClassVar[tuple] = ("id", "remote_id")
    list_select_related: ClassVar[list] = ["vector_store"]
    readonly_fields: ClassVar[tuple] = ("id", "created_at_formatted")
    actions: ClassVar[list] = [reload_from_upstream]

    def file_counts_formatted(self, obj) -> str:
        counts = obj.file_counts or {}
        total = counts.get("total", 0)
        completed = counts.get("completed", 0)
        failed = counts.get("failed", 0)
        return f"{completed}/{total} (failed: {failed})"

    file_counts_formatted.short_description = "Progress"

    def created_at_formatted(self, obj) -> str:
        return format_unix_timestamp(obj.created_at)

    created_at_formatted.short_description = "Created At"
    created_at_formatted.admin_order_field = "created_at"

    def vector_store_link(self, obj) -> str:
        link = reverse("admin:management_vectorstore_change", args=[obj.vector_store.id])
        return format_html('<a href="{}">{}</a>', link, obj.vector_store.name)

    vector_store_link.short_description = "Vector Store"


class SnippetAdminForm(forms.ModelForm):
    order = forms.IntegerField(
        required=False,
        min_value=0,
        initial=0,
        help_text=(
            "Execution priority for plugins only: lower order runs first; ties "
            "broken by lower id. Disabled for config snippets (only one config "
            "is ever active)."
        ),
    )

    class Meta:
        model = Snippet
        fields = ("name", "type", "active", "order", "code")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        snippet_type = self.instance.type if self.instance else SnippetType.CONFIG
        if snippet_type != SnippetType.PLUGIN:
            self.fields["order"].widget.attrs["readonly"] = True
        self.fields["code"].widget.attrs.update(
            {"class": "vLargeTextField snippet-code-input", "rows": 30}
        )


TEST_CODE_EXAMPLE = """\
class Test(ConfigSnippet):
    def org_name(self, claims):
        return claims.get("org")

    def user_group(self, claims):
        return (claims.get("groups") or ["default"])[0]

    def team_names(self, claims):
        return claims.get("groups") or []

    def display_team_names(self, team_names):
        return [(name, True) for name in team_names]
"""


TEST_PAYLOAD_EXAMPLE = {"email": "you@example.com", "groups": ["E123-Students", "admins"]}


PLUGIN_DEFAULT_CODE = '''\
class MyPlugin(PluginSnippet):
    #: Normalized endpoint paths this plugin applies to (e.g. "chat/completions").
    #: Empty means the plugin runs on every endpoint.
    endpoints = []

    def before_request(self, request, token, body):
        """Optionally transform/replace the request body.

        Return the (possibly mutated) body to pass downstream, or ``None`` to
        leave it unchanged.
        """
        return None

    def after_response(self, response):
        """Non-streaming only. Return a replacement response, or ``None`` to keep unchanged."""
        return None

    def after_streaming_response(self, response):
        """Streaming wrapper only (headers/status, not content)."""
        return None
'''

PLUGIN_TEST_PAYLOAD_EXAMPLE = {
    "model": "gpt-4.1-nano",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 50,
}


PLUGIN_HOOKS = ("before_request", "after_response", "after_streaming_response")


def _format_annotation(annotation: Any) -> str:
    # ``management.plugins`` uses postponed annotations, so these are already the
    # source text; ``management.snippets`` annotations are real typing objects.
    if isinstance(annotation, str):
        return annotation
    return inspect.formatannotation(annotation).replace("typing.", "")


def _method_signature(cls: type, name: str) -> str:
    sig = inspect.signature(getattr(cls, name))
    params = []
    for param in sig.parameters.values():
        if param.annotation is inspect.Parameter.empty:
            params.append(param.name)
        else:
            params.append(f"{param.name}: {_format_annotation(param.annotation)}")
    result = f"def {name}({', '.join(params)})"
    if sig.return_annotation is not inspect.Signature.empty:
        result += f" -> {_format_annotation(sig.return_annotation)}"
    return result


def snippet_reference(cls: type, method_names: tuple[str, ...]) -> list[dict[str, str]]:
    """Signature and docstring of each overridable method of a snippet base class."""
    return [
        {"signature": _method_signature(cls, name), "doc": inspect.getdoc(getattr(cls, name)) or ""}
        for name in method_names
    ]


class _ConsoleUser:
    email = "you@example.com"


class _ConsoleRequest:
    def __init__(self) -> None:
        self.META = {"REMOTE_ADDR": "127.0.0.1"}
        self.headers = {"User-Agent": "aqueduct-plugin-console"}
        self.user = _ConsoleUser()


class _ConsoleToken:
    name = "Test Token"
    user = _ConsoleUser()


def _dump_value(value: Any, indent: int | None = None) -> str:
    """JSON-encode a console value, falling back to ``repr`` for non-serializable data."""
    try:
        return json.dumps(value, ensure_ascii=False, indent=indent)
    except (TypeError, ValueError):
        return repr(value)


def _streaming_response_desc(response: RawStreamingResponse) -> str:
    """A readable description of a streaming response's status/headers."""
    lines = [f"status: {response.status_code}"]
    headers = dict(response.headers)
    if headers:
        lines.append("headers:")
        for name, value in headers.items():
            lines.append(f"  {name}: {value}")
    else:
        lines.append("headers: (none)")
    return "\n".join(lines)


def _console_block(label: str, content: str, kind: str) -> dict[str, str]:
    return {"label": label, "content": content, "kind": kind}


@admin.register(Snippet)
class SnippetAdmin(admin.ModelAdmin):
    form = SnippetAdminForm
    list_display: ClassVar[tuple] = ("id", "name", "type", "order", "active", "updated_at")
    list_filter: ClassVar[list] = ("type", "active")
    search_fields: ClassVar[tuple] = ("name",)
    readonly_fields: ClassVar[tuple] = ("updated_at",)
    fieldsets: ClassVar[tuple] = (
        (None, {"fields": ("name", "type", "active", "order")}),
        ("Code", {"fields": ("code",), "classes": ("wide",)}),
    )
    change_form_template = "admin/management/snippet/change_form.html"

    def _is_allowed_superuser(self, user) -> bool:
        return bool(user.is_superuser)

    def has_view_permission(self, request, obj=None) -> bool:
        if not self._is_allowed_superuser(request.user):
            return False
        return super().has_view_permission(request, obj)

    def has_add_permission(self, request) -> bool:
        if not self._is_allowed_superuser(request.user):
            return False
        return super().has_add_permission(request)

    def has_change_permission(self, request, obj=None) -> bool:
        if not self._is_allowed_superuser(request.user):
            return False
        return super().has_change_permission(request, obj)

    def has_delete_permission(self, request, obj=None) -> bool:
        if not self._is_allowed_superuser(request.user):
            return False
        return super().has_delete_permission(request, obj)

    def changeform_view(
        self, request, object_id=None, form_url="", extra_context=None
    ) -> HttpResponse:
        extra_context = extra_context or {}
        extra_context["plugin_default_code"] = PLUGIN_DEFAULT_CODE
        extra_context["config_default_code"] = TEST_CODE_EXAMPLE
        extra_context["config_reference"] = snippet_reference(ConfigSnippet, CONFIG_METHODS)
        extra_context["plugin_reference"] = [
            {
                "signature": "endpoints: ClassVar[list[str]] = []",
                "doc": (
                    'Normalized endpoint paths this plugin applies to (e.g. "chat/completions").'
                    " Empty means the plugin applies to every endpoint."
                ),
            },
            *snippet_reference(PluginSnippet, PLUGIN_HOOKS),
        ]
        return super().changeform_view(request, object_id, form_url, extra_context)

    def get_urls(self) -> list[URLPattern]:
        custom_urls = [
            path(
                "config-test-console/",
                self.admin_site.admin_view(self.config_test_console_view),
                name=f"{self.opts.app_label}_{self.opts.model_name}_test_console",
            ),
            path(
                "plugin-test-console/",
                self.admin_site.admin_view(self.plugin_test_console_view),
                name=f"{self.opts.app_label}_{self.opts.model_name}_plugin_test_console",
            ),
        ]
        urls = super().get_urls()
        return custom_urls + urls

    def config_test_console_view(self, request) -> HttpResponse:
        if not self._is_allowed_superuser(request.user):
            raise PermissionDenied

        code, payload = "", ""
        results = None

        if request.method != "POST":
            code = TEST_CODE_EXAMPLE
            payload = json.dumps(TEST_PAYLOAD_EXAMPLE, indent=2)

        if request.method == "POST":
            code = request.POST.get("code", "")
            payload = request.POST.get("payload", "")
            try:
                snippet = compile_snippet(code)
            except ValidationError as e:
                self.message_user(request, f"Snippet failed to compile: {e}", messages.ERROR)
            else:
                if payload.strip():
                    try:
                        parsed = json.loads(payload)
                    except json.JSONDecodeError as e:
                        self.message_user(request, f"Invalid JSON test input: {e}", messages.ERROR)
                    else:
                        results = self._run_console(snippet, parsed)
                        self.message_user(
                            request,
                            "Compilation succeeded. Output below shows method return values (no "
                            "format validation).",
                            messages.SUCCESS,
                        )

        context = {
            **self.admin_site.each_context(request),
            "title": "Config test console",
            "code": code,
            "payload": payload,
            "results": results,
        }
        request.current_app = self.admin_site.name
        return TemplateResponse(request, "admin/management/snippet/test_console.html", context)

    @staticmethod
    def _run_console(snippet: ConfigSnippet, payload: Any) -> list[str]:
        lines = []

        for method_name in ("org_name", "user_group"):
            try:
                output = getattr(snippet, method_name)(payload)
            except Exception as e:
                lines.append(f"{method_name}(claims) raised {e!r}")
            else:
                lines.append(f"{method_name}(claims) -> {output!r}")

        try:
            team_list = snippet.team_names(payload)
        except Exception as e:
            lines.append(f"team_names(claims) raised {e!r}")
            team_list = None
        else:
            lines.append(f"team_names(claims) -> {team_list!r}")

        if not team_list:
            lines.append("display_team_names(team names) skipped: no team names")
            return lines

        try:
            mapping = snippet.display_team_names(team_list)
        except Exception as e:
            lines.append(f"display_team_names(team names) raised {e!r}")
        else:
            lines.append(f"display_team_names(team names) -> {mapping!r}")

        return lines

    def plugin_test_console_view(self, request) -> HttpResponse:
        if not self._is_allowed_superuser(request.user):
            raise PermissionDenied

        code, payload = "", ""
        results = None
        api_key = ""
        streaming = False

        if request.method != "POST":
            code = PLUGIN_DEFAULT_CODE
            payload = json.dumps(PLUGIN_TEST_PAYLOAD_EXAMPLE, indent=2)

        if request.method == "POST":
            code = request.POST.get("code", "")
            payload = request.POST.get("payload", "")
            api_key = request.POST.get("api", "")
            streaming = request.POST.get("mode", "") == "streaming"
            try:
                cls = compile_plugin_class(code)
            except ValidationError as e:
                self.message_user(request, f"Plugin failed to compile: {e}", messages.ERROR)
            else:
                if payload.strip():
                    try:
                        parsed = json.loads(payload)
                    except json.JSONDecodeError as e:
                        self.message_user(request, f"Invalid JSON test input: {e}", messages.ERROR)
                    else:
                        if streaming and not self._endpoint_supports_streaming(api_key):
                            self.message_user(
                                request,
                                f"Endpoint '{api_key or '(none)'}' does not support streaming.",
                                messages.ERROR,
                            )
                        elif streaming:
                            results = self._run_plugin_console_streaming(cls, parsed)
                            self.message_user(
                                request,
                                "Plugin compiled and ran (streaming). Output below.",
                                messages.SUCCESS,
                            )
                        else:
                            results = self._run_plugin_console(cls, parsed)
                            self.message_user(
                                request, "Plugin compiled and ran. Output below.", messages.SUCCESS
                            )

        context = {
            **self.admin_site.each_context(request),
            "title": "Plugin test console",
            "code": code,
            "payload": payload,
            "results": results,
            "api_list": build_api_examples(),
            "selected_api": api_key,
        }
        request.current_app = self.admin_site.name
        return TemplateResponse(
            request, "admin/management/snippet/plugin_test_console.html", context
        )

    @staticmethod
    def _run_plugin_console(plugin_cls: type[PluginSnippet], body: Any) -> list[dict[str, str]]:
        """Run a plugin's hooks against a test payload using simple stand-ins."""
        blocks: list[dict[str, str]] = []
        plugin = plugin_cls()
        request = _ConsoleRequest()
        token = _ConsoleToken()

        if not isinstance(body, dict):
            blocks.append(
                _console_block(
                    "before_request skipped: test input must be a JSON object, "
                    f"got {type(body).__name__}",
                    "",
                    "note",
                )
            )
            return blocks

        blocks.append(_console_block("Before request", _dump_value(body, 2), "json"))
        try:
            result = plugin.before_request(request, token, body)
        except Exception as e:
            blocks.append(_console_block(f"before_request raised {e!r}", "", "note"))
        else:
            if result is not None:
                body = result
                blocks.append(
                    _console_block("before_request returned a transformed body", "", "note")
                )
            else:
                blocks.append(_console_block("before_request ran; body unchanged", "", "note"))
            blocks.append(_console_block("After request", _dump_value(body, 2), "json"))

        response = RawJsonResponse({"id": "chatcmpl-test", "choices": [], "usage": {}})
        blocks.append(_console_block("Before response", _dump_value(response.data, 2), "json"))
        try:
            result = plugin.after_response(response)
        except Exception as e:
            blocks.append(_console_block(f"after_response raised {e!r}", "", "note"))
        else:
            if result is not None:
                response = result
                blocks.append(
                    _console_block("after_response returned a replacement response", "", "note")
                )
            else:
                blocks.append(_console_block("after_response ran; response unchanged", "", "note"))
            blocks.append(
                _console_block(
                    "After response", _dump_value(getattr(response, "data", response), 2), "json"
                )
            )

        return blocks

    @staticmethod
    def _endpoint_supports_streaming(api_key: str) -> bool:
        """Whether the selected endpoint exposes a streaming response example."""
        for entry in build_api_examples():
            if entry["key"] == api_key:
                return any(ex["kind"] == "streaming" for ex in entry["response_examples"])
        return False

    @staticmethod
    def _console_streaming_response() -> RawStreamingResponse:
        """A minimal streaming response stand-in for the test console.

        Only headers/status are exercised (``after_streaming_response`` does not
        touch content), so the body is a tiny fake SSE stream. The response is
        never iterated in the console, so no ``request_log`` is needed.
        """

        async def _chunks() -> AsyncGenerator[bytes, None]:
            yield b'data: {"id": "chatcmpl-test", "choices": [], "usage": {}}\n\n'
            yield b"data: [DONE]\n\n"

        return RawStreamingResponse(_chunks(), None)

    @staticmethod
    def _run_plugin_console_streaming(
        plugin_cls: type[PluginSnippet], body: Any
    ) -> list[dict[str, str]]:
        """Run a plugin's streaming hooks against a test payload using simple stand-ins."""
        blocks: list[dict[str, str]] = []
        plugin = plugin_cls()
        request = _ConsoleRequest()
        token = _ConsoleToken()

        if not isinstance(body, dict):
            blocks.append(
                _console_block(
                    "before_request skipped: test input must be a JSON object, "
                    f"got {type(body).__name__}",
                    "",
                    "note",
                )
            )
            return blocks

        blocks.append(_console_block("Before request", _dump_value(body, 2), "json"))
        try:
            result = plugin.before_request(request, token, body)
        except Exception as e:
            blocks.append(_console_block(f"before_request raised {e!r}", "", "note"))
        else:
            if result is not None:
                body = result
                blocks.append(
                    _console_block("before_request returned a transformed body", "", "note")
                )
            else:
                blocks.append(_console_block("before_request ran; body unchanged", "", "note"))
            blocks.append(_console_block("After request", _dump_value(body, 2), "json"))

        response = SnippetAdmin._console_streaming_response()
        blocks.append(
            _console_block(
                "Before response (streaming)", _streaming_response_desc(response), "stream"
            )
        )
        try:
            result = plugin.after_streaming_response(response)
        except Exception as e:
            blocks.append(_console_block(f"after_streaming_response raised {e!r}", "", "note"))
        else:
            if result is not None:
                response = result
                blocks.append(
                    _console_block(
                        "after_streaming_response returned a replacement response", "", "note"
                    )
                )
            else:
                blocks.append(
                    _console_block("after_streaming_response ran; response unchanged", "", "note")
                )
            blocks.append(
                _console_block(
                    "After response (streaming)", _streaming_response_desc(response), "stream"
                )
            )

        return blocks
