---
title: Admin
parent: User Guide
nav_order: 8
---

# Admin

{: .no_toc }

## Table of contents

{: .no_toc .text-delta }

1. TOC
   {:toc}

---

The Admin Panel is the Django Admin interface for the Aqueduct Gateway. It
provides direct access to database objects and is used for advanced
administrative actions, such as creating endpoints and models or managing user
privileges.

![Admin Panel](../assets/user_guide/admin_panel.png)

## Configuration Snippets

Runtime OIDC/auth configuration is provided by a **config snippet** — a Python
class stored in the database, editable at runtime by **superusers**. Snippet
code subclasses the auto-injected `ConfigSnippet` base class (no import needed)
and overrides only the methods you need:

```python
class MyConfig(ConfigSnippet):
    def org_name(self, claims):
        # Optional: extract the organization name from OIDC claims.
        # None fails closed (no org => no login). Default: "default".
        groups = claims.get("groups") or []
        return groups[0] if groups else None

    def team_names(self, claims):
        # Optional: extract raw team (group) names from OIDC claims.
        groups = claims.get("groups") or []
        return [g for g in groups if g.startswith("E")]

    def display_team_names(self, team_names):
        # Optional: map each raw group name to (display_team_name, team_name).
        # Example: "E123-Students" -> ("E123", "E123-Students")
        return [(t.split("-", 1)[0], t) for t in team_names]

    def user_group(self, claims):
        # Optional: return "admin" / "org-admin" / "user" from claims.
        # "admin" sets is_staff/is_superuser. Default: "user".
        return "user"

    def access_rules(self, claims) -> AccessRules | None:
        # Optional: set per-user model and MCP allow/deny rules by resource config_id.
        # Return None to leave existing IdP rules untouched; {} removes all IdP rules.
        roles = claims.get("roles") or []
        if "gpu-users" in roles:
            return {"allow": {"models": ["llama-70b"], "mcp": ["internal-docs"]}}
        return {}
```

`ConfigSnippet` and `AccessRules` are both auto-injected into snippet code.
The five methods, signatures, and failure behavior:

| Method               | Signature                                      | Failure behavior                                       |
|----------------------|------------------------------------------------|--------------------------------------------------------|
| `org_name`           | `(claims) -> str \| None`                      | fail closed (`None` ⇒ no login)                        |
| `team_names`         | `(claims) -> list[str]`                        | fail open (`[]`)                                       |
| `display_team_names` | `(team_names) -> list[(str, str)]`             | identity mapping (names unchanged)                     |
| `user_group`         | `(claims) -> "admin" \| "org-admin" \| "user"` | fail open (`"user"`)                                   |
| `access_rules`       | `(claims) -> AccessRules \| None`              | preserve existing IdP rules (`None` leaves unchanged)  |

At most one `config` snippet may be active at a time. Without one, the defaults
apply: org `"default"`, no teams, and the `user` role. A snippet must be valid
Python, with correct method signatures and a class inheriting from
`ConfigSnippet`; the admin form rejects anything else. Snippet changes take
effect on the next login — editing or running the snippet in the test console
recompiles it.

### Auto-admin via `ADMIN_GROUP`

Set the `ADMIN_GROUP` environment variable to the name of a group whose
members should automatically become admins (the `admin` role, plus `is_staff` +
`is_superuser`) on login — e.g. `ADMIN_GROUP=default`. Leave `ADMIN_GROUP` empty (default) to
disable this. It only applies when OAuth group management is enabled (see
`ENABLE_OAUTH_GROUP_MANAGEMENT`).

> **Security:** a snippet is arbitrary Python executed on the server, so editing
> is **superuser-only** and there is **no sandboxing**. The **test console** lets
> you run a snippet against a sample input before saving (also superuser-only).

### Auto-admin via `ADMIN_SUPERUSER_EMAILS`

Set the `ADMIN_SUPERUSER_EMAILS` environment variable to a comma-separated list
of emails that always get `is_staff` + `is_superuser` (Django Admin access) on
login, regardless of their group. Leave it empty (default) to disable this.

This does **not** give them the `admin` role in the Aqueduct UI: their role
stays what `user_group(claims)` returns (`user` by default), so they can't, for
example, create service accounts or appoint team admins unless they are a team
admin or org admin. To make someone a platform admin, put them in the
`ADMIN_GROUP` or return `"admin"` from the snippet's `user_group`, e.g. for an
OAuth group:

```python
class MyConfig(ConfigSnippet):
    def user_group(self, claims):
        groups = claims.get("groups") or []
        if "aqueduct-admin" in groups:
            return "admin"
        return "user"
```

This is the bootstrap mechanism for the first admins: list the emails of the
users who should be able to manage snippets. On login they become superusers,
and any superuser may use the Snippet admin (editing and the test console).

## Managing User Permissions

Admins can manage the permissions of other users through the Django Admin
interface. User permissions are controlled using Django's built-in groups. The
main groups used in Aqueduct are:

- `user`
- `org-admin`
- `admin`

To grant a user admin privileges, you must assign them to the `admin` group and
ensure that both the "staff" and "superuser" flags are set to `True` in the
Django Admin. If you wish to promote a user to `org-admin`, change their group
from `user` to `org-admin` and remove the `user` group from their group list.

When users log in via OIDC, their group and staff/superuser flags are re-derived
from the active config snippet's `user_group(claims)`, so manual admin edits may
be overwritten on next login unless the snippet keeps them in an admin group.

**Team admins** are managed differently: they are assigned through a many-to-many
relationship between users and teams, which is handled in the Aqueduct UI. For
more information, see the [Teams page](teams.md#team-detail-view).

## OAuth Team Management

OAuth team management automatically syncs user team memberships based on OAuth
groups at login. When enabled, users are added to teams corresponding to their
OAuth groups, and teams can be created automatically.

### Configuration

| Setting                         | Purpose                                                                                                                                                                                                                                                                                |
|---------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ENABLE_OAUTH_GROUP_MANAGEMENT` | Master switch - when `False`, no team sync happens on login                                                                                                                                                                                                                            |
| `ENABLE_OAUTH_GROUP_CREATION`   | When `True`, teams are auto-created from OAuth groups; when `False`, users only join existing teams                                                                                                                                                                                    |
| `ENABLE_OAUTH_GROUP_REMOVAL`    | Controls removal from **non-OAuth** teams only. When `True` (default), users are removed from all teams not in their OAuth groups. When `False`, users stay in manually created teams but are **always** removed from OAuth-managed teams when they lose the corresponding OAuth group |

The team-name mapping logic is provided by the active **config snippet's**
`team_names` / `display_team_names` methods (see
[Configuration Snippets](#configuration-snippets)).

### Admin Panel

The Teams admin view shows OAuth management status:

- **"OAuth Managed" column** - Shows "Yes" for OAuth-managed teams
- **Filter** - Filter by `oauth_group_name` to show only OAuth-managed teams
- **Read-only fields** - Team name, organization, and OAuth group name are read-only for
  OAuth-managed teams
- **Member management** - Inline member editing is disabled for OAuth-managed teams (sync happens at
  login)
- **Help text** - OAuth-managed teams display a notice explaining how to update team names via the
  sync command

Rate limits and descriptions remain editable for OAuth-managed teams.

### Syncing Team Names

When you change the `display_team_names` logic in the active config snippet,
you can update existing team names using the admin action:

1. Navigate to **Admin → Management → Teams**
2. Select the teams you want to sync (or select all)
3. From the **Action** dropdown, select **"Sync OAuth team names"**
4. Click **Go**

The action will:

1. Read the stored `oauth_group_name` for each selected OAuth-managed team
2. Re-apply the current `display_team_names` mapping from the active config snippet
3. Update team names based on the mapping result
4. Skip teams with name collisions or unchanged names
5. Never affect manually created teams (those with empty `oauth_group_name`)
6. Show a warning if any teams would be deleted (deletion requires using the command-line)

> **Note:** Team deletion is not performed via the admin action for safety. If the mapping returns
> nothing for a team (indicating it should be deleted), you'll see a warning message. To delete teams,
> use the command-line or delete them manually in the admin.

## Managing Organizations

As an admin, you can assign yourself or other users to different organizations
within the admin panel. This is useful if you need to administer multiple
organizations. Organization assignments are managed within the user model in
the admin interface, where the organization is presented as part or the user
profile.

> **Note:** Organization assignments made in the admin panel may be overwritten
> on the user's next login, as user data is updated during authentication.

![Admin Panel User Orgs](../assets/user_guide/admin_user_org.png)

## Managing User Limits

You can set request usage limits for individual users or for their API tokens
in the Django Admin. The Token, UserProfile, Team, and Org models each expose the
same limit fields: requests per minute, input and output tokens per minute, and the
maximum number of parallel (concurrent) requests. Hourly and daily rate limits are
then derived from the per-minute values using the configured multipliers.

Limits are resolved from the most specific level down: a token's own limits take
precedence, fall back to its Team (for service-account tokens) or UserProfile (for
user tokens), then to the Org, and finally to the global defaults. Leave a field
blank to fall back to the next level. These settings are not available in the
main UI and must be configured through the Django Admin interface.

## Managing Per-Model Limits

There are certain limits configured per-model. These settings live in the router
config file (the YAML referenced by `LITELLM_ROUTER_CONFIG_FILE_PATH`), under each
model's `model_info`. Each model is configured once, with a required, unique
`model_info.id`: its stable ID, linking it to its approval and access rules (see
[Model and MCP Server Access](#model-and-mcp-server-access)). Keep the ID when
renaming the model.

- **`request_limit_multiplier`** — how expensive a request to this model is against
  the token's request limit. The default is `1.0`, so each request uses one unit of
  the per-minute budget. A value above `1` (e.g. `2`) lets the model consume **more**
  budget — each request only uses `1/multiplier` of it — while a value below `1`
  makes it cost **more** budget per request. Blocked requests show the effective
  limit scaled by this factor (e.g. "6 requests per minute" for a limit of 3 and a
  multiplier of 2).

- **`rpm`** — a positive integer limiting requests per UTC minute for this public
  model, shared across aliases, configured deployment IDs, tokens and gateway
  replicas. Omitted means no model RPM ceiling. Deployments with the same public
  name must configure the same value. Each admitted request counts once, including
  upstream failures and interrupted streams; SDK retries do not count separately.
  Exhausted budgets return 429 with `Retry-After`; shared-cache errors return 500.
  The Django cache must use shared Redis/Valkey with atomic increments. Legacy
  router/deployment `rpm` fields are rejected; use `model_info.rpm` instead.
  This is independent of token rate limits and concurrent in-flight requests.

- **`max_parallel_requests`** — the maximum number of requests that can run at the
  same time for this model. Anything beyond it gets a 429. If a model doesn't set
  this, the router's global `default_max_parallel_requests` applies; if that's also unset,
  the gateway uses `AQUEDUCT_DEFAULT_MODEL_CONCURRENT_REQUESTS_LIMIT` (default `10`).
  This limit is shared by all requests to the same model, including across aliases
  and tokens.

## Model and MCP Server Access

Every model and MCP server in the connection files has an access record in the
Admin Panel, under **Models** and **MCP servers**. The connection files define how
to reach a resource; the record holds whether it is approved and who may use it.

### Approving resources

The [startup sync](../deployment.md#resource-sync) creates a record for each
model and MCP server it finds. New resources, including every resource on the
first import, are **not approved**: nobody can use or see them until an admin
approves them, either by ticking **Approved** on the record or with the
**Approve selected resources** action in the list. **Revoke approval** blocks a
resource for everyone without losing its rules.

The **Status** column shows whether each resource is *Available*, *Awaiting
approval*, or *Missing from connection files*. A missing resource is unavailable
but keeps its approval and rules; they apply again when a model or MCP server
with the same ID returns.

On the website's **Models** and **MCP Servers** pages, admins see the same lists
as everyone else, plus an alert naming the resources awaiting approval, each
linked to its record in the admin panel.

### Allow and deny rules

Each resource has one **Everyone (\*)** rule, `allow` by default, and any number
of explicit rules that allow or deny one org, team, user or token. To restrict
a resource to a few groups, set **Everyone (\*)** to `deny` and add `allow` rules
for them; to block a few groups, keep `allow` and add `deny` rules.

The first matching rule wins, from the most specific subject to the broadest:

- **Personal tokens:** token → user → org → \*
- **Service-account tokens:** token → team → org → \*
- **Website lists** (Models and MCP Servers pages): user → org → \*

For example, a model can be denied for an org and allowed for one of its
teams: that team's service accounts can use it, while other members of the
org cannot. Team rules do not apply to personal tokens, and user rules do not
apply to service-account tokens.

Unapproved and missing resources are blocked regardless of rules. Blocked
resources are hidden from model and MCP server lists, and direct API requests
for them return 404. Changes apply to the next request; running requests
continue.

### Editing rules

Rules can be edited from either side; both pages show the same rules:

- **On a model or MCP server:** the **Rules** table lists its rules in the order
  they are checked, token rules first, and ends with **Everyone (\*)**. To add a
  rule, click **Add another rule**, choose what it **Applies to** (token, user,
  team or org), pick that token, user, team or org, and choose **Allow** or
  **Deny**.
- **On an org, team, user or token:** the **Model access rules** and **MCP
  server access rules** tables list the rules for it. To add one, pick the model
  or MCP server in its table and choose **Allow** or **Deny**. The lists mark
  models and MCP servers that are awaiting approval or missing from the
  connection files. The tables appear once the org, team, user or token is saved.

Each org, team, user or token has at most one rule per resource.

The **Rules** column of the **Models** and **MCP servers** lists summarizes each
resource's rules in the order they are checked, for example
`deny user someone@example.com; allow org E060; * deny`. Rules synced from OIDC
claims are suffixed with `(IdP)`.

### Rules from OIDC claims

You can manage per-user model and MCP server rules from OIDC claims by overriding
`access_rules(self, claims)` on the active config snippet (see
[Configuration Snippets](#configuration-snippets)). Return a dictionary of
resource `config_id`s (the `model_info.id` or MCP server `id` from the connection
files):

```python
class MyConfig(ConfigSnippet):
    def access_rules(self, claims) -> AccessRules | None:
        roles = claims.get("roles") or []
        if "gpu-users" in roles:
            return {"allow": {"models": ["llama-70b"], "mcp": ["internal-docs"]}}
        return {}
```

- **Sync timing:** rules sync on every OIDC login (user creation and update) and
  do not require `ENABLE_OAUTH_GROUP_MANAGEMENT`. Returning `None` leaves
  existing IdP rules unchanged; returning `{}` removes all IdP rules for that
  user. Errors or malformed return values are logged and leave existing IdP rules
  unchanged.
- **Reconciliation and conflicts:** rules created from claims are stored as user
  rules with source `IdP`. On each login, new rules are added, changed effects
  are updated, and IdP rules no longer returned are removed. If the same resource
  ID appears in both `allow` and `deny`, `deny` wins. If an admin-managed user
  rule already exists for the same resource, the admin rule takes precedence and
  is never overwritten or deleted. Unknown resource IDs are skipped and logged.
- **Precedence and enforcement:** IdP rules behave identically to user rules in
  access checks (`token → user → org → *` for personal tokens, `user → org → *`
  on website lists). Unapproved and missing resources remain blocked, and
  service-account tokens do not check user rules.
- **Admin visibility:** in the Admin Panel (on both model/MCP server pages and
  user pages), each rule displays its **Source** (`Admin` or `IdP`), and
  IdP-managed rules are read-only.
- **Revocation lag:** changes to claims in the identity provider apply when the
  user next logs in via OIDC; existing API tokens continue using the previously
  synced rules until then.

### Checking a token's access

Open a token in the Admin Panel and click **Check model & MCP access**. The page
lists every model and MCP server with whether the token can use it and why:
the rule that decided, or the reason the resource is unavailable.

## MCP Server Configuration

MCP servers are configured through a JSON file referenced in `settings.py` via
`MCP_CONFIG_FILE_PATH` (defaults to "mcp.json"). If the file does not exist, no
MCP servers are configured. Each server configuration includes:

- **id**: Required, unique stable ID linking the server to its approval and access
  rules. Keep it when renaming the server.
- **type**: Transport type (e.g., "streamable-http")
- **url**: Server endpoint URL
- **description**: Server description
- **tags**: Categories for organization

**Example configuration**:

```json
{
  "mcpServers": {
    "test-server": {
      "id": "test-server",
      "type": "streamable-http",
      "url": "http://localhost:3001/mcp",
      "description": "For Streamable HTTP connections",
      "tags": [
        "development",
        "testing"
      ]
    }
  }
}
```
