---
title: Deployment
nav_order: 4
has_children: true
---

# Deployment

> **TODO:**
> This guide will cover deploying Aqueduct in production using Helm on Kubernetes.
>
> **Planned topics:**
> - Writing and using a Helm chart for Aqueduct
> - Required configuration (secrets, settings.py for orgs etc.)
> - Authentication (OIDC/Dex) configuration
> - Reverse proxy and HTTPS setup

## Horizontal scaling

- [Roll out horizontal scaling](horizontal-scaling-rollout.md): legacy Beat transition, staging
  validation, load measurements, promotion and recovery.

Production web replicas remain **1** until two-replica staging validation passes. Staging evidence
and measurements are currently **pending / not run**; this is not an end-to-end HA or slowdown-fix claim.

### Web pod termination

When a web pod terminates (rolling update, node drain, scale-down), Kubernetes sends SIGTERM to
the container and removes the pod from the Service endpoints at the same time. daphne stops
listening immediately, while the ingress controller or gateway may still route to the pod for a
moment; those requests fail with 503. `web.preStopSleepSeconds` (default `5`) delays SIGTERM so
the endpoint removal propagates first. Raise it if your load balancer picks up endpoint changes
slowly; `0` removes the hook. Requests still in flight when daphne stops, such as long streams,
are interrupted either way.
## Additional trusted certificate authorities

Use `trustedCa` to append public certificates from one externally managed Secret to the CA bundle used by
compatible application clients. Create the Secret in the same namespace as Aqueduct, keep it outside this Helm
release, and select exactly one key containing a public PEM bundle. Do not put private keys or other secret
material in that bundle.

```yaml
trustedCa:
  existingSecret: additional-ca
  existingSecretKey: root-ca-bundle.pem
```

An empty `trustedCa.existingSecret` disables the feature; there is no separate enabled flag. Whoever can write
the selected Secret controls this additional trust boundary, so restrict write access accordingly.

### Bundle assembly and startup failures

Every web, Celery worker and Celery Beat pod runs `install-trusted-ca` before its migration init container.
That container uses the application image, so a custom image must provide Python and `certifi`. It reads
`certifi`'s bundle and writes that bundle, a newline, and the selected source bytes to an `emptyDir`. It appends
the additional certificates; it does not replace the `certifi` bundle. Only the install container mounts the
source Secret, read-only. The volume projects only the selected key to the fixed file name
`root-ca-bundle.pem`.

Application and migration containers mount only the assembled bundle directory, read-only, at
`/etc/aqueduct/ca-certificates`. They do not mount the source Secret. Their shared environment includes exactly
one `REQUESTS_CA_BUNDLE` and one `SSL_CERT_FILE`, both set to
`/etc/aqueduct/ca-certificates/ca-certificates.crt`. The web `collectstatic` container receives neither these
variables nor either CA mount.

The install container rejects a source whose trimmed content is empty or which lacks the exact text
`-----BEGIN CERTIFICATE-----`. This is only an empty/marker guard: it does not parse PEM or prove certificate
validity, expiry, hostname matching, chain construction, or even that text after the marker is valid base64.
Marker text followed by garbage is accepted by design. An empty or marker-free source makes the install init
container exit nonzero, blocking migration and application startup. Garbage that passes the marker guard can
still make later TLS use fail.

A missing Secret or selected key instead fails at the Kubernetes volume mount, before the install container can
run. `kubectl describe pod <pod> -n <namespace>` typically reports `MountVolume.SetUp failed` and either a
missing Secret or a missing key in the event text. The chart performs no Secret lookup and has no optional mount
fallback.

### Remove manual CA environment entries before enabling `trustedCa`

When `trustedCa` is enabled, explicit `REQUESTS_CA_BUNDLE` or `SSL_CERT_FILE` entries conflict with the managed
values. Before enabling `trustedCa`, remove both names from all of these values lists:

- `env`
- `web.extraEnv`
- `celery.workerExtraEnv`
- `celery.beatExtraEnv`
- `migrate.extraEnv`

Both literal `value` and `valueFrom` forms are rejected, even when a literal value already equals the managed
path. For example, delete entries like these rather than carrying them into the upgrade:

```yaml
- name: REQUESTS_CA_BUNDLE
  value: /etc/aqueduct/ca-certificates/ca-certificates.crt
- name: SSL_CERT_FILE
  value: /etc/aqueduct/ca-certificates/ca-certificates.crt
```

The render error names the values path, the variable, and `trustedCa`, so the old entry can be removed without
guessing which role caused the conflict. With the feature disabled, custom CA variables retain their previous
behavior wherever those entries were already allowed.

To disable the feature, set the Secret name explicitly to empty:

```yaml
trustedCa:
  existingSecret: ""
```

This explicit value matters with `helm upgrade --reuse-values`, which otherwise retains the previously
configured Secret name.

### Secret changes and revocation

The bundle is assembled only when a pod starts. Changing only the Secret's data does not change a pod template
and does not restart or rebuild existing pods. After such a rotation or revocation, restart all three
Deployments:

```bash
kubectl rollout restart -n <namespace> \
  deployment/<release> deployment/<release>-celery-worker deployment/<release>-celery-beat
```

Changing `trustedCa.existingSecret` or `existingSecretKey` does change the pod templates and therefore triggers
normal Deployment rollouts. The chart has no cluster lookup or content-based auto-rollout. Revocation is not
immediate: an existing pod keeps its assembled copy until restarted, and restarting trust configuration does
not interrupt already established TLS sessions.

### Client coverage and staging validation

`requests` respects `REQUESTS_CA_BUNDLE` when environment trust has not been overridden. Suitable Python SSL
clients, and `httpx` with environment trust enabled, honor `SSL_CERT_FILE`. This is not a universal TLS setting.
In particular, it does not configure libpq/PostgreSQL TLS, Tika, Valkey, custom SSL contexts, clients using
`trust_env=false`, or non-Python trust stores.

Validate the complete client path in staging before relying on it:

- run with the chart's UID 1000 and confirm source readability and output-directory writes;
- check missing Secret, missing key, empty content and marker-free content failure behavior;
- make a real TLS connection to a test service signed by the intended private CA using the actual client;
- rotate public content and verify that restarting all three Deployments loads the new bundle;
- test revoked or otherwise invalid certificates without treating the marker guard as certificate validation.

Rendering and local payload tests do not establish live Kubernetes mount behavior, third-party client
compatibility, or a successful private-CA handshake.

## Access key expiration

Set `MAX_ACCESS_KEY_EXPIRATION_DAYS` to a positive integer to limit the expiration
of user and service-account keys. The default, `-1`, imposes no maximum. The key
forms show the maximum expiration and reject an explicit date later than the
current time plus the configured number of days. Leaving the expiration empty uses
the maximum. Programmatic saves with no expiration or a later expiration are still
capped at the maximum; earlier expirations are preserved.

Run `python manage.py migrate` with the new setting whenever enabling or reducing
the limit. This shortens existing keys with no expiration or an expiration beyond
the new deadline; it does not extend earlier expirations. The Helm chart and
Docker Compose run migrations during deployment. All application and migration
processes must use the same setting. In Helm, set it under the shared `env` list,
not `web.extraEnv`, so the migration container receives it too. A restart without
running migrations does not update existing keys. Increasing or disabling the limit
does not restore previously shortened expirations; already-expired keys are never
reactivated by reconciliation.

## Resource sync

Models and MCP servers are defined in the connection files: the router config
(`LITELLM_ROUTER_CONFIG_FILE_PATH`) and the MCP config (`MCP_CONFIG_FILE_PATH`).
Each needs a unique, stable ID, `model_info.id` for a model and `id` for an MCP
server, and each model is configured once. The ID links the resource to its
approval and access rules in the database, so keep it when renaming the resource.

`python manage.py sync_resources` links the files to those records. Run it after
migrations and before serving traffic, and again after changing a connection
file, since the application reads the files only at startup. The Helm chart's
migration init containers and the Docker Compose `migrate` service run it for
you. The sync:

- creates a record for each new resource, **unapproved**: approve it in the
  [Admin Panel](user-guide/admin.md#model-and-mcp-server-access) before anyone can
  use it;
- updates the name of a resource whose ID is unchanged, keeping its approval and
  rules;
- marks resources that are no longer configured as missing. They are unavailable
  but keep their approval and rules, which apply again if the ID returns.

The sync fails, and blocks startup, if a connection file cannot be read or a
model or MCP server lacks a unique ID. A missing MCP config file means no MCP
servers are configured, in the sync and at runtime; the sync logs a warning and
continues.

## Custom themes

On the management UI's Settings page, each person picks a light theme, a dark theme, and
whether to follow the device or stay light or dark; the sun and moon button switches between
the two picks. Beside Light and Dark, it offers Wireframe, Nord, Cupcake, Riso and High contrast light as
light themes and Black, Night, Synthwave, Phosphor and High contrast dark as dark ones, each in the same place
as its light counterpart, from `management/builtin_themes/`: daisyUI's themes, with
a calmer primary color in Cupcake, Night and Nord, and calmer colors overall in Synthwave; Riso, a risograph
print, Phosphor, a green-phosphor terminal, and the two high contrast themes are Aqueduct's own. To offer more, set
`THEMES_DIR` to a directory of CSS files; in Helm, set `themes` to a map of file name to
CSS instead. A file named like a built-in theme replaces it. The app reads the files once, so restart it after changing them; Helm
restarts the web pods when `themes` changes.

When a device asks for more contrast (`prefers-contrast: more`, such as macOS's Increase contrast), the page
shows `high-contrast-light` or `high-contrast-dark` in place of the theme picked for that scheme, as long as
that theme is offered. A file of your own named like one of them replaces it here too.

`BUILTIN_LIGHT_THEMES` and `BUILTIN_DARK_THEMES` name the built-in themes Settings offers,
comma-separated and in order: the Nth light theme sits beside the Nth dark one. Unset, they
offer all ten in the order above; set to an empty string, none. Light and Dark are always
offered, and your own themes follow the built-in ones in file name order. In Helm, set
`builtinLightThemes` and `builtinDarkThemes` to lists.

`DEFAULT_LIGHT_THEME` and `DEFAULT_DARK_THEME` name the theme each scheme shows to people who
have not picked one, or whose pick is no longer offered: any offered theme of that scheme,
built-in or your own. Unset, it is Light or Dark. In Helm, set `defaultLightTheme` and
`defaultDarkTheme`. A theme someone picked stays picked.

A name in these settings that is not an offered theme of the right scheme is ignored and logged
at `ERROR`.

A file `<id>.css` becomes the theme `<id>`, labelled with its name, capitalized, with `-`
and `_` read as spaces. The id may hold letters, digits, `-` and `_`, and cannot be `system`, `light` or
`dark`. The file holds one `[data-theme="<id>"]` rule, without `html` in front, so the
Settings page can preview it. The rule declares `color-scheme: light` or `dark`, which makes it a light or dark theme;
it starts from that scheme's variables and sets only the ones it changes:

```css
[data-theme="aqueduct"] {
  color-scheme: light;
  --color-primary: #006699;
  --color-primary-content: #ffffff;
  --radius-box: .25rem;
  --radius-field: .25rem;
  --aq-btn-radius: .25rem;
}
```

A theme may set colors, radii and effects:

- daisyUI's colors: `--color-base-100`, `-200`, `-300` and `--color-base-content`, and
  `--color-primary`, `secondary`, `accent`, `neutral`, `info`, `success`, `warning` and
  `error`, each with its `-content` color.
- Aqueduct's colors: `--aq-muted` for secondary text; `--aq-link`, `--aq-ok`, `--aq-warn`
  and `--aq-err` for the primary, success, warning and error colors as text, which a theme
  whose colors are light fills darkens; `--aq-band`, `--aq-band-content`, `--aq-band-muted` and `--aq-band-link` for the
  footer, and for the charts `--viz-in`, `--viz-track`, `--tok-cached`,
  `--tok-new` and `--tok-out`.
- Radii: `--radius-box` for cards, `--radius-field` for inputs and small panels,
  `--radius-selector` for checkboxes and toggles, and `--aq-btn-radius` for buttons
  (`9999px` by default, a pill).
- Effects: daisyUI's `--border` for the width of borders (`1px` by default), and, off by default,
  `--depth` (`0` or `1`) for shading on buttons and inputs and `--noise` (`0` or `1`) for grain on
  buttons and badges; and Aqueduct's, also off by default: `--aq-texture`, a background image laid over the whole page, text included, so keep it
  faint; `--aq-texture-position`, `fixed` to keep the texture on the screen (Phosphor's scanlines) or
  `absolute` to scroll it with the page (Riso's paper); `--aq-card-shadow`, a `box-shadow` for cards; and `--aq-glow`, a `text-shadow` for all text.
  Riso and Phosphor use each of them. A theme's file cannot contain `</`, so write `<` in a
  `data:` URL as `%3C`.

`management/static/css/aqueduct-theme.css` holds the light and dark values. The built-in
daisyUI themes show how to set Aqueduct's colors from a theme's own, keeping text at 4.5:1
contrast. A file that
breaks a rule is left out and logged at `ERROR`. Each choice is kept in the viewer's browser.

## Database

The chart ships one PostgreSQL backend, the **CloudNativePG cluster**
(`cnpg.enabled`, default `true`). It requires the
[CNPG operator](https://cloudnative-pg.io/) to be installed in the cluster.

### Where the app connects

The app's PostgreSQL connection is fully configurable under `database:` in
`values.yaml` (`host`, `port`, `name`, `username`, `password` /
`existingSecret`). When these are left blank, the chart auto-derives the CNPG
connection: the `<release>-postgres-rw` service, database/user `aqueduct`, and
the password from the operator-created `<cluster>-app` Secret. Set
`database.host` (and credentials) explicitly to point the app at an external
PostgreSQL instance instead. If CNPG is disabled, also set `database.name`,
`database.username`, and either `database.password` or `database.existingSecret`.

### Migrating from an external PostgreSQL instance

CNPG can clone an existing PostgreSQL instance into a new cluster at creation
time via `bootstrap.pg_basebackup`, so no separate dump/restore job is needed.
Enable it with `cnpg.bootstrapFromExternal.enabled: true` and point
`cnpg.bootstrapFromExternal.connection` at the source (`host` is required):

```yaml
cnpg:
  enabled: true
  bootstrapFromExternal:
    enabled: true
    connection:
      host: "<postgres-host>"    # required
      # The pg_basebackup source user needs REPLICATION privilege — use the
      # `postgres` superuser and its password.
      username: postgres
      password: "<postgres-password>"   # or existingSecret + secretKeys.password
```

> **Prerequisites on the source instance:** `wal_level >= replica`
> (PostgreSQL default), a `pg_hba.conf` `replication` rule allowing connections
> from the CNPG pod, and a user with `REPLICATION` privilege (the `postgres`
> superuser works). `pg_basebackup` only runs on first creation — the CNPG
> `Cluster` resource must not already exist.

Runbook:

1. Stop writes to the source before cloning and keep them stopped until cutover;
   `pg_basebackup` does not continuously replicate subsequent changes. Deploy
   with `bootstrapFromExternal.enabled: true` and `database.host` pointing at
   the source.
2. Wait for the CNPG cluster to become ready:
   `kubectl get cluster -n <ns>` (`READY 1`, `STATUS: Cluster in healthy state`).
3. Cut over by pointing the app at CNPG (a `helm upgrade` is enough; no DB
   change needed because the clone has the same users/databases):
   ```yaml
   database:
     host: "<release>-postgres-rw"      # CNPG read-write service
   ```
4. Verify the app works, then disable the clone job:
   ```yaml
   cnpg:
     bootstrapFromExternal:
       enabled: false    # no longer needed after first creation
   ```

### Fresh CNPG deployment

```yaml
cnpg:
  enabled: true
  # bootstrapFromExternal stays disabled (initdb creates a fresh cluster)
```

The app auto-derives the CNPG connection (no `database.*` overrides needed).

## Message broker (Valkey)

Celery uses a Redis-compatible broker. The chart ships one broker, the
**Valkey release** (`valkey.enabled`, default `true`) from the
[Valkey Helm chart](https://github.com/valkey-io/valkey-helm), a drop-in Redis
fork.

### Where the app connects

The Celery broker URL is set by `celery.brokerUrl` in `values.yaml`. When left
blank, the chart auto-derives `redis://valkey:6379/0` (the Valkey release
service). Set `celery.brokerUrl` explicitly to point at an external broker.

The broker holds only transient Celery task messages (`valkey.dataStorage` is
disabled by default), so there is no persistent data.

## Concurrency lease renewal

Token and model concurrency slots are Redis leases with a fixed lifetime,
configured by `AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_TTL_SECONDS` (default
`600` seconds). The lease is reserved while the request view runs and is not
renewed on a timer.

For streaming responses, each non-empty chunk renews the lease only if the same
lease still exists and has not expired. Normal completion, errors, cancellation,
and closing the response release the reservation. Empty chunks do not renew it.

If a request produces no stream progress, its lease expires after the TTL and
frees accounting capacity. This applies to stalled views, stalled streams,
never-consumed streams, and crashed workers. Expiry does not cancel or close the
local view or upstream request: Aqueduct does not enforce a maximum request
lifetime, and silent or backpressured upstream work may continue after its
capacity has been released. If that work later produces a chunk, the expired
lease cannot be renewed; the gateway stops forwarding that stream.

A Redis refresh error also stops forwarding. Release is best effort, as with
other cleanup paths. A reservation released after its lease expired cannot
remove a newer reservation.

## Metrics

Every web pod serves Prometheus metrics at `/metrics`. The endpoint is off
unless `AQUEDUCT_METRICS_TOKEN` is set, and then answers only requests that send
`Authorization: Bearer <token>`:

| Request | Response |
|---|---|
| `AQUEDUCT_METRICS_TOKEN` unset or empty | `404`, as for any path without a route |
| Token missing or wrong | `401` |
| Correct token | `200`, Prometheus text format |

### Enabling with Helm

Add the token to an existing Secret, then set:

```yaml
metrics:
  enabled: true
  existingSecret: aqueduct-secrets   # required when enabled
  existingSecretKey: METRICS_TOKEN   # default
  podMonitor:
    enabled: true                    # needs the Prometheus Operator CRDs
    interval: 30s                    # default
```

The web pods read `AQUEDUCT_METRICS_TOKEN` from the Secret. The PodMonitor
selects only the web pods, scrapes their `http` port at `/metrics`, and sends the
token from the same Secret. It picks up every replica, including the extra pod of
a rolling update. Rendering fails if `metrics.enabled` is set without
`metrics.existingSecret`.

### Reported metrics

All values are read when Prometheus scrapes; nothing is counted in the process.
*Per pod* metrics describe the pod that answered. *Gateway-wide* metrics read
shared state, so every pod reports the same value: aggregate them with
`max by (model)` (or `max by (model, status)`), not `sum`.

| Metric | Type | Labels | Scope | Meaning |
|---|---|---|---|---|
| `aqueduct_build_info` | gauge | `version` | per pod | Always 1; the running Aqueduct version |
| `aqueduct_db_up` | gauge | | per pod | 1 if the database answers a query |
| `aqueduct_redis_up` | gauge | | per pod | 1 if the Redis used for concurrency limiting answers `PING` |
| `aqueduct_db_pool_size` | gauge | | per pod | Connections open in the pool |
| `aqueduct_db_pool_available` | gauge | | per pod | Idle connections in the pool; in use = size − available |
| `aqueduct_db_pool_max` | gauge | | per pod | Maximum pool size |
| `aqueduct_db_pool_requests_waiting` | gauge | | per pod | Requests waiting for a pool connection |
| `aqueduct_db_pool_requests_total` | counter | | per pod | Connections requested from the pool |
| `aqueduct_db_pool_requests_errors_total` | counter | | per pod | Pool requests that failed, for example by timing out |
| `aqueduct_db_pool_connections_lost_total` | counter | | per pod | Pool connections found broken |
| `aqueduct_db_pool_wait_seconds_total` | counter | | per pod | Time spent waiting for pool connections |
| `aqueduct_inflight_requests` | gauge | `model` | gateway-wide | Requests holding a concurrency slot of the model |
| `aqueduct_model_concurrency_limit` | gauge | `model` | gateway-wide | Concurrent requests allowed for the model |
| `aqueduct_model_rpm_limit` | gauge | `model` | gateway-wide | Requests per minute allowed for the model (`model_info.rpm`); only models with a limit |
| `aqueduct_requests_last_minute` | gauge | `model`, `status` | gateway-wide | Requests in the last 60 seconds by HTTP status code, `pending` while unfinished |
| `aqueduct_batches` | gauge | `status` | gateway-wide | Batches by status, as last reloaded from the Files/Batches API |
| `aqueduct_batches_cancelling_oldest_seconds` | gauge | | gateway-wide | Seconds since the oldest batch in `cancelling` started cancelling, 0 without one |
| `aqueduct_usage_days_not_aggregated` | gauge | | gateway-wide | Finished UTC days, from the first aggregated one on, not yet aggregated into the daily usage |
| `aqueduct_scrape_duration_seconds` | gauge | | per pod | Time spent collecting the Aqueduct metrics |

The standard `process_*` and `python_*` metrics of the Prometheus client are
included too.

`model` is the model's name in the router config, so requests for an alias count
under the model it points to. Only models in the router config are reported.
There are no labels for users, tokens, organizations or paths.
`aqueduct_requests_last_minute` counts recorded requests, so it leaves out
requests rejected before a request record exists. The pool counters count since
the pod's pool started, and the pool metrics are left out when no connection
pool is configured (SQLite).

A batch's status changes only when Aqueduct reloads it from the Files/Batches API:
when users list or retrieve batches, when they create one at their batch limit, and
with the admin action "Reload from upstream". A batch stays in `cancelling` when that
API loses it, for example when OGX is killed while the batch runs. Users can hold as
many batches in `cancelling` as their batch limit, so alert when
`aqueduct_batches_cancelling_oldest_seconds` exceeds an hour or so.

`aqueduct_usage_days_not_aggregated` is 0 while the daily usage aggregation keeps
up; it can be 1 for a moment after 02:00 UTC, until that night's run is done.
A day that fails to aggregate, or a night the run does not happen, adds one, and
its requests are not deleted until the day is aggregated. Alert when it stays
above 1, for example `max(aqueduct_usage_days_not_aggregated) > 1` for 1 hour.
It is left out until the first aggregation has run.

A scrape always answers `200`. If the database does not answer, `aqueduct_db_up` is
0 and `aqueduct_requests_last_minute`, the batch metrics and
`aqueduct_usage_days_not_aggregated` are left out; if Redis
does not answer, `aqueduct_redis_up` is 0 and `aqueduct_inflight_requests` is
left out. A scrape takes at most one pool connection, waits for it at most
`HEALTH_DB_TIMEOUT` seconds and gives it back before answering. PostgreSQL cancels
its queries after about 1 second, and its Redis calls time out after about 1 second.

## Upgrading

### Migration init containers

Every web, worker and Beat pod validates the router configuration, runs Django migrations
and then the [resource sync](#resource-sync) before starting. Pods explicitly use the namespace's `default` ServiceAccount so upgrades clear
both the old `serviceAccountName` and Kubernetes' deprecated `serviceAccount` alias; they no longer
need migration-specific Kubernetes API permissions. Verify both live fields before removing the
old gate ServiceAccount. PostgreSQL migrations use a session advisory lock shared by all Aqueduct pods
on the same database; each later pod runs Django's normal no-op migration check. PostgreSQL
limits lock acquisition to 10 minutes, and connection attempts use a 5-second libpq timeout.
The lock timeout is reset before migration; a network stall is not subject to a hard deadline.
A failed init container is retried by Kubernetes and the application container does not start.
Inspect `kubectl logs <pod> -c migrate` and resolve the failure before proceeding. A failed
nontransactional migration may have left partial changes; assess them before retrying.

Use a direct PostgreSQL connection or a session-pooling proxy, not transaction pooling: the lock
must remain on the migration session; migrations must not close or reopen that connection.
Budget for one migration connection per starting pod in
addition to running application pools and surge/terminating pods. Init containers use the pod's
role scheduling and `migrate.resources` and `migrate.containerSecurityContext`. Each init receives
exactly its application role's environment, including role-specific `extraEnv`; configure database
and app settings there or in global `env`. `migrate.extraEnv` must be empty to prevent configuration
mismatch. The migration connection is deliberately unpooled; `migrate.databasePool`,
`migrate.scheduling` and `migrate.activeDeadlineSeconds` have been removed; rendering fails if
these obsolete keys are still configured, so remove them from existing values files. Pin the same
immutable image identity for init and application containers.

The Helm chart requires PostgreSQL. The init fails if effective Django settings resolve to
SQLite or another backend, including settings supplied by secrets or `settingsPy.extra`.
SQLite remains supported for local Django development outside this chart.

Migrations can run while old pods serve. Use expand/contract schema changes compatible with both
images, or schedule maintenance and stop traffic, producers, workers and Beat for incompatible or
uncertain changes. A lock serializes migrations, not application access. See the
[rollout guide](horizontal-scaling-rollout.md) for the transition from Job-based releases, cleanup,
and rollback precautions.

### Model and MCP server access records

> **Old model and MCP server restrictions are removed, and every resource
> requires admin approval after upgrading.** The per-org, per-team and per-user
> exclusion lists, their merge switches and the
> `AQUEDUCT_DEFAULT_MODEL_EXCLUSION_LIST` / `AQUEDUCT_DEFAULT_MCP_SERVER_EXCLUSION_LIST`
> settings are deleted without migration. After the upgrade no model or MCP
> server is usable until an admin approves it.

1. Before upgrading, note the existing exclusions you want to keep.
2. Give every model in the router config an explicit, unique `model_info.id` and
   every MCP server an `id` (see [Resource sync](#resource-sync)). Merge models
   that share a `model_name` into one entry. Otherwise the sync fails and pods
   do not start.
3. Upgrade. The [resource sync](#resource-sync) imports every model and MCP
   server as unapproved.
4. In the Admin Panel, approve the resources and recreate the restrictions as
   [allow and deny rules](user-guide/admin.md#allow-and-deny-rules).

### Before upgrading from the Bitnami-backed chart

> **Back up your database before upgrading.** This chart removes the Bitnami
> PostgreSQL and Redis workloads. Upgrading before migrating can interrupt
> service and connect Aqueduct to a new, empty database. The old broker's
> pending tasks can also be lost.

1. Check whether the current release still uses Bitnami PostgreSQL or Redis.
   If it does, stay on the previous chart until migration is complete. Install
   the CNPG operator and follow the [previous chart's migration guide](https://github.com/TU-Wien-dataLAB/aqueduct/blob/f6e8598ba5dc2c048ae216ae5d9bbbe8192ad50b/docs/deployment.md#database)
   to bring up CNPG and Valkey alongside the old services. Stop writes before
   cloning, keep them stopped until cutover, and verify the copied data and
   application connection. Drain pending Celery tasks before switching brokers.
2. Verify the application uses CNPG and Valkey (or explicitly configured
   external replacements) and that the new services are healthy. Confirm the
   database backup can be restored.
3. Update your values for the new chart. Remove `postgresql`, `redis`, and
   `global.postgresql` settings; explicitly enable `cnpg` and `valkey` if using
   them. If using external services, configure `database` and `celery.brokerUrl`
   instead. Review retained settings when using `helm upgrade --reuse-values`:
   old `cnpg.enabled: false` or `valkey.enabled: false` values can prevent the
   replacement services from starting.
4. Upgrade the chart and verify the application and Celery worker. For upgrades
   from before chart 0.2.0, also follow the Deployment selector steps below.

### To chart 0.2.0

The web Deployment's selector now includes `component: web`. Before, it
selected only `app: <release>`, which the Celery worker pods carry too, so
tools that resolve `deployment/<release>` to a pod (`kubectl exec`,
`kubectl logs`, `kubectl port-forward`) could pick a worker pod.

A Deployment's selector is immutable, so `helm upgrade` fails with
`field is immutable` unless the old Deployment is removed first. Delete it
without its pods, then upgrade:

```bash
kubectl delete deployment <release> --cascade=orphan -n <ns>
helm upgrade <release> ... -n <ns>
```

The pods keep running. The new Deployment adopts the existing ReplicaSet, so
nothing restarts unless the upgrade changes the pod template anyway. With Argo
CD, delete the Deployment the same way, then sync.

## Notes

- User and admin management will be covered in the User Guide.
