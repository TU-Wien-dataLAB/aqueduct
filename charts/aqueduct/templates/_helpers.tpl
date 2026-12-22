{{- define "aqueduct.migrationConfigName" -}}
{{- printf "%s-migration-init" .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "aqueduct.scheduling" -}}
{{- with .nodeSelector }}
nodeSelector:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .tolerations }}
tolerations:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .affinity }}
affinity:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .topologySpreadConstraints }}
topologySpreadConstraints:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- end -}}

{{- define "aqueduct.databasePoolEnv" -}}
- name: POSTGRESQL_POOL_MIN_SIZE
  value: {{ .minSize | quote }}
- name: POSTGRESQL_POOL_MAX_SIZE
  value: {{ .maxSize | quote }}
{{- end -}}

{{/* The metrics token, for the web role only. */}}
{{- define "aqueduct.metricsEnv" -}}
{{- if .Values.metrics.enabled -}}
- name: AQUEDUCT_METRICS_TOKEN
  valueFrom:
    secretKeyRef:
      name: {{ required "metrics.existingSecret is required when metrics.enabled is true" .Values.metrics.existingSecret }}
      key: {{ .Values.metrics.existingSecretKey }}
{{- end -}}
{{- end -}}

{{/* Role-specific environment variables for the web pod. */}}
{{- define "aqueduct.webEnv" -}}
{{- $hasMallocArena := false -}}
{{- range (concat (.Values.env | default list) (.Values.web.extraEnv | default list)) -}}
{{- if eq .name "MALLOC_ARENA_MAX" -}}
{{- $hasMallocArena = true -}}
{{- end -}}
{{- end -}}
{{- $lines := list -}}
{{- if not $hasMallocArena -}}
{{- $lines = append $lines "- name: MALLOC_ARENA_MAX\n  value: \"2\"" -}}
{{- end -}}
{{- with include "aqueduct.metricsEnv" . -}}
{{- $lines = append $lines . -}}
{{- end -}}
{{- join "\n" $lines -}}
{{- end -}}

{{- define "aqueduct.trustedCa.installInit" -}}
{{- $trustedCa := .Values.trustedCa | default dict -}}
{{- if $trustedCa.existingSecret }}
- name: install-trusted-ca
  image: "{{ .Values.image.repository }}:{{ .Values.image.tag }}"
  imagePullPolicy: {{ .Values.image.pullPolicy }}
  command: ["python", "-c"]
  args:
    - |
      import sys
      from pathlib import Path

      source = Path(sys.argv[1]).read_bytes()
      if not source.strip():
          raise SystemExit("trusted CA bundle is empty")
      if b"-----BEGIN CERTIFICATE-----" not in source:
          raise SystemExit("trusted CA bundle does not contain a certificate marker")

      import certifi

      bundle = Path(certifi.where()).read_bytes() + b"\n" + source
      Path(sys.argv[2]).write_bytes(bundle)
    - /etc/aqueduct/trusted-ca/root-ca-bundle.pem
    - /etc/aqueduct/ca-certificates/ca-certificates.crt
  securityContext:
    {{- toYaml $trustedCa.containerSecurityContext | nindent 4 }}
  resources:
    {{- toYaml $trustedCa.resources | nindent 4 }}
  volumeMounts:
    - name: trusted-ca
      mountPath: /etc/aqueduct/trusted-ca
      readOnly: true
    - name: ca-certificates
      mountPath: /etc/aqueduct/ca-certificates
{{- end }}
{{- end -}}

{{- define "aqueduct.trustedCa.volumes" -}}
{{- $trustedCa := .Values.trustedCa | default dict -}}
{{- if $trustedCa.existingSecret }}
- name: trusted-ca
  secret:
    secretName: {{ $trustedCa.existingSecret | quote }}
    items:
      - key: {{ required "trustedCa.existingSecretKey must not be empty when trustedCa.existingSecret is set" $trustedCa.existingSecretKey | quote }}
        path: root-ca-bundle.pem
- name: ca-certificates
  emptyDir: {}
{{- end }}
{{- end -}}

{{- define "aqueduct.trustedCa.bundleMount" -}}
{{- $trustedCa := .Values.trustedCa | default dict -}}
{{- if $trustedCa.existingSecret }}
- name: ca-certificates
  mountPath: /etc/aqueduct/ca-certificates
  readOnly: true
{{- end }}
{{- end -}}

{{- define "aqueduct.trustedCa.env" -}}
{{- $trustedCa := .Values.trustedCa | default dict -}}
{{- if $trustedCa.existingSecret }}
- name: REQUESTS_CA_BUNDLE
  value: "/etc/aqueduct/ca-certificates/ca-certificates.crt"
- name: SSL_CERT_FILE
  value: "/etc/aqueduct/ca-certificates/ca-certificates.crt"
{{- end }}
{{- end -}}

{{- define "aqueduct.migrationInit" -}}
{{- $root := .root -}}
- name: migrate
  image: "{{ $root.Values.image.repository }}:{{ $root.Values.image.tag }}"
  imagePullPolicy: {{ $root.Values.image.pullPolicy }}
  command: ["python", "/etc/aqueduct/migrate.py"]
  securityContext:
    {{- toYaml $root.Values.migrate.containerSecurityContext | nindent 4 }}
  resources:
    {{- toYaml $root.Values.migrate.resources | nindent 4 }}
  env:
    {{- include "aqueduct.env" $root | nindent 4 }}
    {{- include "aqueduct.databasePoolEnv" .pool | nindent 4 }}
    {{- with .roleEnv }}
    {{- . | nindent 4 }}
    {{- end }}
    {{- with .extraEnv }}
    {{- toYaml . | nindent 4 }}
    {{- end }}
  volumeMounts:
    - name: settings-py
      mountPath: /app/aqueduct/aqueduct/settings.py
      subPath: settings.py
    - name: router-config
      mountPath: /etc/aqueduct/router_config.yaml
      subPath: router_config.yaml
    - name: mcp-config
      mountPath: /etc/aqueduct/mcp.json
      subPath: mcp.json
    - name: migration-init
      mountPath: /etc/aqueduct/migrate.py
      subPath: migrate.py
    {{- with include "aqueduct.trustedCa.bundleMount" $root }}
    {{- . | nindent 4 }}
    {{- end }}
{{- end -}}

{{/*
Generate environment variables for the Django container.
Usage:
  {{- include "aqueduct.env" . | nindent 12 }}
*/}}
{{- define "aqueduct.env" }}
{{- with .Values.env }}
{{ toYaml . | nindent 0 }}
{{- end }}
- name: DJANGO_DEBUG
  value: "False"
{{- if .Values.ingress.enabled }}
- name: ALLOWED_HOSTS
  value: {{ .Values.ingress.host | quote }}
- name: MCP_ALLOWED_HOSTS
  value: {{ .Values.ingress.host | quote }}
{{- end }}
- name: SECRET_KEY
  {{- if .Values.djangoSecretKey.value }}
  value: {{ .Values.djangoSecretKey.value }}
  {{- else }}
  valueFrom:
  {{ toYaml .Values.djangoSecretKey.valueFrom | nindent 4 }}
  {{- end }}
# Postgres configuration
# The connection target is resolved by the `aqueduct.db.*` helpers below:
# explicit `database.*` values win; otherwise the app auto-derives the CNPG
# cluster connection. Set `database.host` explicitly to point at an external
# PostgreSQL instance instead.
- name: POSTGRES_DB
  value: {{ include "aqueduct.db.name" . | quote }}
- name: POSTGRES_USER
  value: {{ include "aqueduct.db.username" . | quote }}
- name: POSTGRES_PASSWORD
  {{- include "aqueduct.db.password" . | nindent 2 }}
- name: POSTGRES_HOST
  value: {{ include "aqueduct.db.host" . | quote }}
- name: POSTGRES_PORT
  value: {{ include "aqueduct.db.port" . | quote }}
# OIDC configuration
- name: OIDC_RP_SIGN_ALGO
  value: {{ .Values.oidc.signAlgo | quote }}
- name: OIDC_OP_JWKS_ENDPOINT
  value: {{ .Values.oidc.jwksEndpoint | quote }}
- name: OIDC_OP_AUTHORIZATION_ENDPOINT
  value: {{ .Values.oidc.authorizationEndpoint | quote }}
- name: OIDC_OP_TOKEN_ENDPOINT
  value: {{ .Values.oidc.tokenEndpoint | quote }}
- name: OIDC_OP_USER_ENDPOINT
  value: {{ .Values.oidc.userEndpoint | quote }}
{{- if .Values.oidc.existingSecret }}
- name: OIDC_RP_CLIENT_ID
  valueFrom:
    secretKeyRef:
      name: {{ .Values.oidc.existingSecret }}
      key: {{ .Values.oidc.secretKeys.clientIdKey | default "clientId" }}
- name: OIDC_RP_CLIENT_SECRET
  valueFrom:
    secretKeyRef:
      name: {{ .Values.oidc.existingSecret }}
      key: {{ .Values.oidc.secretKeys.clientSecretKey | default "clientSecret" }}
 {{- else }}
- name: OIDC_RP_CLIENT_ID
  value: {{ .Values.oidc.clientId | quote }}
- name: OIDC_RP_CLIENT_SECRET
  value: {{ .Values.oidc.clientSecret | quote }}
{{- end }}
- name: REDIS_URL
  value: {{ include "aqueduct.celery.brokerUrl" . | quote }}
- name: CELERY_WORKER_CONCURRENCY
  value: {{ .Values.celery.workerConcurrency | quote }}
- name: REQUEST_RETENTION_DAYS
  value: {{ .Values.celery.requestRetentionDays | quote }}
- name: REQUEST_RETENTION_SCHEDULE
  value: {{ .Values.celery.schedule | quote }}
- name: SILKY_ENABLED
{{- if .Values.silk.enabled }}
  value: "True"
{{- else }}
  value: "False"
{{- end }}
- name: AQUEDUCT_FILES_API_URL
  value: {{ .Values.filesApi.url | quote }}
{{- if .Values.filesApi.apiKey }}
- name: AQUEDUCT_FILES_API_KEY
  value: {{ .Values.filesApi.apiKey | quote }}
{{- else if .Values.filesApi.existingSecret }}
- name: AQUEDUCT_FILES_API_KEY
  valueFrom:
    secretKeyRef:
      name: {{ .Values.filesApi.existingSecret }}
      key: {{ .Values.filesApi.secretKeys.apiKey }}
{{- end }}
{{- if .Values.tika.enabled }}
- name: TIKA_SERVER_URL
  value: http://{{ .Release.Name }}-tika:9998
{{- end }}
- name: MCP_CONFIG_FILE_PATH
  value: "/etc/aqueduct/mcp.json"
{{- if .Values.themes }}
- name: THEMES_DIR
  value: "/etc/aqueduct/themes"
{{- end }}
{{- if not (kindIs "invalid" .Values.builtinLightThemes) }}
- name: BUILTIN_LIGHT_THEMES
  value: {{ join "," .Values.builtinLightThemes | quote }}
{{- end }}
{{- if not (kindIs "invalid" .Values.builtinDarkThemes) }}
- name: BUILTIN_DARK_THEMES
  value: {{ join "," .Values.builtinDarkThemes | quote }}
{{- end }}
{{- with .Values.defaultLightTheme }}
- name: DEFAULT_LIGHT_THEME
  value: {{ . | quote }}
{{- end }}
{{- with .Values.defaultDarkTheme }}
- name: DEFAULT_DARK_THEME
  value: {{ . | quote }}
{{- end }}
- name: TOS_ENABLED
{{- if .Values.tos.enabled }}
  value: "True"
{{- else }}
  value: "False"
{{- end }}
- name: TOS_GATEWAY_VALIDATION
{{- if .Values.tos.gatewayValidation }}
  value: "True"
{{- else }}
  value: "False"
{{- end }}
- name: DJANGO_LOG_LEVEL
  value: {{ .Values.logLevel }}
- name: CORS_ALLOW_ALL_ORIGINS
{{- if .Values.cors.allowAllOrigins }}
  value: "True"
{{- else }}
  value: "False"
{{- end }}
- name: CORS_URLS_REGEX
  value: {{ .Values.cors.urlsRegex | quote }}
{{- with include "aqueduct.trustedCa.env" . }}
{{- . | nindent 0 }}
{{- end }}
{{- end }}

{{/*
PostgreSQL connection resolution helpers.

These decouple where Aqueduct connects from which backend deploys the database.
The CNPG cluster (when `cnpg.enabled`) is the only database backend shipped by
this chart.

Resolution order for each field:
  1. explicit `database.*` value (use this to pin the app to an external
     PostgreSQL instance)
  2. the CNPG cluster, when `cnpg.enabled`
*/}}
{{- define "aqueduct.cnpg.clusterName" -}}
{{- .Values.cnpg.cluster.nameOverride | default (printf "%s-postgres" .Release.Name) -}}
{{- end -}}

{{/* CNPG read-write Service DNS (short name, same namespace as the app) */}}
{{- define "aqueduct.cnpg.host" -}}
{{- printf "%s-rw" (include "aqueduct.cnpg.clusterName" .) -}}
{{- end -}}

{{- define "aqueduct.db.host" -}}
{{- if .Values.cnpg.enabled -}}
{{- .Values.database.host | default (include "aqueduct.cnpg.host" .) -}}
{{- else -}}
{{- required "database.host is required when cnpg.enabled is false" .Values.database.host -}}
{{- end -}}
{{- end -}}

{{- define "aqueduct.db.port" -}}
{{- .Values.database.port | default "5432" -}}
{{- end -}}

{{- define "aqueduct.db.name" -}}
{{- if .Values.cnpg.enabled -}}
{{- .Values.database.name | default (.Values.cnpg.cluster.database | default "aqueduct") -}}
{{- else -}}
{{- required "database.name is required when cnpg.enabled is false" .Values.database.name -}}
{{- end -}}
{{- end -}}

{{- define "aqueduct.db.username" -}}
{{- if .Values.cnpg.enabled -}}
{{- .Values.database.username | default (.Values.cnpg.cluster.owner | default "aqueduct") -}}
{{- else -}}
{{- required "database.username is required when cnpg.enabled is false" .Values.database.username -}}
{{- end -}}
{{- end -}}

{{/*
Renders either `value: ...` or a `valueFrom: secretKeyRef: ...` block.
Order: database.password -> database.existingSecret -> (CNPG <cluster>-app
secret when CNPG-only).
*/}}
{{/*
Name of the Secret holding the source (external cluster) password, referenced
by `externalClusters[].password`. Uses `bootstrapFromExternal.connection.existingSecret`
when provided, otherwise an auto-created Secret `<cluster>-source-password` filled
from the plaintext `bootstrapFromExternal.connection.password`.
*/}}
{{- define "aqueduct.cnpg.sourcePasswordSecret" -}}
{{- $mig := .Values.cnpg.bootstrapFromExternal -}}
{{- $mig.connection.existingSecret | default (printf "%s-source-password" (include "aqueduct.cnpg.clusterName" .)) -}}
{{- end -}}

{{- define "aqueduct.db.password" -}}
{{- $db := .Values.database -}}
{{- if $db.password }}
value: {{ $db.password | quote }}
{{- else if $db.existingSecret }}
valueFrom:
  secretKeyRef:
    name: {{ $db.existingSecret }}
    key: {{ $db.secretKeys.password | default "password" }}
{{- else if .Values.cnpg.enabled }}
valueFrom:
  secretKeyRef:
    name: {{ include "aqueduct.cnpg.clusterName" . }}-app
    key: password
{{- else }}
{{- fail "database.password or database.existingSecret is required when cnpg.enabled is false" }}
{{- end }}
{{- end -}}

{{/*
Celery broker (Valkey) connection resolution.

The Valkey release (when `valkey.enabled`) is the only broker shipped by this
chart. Set `celery.brokerUrl` explicitly to point at an external broker.
*/}}
{{- define "aqueduct.celery.brokerUrl" -}}
{{- .Values.celery.brokerUrl | default "redis://valkey:6379/0" -}}
{{- end -}}
