"""Chart contract checks: uv run python -m unittest discover -s charts/tests."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parents[1] / "aqueduct"


def render(values=None, *, upgrade=False, release="test"):
    command = ["helm", "template", release, str(CHART)]
    if upgrade:
        command.append("--is-upgrade")
    result = subprocess.run(
        [*command, "-f", "-"], input=yaml.safe_dump(values or {}),
        text=True, capture_output=True, check=True,
    )
    return {
        (resource["kind"], resource["metadata"]["name"]): resource
        for resource in yaml.safe_load_all(result.stdout) if resource
    }


class WebScalingTests(unittest.TestCase):
    def test_web_replica_default_and_override(self):
        for values, expected in [({}, 1), ({"web": {"replicas": 2}}, 2)]:
            with self.subTest(replicas=expected):
                resources = render(values)
                self.assertEqual(resources["Deployment", "test"]["spec"]["replicas"], expected)
                service = resources["Service", "test-svc"]["spec"]
                self.assertEqual(service["selector"], {"app": "test", "component": "web"})
                self.assertNotIn("sessionAffinity", service)

    def test_web_sleeps_before_sigterm_unless_disabled(self):
        for values, expected in [
            ({}, {"preStop": {"exec": {"command": ["sleep", "5"]}}}),
            ({"web": {"preStopSleepSeconds": 15}}, {"preStop": {"exec": {"command": ["sleep", "15"]}}}),
            ({"web": {"preStopSleepSeconds": 0}}, None),
        ]:
            with self.subTest(values=values):
                pod = render(values)["Deployment", "test"]["spec"]["template"]["spec"]
                self.assertEqual(pod["containers"][0].get("lifecycle"), expected)
                # Only the web pods sit behind the Service.
                for name in ("test-celery-worker", "test-celery-beat"):
                    other = render(values)["Deployment", name]["spec"]["template"]["spec"]
                    self.assertNotIn("lifecycle", other["containers"][0])

    def test_beat_is_a_non_overlapping_singleton_independent_of_web(self):
        resources = render({"web": {"replicas": 2}})
        beat = resources["Deployment", "test-celery-beat"]["spec"]
        self.assertEqual(beat["replicas"], 1)
        self.assertEqual(beat["strategy"], {"type": "Recreate"})
        web = resources["Deployment", "test"]["spec"]["template"]["spec"]
        self.assertEqual(
            [item["name"] for item in web["initContainers"]],
            ["migrate", "collectstatic"],
        )
        self.assertEqual([item["name"] for item in web["containers"]], ["django"])
        self.assertIn("beat", beat["template"]["spec"]["containers"][0]["command"])

    def test_release_migrations_gate_all_application_processes(self):
        for upgrade in (False, True):
            with self.subTest(upgrade=upgrade):
                resources = render(upgrade=upgrade)
                self.assertFalse(any(kind in ("Job", "Role", "RoleBinding") for kind, _ in resources))
                self.assertIn(("ConfigMap", "test-migration-init"), resources)
                for name in ("test", "test-celery-worker", "test-celery-beat"):
                    pod = resources["Deployment", name]["spec"]["template"]["spec"]
                    # Explicitly clear both persisted service-account aliases on upgrades.
                    self.assertEqual(pod["serviceAccountName"], "default")
                    init = pod["initContainers"][0]
                    self.assertEqual(init["name"], "migrate")
                    self.assertEqual(init["image"], pod["containers"][0]["image"])
                    self.assertEqual(init["command"], ["python", "/etc/aqueduct/migrate.py"])
                    # The resource sync after migrations reads both connection files.
                    self.assertEqual({m["name"] for m in init["volumeMounts"]},
                                     {"settings-py", "router-config", "mcp-config", "migration-init"})
                    self.assertEqual(init["env"], pod["containers"][0]["env"])
                    self.assertNotIn("sqlite-data", {v["name"] for v in pod["volumes"]})

    def test_role_overrides_match_application_environment_in_order(self):
        overrides = [
            [{"name": "POSTGRES_HOST", "value": "web-db"}, {"name": "SILKY_ENABLED", "value": "False"}],
            [{"name": "POSTGRES_HOST", "valueFrom": {"secretKeyRef": {"name": "worker", "key": "host"}}},
             {"name": "DATABASE_ENGINE", "value": "django.db.backends.postgresql"}],
            [{"name": "POSTGRES_DB", "value": "beat-db"}, {"name": "SILKY_ENABLED", "value": "True"}],
        ]
        resources = render({"web": {"extraEnv": overrides[0], "databasePool": {"maxSize": 12}},
                            "celery": {"workerExtraEnv": overrides[1], "beatExtraEnv": overrides[2]}})
        for name, extra in zip(("test", "test-celery-worker", "test-celery-beat"), overrides):
            pod = resources["Deployment", name]["spec"]["template"]["spec"]
            env = pod["containers"][0]["env"]
            self.assertEqual(env[-len(extra):], extra)
            self.assertEqual(pod["initContainers"][0]["env"], env)

    def test_rejects_migration_only_overrides(self):
        for name in ("SILKY_ENABLED", "POSTGRES_HOST"):
            with self.subTest(name=name), self.assertRaises(subprocess.CalledProcessError):
                render({"migrate": {"extraEnv": [{"name": name, "value": "other"}]}})

    def test_removed_migration_job_options_are_rejected(self):
        for key, value in (("databasePool", {}), ("scheduling", {}), ("activeDeadlineSeconds", 60)):
            with self.subTest(key=key):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    render({"migrate": {key: value}})
                self.assertIn(f"migrate.{key}", error.exception.stderr)

    def test_long_valid_release_names_have_distinct_migration_configs(self):
        names = []
        for suffix in ("a", "b"):
            resources = render(release="a" * 52 + suffix)
            # Locate the migration ConfigMap by its script rather than its truncated suffix.
            configs = [name for kind, name in resources if kind == "ConfigMap" and
                       "migrate.py" in resources[kind, name].get("data", {})]
            self.assertEqual(len(configs), 1)
            self.assertLessEqual(len(configs[0]), 63)
            names.extend(configs)
        self.assertNotEqual(*names)

    def test_database_budget_is_per_role_and_worker_rollouts_are_bounded(self):
        resources = render()
        for kind, name, maximum in [
            ("Deployment", "test", "10"),
            ("Deployment", "test-celery-worker", "2"),
            ("Deployment", "test-celery-beat", "2"),
        ]:
            pod = resources[kind, name]["spec"]["template"]["spec"]
            env = {entry["name"]: entry.get("value") for entry in pod["containers"][0]["env"]}
            self.assertEqual(env["POSTGRESQL_POOL_MIN_SIZE"], "0")
            self.assertEqual(env["POSTGRESQL_POOL_MAX_SIZE"], maximum)
            self.assertIn("requests", pod["containers"][0]["resources"])
        for name in ("test", "test-celery-worker"):
            strategy = resources["Deployment", name]["spec"]["strategy"]
            self.assertEqual(strategy["rollingUpdate"], {"maxSurge": 1, "maxUnavailable": 0})
        resources = render({
            "web": {"databasePool": {"maxSize": 12}},
            "celery": {"workerDeployment": {"databasePool": {"maxSize": 3}}},
        })
        web = resources["Deployment", "test"]["spec"]["template"]["spec"]["containers"][0]
        worker = resources["Deployment", "test-celery-worker"]["spec"]["template"]["spec"]["containers"][0]
        self.assertIn({"name": "POSTGRESQL_POOL_MAX_SIZE", "value": "12"}, web["env"])
        self.assertIn({"name": "POSTGRESQL_POOL_MAX_SIZE", "value": "3"}, worker["env"])

    def test_legacy_pool_env_overrides_are_rejected(self):
        for values, path in [
            ({"env": [{"name": "POSTGRESQL_POOL_MIN_SIZE", "value": "1"}]}, "env"),
            ({"web": {"extraEnv": [{"name": "POSTGRESQL_POOL_MAX_SIZE", "value": "1"}]}}, "web.extraEnv"),
            ({"celery": {"workerExtraEnv": [{"name": "POSTGRESQL_POOL_MAX_SIZE", "value": "1"}]}}, "celery.workerExtraEnv"),
            ({"celery": {"beatExtraEnv": [{"name": "POSTGRESQL_POOL_MIN_SIZE", "value": "1"}]}}, "celery.beatExtraEnv"),
            ({"migrate": {"extraEnv": [{"name": "POSTGRESQL_POOL_MAX_SIZE", "value": "1"}]}}, "migrate.extraEnv"),
        ]:
            with self.subTest(path=path), self.assertRaises(subprocess.CalledProcessError) as error:
                render(values)
            self.assertIn(path, error.exception.stderr)
            self.assertIn("databasePool", error.exception.stderr)

        render({"web": {"extraEnv": [{"name": "POSTGRESQL_POOL_TIMEOUT", "value": "30"}]}})

    def test_scheduling_and_resources_can_be_set_for_each_role(self):
        scheduling = {
            "nodeSelector": {"pool": "gateway"},
            "tolerations": [{"key": "gateway", "operator": "Exists"}],
            "affinity": {"nodeAffinity": {"preferredDuringSchedulingIgnoredDuringExecution": []}},
            "topologySpreadConstraints": [{
                "maxSkew": 1, "topologyKey": "kubernetes.io/hostname",
                "whenUnsatisfiable": "ScheduleAnyway",
                "labelSelector": {"matchLabels": {"app": "test", "component": "web"}},
            }],
        }
        limits = {"requests": {"cpu": "500m", "memory": "4Gi"}, "limits": {"memory": "5Gi"}}
        resources = render({
            "web": {**scheduling, "resources": limits},
            "celery": {
                "workerDeployment": {**scheduling, "resources": limits},
                "beatScheduling": scheduling, "beatResources": limits,
            },
            "migrate": {"resources": limits},
        })
        for kind, name in [
            ("Deployment", "test"), ("Deployment", "test-celery-worker"),
            ("Deployment", "test-celery-beat"),
        ]:
            with self.subTest(name=name):
                pod = resources[kind, name]["spec"]["template"]["spec"]
                for key, value in scheduling.items():
                    self.assertEqual(pod[key], value)
                self.assertEqual(pod["containers"][0]["resources"], limits)
                self.assertEqual(pod["initContainers"][0]["resources"], limits)
                default_pod = render()[kind, name]["spec"]["template"]["spec"]
                self.assertNotIn("affinity", default_pod)

    def test_public_model_limits_use_application_env_without_router_redis(self):
        limits = {"name": "AQUEDUCT_MODEL_RPM_LIMITS", "value": '{"public":10}'}
        resources = render({"web": {"replicas": 2}, "env": [
            {"name": "DATABASE_ENGINE", "value": "django.db.backends.postgresql"}, limits,
        ]})
        for kind, name in [
            ("Deployment", "test"), ("Deployment", "test-celery-worker"),
            ("Deployment", "test-celery-beat"),
        ]:
            container = resources[kind, name]["spec"]["template"]["spec"]["containers"][0]
            self.assertIn(limits, container["env"])
            self.assertNotIn("LITELLM_REDIS_URL", {item["name"] for item in container["env"]})


class ConnectionFileTests(unittest.TestCase):
    def test_mcp_config_defaults_to_no_servers_so_the_resource_sync_succeeds(self):
        config = render()["ConfigMap", "test-mcp-config"]["data"]["mcp.json"]
        self.assertEqual(json.loads(config), {"mcpServers": {}})

    def test_mcp_config_is_rendered_from_values(self):
        servers = {"mcpServers": {"search": {"id": "search", "type": "streamable-http",
                                             "url": "http://search/mcp"}}}
        config = render({"mcpConfig": servers})["ConfigMap", "test-mcp-config"]["data"]["mcp.json"]
        self.assertEqual(json.loads(config), servers)
class TrustedCaTests(unittest.TestCase):
    ROLES = ("test", "test-celery-worker", "test-celery-beat")
    MANAGED_ENV = ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE")
    SOURCE = "/etc/aqueduct/trusted-ca/root-ca-bundle.pem"
    OUTPUT = "/etc/aqueduct/ca-certificates/ca-certificates.crt"

    def test_enabled_install_init_and_pod_volumes(self):
        resources = render({
            "image": {"repository": "example.invalid/aqueduct", "tag": "test", "pullPolicy": "Always"},
            "trustedCa": {"existingSecret": "additional-ca"},
        })
        self.assertEqual(set(resources), set(render()))
        for name in self.ROLES:
            with self.subTest(name=name):
                pod = resources["Deployment", name]["spec"]["template"]["spec"]
                expected_inits = ["install-trusted-ca", "migrate"]
                if name == "test":
                    expected_inits.append("collectstatic")
                self.assertEqual([init["name"] for init in pod["initContainers"]], expected_inits)
                install = pod["initContainers"][0]
                application = pod["containers"][0]
                self.assertEqual(install["image"], application["image"])
                self.assertEqual(install["imagePullPolicy"], application["imagePullPolicy"])
                self.assertNotIn("env", install)
                self.assertNotIn("envFrom", install)
                self.assertEqual(install["command"], ["python", "-c"])
                self.assertEqual(install["args"][1:], [self.SOURCE, self.OUTPUT])
                self.assertIsInstance(install["args"][0], str)
                self.assertEqual(install["resources"], {
                    "requests": {"cpu": "100m", "memory": "64Mi"},
                })
                self.assertEqual(install["securityContext"], {
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                })
                self.assertEqual(install["volumeMounts"], [
                    {
                        "name": "trusted-ca",
                        "mountPath": "/etc/aqueduct/trusted-ca",
                        "readOnly": True,
                    },
                    {"name": "ca-certificates", "mountPath": "/etc/aqueduct/ca-certificates"},
                ])
                managed_volumes = [
                    volume for volume in pod["volumes"]
                    if volume["name"] in ("trusted-ca", "ca-certificates")
                ]
                self.assertEqual(managed_volumes, [
                    {
                        "name": "trusted-ca",
                        "secret": {
                            "secretName": "additional-ca",
                            "items": [{"key": "root-ca-bundle.pem", "path": "root-ca-bundle.pem"}],
                        },
                    },
                    {"name": "ca-certificates", "emptyDir": {}},
                ])

    def test_enabled_consumers_share_managed_environment_and_bundle_only(self):
        sentinels = {
            "test": {"name": "WEB_SENTINEL", "value": "web-last"},
            "test-celery-worker": {"name": "WORKER_SENTINEL", "value": "worker-last"},
            "test-celery-beat": {"name": "BEAT_SENTINEL", "value": "beat-last"},
        }
        resources = render({
            "trustedCa": {"existingSecret": "additional-ca"},
            "web": {"extraEnv": [sentinels["test"]]},
            "celery": {
                "workerExtraEnv": [sentinels["test-celery-worker"]],
                "beatExtraEnv": [sentinels["test-celery-beat"]],
            },
        })
        default = render()
        self.assertEqual(resources["ConfigMap", "test-settings"], default["ConfigMap", "test-settings"])
        for name in self.ROLES:
            with self.subTest(name=name):
                pod = resources["Deployment", name]["spec"]["template"]["spec"]
                application = pod["containers"][0]
                migration = pod["initContainers"][1]
                self.assertEqual(migration["env"], application["env"])
                self.assertEqual(application["env"][-1], sentinels[name])
                for variable in self.MANAGED_ENV:
                    managed = [entry for entry in application["env"] if entry["name"] == variable]
                    self.assertEqual(managed, [{"name": variable, "value": self.OUTPUT}])
                names = [entry["name"] for entry in application["env"]]
                managed_start = names.index(self.MANAGED_ENV[0])
                self.assertEqual(
                    names[managed_start:managed_start + 3],
                    [*self.MANAGED_ENV, "POSTGRESQL_POOL_MIN_SIZE"],
                )
                expected_mount = {
                    "name": "ca-certificates",
                    "mountPath": "/etc/aqueduct/ca-certificates",
                    "readOnly": True,
                }
                for container in (application, migration):
                    managed_mounts = [
                        mount for mount in container["volumeMounts"]
                        if mount["name"] in ("trusted-ca", "ca-certificates")
                    ]
                    self.assertEqual(managed_mounts, [expected_mount])
        default_static = default["Deployment", "test"]["spec"]["template"]["spec"]["initContainers"][1]
        enabled_static = resources["Deployment", "test"]["spec"]["template"]["spec"]["initContainers"][2]
        self.assertEqual(enabled_static, default_static)

    def test_custom_key_resources_and_empty_key_validation(self):
        resources = {
            "requests": {"cpu": "25m", "memory": "32Mi"},
            "limits": {"cpu": "50m", "memory": "48Mi"},
        }
        security = {
            "allowPrivilegeEscalation": False,
            "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]},
        }
        rendered = render({"trustedCa": {
            "existingSecret": "additional-ca",
            "existingSecretKey": "yes",
            "resources": resources,
            "containerSecurityContext": security,
        }})
        for name in self.ROLES:
            with self.subTest(name=name):
                pod = rendered["Deployment", name]["spec"]["template"]["spec"]
                install = pod["initContainers"][0]
                self.assertEqual(install["resources"], resources)
                self.assertEqual(install["securityContext"], security)
                self.assertEqual(install["args"][1:], [self.SOURCE, self.OUTPUT])
                secret_volume = next(v for v in pod["volumes"] if v["name"] == "trusted-ca")
                self.assertEqual(secret_volume, {
                    "name": "trusted-ca",
                    "secret": {
                        "secretName": "additional-ca",
                        "items": [{"key": "yes", "path": "root-ca-bundle.pem"}],
                    },
                })
                self.assertIsInstance(secret_volume["secret"]["items"][0]["key"], str)
                app = pod["containers"][0]
                for variable in self.MANAGED_ENV:
                    self.assertIn({"name": variable, "value": self.OUTPUT}, app["env"])
        with self.assertRaises(subprocess.CalledProcessError) as error:
            render({"trustedCa": {"existingSecret": "additional-ca", "existingSecretKey": ""}})
        self.assertIn("trustedCa.existingSecretKey", error.exception.stderr)
        render({"trustedCa": {"existingSecret": "", "existingSecretKey": ""}})

    def test_managed_environment_conflicts_and_disabled_compatibility(self):
        locations = [
            ("env", lambda entries: {"env": entries}),
            ("web.extraEnv", lambda entries: {"web": {"extraEnv": entries}}),
            (
                "celery.workerExtraEnv",
                lambda entries: {"celery": {"workerExtraEnv": entries}},
            ),
            (
                "celery.beatExtraEnv",
                lambda entries: {"celery": {"beatExtraEnv": entries}},
            ),
            ("migrate.extraEnv", lambda entries: {"migrate": {"extraEnv": entries}}),
        ]
        for path, values_for in locations:
            for variable in self.MANAGED_ENV:
                if variable == "REQUESTS_CA_BUNDLE":
                    entry = {"name": variable, "value": self.OUTPUT}
                else:
                    entry = {
                        "name": variable,
                        "valueFrom": {"secretKeyRef": {"name": "user-ca", "key": variable}},
                    }
                values = values_for([entry])
                values["trustedCa"] = {"existingSecret": "additional-ca"}
                with self.subTest(path=path, variable=variable):
                    with self.assertRaises(subprocess.CalledProcessError) as error:
                        render(values)
                    for text in (path, variable, "trustedCa"):
                        self.assertIn(text, error.exception.stderr)
                    if path == "migrate.extraEnv":
                        self.assertNotIn("migrate.extraEnv must be empty", error.exception.stderr)
        for path, values_for in locations[:-1]:
            entries = [
                {"name": "REQUESTS_CA_BUNDLE", "value": "/run/user/request-ca.pem"},
                {
                    "name": "SSL_CERT_FILE",
                    "valueFrom": {"secretKeyRef": {"name": "user-ca", "key": "ssl"}},
                },
            ]
            with self.subTest(path=path, enabled=False):
                baseline = render(values_for(entries))
                values = values_for(entries)
                values["trustedCa"] = {"existingSecret": "", "existingSecretKey": ""}
                self.assertEqual(render(values), baseline)
        # The pre-existing migrate.extraEnv rejection remains independent of trustedCa.
        with self.assertRaises(subprocess.CalledProcessError) as error:
            render({
                "trustedCa": {"existingSecret": ""},
                "migrate": {"extraEnv": [{"name": "SSL_CERT_FILE", "value": "/run/user/ca.pem"}]},
            })
        self.assertIn("migrate.extraEnv must be empty", error.exception.stderr)
        self.assertNotIn("conflicts with trustedCa", error.exception.stderr)

    def test_rendered_payload_appends_only_after_source_guards(self):
        resources = render({"trustedCa": {"existingSecret": "additional-ca"}})
        pod = resources["Deployment", "test"]["spec"]["template"]["spec"]
        payload = pod["initContainers"][0]["args"][0]
        base = b"known certifi base\n"
        cases = [
            ("accepted", b"-----BEGIN CERTIFICATE-----\nQUJD\n-----END CERTIFICATE-----\n", True),
            ("whitespace", b" \n\t\n", False),
            ("missing_marker", b"source without a certificate marker\n", False),
            ("marker_and_garbage", b"-----BEGIN CERTIFICATE-----\nnot-a-certificate\n", True),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_path = root / "certifi-base.pem"
            base_path.write_bytes(base)
            (root / "certifi.py").write_text(
                "def where():\n"
                f"    return {str(base_path)!r}\n"
            )
            environment = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(root)}
            for case, source_bytes, succeeds in cases:
                with self.subTest(case=case):
                    source = root / f"{case}-source.pem"
                    output = root / f"{case}-output.pem"
                    source.write_bytes(source_bytes)
                    result = subprocess.run(
                        [sys.executable, "-B", "-s", "-c", payload, str(source), str(output)],
                        cwd=root, env=environment, capture_output=True, check=False,
                    )
                    streams = result.stdout + result.stderr
                    self.assertNotIn(source_bytes, streams)
                    if succeeds:
                        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
                        self.assertEqual(output.read_bytes(), base + b"\n" + source_bytes)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertFalse(output.exists())
                        if case == "whitespace":
                            self.assertIn(b"empty", result.stderr)
                        if case == "missing_marker":
                            self.assertIn(b"certificate marker", result.stderr)

    def test_disabled_and_null_config_preserve_the_default_chart(self):
        default = render()
        self.assertFalse(any(kind in ("Secret", "Role", "RoleBinding") for kind, _ in default))
        variants = [
            {},
            {"trustedCa": None},
            {"trustedCa": {}},
            {"trustedCa": {"existingSecret": "", "existingSecretKey": ""}},
        ]
        for values in variants:
            with self.subTest(values=values):
                self.assertEqual(render(values), default)
        for name in self.ROLES:
            pod = default["Deployment", name]["spec"]["template"]["spec"]
            self.assertNotIn("trusted-ca", {volume["name"] for volume in pod["volumes"]})
            self.assertNotIn("ca-certificates", {volume["name"] for volume in pod["volumes"]})
            for container in pod["containers"] + pod["initContainers"]:
                self.assertNotEqual(container["name"], "install-trusted-ca")
                mounts = {mount["name"] for mount in container.get("volumeMounts", [])}
                self.assertNotIn("trusted-ca", mounts)
                self.assertNotIn("ca-certificates", mounts)
                env = {entry["name"] for entry in container.get("env", [])}
                self.assertTrue(env.isdisjoint(self.MANAGED_ENV))


class ThemesTests(unittest.TestCase):
    def test_themes_are_mounted_into_web_and_named_in_the_environment(self):
        css = '[data-theme="aqueduct"] { color-scheme: light; }\n'
        resources = render({"themes": {"aqueduct.css": css}})
        self.assertEqual(resources["ConfigMap", "test-themes"]["data"], {"aqueduct.css": css})
        pod = resources["Deployment", "test"]["spec"]["template"]["spec"]
        django = pod["containers"][0]
        self.assertIn({"name": "themes", "mountPath": "/etc/aqueduct/themes"}, django["volumeMounts"])
        self.assertIn({"name": "THEMES_DIR", "value": "/etc/aqueduct/themes"}, django["env"])
        self.assertIn({"name": "themes", "configMap": {"name": "test-themes"}}, pod["volumes"])

    def test_the_built_in_lists_and_defaults_are_named_in_the_environment(self):
        resources = render(
            {
                "builtinLightThemes": ["riso", "nord"],
                "builtinDarkThemes": [],
                "defaultLightTheme": "riso",
                "defaultDarkTheme": "phosphor",
            }
        )
        django = resources["Deployment", "test"]["spec"]["template"]["spec"]["containers"][0]
        for item in [
            {"name": "BUILTIN_LIGHT_THEMES", "value": "riso,nord"},
            {"name": "BUILTIN_DARK_THEMES", "value": ""},
            {"name": "DEFAULT_LIGHT_THEME", "value": "riso"},
            {"name": "DEFAULT_DARK_THEME", "value": "phosphor"},
        ]:
            self.assertIn(item, django["env"])

    def test_no_themes_render_nothing(self):
        resources = render()
        self.assertNotIn(("ConfigMap", "test-themes"), resources)
        django = resources["Deployment", "test"]["spec"]["template"]["spec"]["containers"][0]
        names = {item["name"] for item in django["env"]}
        for name in (
            "THEMES_DIR",
            "BUILTIN_LIGHT_THEMES",
            "BUILTIN_DARK_THEMES",
            "DEFAULT_LIGHT_THEME",
            "DEFAULT_DARK_THEME",
        ):
            self.assertNotIn(name, names)


class UsageAggregationTests(unittest.TestCase):
    def env(self, values=None):
        resources = render(values)
        return {
            name: resources["Deployment", name]["spec"]["template"]["spec"]["containers"][0]["env"]
            for name in ("test", "test-celery-worker", "test-celery-beat")
        }

    def test_defaults_aggregate_at_two_and_keep_the_daily_usage(self):
        for name, env in self.env().items():
            with self.subTest(deployment=name):
                self.assertIn({"name": "USAGE_AGGREGATION_SCHEDULE", "value": "0 2 * * *"}, env)
                self.assertNotIn("USAGE_AGGREGATE_RETENTION_DAYS", {item["name"] for item in env})

    def test_schedule_and_retention_are_named_in_the_environment(self):
        values = {"celery": {"usageAggregationSchedule": "30 1 * * *", "usageAggregateRetentionDays": 400}}
        for name, env in self.env(values).items():
            with self.subTest(deployment=name):
                self.assertIn({"name": "USAGE_AGGREGATION_SCHEDULE", "value": "30 1 * * *"}, env)
                self.assertIn({"name": "USAGE_AGGREGATE_RETENTION_DAYS", "value": "400"}, env)

    def test_request_retention_below_three_days_fails(self):
        # The application's system check management.E001 would fail the migration instead.
        for days in (2, 2.5, "1", 0):
            with self.subTest(days=days), self.assertRaises(subprocess.CalledProcessError) as error:
                render({"celery": {"requestRetentionDays": days}})
            self.assertIn("celery.requestRetentionDays must be at least 3", error.exception.stderr)

    def test_request_retention_of_three_days_or_more_renders(self):
        for days, value in ((3, "3"), (3.5, "3.5"), ("30", "30")):
            env = self.env({"celery": {"requestRetentionDays": days}})["test"]
            with self.subTest(days=days):
                self.assertIn({"name": "REQUEST_RETENTION_DAYS", "value": value}, env)


class MetricsTests(unittest.TestCase):
    ROLES = ("test", "test-celery-worker", "test-celery-beat")

    @staticmethod
    def token_env(resources, name):
        pod = resources["Deployment", name]["spec"]["template"]["spec"]
        return [item for item in pod["containers"][0]["env"]
                if item["name"] == "AQUEDUCT_METRICS_TOKEN"]

    def test_off_by_default(self):
        resources = render()
        self.assertFalse([kind for kind, _ in resources if kind == "PodMonitor"])
        for name in self.ROLES:
            self.assertEqual(self.token_env(resources, name), [])
        # A PodMonitor alone does not turn the endpoint on
        resources = render({"metrics": {"podMonitor": {"enabled": True}}})
        self.assertFalse([kind for kind, _ in resources if kind == "PodMonitor"])

    def test_web_pods_read_the_token_from_the_existing_secret(self):
        resources = render({"metrics": {"enabled": True, "existingSecret": "app"},
                            "web": {"extraEnv": [{"name": "EXTRA", "value": "last"}]}})
        secret = {"secretKeyRef": {"name": "app", "key": "METRICS_TOKEN"}}
        self.assertEqual(self.token_env(resources, "test"),
                         [{"name": "AQUEDUCT_METRICS_TOKEN", "valueFrom": secret}])
        # The migration init still gets exactly its role's environment
        pod = resources["Deployment", "test"]["spec"]["template"]["spec"]
        self.assertEqual(pod["initContainers"][0]["env"], pod["containers"][0]["env"])
        self.assertEqual(pod["containers"][0]["env"][-1], {"name": "EXTRA", "value": "last"})
        for name in self.ROLES[1:]:
            self.assertEqual(self.token_env(resources, name), [])
        self.assertFalse([kind for kind, _ in resources if kind == "PodMonitor"])

    def test_enabling_without_a_secret_fails(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            render({"metrics": {"enabled": True}})
        self.assertIn("metrics.existingSecret is required", error.exception.stderr)

    def test_pod_monitor_scrapes_web_pods_with_the_same_secret(self):
        for pod_monitor, interval in (({"enabled": True}, "30s"),
                                      ({"enabled": True, "interval": "15s"}, "15s")):
            with self.subTest(interval=interval):
                resources = render({"metrics": {
                    "enabled": True, "existingSecret": "app", "existingSecretKey": "scrape",
                    "podMonitor": pod_monitor,
                }})
                spec = resources["PodMonitor", "test"]["spec"]
                web = resources["Deployment", "test"]["spec"]["selector"]["matchLabels"]
                self.assertEqual(spec["selector"], {"matchLabels": web})
                self.assertEqual(spec["podMetricsEndpoints"], [{
                    "port": "http",
                    "path": "/metrics",
                    "interval": interval,
                    "authorization": {
                        "type": "Bearer", "credentials": {"name": "app", "key": "scrape"},
                    },
                }])
                self.assertEqual(self.token_env(resources, "test")[0]["valueFrom"],
                                 {"secretKeyRef": {"name": "app", "key": "scrape"}})


if __name__ == "__main__":
    unittest.main()
