import atexit
import logging
import os
import unittest
from typing import TYPE_CHECKING

from django.conf import settings
from django.core.cache import caches
from django.core.signals import setting_changed
from django.dispatch import receiver
from django.test.runner import DiscoverRunner, ParallelTestSuite, RemoteTestResult, RemoteTestRunner
from hypothesis import settings as hypothesis_settings

from gateway import config
from mock_api.mock_server import MockAPIServer

if TYPE_CHECKING:
    from gateway.tests.utils.mcp import MCPEverythingServer

logger = logging.getLogger("aqueduct")

# Hypothesis profiles for the property tests (tagged "property"), chosen with the
# HYPOTHESIS_PROFILE env var. Django's per-test setup makes example timings noisy, so
# no profile has a deadline.
# - dev (default): quick feedback while writing code.
# - ci: the required PR check; a fixed seed, so a PR never fails on a lucky draw.
# - thorough: the nightly run and long local runs; random, with many more examples.
hypothesis_settings.register_profile("dev", deadline=None)
hypothesis_settings.register_profile(
    "ci", max_examples=500, deadline=None, derandomize=True, print_blob=True, database=None
)
hypothesis_settings.register_profile(
    "thorough", max_examples=10_000, deadline=None, print_blob=True
)
hypothesis_settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


class MockServerState:
    _mock_server: MockAPIServer | None = None
    _mcp_server: "MCPEverythingServer | None" = None

    @classmethod
    def cleanup_mcp_server(cls):
        server, cls._mcp_server = cls._mcp_server, None
        if server is not None:
            server.stop()

    @classmethod
    def get_mock_server(cls) -> MockAPIServer | None:
        if cls._mock_server is None:
            raise RuntimeError("Mock server not initialized. Use MockServerTestRunner.")
        return cls._mock_server

    @classmethod
    def cleanup_mock_server(cls):
        if cls._mock_server is not None and cls._mock_server.process:
            cls._mock_server.stop()
            cls._mock_server = None


def get_shared_mock_server() -> MockAPIServer | None:
    return MockServerState.get_mock_server()


def get_shared_mcp_server() -> "MCPEverythingServer":
    """Start the real npm reference server only when a live MCP test needs it."""
    if MockServerState._mcp_server is None:
        from gateway.tests.utils.mcp import MCPEverythingServer

        server = MCPEverythingServer()
        MockServerState._mcp_server = server
        try:
            server.start()
        except BaseException:
            # Include KeyboardInterrupt: npm may already have spawned node.
            MockServerState.cleanup_mcp_server()
            raise
    return MockServerState._mcp_server


CACHES_BUILT_FROM_SETTING = {
    "LITELLM_ROUTER_CONFIG_FILE_PATH": (
        config.get_router_config,
        config.get_router,
        config.get_all_model_request_limit_multipliers,
    ),
    "MCP_CONFIG_FILE_PATH": (config.get_mcp_config,),
}


@receiver(setting_changed)
def clear_caches_built_from_the_setting(*, setting: str, **kwargs) -> None:
    for cached in CACHES_BUILT_FROM_SETTING.get(setting, ()):
        cached.cache_clear()


class _ClearCachesBeforeEachTest(unittest.TestResult):
    def startTest(self, test):  # noqa: N802
        # A CACHES override resets the handler, but LocMemCache data outlives it, so clear every
        # configured alias rather than only the initialised ones.
        for alias in settings.CACHES:
            caches[alias].clear()
        super().startTest(test)


class _ClearingRemoteTestResult(_ClearCachesBeforeEachTest, RemoteTestResult):
    pass


class _ClearingRemoteTestRunner(RemoteTestRunner):
    resultclass = _ClearingRemoteTestResult


class _ClearingParallelTestSuite(ParallelTestSuite):
    runner_class = _ClearingRemoteTestRunner


class MockServerTestRunner(DiscoverRunner):
    """
    Start the shared mock API and clean up it and the lazy live MCP server.
    """

    parallel_test_suite = _ClearingParallelTestSuite

    def get_resultclass(self):
        result = super().get_resultclass() or unittest.TextTestResult
        return type("ClearingTestResult", (_ClearCachesBeforeEachTest, result), {})

    def setup_test_environment(self, **kwargs):
        """Set up the test environment, starting the mock API server."""
        super().setup_test_environment(**kwargs)
        atexit.register(MockServerState.cleanup_mcp_server)

        if settings.TESTS_USE_MOCK_API:
            MockServerState._mock_server = MockAPIServer(host="localhost", delays=False)
            try:
                MockServerState._mock_server.start()
                logger.info("✓ Mock server started on %s.", MockServerState._mock_server.base_url)
            except RuntimeError as err:
                logger.exception("✗ Failed to start mock server: %s", err)
                raise

            atexit.register(MockServerState.cleanup_mock_server)
        else:
            logger.warning("Skipping the initialisation of the mock server.")

    def teardown_test_environment(self, **kwargs):
        """Stop both subprocesses, including after a failed test class setup."""
        try:
            MockServerState.cleanup_mcp_server()
        finally:
            MockServerState.cleanup_mock_server()
            super().teardown_test_environment(**kwargs)
