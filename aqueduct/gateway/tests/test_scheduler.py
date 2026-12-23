"""The `Scheduler` seam: slots for (access token, model), as views get them.

Two `Scheduler` instances sharing one fake Redis server stand in for two pods.
"""

from django.test import SimpleTestCase, override_settings
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis

from gateway.scheduler import RedisConcurrencyLimiter, Rejection, Scheduler
from gateway.tests.utils.base import ROUTER_CONFIG_PATH
from management.models import Token

MODEL = "gpt-4.1-nano"


@override_settings(
    AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_ENABLED=True,
    AQUEDUCT_MODEL_CONCURRENT_REQUESTS_LIMIT_ENABLED=True,
    AQUEDUCT_DEFAULT_MODEL_CONCURRENT_REQUESTS_LIMIT=2,
    LITELLM_ROUTER_CONFIG_FILE_PATH=ROUTER_CONFIG_PATH,
)
class SchedulerTest(SimpleTestCase):
    def setUp(self):
        self.server = FakeServer()
        self.clients: list[FakeRedis] = []

    async def asyncTearDown(self):
        for client in self.clients:
            await client.aclose()

    def pod(self) -> Scheduler:
        """A `Scheduler` with its own Redis connection to the shared server."""
        client = FakeRedis(server=self.server, decode_responses=True)
        self.clients.append(client)
        return Scheduler(RedisConcurrencyLimiter(client))

    async def test_grants_a_slot_until_released(self):
        scheduler = self.pod()
        token = Token(id=1, name="one", concurrent_requests_limit=1)

        slot = await scheduler.acquire(token, MODEL)
        self.assertNotIsInstance(slot, Rejection)
        self.assertEqual(
            await scheduler.acquire(token, MODEL),
            Rejection("key_concurrency_limit_exceeded", limit=1),
        )
        await slot.release()
        again = await scheduler.acquire(token, MODEL)
        self.assertNotIsInstance(again, Rejection)
        await again.release()

    async def test_pods_share_the_model_limit(self):
        first, second = self.pod(), self.pod()
        tokens = [Token(id=i, name=f"t{i}", concurrent_requests_limit=5) for i in (1, 2, 3)]

        held = [await first.acquire(tokens[0], MODEL), await second.acquire(tokens[1], MODEL)]
        self.assertEqual(
            await second.acquire(tokens[2], MODEL),
            Rejection("model_concurrency_limit_exceeded", limit=2),
        )
        await held[0].release()
        replacement = await second.acquire(tokens[2], MODEL)
        self.assertNotIsInstance(replacement, Rejection)
        for slot in (held[1], replacement):
            await slot.release()

    async def test_a_refused_model_slot_leaves_the_token_slot_free(self):
        scheduler = self.pod()
        busy = Token(id=1, name="busy", concurrent_requests_limit=5)
        held = [await scheduler.acquire(busy, MODEL) for _ in range(2)]

        token = Token(id=2, name="limited", concurrent_requests_limit=1)
        refused = await scheduler.acquire(token, MODEL)
        self.assertEqual(refused, Rejection("model_concurrency_limit_exceeded", limit=2))
        # The token slot taken before the model refused is given back.
        other_model = await scheduler.acquire(token, "text-embedding-ada-002")
        self.assertNotIsInstance(other_model, Rejection)
        for slot in (*held, other_model):
            await slot.release()

    async def test_a_request_without_a_model_takes_only_a_token_slot(self):
        scheduler = self.pod()
        token = Token(id=1, name="no-model", concurrent_requests_limit=1)
        slot = await scheduler.acquire(token, None)
        self.assertNotIsInstance(slot, Rejection)
        self.assertEqual(
            await scheduler.acquire(token, None),
            Rejection("key_concurrency_limit_exceeded", limit=1),
        )
        await slot.release()

    @override_settings(
        AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_ENABLED=False,
        AQUEDUCT_MODEL_CONCURRENT_REQUESTS_LIMIT_ENABLED=False,
    )
    async def test_disabled_limits_never_refuse(self):
        scheduler = self.pod()
        token = Token(id=1, name="free", concurrent_requests_limit=1)
        slots = [await scheduler.acquire(token, MODEL) for _ in range(5)]
        self.assertFalse(any(isinstance(slot, Rejection) for slot in slots))
        for slot in slots:
            await slot.release()

    async def test_releasing_twice_frees_only_its_own_slot(self):
        scheduler = self.pod()
        token = Token(id=1, name="twice", concurrent_requests_limit=2)
        first = await scheduler.acquire(token, None)
        second = await scheduler.acquire(token, None)
        await first.release()
        await first.release()
        third = await scheduler.acquire(token, None)
        self.assertNotIsInstance(third, Rejection)
        self.assertEqual(
            await scheduler.acquire(token, None),
            Rejection("key_concurrency_limit_exceeded", limit=2),
        )
        for slot in (second, third):
            await slot.release()
