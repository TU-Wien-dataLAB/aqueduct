from asgiref.sync import async_to_sync
from django.test import SimpleTestCase, override_settings
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis

from gateway.scheduler import RedisConcurrencyLimiter
from gateway.tests.utils.base import acquire_lease


@override_settings(AQUEDUCT_CONCURRENCY_LEASE_TTL_SECONDS=120)
class RedisConcurrencyLimiterTests(SimpleTestCase):
    """Unit tests for RedisConcurrencyLimiter, using fakeredis.

    The Lua scripts (``acquire_script`` / ``release_script``) are executed
    by fakeredis, so no further mocks are needed.
    """

    def setUp(self) -> None:
        self.redis = FakeRedis(server=FakeServer(), decode_responses=True)
        self.limiter = RedisConcurrencyLimiter(self.redis)
        self.key = "key-1"
        self.key_2 = "key-2"
        self.addCleanup(async_to_sync(self.redis.aclose))

    # ------------------------------ acquire ------------------------------
    @async_to_sync
    async def test_acquire_allows_up_to_limit(self):
        limit = 3
        for _ in range(limit):
            self.assertTrue(await acquire_lease(self.limiter, self.key, limit=limit))
        self.assertFalse(await acquire_lease(self.limiter, self.key, limit=limit))

    @async_to_sync
    async def test_acquire_counter_does_not_exceed_limit(self):
        limit = 3
        for _ in range(limit + 1):
            await acquire_lease(self.limiter, self.key, limit=limit)
        # Rejection does not add another lease.
        self.assertEqual(await self.redis.zcard(self.key), limit)

    @async_to_sync
    async def test_acquire_sets_ttl(self):
        await acquire_lease(self.limiter, self.key, limit=42)
        self.assertEqual(await self.redis.ttl(self.key), 120)

    @async_to_sync
    async def test_acquire_tokens_are_independent(self):
        limit = 3
        for _ in range(limit):
            await acquire_lease(self.limiter, self.key, limit=limit)
        self.assertTrue(await acquire_lease(self.limiter, self.key_2, limit=limit))
        self.assertEqual(await self.redis.zcard(self.key), limit)
        self.assertEqual(await self.redis.zcard(self.key_2), 1)

    # ------------------------------ release ------------------------------
    @async_to_sync
    async def test_release_decrements_counter(self):
        lease = await acquire_lease(self.limiter, self.key, limit=42)
        release = await self.limiter.release(lease, [self.key])
        self.assertTrue(release)
        self.assertEqual(await self.redis.zcard(self.key), 0)

    @async_to_sync
    async def test_release_does_not_go_negative(self):
        lease = await acquire_lease(self.limiter, self.key, limit=42)
        await self.limiter.release(lease, [self.key])

        release = await self.limiter.release(lease, [self.key])
        self.assertFalse(release)
        self.assertEqual(await self.redis.zcard(self.key), 0)

    @async_to_sync
    async def test_release_decrements_its_own_key_counter(self):
        lease = await acquire_lease(self.limiter, self.key, limit=42)
        await acquire_lease(self.limiter, self.key_2, limit=137)
        await self.limiter.release(lease, [self.key])
        self.assertEqual(await self.redis.zcard(self.key), 0)
        self.assertEqual(await self.redis.zcard(self.key_2), 1)
