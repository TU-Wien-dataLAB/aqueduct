"""Tests for the `Scheduler`.

Two `Scheduler` instances sharing one fake Redis server stand in for two pods.
"""

import asyncio
from unittest.mock import patch

from asgiref.sync import async_to_sync, sync_to_async
from django.http import StreamingHttpResponse
from django.test import SimpleTestCase, override_settings
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from redis.exceptions import TimeoutError as RedisTimeoutError

from gateway.scheduler import (
    RedisConcurrencyLimiter,
    Rejection,
    Scheduler,
    model_concurrency_key,
    owner_concurrency_key,
    token_concurrency_key,
)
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

    def pod(self) -> Scheduler:
        """A `Scheduler` with its own Redis connection to the shared server."""
        client = FakeRedis(server=self.server, decode_responses=True)
        self.addCleanup(async_to_sync(client.aclose))
        return Scheduler(RedisConcurrencyLimiter(client))

    async def slot_counts(self, scheduler: Scheduler, token: Token) -> list[int]:
        """Slots in use: of MODEL, of `token` and of the token's owner on MODEL."""
        keys = [
            model_concurrency_key(MODEL),
            token_concurrency_key(token),
            owner_concurrency_key(token, MODEL),
        ]
        return await scheduler._limiter.count_unexpired(keys)

    async def assert_slots_free(self, scheduler: Scheduler, token: Token) -> None:
        """`token` (limit 1) and MODEL (limit 2) each have a free slot again."""
        held = await scheduler.acquire(
            Token(id=99, name="other", concurrent_requests_limit=5), MODEL
        )
        self.assertNotIsInstance(held, Rejection)
        again = await scheduler.acquire(token, MODEL)
        self.assertNotIsInstance(again, Rejection, "a lease of the stream was not released")
        for slot in (held, again):
            await slot.release()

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

    async def test_takes_and_releases_all_three_slots(self):
        scheduler = self.pod()
        token = Token(id=1, name="one", user_id=1, concurrent_requests_limit=5)
        slot = await scheduler.acquire(token, MODEL)
        self.assertEqual(await self.slot_counts(scheduler, token), [1, 1, 1])
        await slot.release()
        self.assertEqual(await self.slot_counts(scheduler, token), [0, 0, 0])

    async def test_a_refused_request_reserves_nothing(self):
        scheduler = self.pod()
        busy = Token(id=1, name="busy", user_id=1, concurrent_requests_limit=2)
        held = [await scheduler.acquire(busy, MODEL) for _ in range(2)]
        other = Token(id=2, name="other", user_id=2, concurrent_requests_limit=5)

        for token, reason, counts in (
            (busy, "key_concurrency_limit_exceeded", [2, 2, 2]),
            (other, "model_concurrency_limit_exceeded", [2, 0, 0]),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(await scheduler.acquire(token, MODEL), Rejection(reason, limit=2))
                self.assertEqual(await self.slot_counts(scheduler, token), counts)
        for slot in held:
            await slot.release()

    async def test_the_owner_is_the_user_or_the_service_account(self):
        scheduler = self.pod()
        laptop = Token(id=1, name="laptop", user_id=7, concurrent_requests_limit=5)
        server = Token(id=2, name="server", user_id=7, concurrent_requests_limit=5)
        # Created by the same user, with the user's ID as its service account's ID.
        service = Token(
            id=3, name="bot", user_id=7, service_account_id=7, concurrent_requests_limit=5
        )
        with override_settings(AQUEDUCT_DEFAULT_MODEL_CONCURRENT_REQUESTS_LIMIT=5):
            slots = [await scheduler.acquire(token, MODEL) for token in (laptop, server, service)]
        # The user's tokens count together, the service account's token on its own.
        self.assertEqual(await self.slot_counts(scheduler, laptop), [3, 1, 2])
        self.assertEqual(await self.slot_counts(scheduler, server), [3, 1, 2])
        self.assertEqual(await self.slot_counts(scheduler, service), [3, 1, 1])
        for slot in slots:
            await slot.release()

    async def test_an_interrupted_acquisition_reserves_nothing(self):
        """Redis took the slots, but the answer never arrived."""
        for error in (RedisTimeoutError("no answer"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                scheduler = self.pod()
                limiter = scheduler._limiter
                token = Token(id=1, name="lost", user_id=1, concurrent_requests_limit=5)
                acquire = limiter.acquire

                async def lose_answer(*args, acquire=acquire, error=error):
                    await acquire(*args)
                    raise error

                with (
                    patch.object(limiter, "acquire", side_effect=lose_answer),
                    self.assertRaises(type(error)),
                ):
                    await scheduler.acquire(token, MODEL)
                self.assertEqual(await self.slot_counts(scheduler, token), [0, 0, 0])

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

    async def stream_response(self, scheduler: Scheduler, token: Token, chunks):
        """A streaming response to MODEL that holds its slots after the view has returned."""
        reservation = await scheduler.acquire(token, MODEL)
        async with reservation:
            response = StreamingHttpResponse(chunks)
            reservation.hold_for_stream(response)
        self.assertEqual(
            await scheduler.acquire(token, MODEL),
            Rejection("key_concurrency_limit_exceeded", limit=1),
        )
        return response

    @override_settings(AQUEDUCT_CONCURRENCY_LEASE_TTL_SECONDS=1)
    async def test_stream_progress_renews_all_three_slots(self):
        scheduler = self.pod()
        token = Token(id=1, name="stream", user_id=1, concurrent_requests_limit=1)

        async def chunks():
            for _ in range(4):
                await asyncio.sleep(0.4)
                yield b"chunk"

        response = await self.stream_response(scheduler, token, chunks())
        received = 0
        async for _ in response.streaming_content:
            received += 1
            self.assertEqual(await self.slot_counts(scheduler, token), [1, 1, 1])
        # The stream outlived the lease TTL.
        self.assertEqual(received, 4)
        self.assertEqual(await self.slot_counts(scheduler, token), [0, 0, 0])

    @override_settings(AQUEDUCT_CONCURRENCY_LEASE_TTL_SECONDS=1)
    async def test_orphaned_slots_expire_under_traffic(self):
        dead, healthy = self.pod(), self.pod()
        token = Token(id=1, name="shared", user_id=1, concurrent_requests_limit=2)
        # The pod dies: this reservation is never released.
        await dead.acquire(token, MODEL)

        # Traffic more frequent than the TTL, for longer than the orphan's lifetime.
        for _ in range(6):
            slot = await healthy.acquire(token, MODEL)
            self.assertNotIsInstance(slot, Rejection)
            await asyncio.sleep(0.2)
            await slot.release()

        self.assertEqual(await self.slot_counts(healthy, token), [0, 0, 0])
        slots = [await healthy.acquire(token, MODEL) for _ in range(2)]
        self.assertFalse(any(isinstance(slot, Rejection) for slot in slots))
        for slot in slots:
            await slot.release()

    async def test_a_failed_stream_releases_its_slots(self):
        scheduler = self.pod()
        token = Token(id=1, name="stream", concurrent_requests_limit=1)

        async def chunks():
            yield b"one"
            raise ValueError("upstream died")

        response = await self.stream_response(scheduler, token, chunks())
        with self.assertRaises(ValueError):
            _ = [chunk async for chunk in response.streaming_content]
        await self.assert_slots_free(scheduler, token)

    async def test_a_stream_closed_before_it_starts_releases_its_slots(self):
        scheduler = self.pod()
        token = Token(id=1, name="stream", concurrent_requests_limit=1)

        async def chunks():
            yield b"one"

        response = await self.stream_response(scheduler, token, chunks())
        await sync_to_async(response.close)()
        # close() only schedules the release on this loop.
        await asyncio.sleep(0.01)
        await self.assert_slots_free(scheduler, token)
