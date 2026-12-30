"""Property tests: concurrency limits for tokens and models.

1. A key never holds more unexpired leases than its limit: an acquire is refused if and
   only if one of its keys is full, and a refused acquire changes nothing.
2. Release and refresh touch only their own lease, under all of its keys. Releasing twice is
   harmless.
3. A lease past its TTL holds no slot, and a refresh cannot revive it; a refresh in
   time extends it by a full TTL.
4. A request holds one token, one model and one owner slot while its view runs and while its
   response streams, and nothing once it has returned, failed, been cancelled, ended
   or been closed. A refused request holds nothing.
5. Every name of a model (public name, alias, deployment ID) shares one counter;
   token and model counters do not affect each other.
6. A model's limit is its `max_parallel_requests`, else the router's
   `default_max_parallel_requests`, else the settings default, under every one of its
   names. An unknown name gets the settings default.
7. A token is held to the limit shown for it: its own, else its team's or user's, else
   its org's. A limit of 0, or none at all, means the server default.
"""

import asyncio
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

from django.core.handlers.asgi import ASGIRequest
from django.http import HttpResponse, StreamingHttpResponse
from django.test import SimpleTestCase, override_settings, tag
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.stateful import (
    Bundle,
    RuleBasedStateMachine,
    consumes,
    initialize,
    invariant,
    multiple,
    rule,
    run_state_machine_as_test,
)

from gateway.decorators.limits import check_concurrency_limits
from gateway.scheduler import (
    RedisConcurrencyLimiter,
    model_concurrency_key,
    model_concurrency_limit,
    token_concurrency_key,
    token_concurrency_limit,
)
from gateway.tests.properties.strategies import (
    concurrency_limits,
    limiters,
    router_configs,
    slot_limits,
)
from management.models import LimitSet, Token

TTL = 60
DEFAULT_MODEL_LIMIT = 2
UNKNOWN_MODEL = "unknown-model"
# Around the TTL's boundaries; the clock starts at a whole second, so expiries are exact.
seconds = st.sampled_from([1, TTL - 1, TTL, TTL + 1])
OWNER = 1  # the user both tokens of `RequestMachine` belong to
END = object()  # what reading a stream that has ended returns


class UpstreamError(Exception):
    """What a view or an upstream stream raises."""


def _single_model(own_limit=None, router_default=None, aliases=()):
    """A `router_configs()` value with one model, for pinned examples."""
    info: dict[str, Any] = {"id": "dep-a1", "aliases": list(aliases)}
    if own_limit is not None:
        info["max_parallel_requests"] = own_limit
    config: dict[str, Any] = {"model_list": [{"model_name": "model-a", "model_info": info}]}
    if router_default is not None:
        config["default_max_parallel_requests"] = router_default
    names = dict.fromkeys(["model-a", "dep-a1", *aliases], "model-a")
    limit = own_limit if own_limit is not None else router_default
    return SimpleNamespace(config=config, names=names, limits={"model-a": limit})


def _model_key(public_name):
    return f"aqueduct:{{queue}}:leases:model:{public_name}"


def _owner_key(public_name):
    return f"aqueduct:{{queue}}:leases:owner:user:{OWNER}:{public_name}"


async def _close(response):
    """Close a response as Django does, and wait for the releases it schedules."""
    before = asyncio.all_tasks()
    response.close()
    await asyncio.sleep(0)
    await asyncio.gather(*(asyncio.all_tasks() - before))


async def _next(reader):
    try:
        return await anext(reader)
    except StopAsyncIteration:
        return END


class _FakeRedisMachine(RuleBasedStateMachine):
    """One event loop, fake Redis and fake clock per run; time moves only by `advance`."""

    def __init__(self):
        super().__init__()
        self.now = 1_000_000.0
        self.loop = asyncio.new_event_loop()
        self.redis = FakeRedis(server=FakeServer(), decode_responses=True)
        self.limiter = RedisConcurrencyLimiter(self.redis)
        self._patches = []
        # fakeredis reads time.time() for both TIME and key expiry.
        self._start(patch("time.time", lambda: self.now))

    def _start(self, patcher):
        patcher.start()
        self._patches.append(patcher)

    def run(self, awaitable):
        return self.loop.run_until_complete(awaitable)

    @rule(seconds=seconds)
    def advance(self, seconds):
        self.now += seconds

    def check_counts(self, expiries: dict[str, list[float]], limits: dict[str, int]):
        """Each key's `count_unexpired` matches the expiries of the leases it should hold."""
        keys = sorted(expiries)
        for key, count in zip(keys, self.run(self.limiter.count_unexpired(keys)), strict=True):
            # A lease is expired from the instant of its expiry on, also for the count.
            live = sum(expiry > self.now for expiry in expiries[key])
            assert count == live, (key, count, live)
            assert count <= limits[key], (key, count, limits[key])

    def teardown(self):
        try:
            self.run(self.loop.shutdown_asyncgens())
            self.run(self.redis.aclose())
        finally:
            self.loop.close()
            for patcher in reversed(self._patches):
                patcher.stop()


KEYS = ("key-a", "key-b")
key_sets = st.sampled_from([("key-a",), ("key-b",), KEYS])


class LimiterMachine(_FakeRedisMachine):
    """Drives `RedisConcurrencyLimiter` against a model: key -> lease -> expiry."""

    leases = Bundle("leases")

    def __init__(self):
        super().__init__()
        self.limits = dict.fromkeys(KEYS, 0)
        self.held: dict[str, dict[str, float]] = {key: {} for key in KEYS}

    @initialize(limits=st.tuples(*(st.integers(0, 3) for _ in KEYS)))
    def set_limits(self, limits):
        self.limits = dict(zip(KEYS, limits, strict=True))

    def _sweep(self, key):
        self.held[key] = {lease: e for lease, e in self.held[key].items() if e > self.now}

    @rule(target=leases, keys=key_sets)
    def acquire(self, keys):
        lease = uuid4().hex
        for key in keys:
            self._sweep(key)
        full = [key for key in keys if len(self.held[key]) >= self.limits[key]]
        refused = self.run(self.limiter.acquire(lease, {key: self.limits[key] for key in keys}))
        assert refused == (full[0] if full else None), (refused, full)
        if full:
            return multiple()
        for key in keys:
            self.held[key][lease] = self.now + TTL
        return (keys, lease)

    @rule(entry=leases)
    def release(self, entry):
        keys, lease = entry
        expiry = max(self.held[key].pop(lease, 0) for key in keys)
        released = self.run(self.limiter.release(lease, list(keys)))
        if not expiry:
            assert not released, "released a lease twice"
        elif expiry > self.now:
            assert released, "a live lease was not released"
        # An expired lease may already be gone (swept, or the key expired).

    @rule(entry=leases)
    def refresh(self, entry):
        keys, lease = entry
        live = all(self.held[key].get(lease, 0) > self.now for key in keys)
        assert self.run(self.limiter.refresh(lease, list(keys))) == live
        if live:
            for key in keys:
                self.held[key][lease] = self.now + TTL

    @invariant()
    def counts_match(self):
        self.check_counts(
            {key: list(held.values()) for key, held in self.held.items()}, self.limits
        )
        for key, held in self.held.items():
            for lease, expiry in held.items():
                if expiry > self.now:
                    assert self.run(self.redis.zscore(key, lease)) == expiry, (key, lease)


@dataclass(eq=False)
class Held:
    """A request that holds (or held, until it expired) a slot of its token, model and owner."""

    token: int
    counter: str  # the public model name, or the unknown name itself
    expiry: float
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    finish: asyncio.Event = field(default_factory=asyncio.Event)
    task: "asyncio.Task[Any] | None" = None
    reply: Any = None  # what the view returns, or raises, once finished
    response: StreamingHttpResponse | None = None
    reader: Any = None
    chunks: list[bytes] = field(default_factory=list)
    fails: bool = False


class RequestMachine(_FakeRedisMachine):
    """Sends requests through the concurrency decorator, as views do."""

    names = Bundle("names")
    in_view = Bundle("in_view")
    streams = Bundle("streams")

    def __init__(self):
        super().__init__()
        self.setup = SimpleNamespace(config={}, names={}, limits={})
        self.tokens: list[Token] = []
        self.held: list[Held] = []
        self._start(patch("gateway.scheduler.get_limiter", return_value=self.limiter))
        self._start(patch("gateway.config.get_router_config", lambda: self.setup.config))

    @initialize(
        target=names, setup=router_configs(), token_limits=st.tuples(slot_limits, slot_limits)
    )
    def init(self, setup, token_limits):
        self.setup = setup
        self.tokens = [
            Token(id=i, name=f"token-{i}", user_id=OWNER, concurrent_requests_limit=limit)
            for i, limit in enumerate(token_limits, start=1)
        ]
        return multiple(*sorted(setup.names), UNKNOWN_MODEL)

    def _counter(self, name):
        return self.setup.names.get(name, name)

    def _limits(self):
        limits = {token_concurrency_key(t): t.concurrent_requests_limit for t in self.tokens}
        for counter in [*self.setup.limits, UNKNOWN_MODEL]:
            limit = self.setup.limits.get(counter)
            limits[_model_key(counter)] = limit or DEFAULT_MODEL_LIMIT
            # Not limited itself, but its requests also hold a slot of the model.
            limits[_owner_key(counter)] = limits[_model_key(counter)]
        return limits

    def _live(self, **match):
        return sum(
            h.expiry > self.now and all(getattr(h, k) == v for k, v in match.items())
            for h in self.held
        )

    def _view(self, held):
        @check_concurrency_limits
        async def view(request, **kwargs):
            held.entered.set()
            await held.finish.wait()
            if isinstance(held.reply, BaseException):
                raise held.reply
            return held.reply

        return view

    async def _entered_or_done(self, held):
        entered = asyncio.ensure_future(held.entered.wait())
        await asyncio.wait({held.task, entered}, return_when=asyncio.FIRST_COMPLETED)
        entered.cancel()
        await asyncio.gather(entered, return_exceptions=True)

    @rule(target=in_view, token=st.integers(0, 1), name=names)
    def send(self, token, name):
        held = Held(token, self._counter(name), self.now + TTL)
        token_full = self._live(token=token) >= self.tokens[token].concurrent_requests_limit
        model_limit = self._limits()[_model_key(held.counter)]
        model_full = self._live(counter=held.counter) >= model_limit
        view = self._view(held)
        kwargs = {"token": self.tokens[token], "pydantic_model": {"model": name}}
        held.task = self.loop.create_task(view(MagicMock(spec=ASGIRequest), **kwargs))
        self.run(self._entered_or_done(held))
        if not token_full and not model_full:
            assert held.entered.is_set() and not held.task.done()
            self.held.append(held)
            return held
        assert held.task.done() and not held.entered.is_set()
        response = held.task.result()
        assert response.status_code == HTTPStatus.TOO_MANY_REQUESTS, response.status_code
        expected = (
            "key_concurrency_limit_exceeded" if token_full else "model_concurrency_limit_exceeded"
        )
        assert json.loads(response.content)["error"]["code"] == expected, response.content
        return multiple()

    @rule(request=consumes(in_view), outcome=st.sampled_from(["response", "error", "cancel"]))
    def finish(self, request, outcome):
        self.held.remove(request)
        if outcome == "cancel":
            request.task.cancel()
            expected: type[BaseException] = asyncio.CancelledError
        else:
            request.reply = HttpResponse() if outcome == "response" else UpstreamError()
            request.finish.set()
            expected = UpstreamError
        try:
            result = self.run(request.task)
        except expected as error:
            assert outcome == "cancel" or error is request.reply
        else:
            assert outcome == "response" and result is request.reply, (outcome, result)

    @rule(
        target=streams,
        request=consumes(in_view),
        chunks=st.lists(st.sampled_from([b"", b"x", b"chunk"]), max_size=3),
        fails=st.booleans(),
    )
    def stream(self, request, chunks, fails):
        async def content():
            for chunk in chunks:
                yield chunk
            if fails:
                raise UpstreamError

        request.reply = StreamingHttpResponse(content())
        request.chunks, request.fails = list(chunks), fails
        request.finish.set()
        request.response = self.run(request.task)
        assert request.response is request.reply
        # Read it once, as Django's handler does.
        request.reader = request.response.streaming_content
        return request

    def _end(self, stream):
        self.run(_close(stream.response))
        self.held.remove(stream)
        return multiple()

    @rule(target=streams, stream=consumes(streams))
    def read(self, stream):
        expected = stream.chunks[0] if stream.chunks else END
        expired = stream.expiry <= self.now
        try:
            got = self.run(_next(stream.reader))
        except UpstreamError:
            assert expected is END and stream.fails, "the stream failed early"
            return self._end(stream)
        if expected is END or (expected and expired):
            # An expired lease stops the stream before the next non-empty chunk.
            assert got is END and not (expected is END and stream.fails), got
            return self._end(stream)
        assert got == expected, (got, expected)
        stream.chunks.pop(0)
        if expected:
            stream.expiry = self.now + TTL
        return stream

    @rule(stream=consumes(streams))
    def close(self, stream):
        self._end(stream)

    @invariant()
    def counts_match(self):
        limits = self._limits()
        expiries: dict[str, list[float]] = {key: [] for key in limits}
        for held in self.held:
            expiries[token_concurrency_key(self.tokens[held.token])].append(held.expiry)
            expiries[_model_key(held.counter)].append(held.expiry)
            expiries[_owner_key(held.counter)].append(held.expiry)
        self.check_counts(expiries, limits)

    def teardown(self):
        try:
            for held in self.held:
                if held.response is None:
                    held.task.cancel()
                    self.run(asyncio.gather(held.task, return_exceptions=True))
                else:
                    self.run(_close(held.response))
            for key in self._limits() if self.tokens else ():
                assert self.run(self.redis.zcard(key)) == 0, f"{key} left behind"
        finally:
            super().teardown()


@contextmanager
def _replaying(machine):
    """A machine to replay steps on, in the form Hypothesis prints a failing example."""
    state = machine()
    try:
        yield state
    finally:
        state.teardown()


@tag("property")
@override_settings(AQUEDUCT_CONCURRENCY_LEASE_TTL_SECONDS=TTL)
class LimiterProperties(SimpleTestCase):
    def test_limiter(self):
        run_state_machine_as_test(LimiterMachine)

    def test_double_release_is_refused_and_frees_nothing(self):
        with _replaying(LimiterMachine) as state:
            state.set_limits(limits=(1, 0))
            lease = state.acquire(keys=("key-a",))
            self.assertEqual(state.acquire(keys=("key-a",)), multiple())
            state.release(entry=lease)
            state.release(entry=lease)
            state.counts_match()
            self.assertNotEqual(state.acquire(keys=("key-a",)), multiple())
            state.counts_match()

    def test_refresh_at_the_ttl_is_refused_and_frees_the_slot(self):
        with _replaying(LimiterMachine) as state:
            state.set_limits(limits=(1, 0))
            lease = state.acquire(keys=("key-a",))
            state.advance(seconds=TTL - 1)
            state.refresh(entry=lease)  # in time: a full TTL from now
            state.advance(seconds=TTL - 1)
            state.counts_match()
            state.advance(seconds=1)
            state.refresh(entry=lease)  # refused: expired at exactly the TTL
            state.counts_match()
            self.assertNotEqual(state.acquire(keys=("key-a",)), multiple())
            state.counts_match()

    def test_a_refused_acquire_drops_expired_leases_of_every_key(self):
        with _replaying(LimiterMachine) as state:
            state.set_limits(limits=(0, 2))
            expired = state.acquire(keys=("key-b",))
            state.advance(seconds=1)
            state.acquire(keys=("key-b",))  # keeps the key itself from expiring
            state.advance(seconds=TTL - 1)
            self.assertEqual(state.acquire(keys=KEYS), multiple())
            state.release(entry=expired)
            state.counts_match()

    def test_late_release_leaves_the_replacement_lease(self):
        with _replaying(LimiterMachine) as state:
            state.set_limits(limits=(1, 0))
            expired = state.acquire(keys=("key-a",))
            state.advance(seconds=TTL)
            state.acquire(keys=("key-a",))
            state.release(entry=expired)
            state.counts_match()


@tag("property")
@override_settings(
    AQUEDUCT_TOKEN_CONCURRENT_REQUESTS_LIMIT_ENABLED=True,
    AQUEDUCT_MODEL_CONCURRENT_REQUESTS_LIMIT_ENABLED=True,
    AQUEDUCT_DEFAULT_MODEL_CONCURRENT_REQUESTS_LIMIT=DEFAULT_MODEL_LIMIT,
    AQUEDUCT_CONCURRENCY_LEASE_TTL_SECONDS=TTL,
)
class RequestProperties(SimpleTestCase):
    def test_requests(self):
        run_state_machine_as_test(RequestMachine)

    def test_stream_stopped_by_expiry_then_closed_holds_nothing(self):
        with _replaying(RequestMachine) as state:
            state.init(setup=_single_model(own_limit=1), token_limits=(1, 1))
            request = state.send(token=0, name="model-a")
            stream = state.stream(request=request, chunks=[b"x"], fails=False)
            state.advance(seconds=TTL)
            self.assertEqual(state.read(stream=stream), multiple())
            state.counts_match()

    def test_closing_an_unread_stream_frees_both_slots(self):
        with _replaying(RequestMachine) as state:
            state.init(setup=_single_model(own_limit=1), token_limits=(1, 1))
            request = state.send(token=0, name="dep-a1")
            stream = state.stream(request=request, chunks=[b"x"], fails=False)
            state.close(stream=stream)
            state.counts_match()
            self.assertNotEqual(state.send(token=0, name="model-a"), multiple())
            state.counts_match()


@tag("property")
@override_settings(AQUEDUCT_DEFAULT_MODEL_CONCURRENT_REQUESTS_LIMIT=7)
class ModelLimitProperties(SimpleTestCase):
    @given(router_configs())
    @example(_single_model(own_limit=1, router_default=3, aliases=["alias-a1"]))
    @example(_single_model())
    @example(_single_model(router_default=3))  # an unknown name still gets 7
    def test_every_name_of_a_model_shares_its_key_and_limit(self, setup):
        with patch("gateway.config.get_router_config", return_value=setup.config):
            for name, public in setup.names.items():
                self.assertEqual(model_concurrency_key(name), _model_key(public))
                expected = setup.limits[public]
                self.assertEqual(model_concurrency_limit(name), expected or 7, name)
            unknown_key = model_concurrency_key(UNKNOWN_MODEL)
            self.assertEqual(unknown_key, _model_key(UNKNOWN_MODEL))
            self.assertEqual(model_concurrency_limit(UNKNOWN_MODEL), 7)
            keys = {model_concurrency_key(public) for public in setup.limits}
            self.assertEqual(len(keys), len(setup.limits))


@tag("property")
@override_settings(AQUEDUCT_DEFAULT_TOKEN_CONCURRENT_REQUESTS_LIMIT=7)
class TokenLimitProperties(SimpleTestCase):
    @given(concurrency_limits, st.lists(limiters(), max_size=2))
    # A limit of 0 on the token used to refuse every request instead of falling back.
    @example(own_limit=0, fallbacks=[])
    @example(own_limit=0, fallbacks=[SimpleNamespace(concurrent_requests_limit=2)])
    def test_a_token_is_held_to_the_limit_it_resolves_to(self, own_limit, fallbacks):
        token = Token(id=1, name="token", concurrent_requests_limit=own_limit)
        with patch.object(Token, "_get_obj_hierarchy", return_value=fallbacks):
            enforced = token_concurrency_limit(token)
        resolved = LimitSet.from_objects(token, fallbacks).concurrent_requests_limit
        self.assertEqual(enforced, resolved)
        self.assertGreater(enforced, 0)
