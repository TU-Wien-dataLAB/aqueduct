"""Hypothesis strategies shared by the property tests (tagged "property").

A strategy generates test inputs. Each one here describes a kind of value the gateway
handles, so tests across apps draw from the same definitions.
"""

from types import SimpleNamespace
from typing import Any

from hypothesis import strategies as st

from management.models import Usage

# The largest count a `PositiveIntegerField` (as on `Request`) holds on every database.
MAX_TOKEN_COUNT = 2**31 - 1

token_counts = st.integers(min_value=0, max_value=MAX_TOKEN_COUNT)
usages = st.builds(Usage, token_counts, token_counts, token_counts, token_counts)

# Values an upstream might send where a token count belongs, other than a valid count.
invalid_token_counts = (
    st.integers(max_value=-1)
    | st.floats(allow_nan=True)
    | st.booleans()
    | st.text(max_size=5)
    | st.lists(st.integers(), max_size=2)
    | st.dictionaries(st.text(max_size=3), st.integers(), max_size=2)
)
any_token_count = st.none() | token_counts | invalid_token_counts

_USAGE_KEYS = [
    "prompt_tokens",
    "completion_tokens",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "reasoning_tokens",
    "prompt_tokens_details",
    "completion_tokens_details",
    "input_tokens_details",
    "output_tokens_details",
    "tokens",
    "usage",
    "meta",
    "response",
]
# Arbitrary JSON, biased towards the keys that carry usage, so the nesting the
# parser looks at is reached often.
json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=5),
    lambda children: (
        st.lists(children, max_size=3)
        | st.dictionaries(st.sampled_from(_USAGE_KEYS) | st.text(max_size=3), children, max_size=4)
    ),
    max_leaves=20,
)
upstream_json_payloads = st.dictionaries(
    st.sampled_from(["usage", "meta", "response", "id"]), json_values, max_size=3
)

# Rate limits as a Token, Team, UserProfile or Org stores them; None means unset.
per_minute_limits = st.none() | st.integers(min_value=1, max_value=10**6)
hourly_multipliers = st.none() | st.integers(min_value=1, max_value=60)
daily_multipliers = st.none() | st.integers(min_value=1, max_value=1440)
concurrency_limits = st.none() | st.integers(min_value=0, max_value=1000)


@st.composite
def limiters(draw: st.DrawFn, name: str = "limiter") -> Any:
    """A stand-in for a limit-carrying model (Token, Team, ...), with any fields set."""
    return SimpleNamespace(
        name=name,
        requests_per_minute=draw(per_minute_limits),
        input_tokens_per_minute=draw(per_minute_limits),
        output_tokens_per_minute=draw(per_minute_limits),
        concurrent_requests_limit=draw(concurrency_limits),
        hourly_limit_multiplier=draw(hourly_multipliers),
        daily_limit_multiplier=draw(daily_multipliers),
    )


# Concurrency limits for the concurrency tests: small on purpose, so slots fill up.
slot_limits = st.integers(min_value=1, max_value=3)


@st.composite
def router_configs(draw: st.DrawFn) -> Any:
    """A router config with 1-3 public models, and what a test needs to know about it.

    Each model has 0-2 aliases and 1-2 deployments (entries sharing its `model_name`, with
    distinct `model_info.id`s), and maybe a `max_parallel_requests` on its first entry,
    the one the gateway reads. The router may set `default_max_parallel_requests`.
    All names, aliases and IDs are distinct. Returns `config`, `names` (every name the
    config accepts -> its public name) and `limits` (public name -> its configured limit,
    the router default applied, or None).
    """
    router_default = draw(st.none() | slot_limits)
    model_list: list[dict[str, Any]] = []
    names: dict[str, str] = {}
    limits: dict[str, int | None] = {}
    for letter in "abc"[: draw(st.integers(min_value=1, max_value=3))]:
        public = f"model-{letter}"
        aliases = [f"alias-{letter}{i}" for i in range(1, draw(st.integers(0, 2)) + 1)]
        ids = [f"dep-{letter}{i}" for i in range(1, draw(st.integers(1, 2)) + 1)]
        own_limit = draw(st.none() | slot_limits)
        first: dict[str, Any] = {"id": ids[0]}
        if aliases:
            first["aliases"] = aliases
        if own_limit is not None:
            first["max_parallel_requests"] = own_limit
        model_list.append({"model_name": public, "model_info": first})
        model_list += [{"model_name": public, "model_info": {"id": id_}} for id_ in ids[1:]]
        names.update(dict.fromkeys([public, *aliases, *ids], public))
        limits[public] = own_limit if own_limit is not None else router_default
    config: dict[str, Any] = {"model_list": model_list}
    if router_default is not None:
        config["default_max_parallel_requests"] = router_default
    return SimpleNamespace(config=config, names=names, limits=limits)
