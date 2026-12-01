"""Regression tests for per-timestep callback de-duplication.

These tests exercise ``Deisa._inspect_callbacks`` directly (no Ray cluster):
they drive ``has_new_timestep`` / ``has_seen_array`` by hand and assert that a
callback is not invoked twice for the same, already-consumed update.

Background: ``execute_callbacks`` calls ``_inspect_callbacks`` once per incoming
array within a timestep, while ``has_new_timestep`` is only cleared when the
timestep advances. Without per-callback bookkeeping, a callback whose own arrays
had already been handled would be re-invoked every time an unrelated array of
the same timestep arrived.
"""

from collections import deque
import asyncio
import threading

import pytest

from deisa.ray.types import Window, _CallbackConfig
from deisa.ray.window_handler import Deisa

_CREATED_HANDLERS: list[Deisa] = []


@pytest.fixture(autouse=True)
def _reset_callback_runtime():
    """Drop per-loop callback state created by direct ``_inspect_callbacks`` tests."""
    yield
    while _CREATED_HANDLERS:
        _CREATED_HANDLERS.pop()._reset_callback_runtime()


async def _inspect_and_drain(d, timestep):
    d._inspect_callbacks(timestep)
    await d._drain_callback_tasks()


def _inspect(d, timestep):
    """Dispatch callbacks for ``timestep`` and wait for them (unit-test helper)."""
    asyncio.run(_inspect_and_drain(d, timestep))


def _make_deisa(names):
    d = Deisa()
    _CREATED_HANDLERS.append(d)
    # _determine_callback_args reads from queue_per_array; seed one element.
    for name in names:
        d.queue_per_array[name] = deque([object()], maxlen=1)
    return d


def _register(d, names, when):
    calls = []

    def callback(**kwargs):
        calls.append(kwargs)

    d.registered_callbacks.append(
        _CallbackConfig(
            simulation_callback=callback,
            arrays_description=[Window(n) for n in names],
            exception_handler=lambda exc: None,
            when=when,
        )
    )
    return calls


def test_and_single_array_fires_once_per_timestep():
    """A single-array AND callback must not re-fire for every other array
    streamed on the same timestep."""
    d = _make_deisa(["a"])
    calls = _register(d, ["a"], "AND")

    d.has_seen_array["a"] = True
    d.has_new_timestep["a"] = True

    for _ in range(8):  # 8 inspections on the same timestep
        _inspect(d, 10)
    assert len(calls) == 1

    # A newer timestep allows it to fire again.
    d.has_new_timestep["a"] = True
    _inspect(d, 11)
    assert len(calls) == 2


def test_and_multi_array_fires_once_when_all_updated():
    d = _make_deisa(["a", "b"])
    calls = _register(d, ["a", "b"], "AND")

    d.has_seen_array["a"] = d.has_seen_array["b"] = True
    d.has_new_timestep["a"] = True
    _inspect(d, 5)  # only "a" is new -> no call
    assert len(calls) == 0

    d.has_new_timestep["b"] = True
    for _ in range(5):
        _inspect(d, 5)  # all new -> exactly one call
    assert len(calls) == 1


def test_or_fires_once_per_updated_array_not_once_per_inspection():
    d = _make_deisa(["a", "b"])
    calls = _register(d, ["a", "b"], "OR")

    d.has_seen_array["a"] = d.has_seen_array["b"] = True

    d.has_new_timestep["a"] = True
    _inspect(d, 3)  # "a" updated -> one call
    assert len(calls) == 1
    for _ in range(5):
        _inspect(d, 3)  # nothing new -> no extra call
    assert len(calls) == 1

    d.has_new_timestep["b"] = True
    _inspect(d, 3)  # "b" updated -> one call
    assert len(calls) == 2
    for _ in range(5):
        _inspect(d, 3)
    assert len(calls) == 2


def test_or_warmup_batch_collapses_into_one_call():
    """Before every array has been seen at least once, updates that are already
    pending are consumed together by a single call (this reproduces the
    ``2 * N - 1`` counts asserted in tests/test_when.py)."""
    d = _make_deisa(["a", "b"])
    calls = _register(d, ["a", "b"], "OR")

    d.has_new_timestep["a"] = True
    d.has_seen_array["a"] = True
    _inspect(d, 0)  # "b" never seen -> suppressed, "a" not consumed
    assert len(calls) == 0

    d.has_new_timestep["b"] = True
    d.has_seen_array["b"] = True
    _inspect(d, 0)  # batch {a, b} -> a single call
    assert len(calls) == 1
    for _ in range(5):
        _inspect(d, 0)
    assert len(calls) == 1


def test_callbacks_do_not_consume_each_others_updates():
    """Two callbacks sharing an array each get their own update view."""
    d = _make_deisa(["a"])
    d.has_seen_array["a"] = True
    and_calls = _register(d, ["a"], "AND")
    or_calls = _register(d, ["a"], "OR")

    d.has_new_timestep["a"] = True
    _inspect(d, 0)

    assert len(and_calls) == 1
    assert len(or_calls) == 1


def test_inspect_callbacks_dispatches_concurrently():
    """A slow callback must not delay the next eligible callback.

    This is the unit-level counterpart of the Dask backend behaviour: a
    callback is handed to a worker thread, so another callback can run while
    the first one is still computing.
    """
    d = _make_deisa(["a"])
    release = threading.Event()
    started = threading.Event()
    order: list[str] = []

    def blocking_callback(**kwargs):
        started.set()
        assert release.wait(timeout=10), "second callback never ran while the first was blocked"
        order.append("blocking")

    def releasing_callback(**kwargs):
        order.append("releasing")
        release.set()

    d.registered_callbacks.extend(
        [
            _CallbackConfig(
                simulation_callback=blocking_callback,
                arrays_description=[Window("a")],
                exception_handler=lambda exc: None,
                when="AND",
            ),
            _CallbackConfig(
                simulation_callback=releasing_callback,
                arrays_description=[Window("a")],
                exception_handler=lambda exc: None,
                when="AND",
            ),
        ]
    )
    d.has_seen_array["a"] = True
    d.has_new_timestep["a"] = True

    async def scenario():
        d._inspect_callbacks(0)
        assert await asyncio.to_thread(started.wait, 10), "blocking callback was never dispatched"
        await d._drain_callback_tasks()

    asyncio.run(scenario())

    assert order == ["releasing", "blocking"]
