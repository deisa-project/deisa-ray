"""Analytics-side window handler and callback execution loop.

:class:`Deisa` is the object analytics code instantiates. It registers one or
more callbacks, connects lazily to Ray, keeps a sliding window per array, and
dispatches callbacks as arrays arrive from the head actor. Callbacks run as
asyncio tasks that execute the user function in a worker thread, so the receive
loop is not blocked by a slow callback. Feedback values published with
:meth:`Deisa.set` are stored on the head actor for the simulation bridges.
"""

import asyncio
import contextlib
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any, Literal, cast

import dask
import dask.array as da
from deisa.core import IDeisa

import ray
from deisa.ray._scheduler import deisa_ray_get
from deisa.ray.config import distributed_scheduling_enabled_from_env
from deisa.ray.head_node import HeadNodeActor
from deisa.ray.types import (
    ActorID,
    CallbackArgs,
    DeisaArray,
    RayActorHandle,
    Window,
    _CallbackConfig,
)
from deisa.ray.utils import get_head_actor_options, get_ray_address
from ray.util.dask import ray_dask_get

Callback = IDeisa.Callback
ExceptionHandler = IDeisa.ExceptionHandler
_default_exception_handler = IDeisa._IDeisa__default_exception_handler


def _ray_start_impl(timeout: float = 200.0, retry_interval: float = 1.0) -> None:
    """
    Default Ray startup procedure used by :class:`Deisa`.

    Parameters
    ----------
    timeout : float, optional
        Maximum time in seconds to wait for Ray initialization. Defaults to
        ``200.0``.
    retry_interval : float, optional
        Maximum time in seconds to wait between initialization attempts.
        Defaults to ``1.0``.

    Raises
    ------
    TimeoutError
        If Ray cannot be initialized before ``timeout`` elapses.

    Notes
    -----
    Returns immediately when Ray is already initialized. Otherwise it calls
    ``ray.init`` with the address from :func:`~deisa.ray.utils.get_ray_address`
    (or ``"auto"``), minimal driver logging, and retries until the deadline.
    """
    if ray.is_initialized():
        return

    start_time = time.monotonic()
    last_exception = None

    while time.monotonic() - start_time < timeout:
        try:
            ray.init(
                address=get_ray_address() or "auto",
                log_to_driver=False,
                logging_level=logging.ERROR,
            )
            return

        except Exception as exc:
            last_exception = exc

            elapsed = time.monotonic() - start_time
            remaining = timeout - elapsed

            if remaining <= 0:
                break

            time.sleep(min(retry_interval, remaining))

    raise TimeoutError(f"Failed to initialize Ray within {timeout} seconds.") from last_exception


def _with_timestep(array: da.Array, timestep: int) -> DeisaArray:
    """
    Wrap a Dask array as a :class:`DeisaArray` tagged with a timestep.

    Parameters
    ----------
    array : dask.array.Array
        Array produced by the head actor.
    timestep : int
        Simulation timestep associated with ``array``.

    Returns
    -------
    DeisaArray
        Array view preserving the original graph metadata and exposing the
        timestep through :attr:`DeisaArray.timestep`.
    """
    return DeisaArray(
        array.dask,
        array.name,
        array.chunks,
        dtype=array.dtype,
        meta=getattr(array, "_meta", None),
        shape=array.shape,
        t=timestep,
    )


def _run_coroutine_blocking(coro: Any) -> None:
    """
    Run ``coro`` to completion from synchronous code.

    Parameters
    ----------
    coro : Coroutine
        Coroutine to execute.

    Notes
    -----
    When the calling thread has no running event loop, the coroutine runs there
    with :func:`asyncio.run`. When a loop is already running in that thread
    (e.g. Jupyter), blocking it would deadlock, so the coroutine runs in a
    helper thread with its own loop; any exception is re-raised in the caller.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return

    error: list[BaseException] = []

    def _run_loop() -> None:
        try:
            asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller thread
            error.append(exc)

    thread = threading.Thread(target=_run_loop, name="deisa-analytics-loop")
    thread.start()
    thread.join()
    if error:
        raise error[0]


class Deisa(IDeisa):
    """
    Entry point that orchestrates analytics callbacks on Ray.

    The handler is cheap to construct: Ray is not touched until a callback is
    registered or :meth:`execute_callbacks` runs. Once connected, it creates
    the global head actor, declares whether distributed scheduling is enabled,
    and then serves arrays published by the simulation bridges.

    Callback arrays are ``DeisaArray`` instances, which are Dask arrays tagged
    with the timestep that produced them. Each callback receives one
    ``list[DeisaArray]`` keyword argument per requested :class:`Window`, ordered
    oldest to newest.

    Callbacks are dispatched asynchronously: once a callback is eligible, it
    becomes an asyncio task that runs the user function in a worker thread,
    while the execution loop immediately resumes pulling arrays. This matches
    the Dask backend, where a slow analytics callback does not stall delivery of
    subsequent timesteps. ``execute_callbacks`` waits for all in-flight
    callbacks before returning.

    Feedback in the analytics-to-simulation direction is published with
    :meth:`set` and read collectively with
    :meth:`deisa.ray.bridge.Bridge.get`.
    """

    def __init__(
        self,
        feedback_queue_size: int = 1024,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """
        Initialize handler state without touching Ray.

        Parameters
        ----------
        feedback_queue_size : int, optional
            Maximum number of feedback entries retained per key on the head
            actor. Defaults to ``1024``.
        ray_start : Callable[[], None], optional
            Custom callable used to start Ray. Passed as a keyword-only hook
            and defaults to :func:`_ray_start_impl`.
        max_simulation_ahead : int, optional
            Number of timesteps the analytics may lag behind the simulation.
            Stored on the handler and forwarded to the head actor; the current
            head actor records it but does not enforce a limit. Defaults to
            ``1``.
        *args, **kwargs : Any
            Additional positional arguments are ignored. Unknown keyword
            arguments raise :class:`TypeError`.

        Notes
        -----
        The distributed-scheduling flag is read from the environment here, but
        no Ray resources are created. See :mod:`deisa.ray.config`.
        """
        ray_start: Callable[[], None] | None = kwargs.pop("ray_start", None)
        max_simulation_ahead: int = kwargs.pop("max_simulation_ahead", 1)
        if kwargs:
            unexpected = next(iter(kwargs))
            raise TypeError(f"Deisa.__init__() got an unexpected keyword argument '{unexpected}'")

        # cheap constructor: no Ray side effects
        self._experimental_distributed_scheduling_enabled = distributed_scheduling_enabled_from_env()

        # Do NOT mutate global config here if you want cheap unit tests;
        # do it when connecting, or inject it similarly.
        self._ray_start = ray_start or _ray_start_impl

        self._connected = False
        self.node_actors: dict[ActorID, RayActorHandle] = {}
        self.registered_callbacks: list[_CallbackConfig] = []
        self.max_simulation_ahead: int = max_simulation_ahead
        self.feedback_queue_size: int = feedback_queue_size
        self.has_new_timestep: dict[str, bool] = defaultdict(bool)
        self.has_seen_array: dict[str, bool] = defaultdict(bool)
        self.queue_per_array: dict[str, deque] = {}

        # Callback execution runtime. ``execute_callbacks`` runs an asyncio loop
        # (in the calling thread when possible), so each eligible callback is an
        # asyncio task that awaits ``asyncio.to_thread``. A fatal failure
        # completes ``_callback_failure_future``, which the receive coroutine
        # waits on alongside the head actor lookup: no polling is needed.
        self._callback_failure_future: asyncio.Future | None = None
        self._callback_tasks: set[asyncio.Task] = set()
        # Fatal callback errors (TimeoutError / AssertionError, or a raising
        # exception handler) re-raised by the execution loop.
        self._callback_errors: list[BaseException] = []

    def _ensure_connected(self) -> None:
        """
        Ensure the handler is connected to Ray and has a head actor ready.

        Notes
        -----
        Starts Ray (if needed), creates the head actor, and exchanges
        configuration so that scheduling actors can register themselves.
        """
        if self._connected:
            return

        # Side effects begin here (only once)
        self._ray_start()

        # head is created
        self._create_head_actor()
        # readiness gate for head actor - only return when its alive
        ray.get(
            self.head.exchange_config.remote(
                {"experimental_distributed_scheduling_enabled": self._experimental_distributed_scheduling_enabled}
            )
        )
        self._connected = True

    def _dask_config(self):
        """
        Return the Dask scheduler config needed while executing analytics callbacks.

        The scheduler is intentionally scoped by callers with Dask's config
        context manager. Leaving it set globally in the driver process leaks
        into unrelated Dask computations in later tests or user code.
        """
        if self._experimental_distributed_scheduling_enabled:
            return dask.config.set(scheduler=deisa_ray_get, dataframe__shuffle__method="tasks")
        return dask.config.set(scheduler=ray_dask_get, dataframe__shuffle__method="tasks")

    def _create_head_actor(self) -> None:
        """
        Instantiate the head actor that coordinates array delivery.

        Notes
        -----
        Uses :func:`get_head_actor_options` to pin the actor to the Ray head node
        with a detached lifetime so that analytics can connect later.
        """
        self.head = HeadNodeActor.options(**get_head_actor_options()).remote(
            max_simulation_ahead=self.max_simulation_ahead,
            feedback_queue_size=self.feedback_queue_size,
        )

    def register(
        self,
        *callback_args: CallbackArgs,
        exception_handler: ExceptionHandler = _default_exception_handler,
        when: Literal["AND", "OR"] = "AND",
    ) -> Callable:
        """
        Decorator that registers a sliding-window analytics callback.

        Parameters
        ----------
        *callback_args : CallbackArgs
            Array descriptions the callback should receive.
        exception_handler : Callable, optional
            Handler invoked when the user callback raises. Defaults to
            ``IDeisa._IDeisa__default_exception_handler`` from
            ``deisa.core``. ``TimeoutError`` and ``AssertionError`` are
            re-raised by the execution loop instead of being handled.
        when : Literal["AND", "OR"], optional
            Governs whether all requested arrays (``"AND"``) or any newly
            updated requested array (``"OR"``) may trigger the callback.
            Defaults to ``"AND"``.

        Returns
        -------
        Callable
            Decorator that registers ``simulation_callback`` with the window
            handler.
        """

        def deco(fn):
            """
            Register ``fn`` as an analytics callback.

            Parameters
            ----------
            fn : Callable
                Callback function to register.

            Returns
            -------
            Callable
                The original callback function.
            """
            return self.register_callback(
                fn,
                *callback_args,
                exception_handler=exception_handler,
                when=when,
            )

        return deco

    def register_callback(
        self,
        callback: Callback,
        *callback_args: CallbackArgs,
        exception_handler: ExceptionHandler = _default_exception_handler,
        when: Literal["AND", "OR"] = "AND",
    ) -> Callable:
        """
        Register the analytics callback and array descriptions.

        Parameters
        ----------
        callback : Callable
            Function to run for each analyzed timestep. It receives one
            keyword argument per requested window; each value is a list of
            ``DeisaArray`` objects ordered oldest to newest. The timestep is
            available as ``array.t`` (or ``array.timestep``).
        *callback_args : CallbackArgs
            Descriptions of the arrays to stream to the callback. Each entry
            may be a :class:`~deisa.ray.types.Window` (with an optional
            sliding-window size) or a plain array name, which is treated as
            ``Window(name, size=1)``.
        exception_handler : Callable, optional
            Handler invoked when the callback raises. Defaults to the
            ``deisa.core`` handler, which prints the exception and lets
            analytics continue.
        when : Literal['AND', 'OR']
            Controls when a callback with several arrays runs. ``"AND"`` calls
            it once per analyzed timestep, but only when every requested array
            has new data. ``"OR"`` calls it once for each requested array that
            has new data, provided every requested array has been seen at
            least once; arrays without new data reuse their latest window.

        Returns
        -------
        Callable
            The original callback, allowing decorator-style usage.

        Notes
        -----
        Registration connects to Ray if the handler is not connected yet, so
        the head actor exists before the simulation starts sending data.
        """
        arrays_spec = []
        for callback_arg in callback_args:
            if isinstance(callback_arg, Window):
                arrays_spec.append(callback_arg)
            elif isinstance(callback_arg, str):
                arrays_spec.append(Window(callback_arg, size=1))

        self._ensure_connected()  # connect + handshake before accepting callbacks
        cfg = _CallbackConfig(
            simulation_callback=callback,
            arrays_description=arrays_spec,
            exception_handler=exception_handler,
            when=when,
        )
        self.registered_callbacks.append(cfg)
        return callback

    def _generate_queue_per_array(self):
        """
        Prepare per-array queues that respect declared window sizes.

        Notes
        -----
        Each queue is a :class:`collections.deque` with ``maxlen`` matching the
        largest window requested for that array.
        """
        for cb_cfg in self.registered_callbacks:
            description = cb_cfg.arrays_description
            for array_window in description:
                name = array_window.name
                window_size: int = array_window.size if array_window.size is not None else 1

                if name in self.queue_per_array:
                    if self.queue_per_array[name].maxlen < window_size:
                        self.queue_per_array[name] = deque(maxlen=window_size)
                    else:
                        pass
                else:
                    self.queue_per_array[name] = deque(maxlen=window_size)

    def execute_callbacks(
        self,
    ) -> None:
        """
        Execute the registered simulation callback loop.

        Raises
        ------
        RuntimeError
            If no callback has been registered, or if arrays arrive with a
            timestep older than the timestep currently being analyzed.

        Notes
        -----
        The loop marks analytics as ready, allocates one queue per requested
        array, and pulls arrays from the head actor. It analyzes all callbacks
        for timestep ``i`` when it first sees an array from a later timestep
        (or the close sentinel), then keeps that later array for the next
        round. Callbacks may be several; each is evaluated independently with
        its own ``when`` policy.

        Callbacks are not awaited one after another: each eligible invocation
        becomes an asyncio task running the user function in a worker thread,
        so the receive loop keeps consuming arrays. This method returns only
        once every dispatched callback has finished (or once a fatal callback
        failure has been re-raised).
        """
        # ensure connected to ray cluster
        self._ensure_connected()

        _run_coroutine_blocking(self._execute_callbacks_async())

    async def _execute_callbacks_async(self) -> None:
        """Async body of :meth:`execute_callbacks`."""
        with self._dask_config():
            # signal analytics ready to start
            await self.head.set_analytics_ready_for_execution.remote()

            # Analytics is meaningless without at least one callback, so fail
            # before waiting for simulation data that nobody would consume.
            if not self.registered_callbacks:
                raise RuntimeError("Please register at least one callback before calling execute_callbacks()")

            # generate one queue per array which cleanly handles the window size
            self._generate_queue_per_array()
            self._ensure_callback_runtime()

            # Dispatch callbacks as asyncio tasks, then wait for every in-flight
            # callback before returning, even when the loop aborts because a
            # bridge violated the ordering contract.
            try:
                await self._run_callback_loop_async()
            finally:
                try:
                    await self._drain_callback_tasks()
                finally:
                    self._reset_callback_runtime()

    async def _run_callback_loop_async(self) -> None:
        """
        Pull arrays from the head actor and dispatch eligible callbacks.

        Notes
        -----
        Callbacks are asyncio tasks running concurrently with this loop. Each
        call receives a snapshot of the requested windows taken at dispatch
        time, so later timesteps sliding into a deque cannot change what a
        running callback reads.

        A fatal callback failure completes ``_callback_failure_future``; the
        array fetch waits on that future and the actor lookup together, so the
        loop aborts immediately without polling.
        """
        # get first array to kickstart the process
        # - Add to queue, mark as new timestep arrived
        name, arr_timestep, array = await self._get_next_array_async()
        if name == "__deisa_last_iteration_array":
            return

        queue = self.queue_per_array.get(name)
        if queue is not None:
            queue.append(_with_timestep(array, arr_timestep))
            self.has_new_timestep[name] = True
            self.has_seen_array[name] = True

        end_reached = False
        while not end_reached:
            # inner while loop stops once a bigger timestep has been pushed to queue
            # WARNING: this loop assumes no array from timestep i+1 can
            # be placed before an array from timestep i. That assumption
            # is violated by embarrassingly parallel workflows in which
            # ranks advance independently; without it, deciding when to
            # analyze a timestep (and managing memory) becomes much more
            # complex.
            current_timestep = arr_timestep
            while True:
                self._inspect_callbacks(current_timestep)
                name, arr_timestep, array = await self._get_next_array_async()
                # The callback contract requires sequential flow; seeing an
                # older timestep means a bridge violated the send order.
                if arr_timestep < current_timestep:
                    raise RuntimeError(
                        f"Logical flow of data was violated. Timestep {arr_timestep} sent after timestep {current_timestep}. Exiting..."
                    )
                if name == "__deisa_last_iteration_array":
                    end_reached = True
                    # Report the sentinel timestep so an interactive run
                    # shows that the loop ended normally.
                    print(f"Simulation closed at timestep: {arr_timestep}", flush=True)
                    break
                # simulation has produced a higher timestep -> process all arrays for current_timestep
                if arr_timestep > current_timestep:
                    break

                queue = self.queue_per_array.get(name)
                if queue is not None:
                    queue.append(_with_timestep(array, arr_timestep))
                    self.has_new_timestep[name] = True
                    self.has_seen_array[name] = True

            # set all new timesteps to be false
            for queue in self.has_new_timestep:
                self.has_new_timestep[queue] = False

            # add the first "bigger" timestep back into queue and set new_timestep flag
            if not end_reached:
                queue = self.queue_per_array.get(name)
                if queue is not None:
                    queue.append(_with_timestep(array, arr_timestep))
                    self.has_new_timestep[name] = True
                    self.has_seen_array[name] = True

    async def _get_next_array_async(self) -> tuple[str, int, da.Array]:
        """
        Fetch the next ready array, racing the actor lookup with failures.

        Returns
        -------
        tuple[str, int, da.Array]
            ``(array_name, timestep, array)`` as returned by the head actor.

        Raises
        ------
        BaseException
            The first fatal callback exception recorded by a callback task.

        Notes
        -----
        Both the head actor call and the failure future are awaited together.
        If a callback fails, the pending actor call is cancelled (``ray.cancel``
        on an actor task cancels only that coroutine, not the actor) so no
        ``get_next_array`` waiter is left behind on the head actor.
        """
        self._ensure_callback_runtime()
        failure = self._callback_failure_future
        assert failure is not None
        self._raise_if_callback_failed()

        ref = self.head.get_next_array.remote()
        array_future = asyncio.wrap_future(ref.future())
        try:
            done, _ = await asyncio.wait({array_future, failure}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            self._abandon_array_ref(ref, array_future)
            raise

        if failure in done:
            self._abandon_array_ref(ref, array_future)
            self._raise_if_callback_failed()
            # Defensive: a completed failure future always has an error.
            raise RuntimeError("Analytics callback failed")

        return cast("tuple[str, int, da.Array]", array_future.result())

    def _abandon_array_ref(self, ref: Any, array_future: asyncio.Future) -> None:
        """
        Drop an in-flight ``get_next_array`` call without leaking a waiter.

        Parameters
        ----------
        ref : ray.ObjectRef
            Reference returned by the head actor call.
        array_future : asyncio.Future
            Asyncio wrapper of that reference.

        Notes
        -----
        Cancelling the asyncio wrapper does not cancel the underlying Ray actor
        task. ``ray.cancel`` (without ``force``) cancels the actor coroutine
        itself, which releases its ``arrays_ready`` waiter; the head actor keeps
        running and serving other calls.
        """
        if array_future.cancelled():
            return
        if array_future.done():
            # Retrieve a potential exception so asyncio does not log an
            # "exception was never retrieved" warning while we abort.
            array_future.exception()
            return

        array_future.cancel()
        with contextlib.suppress(Exception):
            ray.cancel(ref)

    def _inspect_callbacks(self, current_timestep: int) -> None:
        """
        Dispatch every registered callback whose trigger condition holds.

        Parameters
        ----------
        current_timestep : int
            Timestep whose collected arrays are being analyzed.

        Notes
        -----
        Per-callback state is reset whenever ``current_timestep`` advances, so
        a callback can fire again for the new timestep. Eligible callbacks
        become asyncio tasks and are not awaited here; the arguments are
        snapshotted before dispatch. ``TimeoutError``, ``AssertionError`` and
        exception-handler failures are recorded and re-raised by the execution
        loop; every other exception is passed to the callback's configured
        ``exception_handler`` in the worker thread.
        """
        # inspect what callbacks can be called
        for cb_cfg in self.registered_callbacks:
            # New timestep -> reset this callback's per-timestep bookkeeping so
            # it can fire again for the new timestep.
            if cb_cfg.state_timestep != current_timestep:
                cb_cfg.state_timestep = current_timestep
                cb_cfg.fired_this_timestep = False
                cb_cfg.consumed_names = set()

            if not self._should_call(cb_cfg):
                continue

            # Snapshot the arrays to pass to the callback, sharing the same
            # trigger policy as the synchronous implementation: the worker
            # thread must not observe a window that slides underneath it.
            description_arrays_needed = cb_cfg.arrays_description
            callback_args: dict[str, list[DeisaArray]] = self._determine_callback_args(description_arrays_needed)
            self._dispatch_callback(cb_cfg, callback_args)
            self._raise_if_callback_failed()

    def _ensure_callback_runtime(self) -> None:
        """
        Bind callback bookkeeping to the currently running asyncio loop.

        Notes
        -----
        ``execute_callbacks`` calls this once for its loop. ``_inspect_callbacks``
        also calls it so unit tests can drive callbacks directly with
        ``asyncio.run``; a new loop (e.g. a second unit-test invocation) resets
        the futures and task set of the previous one.
        """
        loop = asyncio.get_running_loop()
        failure = self._callback_failure_future
        if failure is None or failure.get_loop() is not loop:
            self._callback_failure_future = loop.create_future()
            self._callback_tasks = set()
            self._callback_errors = []

    def _reset_callback_runtime(self) -> None:
        """Forget the per-run callback runtime after a loop has finished."""
        self._callback_failure_future = None
        self._callback_tasks = set()
        self._callback_errors = []

    def _dispatch_callback(self, cb_cfg: _CallbackConfig, callback_args: dict[str, list[DeisaArray]]) -> None:
        """
        Turn one callback invocation into an asyncio task.

        Parameters
        ----------
        cb_cfg : _CallbackConfig
            Registered callback to invoke.
        callback_args : dict[str, list[DeisaArray]]
            Snapshot of the windowed arrays passed to the callback.
        """
        self._ensure_callback_runtime()
        loop = asyncio.get_running_loop()
        task = loop.create_task(self._run_callback(cb_cfg, callback_args))
        self._callback_tasks.add(task)
        task.add_done_callback(self._callback_tasks.discard)

    async def _run_callback(self, cb_cfg: _CallbackConfig, callback_args: dict[str, list[DeisaArray]]) -> None:
        """
        Await one callback invocation and classify its failure.

        Parameters
        ----------
        cb_cfg : _CallbackConfig
            Registered callback to invoke.
        callback_args : dict[str, list[DeisaArray]]
            Snapshot of the windowed arrays passed to the callback.

        Notes
        -----
        The user function runs in a worker thread via :func:`asyncio.to_thread`,
        exactly like the Dask backend. ``TimeoutError`` and ``AssertionError``
        signal a broken runtime contract rather than a user-code failure, so
        they are recorded and re-raised in the execution loop. Every other
        exception is passed to the callback's configured handler; a handler
        that raises is itself treated as fatal.
        """
        try:
            await asyncio.to_thread(self._invoke_callback, cb_cfg, callback_args)
        except asyncio.CancelledError:
            # Loop shutdown / outer cancellation must not be mistaken for a
            # user callback failure.
            raise
        except BaseException as exc:
            # Includes fatal callback errors and exceptions raised by the
            # exception handler itself.
            self._record_callback_failure(exc)

    def _invoke_callback(self, cb_cfg: _CallbackConfig, callback_args: dict[str, list[DeisaArray]]) -> None:
        """
        Run the user callback in a worker thread.

        Parameters
        ----------
        cb_cfg : _CallbackConfig
            Registered callback to invoke.
        callback_args : dict[str, list[DeisaArray]]
            Snapshot of the windowed arrays passed to the callback.
        """
        try:
            cb_cfg.simulation_callback(**callback_args)
        except (TimeoutError, AssertionError):
            # Runtime-contract failures are re-raised to ``_run_callback``.
            raise
        except BaseException as exc:
            cb_cfg.exception_handler(exc)

    def _record_callback_failure(self, exc: BaseException) -> None:
        """
        Record a fatal callback failure and wake the array-receive loop.

        Parameters
        ----------
        exc : BaseException
            Failure to re-raise in the callback loop.
        """
        self._callback_errors.append(exc)
        failure = self._callback_failure_future
        if failure is not None and not failure.done():
            failure.set_result(None)

    async def _drain_callback_tasks(self) -> None:
        """
        Wait until every dispatched callback task has completed.

        Raises
        ------
        BaseException
            The first fatal callback failure recorded while waiting.
        """
        tasks = tuple(self._callback_tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._raise_if_callback_failed()

    def _raise_if_callback_failed(self) -> None:
        """
        Re-raise the first fatal callback failure, if any.

        Raises
        ------
        BaseException
            The first exception recorded by a callback task.
        """
        if self._callback_errors:
            raise self._callback_errors[0]

    def _determine_callback_args(self, description_of_arrays_needed) -> dict[str, list[DeisaArray]]:
        """
        Build the kwargs passed to a simulation callback.

        Parameters
        ----------
        description_of_arrays_needed : Sequence[Window]
            Array descriptions requested by the callback.

        Returns
        -------
        dict[str, List[DeisaArray]]
            Mapping from array name to the latest (windowed) list of ``DeisaArray`` instances.
        """
        callback_args = {}
        for window in description_of_arrays_needed:
            name = window.name
            window_size = window.size
            queue = self.queue_per_array[name]
            if window_size is None:
                callback_args[name] = [queue[-1]]
            else:
                callback_args[name] = list(queue)[-window_size:]
        return callback_args

    def _should_call(self, cb_cfg: _CallbackConfig) -> bool:
        """
        Determine whether a callback should execute for the current state, and
        record that the triggering update(s) have been consumed.

        - ``"AND"``: fires at most once per timestep, as soon as every requested
          array has new data. Afterwards ``fired_this_timestep`` suppresses any
          further calls until the timestep advances.
        - ``"OR"``: fires once for each requested array that has new data,
          but only after every requested array has been seen at least once.
          Each triggering name is added to ``consumed_names`` so a later
          inspection for the same timestep does not re-trigger the callback
          for that array, while another array arriving for the same timestep
          can still trigger it.

        Parameters
        ----------
        cb_cfg : _CallbackConfig
            Registered callback. It carries the per-timestep bookkeeping fields
            (``fired_this_timestep`` and ``consumed_names``) that this method
            updates.

        Returns
        -------
        bool
            ``True`` when the callback criteria are met.
        """
        names = [w.name for w in cb_cfg.arrays_description]

        if cb_cfg.when == "AND":
            if cb_cfg.fired_this_timestep:
                return False
            if not all(self.has_new_timestep[n] for n in names):
                return False
            cb_cfg.fired_this_timestep = True
            return True

        # when == "OR"
        if not all(self.has_seen_array[n] for n in names):
            return False
        pending = [n for n in names if self.has_new_timestep[n] and n not in cb_cfg.consumed_names]
        if not pending:
            return False
        cb_cfg.consumed_names.update(pending)
        return True

    def set(
        self,
        key: str,
        value: Any,
        timestep: int,
    ) -> None:
        """
        Publish a feedback value for bridges.

        Parameters
        ----------
        key : str
            Identifier for the shared value.
        value : Any
            Value to store. It must be a small Python object; this channel is
            not intended for distributed arrays.
        timestep : int
            Timestep associated with ``value``. For a given key, feedback
            timesteps must be strictly increasing.

        Notes
        -----
        Timestamped values are stored in a fixed-size queue on the head actor.
        For a given key, timesteps must be strictly increasing; publishing the
        same timestep twice or publishing an older timestep raises
        :class:`ValueError`.
        Bridges retrieve them collectively with
        ``bridge.get("foo", timestep=t)``.
        """
        self._ensure_connected()
        ray.get(self.head.set_feedback.remote(key, timestep, value))
