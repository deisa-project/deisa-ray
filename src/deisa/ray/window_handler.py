"""Analytics-side window handler and callback execution loop.

:class:`Deisa` is the object analytics code instantiates. It registers one or
more callbacks, connects lazily to Ray, keeps a sliding window per array, and
runs callbacks as arrays arrive from the head actor. Feedback values published
with :meth:`Deisa.set` are stored on the head actor for the simulation bridges.
"""

import logging
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any, Literal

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
        """
        # ensure connected to ray cluster
        self._ensure_connected()

        with self._dask_config():
            # signal analytics ready to start
            ray.get(self.head.set_analytics_ready_for_execution.remote())
            # ray.get(self.head.wait_for_bridges_ready.remote())

            # Analytics is meaningless without at least one callback, so fail
            # before waiting for simulation data that nobody would consume.
            if not self.registered_callbacks:
                raise RuntimeError("Please register at least one callback before calling execute_callbacks()")

            # generate one queue per array which cleanly handles the window size
            self._generate_queue_per_array()

            # get first array to kickstart the process
            # - Add to queue, mark as new timestep arrived
            name, arr_timestep, array = ray.get(self.head.get_next_array.remote())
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
                    name, arr_timestep, array = ray.get(self.head.get_next_array.remote())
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

    def _inspect_callbacks(self, current_timestep: int) -> None:
        """
        Run every registered callback whose trigger condition holds.

        Parameters
        ----------
        current_timestep : int
            Timestep whose collected arrays are being analyzed.

        Notes
        -----
        Per-callback state is reset whenever ``current_timestep`` advances, so
        a callback can fire again for the new timestep. ``TimeoutError`` and
        ``AssertionError`` propagate to the caller; every other exception is
        passed to the callback's configured ``exception_handler``.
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

            # Compute the arrays to pass to the callback
            description_arrays_needed = cb_cfg.arrays_description
            callback_args: dict[str, list[DeisaArray]] = self._determine_callback_args(description_arrays_needed)
            try:
                cb_cfg.simulation_callback(**callback_args)
            # Only the analytics callback is protected here. TimeoutError and
            # AssertionError signal a broken runtime contract rather than a
            # user-code failure, so they propagate; other exceptions go to the
            # callback's configured handler.
            except TimeoutError as e:
                raise e
            except AssertionError as e:
                raise e
            except BaseException as e:
                cb_cfg.exception_handler(e)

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
