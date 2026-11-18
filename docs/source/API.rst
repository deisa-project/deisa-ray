User API
========

This page describes the user-facing API of ``deisa-ray``. It is written from
the behavior of this repository, not only from the ``deisa-core``
protocols. The core model is intentionally small:

- simulation processes create one ``Bridge`` per participating rank and call
  ``send`` whenever a local chunk is ready and the simulation chooses to share
  that timestep with analytics;
- analytics code creates one ``Deisa`` object, registers callbacks, and calls
  ``execute_callbacks``;
- callbacks receive lists of ``DeisaArray`` objects, where each object wraps a
  Dask array and the timestep it came from.

Think of ``send`` as the point where the simulation exposes a timestep to
DEISA. For a distributed array at a given timestep, all bridges that own chunks
of that array must share their local chunk for the same timestep before DEISA
can assemble the full Dask array seen by analytics.

Callbacks see those shares through a sliding window. A ``Window`` with
``size=N`` gives the callback up to the most recent ``N`` shared
timesteps for that array, ordered oldest to newest. This is what lets analysis
code combine data across time, for example comparing the newest field with the
previous one or computing a derivative over several timesteps.

The simulation and analytics may start in either order. The runtime uses Ray
actors to rendezvous, collect chunks, build Dask arrays, and execute Dask graphs
close to the data.

Bridges also use a communicator to coordinate with each other. Applications
that already run under MPI can pass an MPI communicator directly, which is the
recommended path. Other applications can provide any communicator that
implements ``deisa.core.ICommunicator``. That communicator is used for
bridge-to-bridge coordination, including barriers and feedback broadcasts.

Main imports
------------

.. code-block:: python

    from deisa.ray import Bridge, Deisa, MergeablePCA
    from deisa.ray.types import DeisaArray, Window, to_hdf5

Simulation-side API
-------------------

``Bridge``
^^^^^^^^^^

``Bridge`` is the simulation-side entry point.

.. code-block:: python

    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    bridge = Bridge(
        arrays_metadata=arrays_metadata,
        comm=comm,
    )

Each rank that will ever send data must create a ``Bridge``. The
bridge ID is derived from ``comm.Get_rank()`` and must be unique among
participating ranks. There must be a bridge with rank ``0``. Bridge ``0`` is
special because it sends the final sentinel array used to stop analytics
callback execution.

Arguments
"""""""""

``arrays_metadata``
    Mapping from array name to metadata for the chunk owned by this bridge.
    Each value must contain:

    ``chunk_shape``
        Shape of the local chunk as a tuple/list/1D NumPy array of positive
        integers.

    ``global_shape``
        Shape of the full distributed array as a tuple/list/1D NumPy array of
        positive integers. Every dimension must be evenly divisible by the
        corresponding value in ``chunk_shape``.

    ``chunk_position``
        Position of this bridge's chunk in the global chunk grid. It must have
        the same dimensionality as ``chunk_shape`` and each index must be within
        the grid derived from ``global_shape`` and ``chunk_shape``.

``comm``
    Required communicator implementing ``deisa.core.ICommunicator`` (or any
    object exposing its ``Get_rank``, ``Get_size``, ``gather``, ``bcast``, and
    ``barrier`` methods). An ``mpi4py.MPI.Comm`` is accepted directly; the
    bridge uses it as-is rather than wrapping it. The bridge ID is derived from
    ``comm.Get_rank()``. ``Bridge.get`` uses ``bcast`` so bridge ``0`` can
    query feedback once and share the result with all participating bridges.
    Passing an MPI communicator is the recommended option when the simulation
    already has one.

``_node_id``, ``scheduling_actor_cls``, ``_init_retries``
    Implementation and testing hooks. Normal users should not need them.

Behavior
""""""""

During construction, ``Bridge`` validates array metadata and the communicator,
starts Ray if needed (using ``DEISA_RAY_ADDRESS`` or ``RAY_ADDRESS``, then
``"auto"``), creates or reuses a detached scheduling actor on the local Ray
node, registers the chunk metadata with that actor, waits for actor readiness,
and finally enters a communicator barrier so all bridges start from a
consistent point. It then asks the node actor to finalize registration with
the head actor.

If the communicator cannot synchronize all participating ranks, construction
raises the underlying communicator error during the final barrier.

``Bridge.send``
^^^^^^^^^^^^^^^

.. code-block:: python

    bridge.send(array_name="temperature", chunk=chunk, timestep=t)

``send`` makes one local chunk available to analytics.

Arguments
"""""""""

``array_name``
    Name of the array. It must match a key in ``arrays_metadata`` and the
    analytics-side ``Window`` name.

``chunk``
    A ``numpy.ndarray`` containing this bridge's local chunk. If the simulation
    computes on GPU, copy the data to CPU before calling ``send``.

``timestep``
    Integer timestep for the chunk.

Behavior
""""""""

``send`` copies the chunk into Ray's object store, forwards the object
reference to the local scheduling actor, and blocks until that actor has
accepted the chunk and the node's share of the timestep is complete. If the
scheduling layer detects a contract violation, ``send`` raises
``ContractError``. Other unexpected errors are printed to stderr and do not
propagate, so a transient analytics failure does not crash the simulation.

The timestep stream must be non-decreasing globally: all data for timestep
``i`` must be sent before any data for timestep ``j > i``. The analytics loop
checks this ordering and raises if it observes an older timestep after a newer
one.

``Bridge.close``
^^^^^^^^^^^^^^^^

.. code-block:: python

    bridge.close(timestep=final_timestep)

``close`` tells analytics that the simulation has finished. All bridges must
call it because it begins with a communicator barrier. After the barrier,
bridge ``0`` sends an internal sentinel array named
``"__deisa_last_iteration_array"``. Analytics stop when that sentinel is
received.

``timestep`` is the timestep attached to the sentinel. A common pattern is to
use the first timestep after the last real send. ``close`` returns ``None``;
the value is only used as the sentinel's timestep.

``Bridge.get``
^^^^^^^^^^^^^^

.. code-block:: python

    value = bridge.get("cooling_factor", timestep=t)

``get`` retrieves a timestamped feedback value published by analytics with
``Deisa.set``. It is a collective operation: when a communicator is used, every
bridge must call ``get`` in the same order for a given key/timestep lookup.
Bridge ``0`` queries the global head actor and broadcasts the result to the
other bridges.

Arguments
"""""""""

``key``
    Feedback key to read.

``timestep``
    Optional timestep associated with the requested feedback value. When it is
    provided, ``get`` returns the value for exactly that timestep, or
    ``default`` if no value is currently retained for that key/timestep. When
    omitted, ``get`` returns the retained queue for ``key`` as a list of
    ``(timestep, value)`` pairs, or ``default`` if no feedback exists for the
    key.

``default``
    Value returned when no matching feedback exists. Defaults to ``None``.

Behavior
""""""""

Feedback values are stored in fixed-size per-key queues on the head actor.
Older entries may be dropped after analytics publishes more values than the
queue can hold. A missing value returns ``default``, so ``None`` can remain a
legitimate feedback value.

Feedback is asynchronous and intentionally opportunistic. Analytics callbacks
run after DEISA has observed a later timestep, or the close sentinel, so
feedback for the final simulated timestep may only become visible during
shutdown. Simulation correctness should not depend on observing an analytics
event at one exact timestep.

Analytics-side API
------------------

``Deisa``
^^^^^^^^^

``Deisa`` is the analytics-side entry point.

.. code-block:: python

    deisa = Deisa(max_simulation_ahead=1, feedback_queue_size=1024)

Arguments
"""""""""

``ray_start``
    Optional callable used to start Ray. If omitted, ``Deisa`` calls
    ``ray.init(address="auto", log_to_driver=False, logging_level=logging.ERROR)``
    when it first connects.

``max_simulation_ahead``
    Configured lookahead for the simulation relative to analytics. The current
    head actor records this value but does not enforce a limit, so it should
    not be relied on for back-pressure. The default is ``1``.

``feedback_queue_size``
    Maximum number of feedback entries retained per key on the head actor.
    The default is ``1024``. It must be greater than zero.

Behavior
""""""""

The constructor is intentionally cheap: it records configuration but does not
start Ray. Ray connection, Dask scheduler configuration, and head actor creation
happen lazily when registering callbacks or executing them.

Dask execution uses the Dask-on-Ray scheduler by default. Setting the
``DEISA_DISTRIBUTED_SCHEDULING`` environment variable to ``1``, ``true``,
``yes``, or ``on`` switches to the distributed scheduler that partitions task
graphs across the per-node actors. Ray connection attempts use
``DEISA_RAY_ADDRESS`` first, then ``RAY_ADDRESS``, and finally ``"auto"``.

``Deisa.register_callback``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    def summary(temperature: list[DeisaArray]):
        latest = temperature[-1]
        print(latest.t, latest.mean().compute())

    deisa.register_callback(
        summary,
        Window("temperature", size=3),
        when="AND",
    )

Registers a callback to be called from ``execute_callbacks``.

Arguments
"""""""""

``callback``
    Callable that receives keyword arguments named after each ``Window``.
    Each argument is a ``list[DeisaArray]``. For ergonomic callbacks, choose
    array names that are valid Python parameter names, or write the callback to
    accept ``**kwargs``.

``*callback_args``
    One or more ``Window`` objects (or plain array-name strings, treated as
    ``Window(name, size=1)``) describing which arrays the callback needs and
    how many timesteps should be kept for each array.

``exception_handler``
    Optional callable invoked when the user callback raises. If omitted, the
    default handler prints/logs the exception and callback execution continues.
    ``TimeoutError`` and ``AssertionError`` are re-raised by the execution loop.

``when``
    ``"AND"`` or ``"OR"``. With ``"AND"``, the callback runs once per analyzed
    timestep and only when every requested array has new data for that
    timestep. With ``"OR"``, the callback runs after all requested arrays have
    been seen at least once, once for each requested array that has new data;
    arrays without new data reuse their latest window.

Returns
"""""""

Returns the original callback so the method can be used by decorator helpers
and by code that wants to keep the callable.

``Deisa.register``
^^^^^^^^^^^^^^^^^^

.. code-block:: python

    @deisa.register(Window("temperature"), Window("pressure"), when="OR")
    def compare(temperature: list[DeisaArray], pressure: list[DeisaArray]):
        ...

Decorator form of ``register_callback``. It accepts ``Window`` objects as
positional arguments and the same ``exception_handler`` and ``when`` keyword
arguments.

``Deisa.execute_callbacks``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    deisa.execute_callbacks()

Starts the analytics loop. At least one callback must be registered first,
otherwise ``RuntimeError`` is raised.

Behavior
""""""""

``execute_callbacks`` marks analytics as ready, builds one internal queue per
array, waits for arrays from the head actor, and calls every registered
callback whose ``when`` condition is satisfied. The loop ends when bridge ``0``
sends the internal final sentinel through ``Bridge.close``.

Callback arguments are always lists. With no explicit window size, the list has
one element: the latest ``DeisaArray``. With ``size=N``, the list
contains up to the last ``N`` arrays for that name, ordered oldest to newest.
Early timesteps may have shorter lists, so callbacks that require a full
window should check ``len(window)`` before computing.

``Deisa.set``
^^^^^^^^^^^^^

.. code-block:: python

    deisa.set("cooling_factor", value=0.5, timestep=latest.t)

Publishes a timestamped feedback value from analytics so simulation bridges can
retrieve it collectively with ``Bridge.get``.

Arguments
"""""""""

``key``
    Hashable feedback key.

``value``
    Python object to store.

``timestep``
    Timestep associated with ``value``. For a given key, feedback timesteps
    must be strictly increasing. Publishing the same timestep twice, or
    publishing an older timestep after a newer one, raises ``ValueError``.
    Timesteps for a key must also be mutually comparable; otherwise the order
    check raises ``TypeError``.

Behavior
""""""""

``set`` ensures the analytics side is connected, then stores ``(timestep,
value)`` on the head actor's fixed-size feedback queue for ``key``. The call
waits for the head actor to accept the value, but simulation-side observation
is still asynchronous because bridges poll/read feedback independently of
callback execution.

Callback data types
-------------------

``Window``
^^^^^^^^^^^^^^

.. code-block:: python

    Window("temperature")
    Window("temperature", size=3)

``Window`` describes one callback input.

``name``
    Array name. It must match ``Bridge`` metadata and ``Bridge.send``.

``size``
    Number of recent timesteps to pass to the callback. ``None`` means only the
    latest array is passed. A positive integer creates a sliding window with up
    to that many entries.

The runtime allocates internal queues large enough for the largest requested
window per array across all registered callbacks.

``DeisaArray``
^^^^^^^^^^^^^^

``DeisaArray`` is the object passed inside callback windows. It subclasses
``dask.array.Array``, so all normal Dask array operations are available on it
directly. Use those operations and then call ``compute`` or ``persist`` when
you want execution.

``t`` / ``timestep``
    Integer timestep associated with the array. ``timestep`` is a read-only
    property alias for ``t``.

``to_hdf5(fname, dataset)``
    Convenience method that writes this array to an HDF5 virtual dataset.

``to_zarr(...)``
    Convenience wrapper around ``dask.array.to_zarr``. The array is persisted
    before writing, and relative local paths are resolved to absolute paths.

``to_hdf5``
^^^^^^^^^^^

.. code-block:: python

    to_hdf5(
        "state.h5",
        {
            "temperature": temperature[-1],
            "pressure": pressure[-1],
        },
    )

Writes one or more ``DeisaArray`` objects to one HDF5 file using HDF5 virtual
datasets. Chunk payloads are written to hidden chunk files named from the final
file, dataset name, and chunk position; the final HDF5 file links those chunks
through VDS. Dataset names with unusual filesystem characters may produce
awkward chunk filenames, so simple dataset names are recommended.

Mergeable PCA
-------------

``deisa.ray`` also exports a small PCA implementation built from per-block
summaries. With the default full local rank the merge is exact:

.. code-block:: python

    from deisa.ray import MergeablePCA

    pca = MergeablePCA(n_components=5)
    pca.fit(temperature[0])

    coordinates = pca.transform(temperature[0])
    reconstructed = pca.inverse_transform(coordinates)

    print(pca.components_.shape, pca.explained_variance_ratio_)

``MergeablePCA`` is scikit-learn style: ``fit`` returns the estimator, fitted
attributes end in an underscore, and ``y`` is accepted and ignored. It does
not require scikit-learn.

The lower-level primitives are also public:

``local_pca(block, rank=None)``
    Summarize one 2-D NumPy block as a ``PCASummary``. ``rank=None`` keeps the
    full local rank.

``local_pca_from_chunk(chunk, rank=None, axis_names=None, feature_axes=None, sample_axes=None)``
    Summarize one bridge-local NumPy chunk, applying the same axis policy as
    the estimator before calling ``local_pca``.

``merge_pca(a, b)``
    Merge two summaries of disjoint samples exactly. The merge carries the
    classical Chan-Golub-LeVeque mean correction, so no source sample is
    needed.

``merge_tree(summaries)``
    Reduce several summaries with a balanced pairwise tree.

Two parameters control the accuracy/bandwidth trade-off:

``local_rank``
    Maximum rank retained per leaf. The default, ``None``, keeps the full
    local rank and makes the merge exact. A smaller value shrinks what crosses
    a process boundary at the cost of the discarded variance.

``feature_axes`` / ``sample_axes``
    For arrays with more than two dimensions, state which axes are features
    and which are samples. Names or positions are accepted. If neither is
    given, the axes left whole by the Dask chunking are the features and the
    split axes are the samples; if that is ambiguous, the last axis is used.
    A 2-D array needs no configuration.

For a Dask array, the complete feature dimension must live in a single chunk.
A summary that would not be smaller than the data it describes is refused;
pass ``local_rank`` below the sample count, or choose the other axis
partition.

Execution guarantees and assumptions
------------------------------------

Array names
    The same array name must be used in ``arrays_metadata``, ``Bridge.send``,
    and ``Window``. Analytics callbacks receive keyword arguments with
    those names.

Participating ranks
    Any rank that will ever send data must instantiate a ``Bridge``. The
    participating world size is fixed at startup.

Master bridge
    A communicator rank ``0`` bridge must exist. It is responsible for emitting
    the final sentinel in ``Bridge.close``.

Timestep ordering
    Timesteps must be sent in non-decreasing order. The system assumes it can
    process all arrays for timestep ``i`` before processing timestep ``i+1``.

Window ordering
    Callback windows are ordered oldest to newest. The most recent item is
    ``window[-1]``.

Collective operations
    Bridge construction with the default communicator and ``Bridge.close`` are
    collective over participating bridges. ``Bridge.get`` is also collective
    when a communicator is used because bridge ``0`` broadcasts the lookup
    result. All participating bridges must enter these operations in compatible
    order.

Feedback ordering
    ``Deisa.set`` stores timestamped feedback in per-key queues. For each key,
    feedback timesteps must be strictly increasing. ``Bridge.get`` returns its
    ``default`` argument (``None`` by default) for missing values, and may miss
    values that are too old for the retained queue.

Data locality
    ``Bridge.send`` stores chunks in Ray's object store and forwards their
    references to the local scheduling actor. Dask graphs are then scheduled
    by Ray. The experimental distributed scheduler is enabled with
    ``DEISA_DISTRIBUTED_SCHEDULING``.

Current limitations
-------------------

- The ``distributed`` library (``dask.distributed``) cannot be used together
  with ``deisa-ray``. DEISA installs its own Dask-on-Ray scheduler, so
  ``distributed`` must not be installed or used alongside it.
- Feedback is for small Python objects. Distributed-array feedback from
  analytics back to simulation is not part of the current user API.
- ``Bridge.send`` expects CPU ``numpy.ndarray`` inputs.
- The theoretical ``deisa-core`` API includes protocol methods such as
  ``get_array``, ``delete``, and ``close`` on the analytics object. Those are
  not the concrete user API of this Ray implementation today.

Minimal end-to-end shape
------------------------

Simulation:

.. code-block:: python

    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    bridge = Bridge(
        arrays_metadata={
            "temperature": {
                "global_shape": (256, 256),
                "chunk_shape": (64, 64),
                "chunk_position": chunk_position,
            },
        },
        comm=comm,
    )

    for timestep in range(10):
        bridge.send(
            array_name="temperature",
            chunk=make_temperature_chunk(timestep),
            timestep=timestep,
        )

    bridge.close(timestep=10)

Analytics:

.. code-block:: python

    deisa = Deisa()

    @deisa.register(Window("temperature", size=3))
    def analyze_temperature(temperature: list[DeisaArray]):
        if len(temperature) < 3:
            return

        newest = temperature[-1]
        mean_value = newest.mean().compute()
        print("timestep", newest.t, "mean", mean_value)

    deisa.execute_callbacks()
