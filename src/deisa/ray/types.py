"""Data structures shared by the bridge, the actors, and the Dask scheduler.

The module contains both the public callback types (:class:`Window`,
:class:`DeisaArray`) and the internal bookkeeping used while chunks travel
from simulation ranks to analytics: per-array metadata on a scheduling actor,
per-graph scheduling state, and HDF5 helpers.
"""

import asyncio
import math
import pathlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

import dask.array as da
import dask.delayed
import numpy as np
from dask.highlevelgraph import HighLevelGraph

import ray
import ray.actor
from deisa.ray import Timestep
from deisa.ray._async_dict import AsyncDict

# A Ray reference that points to another reference (a "ref of a ref"). The
# extra indirection lets actors fetch each other's results without blocking.
type DoubleRef = ray.ObjectRef
# Scheduling actors are identified by their Ray node ID, which is a string.
type ActorID = str
# Anything Dask uses to represent a task key (usually a tuple).
type GraphKey = Any
# A graph value can be a ChunkRef, a ScheduledByOtherActor marker, a Dask
# task, or any other value accepted by the Dask graph format.
type GraphValue = Any
RayActorHandle: TypeAlias = ray.actor.ActorHandle


class ArrayPerTimestep:
    """
    Internal class tracking chunks for a specific array and timestep.

    Tracks the per-timestep chunks owned by a single scheduling actor. Each
    instance is keyed by ``timestep`` inside a :class:`PartialArray`.

    Attributes
    ----------
    chunks_ready_future : asyncio.Future
        Completed once every chunk for this timestep owned by the node actor
        has arrived and has been forwarded to the head actor. Bridges that
        arrive first wait on this future so all callers return at the same
        point.
    local_chunks : AsyncDict[int, ray.ObjectRef | bytes]
        Mapping of ``bridge_id`` to the Ray ``ObjectRef`` for that chunk. After
        the chunks are forwarded to the head actor, each value is replaced by
        the pickled reference so the actor no longer holds a live handle.
    dtype : np.dtype or None
        Dtype shared by all chunks received for this array timestep. The first
        chunk sets it; later chunks must match.
    """

    def __init__(self):
        """Create the readiness event and the async storage for local chunks."""
        # Triggered when all the chunks are ready
        self.chunks_ready_future: asyncio.Future = asyncio.Future()

        # {bridgeID: chunk}
        self.local_chunks: AsyncDict[int, ray.ObjectRef | bytes] = AsyncDict()
        self.dtype: np.dtype | None = None


class PartialArray:
    """
    Internal class tracking metadata and chunks for an array.

    Maintains metadata for a single array on one scheduling actor, including
    the set of locally owned chunks and per-timestep chunk collections.

    Attributes
    ----------
    ready_event : asyncio.Event
        Reserved for signalling that all local bridges have provided metadata
        for the array. It is initialized here but is not currently set or
        awaited; readiness is enforced by the bridge barrier and
        ``SchedulingActor.finalize_registration`` instead.
    chunks_contained_meta : set[tuple[int, tuple[int, ...], tuple[int, ...]]]
        Metadata tuples ``(bridge_id, chunk_position, chunk_size)`` for the
        chunks owned by this actor.
    bid_to_pos : dict[int, tuple]
        Maps ``bridge_id`` to the corresponding chunk position for quick
        lookup when forwarding payloads.
    per_timestep_arrays : AsyncDict[Timestep, ArrayPerTimestep]
        Per-timestep structures that hold chunk references as they arrive.
    """

    # TODO add types

    def __init__(self):
        """Initialise per-array metadata containers and readiness flag."""
        # Indicates if register_partial_array method has been called for this array.
        self.ready_event = asyncio.Event()

        # Chunks owned by this actor for this array.
        # {(bridge_id, chunk position, chunk size), ...}
        self.chunks_contained_meta: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
        self.bid_to_pos: dict[int, tuple] = {}

        self.per_timestep_arrays: AsyncDict[Timestep, ArrayPerTimestep] = AsyncDict()


@dataclass
class ScheduledByOtherActor:
    """
    Represents a task that is scheduled by another actor.

    This class is used as a placeholder in Dask task graphs to indicate
    that a task should be scheduled by a different actor. When a task graph
    is sent to an actor, tasks marked with this class will be delegated to
    the specified actor.

    Parameters
    ----------
    actor_id : ActorID
        Identifier (a Ray node ID string) of the scheduling actor that owns
        the task this marker stands for.

    Notes
    -----
    This is used to handle cross-actor task dependencies in distributed
    Dask computations where different parts of the task graph are handled
    by different scheduling actors. :meth:`SchedulingActor.schedule_graph`
    replaces each marker with a remote ``get_value`` call.
    """

    actor_id: ActorID


class GraphInfo:
    """
    Information about graphs and their scheduling.

    Tracks scheduling status and produced references for a Dask task graph
    scheduled by a :class:`SchedulingActor`.

    Attributes
    ----------
    scheduled_event : asyncio.Event
        Event set once the graph has been submitted to Ray and all result
        references are known.
    refs : dict[GraphKey, ray.ObjectRef]
        Mapping from task key to the *double* Ray ObjectRef returned by the
        patched Dask-on-Ray scheduler. Task keys are normally tuples, and
        seeded ``initial_refs`` are stored here too.
    """

    def __init__(self):
        """Create the scheduling event and storage for result references."""
        self.scheduled_event = asyncio.Event()
        self.refs: dict[str, ray.ObjectRef] = {}


@dataclass
class ChunkRef:
    """
    Represents a chunk of an array in a Dask task graph.

    This class is used as a placeholder in Dask task graphs to represent a
    chunk of data. The task corresponding to this object must be scheduled
    by the actor who has the actual data. This class is used since Dask
    tends to inline simple tuples, which would prevent proper scheduling.

    Parameters
    ----------
    ref : ray.ObjectRef
        Ray ObjectRef that eventually points to the chunk data. This is a
        ``ref`` of a ``ref`` produced by the patched Dask scheduler.
    actorid : ActorID
        Ray node ID (a string) of the scheduling actor that owns this chunk.
    array_name : str
        The real name of the array, without the timestep suffix.
    timestep : Timestep
        The timestep this chunk belongs to.
    bridge_id : int
        Identifier of the bridge that produced this chunk.

    Notes
    -----
    This class is used to prevent Dask from inlining simple tuples in the
    task graph, which would break the scheduling mechanism. The behavior
    may change in newer versions of Dask.
    """

    ref: ray.ObjectRef
    actorid: int
    array_name: str
    timestep: Timestep
    bridge_id: int


@dataclass
class Window:
    """
    Description of an array with optional windowing support.

    Parameters
    ----------
    name : str
        Name of the array passed to a registered analytics callback. It must
        match a key in the bridge's ``arrays_metadata`` and the name used in
        ``Bridge.send``.
    size : int or None, optional
        Number of latest timesteps to pass for this array. Defaults to 1.
        ``None`` is treated like 1 when the callback arguments are built.

    Examples
    --------
    Request the latest five ``temperature`` arrays in a callback::

        deisa.register_callback(callback, Window("temperature", size=5))
    """

    name: str
    size: int = 1


type CallbackArgs = Window | str


class DeisaArray(da.Array):
    def __new__(cls, dask, name, chunks, t: int, dtype=None, meta=None, shape=None):
        """
        Create a Dask array instance carrying DEISA timestep metadata.

        Parameters
        ----------
        dask : Mapping or HighLevelGraph
            Dask graph backing the array.
        name : str
            Dask collection name.
        chunks : tuple or list
            Dask chunk structure.
        t : int
            Simulation timestep associated with this array.
        dtype : numpy.dtype or None, optional
            Array dtype forwarded to :class:`dask.array.Array`.
        meta : Any, optional
            Optional Dask meta object.
        shape : tuple[int, ...] or None, optional
            Full array shape.

        Returns
        -------
        DeisaArray
            New array object with the same construction semantics as
            :class:`dask.array.Array`.
        """
        return super().__new__(cls, dask, name, chunks, dtype=dtype, meta=meta, shape=shape)

    def __init__(self, dask, name, chunks, t: int, dtype=None, meta=None, shape=None):
        """
        Store timestep metadata on the array.

        Parameters
        ----------
        dask : Mapping or HighLevelGraph
            Dask graph backing the array.
        name : str
            Dask collection name.
        chunks : tuple or list
            Dask chunk structure.
        t : int
            Simulation timestep associated with this array.
        dtype : numpy.dtype or None, optional
            Array dtype forwarded during construction.
        meta : Any, optional
            Optional Dask meta object.
        shape : tuple[int, ...] or None, optional
            Full array shape.

        Notes
        -----
        Construction is performed by :meth:`__new__`; this initializer only
        records the timestep. The remaining parameters are accepted so the
        signature matches :class:`dask.array.Array`.
        """
        self.t = t

    @property
    def timestep(self) -> int:
        """
        Return the simulation timestep associated with this array.

        Returns
        -------
        int
            Timestep provided when the array was created.
        """
        return self.t

    def to_zarr(
        self, url, component=None, storage_options=None, region=None, compute=True, return_stored=False, mode="a"
    ) -> None:
        """
        Save this array using the Zarr storage format.

        Parameters
        ----------
        url : str or pathlib.Path
            Local filesystem target. The path is expanded and resolved with
            ``pathlib`` before it is passed to :func:`dask.array.to_zarr`, so
            remote URLs are not supported by this convenience method.
        component : str or None, optional
            Component path inside the Zarr store.
        storage_options : dict or None, optional
            Storage options forwarded to Dask for fsspec-backed targets.
        region : tuple[slice, ...] or None, optional
            Region to write within an existing array.
        compute : bool, optional
            Whether to compute immediately. Defaults to ``True``.
        return_stored : bool, optional
            Whether Dask should return stored chunks. Defaults to ``False``.
        mode : str, optional
            Zarr write mode. Defaults to ``"a"``.

        Returns
        -------
        Any
            Return value from :func:`dask.array.to_zarr`. With the default
            arguments (``compute=True`` and ``return_stored=False``) Dask
            normally returns ``None``; the stored collection is returned when
            ``return_stored=True``.

        Notes
        -----
        This method persists the array first, resolves local path-like targets
        to absolute paths with ``pathlib``, and then delegates to
        :func:`dask.array.to_zarr`.
        """

        full_path = pathlib.Path(url).expanduser().resolve()
        return da.to_zarr(
            self.persist(),
            full_path,
            component=component,
            storage_options=storage_options,
            region=region,
            compute=compute,
            return_stored=return_stored,
            mode=mode,
        )

    def to_hdf5(self, fname: str, dataset: str) -> None:
        """
        Save data to a HDF5 file (using HDF5 VDS).

        Parameters
        ----------
        fname : str
            The name of the final file where the data will be stored.
        dataset : str
            The name of the dataset in the hdf5 where the data will be stored.

        Notes
        -----
        This method creates one file per chunk, then links those files with
        HDF5 VDS. Chunk files are hidden and named
        ``.{stem}-{dataset}-{chunk_position}{suffix}`` next to ``fname``.
        See :func:`to_hdf5` for details.
        """

        to_hdf5(fname, {dataset: self})


def chunk_fname(fname: str, dataset: str, block_id: tuple[int, ...] = ()):
    """
    Create the hidden HDF5 filename for one stored chunk.

    Parameters
    ----------
    fname : str
        Final HDF5 VDS file path.
    dataset : str
        Dataset name inside the final HDF5 file.
    block_id : tuple[int, ...], optional
        Chunk grid position. Defaults to ``()``.

    Returns
    -------
    pathlib.Path
        Hidden chunk file path next to ``fname``.
    """

    path = pathlib.Path(fname).expanduser().resolve()
    parents, name, suffix = path.parents[0], path.stem, path.suffix
    chunk_str = "-".join(map(str, block_id))

    # Hidden name for the chunk files
    new_name = "." + name + "-" + dataset + f"-{chunk_str}" + suffix

    return parents / new_name


def save_chunk(chunk: np.ndarray, fname: str, dataset: str, block_id: tuple[int, ...] | None = None) -> None:
    """
    Save one chunk to an individual HDF5 file.

    Parameters
    ----------
    chunk : numpy.ndarray
        Chunk payload to write.
    fname : str
        Final HDF5 VDS file path used to derive the chunk filename.
    dataset : str
        Dataset name to create in the chunk file.
    block_id : tuple[int, ...] or None, optional
        Chunk grid position used in the chunk filename. The default ``None``
        is only a signature placeholder; a real chunk position must be given
        for the filename to be constructed.

    Returns
    -------
    None
        Writes the chunk file for later VDS assembly.
    """

    import h5py

    filename = chunk_fname(fname, dataset, block_id)

    with h5py.File(filename, "w") as f:
        f.create_dataset(dataset, data=chunk)


def create_vds(
    fname: str,
    dataset: str,
    chunk_shape: tuple[int, ...],
    data_shape: tuple[int, ...],
    nb_chunks_per_dim: tuple[int, ...],
    data_dtype: np.dtype,
) -> None:
    """
    Create an HDF5 virtual dataset aggregating all chunk files.

    Parameters
    ----------
    fname : str
        Final HDF5 VDS file path.
    dataset : str
        Dataset name to create in ``fname``.
    chunk_shape : tuple[int, ...]
        Shape of each chunk.
    data_shape : tuple[int, ...]
        Shape of the full logical dataset.
    nb_chunks_per_dim : tuple[int, ...]
        Number of chunks along each dimension.
    data_dtype : numpy.dtype
        NumPy dtype of the dataset.

    Returns
    -------
    None
        Creates ``fname`` if needed and adds the virtual dataset. The file is
        opened in append mode so several datasets can share one file; an
        existing dataset with the same name is not replaced and raises the
        usual ``h5py`` error.
    """

    import h5py

    # Defines the layout of the VDS file (it's shape) as the same as the dask array
    layout = h5py.VirtualLayout(shape=data_shape, dtype=data_dtype)

    for block_id in np.ndindex(nb_chunks_per_dim):
        # Transform each chunk file into a source for the VDS (a file where it takes data from)
        # and define where the data for the each chunk file will be placed in the final VDS layout.
        name = chunk_fname(fname, dataset, block_id)
        vsource = h5py.VirtualSource(name, dataset, shape=chunk_shape)
        selection = tuple(slice(idx * size, (idx + 1) * size) for idx, size in zip(block_id, chunk_shape))

        layout[selection] = vsource

    # Use the append ("a") mode for saving, this enables the creation of different datasets in the same file.
    with h5py.File(fname, "a", libver="latest") as f:
        # Create the hdf5 dataset inside of the VDS file, the fillvalue sets that
        # if a file didn't exists yet or can't be found when the VDS was open, it
        # will fill the -1 value in the place corresponding to that file.
        f.create_virtual_dataset(dataset, layout, fillvalue=-1)


def to_hdf5(fname: str, sources: dict[str, DeisaArray]) -> None:
    """
    Save data to a HDF5 file (using HDF5 VDS).

    Parameters
    ----------
    fname : str
        Final HDF5 file path.
    sources : dict[str, DeisaArray]
        Mapping from dataset names in ``fname`` to arrays to persist.

    Returns
    -------
    None
        Creates chunk files and the virtual datasets in ``fname``.

    Notes
    -----
    This function creates one file per chunk, then links those files with
    HDF5 VDS. Chunk files are hidden and named
    ``.{stem}-{dataset}-{chunk_position}{suffix}`` next to ``fname`` (for
    example ``.state-temperature-0-0.h5``). Dataset names containing path
    separators or unusual characters may produce awkward or invalid chunk
    filenames, so simple dataset names are recommended.
    """

    full_path = pathlib.Path(fname).expanduser().resolve()

    writing_tasks = []
    for dataset, deisa_array in sources.items():
        # dask.to_delayed() be able to have a reference to the chunks
        # and to be able to iterate through them.
        delayed_grid = deisa_array.to_delayed()

        for block_id in np.ndindex(delayed_grid.shape):
            chunk = delayed_grid[block_id]

            writing_tasks.append(
                dask.delayed(save_chunk)(chunk, fname=str(full_path), dataset=dataset, block_id=block_id)
            )

        # Create the dataset for the current DeisaArray inside the VDS.
        # note that he VDS file can be created before having the actual
        # files for the chunks created.
        create_vds(
            full_path,
            dataset,
            deisa_array.chunksize,
            deisa_array.shape,
            deisa_array.numblocks,
            deisa_array.dtype,
        )

    dask.compute(*writing_tasks)


@dataclass
class _CallbackConfig:
    """Registration record for one analytics callback.

    ``simulation_callback`` is called with one keyword argument per entry in
    ``arrays_description``. ``exception_handler`` receives any exception the
    callback raises, except ``TimeoutError`` and ``AssertionError`` which are
    re-raised by the execution loop. ``when`` selects the trigger policy.

    The remaining fields are per-timestep bookkeeping owned by
    :meth:`deisa.ray.window_handler.Deisa._inspect_callbacks`.
    """

    simulation_callback: Callable
    arrays_description: list[Window]
    exception_handler: Callable
    when: Literal["AND", "OR"]
    # --- per-timestep bookkeeping, managed by Deisa._inspect_callbacks ---
    # Timestep the fields below refer to. When a newer timestep is seen the
    # state is reset so the callback can fire again.
    state_timestep: int | None = None
    # "AND" mode: whether the callback already fired for ``state_timestep``.
    fired_this_timestep: bool = False
    # "OR" mode: names of the callback's own arrays whose update has already
    # triggered a call for ``state_timestep``.
    consumed_names: set[str] = field(default_factory=set)


class DaskArrayData:
    """
    Information about a Dask array being built.

    Tracks metadata and per-timestep state for a Dask array assembled from
    chunks sent by scheduling actors.

    Parameters
    ----------
    name : str
        Array name registered with the head actor.

    Attributes
    ----------
    name : str
        Array name without the timestep suffix.
    fully_defined : asyncio.Event
        Set by the head actor once a complete array has been enqueued while
        distributed scheduling is enabled. It is currently only used as a
        readiness record and is not awaited anywhere.
    nb_chunks_per_dim : tuple[int, ...] or None
        Number of chunks per dimension. Set when the first chunk owner is
        registered.
    nb_chunks : int or None
        Total number of chunks in the array. Set when the first chunk owner
        is registered.
    chunks_size : list[list[int | None]] or None
        For each dimension, the size of chunks in that dimension. ``None``
        values indicate chunk sizes that have not been reported yet.
    dtype_by_timestep : dict[Timestep, np.dtype]
        NumPy dtype for each timestep, set when chunk data arrives and
        consumed when the full array is built.
    position_to_node_actorID : dict[tuple[int, ...], ActorID]
        Mapping from chunk position to the scheduling actor responsible for
        that chunk.
    position_to_bridgeID : dict[tuple, int]
        Mapping from chunk position to the producing bridge ID.
    nb_scheduling_actors : int or None
        Number of unique scheduling actors owning chunks of this array. Set
        once all chunk owners are known.
    chunk_refs : dict[Timestep, list[ray.ObjectRef] | asyncio.Future]
        Per-timestep bookkeeping. While a timestep is being created the entry
        is a placeholder :class:`asyncio.Future`; it is then replaced by the
        list of per-actor references that keep the chunk payloads alive in
        the object store.
    pos_to_ref_by_timestep : dict[Timestep, list[tuple[tuple, ray.ObjectRef]]]
        For each timestep, the ``(chunk_position, double_ref)`` pairs reported
        by the scheduling actors. Used when the full Dask array is built.
    """

    def __init__(self, name) -> None:
        """
        Initialise per-array metadata containers.

        Parameters
        ----------
        name : str
            Array name as registered with the head actor.
        """
        self.name = name

        # This will be set when we know, for each chunk, the scheduling actor in charge of it.
        self.fully_defined: asyncio.Event = asyncio.Event()

        # This will be set when the first chunk is added
        self.nb_chunks_per_dim: tuple[int, ...] | None = None
        self.nb_chunks: int | None = None

        # For each dimension, the size of the chunks in this dimension
        self.chunks_size: list[list[int | None]] | None = None

        # Type of the numpy arrays, scoped to each timestep.
        self.dtype_by_timestep: dict[Timestep, np.dtype] = {}

        # ID of the scheduling actor in charge of the chunk at each position
        self.position_to_node_actorID: dict[tuple[int, ...], int] = {}
        self.position_to_bridgeID: dict[tuple, int] = {}

        # Number of scheduling actors owning chunks of this array.
        self.nb_scheduling_actors: int | None = None

        # Each reference comes from one scheduling actor. The reference a list of
        # ObjectRefs, each ObjectRef corresponding to a chunk. These references
        # shouldn't be used directly. They exists only to release the memory
        # automatically.
        # When the array is buit, these references are put in the object store, and the
        # global reference is added to the Dask graph. Then, the list is cleared.
        self.chunk_refs: dict[Timestep, list[ray.ObjectRef]] = {}

        self.pos_to_ref_by_timestep: dict[Timestep, list[tuple[tuple, ray.ObjectRef]]] = defaultdict(list)

    def update_meta(
        self,
        nb_chunks_per_dim: tuple[int, ...],
        position: tuple[int, ...],
        size: tuple[int, ...],
        node_actor_id: int,
        bridge_id: int,
    ) -> None:
        """
        Register a scheduling actor as the owner of a chunk at a specific position.

        This method records which scheduling actor is responsible for a chunk
        and updates the array metadata. If this is the first chunk registered,
        it initializes the array dimensions.

        Parameters
        ----------
        nb_chunks_per_dim : tuple[int, ...]
            Number of chunks per dimension in the array decomposition.
        position : tuple[int, ...]
            The position of the chunk in the array decomposition.
        size : tuple[int, ...]
            The size of the chunk along each dimension.
        node_actor_id : ActorID
            Scheduling actor (a Ray node ID string) that owns this chunk.
        bridge_id : int
            Bridge identifier that produced the chunk (used for lookups).

        Raises
        ------
        AssertionError
            If the chunk position is out of bounds, or if subsequent chunks
            have inconsistent dimensions or sizes compared to the first chunk.
        """
        # Initialize the chunk grid from the first registered chunk. Later
        # registrations must agree with it.
        if self.nb_chunks_per_dim is None:
            self.nb_chunks_per_dim = nb_chunks_per_dim
            self.nb_chunks = math.prod(nb_chunks_per_dim)

            self.chunks_size = [[None for _ in range(n)] for n in nb_chunks_per_dim]
        else:
            assert self.nb_chunks_per_dim == nb_chunks_per_dim
            assert self.chunks_size is not None

        self.position_to_node_actorID[position] = node_actor_id
        self.position_to_bridgeID[position] = bridge_id
        for i, pos in enumerate(position):
            if self.chunks_size[i][pos] is None:
                # First report for this chunk index; record its size.
                self.chunks_size[i][pos] = size[i]
            else:
                # Repeated registrations must describe the same chunk size.
                assert self.chunks_size[i][pos] == size[i]

    def update_dtype(self, timestep: Timestep, dtype: np.dtype) -> None:
        """
        Record or validate the dtype for an array timestep.

        Parameters
        ----------
        timestep : Timestep
            Timestep whose dtype is being recorded.
        dtype : numpy.dtype
            Dtype reported for chunks in this timestep.

        Raises
        ------
        AssertionError
            If a different dtype was already registered for ``timestep``.
        """
        if timestep not in self.dtype_by_timestep:
            self.dtype_by_timestep[timestep] = dtype
        else:
            assert self.dtype_by_timestep[timestep] == dtype

    def add_chunk_ref(
        self, chunk_ref: ray.ObjectRef, timestep: Timestep, pos_to_ref: dict[tuple, ray.ObjectRef]
    ) -> bool:
        """
        Add a reference sent by a scheduling actor.

        Parameters
        ----------
        chunk_ref : ray.ObjectRef
            Reference returned by ``ray.put`` for the list of chunk
            references sent by one scheduling actor.
        timestep : Timestep
            The timestep the chunks belong to.
        pos_to_ref : dict[tuple, ray.ObjectRef]
            Mapping of chunk position to the (double) Ray ObjectRef provided
            by the scheduling actor for this timestep.

        Returns
        -------
        bool
            True if all chunks for this timestep are ready (i.e., all
            scheduling actors have sent their chunks), False otherwise.

        Notes
        -----
        This method adds the chunk reference to the list for the given
        timestep. It returns True only when all chunk owners are known
        and all have sent their chunks for this timestep.
        """
        self.chunk_refs[timestep].append(chunk_ref)
        self.pos_to_ref_by_timestep[timestep] += list(pos_to_ref.items())

        # Registration of all chunk owners must finish before a timestep can
        # be considered complete.
        if len(self.position_to_node_actorID) != self.nb_chunks:
            return False

        # The number of owners is stable once all chunk metadata is known.
        if self.nb_scheduling_actors is None:
            self.nb_scheduling_actors = len(set(self.position_to_node_actorID.values()))

        # each actor produces a single ref - once I have as many refs as scheduling actors,
        # I mark the array as ready to be formed.
        return len(self.chunk_refs[timestep]) == self.nb_scheduling_actors

    def get_full_array(self, timestep: Timestep, *, distributing_scheduling_enabled: bool) -> da.Array:
        """
        Return the full Dask array for a given timestep.

        Parameters
        ----------
        timestep : Timestep
            The timestep for which the full array should be returned.
        distributing_scheduling_enabled : bool
            When ``True``, build the graph from :class:`ChunkRef` placeholders
            so the distributed scheduler can route tasks to the actors that
            own the chunks. When ``False``, inline the chunk references
            directly in the graph.

        Returns
        -------
        DeisaArray
            A Dask array representing the full decomposed array for the given
            timestep. The array is constructed from chunk references stored
            in Ray's object store and carries the timestep in ``.t``.

        Raises
        ------
        AssertionError
            If not all chunk owners have been registered, or if the number
            of chunks is inconsistent.

        Notes
        -----
        When distributed scheduling is enabled the graph uses :class:`ChunkRef`
        placeholders that keep the data-owner information. Otherwise the
        chunk references are inlined directly as graph values. Per-timestep
        reference lists are deleted after being embedded in the graph, and
        the dtype entry is popped, to avoid leaking bookkeeping state.
        """
        assert len(self.position_to_node_actorID) == self.nb_chunks
        assert self.nb_chunks is not None and self.nb_chunks_per_dim is not None
        assert timestep in self.dtype_by_timestep

        # We need to add the timestep since the same name can be used several times for different
        # timesteps
        dask_name = f"{self.name}_{timestep}"
        dtype = self.dtype_by_timestep.pop(timestep)

        del self.chunk_refs[timestep]

        if distributing_scheduling_enabled:
            graph = {
                (dask_name,) + position: ChunkRef(
                    ref=ref,
                    actorid=self.position_to_node_actorID[
                        next((pos for pos, r in self.pos_to_ref_by_timestep[timestep] if r == ref), None)
                    ],
                    array_name=self.name,
                    timestep=timestep,
                    bridge_id=self.position_to_bridgeID[position],
                )
                for position, ref in self.pos_to_ref_by_timestep[timestep]
            }
        else:
            graph = {(dask_name,) + position: ref for position, ref in self.pos_to_ref_by_timestep[timestep]}

        # The references are now embedded in the graph, so drop the
        # per-timestep bookkeeping to release memory and to keep a later
        # rebuild from seeing stale entries.
        self.pos_to_ref_by_timestep.pop(timestep, None)

        dsk = HighLevelGraph.from_collections(dask_name, graph, dependencies=())

        full_array = DeisaArray(
            dsk,
            dask_name,
            chunks=self.chunks_size,
            dtype=dtype,
            t=timestep,
        )

        return full_array
