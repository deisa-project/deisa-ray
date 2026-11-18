"""Public API of the Ray backend for DEISA.

The package exports the simulation-side :class:`Bridge`, the analytics-side
:class:`Deisa` window handler, and the mergeable PCA primitives. The modules
behind these names are implementation details; import them from ``deisa.ray``
when possible.
"""

from collections.abc import Hashable

# The type used to represent a simulation timestep. A distributed array is
# identified by its name together with its timestep, so timesteps only need to
# be hashable (integers are used throughout the package).
Timestep = Hashable

from .bridge import Bridge  # noqa: E402
from .mergeable_pca import (  # noqa: E402
    MergeablePCA,
    PCASummary,
    local_pca,
    local_pca_from_chunk,
    merge_pca,
    merge_tree,
)
from .window_handler import Deisa  # noqa: E402

__all__ = [
    "Bridge",
    "Deisa",
    "MergeablePCA",
    "PCASummary",
    "Timestep",
    "local_pca",
    "local_pca_from_chunk",
    "merge_pca",
    "merge_tree",
]
