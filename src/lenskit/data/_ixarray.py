"""
Indexed array data structure.
"""

from __future__ import annotations

import warnings
from os import fspath
from pathlib import Path
from typing import overload

import numpy as np
import pandas as pd
import pyarrow as pa

from lenskit._accel import data as _data_accel
from lenskit.diagnostics import DataWarning

from ._mtarray import MTArray
from .types import ArrayInput, IDSequence

_warn_skips = (fspath(Path(__file__).parent.parent),)


class IndexedArray:
    """
    An array associated with an index of identifiers.  An IndexedArray functions
    much like a :class:`pandas.Series`, but is backed by LensKit's ID indexes
    (also used by :class:`Vocabulary`) instead of a :class:`pandas.Index`.

    Pay attention to the following differences between an IndexedArray and a
    :class:`pandas.Series`:

    - Indexed IDs must be unique.
    - Indexing (via :meth:`__getitem__`) is position-based, not ID-based. To
      select by ID, use :meth:`get` or :meth:`for_ids`.
    - Values (but not IDs) may be null.
    - Indexed arrays cannot be mutated in-place.

    Use :class:`ItemList` when you want to store multiple fields for the same
    IDs.
    """

    _index: _data_accel.IDIndex
    _values: MTArray

    @overload
    def __init__(self, ids: IDSequence | pd.Index, values: ArrayInput): ...
    @overload
    def __init__(self, series: pd.Series, /): ...
    def __init__(self, ids: IDSequence | pd.Series | pd.Index, values: ArrayInput | None = None):
        if isinstance(ids, pd.Series):
            if values is None:
                warnings.warn(
                    "received values and series, assuming series values are IDs",
                    DataWarning,
                    skip_file_prefixes=_warn_skips,
                )
            assert values is None, "cannot supply both values and series"
            values = pa.Array.from_pandas(ids.values)
            ids = ids.index

        if values is None:
            values = pa.nulls(len(ids))

        if len(values) != len(ids):
            raise ValueError("ids and values must have the same length")

        self._index = _data_accel.IDIndex(pa.array(ids))
        self._values = MTArray.wrap(values)

    def ids(self):
        """
        Get the ID array of IDs for this indexed array.
        """

    @overload
    def values(self, *, format: Literal[numpy] = "numpy") -> NDArray[np.generic]: ...
    @overload
    def values(self, *, format: Literal[torch], device: str | None = None) -> torch.Tensor: ...
    @overload
    def values(self, *, format: Literal[arrow]) -> pa.Array: ...
    def values(self, *, format: LiteralString = "numpy", device: str | None = None):
        """
        Get the values from this indexed array.

        Args:
            format:
                The array format to return.
            device:
                The device to return the array on (when applicable).

        Returns:
            The value array, converted to the desired format if needed.
        """

    def align(self, ids: IDSequence) -> IndexedArray:
        """
        Re-align the array to use the specified sequence of IDs.
        """

    def __len__(self) -> int:
        "Get the length of the array."

    def __getitem__(self, index) -> IndexedArray:
        """
        Subset this array with NumPy-style index.
        """
