# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Type aliases shared by the package (annotations only, nothing here runs).

    from gpusim2grid._typing import FloatArray, IntArray, BoolArray, ComplexArray, ArrayLike

The array aliases leave the precision open: the extension is built in FP64 or FP32
(``compilation_options.is_fp32()``), and the host side accepts either.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ArrayLike",
    "BoolArray",
    "ComplexArray",
    "FloatArray",
    "IntArray",
    "IntLike",
    "LSGrid",
    "NDArray",
]

#: real array, FP64 or FP32
FloatArray = NDArray[np.floating[Any]]
#: integer array (ids, indices, CSR structure), any width
IntArray = NDArray[np.integer[Any]]
#: an integer argument: a Python int or a numpy integer scalar
IntLike = int | np.integer[Any]
#: boolean mask
BoolArray = NDArray[np.bool_]
#: complex array (V, Sbus, admittances), complex128 or complex64
ComplexArray = NDArray[np.complexfloating[Any, Any]]

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid
else:  # importable at run time too, without loading lightsim2grid's extension here
    LSGrid = Any
