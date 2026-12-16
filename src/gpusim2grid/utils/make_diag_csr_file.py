# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from __future__ import annotations

from typing import Any, cast

import numpy as np
from scipy.sparse import csr_matrix

from .._typing import IntArray, NDArray


def make_diag_csr(Ybus: csr_matrix, nb_solve: int) -> csr_matrix:
    size = cast("tuple[int, int]", Ybus.shape)[0]
    # scipy's sparse attributes are only partly typed
    indptr = cast("IntArray", Ybus.indptr)  # pyright: ignore[reportUnknownMemberType]
    indices = cast("IntArray", Ybus.indices)  # pyright: ignore[reportUnknownMemberType]
    data = cast("NDArray[Any]", Ybus.data)  # pyright: ignore[reportUnknownMemberType]
    last_indptr = indptr[-1]

    data_ = np.concat([data for _ in range(nb_solve)])
    indices_ = np.concatenate([i * size + indices for i in range(nb_solve)])
    indptr_ = np.concatenate([np.zeros(shape=(1,), dtype=int)]
                             + [i * last_indptr + indptr[1:] for i in range(nb_solve)])
    Ybus_ = csr_matrix((data_, indices_, indptr_), shape=(size * nb_solve, size * nb_solve))
    return Ybus_
