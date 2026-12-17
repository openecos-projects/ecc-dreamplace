# SPDX-License-Identifier: Apache-2.0

import numpy as np

from dreamplace.ops.placeio_eccdb.place_io import _ZippedRows
from dreamplace.ops.rebuffer.pydb_adapter import _as_libcell_info


def test_lazy_eccdb_master_rows_are_reusable():
    rows = _ZippedRows(["BUF", "INV"], [0, 1], [2, 3], [4, 5])
    for _ in range(2):
        values = _as_libcell_info(rows)
        np.testing.assert_array_equal(values, [[0, 2, 4], [1, 3, 5]])
        assert values.dtype == np.float64 and values.flags.c_contiguous
