"""Remap the original setup constraints onto the current rebuffered topology."""

from dataclasses import dataclass

import numpy as np

from dreamplace.ops.placeio_common.sparse_timing_carrier import rebuild_sparse_view_dict


@dataclass(frozen=True)
class SetupReference:
    """Retain one native timing generation, never a physical table or a backend."""

    node_names: tuple[str, ...]
    pin_names: tuple[str, ...]
    flat_inst_arcs_by_level: np.ndarray
    flat_inst_arcs_by_level_start: np.ndarray
    main_id_2_cell_id_start: np.ndarray
    cell_id_2_arc_id_start: np.ndarray
    flat_libarc_info: object
    timing_sparse: dict

    @classmethod
    def capture(cls, table):
        return cls(
            tuple(table.node_names),
            tuple(table.pin_names),
            table.flat_inst_arcs_by_level,
            table.flat_inst_arcs_by_level_start,
            table.main_id_2_cell_id_start,
            table.cell_id_2_arc_id_start,
            table.flat_libarc_info,
            table.timing_sparse,
        )

    def remap(self, table):
        return rebuild_sparse_view_dict(self, table, self.timing_sparse)
