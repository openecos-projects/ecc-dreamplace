##
# @file   irt_egr.py
# @author Yibo Lin
# @date   Jan 2020
#

import numpy as np
import torch


class IRT_eGR(object):
    def __init__(self, params, placedb):
        self.params = params
        self.placedb = placedb

    def __call__(self, pos, stage="egr2D", resolve_congestion="low"):
        return self.forward(pos, stage, resolve_congestion)

    def forward(self, pos, stage="egr2D", resolve_congestion="low"):
        pos_cpu = pos.detach().cpu().numpy().copy()

        num_nodes = pos.numel() // 2
        node_x = pos_cpu[: self.placedb.num_movable_nodes]
        node_y = pos_cpu[
            num_nodes : num_nodes + self.placedb.num_movable_nodes
        ]
        from dreamplace.cell_padding import left_cell_padding_offset

        left_pad = left_cell_padding_offset(self.params)
        if left_pad > 0.0:
            node_x += left_pad

        # unscale locations
        unscale_factor = 1.0 / self.params.scale_factor
        node_x = (
            node_x[: self.placedb.num_movable_nodes] * unscale_factor
            + self.params.shift_factor[0]
        )
        node_y = (
            node_y[: self.placedb.num_movable_nodes] * unscale_factor
            + self.params.shift_factor[1]
        )

        # update raw database
        self.placedb.write_placement_back(node_x, node_y)
        congestion = self.placedb.irt_egr_congestion("max", stage, resolve_congestion)
        return torch.from_numpy(np.asarray(congestion, dtype=np.float32)).to(pos.device).T.contiguous()
