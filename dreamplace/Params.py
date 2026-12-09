# Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

##
# @file   Params.py
# @author Yibo Lin
# @date   Apr 2018
# @brief  User parameters
#

import os
import sys
import json
import math
import logging
from collections import OrderedDict
import pdb

from dreamplace.flows.config.specs import is_legacy_timing_opt_name, normalize_timing_opt_params


class Params:
    """
    @brief Parameter class
    """

    def __init__(self):
        """
        @brief initialization
        """
        pass

    def printWelcome(self):
        """
        @brief print welcome message
        """
        content = """
========================================================
                       DREAMPlace
            Yibo Lin (http://yibolin.com)
   David Z. Pan (http://users.ece.utexas.edu/~dpan)
========================================================
"""
        logging.info(content)

    def printHelp(self):
        """
        @brief print help message for JSON parameters
        """
        content = self.toMarkdownTable()
        logging.info(content)

    def toMarkdownTable(self):
        """
        @brief convert to markdown table
        """
        key_length = len("JSON Parameter")
        key_length_map = []
        default_length = len("Default")
        default_length_map = []
        description_length = len("Description")
        description_length_map = []

        def getDefaultColumn(key, value):
            if sys.version_info.major < 3:  # python 2
                flag = isinstance(value["default"], unicode)
            else:  # python 3
                flag = isinstance(value["default"], str)
            if flag and not value["default"] and "required" in value:
                return value["required"]
            else:
                return value["default"]

        for key, value in self.params_dict.items():
            key_length_map.append(len(key))
            default_length_map.append(len(str(getDefaultColumn(key, value))))
            description_length_map.append(len(value["description"]))
            key_length = max(key_length, key_length_map[-1])
            default_length = max(default_length, default_length_map[-1])
            description_length = max(description_length, description_length_map[-1])

        content = "| %s %s| %s %s| %s %s|\n" % (
            "JSON Parameter",
            " " * (key_length - len("JSON Parameter") + 1),
            "Default",
            " " * (default_length - len("Default") + 1),
            "Description",
            " " * (description_length - len("Description") + 1),
        )
        content += "| %s | %s | %s |\n" % (
            "-" * (key_length + 1),
            "-" * (default_length + 1),
            "-" * (description_length + 1),
        )
        count = 0
        for key, value in self.params_dict.items():
            content += "| %s %s| %s %s| %s %s|\n" % (
                key,
                " " * (key_length - key_length_map[count] + 1),
                str(getDefaultColumn(key, value)),
                " " * (default_length - default_length_map[count] + 1),
                value["description"],
                " " * (description_length - description_length_map[count] + 1),
            )
            count += 1
        return content

    def toJson(self):
        """
        @brief convert to json
        """
        normalize_timing_opt_params(self)
        data = {}
        for key, value in self.__dict__.items():
            if (
                key != "params_dict"
                and not key.startswith("_")
                and not is_legacy_timing_opt_name(key)
            ):
                data[key] = value
        return data

    @staticmethod
    def _is_enabled(value):
        if isinstance(value, str):
            return value.strip().lower() not in ("", "0", "false", "no", "off")
        return bool(value)

    def apply_l_shape_routability_preset(self):
        """
        Fill conservative hard-GGR L-shape defaults only when L-shape routability
        is enabled. Explicit user values are preserved.
        """
        if not self._is_enabled(getattr(self, "l_shape_routability_flag", False)):
            return

        # When FastEGR L-shape is active, it consumes the FLUTE topology directly.
        use_fast_egr = self._is_enabled(getattr(self, "fast_egr_l_shape_flag", 0))
        default_ggr = int(not use_fast_egr)
        use_ggr = self._is_enabled(getattr(self, "l_shape_use_ggr_topology", default_ggr))
        default_interval = 15 if (use_fast_egr and not use_ggr) else 30
        defaults = {
            "l_direction_use_gpugr": 1,
            "l_shape_use_ggr_topology": default_ggr,
            "l_shape_capacity_al_enable": int(use_ggr),
            "soft_l_assignment": 0,
            "l_shape_grad_target_ratio": 0.1,
            "l_shape_grad_target_ratio_max": 0.1,
            "l_shape_overflow_threshold": 0.3,
            "l_shape_update_interval": default_interval,
            "l_shape_keep_during_inflation": 1,
            "l_shape_plot_flag": 0,
        }
        for key, value in defaults.items():
            if not hasattr(self, key) or (
                key == "l_shape_update_interval"
                and getattr(self, "_l_shape_update_interval_from_schema", False)
            ):
                setattr(self, key, value)

    def normalize_iopin_density_weight(self):
        value = getattr(self, "iopin_density_weight", 3.0)
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError("iopin_density_weight must be numeric")
        if not math.isfinite(value):
            raise ValueError("iopin_density_weight must be finite")
        if value < 0:
            raise ValueError("iopin_density_weight must be non-negative")
        self.iopin_density_weight = value

    def normalize_m2_pg_rail_density_weight(self):
        value = getattr(self, "m2_pg_rail_density_weight", 1.0)
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError("m2_pg_rail_density_weight must be numeric")
        if not math.isfinite(value):
            raise ValueError("m2_pg_rail_density_weight must be finite")
        if value < 0:
            raise ValueError("m2_pg_rail_density_weight must be non-negative")
        self.m2_pg_rail_density_weight = value

    def normalize_removed_l_shape_weight_schedule(self):
        legacy_keys = (
            "l_shape_use_xplace_weight_schedule",
            "l_shape_num_route_iter",
            "l_shape_weight_schedule_r",
            "l_shape_weight_schedule_half_iter",
        )
        legacy_enable = getattr(self, legacy_keys[0], 0)
        if self._is_enabled(legacy_enable):
            raise ValueError(
                "l_shape_use_xplace_weight_schedule has been removed; "
                "the adaptive target-ratio controller is always used"
            )
        for key in legacy_keys:
            self.__dict__.pop(key, None)

    def normalize_m2_pg_rail_legalization_displacement_weight(self):
        value = getattr(
            self, "m2_pg_rail_legalization_displacement_weight", 0.01
        )
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                "m2_pg_rail_legalization_displacement_weight must be numeric"
            )
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                "m2_pg_rail_legalization_displacement_weight must be finite "
                "and non-negative"
            )
        self.m2_pg_rail_legalization_displacement_weight = value

    def normalize_m2_pg_rail_legalization_mode(self):
        value = getattr(self, "m2_pg_rail_legalization_mode", "soft")
        if not isinstance(value, str):
            raise ValueError(
                "m2_pg_rail_legalization_mode must be 'soft', 'hybrid_hard', "
                "or 'subset_hard'"
            )
        value = value.strip().lower()
        if value not in ("soft", "hybrid_hard", "subset_hard"):
            raise ValueError(
                "m2_pg_rail_legalization_mode must be 'soft', 'hybrid_hard', "
                "or 'subset_hard'"
            )
        self.m2_pg_rail_legalization_mode = value

    def normalize_m2_pg_rail_legalization_rail_range(self):
        def normalize_index(name, default, allow_zero=False):
            raw_value = getattr(self, name, default)
            if isinstance(raw_value, bool):
                raise ValueError("%s must be an integer" % name)
            try:
                numeric_value = float(raw_value)
            except (TypeError, ValueError):
                raise ValueError("%s must be an integer" % name)
            minimum = 0 if allow_zero else 1
            if (
                not math.isfinite(numeric_value)
                or not numeric_value.is_integer()
                or numeric_value < minimum
            ):
                qualifier = "non-negative" if allow_zero else "positive"
                raise ValueError("%s must be a %s integer" % (name, qualifier))
            return int(numeric_value)

        start = normalize_index(
            "m2_pg_rail_legalization_hard_rail_start", 1
        )
        end = normalize_index(
            "m2_pg_rail_legalization_hard_rail_end", 0, allow_zero=True
        )
        if self.m2_pg_rail_legalization_mode == "subset_hard" and end < start:
            raise ValueError(
                "m2_pg_rail_legalization_hard_rail_end must be greater than "
                "or equal to m2_pg_rail_legalization_hard_rail_start in "
                "subset_hard mode"
            )
        self.m2_pg_rail_legalization_hard_rail_start = start
        self.m2_pg_rail_legalization_hard_rail_end = end

    def normalize_m2_pa_refine_limits(self):
        raw_neighbors = getattr(self, "m2_pa_refine_max_neighbors", 5)
        if isinstance(raw_neighbors, bool):
            raise ValueError("m2_pa_refine_max_neighbors must be a positive integer")
        try:
            numeric_neighbors = float(raw_neighbors)
        except (TypeError, ValueError):
            raise ValueError("m2_pa_refine_max_neighbors must be a positive integer")
        if (
            not math.isfinite(numeric_neighbors)
            or not numeric_neighbors.is_integer()
            or numeric_neighbors <= 0
        ):
            raise ValueError("m2_pa_refine_max_neighbors must be a positive integer")
        neighbors = int(numeric_neighbors)
        self.m2_pa_refine_max_neighbors = neighbors

        raw_displacement = getattr(
            self, "m2_pa_refine_max_displacement_sites", 50
        )
        try:
            displacement = float(raw_displacement)
        except (TypeError, ValueError):
            raise ValueError(
                "m2_pa_refine_max_displacement_sites must be numeric"
            )
        if not math.isfinite(displacement) or displacement < 0:
            raise ValueError(
                "m2_pa_refine_max_displacement_sites must be finite and non-negative"
            )
        self.m2_pa_refine_max_displacement_sites = displacement

    def normalize_post_legalization_adaptive_padding(self):
        for name, default in (
            ("post_legalization_adaptive_padding_flag", 0),
            ("post_legalization_padding_skip_m1_route", 1),
            ("post_legalization_padding_save_artifacts", 0),
        ):
            setattr(
                self,
                name,
                int(self._is_enabled(getattr(self, name, default))),
            )

        for name, default in (
            ("post_legalization_padding_hot_cell_ratio", 0.2),
            ("post_legalization_padding_row_free_ratio", 0.5),
        ):
            try:
                value = float(getattr(self, name, default))
            except (TypeError, ValueError):
                raise ValueError("%s must be numeric" % name)
            if not math.isfinite(value) or value < 0 or value > 1:
                raise ValueError("%s must be finite and in [0, 1]" % name)
            setattr(self, name, value)

        try:
            bin_ratio = float(getattr(self, "post_legalization_padding_overflow_bin_ratio", 0.2))
        except (TypeError, ValueError):
            raise ValueError("post_legalization_padding_overflow_bin_ratio must be numeric")
        if not math.isfinite(bin_ratio) or not 0 < bin_ratio <= 1:
            raise ValueError("post_legalization_padding_overflow_bin_ratio must be in (0, 1]")
        self.post_legalization_padding_overflow_bin_ratio = bin_ratio

        for name, default in (
            ("post_legalization_padding_max_sites", 1),
            ("post_legalization_padding_max_retries", 4),
            ("post_legalization_padding_rrr_iters", 0),
            ("post_legalization_padding_rounds", 1),
        ):
            raw_value = getattr(self, name, default)
            if isinstance(raw_value, bool):
                raise ValueError("%s must be a non-negative integer" % name)
            try:
                numeric_value = float(raw_value)
            except (TypeError, ValueError):
                raise ValueError("%s must be a non-negative integer" % name)
            if (
                not math.isfinite(numeric_value)
                or not numeric_value.is_integer()
                or numeric_value < 0
            ):
                raise ValueError("%s must be a non-negative integer" % name)
            setattr(self, name, int(numeric_value))

        smooth_kernel = getattr(
            self, "post_legalization_padding_smooth_kernel", 3
        )
        if isinstance(smooth_kernel, bool):
            raise ValueError(
                "post_legalization_padding_smooth_kernel must be a positive odd integer"
            )
        try:
            numeric_kernel = float(smooth_kernel)
        except (TypeError, ValueError):
            raise ValueError(
                "post_legalization_padding_smooth_kernel must be a positive odd integer"
            )
        if (
            not math.isfinite(numeric_kernel)
            or not numeric_kernel.is_integer()
            or int(numeric_kernel) <= 0
            or int(numeric_kernel) % 2 == 0
        ):
            raise ValueError(
                "post_legalization_padding_smooth_kernel must be a positive odd integer"
            )
        self.post_legalization_padding_smooth_kernel = int(numeric_kernel)

    def normalize_legalize_before_each_inflation(self):
        self.legalize_before_each_inflation_flag = int(
            self._is_enabled(
                getattr(self, "legalize_before_each_inflation_flag", 0)
            )
        )

    def normalize_inflation_area_budget_ratio(self):
        name = "inflation_area_budget_ratio"
        try:
            value = float(getattr(self, name, 0.1))
        except (TypeError, ValueError):
            raise ValueError("%s must be numeric" % name)
        if not math.isfinite(value) or value < 0:
            raise ValueError("%s must be finite and non-negative" % name)
        self.inflation_area_budget_ratio = value

    def normalize_inflation_density_weight_scale(self):
        name = "inflation_density_weight_scale"
        try:
            value = float(getattr(self, name, 0.1))
        except (TypeError, ValueError):
            raise ValueError("%s must be numeric" % name) from None
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("%s must be positive and finite" % name)
        self.inflation_density_weight_scale = value

    def normalize_inflation_filler_consumption_mode(self):
        name = "inflation_filler_consumption_mode"
        value = getattr(self, name, "filler_first")
        if not isinstance(value, str):
            raise ValueError("%s must be a string" % name)
        value = value.strip().lower()
        if value not in ("filler_first", "proportional", "capacity_only"):
            raise ValueError(
                "%s must be one of: filler_first, proportional, capacity_only"
                % name
            )
        self.inflation_filler_consumption_mode = value

    def normalize_gpugr_area_adjust_congestion_mode(self):
        name = "gpugr_area_adjust_congestion_mode"
        value = getattr(self, name, "max_hv")
        if not isinstance(value, str):
            raise ValueError("%s must be a string" % name)
        value = value.strip().lower()
        if value not in ("union", "max_hv", "max_hv_effective"):
            raise ValueError(
                "%s must be one of: union, max_hv, max_hv_effective" % name
            )
        self.gpugr_area_adjust_congestion_mode = value

    def normalize_l_shape_update_interval(self):
        name = "l_shape_update_interval"
        if not hasattr(self, name):
            return
        value = getattr(self, name)
        if isinstance(value, bool):
            raise ValueError("%s must be a positive integer" % name)
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            raise ValueError("%s must be a positive integer" % name)
        if (
            not math.isfinite(numeric_value)
            or not numeric_value.is_integer()
            or numeric_value <= 0
        ):
            raise ValueError("%s must be a positive integer" % name)
        setattr(self, name, int(numeric_value))

    _FAST_EGR_TOP_FLAG_KEYS = (
        "fast_egr_l_shape_flag",
        "fast_egr_area_adjust_flag",
    )

    _CELL_PADDING_CAP_DEFAULTS = {
        "cell_padding_max_utilization": 0.88,
        "cell_padding_single_side_max_utilization": 0.90,
    }

    _FAST_EGR_NET_WEIGHT_PRESET_DEFAULTS = {
        "fast_egr_congestion_net_weight_flag": 1,
        "fast_egr_congestion_net_weight_directional": 1,
        "fast_egr_congestion_net_weight_normalize": 1,
        "fast_egr_congestion_net_weight_interior_only": 1,
        "fast_egr_congestion_net_weight_min_span_bins": 3,
        "fast_egr_congestion_net_weight_alpha": 0.25,
        "fast_egr_congestion_net_weight_max": 1.5,
        "fast_egr_congestion_net_weight_beta": 0.5,
        "fast_egr_congestion_net_weight_start_overflow": 0.3,
        "fast_egr_congestion_net_weight_inflation_decay": 0.0,
        "fast_egr_congestion_net_weight_max_utilization": 0.9,
    }

    def apply_fast_egr_congestion_net_weight_preset(self):
        """Enable directional passthrough congestion net weighting by default when FastEGR L-shape is active."""
        use_fast_egr_l_shape = bool(
            self._is_enabled(getattr(self, "fast_egr_l_shape_flag", 0))
        )
        explicit = getattr(self, "_fast_egr_net_weight_explicit_keys", None)
        flag_key = "fast_egr_congestion_net_weight_flag"
        flag_explicit = (
            flag_key in explicit if explicit is not None else hasattr(self, flag_key)
        )
        if not use_fast_egr_l_shape:
            if hasattr(self, flag_key):
                self.fast_egr_congestion_net_weight_flag = (
                    int(self._is_enabled(getattr(self, flag_key, 0)))
                    if flag_explicit
                    else 0
                )
            return
        if flag_explicit and not self._is_enabled(getattr(self, flag_key, 0)):
            self.fast_egr_congestion_net_weight_flag = 0
            return
        for key, value in self._FAST_EGR_NET_WEIGHT_PRESET_DEFAULTS.items():
            is_explicit = (
                key in explicit if explicit is not None else hasattr(self, key)
            )
            if not is_explicit:
                setattr(self, key, value)
        self.fast_egr_congestion_net_weight_flag = int(
            self._is_enabled(getattr(self, flag_key, 1))
        )

    _SCHEMA_DEFAULT_DICT_CACHE = None

    @classmethod
    def _load_schema_default_dict(cls):
        if cls._SCHEMA_DEFAULT_DICT_CACHE is None:
            schema_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "params.json"
            )
            if os.path.exists(schema_path):
                with open(schema_path, "r") as stream:
                    schema = json.load(stream)
                cls._SCHEMA_DEFAULT_DICT_CACHE = {
                    key: value.get("default") for key, value in schema.items()
                }
            else:
                cls._SCHEMA_DEFAULT_DICT_CACHE = {}
        return cls._SCHEMA_DEFAULT_DICT_CACHE

    def _is_ecc_routability_placement(self):
        is_ecc = (
            str(getattr(self, "place_io_engine", "") or "").strip().lower()
            == "ecc"
        )
        flow_kind = (
            str(getattr(self, "flow_kind", "placement") or "placement").strip().lower()
        )
        global_place_on = self._is_enabled(getattr(self, "global_place_flag", 1))
        routability_on = self._is_enabled(getattr(self, "routability_opt_flag", 0))
        return is_ecc and flow_kind == "placement" and global_place_on and routability_on

    def normalize_cell_padding_params(self):
        if not hasattr(self, "cell_padding_x"):
            self.cell_padding_x = 0
        if hasattr(self, "cell_padding_sites"):
            raw_sites = getattr(self, "cell_padding_sites")
            if isinstance(raw_sites, bool):
                raise ValueError("cell_padding_sites must be a non-negative integer")
            try:
                numeric_sites = float(raw_sites)
            except (TypeError, ValueError):
                raise ValueError("cell_padding_sites must be a non-negative integer")
            if (
                not math.isfinite(numeric_sites)
                or not numeric_sites.is_integer()
                or numeric_sites < 0
            ):
                raise ValueError("cell_padding_sites must be a non-negative integer")
            self.cell_padding_sites = int(numeric_sites)

        for flag_name in (
            "single_side_cell_padding_flag",
            "detailed_place_with_padding_flag",
        ):
            if not hasattr(self, flag_name):
                continue
            raw_flag = getattr(self, flag_name)
            if isinstance(raw_flag, bool):
                setattr(self, flag_name, int(raw_flag))
            elif isinstance(raw_flag, str):
                normalized = raw_flag.strip().lower()
                if normalized in ("1", "true", "yes", "on"):
                    setattr(self, flag_name, 1)
                elif normalized in ("0", "false", "no", "off"):
                    setattr(self, flag_name, 0)
                else:
                    raise ValueError("%s must be 0 or 1" % flag_name)
            elif isinstance(raw_flag, int) and raw_flag in (0, 1):
                setattr(self, flag_name, int(raw_flag))
            else:
                raise ValueError("%s must be 0 or 1" % flag_name)

        use_three_tier_caps = self._is_ecc_routability_placement()
        cap_explicit = getattr(self, "_cell_padding_cap_explicit_keys", None)
        for cap_name, active_default in self._CELL_PADDING_CAP_DEFAULTS.items():
            is_explicit = (
                (cap_name in cap_explicit)
                if cap_explicit is not None
                else hasattr(self, cap_name)
            ) or bool(getattr(self, "_%s_explicit" % cap_name, False))
            default_cap = active_default if use_three_tier_caps else 0.0
            if not is_explicit:
                setattr(self, cap_name, default_cap)
                continue
            raw_cap = getattr(self, cap_name, default_cap)
            if raw_cap is None:
                setattr(self, cap_name, default_cap)
                continue
            try:
                cap_val = float(raw_cap)
            except (TypeError, ValueError):
                raise ValueError("%s must be numeric" % cap_name)
            if not math.isfinite(cap_val) or cap_val < 0.0 or cap_val > 1.0:
                raise ValueError("%s must be finite and in [0, 1]" % cap_name)
            setattr(self, cap_name, cap_val)

    def normalize_fast_egr_area_adjust_params(self):
        # fromCmdLine supplies strings, including "0"/"false" for disabled flags.
        explicit = getattr(self, "_fast_egr_top_explicit_keys", None)
        schema_defaults = getattr(self, "_fast_egr_schema_defaults", None) or {}
        is_ecc = (
            str(getattr(self, "place_io_engine", "") or "").strip().lower()
            == "ecc"
        )
        flow_kind = str(getattr(self, "flow_kind", "placement") or "placement").strip().lower()
        is_placement_flow = flow_kind == "placement"
        global_place_on = self._is_enabled(getattr(self, "global_place_flag", 1))

        def _is_top_explicit(key):
            return (explicit is not None and key in explicit) or bool(
                getattr(self, "_%s_explicit" % key, False)
            )

        l_dir_explicit = _is_top_explicit("fast_egr_l_shape_flag")
        area_explicit = _is_top_explicit("fast_egr_area_adjust_flag")

        ecc_default = 1 if (is_ecc and is_placement_flow and global_place_on) else 0
        raw_l_dir = self._is_enabled(
            getattr(self, "fast_egr_l_shape_flag", ecc_default)
            if l_dir_explicit
            else schema_defaults.get("fast_egr_l_shape_flag", ecc_default)
        )
        raw_area = self._is_enabled(
            getattr(self, "fast_egr_area_adjust_flag", ecc_default)
            if area_explicit
            else schema_defaults.get("fast_egr_area_adjust_flag", ecc_default)
        )

        if not is_ecc or not is_placement_flow or not global_place_on:
            if not l_dir_explicit:
                raw_l_dir = False
            if not area_explicit:
                raw_area = False
        else:
            if not l_dir_explicit and self._is_enabled(
                getattr(self, "l_shape_use_ggr_topology", 0)
            ):
                raw_l_dir = False
            if (
                not area_explicit
                and not self._is_enabled(getattr(self, "adjust_gpugr_area_flag", 0))
                and (
                    self._is_enabled(getattr(self, "adjust_rudy_area_flag", 0))
                    or self._is_enabled(getattr(self, "adjust_nctugr_area_flag", 0))
                    or self._is_enabled(getattr(self, "adjust_pin_area_flag", 0))
                )
            ):
                raw_area = False

        self.fast_egr_l_shape_flag = int(raw_l_dir)
        self.fast_egr_area_adjust_flag = int(raw_area)
        for name, choices in (
            ("fast_egr_area_adjust_congestion_mode", ("max_hv", "max_hv_effective", "union")),
            ("fast_egr_area_adjust_grid_mode", ("placement", "route_grid")),
            ("fast_egr_area_adjust_bbox_mode", ("die", "core")),
        ):
            value = getattr(self, name, choices[0])
            if not isinstance(value, str) or value.strip().lower() not in choices:
                raise ValueError("%s must be one of %s" % (name, ", ".join(choices)))
            setattr(self, name, value.strip().lower())

    def normalize_params(self):
        self.normalize_removed_l_shape_weight_schedule()
        self.normalize_iopin_density_weight()
        self.normalize_m2_pg_rail_density_weight()
        self.normalize_m2_pg_rail_legalization_mode()
        self.normalize_m2_pg_rail_legalization_rail_range()
        self.normalize_m2_pg_rail_legalization_displacement_weight()
        self.normalize_m2_pa_refine_limits()
        self.normalize_post_legalization_adaptive_padding()
        self.normalize_legalize_before_each_inflation()
        self.normalize_inflation_area_budget_ratio()
        self.normalize_inflation_density_weight_scale()
        self.normalize_inflation_filler_consumption_mode()
        self.normalize_gpugr_area_adjust_congestion_mode()
        self.apply_fast_egr_congestion_net_weight_preset()
        self.normalize_l_shape_update_interval()
        self.normalize_cell_padding_params()

    def _record_fast_egr_explicit_keys(self, keys, *, replace_from=None):
        groups = (
            ("_fast_egr_top_explicit_keys", self._FAST_EGR_TOP_FLAG_KEYS),
            ("_fast_egr_net_weight_explicit_keys", self._FAST_EGR_NET_WEIGHT_PRESET_DEFAULTS),
            ("_cell_padding_cap_explicit_keys", self._CELL_PADDING_CAP_DEFAULTS),
        )
        for attr, tracked in groups:
            if replace_from is not None and attr in replace_from:
                setattr(self, attr, set(replace_from[attr]))
                continue
            bucket = getattr(self, attr, None)
            if bucket is None:
                bucket = set()
                setattr(self, attr, bucket)
            for key in keys:
                if key in tracked:
                    bucket.add(key)

    def fromJson(self, data, *, _is_schema_defaults=None):
        """
        @brief load from json
        """
        if _is_schema_defaults is not None:
            is_schema_dump = bool(_is_schema_defaults)
        else:
            schema_dict = self._load_schema_default_dict()
            is_schema_dump = (
                bool(schema_dict)
                and "_fast_egr_top_explicit_keys" not in data
                and not hasattr(self, "_fast_egr_top_explicit_keys")
                and data == schema_dict
            )
        if is_schema_dump:
            self._l_shape_update_interval_from_schema = True
            self._fast_egr_schema_defaults = {
                key: data[key]
                for key in self._FAST_EGR_TOP_FLAG_KEYS
                if key in data
            }
            self._fast_egr_top_explicit_keys = set()
            self._fast_egr_net_weight_explicit_keys = set()
            self._cell_padding_cap_explicit_keys = set()
        else:
            if (
                "l_shape_update_interval" in data
                and "_l_shape_update_interval_from_schema" not in data
            ):
                self._l_shape_update_interval_from_schema = False
            self._record_fast_egr_explicit_keys(data, replace_from=data)
        for key, value in data.items():
            if key in (
                "_fast_egr_top_explicit_keys",
                "_fast_egr_net_weight_explicit_keys",
                "_cell_padding_cap_explicit_keys",
            ):
                continue
            self.__dict__[key] = value
        self.normalize_fast_egr_area_adjust_params()
        self.apply_l_shape_routability_preset()
        self.normalize_params()

    def dump(self, filename):
        """
        @brief dump to json file
        """
        with open(filename, "w") as f:
            json.dump(self.toJson(), f)

    def load(self, args):
        """
        @brief load parameters
        """
        if len(args) == 1 and args[0].endswith(".json"):
            with open(args[0], "r") as f:
                self.fromJson(json.load(f))
        else:
            self.fromCmdLine(args)

    def __str__(self):
        """
        @brief string
        """
        return str(self.toJson())

    def __repr__(self):
        """
        @brief print
        """
        return self.__str__()

    def __eq__(self, other):
        """
        @brief test equality
        """
        if isinstance(other, Params):
            ignore = {"params_dict"}
            return all(
                (self.__dict__[key] == other.__dict__[key]) | (key in ignore)
                for key in self.__dict__
            )
        return False

    def design_name(self):
        """
        @brief speculate the design name for dumping out intermediate solutions
        """    
        return self.base_design_name

    def solution_file_suffix(self):
        """
        @brief speculate placement solution file suffix
        """
        if self.def_input is not None and os.path.exists(self.def_input):  # LEF/DEF
            return "def"
        else:  # Bookshelf
            return "pl"

    def fromCmdLine(self, args):
        """
        @brief load from command line
        """
        parsed = [
            (k.lstrip("--"), v) for k, v in (arg.split("=") for arg in args)
        ]
        self._record_fast_egr_explicit_keys(key for key, _ in parsed)
        for key, value in parsed:
            if key == "l_shape_update_interval":
                self._l_shape_update_interval_from_schema = False
            self.__dict__[key] = value
        self.normalize_fast_egr_area_adjust_params()
        self.apply_l_shape_routability_preset()
        self.normalize_params()

    def update(self, params):
        """
        @brief update parameters
        """
        if isinstance(params, dict):
            self.fromJson(params)
        elif isinstance(params, str):
            self.load([params])
        elif isinstance(params, list):
            self.load(params)
        elif isinstance(params, Params):
            self.fromJson(params.__dict__)
