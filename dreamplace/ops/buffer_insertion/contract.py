import json
from dataclasses import dataclass, field
from pathlib import Path


def _as_list(value):
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _as_rows(value):
    rows = _as_list(value)
    return [list(row) for row in rows]


def _finite_len(value):
    return len(_as_list(value))


def _nonempty(value):
    return _finite_len(value) > 0


def _fallback_family_candidate_table(flat_libcell_info, preserve_vt=True):
    families = {}
    for cell_id, row in enumerate(_as_rows(flat_libcell_info)):
        if len(row) < 4:
            continue
        main_id = int(round(float(row[1])))
        size = float(row[2])
        vt = int(round(float(row[3]))) if len(row) > 3 else 0
        key = (main_id, vt) if preserve_vt else (main_id, None)
        families.setdefault(key, []).append((size, cell_id, vt, main_id))
    table = {}
    for key, rows in families.items():
        rows = sorted(rows, key=lambda item: (item[0], item[1]))
        table[key] = {
            "sizes": [row[0] for row in rows],
            "cell_ids": [row[1] for row in rows],
            "vts": [row[2] for row in rows],
            "main_ids": [row[3] for row in rows],
        }
    return table


def _family_candidate_table(flat_libcell_info):
    if hasattr(flat_libcell_info, "detach"):
        try:
            from dreamplace.ops.discrete_gradient_topk.discrete_gradient_topk import (
                build_family_candidate_table,
            )

            table = build_family_candidate_table(flat_libcell_info, preserve_vt=True)
            return {
                key: {
                    "sizes": _as_list(value["sizes"]),
                    "cell_ids": _as_list(value["cell_ids"]),
                    "vts": _as_list(value["vts"]),
                    "main_ids": _as_list(value["main_ids"]),
                }
                for key, value in table.items()
            }
        except Exception:
            pass
    return _fallback_family_candidate_table(flat_libcell_info, preserve_vt=True)


@dataclass(frozen=True)
class BufferFamilyLegalTable:
    main_id: int
    vt: int
    legal_cell_ids: list
    legal_master_names: list
    legal_size_values: list
    legal_main_type_indices: list = field(default_factory=list)
    legal_buffer_pin_pairs: list = field(default_factory=list)

    @classmethod
    def from_metadata(cls, metadata, main_id, preferred_master_name=""):
        flat_info = getattr(metadata, "flat_libcell_info", None)
        family_table = _family_candidate_table(flat_info)
        matching_keys = [key for key in family_table if int(key[0]) == int(main_id)]
        if not matching_keys:
            return None, ["empty_buffer_legal_table"]
        if len(matching_keys) > 1:
            preferred = str(preferred_master_name or "").strip().casefold()
            if preferred and not preferred.startswith("auto:"):
                names = _as_list(getattr(metadata, "flat_libcell_names", []))
                preferred_keys = []
                for key in matching_keys:
                    rows = family_table[key]
                    cell_ids = [int(cell_id) for cell_id in rows["cell_ids"]]
                    if any(
                        0 <= cell_id < len(names)
                        and str(names[cell_id]).casefold() == preferred
                        for cell_id in cell_ids
                    ):
                        preferred_keys.append(key)
                if len(preferred_keys) == 1:
                    matching_keys = preferred_keys
                else:
                    return None, ["unsupported_multiple_buffer_vt"]
            else:
                return None, ["unsupported_multiple_buffer_vt"]

        key = matching_keys[0]
        rows = family_table[key]
        cell_ids = [int(cell_id) for cell_id in rows["cell_ids"]]
        names = _as_list(getattr(metadata, "flat_libcell_names", []))
        raw_pin_pairs = getattr(metadata, "buffer_master_pins", None)
        pin_pairs_list = _as_list(raw_pin_pairs) if raw_pin_pairs is not None else []
        legal_names = [
            str(names[cell_id]) if 0 <= cell_id < len(names) else ""
            for cell_id in cell_ids
        ]
        legal_pin_pairs = []
        if pin_pairs_list:
            for cell_id, master_name in zip(cell_ids, legal_names):
                pair = pin_pairs_list[cell_id] if 0 <= cell_id < len(pin_pairs_list) else None
                if pair is None or len(pair) != 2:
                    return None, [f"{master_name or cell_id}:not_qualified_buffer"]
                legal_pin_pairs.append((str(pair[0]), str(pair[1])))
        sizes = [float(size) for size in rows["sizes"]]
        return cls(
            main_id=int(main_id),
            vt=int(key[1] if key[1] is not None else 0),
            legal_cell_ids=cell_ids,
            legal_master_names=legal_names,
            legal_size_values=sizes,
            legal_main_type_indices=[int(main_id)] * len(cell_ids),
            legal_buffer_pin_pairs=legal_pin_pairs,
        ), []


class BufferFamilyContract:
    def __init__(
        self,
        metadata,
        backend="unknown",
        preferred_master_name="",
        candidate_drive_type_mode="single_fixed",
        drive_strength_table="",
    ):
        self.drive_strength_table = drive_strength_table
        self.metadata = metadata
        self.backend = backend
        self.preferred_master_name = str(preferred_master_name or "").strip()
        self.candidate_drive_type_mode = str(
            candidate_drive_type_mode or "single_fixed"
        ).strip()

    @classmethod
    def from_buffering_params(cls, metadata, params, backend="unknown"):
        return cls(
            metadata,
            drive_strength_table=getattr(params, "buffering_candidate_drive_strength_table", ""),
            backend=backend,
            preferred_master_name=getattr(
                params,
                "buffering_fixed_buffer_master",
                "",
            ),
            candidate_drive_type_mode=getattr(
                params,
                "buffering_candidate_drive_type_mode",
                "single_fixed",
            ),
        )

    def _typed_legal_table(self, typed_masters):
        """Build a configured master table even when OpenSTA exposes separate families.

        The legacy contract intentionally requires one equivalent-cell family.
        Typed candidate buffering is different: each table row names its own
        legal cell and the timing provider uses that cell's LUT directly.  The
        table therefore carries the native main-family id per row while keeping
        the first family id as the compatibility value used by candidate
        geometry records.
        """
        names = _as_list(getattr(self.metadata, "flat_libcell_names", []))
        rows = _as_rows(getattr(self.metadata, "flat_libcell_info", []))
        raw_pin_pairs = getattr(self.metadata, "buffer_master_pins", None)
        pin_pairs_list = _as_list(raw_pin_pairs) if raw_pin_pairs is not None else []
        has_native_pin_eligibility = raw_pin_pairs is not None and len(pin_pairs_list) == len(names)
        raw_candidate_main_ids = getattr(
            self.metadata, "buffer_main_type_candidate_indices", None
        )
        has_candidate_main_ids = raw_candidate_main_ids is not None
        candidate_main_ids = {
            int(value) for value in _as_list(raw_candidate_main_ids)
        }
        by_name = {
            str(name): (cell_id, rows[cell_id])
            for cell_id, name in enumerate(names)
            if cell_id < len(rows)
        }
        cell_ids = []
        master_names = []
        size_values = []
        main_ids = []
        pin_pairs = []
        missing = []
        for master_name in typed_masters:
            match = by_name.get(master_name)
            if match is None:
                missing.append(master_name)
                continue
            cell_id, row = match
            if len(row) < 3:
                missing.append(master_name + ":missing_cell_info")
                continue
            main_id = int(round(float(row[1])))
            if has_native_pin_eligibility:
                pair = pin_pairs_list[cell_id]
                if pair is None or len(pair) != 2:
                    missing.append(master_name + ":not_qualified_buffer")
                    continue
                pin_pairs.append((str(pair[0]), str(pair[1])))
            elif has_candidate_main_ids and main_id not in candidate_main_ids:
                missing.append(master_name + ":not_buffer_family")
                continue
            cell_ids.append(int(cell_id))
            master_names.append(str(master_name))
            size_values.append(float(row[2]))
            main_ids.append(main_id)
        if missing:
            return None, missing
        if not cell_ids:
            return None, ["empty_typed_buffer_table"]
        return BufferFamilyLegalTable(
            main_id=int(main_ids[0]),
            vt=0,
            legal_cell_ids=cell_ids,
            legal_master_names=master_names,
            legal_size_values=size_values,
            legal_main_type_indices=main_ids,
            legal_buffer_pin_pairs=pin_pairs,
        ), []

    def _basic_reasons(self, legal_table):
        reasons = []
        if legal_table is None:
            return reasons

        required_vector_fields = (
            "flat_libcell_names",
            "flat_libcell_width",
            "flat_libcell_height",
            "flat_libcell_leakage",
            "cell_id_2_libpin_id_start",
            "flat_lib_pin_cap",
            "cell_id_2_arc_id_start",
            "flat_libarc_info",
        )
        for field_name in required_vector_fields:
            if not _nonempty(getattr(self.metadata, field_name, None)):
                reasons.append("missing_" + field_name)

        for field_name in (
            "f_delay_flat_luts_values",
            "r_delay_flat_luts_values",
            "f_trans_flat_luts_values",
            "r_trans_flat_luts_values",
        ):
            if not _nonempty(getattr(self.metadata, field_name, None)):
                reasons.append("missing_" + field_name)

        names = _as_list(getattr(self.metadata, "flat_libcell_names", []))
        if any(cell_id >= len(names) or not legal_table.legal_master_names[idx]
               for idx, cell_id in enumerate(legal_table.legal_cell_ids)):
            reasons.append("missing_master_name")

        cell_pin_start = [int(value) for value in _as_list(getattr(self.metadata, "cell_id_2_libpin_id_start", []))]
        pin_caps = [float(value) for value in _as_list(getattr(self.metadata, "flat_lib_pin_cap", []))]
        lib_pin_names = [str(value) for value in _as_list(getattr(self.metadata, "flat_lib_pin_names", []))]
        legal_pin_pairs = list(getattr(legal_table, "legal_buffer_pin_pairs", []) or [])
        input_offsets = []
        for idx, cell_id in enumerate(legal_table.legal_cell_ids):
            if cell_id + 1 >= len(cell_pin_start):
                reasons.append("missing_libpin_offsets")
                continue
            begin = cell_pin_start[cell_id]
            end = cell_pin_start[cell_id + 1]
            caps = pin_caps[begin:end]
            resolved_offset = None
            if idx < len(legal_pin_pairs) and lib_pin_names and end <= len(lib_pin_names):
                expected_input = legal_pin_pairs[idx][0]
                for offset, pin_name in enumerate(lib_pin_names[begin:end]):
                    if pin_name == expected_input:
                        resolved_offset = offset
                        break
                if resolved_offset is None or resolved_offset >= len(caps) or caps[resolved_offset] <= 0.0:
                    reasons.append("missing_input_cap")
                else:
                    input_offsets.append(resolved_offset)
            else:
                positive_offsets = [offset for offset, cap in enumerate(caps) if cap > 0.0]
                if not positive_offsets:
                    reasons.append("missing_input_cap")
                else:
                    input_offsets.append(positive_offsets[0])
        if input_offsets and len(set(input_offsets)) > 1:
            reasons.append("unstable_input_pin_offset")

        arc_start = [int(value) for value in _as_list(getattr(self.metadata, "cell_id_2_arc_id_start", []))]
        arc_offsets = []
        for cell_id in legal_table.legal_cell_ids:
            if cell_id + 1 >= len(arc_start):
                reasons.append("missing_arc_offsets")
                continue
            if arc_start[cell_id + 1] <= arc_start[cell_id]:
                reasons.append("missing_timing_arc")
            else:
                arc_offsets.append(0)
        if arc_offsets and len(set(arc_offsets)) > 1:
            reasons.append("unstable_timing_arc_offset")

        return sorted(set(reasons))

    def build_artifact(self):
        from .fast_buffer_types import (
            FAST_BUFFERS_MODE,
            TYPED_DRIVE_TYPE_MODES,
            fast_buffer_master_names,
        )

        if self.candidate_drive_type_mode in TYPED_DRIVE_TYPE_MODES:
            if self.candidate_drive_type_mode == FAST_BUFFERS_MODE:
                master_names = fast_buffer_master_names(self.metadata)
            elif self.drive_strength_table:
                payload = json.loads(Path(self.drive_strength_table).read_text())
                master_names = [row["master_name"] for row in payload["buffers"]]
            else:
                from .drive_type_table import resolve_drive_type_masters_for_library

                master_names = resolve_drive_type_masters_for_library(
                    _as_list(getattr(self.metadata, "flat_libcell_names", []))
                )
            if master_names or self.drive_strength_table:
                legal_table, typed_reasons = self._typed_legal_table(master_names)
            else:
                legal_table, typed_reasons = None, ["missing_configured_drive_strength_table"]
            unsupported_reasons = list(typed_reasons)
            if legal_table is not None:
                unsupported_reasons.extend(self._basic_reasons(legal_table))
            status = (
                "ok" if not unsupported_reasons and legal_table is not None else "unsupported"
            )
            legal_cell_ids = legal_table.legal_cell_ids if legal_table is not None else []
            return {
                "artifact": "buffering_buffer_family_contract",
                "artifact_version": 1,
                "status": status,
                "backend": self.backend,
                "buffer_main_type_index": (
                    legal_table.main_id if legal_table is not None else -1
                ),
                "buffer_main_type_indices": (
                    legal_table.legal_main_type_indices if legal_table is not None else []
                ),
                "buffer_main_type_status": "typed_table",
                "buffer_vt": None,
                "bsu_semantics": "typed_table_index",
                "legal_cell_ids": legal_cell_ids,
                "legal_master_names": (
                    legal_table.legal_master_names if legal_table is not None else []
                ),
                "legal_size_values": (
                    legal_table.legal_size_values if legal_table is not None else []
                ),
                "legal_buffer_pin_pairs": (
                    [list(pair) for pair in legal_table.legal_buffer_pin_pairs]
                    if legal_table is not None and legal_table.legal_buffer_pin_pairs
                    else []
                ),
                "unsupported_reasons": sorted(set(reason for reason in unsupported_reasons if reason)),
            }
        main_id = int(getattr(self.metadata, "buffer_main_type_index", -1))
        export_status = str(getattr(self.metadata, "buffer_main_type_status", "unknown"))
        if main_id < 0 and self.preferred_master_name:
            candidates = _as_list(getattr(self.metadata, "buffer_main_type_candidate_indices", []))
            names = _as_list(getattr(self.metadata, "flat_libcell_names", []))
            rows = _as_rows(getattr(self.metadata, "flat_libcell_info", []))
            for cell_id, name in enumerate(names):
                if str(name).casefold() == self.preferred_master_name.casefold():
                    candidate = int(rows[cell_id][1])
                    if candidate in candidates:
                        main_id = candidate
                        export_status = "ok"
                    break
        unsupported_reasons = []
        if main_id < 0:
            unsupported_reasons.append(export_status if export_status != "ok" else "invalid_buffer_main_type_index")

        legal_table = None
        if main_id >= 0:
            legal_table, table_reasons = BufferFamilyLegalTable.from_metadata(
                self.metadata,
                main_id,
                preferred_master_name=self.preferred_master_name,
            )
            unsupported_reasons.extend(table_reasons)
            unsupported_reasons.extend(self._basic_reasons(legal_table))

        status = "ok" if not unsupported_reasons and legal_table is not None else "unsupported"
        legal_cell_ids = legal_table.legal_cell_ids if legal_table is not None else []
        artifact = {
            "artifact": "buffering_buffer_family_contract",
            "artifact_version": 1,
            "status": status,
            "backend": self.backend,
            "buffer_main_type_index": main_id,
            "buffer_main_type_status": export_status,
            "buffer_vt": legal_table.vt if legal_table is not None else None,
            "bsu_semantics": "diff_sizing_family_local_legal_index",
            "legal_cell_ids": legal_cell_ids,
            "legal_master_names": legal_table.legal_master_names if legal_table is not None else [],
            "legal_size_values": legal_table.legal_size_values if legal_table is not None else [],
            "legal_buffer_pin_pairs": (
                [list(pair) for pair in legal_table.legal_buffer_pin_pairs]
                if legal_table is not None and legal_table.legal_buffer_pin_pairs
                else []
            ),
            "buffer_main_type_indices": (
                legal_table.legal_main_type_indices if legal_table is not None else []
            ),
            "bsu_to_cell_id": {
                str(index): int(cell_id)
                for index, cell_id in enumerate(legal_cell_ids)
            },
            "unsupported_reasons": sorted(set(reason for reason in unsupported_reasons if reason)),
        }
        return artifact

    def write_artifact(self, output_path):
        artifact = self.build_artifact()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
        return artifact
