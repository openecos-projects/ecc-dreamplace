"""Live EccDB, timing propagation and compiled rebuffer integration."""

import copy
import ctypes
import math
from pathlib import Path

import pytest

from dreamplace.Params import Params, _schema_defaults
from dreamplace.macroPlaceDB import MacroPlaceDB
from dreamplace.NonLinearPlace import NonLinearPlace
from dreamplace.ops.placeio_ecc.commit_verify import commit_buffer_actions_verified
from dreamplace.ops.placeio_eccdb.place_io import EccdbPlaceIOBackend, _ZippedRows
from dreamplace.ops.rebuffer import rebuffer_cpp


@pytest.fixture
def timed_design(tmp_path):
    native = getattr(pytest.importorskip("ecc_tools_bin.ecc_py"), "eccdb", None)
    if native is None:
        pytest.skip("Requires native EccDB bindings")
    lef = tmp_path / "buffers.lef"
    lef.write_text(
        """VERSION 5.8 ;
UNITS DATABASE MICRONS 1000 ; END UNITS
LAYER M1 TYPE ROUTING ; DIRECTION HORIZONTAL ; PITCH 0.2 ; WIDTH 0.1 ; SPACING 0.1 ; END M1
SITE CORE CLASS CORE ; SIZE 1 BY 1 ; END CORE
"""
        + "".join(
            f"""MACRO {name}
 CLASS CORE ;
 SIZE {width} BY 1 ;
 PIN A DIRECTION INPUT ; USE SIGNAL ; END A
 PIN Y DIRECTION OUTPUT ; USE SIGNAL ; END Y
END {name}
"""
            for name, width in (("BUF", 1), ("BUF_X2", 2))
        )
        + "END LIBRARY\n"
    )
    design = tmp_path / "buffer.def"
    design.write_text("""VERSION 5.8 ;
DESIGN top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 16000 1000 ) ;
ROW r CORE 0 0 N DO 16 BY 1 STEP 1000 0 ;
COMPONENTS 4 ;
- driver BUF + PLACED ( 1000 0 ) N ;
- sink BUF + PLACED ( 8000 0 ) N ;
- fixed BUF_X2 + FIXED ( 12000 0 ) N ;
- spare BUF + PLACED ( 11000 0 ) N ;
END COMPONENTS
PINS 2 ;
- IN + NET in + DIRECTION INPUT + FIXED ( 0 0 ) N ;
- OUT + NET out + DIRECTION OUTPUT + FIXED ( 16000 0 ) N ;
END PINS
NETS 3 ;
- in ( PIN IN ) ( driver A ) ;
- mid ( driver Y ) ( sink A ) ( fixed A ) ( spare A ) ;
- out ( sink Y ) ( PIN OUT ) ;
END NETS
END DESIGN
""")
    liberty = tmp_path / "buffers.lib"
    liberty.write_text(
        """library (buffers) {
  delay_model : table_lookup;
  time_unit : "1ns";
  capacitive_load_unit (1, pf);
  nom_voltage : 1;
  lu_table_template (delay) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01,0.1");
    index_2 ("0.01,0.1");
  }
"""
        + "".join(
            f"""  cell ({name}) {{
    pin (A) {{ direction : input; capacitance : 0.02; }}
    pin (Y) {{
      direction : output;
      max_capacitance : 0.2;
      max_transition : 0.2;
      function : "A";
      timing () {{
        related_pin : "A";
        timing_sense : positive_unate;
        timing_type : combinational;
        cell_rise (delay) {{ values ("0.1,0.11","0.11,0.12"); }}
        cell_fall (delay) {{ values ("0.1,0.11","0.11,0.12"); }}
        rise_transition (delay) {{ values ("0.04,0.05","0.05,0.06"); }}
        fall_transition (delay) {{ values ("0.04,0.05","0.05,0.06"); }}
      }}
    }}
  }}
"""
            for name in ("BUF", "BUF_X2")
        )
        + "}\n"
    )
    sdc = tmp_path / "timing.sdc"
    sdc.write_text("""create_clock -name clk -period 0.0205
set_input_delay -clock clk 0.01 [get_ports IN]
set_output_delay -clock clk 0.01 [get_ports OUT]
""")
    params = Params()
    vars(params).update(copy.deepcopy(_schema_defaults()))
    params.place_io_engine = "eccdb"
    params.with_sta = True
    params.def_input = str(design)
    params.result_dir = str(tmp_path)
    params.design_inputs = {
        "lef_paths": [str(lef)],
        "lib": [str(liberty)],
        "sdc": str(sdc),
        "work_dir": str(tmp_path),
        "timing_model_only": True,
    }
    params.gpu = params.enable_fillers = params.plot_flag = 0
    params.num_threads = 2
    params.global_place_flag = 1
    params.random_center_init_flag = params.legalize_flag = params.detailed_place_flag = 0
    params.routability_opt_flag = params.timing_opt_enabled = 0
    return native.Database.open_lef_def([lef], design), params


@pytest.mark.parametrize("mode", ["size_only", "joint"])
def test_writeback_and_runtime_projection_retime_current_generation(timed_design, mode):
    db, params = timed_design
    params.placement_sizing_mode = mode
    params.timing_surrogate_mode = "lut_only"
    params.differentiable_timing_obj = 1
    params.dump_flute_length_flag = True
    params.global_place_stages[0].update(iteration=0, optimizer="adam")
    placedb = MacroPlaceDB(db)
    placedb.setup_rawdb(params)
    placedb.init_db(params)
    placer = NonLinearPlace(params, placedb, None)
    original = placer.data_collections.timing_model_lease
    original.require_current()

    # Commit a different master first. The zero-step optimizer still projects
    # its initial size back to BUF, forcing a second native refresh.
    driver = placedb.pydb.node_name2id_map["driver"]
    placedb.inst_cell_id[driver] = placedb.pydb.flat_libcell_names.index("BUF_X2")
    placer(params, placedb)

    assert placedb.rawdb.refresh_generation == original.generation + 2
    lengths = Path(params.result_dir) / f"{params.design_name()}_flute_length.txt"
    assert len(lengths.read_text().splitlines()) == placedb.num_nets + 1
    with pytest.raises(RuntimeError, match="invalid or replaced native generation"):
        original.require_current()
    assert placedb.pydb.node_master_names[driver] == "BUF"
    assert placer.last_projection_runtime_refresh_summary["num_changed_instances"] == 1
    final = placer.last_final_check_timing_record
    for key in ("wns", "tns"):
        assert math.isfinite(final[key]) and final[key] < 0
        assert final[key] == placer.last_timing_metrics[key]


def test_repair_reentry_times_legalized_native_design(timed_design):
    from dreamplace.flows.baselines.repair_buffering import reenter_after_repair_buffering

    db, params = timed_design
    params.global_place_flag = 0
    params.repair_buffering_enable = 1
    params.repair_buffering_mode = "repair_design"
    params.repair_buffering_max_passes = 1
    placedb = MacroPlaceDB(db)
    placedb.setup_rawdb(params)
    placedb.init_db(params)
    placer = NonLinearPlace(params, placedb, None)
    _, _, metrics = reenter_after_repair_buffering(placer, params, placedb)
    legalize = metrics["repair_buffering_stage"]["legalize"]
    assert placedb.rawdb.refresh_generation > 0
    assert legalize["sta_status"] == "ok", legalize.get("error")
    assert all(math.isfinite(legalize[key]) for key in ("wns", "tns"))


def test_native_rebuffer_mixed_rollback_restores_masters_and_timing(timed_design):
    db, params = timed_design
    params.repair_buffering_enable = 1
    raw = EccdbPlaceIOBackend(db, params)
    before = raw.pydb
    for rows in (before.flat_libarc_info, before.flat_libcell_info):
        assert isinstance(rows, _ZippedRows)
        assert ctypes.pythonapi.PySequence_Check(ctypes.py_object(rows)) == 1
    rebuilt = rebuffer_cpp.rebuild_timing_carrier(before, before)
    assert list(rebuilt["pin_names"]) == list(before.pin_names)

    resize = dict(
        action_kind="resize_cell",
        instance_name="driver",
        node_id=before.node_name2id_map["driver"],
        net_name="mid",
        target_cell_index=before.flat_libcell_names.index("BUF_X2"),
        target_master_name="BUF_X2",
    )
    # Deliberately detour past the sink, making slack worse on the only path.
    insert = dict(
        action_kind="buffer_insert",
        net_name="mid",
        buffer_master_name="BUF",
        candidate_location_x_dbu=15000,
        candidate_location_y_dbu=0,
        downstream_pin_names=["sink:A"],
        segment_tree_depth=0,
    )
    result = commit_buffer_actions_verified(raw, [resize, insert])

    assert result["status"] == "ok" and result["core"] == "cpp"
    (chunk,) = result["chunks"]
    assert chunk["wns_after_ps"] < chunk["wns_before_ps"] < 0
    assert chunk["removed_count"] == result["reverted_count"] == 2
    assert result["timing_after"] == result["timing_before"]
    assert raw.refresh_generation == 2
    assert raw.pydb.node_names == before.node_names
    assert raw.pydb.node_master_names == before.node_master_names

    # Resizing may reinsert pins in a different order.
    def connectivity(table):
        return {
            pin: table.net_names[net]
            for pin, net in zip(table.pin_names, table.pin2net_map, strict=True)
        }

    assert connectivity(raw.pydb) == connectivity(before)
