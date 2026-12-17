"""Exercise GPUGR's real workspace lifecycle without the native Xplace router."""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dreamplace.ops.gpugr.xplace_backend import XplaceGPUGR
from dreamplace.ops.placeio_common import physical_mutation
from dreamplace.ops.routability import route_evaluation


@pytest.fixture
def router(tmp_path, monkeypatch):
    lef = tmp_path / "tiny.lef"
    lef.touch()
    params = SimpleNamespace(
        result_dir=str(tmp_path),
        lef_input=[str(lef)],
        design_name=lambda: "tiny",
        gpugr_backend="cpu_pr",
        gpugr_first_inflation_exit=True,
        num_threads=1,
    )
    backend = XplaceGPUGR(params, SimpleNamespace())
    monkeypatch.setattr(
        physical_mutation, "write_native_def", lambda db, path: path.write_text("export")
    )
    parser = Mock()
    gpdb = Mock()
    gpdb.dieInfo.return_value = (0, 100, 0, 100)
    gpdb.node_names.return_value = ["U1"]
    gpdb.node_type_indices.return_value = [(0, 1, "Mov")]
    gpdb.node_lpos_tensor.return_value = torch.zeros(1, 2)
    gpdb.row_y_orient_pairs.return_value = []
    parser.return_value.read.return_value = (object(), gpdb)
    gpugr = Mock()
    routeforce = gpugr.create_routeforce.return_value
    routeforce.run_stats.return_value = {}
    routeforce.num_ovfl_nets.return_value = 0
    monkeypatch.setitem(sys.modules, "cpp_to_py", SimpleNamespace(gpugr=gpugr))
    monkeypatch.setattr(backend, "_ensure_xplace_python_path", Mock())
    monkeypatch.setattr(backend, "_resolve_flute_lut_paths", lambda: ("powv", "post"))
    modules = (parser, gpugr, Mock(), Mock(return_value=(0, 0)), Mock(return_value=0))
    monkeypatch.setattr(backend, "_import_xplace_modules", Mock(return_value=modules))
    maps = defaultdict(lambda: torch.zeros(1, 1))
    monkeypatch.setattr(backend, "_compute_maps", Mock(return_value=maps))
    monkeypatch.setattr(backend, "_save_pngs", Mock(return_value={}))
    return backend, routeforce


@pytest.mark.parametrize(
    "setting, keep", [(None, False), ("0", False), ("1", True), ("TRUE", True), (" Yes ", True)]
)
def test_first_inflation_temp_def(router, tmp_path, monkeypatch, setting, keep):
    backend, _ = router
    if setting is None:
        monkeypatch.delenv("ECC_DREAMPLACE_KEEP_TEMP_DEF", raising=False)
    else:
        monkeypatch.setenv("ECC_DREAMPLACE_KEEP_TEMP_DEF", setting)
    monkeypatch.setattr(route_evaluation, "get_cached_gpugr_operator", Mock(return_value=backend))
    monkeypatch.setattr(route_evaluation, "write_back_movable_lpos", Mock())
    monkeypatch.setattr(route_evaluation, "sync_route_grid_to_autodmp", Mock(return_value=(2, 2)))

    with pytest.raises(SystemExit) as exit_info:
        route_evaluation.run_gpugr_before_first_area_adjust_and_exit(
            backend.params, backend.placedb, None, num_area_adjust=0
        )
    assert exit_info.value.code == 0
    output = tmp_path / "gpugr_first_inflation"
    metrics = json.loads((output / "tiny_gpugr_metrics.json").read_text())
    exported = Path(metrics["def_path"])
    assert exported.parent.parent == output
    assert exported.parent.exists() is keep
    if keep:
        assert exported.read_text() == "export"


def test_parser_cache_reuses_db_after_export_is_deleted(router):
    backend, _ = router
    backend.params.place_io_engine = "ecc"
    options = dict(
        backend="cpu_pr",
        rrr_iters=0,
        parser_cache_enable=True,
        parser_cache_node_names=["U1"],
        parser_cache_node_lpos=torch.zeros(1, 2),
    )
    first = backend.run_gpugr(**options)["metrics"]
    assert not Path(first["def_path"]).exists()
    second = backend.run_gpugr(**options)["metrics"]
    assert second["parser_cache_active"]
    assert second["def_path"] == first["def_path"]
    assert not second["export_current_db"]


def test_success_removes_decompressed_copy_only(router, tmp_path):
    backend, _ = router
    source = tmp_path / "tiny.def.gz"
    source.write_bytes(gzip.compress(b"original"))
    result = backend.run_gpugr(input_def=str(source), backend="cpu_pr", rrr_iters=0)
    assert not Path(result["metrics"]["def_path"]).parent.exists()
    assert gzip.decompress(source.read_bytes()) == b"original"


def test_routing_exception_preserves_workspace(router, tmp_path):
    backend, routeforce = router
    routeforce.run_ggr.side_effect = RuntimeError("routing failure")
    with pytest.raises(RuntimeError, match="routing failure"):
        backend.run_gpugr(backend="cpu_pr", rrr_iters=0, keep_temp_def=False)
    (workspace,) = (tmp_path / "gpugr_operator").glob("gpugr_*")
    assert (workspace / "tiny_gpugr.def").read_text() == "export"
    assert (workspace / "gpugr_native.log").is_file()
