from dreamplace.ops.placeio_eccdb.timing_generation import TimingGenerationLease


def refresh(backend, refresh_mode, rebuild_mode):
    if refresh_mode not in ("incremental_sizing", "full_rebuild"):
        raise ValueError(f"unsupported EccDB timing refresh mode {refresh_mode!r}")
    try:
        table = backend.read_tables(refresh_mode)
    except Exception:
        backend.timing_enabled = False
        backend.pydb = None
        backend.sparse_timing_view = None
        raise
    backend.refresh_generation += 1
    lease = timing_generation_lease(backend)
    lease.require_current()
    return table, {
        "status": "ok",
        "requested_refresh_mode": refresh_mode,
        "effective_refresh_mode": table.timing_refresh_mode,
        "requested_rebuild_mode": rebuild_mode,
        "refresh_generation": backend.refresh_generation,
        "timing_schema_version": int(table.timing_schema_version),
    }


def timing_generation_lease(backend):
    return TimingGenerationLease(backend, id(backend.pydb), backend.refresh_generation)
