from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps


def validate_refresh_mode(refresh_mode, *, topology_changed=False):
    """EccDB supports incremental_sizing for size changes and full_rebuild for either."""
    if refresh_mode not in ("incremental_sizing", "full_rebuild"):
        raise ValueError(f"unsupported EccDB timing refresh mode {refresh_mode!r}")
    if topology_changed and refresh_mode != "full_rebuild":
        raise ValueError("EccDB topology changes require full_rebuild")


def refresh(backend, refresh_mode, rebuild_mode):
    if not backend.timing_enabled:
        raise RuntimeError("EccDB refresh requires a timing-enabled backend")
    validate_refresh_mode(refresh_mode)
    try:
        table = backend.read_tables(refresh_mode)
        summary = {
            "status": "ok",
            "requested_refresh_mode": refresh_mode,
            "effective_refresh_mode": table.timing_refresh_mode,
            "requested_rebuild_mode": rebuild_mode,
            "timing_schema_version": int(table.timing_schema_version),
        }
    except Exception:
        backend.timing_enabled = False
        backend.pydb = None
        backend.sparse_timing_view = None
        backend._setup_reference = None
        backend.backend_caps = ecc_backend_caps(backend="eccdb")
        raise
    backend.refresh_generation += 1
    summary["refresh_generation"] = backend.refresh_generation
    return table, summary
