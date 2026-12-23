"""Bind timing tensors to the validated native database generation they use."""

from dataclasses import dataclass

from .place_io import EccdbPlaceIOBackend


@dataclass(frozen=True)
class TimingGenerationLease:
    backend: EccdbPlaceIOBackend
    pydb_id: int
    generation: int

    def is_current(self):
        return (
            self.backend.timing_enabled
            and id(self.backend.pydb) == self.pydb_id
            and self.backend.refresh_generation == self.generation
        )

    def require_current(self):
        if not self.is_current():
            raise RuntimeError(
                "ECC timing tensors belong to an invalid or replaced native generation; "
                "rebuild the placement timing operators after refresh"
            )


def timing_generation_lease(placedb):
    backend = getattr(placedb, "rawdb", None)
    if not isinstance(backend, EccdbPlaceIOBackend):
        return None
    # Keep identity without retaining an entire superseded geometry snapshot.
    # The generation check also rejects identity reuse after its release.
    lease = TimingGenerationLease(backend, id(placedb.pydb), backend.refresh_generation)
    lease.require_current()
    return lease
