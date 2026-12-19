"""`Associator`: the common interface for module C's three association
methods (`fixed_radius_associator.py`, `spatiotemporal_associator.py`,
`uncertainty_aware_associator.py`). Each call to `associate()` is assumed to
be for one scene's worth of SAR detections and AIS candidates - the same
single-scene assumption `engine.py::associate_detections` already makes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from marlin.data.observations import AisObservation, LocalProjector, SarObservation
from marlin.fusion.schemas import AssociationOutput


class Associator(ABC):
    @abstractmethod
    def associate(
        self, sar_obs: list[SarObservation], ais_obs: list[AisObservation]
    ) -> AssociationOutput: ...


def project_observations(
    sar_obs: list[SarObservation], ais_obs: list[AisObservation]
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], LocalProjector]:
    """Projects every SAR and AIS observation into one local metric (AEQD)
    plane centred on the centroid of all of them, so every associator
    measures distance in metres consistently. Returns
    `(sar_xy, ais_xy, projector)`, same order as the inputs."""
    all_points = [(o.lon, o.lat) for o in sar_obs] + [(o.lon, o.lat) for o in ais_obs]
    if not all_points:
        return [], [], LocalProjector(0.0, 0.0)

    center_lon = sum(p[0] for p in all_points) / len(all_points)
    center_lat = sum(p[1] for p in all_points) / len(all_points)
    projector = LocalProjector(center_lon, center_lat)

    sar_xy = [o.to_local_xy(projector) for o in sar_obs]
    ais_xy = [o.to_local_xy(projector) for o in ais_obs]
    return sar_xy, ais_xy, projector
