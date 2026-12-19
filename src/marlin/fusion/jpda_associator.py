"""Stretch goal: Joint Probabilistic Data Association (JPDA).

Not implemented. Left as a clean extension point: unlike
`UncertaintyAwareAssociator`'s hard one-to-one Hungarian assignment, JPDA
would compute, for every detection, a weighted sum over *all* plausible
candidate tracks (weighted by each candidate's posterior association
probability given every other detection's own candidates, not just this
one's), rather than committing to a single best global assignment. This
matters most in the dense, ambiguous scenarios
`marlin.fusion.simulate.PRESETS["dense_hard"]` is built to stress.
"""

from __future__ import annotations

from marlin.data.observations import AisObservation, SarObservation
from marlin.fusion.associator_base import Associator
from marlin.fusion.schemas import AssociationOutput


class JPDAAssociator(Associator):
    """TODO (stretch goal): implement proper JPDA association probabilities
    (e.g. following Fortmann/Bar-Shalom/Scheffe's original formulation),
    using `UncertaintyAwareAssociator`'s cost model as the underlying
    per-pair likelihood."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "JPDAAssociator is a stretch goal, not yet implemented. "
            "Use UncertaintyAwareAssociator for now."
        )

    def associate(
        self, sar_obs: list[SarObservation], ais_obs: list[AisObservation]
    ) -> AssociationOutput:
        raise NotImplementedError
