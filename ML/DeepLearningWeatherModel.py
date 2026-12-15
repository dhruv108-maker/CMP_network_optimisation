"""Disabled legacy MLP trainer.

The previous MLP learned a hand-authored synthetic delay equation rather than
independently observed transport delays. Its metrics therefore measured
reproduction of that equation, not predictive validity.
"""
raise RuntimeError(
    "MLP training is disabled until independent observed transport-delay "
    "labels are available and joined to edge-level weather observations."
)
