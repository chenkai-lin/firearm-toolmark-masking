"""Firearm action types that change which layers can exist (DEVLOG #47).

A revolver fires from a cylinder that does not move back under recoil, so there is no
firing-pin drag (layer 5) and no aperture shear (layer 2). Only the firing-pin impression
and the breech-face impression are drawn. User review of the .38 Special Kong photos
(S&W Model 10-10): "only purple and red".

The list holds the revolver models in the test data. A model name is matched
case-insensitively after removing spaces, dots and hyphens.
"""

from __future__ import annotations

import re

REVOLVER_MODELS = (
    "smith & wesson 10-10",   # NIST Kong, .38 Special (S&W Model 10-10)
    "s&w model 10",
    "s&w 547",                # AFTE 9mm
    "ruger speed-six",        # AFTE 9mm
    "ruger security-six",
    "ruger gp100",
    "ruger lcr",
    "colt python",
    "taurus 85",
)


def _key(name: str) -> str:
    return re.sub(r"[\s.\-]", "", str(name).lower())


_REVOLVERS = {_key(m) for m in REVOLVER_MODELS}


def is_revolver(firearm: str | None) -> bool:
    """True if the firearm model is a known revolver."""
    return bool(firearm) and _key(firearm) in _REVOLVERS
