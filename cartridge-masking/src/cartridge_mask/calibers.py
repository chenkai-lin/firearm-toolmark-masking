"""Caliber registry: the only place with caliber-specific dimensions.

All other modules work in the canonical frame (primer radius = 400 px) or take
their physical priors from here, so supporting another caliber means adding one
``Caliber`` entry (with sources) and nothing else.

Sources: SAAMI Z299.3 (2015), Primers and Primer Pockets
(Small Pistol 0.1745 in = 4.432 mm; Large Pistol 0.2100 in = 5.334 mm).
Case diameters: 9mm uses the base diameter 9.93 mm (0.391 in), kept unchanged because
the approved 9mm results depend on it (DEVLOG #18); the other calibers use the SAAMI
head diameter from the SAAMI pistol cartridge catalog (theballisticassistant.com,
revised 2025-07-20): 40 S&W .424 in, 45 Auto .480 in, 380 Auto .374 in, 38 Special
.440 in (rimmed: the visible outer edge is the rim). For 9mm, head .394 vs base .391 in
differ by < 1%, well inside the gap search window (DEVLOG #41).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PRIMER_DIAMETER_MM = {"small_pistol": 4.432, "large_pistol": 5.334}

# The gap/rim ratio seen in head-on photos is larger than the SAAMI cup/base ratio:
# the visible rim edge (strongest brightness drop) lies slightly inside the true base
# diameter (chamfer), and the dark gap lies slightly outside the cup. The soft prior
# for 9mm is 0.46 (factor 0.46 / 0.4463 = 1.031), the value verified visually on all
# 23 AFTE photos. Moving it to the measured mean 0.476 flipped four nickel cases with a
# double dark ring to the outer ring, so the verified value is kept (DEVLOG #18).
VISIBLE_RATIO_FACTOR = 0.46 / (4.432 / 9.93)


@dataclass(frozen=True)
class Caliber:
    key: str
    name: str
    primer_type: str               # key of PRIMER_DIAMETER_MM
    case_base_diameter_mm: float   # visible outer case diameter (base / head / rim, see module doc)
    alt_primer_type: str | None = None   # e.g. .45 Auto is loaded with large or small pistol primers

    @property
    def primer_diameter_mm(self) -> float:
        return PRIMER_DIAMETER_MM[self.primer_type]

    @property
    def primer_radius_um(self) -> float:
        return self.primer_diameter_mm * 500.0

    @property
    def primer_to_case_ratio(self) -> float:
        """SAAMI cup-only ratio (primer diameter / case base diameter)."""
        return self.primer_diameter_mm / self.case_base_diameter_mm

    @property
    def expected_gap_to_rim_ratio(self) -> float:
        """Prior for the gap / visible-rim radius ratio in head-on photos."""
        return self.primer_to_case_ratio * VISIBLE_RATIO_FACTOR

    @property
    def expected_gap_to_rim_ratios(self) -> tuple[float, ...]:
        """Priors for every primer size this caliber is loaded with (main primer first)."""
        out = [self.expected_gap_to_rim_ratio]
        if self.alt_primer_type:
            out.append(PRIMER_DIAMETER_MM[self.alt_primer_type] / self.case_base_diameter_mm * VISIBLE_RATIO_FACTOR)
        return tuple(out)


CALIBERS: dict[str, Caliber] = {
    "9mm": Caliber("9mm", "9mm Luger (9x19mm Parabellum)", "small_pistol", 9.93),
    "40sw": Caliber("40sw", ".40 S&W", "small_pistol", round(.424 * 25.4, 3)),
    "45acp": Caliber("45acp", ".45 ACP (45 Auto)", "large_pistol", round(.480 * 25.4, 3), "small_pistol"),
    "380acp": Caliber("380acp", ".380 ACP (380 Auto)", "small_pistol", round(.374 * 25.4, 3)),
    "38special": Caliber("38special", ".38 Special", "small_pistol", round(.440 * 25.4, 3)),
}

_ALIASES = {"9mm": "9mm", "9mmluger": "9mm", "9x19": "9mm", "9x19mm": "9mm", "9mmparabellum": "9mm",
            "40sw": "40sw", "40s&w": "40sw", "40smithwesson": "40sw", "40": "40sw",
            "45acp": "45acp", "45auto": "45acp", "45": "45acp",
            "380acp": "380acp", "380auto": "380acp", "380": "380acp",
            "38special": "38special", "38spl": "38special", "38": "38special"}


def get_caliber(name: str) -> Caliber:
    """Look up a caliber by key or common spelling ('9mm', '9 mm Luger', '9x19mm', ...)."""
    key = _ALIASES.get(re.sub(r"[^a-z0-9]", "", str(name).lower()), str(name))
    if key not in CALIBERS:
        raise KeyError(f"unknown caliber {name!r}; known: {sorted(CALIBERS)}. Add it to calibers.CALIBERS.")
    return CALIBERS[key]
