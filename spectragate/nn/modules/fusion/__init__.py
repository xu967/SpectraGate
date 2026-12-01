"""Fusion modules for the SpectraGate band-aware progressive fusion framework.

Exposes the three fusion modules of the SpectraGate cascade:
LMSG, CPSE and CCSF.
"""

from .cascade import LMSG, CPSE, CCSF

__all__ = (
    'LMSG',  # within-modality multi-band spectral gating
    'CPSE',  # cross-modal conjugate cross-power spectrum enhancement
    'CCSF',  # cross-modal conjugate-spectrum fusion to a single stream
)
