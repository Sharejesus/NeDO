"""Resolve the kernel implementation (Warp or portable PyTorch) for a device."""
from types import SimpleNamespace

from .backend import use_portable


def _warp_namespace():
    from .collision.body import BodyContactQuery
    from .collision.dat import DAT
    from .collision.hash import Detector, SurfaceDetector, query_bipartite
    from .energy.contact import cross_contact
    from .energy.physical import Energy, EnergyTerms
    from .energy.stitch import StitchEnergy
    from .energy.tet import TetEnergy

    return SimpleNamespace(
        NAME="warp", BodyContactQuery=BodyContactQuery, DAT=DAT, Detector=Detector,
        SurfaceDetector=SurfaceDetector, query_bipartite=query_bipartite, cross_contact=cross_contact,
        Energy=Energy, EnergyTerms=EnergyTerms, StitchEnergy=StitchEnergy, TetEnergy=TetEnergy,
    )


_CACHE = {}


def kernels(device):
    """Namespace of kernel classes for tensors on ``device``."""
    portable = use_portable(device)
    if portable not in _CACHE:
        if portable:
            from . import portable as module
            _CACHE[portable] = module
        else:
            _CACHE[portable] = _warp_namespace()
    return _CACHE[portable]
