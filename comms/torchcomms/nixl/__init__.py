# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Experimental NIXL adapter for TorchComms Window semantics.

This package is intentionally out-of-tree from the compiled backend registry.
It models the API pressure points before committing to a C++ TorchCommBackend:
explicit metadata import/export, READ support, peer subsets, and request-local
failure handling.
"""

from .prototype import (
    NixlTorchComm,
    NixlWindow,
    NixlWork,
    PreparedView,
    RegisteredTensor,
    RemoteAgent,
)

__all__ = [
    "NixlTorchComm",
    "NixlWindow",
    "NixlWork",
    "PreparedView",
    "RegisteredTensor",
    "RemoteAgent",
]

