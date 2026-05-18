# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Prototype TorchComms/NIXL Window adapter.

The current TorchComms public Window API is close to NIXL for WRITE-like RMA,
but vLLM's NIXL connector needs explicit metadata exchange and consumer-side
READ.  This file keeps those extensions explicit so a short spike can decide
whether they belong in TorchComms proper or in a separate PyTorch transfer API.

This is not registered as a compiled TorchComms backend.  It is a pure-Python
semantic adapter around the NIXL Python bindings, intended for loopback and
two-process experiments before implementing the C++ backend.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

TransferOp = Literal["READ", "WRITE"]


@dataclass(frozen=True)
class RegisteredTensor:
    name: str
    tensor: Any
    memory_type: str
    reg_descs: Any


@dataclass(frozen=True)
class RemoteAgent:
    name: str
    metadata: bytes


@dataclass(frozen=True)
class PreparedView:
    handle: Any
    memory_type: str
    agent_name: str
    count: int


@dataclass
class NixlWork:
    """TorchWork-shaped wrapper for a NIXL transfer handle."""

    agent: Any
    handle: Any | None = None
    status_value: str = "PROC"
    error: Exception | None = None

    def done(self) -> bool:
        if self.error is not None:
            return True
        if self.handle is None:
            self.status_value = "DONE"
            return True
        self.status_value = self.agent.check_xfer_state(self.handle)
        return self.status_value != "PROC"

    def wait(self, timeout: float | None = None, poll_interval: float = 0.001) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.done():
            if deadline is not None and time.monotonic() > deadline:
                return False
            time.sleep(poll_interval)
        if self.error is not None:
            raise self.error
        if self.status_value != "DONE":
            raise RuntimeError(f"NIXL transfer failed with status {self.status_value}")
        return True

    def release(self) -> None:
        if self.handle is not None:
            self.agent.release_xfer_handle(self.handle)
            self.handle = None


@dataclass
class NixlWindow:
    """Window-like NIXL object with explicit metadata and READ extensions."""

    agent: Any
    backends: Sequence[str] = ("UCX",)
    registrations: dict[str, RegisteredTensor] = field(default_factory=dict)
    remotes: dict[str, RemoteAgent] = field(default_factory=dict)
    local_views: dict[str, PreparedView] = field(default_factory=dict)
    remote_views: dict[str, PreparedView] = field(default_factory=dict)

    def tensor_register(
        self,
        tensor: Any,
        *,
        name: str | None = None,
        memory_type: str | None = None,
    ) -> RegisteredTensor:
        """Register a tensor without assuming global collective semantics."""

        name = name or f"tensor-{len(self.registrations)}"
        reg_descs = self.agent.register_memory(
            tensor, mem_type=memory_type, backends=list(self.backends)
        )
        registration = RegisteredTensor(
            name=name,
            tensor=tensor,
            memory_type=memory_type or _tensor_memory_type(tensor),
            reg_descs=reg_descs,
        )
        self.registrations[name] = registration
        return registration

    def tensor_deregister(self, name: str | None = None) -> None:
        names = list(self.registrations) if name is None else [name]
        for key in names:
            registration = self.registrations.pop(key)
            self.agent.deregister_memory(
                registration.reg_descs, backends=list(self.backends)
            )

    def export_metadata(
        self,
        registration: RegisteredTensor | str | None = None,
        *,
        include_connection_info: bool = True,
    ) -> bytes:
        """Return opaque NIXL metadata for an application side channel."""

        if registration is None:
            return self.agent.get_agent_metadata()
        if isinstance(registration, str):
            registration = self.registrations[registration]
        return self.agent.get_partial_agent_metadata(
            registration.reg_descs,
            inc_conn_info=include_connection_info,
            backends=list(self.backends),
        )

    def load_remote_metadata(self, metadata: bytes) -> RemoteAgent:
        name = self.agent.add_remote_agent(metadata)
        remote = RemoteAgent(name=name, metadata=metadata)
        self.remotes[name] = remote
        return remote

    def invalidate_remote(self, remote: RemoteAgent | str) -> None:
        name = remote.name if isinstance(remote, RemoteAgent) else remote
        self.agent.remove_remote_agent(name)
        self.remotes.pop(name, None)

    def prepare_local_view(
        self, registration: RegisteredTensor | str, *, view_name: str | None = None
    ) -> PreparedView:
        if isinstance(registration, str):
            registration = self.registrations[registration]
        view = PreparedView(
            handle=self.agent.prep_xfer_dlist(
                "NIXL_INIT_AGENT",
                registration.tensor,
                mem_type=registration.memory_type,
                backends=list(self.backends),
            ),
            memory_type=registration.memory_type,
            agent_name="NIXL_INIT_AGENT",
            count=1,
        )
        self.local_views[view_name or registration.name] = view
        return view

    def prepare_remote_view(
        self,
        remote: RemoteAgent | str,
        descriptors: Any,
        *,
        memory_type: str,
        view_name: str | None = None,
        count: int | None = None,
    ) -> PreparedView:
        remote_name = remote.name if isinstance(remote, RemoteAgent) else remote
        view = PreparedView(
            handle=self.agent.prep_xfer_dlist(
                remote_name,
                descriptors,
                mem_type=memory_type,
                backends=list(self.backends),
            ),
            memory_type=memory_type,
            agent_name=remote_name,
            count=_descriptor_count(descriptors) if count is None else count,
        )
        self.remote_views[view_name or remote_name] = view
        return view

    def put(
        self,
        local: PreparedView,
        local_indices: Sequence[int] | np.ndarray,
        remote: PreparedView,
        remote_indices: Sequence[int] | np.ndarray,
        *,
        notification: bytes = b"",
        async_op: bool = True,
    ) -> NixlWork:
        return self._xfer(
            "WRITE",
            local,
            local_indices,
            remote,
            remote_indices,
            notification=notification,
            async_op=async_op,
        )

    def read(
        self,
        local: PreparedView,
        local_indices: Sequence[int] | np.ndarray,
        remote: PreparedView,
        remote_indices: Sequence[int] | np.ndarray,
        *,
        notification: bytes = b"",
        async_op: bool = True,
    ) -> NixlWork:
        return self._xfer(
            "READ",
            local,
            local_indices,
            remote,
            remote_indices,
            notification=notification,
            async_op=async_op,
        )

    def signal(self, remote: RemoteAgent | str, message: bytes) -> NixlWork:
        remote_name = remote.name if isinstance(remote, RemoteAgent) else remote
        self.agent.send_notif(remote_name, notif_msg=message)
        return NixlWork(self.agent, handle=None, status_value="DONE")

    def get_notifications(self) -> dict[str, list[bytes]]:
        return self.agent.get_new_notifs(backends=list(self.backends))

    def _xfer(
        self,
        op: TransferOp,
        local: PreparedView,
        local_indices: Sequence[int] | np.ndarray,
        remote: PreparedView,
        remote_indices: Sequence[int] | np.ndarray,
        *,
        notification: bytes,
        async_op: bool,
    ) -> NixlWork:
        handle = self.agent.make_prepped_xfer(
            op,
            local.handle,
            np.asarray(local_indices, dtype=np.int32),
            remote.handle,
            np.asarray(remote_indices, dtype=np.int32),
            notif_msg=notification,
            backends=list(self.backends),
        )
        status = self.agent.transfer(handle)
        work = NixlWork(self.agent, handle=handle, status_value=status)
        if not async_op:
            work.wait()
        return work

    def close(self) -> None:
        for view in list(self.local_views.values()) + list(self.remote_views.values()):
            self.agent.release_dlist_handle(view.handle)
        self.local_views.clear()
        self.remote_views.clear()
        self.tensor_deregister()
        for remote in list(self.remotes):
            self.invalidate_remote(remote)


@dataclass
class NixlTorchComm:
    """Small TorchComm-shaped owner for one or more NIXL windows."""

    name: str | None = None
    backends: Sequence[str] = ("UCX",)
    num_threads: int = 4
    agent: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.agent is not None:
            return
        from nixl import nixl_agent, nixl_agent_config

        config = nixl_agent_config(
            backends=list(self.backends),
            num_threads=self.num_threads,
            capture_telemetry=True,
        )
        self.agent = nixl_agent(self.name or str(uuid.uuid4()), config)

    def new_window(self) -> NixlWindow:
        return NixlWindow(agent=self.agent, backends=self.backends)


def _tensor_memory_type(tensor: Any) -> str:
    device = getattr(tensor, "device", None)
    if device is None:
        return "DRAM"
    device_type = getattr(device, "type", str(device))
    return "VRAM" if device_type in ("cuda", "xpu") else "DRAM"


def _descriptor_count(descs: Any) -> int:
    if hasattr(descs, "shape") and len(descs.shape) > 0:
        return int(descs.shape[0])
    if isinstance(descs, (bytes, bytearray, str)):
        return 1
    try:
        return len(descs)
    except TypeError:
        return 1

