from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .errors import AutotuneError, MemoryPressureError


class BufferInUse(AutotuneError):
    code = "buffer_in_use"


class GraphBindingError(AutotuneError):
    code = "graph_binding_error"


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        return value
    return ((value + alignment - 1) // alignment) * alignment


@dataclass
class Buffer:
    buffer_id: str
    size: int
    address: int
    contract_version: int
    generation_id: str | None
    created_tick: int
    state: str = "allocated"
    pins: set[str] = field(default_factory=set)
    storage: bytearray | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class GraphBinding:
    slot: str
    buffer_id: str
    address: int
    size: int
    contract_version: int


class BufferPool:
    """Simulated GPU memory pool with pin-based lifetime and hard budget."""

    def __init__(
        self,
        budget_bytes: int = 256 * 1024 * 1024,
        contract_version: int = 1,
        alignment: int = 256,
        clock=None,
    ) -> None:
        if budget_bytes <= 0:
            raise ValueError("budget_bytes must be positive")
        self.budget_bytes = budget_bytes
        self.contract_version = contract_version
        self.alignment = alignment
        self.clock = clock or (lambda: 0)
        self._buffers: dict[str, Buffer] = {}
        self._next_address = 0x7F00_0000
        self._sequence = 0
        self.allocations = 0
        self.reclaims = 0
        self.compactions = 0
        self.moved_live_buffers = 0

    @property
    def resident_bytes(self) -> int:
        return sum(buffer.size for buffer in self._buffers.values())

    @property
    def allocated_bytes(self) -> int:
        return sum(
            buffer.size
            for buffer in self._buffers.values()
            if buffer.state == "allocated"
        )

    def new_buffer_id(self) -> str:
        self._sequence += 1
        return f"buf-{self._sequence:05d}"

    def get(self, buffer_id: str) -> Buffer:
        try:
            return self._buffers[buffer_id]
        except KeyError as exc:
            raise KeyError(f"unknown buffer {buffer_id}") from exc

    def alloc(
        self,
        size: int,
        owner: str,
        *,
        generation_id: str | None = None,
        contract_version: int | None = None,
        buffer_id: str | None = None,
        allocate_storage: bool = True,
    ) -> Buffer:
        if size < 0:
            raise ValueError("buffer size must be non-negative")
        effective_contract = self.contract_version if contract_version is None else contract_version
        aligned_size = align_up(max(size, 1), self.alignment)
        if self.resident_bytes + aligned_size > self.budget_bytes:
            raise MemoryPressureError(
                f"GPU memory budget {self.budget_bytes} exceeded: "
                f"resident={self.resident_bytes}, request={aligned_size}"
            )
        buffer_id = buffer_id or self.new_buffer_id()
        if buffer_id in self._buffers:
            raise ValueError(f"duplicate buffer id {buffer_id}")
        address = self._next_address
        self._next_address += aligned_size
        storage = bytearray(aligned_size) if allocate_storage else None
        buffer = Buffer(
            buffer_id=buffer_id,
            size=aligned_size,
            address=address,
            contract_version=effective_contract,
            generation_id=generation_id,
            created_tick=int(self.clock()),
            pins={owner},
            storage=storage,
        )
        self._buffers[buffer_id] = buffer
        self.allocations += 1
        return buffer

    def pin(self, buffer_id: str, owner: str) -> Buffer:
        buffer = self.get(buffer_id)
        if buffer.state == "reclaimed":
            raise BufferInUse(f"buffer {buffer_id} was reclaimed")
        buffer.pins.add(owner)
        return buffer

    def unpin(self, buffer_id: str, owner: str) -> None:
        buffer = self.get(buffer_id)
        buffer.pins.discard(owner)
        if not buffer.pins and buffer.state == "allocated":
            buffer.state = "free"

    def release(self, buffer_id: str, owner: str) -> None:
        self.unpin(buffer_id, owner)

    def reclaim(self, buffer_id: str) -> int:
        buffer = self.get(buffer_id)
        if buffer.pins:
            raise BufferInUse(
                f"buffer {buffer_id} still pinned by {sorted(buffer.pins)}"
            )
        size = buffer.size
        buffer.state = "reclaimed"
        buffer.storage = None
        self._buffers.pop(buffer_id, None)
        self.reclaims += 1
        return size

    def release_and_reclaim(self, buffer_id: str, owner: str) -> int:
        self.release(buffer_id, owner)
        return self.reclaim(buffer_id)

    def reclaim_generation(self, generation_id: str) -> tuple[list[str], int, list[str]]:
        reclaimed: list[str] = []
        blocked: list[str] = []
        bytes_freed = 0
        for buffer in list(self._buffers.values()):
            if buffer.generation_id != generation_id:
                continue
            if buffer.pins:
                blocked.append(buffer.buffer_id)
                continue
            bytes_freed += self.reclaim(buffer.buffer_id)
            reclaimed.append(buffer.buffer_id)
        return reclaimed, bytes_freed, blocked

    def compact(self) -> dict[str, object]:
        """Reclaim free blocks and verify live addresses stay stable.

        A real CUDA graph captures raw pointers. Pinned graph buffers are never
        moved or reclaimed by this simulator's compaction path.
        """

        self.compactions += 1
        before = {
            buffer_id: (buffer.address, buffer.state, tuple(sorted(buffer.pins)))
            for buffer_id, buffer in self._buffers.items()
        }
        reclaimed: list[str] = []
        bytes_freed = 0
        for buffer_id in list(self._buffers):
            buffer = self._buffers[buffer_id]
            if buffer.state == "free" and not buffer.pins:
                bytes_freed += self.reclaim(buffer_id)
                reclaimed.append(buffer_id)
        stable = True
        moved: list[str] = []
        for buffer_id, snapshot in before.items():
            if buffer_id not in self._buffers:
                continue
            current = self._buffers[buffer_id]
            if current.address != snapshot[0]:
                stable = False
                moved.append(buffer_id)
        self.moved_live_buffers += len(moved)
        return {
            "compaction": self.compactions,
            "reclaimed_buffers": reclaimed,
            "reclaimed_bytes": bytes_freed,
            "moved_live_buffers": moved,
            "addresses_stable": stable,
            "resident_bytes": self.resident_bytes,
        }

    def live_addresses(self) -> dict[str, int]:
        return {buffer_id: buffer.address for buffer_id, buffer in self._buffers.items()}


class CaptureGraph:
    """Immutable captured topology plus exact buffer bindings."""

    def __init__(
        self,
        graph_id: str,
        *,
        generation_id: str,
        shape_key: str,
        candidate_id: str,
        plan_id: str,
        fence_token: str,
        bindings: dict[str, GraphBinding],
        captured_tick: int,
        status: str = "active",
    ) -> None:
        self.graph_id = graph_id
        self.generation_id = generation_id
        self.shape_key = shape_key
        self.candidate_id = candidate_id
        self.plan_id = plan_id
        self.fence_token = fence_token
        self.bindings = dict(bindings)
        self.captured_tick = captured_tick
        self.status = status

    def address_fingerprint(self) -> tuple[tuple[str, str, int], ...]:
        return tuple(
            (slot, binding.buffer_id, binding.address)
            for slot, binding in sorted(self.bindings.items())
        )

    def verify_bindings(self, pool: BufferPool) -> None:
        for slot, binding in self.bindings.items():
            try:
                buffer = pool.get(binding.buffer_id)
            except KeyError as exc:
                raise GraphBindingError(
                    f"graph {self.graph_id} slot {slot} references recycled buffer "
                    f"{binding.buffer_id}"
                ) from exc
            if buffer.address != binding.address:
                raise GraphBindingError(
                    f"graph {self.graph_id} slot {slot} address changed from "
                    f"{binding.address:#x} to {buffer.address:#x}"
                )
            if buffer.size < binding.size:
                raise GraphBindingError(
                    f"graph {self.graph_id} slot {slot} buffer shrank"
                )
            if buffer.contract_version != binding.contract_version:
                raise GraphBindingError(
                    f"graph {self.graph_id} slot {slot} used memory contract "
                    f"{binding.contract_version} but pool now has "
                    f"{buffer.contract_version}"
                )
            if self.graph_id not in buffer.pins:
                raise GraphBindingError(
                    f"graph {self.graph_id} lost pin on buffer {binding.buffer_id}"
                )

    def close(self, pool: BufferPool) -> None:
        for binding in self.bindings.values():
            pool.release(binding.buffer_id, self.graph_id)
        self.status = "closed"
