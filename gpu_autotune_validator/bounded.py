from __future__ import annotations

import sys
from collections import deque
from typing import Any, Generic, Iterator, MutableMapping, TypeVar

from .errors import CapacityExceeded

T = TypeVar("T")


def object_bytes(value: Any) -> int:
    """Best-effort accounting that includes common payload containers."""

    total = sys.getsizeof(value)
    if isinstance(value, (bytes, bytearray, str)):
        return total
    if isinstance(value, (list, tuple, set, frozenset)):
        total += sum(object_bytes(item) for item in value[:256])
    elif isinstance(value, dict):
        for key, item in list(value.items())[:256]:
            total += object_bytes(key) + object_bytes(item)
    return total


class BoundedMap(MutableMapping[str, T], Generic[T]):
    """Dictionary with hard item and byte budgets."""

    def __init__(
        self,
        name: str,
        max_items: int,
        max_bytes: int | None = None,
    ) -> None:
        if max_items < 1:
            raise ValueError("max_items must be positive")
        self.name = name
        self.max_items = max_items
        self.max_bytes = max_bytes
        self._data: dict[str, T] = {}
        self._sizes: dict[str, int] = {}
        self._bytes = 0

    @property
    def total_bytes(self) -> int:
        return self._bytes

    def _charge(self, value: T, byte_size: int | None) -> int:
        return object_bytes(value) if byte_size is None else byte_size

    def put(self, key: str, value: T, *, byte_size: int | None = None) -> T:
        size = self._charge(value, byte_size)
        existing = key in self._data
        old_size = self._sizes.get(key, self._charge(self._data[key], None)) if existing else 0
        if key in self._data:
            pass
        elif len(self._data) >= self.max_items:
            raise CapacityExceeded(
                f"{self.name} reached item limit {self.max_items}"
            )
        projected_bytes = self._bytes - old_size + size
        if self.max_bytes is not None and projected_bytes > self.max_bytes:
            raise CapacityExceeded(
                f"{self.name} reached byte limit {self.max_bytes} "
                f"(requested {size}, used {self._bytes})"
            )
        self._data[key] = value
        self._sizes[key] = size
        self._bytes = projected_bytes
        return value

    def __getitem__(self, key: str) -> T:
        return self._data[key]

    def __setitem__(self, key: str, value: T) -> None:
        self.put(key, value)

    def __delitem__(self, key: str) -> None:
        value = self._data.pop(key)
        self._bytes -= self._sizes.pop(key, self._charge(value, None))

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def pop(self, key: str, default: T | None = None) -> T | None:
        if key not in self._data:
            return default
        value = self._data.pop(key)
        self._bytes -= self._sizes.pop(key, self._charge(value, None))
        return value

    def snapshot(self) -> dict[str, T]:
        return dict(self._data)


class BoundedQueue(Generic[T]):
    """FIFO queue with a key index and hard count/byte limits."""

    def __init__(self, name: str, max_items: int, max_bytes: int | None = None) -> None:
        self.name = name
        self.max_items = max_items
        self.max_bytes = max_bytes
        self._items: deque[T] = deque()
        self._index: dict[str, T] = {}
        self._sizes: dict[str, int] = {}
        self._bytes = 0

    @property
    def total_bytes(self) -> int:
        return self._bytes

    def put(self, key: str, item: T, *, byte_size: int | None = None) -> None:
        if key in self._index:
            raise CapacityExceeded(f"{self.name} already contains {key}")
        size = object_bytes(item) if byte_size is None else byte_size
        if len(self._items) >= self.max_items:
            raise CapacityExceeded(
                f"{self.name} reached item limit {self.max_items}"
            )
        if self.max_bytes is not None and self._bytes + size > self.max_bytes:
            raise CapacityExceeded(
                f"{self.name} reached byte limit {self.max_bytes} "
                f"(requested {size}, used {self._bytes})"
            )
        self._items.append(item)
        self._index[key] = item
        self._sizes[key] = size
        self._bytes += size

    def _key_for_item(self, item: T) -> str | None:
        request_id = getattr(item, "request_id", None)
        if request_id is not None and request_id in self._index:
            return str(request_id)
        for key, candidate in self._index.items():
            if candidate is item:
                return key
        return None

    def get(self) -> T:
        if not self._items:
            raise IndexError(f"{self.name} is empty")
        item = self._items.popleft()
        key = self._key_for_item(item)
        if key is not None:
            self._index.pop(key, None)
            self._bytes -= self._sizes.pop(key, object_bytes(item))
        return item

    def pop(self, key: str) -> T:
        item = self._index.pop(key)
        self._items.remove(item)
        self._bytes -= self._sizes.pop(key, object_bytes(item))
        return item

    def peek(self) -> T | None:
        return self._items[0] if self._items else None

    def __contains__(self, key: object) -> bool:
        return key in self._index

    def __len__(self) -> int:
        return len(self._items)

    def keys(self) -> list[str]:
        return list(self._index)

    def items(self) -> list[T]:
        return list(self._items)


class RingLog:
    """Fixed-size audit ring; old events are dropped without unbounded growth."""

    def __init__(self, max_events: int = 1024) -> None:
        if max_events < 1:
            raise ValueError("max_events must be positive")
        self.max_events = max_events
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self.dropped = 0

    def append(self, event: dict[str, Any]) -> dict[str, Any]:
        if len(self._events) == self.max_events:
            self.dropped += 1
        self._events.append(event)
        return event

    def events(self) -> list[dict[str, Any]]:
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)
