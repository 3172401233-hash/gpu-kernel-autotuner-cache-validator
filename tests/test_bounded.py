import unittest

from gpu_autotune_validator.bounded import BoundedMap, BoundedQueue, RingLog
from gpu_autotune_validator.errors import CapacityExceeded


class BoundedMapTest(unittest.TestCase):
    def test_item_limit_is_hard(self):
        mapping = BoundedMap("test", max_items=2)
        mapping.put("a", {"value": 1}, byte_size=10)
        mapping.put("b", {"value": 2}, byte_size=10)
        with self.assertRaises(CapacityExceeded):
            mapping.put("c", {"value": 3}, byte_size=10)
        self.assertEqual(set(mapping), {"a", "b"})

    def test_byte_limit_is_hard_and_accounting_released(self):
        mapping = BoundedMap("test", max_items=10, max_bytes=20)
        mapping.put("a", b"x" * 10, byte_size=10)
        with self.assertRaises(CapacityExceeded):
            mapping.put("b", b"y" * 11, byte_size=11)
        mapping.pop("a")
        mapping.put("b", b"y" * 11, byte_size=11)
        self.assertEqual(mapping.total_bytes, 11)

    def test_overwrite_keeps_accounting_consistent(self):
        mapping = BoundedMap("test", max_items=2, max_bytes=100)
        mapping.put("a", "x" * 10, byte_size=10)
        mapping.put("a", "y" * 20, byte_size=20)
        self.assertEqual(len(mapping), 1)
        self.assertEqual(mapping.total_bytes, 20)


class BoundedQueueTest(unittest.TestCase):
    def test_fifo_and_key_pop(self):
        queue = BoundedQueue("q", max_items=3)
        queue.put("a", {"request_id": "a"}, byte_size=1)
        queue.put("b", {"request_id": "b"}, byte_size=1)
        self.assertEqual(queue.get()["request_id"], "a")
        queue.put("c", {"request_id": "c"}, byte_size=1)
        self.assertEqual(queue.pop("c")["request_id"], "c")
        self.assertEqual([item["request_id"] for item in queue.items()], ["b"])
        self.assertEqual(queue.total_bytes, 1)

    def test_queue_capacity(self):
        queue = BoundedQueue("q", max_items=1, max_bytes=100)
        queue.put("a", {"request_id": "a"}, byte_size=10)
        with self.assertRaises(CapacityExceeded):
            queue.put("b", {"request_id": "b"}, byte_size=10)


class RingLogTest(unittest.TestCase):
    def test_ring_is_bounded(self):
        log = RingLog(max_events=3)
        for index in range(5):
            log.append({"index": index})
        events = log.events()
        self.assertEqual([event["index"] for event in events], [2, 3, 4])
        self.assertEqual(log.dropped, 2)


if __name__ == "__main__":
    unittest.main()
