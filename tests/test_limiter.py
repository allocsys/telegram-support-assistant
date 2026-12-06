import threading
import time
import unittest

from src.limiter import LLMBusy, LLMLimiter


class TestLLMLimiter(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            LLMLimiter(max_concurrent=0)
        with self.assertRaises(ValueError):
            LLMLimiter(queue_limit=-1)
        with self.assertRaises(ValueError):
            LLMLimiter(queue_wait_s=-1)

    def test_caps_concurrency(self):
        lim = LLMLimiter(max_concurrent=2, queue_limit=10, queue_wait_s=5)
        running = 0
        peak = 0
        lock = threading.Lock()

        def work(prompt):
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            time.sleep(0.05)
            with lock:
                running -= 1
            return prompt.upper()

        chat = lim.wrap(work)
        results = []
        threads = [threading.Thread(target=lambda i=i: results.append(chat(f"q{i}"))) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 8)
        self.assertLessEqual(peak, 2)
        self.assertEqual(lim.active, 0)
        self.assertEqual(lim.waiting, 0)

    def test_queue_full_raises_busy(self):
        lim = LLMLimiter(max_concurrent=1, queue_limit=0, queue_wait_s=5)
        lim.acquire()
        self.assertTrue(lim.is_saturated())
        with self.assertRaises(LLMBusy):
            lim.acquire()
        lim.release()
        self.assertFalse(lim.is_saturated())

    def test_wait_times_out(self):
        lim = LLMLimiter(max_concurrent=1, queue_limit=5, queue_wait_s=0.05)
        lim.acquire()
        started = time.monotonic()
        with self.assertRaises(LLMBusy):
            lim.acquire()
        self.assertGreaterEqual(time.monotonic() - started, 0.04)
        self.assertEqual(lim.waiting, 0)  # the timed-out caller left the queue
        lim.release()

    def test_waiter_gets_slot_when_released(self):
        lim = LLMLimiter(max_concurrent=1, queue_limit=5, queue_wait_s=5)
        lim.acquire()
        got = []
        t = threading.Thread(target=lambda: (lim.acquire(), got.append(True)))
        t.start()
        time.sleep(0.05)
        self.assertEqual(lim.waiting, 1)
        lim.release()
        t.join(timeout=2)
        self.assertEqual(got, [True])
        lim.release()

    def test_slot_released_when_chat_raises(self):
        lim = LLMLimiter(max_concurrent=1)

        def boom(prompt):
            raise RuntimeError("llm down")

        with self.assertRaises(RuntimeError):
            lim.wrap(boom)("q")
        self.assertEqual(lim.active, 0)


if __name__ == "__main__":
    unittest.main()
