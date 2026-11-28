"""CPU reader contracts without model construction or checkpoint downloads."""
import gc
import tempfile
import threading
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from flexglue.utils import _ordered_decode as helper
from flexglue.utils import preprocess, read_images


class Scheduling(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(
            any(t.name.startswith("flex-ordered-decode") for t in threading.enumerate())
        )

    def test_order_and_two_worker_progress(self):
        barrier = threading.Barrier(2)
        owner = threading.get_ident()

        def load(i):
            self.assertNotEqual(threading.get_ident(), owner)
            if i < 2:
                barrier.wait(timeout=5)
            return i * 7

        with helper.ordered_decode(range(7), load, enabled=True) as rows:
            self.assertEqual(list(rows), [(i, i * 7) for i in range(7)])

    def test_consumed_payload_is_not_retained_until_next_read(self):
        class Payload:
            pass

        for enabled in (False, True):
            with self.subTest(prefetch=enabled):
                released = threading.Event()
                references = []

                def load(row):
                    payload = Payload()
                    references.append(weakref.ref(payload, lambda ref: released.set()))
                    return payload

                with helper.ordered_decode([0], load, enabled=enabled) as rows:
                    row, image = next(rows)
                    self.assertEqual(row, 0)
                    self.assertIsInstance(image, Payload)
                    del image
                    gc.collect()
                    # A completed worker may still be returning from its task.
                    self.assertTrue(released.wait(timeout=2))
                    self.assertIsNone(references[0]())

    def test_partial_consumption(self):
        owner = threading.get_ident()
        consumed = []

        def source():
            for row in range(30):
                self.assertEqual(threading.get_ident(), owner)
                consumed.append(row)
                yield row

        with helper.ordered_decode(source(), lambda x: x, enabled=True) as rows:
            self.assertEqual(next(rows), (0, 0))
        self.assertEqual(consumed, [0, 1, 2])

    def test_ordered_failure(self):
        def load(i):
            if i == 2:
                raise ValueError("two")
            return i

        seen = []
        with self.assertRaisesRegex(ValueError, "two"):
            with helper.ordered_decode(range(9), load, enabled=True) as rows:
                seen.extend(rows)
        self.assertEqual(seen, [(0, 0), (1, 1)])

    def test_empty(self):
        with read_images([], prefetch=True) as rows:
            self.assertEqual(list(rows), [])

    def test_source_errors_follow_successful_prefix(self):
        for failure in (0, 1, 2, 5):
            for enabled in (False, True):
                with self.subTest(failure=failure, enabled=enabled):
                    calls = []

                    class Source:
                        def __iter__(self):
                            return self

                        def __next__(self):
                            i = len(calls)
                            calls.append(i)
                            if i == failure:
                                raise LookupError("source")
                            if i == 7:
                                raise StopIteration
                            return i

                    seen = []
                    with self.assertRaisesRegex(LookupError, "source"):
                        with helper.ordered_decode(
                            Source(), lambda x: x * 7, enabled=enabled
                        ) as rows:
                            seen.extend(rows)
                    self.assertEqual(seen, [(i, i * 7) for i in range(failure)])
                    self.assertEqual(calls, list(range(failure + 1)))

    def test_loader_error_precedes_later_source_error(self):
        def source():
            yield 0
            raise LookupError("source")

        def load(row):
            raise ValueError("loader")

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                with self.assertRaisesRegex(ValueError, "loader"):
                    with helper.ordered_decode(source(), load, enabled=enabled) as rows:
                        list(rows)

    def test_failure_does_not_retain_released_source(self):
        for source_fails in (False, True):
            with self.subTest(source_fails=source_fails):

                class Source:
                    def __init__(self):
                        self.rows = iter(range(4))

                    def __iter__(self):
                        return self

                    def __next__(self):
                        row = next(self.rows)
                        if source_fails and row == 1:
                            raise LookupError("source")
                        return row

                def load(row):
                    if not source_fails and row == 1:
                        raise LookupError("loader")
                    return row

                source_iterator = Source()
                reference = weakref.ref(source_iterator)
                gc_enabled = gc.isenabled()
                gc.disable()
                try:
                    try:
                        with helper.ordered_decode(
                            source_iterator, load, enabled=True
                        ) as rows:
                            self.assertEqual(next(rows), (0, 0))
                            next(rows)
                    except LookupError as error:
                        self.assertEqual(
                            str(error), "source" if source_fails else "loader"
                        )
                    else:
                        self.fail("expected the second row to fail")
                    del source_iterator
                    self.assertIsNone(reference())
                finally:
                    gc.collect()
                    if gc_enabled:
                        gc.enable()

    def test_public_default_serial(self):
        owner = threading.get_ident()

        def read(path, grayscale=False):
            self.assertEqual(threading.get_ident(), owner)
            return path, grayscale

        with patch.object(preprocess, "read_image", read):
            with read_images(["a", "b"], grayscale=True) as rows:
                self.assertEqual(list(rows), [("a", ("a", True)), ("b", ("b", True))])

    def test_public_consumer_exception(self):
        with patch.object(preprocess, "read_image", lambda path, grayscale: path):
            with self.assertRaisesRegex(RuntimeError, "consumer"):
                with read_images(["a", "b", "c"], prefetch=True) as rows:
                    next(rows)
                    raise RuntimeError("consumer")

    def test_exported_reader_matches_serial_for_both_colour_modes(self):
        self.assertIs(read_images, preprocess.read_images)
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / (str(i) + ".png") for i in range(3)]
            for i, path in enumerate(paths):
                pixels = (np.arange(7 * 11 * 3).reshape(7, 11, 3) + i).astype(np.uint8)
                self.assertTrue(cv2.imwrite(str(path), pixels))
            for grayscale in (False, True):
                expected = [preprocess.read_image(p, grayscale) for p in paths]
                for prefetch in (False, True):
                    with self.subTest(grayscale=grayscale, prefetch=prefetch):
                        with read_images(
                            iter(paths), grayscale=grayscale, prefetch=prefetch
                        ) as rows:
                            actual_rows = list(rows)
                        self.assertEqual(len(actual_rows), len(paths))
                        for index, (path, actual) in enumerate(actual_rows):
                            self.assertEqual(path, paths[index])
                            reference = expected[index]
                            self.assertEqual(actual.shape, reference.shape)
                            self.assertEqual(actual.strides, reference.strides)
                            self.assertEqual(actual.dtype, reference.dtype)
                            self.assertEqual(actual.tobytes(), reference.tobytes())
            corrupt = Path(root) / "broken.png"
            corrupt.write_bytes(b"broken")
            for path, error in (
                (Path(root) / "absent.png", FileNotFoundError),
                (corrupt, IOError),
            ):
                with self.assertRaises(error):
                    with read_images([path], prefetch=True) as rows:
                        list(rows)


if __name__ == "__main__":
    unittest.main()
