"""RT-01: an open, unclosed readiness record is the only proof accepted by vector reads."""

import unittest
from threading import Event, Thread
from unittest.mock import patch

from app.catalog import bge, vector
from tests.catalog.fixtures import embedding_payload, seed_vector_index
from tests.support.catalog import temporary_dir, use_vector_root


class VectorReadinessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = temporary_dir(self)
        use_vector_root(self, self.root)
        seed_vector_index(self.root)

    def open_record(self):
        readiness = vector.VectorReadiness()
        self.enterContext(readiness)
        return readiness

    def probe(self, *readiness: vector.VectorReadiness) -> None:
        with patch.object(bge, "_post", return_value=embedding_payload(1)):
            for record in readiness:
                record.probe("test-corpus")

    def test_closed_record_withdraws_confirmation_even_if_another_completes(self):
        stale = self.open_record()
        self.probe(stale)
        self.assertIsNotNone(stale.current())
        stale.close()
        self.assertIsNone(vector.current())
        fresh = self.open_record()
        self.probe(fresh)
        self.assertIsNotNone(fresh.current())
        stale.close()
        self.assertIsNotNone(fresh.current())
        fresh.close()
        self.assertIsNone(fresh.current())
        self.assertIsNone(vector.current())

    def test_result_is_dropped_when_the_record_closes_during_the_probe(self):
        readiness = self.open_record()
        entered, release, slot = Event(), Event(), {}

        def blocking_post(*_args, **_kwargs):
            entered.set()
            release.wait(5)
            return embedding_payload(1)

        def run_probe() -> None:
            try:
                readiness.probe("test-corpus")
            except bge.SemanticUnavailable as exc:
                slot["error"] = exc

        with patch.object(bge, "_post", side_effect=blocking_post) as post:
            worker = Thread(target=run_probe)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                readiness.close()
                release.set()
                worker.join(5)
            finally:
                release.set()
        post.assert_called_once()
        self.assertIsNotNone(slot["error"])
        self.assertIsNone(readiness.current())
        self.assertIsNone(readiness.current())

    def test_result_is_dropped_when_generation_changed_during_the_probe(self):
        readiness = self.open_record()
        with (
            patch.object(bge, "_post", return_value=embedding_payload(1)),
            patch.object(vector, "_generation", side_effect=[("before",), ("before",), ("after",)]),
        ):
            with self.assertRaises(bge.SemanticUnavailable):
                readiness.probe("test-corpus")
        self.assertIsNone(readiness.current())

    def test_closed_record_never_confirms_a_later_probe(self):
        readiness = self.open_record()
        readiness.close()
        with patch.object(bge, "_post") as post:
            with self.assertRaises(bge.SemanticUnavailable):
                readiness.probe("test-corpus")
            post.assert_not_called()
        self.assertIsNone(readiness.current())

    def test_incompatible_probe_withdraws_the_record(self):
        readiness = self.open_record()
        with patch.object(bge, "_post", return_value=embedding_payload(0)):
            with self.assertRaises(bge.SemanticUnavailable):
                readiness.probe("test-corpus")
        self.assertIsNone(readiness.current())
