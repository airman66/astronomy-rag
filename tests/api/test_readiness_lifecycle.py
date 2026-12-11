"""Regression cases for readiness shared ownership and late probe results."""

import asyncio
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from app.catalog import bge, storage
from app.runtime import SemanticReadiness
from app.runtime.service import service_lifetime
from tests.catalog.fixtures import bind_vector_index, embedding_payload, seed_vector_index
from tests.support.catalog import temporary_dir


class RuntimeIsolationTests(unittest.TestCase):
    def runtime(self, corpus: str) -> SemanticReadiness:
        root: Path = temporary_dir(self)
        seed_vector_index(root)
        bind_vector_index(root, corpus)
        self.enterContext(patch.object(bge.Client, "post", return_value=embedding_payload(1)))
        runtime = SemanticReadiness(root=root, corpus_reader=lambda: corpus)
        self.addCleanup(runtime.close)
        return runtime

    def wait_ready(self, runtime: SemanticReadiness) -> None:
        deadline = time.monotonic() + 2
        while not runtime.ready(runtime.corpus()) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(runtime.ready(runtime.corpus()))

    def test_two_instances_keep_separate_index_generations_and_clients(self):
        first = self.runtime("first")
        second = self.runtime("second")
        first.start()
        self.wait_ready(first)
        second.start()
        self.wait_ready(second)
        self.assertFalse(first.ready("second"))
        self.assertIsNot(first.encoder, second.encoder)
        first.close()
        self.assertFalse(first.ready("first"))
        self.assertTrue(second.ready("second"))
        self.assertFalse(second.encoder.closed)

    def test_result_finishing_after_close_cannot_publish(self):
        runtime = self.runtime("first")
        entered, release, completed = Event(), Event(), Event()

        def respond(*_args, **_kwargs):
            entered.set()
            release.wait(2)
            payload = embedding_payload(1)
            completed.set()
            return payload

        with (
            patch.object(bge.Client, "post", side_effect=respond),
            patch("app.runtime.readiness.STOP_TIMEOUT", 0.01),
        ):
            runtime.start()
            self.assertTrue(entered.wait(2))
            runtime.close()
            self.assertFalse(completed.is_set())
            release.set()
            self.assertTrue(completed.wait(2))
            self.assertFalse(runtime.ready("first"))

    def test_repeated_service_lifespan_does_not_close_the_injected_encoder(self):
        root = temporary_dir(self)
        config = storage.CatalogueConfig(root, root / "glossary.db", False)
        encoder = bge.Client()
        self.addCleanup(encoder.close)

        async def restart():
            for _ in range(2):
                async with service_lifetime(config, object(), encoder=encoder) as runtime:
                    self.assertIs(runtime.encoder, encoder)
                    self.assertFalse(encoder.closed)
                self.assertFalse(encoder.closed)

        with patch.object(storage, "ensure_database"):
            asyncio.run(restart())
