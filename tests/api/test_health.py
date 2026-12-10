import json
import sqlite3
import time
from contextlib import closing
from threading import Event
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient

from app.catalog import bge, storage, vector
from app.catalog.corpus import corpus_digest
from app.infra.files import checksum
from app.main import create_app
from app.runtime import SemanticReadiness
from scripts.catalog_release import publish
from tests.catalog.fixtures import bind_vector_index, embedding_payload, seed_vector_index
from tests.support.api import ANSWER_PATH, ApiCase, FakeModel
from tests.support.catalog import make_term, seed_star, write_term


def check_once(probe: SemanticReadiness) -> None:
    stop = Mock(spec=Event)
    stop.is_set.side_effect = (False, True)
    probe._check(stop)


class ReadinessTests(ApiCase):
    def setUp(self) -> None:
        super().setUp()
        seed_star(self.root)
        seed_vector_index(self.root)
        bind_vector_index(self.root, corpus_digest(self.root))
        self.probe = SemanticReadiness()
        self.addCleanup(self.probe.close)
        self.app.state.semantic_readiness = self.probe

    def test_wrong_embedding_configuration_fails_readiness_and_search(self):
        for config in ({"model": "other-model"}, None):
            payload = {**embedding_payload(1), "encoding": config}
            with self.subTest(config=config), patch.object(bge.Client, "post", return_value=payload):
                check_once(self.probe)
                self.assertEqual(self.client.get("/ready").status_code, 503)
                response = self.client.get("/api/v1/search", params={"q": "звезда"})
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["code"], "search_unavailable")

    def test_catalogue_with_metadata_but_without_fts_is_unavailable(self):
        with patch.object(bge.Client, "post", return_value=embedding_payload(1)):
            check_once(self.probe)
        self.assertEqual(self.client.get("/ready").status_code, 200)
        with closing(sqlite3.connect(storage.DB)) as db:
            db.execute("DROP TABLE search_fts")
        with patch.object(storage, "READ_ONLY", True):
            response = self.client.get("/ready")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["catalogue"], "unavailable")

    def test_assistant_reports_missing_catalogue_after_startup(self):
        config = storage.CatalogueConfig(self.root, storage.DB, read_only=True)
        storage.build_database(config.data, config.database)
        app = create_app(rate_limiter=self.limiter, llm_client=FakeModel(), catalogue=config)
        with patch.object(bge.Client, "post", return_value=embedding_payload(1)), TestClient(app) as client:
            config.database.unlink()
            response = client.post(
                ANSWER_PATH, json={"question": "Что такое звезда?", "mode": "explain", "locale": "ru"}
            )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "search_unavailable")

    def test_slow_initial_probe_does_not_block_health_or_readiness(self):
        started, unblock = Event(), Event()

        def slow_embedding(*args, **kwargs):
            started.set()
            unblock.wait(5)
            return embedding_payload(1)

        with patch.object(bge.Client, "post", side_effect=slow_embedding), TestClient(self.app) as client:
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual(client.get("/health").status_code, 200)
                waiting = client.get("/ready")
                self.assertEqual(waiting.status_code, 503)
                self.assertTrue(waiting.json()["hybrid_required"])
            finally:
                unblock.set()
            deadline = time.monotonic() + 2
            ready = client.get("/ready")
            while ready.status_code != 200 and time.monotonic() < deadline:
                time.sleep(0.01)
                ready = client.get("/ready")
            self.assertEqual(ready.status_code, 200)
            self.assertEqual(ready.json()["semantic"], "ready")
            self.assertIn("astronomy_search_hybrid_total", client.get("/metrics").text)
            with patch.object(storage, "corpus_version", return_value="replacement"):
                self.assertEqual(client.get("/ready").status_code, 503)

    def test_bge_loss_marks_ready_and_search_unavailable_after_a_good_probe(self):
        with patch.object(bge.Client, "post", return_value=embedding_payload(1)):
            check_once(self.probe)
            self.assertEqual(self.client.get("/ready").status_code, 200)
            self.assertEqual(self.client.get("/api/v1/search", params={"q": "звезда"}).status_code, 200)
        with patch.object(bge.Client, "post", side_effect=httpx.ConnectError("BGE stopped")):
            check_once(self.probe)
            self.assertEqual(self.client.get("/health").status_code, 200)
            self.assertEqual(self.client.get("/ready").status_code, 503)
            self.assertEqual(self.client.get("/api/v1/terms").status_code, 200)
            self.assertEqual(self.client.get("/api/v1/search", params={"q": "звезда"}).status_code, 503)

    def test_busy_probe_keeps_confirmation_only_until_it_expires(self):
        request = httpx.Request("POST", "http://127.0.0.1:8082/embeddings")
        busy = httpx.Response(429, request=request)
        healthy = httpx.Response(200, json=embedding_payload(1), request=request)
        with (
            patch.dict("os.environ", {"BGE_URL": "http://127.0.0.1:8082/"}),
            patch.object(
                httpx.Client, "post", side_effect=[busy, healthy, busy, healthy, healthy, busy]
            ) as post,
            patch.object(vector, "time", wraps=time) as clock,
        ):
            clock.monotonic.return_value = 100.0
            check_once(self.probe)
            self.assertEqual(self.client.get("/ready").status_code, 503)
            check_once(self.probe)
            self.assertEqual(self.client.get("/ready").status_code, 200)
            check_once(self.probe)
            self.assertEqual(self.client.get("/ready").status_code, 200)
            self.assertEqual(self.client.get("/api/v1/search", params={"q": "звезда"}).status_code, 200)
            answer = self.client.post(ANSWER_PATH, json={"question": "Что такое звезда?", "locale": "ru"})
            self.assertEqual(answer.status_code, 200, answer.text)
            clock.monotonic.return_value += vector.PROBE_INTERVAL + bge.query_timeout()
            check_once(self.probe)
            self.assertEqual(self.client.get("/ready").status_code, 503)
            self.assertEqual(self.client.get("/api/v1/search", params={"q": "звезда"}).status_code, 503)
            self.assertEqual(post.call_count, 6)
            self.assertTrue(
                all(call.args[0] == "http://127.0.0.1:8082/embeddings" for call in post.call_args_list)
            )

    def test_index_replacement_immediately_invalidates_last_successful_probe(self):
        with patch.object(bge.Client, "post", return_value=embedding_payload(1)):
            check_once(self.probe)
        self.assertEqual(self.client.get("/ready").status_code, 200)
        manifest = self.root / "index/index-manifest.json"
        doc = json.loads(manifest.read_text())
        doc["encoding"]["revision"] = "invalid"
        manifest.write_text(json.dumps(doc))
        self.assertEqual(self.client.get("/ready").status_code, 503)
        self.assertEqual(self.client.get("/api/v1/search", params={"q": "звезда"}).status_code, 503)

    def test_incompatible_probe_invalidates_public_search_and_grounded_answer(self):
        with patch.object(bge.Client, "post", return_value=embedding_payload(1)):
            check_once(self.probe)
        self.assertEqual(self.client.get("/ready").status_code, 200)
        with patch.object(bge.Client, "post", return_value=embedding_payload(0)) as post:
            check_once(self.probe)
            self.assertEqual(self.client.get("/ready").status_code, 503)
            self.assertEqual(self.client.get("/api/v1/search", params={"q": "звезда"}).status_code, 503)
            answer = self.client.post(ANSWER_PATH, json={"question": "Что такое звезда?", "locale": "ru"})
            self.assertEqual(answer.status_code, 503)
            self.assertEqual(answer.json()["code"], "search_unavailable")
            post.assert_called_once()

    def test_published_release_with_an_invalid_index_keeps_catalogue_reads(self):
        term = json.loads((self.root / "processed/terms/1.json").read_text())
        media = term["media"][0]
        media["sha256"] = checksum(self.root / "media/original/example.png")
        write_term(self.root, term)
        bind_vector_index(self.root, corpus_digest(self.root))
        release = publish(self.root, self.root / "releases")
        path = release / "index/index-manifest.json"
        original = path.read_text()
        wrong_corpus = json.loads(original)
        wrong_corpus["corpus_sha256"] = "different"
        for label, content in (("checksum", original + "\n"), ("corpus", json.dumps(wrong_corpus))):
            path.write_text(content)
            with (
                self.subTest(label=label),
                patch.dict("os.environ", {"DATA_RELEASE": str(release)}),
                patch.object(bge.Client, "post") as post,
                TestClient(create_app(rate_limiter=self.limiter, llm_client=FakeModel())) as client,
            ):
                self.assertEqual(client.get("/health").status_code, 200)
                ready = client.get("/ready")
                self.assertEqual(ready.status_code, 503)
                self.assertEqual(ready.json()["catalogue"], "ready")
                self.assertEqual(ready.json()["semantic"], "unavailable")
                self.assertEqual(client.get("/api/v1/terms").status_code, 200)
                result = client.get("/api/v1/search", params={"q": "звезда"})
                self.assertEqual(result.status_code, 503)
                post.assert_not_called()

    def test_api_pins_release_once_for_each_lifespan(self):
        release_root = self.root / "releases"
        releases = []
        for number in (10, 20):
            root = self.root / str(number)
            write_term(root, make_term(number, f"Star {number}", "Звезда", "A star.", "Звезда."))
            seed_vector_index(root)
            bind_vector_index(root, corpus_digest(root))
            releases.append(publish(root, release_root))
        first, second = releases
        current = release_root / "current"
        current.unlink()
        current.symlink_to(first.name)
        with (
            patch.dict("os.environ", {"DATA_RELEASE": str(current)}),
            patch.object(bge.Client, "post", return_value=embedding_payload(1)),
            TestClient(create_app(rate_limiter=self.limiter, llm_client=FakeModel())) as first_api,
        ):
            current.unlink()
            current.symlink_to(second.name)
            with TestClient(create_app(rate_limiter=self.limiter, llm_client=FakeModel())) as second_api:
                for api, present, missing in ((first_api, 10, 20), (second_api, 20, 10)):
                    self.assertEqual(api.get(f"/api/v1/terms/{present}").status_code, 200)
                    self.assertEqual(api.get(f"/api/v1/terms/{missing}").status_code, 404)

    def test_public_search_and_catalogue_assistant_require_a_ready_index(self):
        started, unblock = Event(), Event()
        original = vector.load_artifacts

        def slow_load(*args, **kwargs):
            started.set()
            if not unblock.wait(5):
                raise AssertionError("Test did not release index loader")
            return original(*args, **kwargs)

        with (
            patch.object(vector, "load_artifacts", side_effect=slow_load),
            patch.object(bge.Client, "post", return_value=embedding_payload(1)),
            TestClient(self.app) as client,
        ):
            try:
                self.assertTrue(started.wait(2))
                response = client.get("/api/v1/search", params={"q": "звезда"})
                self.assertEqual(response.status_code, 503)
                answer = client.post(ANSWER_PATH, json={"question": "Что такое звезда?", "locale": "ru"})
                self.assertEqual(answer.status_code, 503, answer.text)
                self.assertEqual(answer.json()["code"], "search_unavailable")
                self.assertFalse(unblock.is_set())
                self.assertIsNone(self.app.state.semantic_readiness.index.current())
            finally:
                unblock.set()
            deadline = time.monotonic() + 2
            while self.app.state.semantic_readiness.index.current() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIsNotNone(self.app.state.semantic_readiness.index.current())
