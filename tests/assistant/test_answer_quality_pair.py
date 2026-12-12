import json
import tempfile
import unittest
from pathlib import Path

from app.evaluation import digest, read_json_object
from app.infra.files import checksum, write_json
from experiments.answer_quality import paired as p

SEED = "synthetic-seed"
URL1 = "https://example.test/term/1/"
EVIDENCE = [
    {
        "id": "e1",
        "record_id": "term:1",
        "section_id": "definition",
        "chunk_id": "c1",
        "url": URL1,
        "text": "A black hole is a region from which nothing escapes.",
    }
]
OTHER_EVIDENCE = [
    {
        "id": "e2",
        "record_id": "term:1",
        "section_id": "definition",
        "chunk_id": "c1",
        "url": URL1,
        "text": "Stars shine from fusion.",
    }
]


def rubric(parts=None, allowed_modes=None):
    return {
        "allowed_modes": allowed_modes or ["term", "explain", "out_of_scope"],
        "allowed_coverages": ["complete", "insufficient"],
        "allowed_grounding": ["knowledge_base", "policy"],
        "parts": parts
        if parts is not None
        else [
            {
                "criterion": "the answer states the definition",
                "source_options": [
                    {"record_id": "term:1", "section_id": "definition", "quote": "nothing escapes"}
                ],
            }
        ],
    }


def question_payload(identity="q1", text="What is a black hole?", locale="en"):
    return {"id": identity, "question": text, "locale": locale, "requested_mode": "auto"}


def manifest(comparison="model", **overrides):
    base = {
        "method": "answer-quality-paired/v1",
        "comparison": comparison,
        "app": "aq-k-writer",
        "corpus": "corpus-synthetic",
        "index": "index-synthetic",
        "prompt": "2026-12-12.1",
        "provider": "openrouter",
        "model": "model-x",
        "profile": "default",
        "arms": {"a": {"model": "model-a"}, "b": {"model": "model-b"}},
        "allowed_differences": {},
        "hypotheses": {"primary": "arm B raises confirmed answers"},
        "questions": [question_payload()],
        "rubrics": [{"id": "q1", "group": "objects", "category": "definition", **rubric()}],
    }
    base.update(overrides)
    return base


def snapshot(**overrides):
    base = {
        "app": "aq-k-writer",
        "method": "answer-quality-paired/v1",
        "corpus": "corpus-synthetic",
        "index": "index-synthetic",
        "prompt": "2026-12-12.1",
        "provider": "openrouter",
        "model": "model-x",
        "profile": "default",
    }
    base.update(overrides)
    return base


def envelope(answer="A black hole is a region from which nothing escapes.", **overrides):
    base = {
        "mode": "term",
        "coverage": "complete",
        "grounding": "knowledge_base",
        "answer": answer,
        "primary_url": URL1,
        "sources": [{"record_id": "term:1", "section_id": "definition", "chunk_id": "c1", "url": URL1}],
        "blocks": [{"text": answer, "source_indices": [0]}],
        "images": [],
    }
    base.update(overrides)
    return base


def refusal_envelope():
    return envelope(
        answer="This question is outside the astronomy glossary.",
        mode="out_of_scope",
        coverage="insufficient",
        grounding="policy",
        primary_url=None,
        sources=[],
        blocks=[],
    )


def verdict(**overrides):
    base = {"truth": True, "coverage": True, "grounding": True, "unsupported": False, "refusal": False}
    base.update(overrides)
    return base


def first_case(rubric_value=None, evidence=None, fingerprint="fp"):
    manifest_value = manifest()
    if rubric_value is not None:
        manifest_value = manifest(rubrics=[{"id": "q1", "group": "objects", **rubric_value}])
    case = p.cases_of(manifest_value)[0]
    case["fingerprint"] = fingerprint
    case["evidence"] = evidence or EVIDENCE
    return case


def answer(case, arm, *, error=None, envelope_=None, evidence=None, cost=None):
    evidence = evidence or EVIDENCE
    row = p.answer_row(
        p.bind_attempt(case, arm, "SYSTEM", {"question": case["question"]}, evidence),
        error=error,
        envelope=p.answer_envelope({"result": envelope_}) if envelope_ is not None else None,
        evidence=evidence,
        llm_ms=100.0,
        usage={"prompt_tokens": 10},
        cost=cost,
    )
    return row


def rows_for(answers, comparison="model", review=None, case=None):
    case = case or first_case()
    review = review if review is not None else {(case["case"], arm): verdict() for arm in p.ARMS}
    return p.pair_rows([case], {(item["case"], item["arm"]): item for item in answers}, review, comparison)


class ManifestAndSnapshotTests(unittest.TestCase):
    def test_cases_join_questions_and_rubrics(self):
        case = first_case()
        self.assertEqual(case["case"], "q1")
        self.assertEqual(case["id"], "q1")
        self.assertEqual(case["requested_mode"], "auto")
        self.assertIsNone(case["context_record_id"])
        self.assertEqual((case["group"], case["scenario"]), ("objects", "definition"))

    def test_missing_duplicate_or_orphan_ids_are_refused(self):
        with self.assertRaisesRegex(p.ExperimentError, "no rubric"):
            p.cases_of(manifest(rubrics=[]))
        doubled = manifest()
        doubled["questions"] = doubled["questions"] + [dict(doubled["questions"][0])]
        with self.assertRaisesRegex(p.ExperimentError, "duplicate question"):
            p.cases_of(doubled)
        orphan = manifest(rubrics=manifest()["rubrics"] + [{"id": "q9", **rubric()}])
        with self.assertRaisesRegex(p.ExperimentError, "without a question"):
            p.cases_of(orphan)

    def test_a_model_comparison_refuses_any_accepted_difference(self):
        with self.assertRaises(p.ExperimentError):
            p.check_snapshot(manifest(allowed_differences={"prompt": "*"}), snapshot(), {})

    def test_a_model_comparison_mismatch_on_corpus_index_or_prompt(self):
        for field in ("corpus", "index", "prompt", "model"):
            with self.subTest(field=field):
                with self.assertRaises(p.ExperimentError):
                    p.check_snapshot(manifest(), snapshot(**{field: "drifted"}), {})
        self.assertEqual(p.check_snapshot(manifest(), snapshot(), {}), [])

    def test_an_application_comparison_records_a_declared_index_difference(self):
        app = manifest("application", allowed_differences={"index": "*"})
        self.assertEqual(
            p.check_snapshot(app, snapshot(index="index-b"), {}),
            [{"field": "index", "declared": "*", "observed": "index-b"}],
        )
        with self.assertRaises(p.ExperimentError):
            p.check_snapshot(manifest("application"), snapshot(index="index-b"), {})

    def test_the_app_key_matches_the_manifest_expected_value(self):
        fixture = Path(__file__).parent.parent.parent / "app" / "evaluation" / "__init__.py"
        expected = checksum(fixture)
        frozen = manifest(app=expected)
        self.assertEqual(expected, frozen["app"])
        self.assertEqual(p.check_snapshot(frozen, snapshot(app=expected), {"app": fixture}), [])
        self.assertEqual(p.check_snapshot(frozen, snapshot(), {"app": fixture}), [])
        with self.assertRaisesRegex(p.ExperimentError, "does not match"):
            p.check_snapshot(frozen, snapshot(), {"app": Path(__file__)})

    def test_resume_rejects_a_changed_question_or_model(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            first = p.start_or_resume(out, manifest(), snapshot(), [])
            p.start_or_resume(out, manifest(), snapshot(), [])
            renamed = manifest()
            renamed["questions"] = [question_payload(text="What is a star?")]
            with self.assertRaisesRegex(p.ExperimentError, "resume"):
                p.start_or_resume(out, renamed, snapshot(), [])
            with self.assertRaisesRegex(p.ExperimentError, "resume"):
                p.start_or_resume(out, manifest(), snapshot(model="model-y"), [])
            saved = json.loads((out / "manifest.json").read_text())
            self.assertEqual(saved["fingerprint"], first["fingerprint"])

    def test_fingerprint_includes_both_models_locale_and_open_page(self):
        initial = p.pair_fingerprint(manifest(), snapshot(), [])
        for field in ("locale", "context_record_id", "model"):
            spec = manifest()
            if field == "model":
                spec["arms"]["a"]["model"] = "other"
            else:
                spec["questions"][0][field] = "ru" if field == "locale" else "term:1"
            self.assertNotEqual(initial, p.pair_fingerprint(spec, snapshot(), []))

    def test_a_frozen_checkpoint_resumes_with_its_own_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            frozen = p.start_or_resume(out, manifest(), snapshot(), [])
            fingerprint = str(frozen["fingerprint"])
            case = first_case(fingerprint=fingerprint)
            rows = [answer(case, "a", envelope_=envelope())]
            write_json(out / "answers.json", rows)
            self.assertEqual(p.resume_plan([case], rows, fingerprint), [("q1", "b")])
            with self.assertRaisesRegex(p.ExperimentError, "another run"):
                p.resume_plan([case], rows, "another-fingerprint")


class EnvelopeAndCheckTests(unittest.TestCase):
    def test_a_wrapper_with_extra_keys_is_not_a_schema_error(self):
        wrapper = {
            "id": "q1",
            "provider": "model-a",
            "reported_model": "model-a-2026",
            "llm_ms": 12.0,
            "usage": {"prompt_tokens": 3},
            "result": envelope(),
        }
        self.assertEqual(p.answer_envelope(wrapper)["mode"], "term")

    def test_the_payload_is_allowlisted_from_the_wrapper(self):
        wrapper = {"provider": "model-a", "llm_ms": 1.0, "result": envelope()}
        self.assertEqual(
            set(p.answer_envelope(wrapper)),
            {"mode", "coverage", "grounding", "answer", "blocks", "sources"},
        )

    def test_a_wrapper_without_a_readable_envelope_is_a_recording_error(self):
        for broken in ({"id": "q1"}, {"id": "q1", "result": {"mode": "term"}}):
            with self.subTest(broken=broken):
                with self.assertRaises(p.ExperimentError):
                    p.answer_envelope(broken)

    def test_an_unknown_source_leaf_is_refused(self):
        leak = envelope(
            sources=[{"record_id": "term:1", "section_id": "definition", "url": URL1, "arm": "a"}]
        )
        with self.assertRaisesRegex(p.ExperimentError, "unexpected fields"):
            p.answer_envelope({"result": leak})

    def test_a_citation_needs_the_exact_quote_fragment(self):
        self.assertTrue(p.citation_quote_match(rubric(), envelope(), EVIDENCE))
        wrong = rubric(
            [
                {
                    "criterion": "definition",
                    "source_options": [
                        {"record_id": "term:1", "section_id": "definition", "quote": "escapes stars"}
                    ],
                }
            ]
        )
        self.assertFalse(p.citation_quote_match(wrong, envelope(), EVIDENCE))
        uncited = envelope(sources=[], blocks=[{"text": "x", "source_indices": []}])
        self.assertFalse(p.citation_quote_match(rubric(), uncited, EVIDENCE))

    def test_citations_do_not_borrow_text_or_skip_a_required_part(self):
        ambiguous = [dict(EVIDENCE[0], chunk_id=None), dict(EVIDENCE[0], chunk_id=None, text="Different.")]
        source = dict(envelope()["sources"][0], chunk_id=None)
        self.assertFalse(p.citation_quote_match(rubric(), envelope(sources=[source]), ambiguous))
        adjacent = dict(EVIDENCE[0], chunk_id="c2")
        self.assertFalse(p.citation_quote_match(rubric(), envelope(), [*OTHER_EVIDENCE, adjacent]))
        extra = rubric()["parts"][0]
        extra["source_options"][0]["quote"] = "missing"
        self.assertFalse(
            p.citation_quote_match(rubric(parts=[*rubric()["parts"], extra]), envelope(), EVIDENCE)
        )

    def test_incomplete_judgment_and_refusal_despite_wrong_shape(self):
        checks = p.check_result(rubric(), envelope(), EVIDENCE)
        self.assertEqual(p.status_of(None, checks, verdict(coverage=False), 1), "unsupported")
        checks["coverage"] = False
        self.assertEqual(p.status_of(None, checks, verdict(truth=False, refusal=True), 1), "false_refusal")

    def test_bad_coverage_mode_or_grounding_fails_the_syntactic_checks(self):
        for broken in (
            envelope(coverage="partial"),
            envelope(mode="article"),
            envelope(grounding="model"),
        ):
            with self.subTest(broken=broken):
                self.assertFalse(all(p.check_result(rubric(), broken, EVIDENCE).values()))

    def test_semantic_truth_never_comes_from_token_overlap(self):
        checks = p.check_result(rubric(), envelope(), EVIDENCE)
        self.assertTrue(all(checks.values()))
        self.assertEqual(p.status_of(None, checks, None, 1), "unsupported")
        self.assertEqual(p.status_of(None, checks, verdict(truth=False), 1), "unsupported")
        self.assertEqual(p.status_of(None, checks, verdict(unsupported=True), 1), "unsupported")
        self.assertEqual(p.status_of(None, checks, verdict(), 1), "ok")
        self.assertEqual(p.status_of("timeout", checks, verdict(), 1), "error")

    def test_an_empty_part_set_cannot_pass_on_mechanics_alone(self):
        case = first_case(rubric([]))
        checks = p.check_result(case["rubric"], envelope(), EVIDENCE)
        self.assertTrue(checks["citation"])
        self.assertEqual(p.status_of(None, checks, verdict(), 0), "unsupported")
        rows = rows_for(
            [answer(case, "a", envelope_=envelope()), answer(case, "b", envelope_=envelope())], case=case
        )
        self.assertEqual(p.table(rows).both_ok, 0)

    def test_a_correct_refusal_passes_and_an_improper_one_does_not(self):
        checks = p.check_result(rubric(), refusal_envelope(), EVIDENCE)
        self.assertTrue(all(checks.values()), checks)
        correct = verdict(coverage=True, grounding=True, refusal=True)
        self.assertEqual(p.status_of(None, checks, correct, 1), "refusal")
        unmarked = verdict(coverage=True, grounding=True, refusal=False)
        self.assertEqual(p.status_of(None, checks, unmarked, 1), "ok")
        improper = verdict(truth=False, refusal=True)
        self.assertEqual(p.status_of(None, checks, improper, 1), "false_refusal")
        wrong = verdict(truth=False, refusal=False)
        self.assertEqual(p.status_of(None, checks, wrong, 1), "unsupported")


class CheckpointTests(unittest.TestCase):
    def test_missing_duplicate_and_foreign_cells_are_refused(self):
        case = first_case()
        good = [answer(case, "a", envelope_=envelope()), answer(case, "b", envelope_=envelope())]
        self.assertEqual(len(p.unique_by_attempt(good, [case])), 2)
        with self.assertRaisesRegex(p.ExperimentError, "duplicate"):
            p.unique_by_attempt(good + [good[0]], [case])
        with self.assertRaisesRegex(p.ExperimentError, "unexpected"):
            p.unique_by_attempt(good + [answer(case, "c", envelope_=envelope())], [case])

    def test_a_replaced_question_or_another_run_is_refused(self):
        case = first_case()
        good = [answer(case, "a", envelope_=envelope())]
        with self.assertRaisesRegex(p.ExperimentError, "another question"):
            p.unique_by_attempt([{**good[0], "question_hash": digest("other")}], [case])
        with self.assertRaisesRegex(p.ExperimentError, "another run"):
            p.unique_by_attempt([{**good[0], "fingerprint": "other"}], [case], "mine")

    def test_resume_plans_only_the_missing_cells(self):
        case = first_case()
        self.assertEqual(p.resume_plan([case], [], "fp"), [("q1", "a"), ("q1", "b")])
        done = [answer(case, "a", envelope_=envelope())]
        self.assertEqual(p.resume_plan([case], done, "fp"), [("q1", "b")])

    def test_the_bound_input_covers_the_whole_evidence(self):
        case = first_case()
        same = p.bind_attempt(case, "a", "SYSTEM", {"q": 1}, EVIDENCE)
        other = p.bind_attempt(case, "b", "SYSTEM", {"q": 1}, OTHER_EVIDENCE)
        self.assertEqual(same["question_hash"], other["question_hash"])
        self.assertNotEqual(same["input_sha256"], other["input_sha256"])

    def test_replaced_evidence_is_refused_at_record_and_read(self):
        case = first_case()
        attempt = p.bind_attempt(case, "a", "SYSTEM", {"q": 1}, EVIDENCE)
        self.assertNotEqual(attempt["evidence_sha256"], digest(p.evidence_payload(OTHER_EVIDENCE)))
        with self.assertRaisesRegex(p.ExperimentError, "evidence differs"):
            p.answer_row(
                attempt,
                error=None,
                envelope=p.answer_envelope({"result": envelope()}),
                evidence=OTHER_EVIDENCE,
                llm_ms=1.0,
                usage={},
                cost=None,
            )
        row = answer(case, "a", envelope_=envelope())
        tampered = {**row, "evidence": p.evidence_payload(OTHER_EVIDENCE)}
        with self.assertRaisesRegex(p.ExperimentError, "replaced evidence"):
            p.unique_by_attempt([tampered], [case])


class PairRowTests(unittest.TestCase):
    def test_a_provider_error_stays_in_the_attempted_denominator(self):
        case = first_case()
        rows = rows_for([answer(case, "a", envelope_=envelope()), answer(case, "b", error="HTTP 500")])
        self.assertEqual(p.table(rows).attempted, 1)
        self.assertEqual(p._cell(rows[0], "b").status, "error")
        self.assertEqual((p.table(rows).only_a, p.table(rows).delta_pp), (1, 100.0))

    def test_a_missing_cell_keeps_the_question(self):
        case = first_case()
        rows = rows_for([answer(case, "a", envelope_=envelope())])
        self.assertEqual(rows[0]["error"], "missing-b")
        self.assertEqual(p.table(rows).attempted, 1)

    def test_a_model_comparison_voids_a_pair_with_different_evidence(self):
        case = first_case()
        rows = rows_for(
            [
                answer(case, "a", envelope_=envelope()),
                answer(case, "b", envelope_=envelope(), evidence=OTHER_EVIDENCE),
            ]
        )
        self.assertEqual(rows[0]["error"], "mismatch")
        self.assertEqual(p.table(rows).neither, 1)

    def test_an_application_comparison_tolerates_a_declared_difference(self):
        case = first_case()
        rows = rows_for(
            [
                answer(case, "a", envelope_=envelope()),
                answer(case, "b", envelope_=envelope(), evidence=OTHER_EVIDENCE),
            ],
            comparison="application",
            case=case,
        )
        self.assertIsNone(rows[0]["error"])


class AggregationTests(unittest.TestCase):
    def _row(self, statuses, group="objects"):
        case = first_case()
        review = {(case["case"], arm): verdict() for arm in p.ARMS}
        row = p.pair_rows([case], {}, review, "model")[0]
        row["group"] = group
        row["cells"] = {arm: p.Cell(status, {}, [], None, {}, None) for arm, status in statuses.items()}
        return row

    def test_the_delta_uses_the_actual_denominator(self):
        self.assertEqual(p.table([self._row({"a": "ok", "b": "error"})]).delta_pp, 100.0)
        four = [self._row({"a": "ok", "b": "ok"}), self._row({"a": "ok", "b": "unsupported"})]
        self.assertEqual((p.table(four).attempted, p.table(four).delta_pp), (2, 50.0))

    def test_the_bootstrap_draws_groups_by_probability(self):
        seed_rows = [
            self._row({"a": "ok", "b": "error"}),
            self._row({"a": "error", "b": "ok"}, group="planets"),
        ]
        with self.assertRaises(p.ExperimentError):
            p.bootstrap(seed_rows, draws=10, probabilities={"objects": 0.5})
        with self.assertRaises(p.ExperimentError):
            p.bootstrap(seed_rows, draws=10, probabilities={"objects": 0.5, "planets": 0.6})
        result = p.bootstrap(seed_rows, draws=200, probabilities={"objects": 0.2, "planets": 0.8})
        self.assertEqual(result["groups"], 2)
        self.assertLessEqual(result["ci_low"], result["ci_high"])

    def test_cost_per_quality_answer_uses_the_expected_statuses(self):
        case = first_case()
        review = {(case["case"], arm): verdict() for arm in p.ARMS}
        answers = {
            ("q1", "a"): answer(case, "a", envelope_=envelope(), cost=0.5),
            ("q1", "b"): answer(case, "b", error="timeout", cost=0.25),
        }
        rows = p.pair_rows([case], answers, review, "model")
        self.assertEqual(p._cell(rows[0], "a").status, "ok")
        self.assertEqual(p._cell(rows[0], "b").status, "error")
        report = p.paired_summary(rows, {"primary": "x"})
        self.assertEqual(report["arms"]["a"]["cost_per_quality_answer_usd"], 0.5)
        self.assertIsNone(report["arms"]["b"]["cost_per_quality_answer_usd"])
        self.assertEqual(report["arms"]["b"]["reported_cost_usd"], 0.25)

    def test_a_correct_refusal_counts_in_the_table_and_cost(self):
        case = first_case()
        review = {
            ("q1", "a"): verdict(coverage=True, grounding=True, refusal=True),
            ("q1", "b"): verdict(truth=False, refusal=True),
        }
        answers = {
            ("q1", "a"): answer(case, "a", envelope_=refusal_envelope(), cost=1.0),
            ("q1", "b"): answer(case, "b", envelope_=refusal_envelope(), cost=2.0),
        }
        rows = p.pair_rows([case], answers, review, "model")
        self.assertEqual(p._cell(rows[0], "a").status, "refusal")
        self.assertEqual(p._cell(rows[0], "b").status, "false_refusal")
        table = p.table(rows)
        self.assertEqual((table.attempted, table.only_a), (1, 1))
        report = p.paired_summary(rows, {"primary": "x"})
        self.assertEqual(report["delta_pp"], 100.0)
        self.assertEqual(report["arms"]["a"]["cost_per_quality_answer_usd"], 1.0)
        self.assertIsNone(report["arms"]["b"]["cost_per_quality_answer_usd"])
        self.assertEqual(report["arms"]["b"]["reported_cost_usd"], 2.0)


class BlindPacketTests(unittest.TestCase):
    def setUp(self):
        self.key = b"0123456789abcdef"
        self.case = first_case()
        answers = {("q1", arm): answer(self.case, arm, envelope_=envelope()) for arm in p.ARMS}
        self.packet, self.keyfile = p.blind_bundle(SEED, [self.case], answers)

    def test_the_packet_is_the_allowlisted_body_with_evidence(self):
        for body in self.packet.values():
            self.assertEqual(set(body), {"question", "locale", "required_parts", "evidence", "answer"})
            self.assertEqual(set(body["answer"]), set(p.ANSWER_FIELDS))
            self.assertEqual(body["evidence"][0]["text"], EVIDENCE[0]["text"])
            self.assertNotIn("id", body["evidence"][0])
            self.assertNotIn("id", body["required_parts"][0])
            self.assertNotIn("arm", body["required_parts"][0])

    def test_the_packet_carries_no_experiment_metadata(self):
        dumped = json.dumps(self.packet)
        for forbidden in ('"arm"', '"model"', '"provider"', '"profile"', '"case"', '"q1"'):
            self.assertNotIn(forbidden, dumped)
        self.assertEqual({item["arm"] for item in self.keyfile.values()}, set(p.ARMS))

    def test_sides_are_randomized_per_question_from_the_seed(self):
        first = p.side_order(SEED, "q1")
        self.assertEqual(set(first), {"left", "right"})
        self.assertEqual(set(first.values()), set(p.ARMS))
        self.assertEqual(first, p.side_order(SEED, "q1"))
        rotated = sum(p.side_order(SEED, f"q{index}") == first for index in range(12))
        self.assertLess(rotated, 12)

    def test_labels_do_not_follow_the_sorted_case_order(self):
        answers = {("q1", arm): answer(self.case, arm, envelope_=envelope()) for arm in p.ARMS}
        packet, key = p.blind_bundle(SEED, [self.case], answers)
        self.assertEqual(len(packet), 2)
        self.assertEqual({key[label]["arm"] for label in sorted(packet)}, set(p.ARMS))

    def test_the_judge_instructions_carry_no_case_id(self):
        instructions = p.judge_instructions([self.case], self.packet, self.keyfile)
        self.assertEqual({entry["label"] for entry in instructions["verdicts"]}, set(self.packet))
        for entry in instructions["verdicts"]:
            self.assertEqual(set(entry), {"label", "answer_sha256", "prompt", "verdict"})
            self.assertNotIn("q1", entry["prompt"])


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.key = b"0123456789abcdef"
        self.case = first_case()
        answers = {("q1", arm): answer(self.case, arm, envelope_=envelope()) for arm in p.ARMS}
        self.packet, self.keyfile = p.blind_bundle(SEED, [self.case], answers)
        self.label = next(iter(self.packet))

    def filled(self, value, only=None):
        labels = [only] if only is not None else list(self.packet)
        return {
            "verdicts": [
                {
                    "label": label,
                    "answer_sha256": digest(self.packet[label]["answer"]),
                    "verdict": value,
                    "signature": p.signature(self.key, label, value),
                }
                for label in labels
            ]
        }

    def test_a_signed_verdict_is_accepted(self):
        accepted = p.verify_verdicts(self.filled(verdict()), self.packet, self.key)
        self.assertEqual(set(accepted), set(self.packet))
        self.assertEqual(accepted[self.label], verdict())

    def test_an_edited_or_forged_verdict_is_refused(self):
        forged = self.filled(verdict())
        forged["verdicts"][0]["verdict"] = verdict(truth=False)
        with self.assertRaisesRegex(p.ExperimentError, "signed"):
            p.verify_verdicts(forged, self.packet, self.key)
        with self.assertRaisesRegex(p.ExperimentError, "signed"):
            p.verify_verdicts(self.filled(verdict()), self.packet, b"another-key-000000")

    def test_a_moved_verdict_is_refused(self):
        moved = self.filled(verdict())
        moved["verdicts"][0]["answer_sha256"] = digest("other")
        with self.assertRaisesRegex(p.ExperimentError, "another answer"):
            p.verify_verdicts(moved, self.packet, self.key)

    def test_an_incomplete_review_is_refused(self):
        with self.assertRaisesRegex(p.ExperimentError, "do not cover"):
            p.verify_verdicts({"verdicts": []}, self.packet, self.key)

    def test_a_verdict_for_an_unreadable_answer_is_refused(self):
        answers = {
            ("q1", "a"): answer(self.case, "a", envelope_=envelope()),
            ("q1", "b"): answer(self.case, "b", error="x"),
        }
        packet, _ = p.blind_bundle(SEED, [self.case], answers)
        readable = [
            {
                "label": label,
                "answer_sha256": digest(body["answer"]),
                "verdict": verdict(),
                "signature": p.signature(self.key, label, verdict()),
            }
            for label, body in packet.items()
            if body["answer"] is not None
        ]
        empty_label = next(label for label, body in packet.items() if body["answer"] is None)
        bad = verdict(truth=None)
        readable.append(
            {
                "label": empty_label,
                "answer_sha256": digest(None),
                "verdict": bad,
                "signature": p.signature(self.key, empty_label, bad),
            }
        )
        with self.assertRaisesRegex(p.ExperimentError, "unreadable"):
            p.verify_verdicts({"verdicts": readable}, packet, self.key)

    def test_too_short_a_judge_key_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "key"
            path.write_bytes(b"short")
            with self.assertRaisesRegex(p.ExperimentError, "too short"):
                p.read_key(path)


class CommandTests(unittest.TestCase):
    def test_new_seed_is_random_hex(self):
        self.assertNotEqual(p.new_seed(), p.new_seed())
        self.assertEqual(len(p.new_seed()), 64)

    def test_grade_rejects_an_incomplete_experience(self):
        case = first_case()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "verdicts.json"
            write_json(path, {"verdicts": []})
            with self.assertRaisesRegex(p.ExperimentError, "incomplete"):
                p.paired_report(
                    manifest(),
                    [answer(case, "a", envelope_=envelope())],
                    SEED,
                    "fp",
                    b"0123456789abcdef",
                    path,
                )

    def test_a_complete_experience_with_signed_verdicts_produces_rows(self):
        case = first_case()
        answers = [answer(case, "a", envelope_=envelope()), answer(case, "b", envelope_=envelope())]
        packet, _ = p.blind_bundle(SEED, [case], {("q1", "a"): answers[0], ("q1", "b"): answers[1]})
        entries = []
        for label, body in packet.items():
            value = verdict()
            entries.append(
                {
                    "label": label,
                    "answer_sha256": digest(body["answer"]),
                    "verdict": value,
                    "signature": p.signature(b"0123456789abcdef", label, value),
                }
            )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "verdicts.json"
            write_json(path, {"verdicts": entries})
            report = p.paired_report(manifest(), answers, SEED, "fp", b"0123456789abcdef", path)
        self.assertEqual(report["table"]["both_ok"], 1)
        self.assertEqual(report["rows"][0]["status"], {"a": "ok", "b": "ok"})

    def test_cli_pair_and_grade_keep_key_files_apart(self):
        document, measured = manifest(), snapshot()
        case = first_case(fingerprint=p.pair_fingerprint(document, measured, []))
        rows = [answer(case, "a", envelope_=envelope()), answer(case, "b", envelope_=envelope())]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "out"
            key_dir = root / "keys"
            manifest_file = root / "manifest.json"
            answers_file = root / "answers.jsonl"
            snapshot_file = root / "snapshot.json"
            verdicts_file = root / "verdicts.json"
            key_file = root / "judge.key"
            write_json(manifest_file, document)
            p.save_answers(answers_file, rows)
            write_json(snapshot_file, measured)
            key_file.write_bytes(b"0123456789abcdef")
            self.assertEqual(
                p.main(
                    [
                        "pair",
                        "--out",
                        str(out),
                        "--key-dir",
                        str(key_dir),
                        "--manifest",
                        str(manifest_file),
                        "--answers",
                        str(answers_file),
                        "--snapshot",
                        str(snapshot_file),
                    ]
                ),
                0,
            )
            self.assertFalse((out / "blind-key.json").exists())
            self.assertFalse((out / "blind-seed.json").exists())
            self.assertTrue((key_dir / "blind-key.json").is_file())
            self.assertTrue((key_dir / "blind-seed.json").is_file())
            packet = read_json_object(out / "packet.json")
            entries = [
                {
                    "label": label,
                    "answer_sha256": digest(body["answer"]),
                    "verdict": verdict(),
                    "signature": p.signature(b"0123456789abcdef", label, verdict()),
                }
                for label, body in packet.items()
            ]
            write_json(verdicts_file, {"verdicts": entries})
            self.assertEqual(
                p.main(
                    [
                        "grade",
                        "--out",
                        str(out),
                        "--key-dir",
                        str(key_dir),
                        "--manifest",
                        str(manifest_file),
                        "--answers",
                        str(answers_file),
                        "--verdicts",
                        str(verdicts_file),
                        "--key",
                        str(key_file),
                    ]
                ),
                0,
            )
            report = read_json_object(out / "report.json")
            self.assertEqual(report["table"]["both_ok"], 1)
            drifted = manifest(questions=[question_payload(text="What is a star?")])
            write_json(manifest_file, drifted)
            self.assertEqual(
                p.main(
                    [
                        "grade",
                        "--out",
                        str(out),
                        "--key-dir",
                        str(key_dir),
                        "--manifest",
                        str(manifest_file),
                        "--answers",
                        str(answers_file),
                        "--verdicts",
                        str(verdicts_file),
                        "--key",
                        str(key_file),
                    ]
                ),
                2,
            )


if __name__ == "__main__":
    unittest.main()
