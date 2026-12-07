"""Contract tests for the independent LLM wire protocol adapters."""

import unittest

from app.llm.protocols import (
    LLMProvider,
    LLMResponseError,
    LLMResult,
    build_payload,
    decode_response,
)


class PayloadTests(unittest.TestCase):
    def test_openai_chat_keeps_profile_fields_and_protects_contract(self):
        params = {
            "temperature": 0.2,
            "messages": [{"role": "user", "content": "override"}],
            "model": "override",
            "stream": True,
            "max_tokens": 1,
            "system": "override",
            "input": "override",
        }
        self.assertEqual(
            build_payload("openai_chat", "model", "system", "user", 128, params=params),
            {
                "temperature": 0.2,
                "model": "model",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "user"},
                ],
                "max_tokens": 128,
                "stream": False,
            },
        )
        self.assertEqual(params["messages"], [{"role": "user", "content": "override"}])

    def test_openai_responses_uses_instructions_and_input(self):
        payload = build_payload(
            "openai_responses",
            "model",
            "system",
            "user",
            256,
            params={
                "reasoning": {"effort": "none"},
                "instructions": "override",
                "input": "override",
                "max_output_tokens": 1,
                "stream": True,
            },
        )
        self.assertEqual(
            payload,
            {
                "reasoning": {"effort": "none"},
                "model": "model",
                "instructions": "system",
                "input": "user",
                "max_output_tokens": 256,
                "stream": False,
            },
        )

    def test_anthropic_messages_keeps_system_at_top_level(self):
        payload = build_payload(
            "anthropic_messages",
            "claude",
            "system",
            "user",
            64,
            params={"temperature": 0.1, "system": "override", "messages": []},
        )
        self.assertEqual(
            payload,
            {
                "temperature": 0.1,
                "model": "claude",
                "system": "system",
                "messages": [{"role": "user", "content": "user"}],
                "max_tokens": 64,
                "stream": False,
            },
        )

    def test_ollama_chat_merges_native_options_and_keeps_budget(self):
        params = {
            "keep_alive": "5m",
            "messages": [{"role": "user", "content": "override"}],
            "options": {"num_ctx": 8192, "temperature": 0.1, "num_predict": 5},
        }
        payload = build_payload("ollama_chat", "glm", "system", "user", 512, params=params)
        self.assertEqual(
            payload,
            {
                "keep_alive": "5m",
                "model": "glm",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "user"},
                ],
                "stream": False,
                "options": {"num_ctx": 8192, "temperature": 0.1, "num_predict": 512},
            },
        )
        self.assertEqual(params["options"]["num_predict"], 5)

    def test_unknown_api_type_is_rejected(self):
        with self.assertRaises(ValueError):
            build_payload("unknown", "m", "s", "u", 1)
        with self.assertRaises(ValueError):
            decode_response("unknown", {}, "m")


class OpenAIChatResponseTests(unittest.TestCase):
    def test_decodes_text_usage_and_reasoning_diagnostics(self):
        result = decode_response(
            "openai_chat",
            {
                "model": "reported",
                "provider": "alibaba",
                "choices": [
                    {
                        "message": {"content": "answer", "reasoning_content": "hidden plan"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 2,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            },
            "requested",
        )
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.model, "reported")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.reported_provider, "alibaba")
        self.assertEqual(result.usage["completion_tokens"], 2)
        self.assertTrue(result.reasoning_observed)
        self.assertEqual(result.reasoning_chars, len("hidden plan"))
        self.assertNotIn("hidden plan", repr(result))

    def test_empty_text_and_length_are_results_not_errors(self):
        empty = decode_response(
            "openai_chat",
            {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]},
            "fallback",
        )
        self.assertEqual(empty.text, "")
        self.assertEqual(empty.model, "fallback")
        self.assertEqual(empty.finish_reason, "stop")
        truncated = decode_response(
            "openai_chat",
            {"choices": [{"message": {"content": "partial"}, "finish_reason": "length"}]},
            "m",
        )
        self.assertEqual(truncated.text, "partial")
        self.assertEqual(truncated.finish_reason, "length")

    def test_malformed_envelope_is_an_error(self):
        bodies = (
            None,
            [],
            {"choices": []},
            {"choices": [{"message": {"content": 1}}]},
        )
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(LLMResponseError):
                decode_response("openai_chat", body, "m")

    def test_error_envelope_keeps_usage_without_raw_body(self):
        with self.assertRaises(LLMResponseError) as raised:
            decode_response(
                "openai_chat",
                {"error": {"message": "secret-body"}, "usage": {"total_tokens": 7}},
                "m",
            )
        self.assertEqual(raised.exception.usage, {"total_tokens": 7})
        self.assertNotIn("secret-body", str(raised.exception))


class OpenAIResponsesTests(unittest.TestCase):
    def test_collects_output_text_and_hides_reasoning(self):
        result = decode_response(
            "openai_responses",
            {
                "model": "deepseek-response",
                "provider": "deepseek",
                "status": "completed",
                "usage": {"input_tokens": 5, "output_tokens": 3},
                "output": [
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "plan"}],
                    },
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "A"},
                            {"type": "output_text", "text": "B"},
                        ],
                    },
                ],
            },
            "requested",
        )
        self.assertEqual(result.text, "AB")
        self.assertEqual(result.model, "deepseek-response")
        self.assertEqual(result.finish_reason, "completed")
        self.assertEqual(result.reported_provider, "deepseek")
        self.assertEqual(result.usage["output_tokens"], 3)
        self.assertTrue(result.reasoning_observed)
        self.assertEqual(result.reasoning_chars, len("plan"))
        self.assertNotIn("plan", result.text)

    def test_incomplete_survives_empty_output(self):
        result = decode_response(
            "openai_responses",
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
            "m",
        )
        self.assertEqual(result.text, "")
        self.assertEqual(result.finish_reason, "incomplete")

    def test_failed_status_and_malformed_output_are_errors(self):
        with self.assertRaises(LLMResponseError) as raised:
            decode_response(
                "openai_responses",
                {"status": "failed", "output": [], "usage": {"input_tokens": 1}},
                "m",
            )
        self.assertEqual(raised.exception.usage, {"input_tokens": 1})
        bodies = (
            {"status": "completed", "output": "text"},
            {"status": "completed", "output": [{"type": "message", "content": "text"}]},
        )
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(LLMResponseError):
                decode_response("openai_responses", body, "m")


class AnthropicResponseTests(unittest.TestCase):
    def test_decodes_text_and_counts_thinking(self):
        result = decode_response(
            "anthropic_messages",
            {
                "model": "claude-test",
                "content": [
                    {"type": "thinking", "thinking": "hidden chain"},
                    {"type": "text", "text": "answer"},
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 6, "output_tokens": 2},
            },
            "requested",
        )
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.model, "claude-test")
        self.assertEqual(result.finish_reason, "end_turn")
        self.assertEqual(result.usage["output_tokens"], 2)
        self.assertTrue(result.reasoning_observed)
        self.assertEqual(result.reasoning_chars, len("hidden chain"))
        self.assertNotIn("hidden chain", result.text)
        self.assertNotIn("hidden chain", repr(result))

    def test_empty_and_truncated_content_keep_stop_reason(self):
        empty = decode_response(
            "anthropic_messages",
            {"content": [], "stop_reason": "end_turn"},
            "m",
        )
        self.assertEqual(empty.text, "")
        self.assertEqual(empty.finish_reason, "end_turn")
        truncated = decode_response(
            "anthropic_messages",
            {"content": [{"type": "text", "text": "partial"}], "stop_reason": "max_tokens"},
            "m",
        )
        self.assertEqual(truncated.text, "partial")
        self.assertEqual(truncated.finish_reason, "max_tokens")

    def test_malformed_and_error_envelopes(self):
        bodies = ({}, {"content": "text"}, {"content": [{"type": "text", "text": 1}]})
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(LLMResponseError):
                decode_response("anthropic_messages", body, "m")
        with self.assertRaises(LLMResponseError) as raised:
            decode_response(
                "anthropic_messages",
                {
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "secret-body"},
                },
                "m",
            )
        self.assertNotIn("secret-body", str(raised.exception))


class OllamaResponseTests(unittest.TestCase):
    def test_decodes_native_message_and_counters(self):
        result = decode_response(
            "ollama_chat",
            {
                "model": "glm-native",
                "message": {"content": "answer", "thinking": "hidden plan"},
                "done_reason": "stop",
                "prompt_eval_count": 9,
                "eval_count": 3,
            },
            "requested",
        )
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.model, "glm-native")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.usage, {"prompt_eval_count": 9, "eval_count": 3})
        self.assertTrue(result.reasoning_observed)
        self.assertEqual(result.reasoning_chars, len("hidden plan"))
        self.assertNotIn("hidden plan", result.text)

    def test_empty_and_length_are_results(self):
        empty = decode_response(
            "ollama_chat",
            {"message": {"content": ""}, "done_reason": "stop"},
            "m",
        )
        self.assertEqual(empty.text, "")
        self.assertEqual(empty.finish_reason, "stop")
        truncated = decode_response(
            "ollama_chat",
            {"message": {"content": "partial"}, "done_reason": "length"},
            "m",
        )
        self.assertEqual(truncated.text, "partial")
        self.assertEqual(truncated.finish_reason, "length")

    def test_malformed_and_error_envelopes(self):
        bodies = ({}, {"message": "text"}, {"message": {"content": 1}})
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(LLMResponseError):
                decode_response("ollama_chat", body, "m")
        with self.assertRaises(LLMResponseError) as raised:
            decode_response("ollama_chat", {"error": "secret-body"}, "m")
        self.assertNotIn("secret-body", str(raised.exception))


class FakeProvider:
    async def complete(self, system: str, user: str) -> LLMResult:
        return LLMResult(text=f"{system}:{user}", model="fake")


class ProviderProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_llm_provider_protocol_is_structural(self):
        provider = FakeProvider()
        self.assertIsInstance(provider, LLMProvider)
        result = await provider.complete("system", "user")
        self.assertEqual(result.text, "system:user")
        self.assertEqual(result.model, "fake")
