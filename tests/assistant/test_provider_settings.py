import json
import os
import ssl
import unittest
from unittest.mock import patch

from app.assistant.provider_settings import (
    PROFILE_FACTORIES,
    AssistantProfile,
    ProviderSettingsError,
    profile_from_env,
)


class ProviderSettingsTests(unittest.TestCase):
    CUSTOM_ENV = {
        "CUSTOM_MODEL": "custom-model",
        "CUSTOM_API_TYPE": "openai_chat",
        "CUSTOM_ENDPOINT": "https://example.test/v1/chat/completions",
    }

    def make_profile(self, provider: str = "deepseek", **values: str) -> AssistantProfile:
        env = {"ASSISTANT_PROVIDER": provider, **values}
        with patch.dict(os.environ, env, clear=True):
            return profile_from_env()

    def custom_profile(self, **values: str) -> AssistantProfile:
        return self.make_profile("custom", **{**self.CUSTOM_ENV, **values})

    def config_error(self, fragment: str, provider: str = "deepseek", **values: str) -> str:
        with self.assertRaises(ProviderSettingsError) as raised:
            self.make_profile(provider, **values)
        message = str(raised.exception)
        self.assertIn(fragment, message)
        return message

    def custom_error(self, fragment: str, **values: str) -> str:
        return self.config_error(fragment, "custom", **{**self.CUSTOM_ENV, **values})

    def test_registry_contains_seven_profiles(self):
        self.assertEqual(
            set(PROFILE_FACTORIES),
            {"deepseek", "runpod", "ollama", "cloud_ru", "gigachat", "openrouter", "custom"},
        )

    def test_unknown_provider_is_rejected_by_variable_name(self):
        message = self.config_error("ASSISTANT_PROVIDER", "unknown")
        self.assertNotIn("unknown", message)

    def test_deepseek_defaults_to_responses_with_native_json(self):
        profile = self.make_profile("deepseek", DEEPSEEK_API_KEY="key")
        self.assertEqual(profile.provider, "deepseek")
        self.assertEqual(profile.api_type, "openai_responses")
        self.assertEqual(profile.endpoint, "https://api.deepseek.com/responses")
        self.assertEqual(profile.model, "deepseek-flash")
        self.assertEqual(profile.max_tokens, 768)
        self.assertEqual(profile.read_timeout, 35.0)
        self.assertEqual(profile.params, {
            "reasoning": {"effort": "none"},
            "text": {"format": {"type": "json_object"}},
        })
        self.assertEqual(profile.headers["Authorization"], "Bearer key")
        self.assertFalse(profile.retry_json)

    def test_deepseek_chat_switch_disables_thinking_and_requests_json(self):
        profile = self.make_profile(
            "deepseek",
            DEEPSEEK_API_KEY="key",
            DEEPSEEK_API_TYPE="openai_chat",
            DEEPSEEK_MODEL="deepseek-chat",
        )
        self.assertEqual(profile.api_type, "openai_chat")
        self.assertEqual(profile.endpoint, "https://api.deepseek.com/chat/completions")
        self.assertEqual(profile.model, "deepseek-chat")
        self.assertEqual(
            profile.params,
            {"thinking": {"type": "disabled"}, "response_format": {"type": "json_object"}},
        )

    def test_deepseek_rejects_unknown_api_type(self):
        self.config_error(
            "DEEPSEEK_API_TYPE",
            "deepseek",
            DEEPSEEK_API_KEY="key",
            DEEPSEEK_API_TYPE="anthropic_messages",
        )

    def test_runpod_glm_keeps_baseline_defaults(self):
        profile = self.make_profile(
            "runpod", RUNPOD_API_KEY="key", RUNPOD_ENDPOINT_ID="endpoint"
        )
        self.assertEqual(profile.api_type, "openai_chat")
        self.assertEqual(
            profile.endpoint,
            "https://api.runpod.ai/v2/endpoint/openai/v1/chat/completions",
        )
        self.assertEqual(profile.model, "glm-5.3")
        self.assertEqual(profile.max_tokens, 1536)
        self.assertEqual(profile.read_timeout, 90.0)
        self.assertEqual(
            profile.params,
            {
                "response_format": {"type": "json_object"},
                "temperature": 1.0,
                "top_p": 0.95,
                "reasoning_effort": "low",
            },
        )

    def test_runpod_non_glm_and_thinking_overrides(self):
        qwen = self.make_profile(
            "runpod",
            RUNPOD_API_KEY="key",
            RUNPOD_ENDPOINT_ID="endpoint",
            RUNPOD_MODEL="Qwen/Qwen3-32B-AWQ",
            RUNPOD_THINKING="disabled",
        )
        self.assertEqual(qwen.max_tokens, 768)
        self.assertEqual(
            qwen.params,
            {
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

        glm = self.make_profile(
            "runpod",
            RUNPOD_API_KEY="key",
            RUNPOD_ENDPOINT_ID="endpoint",
            RUNPOD_MODEL="GLM-5.3",
            RUNPOD_THINKING="enabled",
            RUNPOD_REASONING_EFFORT="high",
        )
        self.assertEqual(glm.max_tokens, 1536)
        self.assertEqual(glm.params["response_format"], {"type": "json_object"})
        self.assertEqual(glm.params["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(glm.params["reasoning_effort"], "high")

    def test_runpod_requires_key_and_endpoint(self):
        self.config_error("RUNPOD_API_KEY", "runpod", RUNPOD_ENDPOINT_ID="endpoint")
        self.config_error("RUNPOD_ENDPOINT_ID", "runpod", RUNPOD_API_KEY="key")

    def test_ollama_responses_defaults(self):
        profile = self.make_profile("ollama", OLLAMA_API_KEY="key")
        self.assertEqual(profile.api_type, "openai_responses")
        self.assertEqual(profile.endpoint, "https://ollama.com/v1/responses")
        self.assertEqual(profile.model, "glm-5.3-flash")
        self.assertEqual(profile.max_tokens, 4096)
        self.assertEqual(profile.read_timeout, 90.0)
        self.assertEqual(profile.params, {"reasoning": {"effort": "low"}})
        self.assertTrue(profile.retry_json)
        self.assertNotIn("response_format", profile.params)

    def test_ollama_chat_and_native_protocols(self):
        chat = self.make_profile(
            "ollama", OLLAMA_API_KEY="key", OLLAMA_API_TYPE="openai_chat",
            OLLAMA_MODEL="other",
        )
        self.assertEqual(chat.endpoint, "https://ollama.com/v1/chat/completions")
        self.assertEqual(chat.model, "other")
        self.assertEqual(chat.params, {"reasoning_effort": "low"})
        self.assertNotIn("response_format", chat.params)

        native = self.make_profile(
            "ollama",
            OLLAMA_API_KEY="key",
            OLLAMA_API_TYPE="ollama_chat",
            OLLAMA_REASONING_EFFORT="medium",
        )
        self.assertEqual(native.endpoint, "https://ollama.com/api/chat")
        self.assertEqual(native.params, {"think": "medium"})
        self.assertTrue(native.retry_json)
        self.assertNotIn("response_format", native.params)

    def test_ollama_rejects_unknown_api_type_and_missing_key(self):
        self.config_error("OLLAMA_API_TYPE", "ollama", OLLAMA_API_KEY="key", OLLAMA_API_TYPE="bad")
        self.config_error("OLLAMA_API_KEY", "ollama")

    def test_cloud_ru_requires_model_without_network_lookup(self):
        profile = self.make_profile(
            "cloud_ru", CLOUD_RU_API_KEY="key", CLOUD_RU_MODEL="arbitrary-account-model"
        )
        self.assertEqual(profile.api_type, "openai_chat")
        self.assertEqual(
            profile.endpoint, "https://foundation-models.api.cloud.ru/v1/chat/completions"
        )
        self.assertEqual(profile.model, "arbitrary-account-model")
        self.assertEqual(profile.max_tokens, 768)
        self.assertEqual(profile.params, {})
        self.assertNotIn("response_format", profile.params)
        self.config_error("CLOUD_RU_MODEL", "cloud_ru", CLOUD_RU_API_KEY="key")
        self.config_error("CLOUD_RU_API_KEY", "cloud_ru", CLOUD_RU_MODEL="model")

    def test_gigachat_uses_oauth_key_and_optional_ca(self):
        profile = self.make_profile(
            "gigachat", GIGACHAT_API_KEY="key", GIGACHAT_MODEL="GigaChat"
        )
        self.assertEqual(profile.api_type, "openai_chat")
        self.assertEqual(profile.endpoint, "https://api.giga.chat/v1/chat/completions")
        self.assertEqual(profile.model, "GigaChat")
        self.assertEqual(profile.max_tokens, 768)
        self.assertEqual(profile.oauth_key, "key")
        self.assertEqual(profile.headers, {"Accept": "application/json"})
        self.assertEqual(profile.ca_file, "")
        self.assertIsNone(profile.ssl_context)
        self.config_error("GIGACHAT_MODEL", "gigachat", GIGACHAT_API_KEY="key")
        self.config_error("GIGACHAT_API_KEY", "gigachat", GIGACHAT_MODEL="model")

    def test_gigachat_validates_ca_before_use(self):
        ca_file = ssl.get_default_verify_paths().cafile
        if not ca_file or not os.path.isfile(ca_file):
            self.skipTest("no default CA bundle")
        profile = self.make_profile(
            "gigachat",
            GIGACHAT_API_KEY="key",
            GIGACHAT_MODEL="model",
            GIGACHAT_CA_FILE=ca_file,
        )
        self.assertEqual(profile.ca_file, ca_file)
        assert profile.ssl_context is not None
        self.assertEqual(profile.ssl_context.verify_mode, ssl.CERT_REQUIRED)

    def test_gigachat_invalid_ca_is_reported_safely(self):
        message = self.config_error(
            "GIGACHAT_CA_FILE",
            "gigachat",
            GIGACHAT_API_KEY="key",
            GIGACHAT_MODEL="model",
            GIGACHAT_CA_FILE="/missing/ca.pem",
        )
        self.assertNotIn("/missing/ca.pem", message)

    def test_openrouter_route_is_pinned_without_fallbacks(self):
        plain = self.make_profile(
            "openrouter", OPENROUTER_API_KEY="key", OPENROUTER_MODEL="model"
        )
        self.assertEqual(plain.endpoint, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(plain.params, {})
        self.assertNotIn("response_format", plain.params)

        routed = self.make_profile(
            "openrouter",
            OPENROUTER_API_KEY="key",
            OPENROUTER_MODEL="model",
            OPENROUTER_ROUTE="alibaba",
        )
        self.assertEqual(
            routed.params,
            {
                "provider": {
                    "only": ["alibaba"],
                    "allow_fallbacks": False,
                    "require_parameters": True,
                }
            },
        )
        self.config_error("OPENROUTER_MODEL", "openrouter", OPENROUTER_API_KEY="key")
        self.config_error("OPENROUTER_API_KEY", "openrouter", OPENROUTER_MODEL="model")

    def test_custom_requires_model_type_and_exactly_one_url(self):
        self.custom_error("CUSTOM_MODEL", CUSTOM_MODEL="")
        self.custom_error("CUSTOM_API_TYPE", CUSTOM_API_TYPE="")
        self.custom_error(
            "CUSTOM_ENDPOINT or CUSTOM_BASE_URL", CUSTOM_BASE_URL="https://example.test/v1"
        )
        self.custom_error("CUSTOM_ENDPOINT or CUSTOM_BASE_URL", CUSTOM_ENDPOINT="")
        self.custom_error("CUSTOM_API_TYPE", CUSTOM_API_TYPE="bad")

    def test_custom_exact_endpoint_keeps_its_query(self):
        endpoint = "https://example.test/v1/chat/completions?api-version=2024-01-01"
        profile = self.custom_profile(CUSTOM_ENDPOINT=endpoint)
        self.assertEqual(profile.endpoint, endpoint)

    def test_custom_url_validation(self):
        cases = (
            ("CUSTOM_ENDPOINT", "example.test/v1/chat"),
            ("CUSTOM_ENDPOINT", "ftp://example.test/v1/chat"),
            ("CUSTOM_ENDPOINT", "https://example.test/v1/chat#fragment"),
            ("CUSTOM_ENDPOINT", "https://user:secret@example.test/v1/chat"),
            ("CUSTOM_ENDPOINT", "https://example.test:bad/v1/chat"),
            ("CUSTOM_ENDPOINT", "https://example.test:99999/v1/chat"),
            ("CUSTOM_ENDPOINT", "https://exa{mple}.test/v1/chat"),
            ("CUSTOM_BASE_URL", "https://example.test/v1?token=secret"),
            ("CUSTOM_BASE_URL", "https://user:secret@example.test/v1"),
            ("CUSTOM_BASE_URL", "https://example.test:bad/v1"),
        )
        for name, url in cases:
            with self.subTest(name=name, url=url):
                if name == "CUSTOM_ENDPOINT":
                    message = self.custom_error(name, CUSTOM_ENDPOINT=url)
                else:
                    message = self.custom_error(name, CUSTOM_ENDPOINT="", CUSTOM_BASE_URL=url)
                self.assertNotIn("secret", message)

    def test_custom_base_paths_do_not_duplicate_versions(self):
        cases = (
            ("https://example.test", "openai_chat", "https://example.test/v1/chat/completions"),
            ("https://example.test/v1", "openai_chat", "https://example.test/v1/chat/completions"),
            ("https://example.test/v1/", "openai_chat", "https://example.test/v1/chat/completions"),
            (
                "https://example.test/api/v1",
                "openai_chat",
                "https://example.test/api/v1/chat/completions",
            ),
            (
                "https://example.test/custom",
                "openai_chat",
                "https://example.test/custom/v1/chat/completions",
            ),
            (
                "https://example.test/api",
                "openai_chat",
                "https://example.test/api/v1/chat/completions",
            ),
            ("https://example.test/v1", "openai_responses", "https://example.test/v1/responses"),
            (
                "https://example.test/api/v1",
                "openai_responses",
                "https://example.test/api/v1/responses",
            ),
            (
                "https://example.test/api",
                "openai_responses",
                "https://example.test/api/v1/responses",
            ),
            (
                "https://example.test",
                "anthropic_messages",
                "https://example.test/v1/messages",
            ),
            (
                "https://example.test/api/v1",
                "anthropic_messages",
                "https://example.test/api/v1/messages",
            ),
            ("https://example.test/api", "ollama_chat", "https://example.test/api/chat"),
            ("https://example.test/api/", "ollama_chat", "https://example.test/api/chat"),
        )
        for base, api_type, expected in cases:
            with self.subTest(base=base, api_type=api_type):
                profile = self.custom_profile(
                    CUSTOM_API_TYPE=api_type, CUSTOM_ENDPOINT="", CUSTOM_BASE_URL=base
                )
                self.assertEqual(profile.endpoint, expected)

    def test_custom_auth_defaults(self):
        anonymous = self.custom_profile()
        self.assertNotIn("Authorization", anonymous.headers)
        self.assertNotIn("x-api-key", anonymous.headers)

        bearer = self.custom_profile(CUSTOM_API_KEY="key")
        self.assertEqual(bearer.headers["Authorization"], "Bearer key")

        anthropic = self.custom_profile(
            CUSTOM_API_TYPE="anthropic_messages",
            CUSTOM_ENDPOINT="https://example.test/v1/messages",
            CUSTOM_API_KEY="key",
        )
        self.assertEqual(anthropic.headers["x-api-key"], "key")
        self.assertEqual(anthropic.headers["anthropic-version"], "2023-06-01")
        self.assertNotIn("Authorization", anthropic.headers)

        anonymous_anthropic = self.custom_profile(
            CUSTOM_API_TYPE="anthropic_messages",
            CUSTOM_ENDPOINT="https://example.test/v1/messages",
        )
        self.assertEqual(anonymous_anthropic.headers, {"anthropic-version": "2023-06-01"})

    def test_custom_explicit_auth_requires_matching_key(self):
        for auth_type in ("bearer", "x-api-key"):
            with self.subTest(auth_type=auth_type):
                self.custom_error(
                    "CUSTOM_API_KEY", CUSTOM_AUTH_TYPE=auth_type, CUSTOM_API_KEY=""
                )
        self.custom_error("CUSTOM_AUTH_TYPE", CUSTOM_AUTH_TYPE="basic")
        none = self.custom_profile(CUSTOM_AUTH_TYPE="none", CUSTOM_API_KEY="key")
        self.assertNotIn("Authorization", none.headers)
        self.assertNotIn("x-api-key", none.headers)
        x_api_key = self.custom_profile(CUSTOM_AUTH_TYPE="X-Api-Key", CUSTOM_API_KEY="key")
        self.assertEqual(x_api_key.headers["x-api-key"], "key")

    def test_custom_headers_are_case_insensitive_and_protected(self):
        profile = self.custom_profile(
            CUSTOM_API_KEY="key",
            CUSTOM_HEADERS_JSON=json.dumps({"X-Custom": "yes", "Accept": "application/json"}),
        )
        self.assertEqual(profile.headers["X-Custom"], "yes")
        self.assertEqual(profile.headers["Accept"], "application/json")
        self.assertEqual(profile.headers["Authorization"], "Bearer key")

        for name in ("Authorization", "AUTHORIZATION", "x-API-key", "Proxy-Authorization", "Cookie", "HOST"):
            with self.subTest(name=name):
                self.custom_error(
                    "CUSTOM_HEADERS_JSON",
                    CUSTOM_API_KEY="key",
                    CUSTOM_HEADERS_JSON=json.dumps({name: "leak"}),
                )
        self.custom_error(
            "CUSTOM_HEADERS_JSON",
            CUSTOM_HEADERS_JSON=json.dumps({"X-Test": 1}),
        )
        for headers in (
            {"Bad Name": "x"},
            {"X{Test": "x"},
            {"": "x"},
            {"X-Test": "a\r\nb"},
            {"X-Test": "a\x00b"},
            {"X-Test": "a\x7fb"},
            {"X-Test": "значение"},
        ):
            with self.subTest(headers=headers):
                self.custom_error(
                    "CUSTOM_HEADERS_JSON",
                    CUSTOM_HEADERS_JSON=json.dumps(headers),
                )
        self.custom_error("CUSTOM_HEADERS_JSON", CUSTOM_HEADERS_JSON="[]")
        self.custom_error("CUSTOM_HEADERS_JSON", CUSTOM_HEADERS_JSON="{")

    def test_json_rejects_non_finite_numbers(self):
        for raw in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": [1e309, -1e309]}'):
            with self.subTest(raw=raw):
                self.custom_error("CUSTOM_PARAMS_JSON", CUSTOM_PARAMS_JSON=raw)
                self.custom_error("CUSTOM_HEADERS_JSON", CUSTOM_HEADERS_JSON=raw)

    def test_custom_params_reject_lone_surrogate(self):
        self.custom_error("CUSTOM_PARAMS_JSON", CUSTOM_PARAMS_JSON=r'{"metadata": {"tag": "\ud800"}}')

    def test_anthropic_version_is_allowed_only_for_anthropic(self):
        profile = self.custom_profile(
            CUSTOM_API_TYPE="anthropic_messages",
            CUSTOM_ENDPOINT="https://example.test/v1/messages",
            CUSTOM_API_KEY="key",
            CUSTOM_HEADERS_JSON=json.dumps({"Anthropic-Version": "2024-01-01"}),
        )
        versions = [
            value for name, value in profile.headers.items() if name.casefold() == "anthropic-version"
        ]
        self.assertEqual(versions, ["2024-01-01"])
        self.custom_error(
            "CUSTOM_HEADERS_JSON",
            CUSTOM_HEADERS_JSON=json.dumps({"anthropic-version": "2024-01-01"}),
        )

    def test_custom_params_protect_wire_fields(self):
        params = {
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "options": {"num_ctx": 8192},
        }
        profile = self.custom_profile(CUSTOM_PARAMS_JSON=json.dumps(params))
        self.assertEqual(profile.params, params)

        for name in (
            "model",
            "messages",
            "input",
            "instructions",
            "system",
            "stream",
            "max_tokens",
            "max_output_tokens",
            "max_completion_tokens",
            "authorization",
        ):
            with self.subTest(name=name):
                self.custom_error(
                    "CUSTOM_PARAMS_JSON",
                    CUSTOM_PARAMS_JSON=json.dumps({name: "override"}),
                )
        self.custom_error("CUSTOM_PARAMS_JSON", CUSTOM_PARAMS_JSON="[]")
        self.custom_error("CUSTOM_PARAMS_JSON", CUSTOM_PARAMS_JSON="{")

    def test_custom_ollama_params_protect_num_predict(self):
        self.custom_error(
            "CUSTOM_PARAMS_JSON",
            CUSTOM_API_TYPE="ollama_chat",
            CUSTOM_ENDPOINT="https://example.test/api/chat",
            CUSTOM_PARAMS_JSON=json.dumps({"options": {"num_predict": 5}}),
        )
        self.custom_error(
            "CUSTOM_PARAMS_JSON",
            CUSTOM_API_TYPE="ollama_chat",
            CUSTOM_ENDPOINT="https://example.test/api/chat",
            CUSTOM_PARAMS_JSON=json.dumps({"options": "not-an-object"}),
        )
        profile = self.custom_profile(
            CUSTOM_API_TYPE="ollama_chat",
            CUSTOM_ENDPOINT="https://example.test/api/chat",
            CUSTOM_PARAMS_JSON=json.dumps({"options": {"num_ctx": 8192}}),
        )
        self.assertEqual(profile.params, {"options": {"num_ctx": 8192}})
        self.assertFalse(profile.retry_json)

    def test_custom_temperature_and_timeout(self):
        profile = self.custom_profile(
            CUSTOM_TEMPERATURE="0.7",
            CUSTOM_READ_TIMEOUT="12.5",
            CUSTOM_PARAMS_JSON=json.dumps({"temperature": 0.1}),
        )
        self.assertEqual(profile.params["temperature"], 0.7)
        self.assertEqual(profile.read_timeout, 12.5)
        self.assertEqual(self.custom_profile().read_timeout, 90.0)

        native = self.custom_profile(
            CUSTOM_API_TYPE="ollama_chat",
            CUSTOM_ENDPOINT="https://example.test/api/chat",
            CUSTOM_TEMPERATURE="0.7",
            CUSTOM_PARAMS_JSON=json.dumps(
                {"options": {"num_ctx": 8192, "temperature": 0.1}}
            ),
        )
        self.assertEqual(
            native.params, {"options": {"num_ctx": 8192, "temperature": 0.7}}
        )
        preserved = self.custom_profile(
            CUSTOM_API_TYPE="ollama_chat",
            CUSTOM_ENDPOINT="https://example.test/api/chat",
            CUSTOM_PARAMS_JSON=json.dumps({"options": {"num_ctx": 8192}}),
        )
        self.assertEqual(preserved.params, {"options": {"num_ctx": 8192}})

        for value in ("-0.1", "2.1", "nan", "inf", "abc"):
            with self.subTest(temperature=value):
                self.custom_error("CUSTOM_TEMPERATURE", CUSTOM_TEMPERATURE=value)
        for value in ("0", "-1", "nan", "inf", "abc"):
            with self.subTest(timeout=value):
                self.custom_error("CUSTOM_READ_TIMEOUT", CUSTOM_READ_TIMEOUT=value)

    def test_custom_budget_precedence(self):
        profile = self.custom_profile(
            CUSTOM_MAX_OUTPUT_TOKENS="512", ASSISTANT_MAX_OUTPUT_TOKENS="1024"
        )
        self.assertEqual(profile.max_tokens, 512)
        profile = self.custom_profile(ASSISTANT_MAX_OUTPUT_TOKENS="1024")
        self.assertEqual(profile.max_tokens, 1024)
        profile = self.custom_profile()
        self.assertEqual(profile.max_tokens, 768)
        profile = self.custom_profile(
            CUSTOM_MAX_OUTPUT_TOKENS="512", ASSISTANT_MAX_OUTPUT_TOKENS="invalid"
        )
        self.assertEqual(profile.max_tokens, 512)
        self.assertEqual(
            self.custom_profile(CUSTOM_MAX_OUTPUT_TOKENS="100").max_tokens, 100
        )
        self.assertEqual(
            self.custom_profile(CUSTOM_MAX_OUTPUT_TOKENS="5000").max_tokens, 5000
        )
        for value in ("0", "-1", "abc", "512.0"):
            with self.subTest(value=value):
                self.custom_error("CUSTOM_MAX_OUTPUT_TOKENS", CUSTOM_MAX_OUTPUT_TOKENS=value)

    def test_global_budget_validation(self):
        for value in ("128", "4097", "-1", "abc", "512.0"):
            with self.subTest(value=value):
                self.config_error(
                    "ASSISTANT_MAX_OUTPUT_TOKENS", "deepseek",
                    DEEPSEEK_API_KEY="key", ASSISTANT_MAX_OUTPUT_TOKENS=value,
                )
        for value, expected in (("0", 768), ("256", 256), ("4096", 4096)):
            with self.subTest(value=value):
                profile = self.make_profile(
                    "deepseek",
                    DEEPSEEK_API_KEY="key",
                    ASSISTANT_MAX_OUTPUT_TOKENS=value,
                )
                self.assertEqual(profile.max_tokens, expected)

    def test_provider_budgets(self):
        self.assertEqual(
            self.make_profile(
                "runpod", RUNPOD_API_KEY="key", RUNPOD_ENDPOINT_ID="endpoint"
            ).max_tokens,
            1536,
        )
        self.assertEqual(
            self.make_profile(
                "runpod",
                RUNPOD_API_KEY="key",
                RUNPOD_ENDPOINT_ID="endpoint",
                RUNPOD_MODEL="Qwen/Qwen3-32B-AWQ",
            ).max_tokens,
            768,
        )
        self.assertEqual(
            self.make_profile("ollama", OLLAMA_API_KEY="key").max_tokens, 4096
        )
        for provider, values in (
            ("cloud_ru", {"CLOUD_RU_API_KEY": "key", "CLOUD_RU_MODEL": "model"}),
            ("gigachat", {"GIGACHAT_API_KEY": "key", "GIGACHAT_MODEL": "model"}),
            ("openrouter", {"OPENROUTER_API_KEY": "key", "OPENROUTER_MODEL": "model"}),
        ):
            with self.subTest(provider=provider):
                self.assertEqual(self.make_profile(provider, **values).max_tokens, 768)
        self.assertEqual(
            self.make_profile(
                "ollama", OLLAMA_API_KEY="key", ASSISTANT_MAX_OUTPUT_TOKENS="512"
            ).max_tokens,
            512,
        )

    def test_only_selected_profile_is_validated(self):
        profile = self.make_profile(
            "deepseek",
            DEEPSEEK_API_KEY="key",
            CUSTOM_API_TYPE="bad",
            CUSTOM_ENDPOINT="not a url",
            CUSTOM_PARAMS_JSON="{",
            OLLAMA_API_TYPE="bad",
            GIGACHAT_CA_FILE="/missing/ca.pem",
            CLOUD_RU_MODEL="",
        )
        self.assertEqual(profile.provider, "deepseek")
        custom = self.custom_profile(
            CUSTOM_MAX_OUTPUT_TOKENS="512",
            DEEPSEEK_API_KEY="",
            DEEPSEEK_API_TYPE="bad",
            OLLAMA_API_TYPE="bad",
            ASSISTANT_MAX_OUTPUT_TOKENS="invalid",
        )
        self.assertEqual(custom.provider, "custom")
        ollama = self.make_profile(
            "ollama",
            OLLAMA_API_KEY="key",
            DEEPSEEK_API_KEY="",
            CLOUD_RU_MODEL="",
            GIGACHAT_MODEL="",
        )
        self.assertEqual(ollama.provider, "ollama")

    def test_builtin_profiles_use_bearer_keys(self):
        cases = (
            ("deepseek", {"DEEPSEEK_API_KEY": "key"}),
            ("runpod", {"RUNPOD_API_KEY": "key", "RUNPOD_ENDPOINT_ID": "endpoint"}),
            ("ollama", {"OLLAMA_API_KEY": "key"}),
            ("cloud_ru", {"CLOUD_RU_API_KEY": "key", "CLOUD_RU_MODEL": "model"}),
            ("openrouter", {"OPENROUTER_API_KEY": "key", "OPENROUTER_MODEL": "model"}),
        )
        for provider, values in cases:
            with self.subTest(provider=provider):
                self.assertEqual(
                    self.make_profile(provider, **values).headers["Authorization"],
                    "Bearer key",
                )

    def test_default_provider_is_deepseek(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "key"}, clear=True):
            profile = profile_from_env()
        self.assertEqual(profile.provider, "deepseek")

    def test_secrets_are_absent_from_repr_and_errors(self):
        deepseek = self.make_profile("deepseek", DEEPSEEK_API_KEY="top-secret")
        self.assertNotIn("top-secret", repr(deepseek))
        self.assertNotIn("Authorization", repr(deepseek))
        gigachat = self.make_profile(
            "gigachat", GIGACHAT_API_KEY="oauth-secret", GIGACHAT_MODEL="model"
        )
        self.assertNotIn("oauth-secret", repr(gigachat))
        custom = self.custom_profile(
            CUSTOM_API_KEY="custom-secret",
            CUSTOM_ENDPOINT=(
                "https://example.test/v1/chat/completions?token=endpoint-secret"
            ),
            CUSTOM_PARAMS_JSON=json.dumps({"metadata": "param-secret"}),
        )
        text = repr(custom)
        self.assertNotIn("custom-secret", text)
        self.assertNotIn("endpoint-secret", text)
        self.assertNotIn("param-secret", text)
        message = self.custom_error(
            "CUSTOM_HEADERS_JSON",
            CUSTOM_API_KEY="key",
            CUSTOM_HEADERS_JSON=json.dumps({"Authorization": "Bearer custom-secret"}),
        )
        self.assertNotIn("custom-secret", message)
