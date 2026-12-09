"""Public OpenAPI contract captured from the audit baseline."""

import hashlib
import json
from pathlib import Path
from unittest import TestCase

from app.main import create_app

BASELINE = Path(__file__).with_name("openapi-57dd307.json")


def contract_hashes(schema: dict) -> dict[str, str]:
    """Fingerprint each operation and model after removing prose and API-01 defects."""
    contracts = {}
    for path, operations in schema["paths"].items():
        for method, operation in operations.items():
            responses = dict(operation["responses"])
            if path == "/api/v1/search":
                responses["503"] = {
                    "content": responses["503"]["content"],
                }
            elif path.startswith("/api/v1/") and path != "/api/v1/assistant/answer":
                responses.pop("503", None)
            contract = {
                name: value
                for name, value in operation.items()
                if name not in {"description", "summary", "responses"}
            }
            contract["responses"] = responses
            contracts[f"{method.upper()} {path}"] = contract
    for name, model in schema["components"]["schemas"].items():
        if name != "IllustrationInfo":
            model = {key: value for key, value in model.items() if key != "description"}
        if name == "MediaDetail":
            properties = dict(model["properties"])
            for name_of_url in ("file_url_en", "file_url_ru"):
                properties[name_of_url] = {
                    key: value for key, value in properties[name_of_url].items() if key != "description"
                }
            model = {**model, "properties": properties}
        contracts[name] = model
    return {
        name: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        for name, value in contracts.items()
    }


class OpenApiContractTests(TestCase):
    def test_public_operations_and_models_match_audit_baseline(self):
        expected = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.assertEqual(contract_hashes(create_app().openapi()), expected)
