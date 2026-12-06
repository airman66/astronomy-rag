"""Pinned encoder configuration shared by the model service, index builder and API."""

import hashlib
import json

ENCODING = {
    "model": "BAAI/bge-m3",
    "revision": "5617a9f61b028005a4858fdac845db406aefb181",
    "weights_sha256": "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
    "dtype": "float32",
    "pooling": "cls",
    "max_tokens": 8192,
    "dimension": 1024,
    "normalization": "L2",
    "torch": "2.15.0",
    "transformers": "5.26.0",
}
ENCODING_SHA256 = hashlib.sha256(json.dumps(ENCODING, sort_keys=True).encode()).hexdigest()
BGE_URL = "http://bge:8080"
RERANKER = "BAAI/bge-reranker-v2-m3"
RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
