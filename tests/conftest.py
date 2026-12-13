import json
import shutil
from pathlib import Path

import pytest

from app import index
from app.answer import OfflineLLM

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
# A slice of the demo corpus: enough for refund (pp. 4 + 12), conflicts, injection and a Markdown file.
SUBSET = [
    "acme_customer_service_handbook_2025.pdf",
    "acme_travel_expenses_policy_2025.pdf",
    "acme_travel_expenses_policy_2021.pdf",
    "acme_supplier_newsletter_q3_2025.pdf",
    "acme_trade_counter_faq.md",
]


def golden() -> list[dict]:
    return [json.loads(line) for line in (ROOT / "eval" / "golden.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="session")
def store(tmp_path_factory):
    """Read-mostly store with the corpus subset ingested (real parse, chunk, embed, Qdrant, FTS5)."""
    src = tmp_path_factory.mktemp("subset")
    for name in SUBSET:
        shutil.copy(CORPUS / name, src / name)
    s = index.Store(tmp_path_factory.mktemp("store"))
    docs = index.ingest_folder(s, src)
    assert all(d["status"] == "ready" for d in docs), docs
    yield s
    s.close()


@pytest.fixture()
def empty_store(tmp_path):
    s = index.Store(tmp_path / "data")
    yield s
    s.close()


@pytest.fixture(scope="session")
def offline(store):
    return OfflineLLM(store)
