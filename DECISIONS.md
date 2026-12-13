# DECISIONS

"The plan" in this file is the build specification that was written before the code. Each open decision used the default from the plan.
Numbers come from `eval/run_eval.py` on the synthetic corpus (55 golden cases, 542 pages) unless marked otherwise.
**No Anthropic key existed on the build machine.** Every answer-quality number below therefore comes from the
offline extractive stand-in, not from Claude (see D-09).

Each entry: date / options / evidence / decision / what would change it.

---

## D-01 Chunk size and overlap: 1,600 characters, 200 overlap, chunks never cross a page
- **Date:** 2026-12-11
- **Options:** 800 / 1,600 / 2,400 characters (the plan's ablation).
- **Evidence:**
  - Chunk counts: 800 gives 4,093 chunks (avg 607 characters); 1,600 gives 1,623 (avg 1,304); 2,400 gives 1,082 (avg 1,882).
  - Embedder tokens at 1,600: mean 276, max 383, against a cap of 480 (e5 allows 512, minus the prefix and a margin).
  - Ablation (README): recall@8 = 1.0 and MRR = 1.0 at every size. Dense recall@3 is 0.99 at 800 and 1,600 and 1.0 at 2,400.
    The synthetic corpus is too easy to separate the sizes.
- **Decision:** 1,600, the plan default.
  - Retrieval is tied across sizes.
  - 1,600 needs 2.5× fewer vectors than 800.
  - It sends a third less context per question than 2,400 (8 chunks × ~330 tokens).
- **Chunks never cross pages.** Every citation then maps to exactly one page and one character span, and the invariant
  `chunk.text == page.text[char_start:char_end]` holds. It is tested over the whole corpus.
  - Cost: a sentence broken by a page break lands in two chunks.
- **What would change it:** a real corpus where the ablation separates the sizes, or long tables and lists that 1,600 cuts in half.

## D-02 Embedding model and runtime: `intfloat/multilingual-e5-small` on fastembed (ONNX Runtime, CPU)
- **Date:** 2026-12-11
- **Options:**
  - (a) sentence-transformers + PyTorch.
  - (b) fastembed (ONNX Runtime).
  - (c) a hosted embeddings API, which needs a key and sends documents off-machine.
- **Evidence (install size, measured 2026-12-11):**
  - The `onnxruntime` 1.32.0 win_amd64 wheel is 17 MB. The whole project `.venv` is 351 MB.
  - `torch` 2.15.0 is 127 MB on win_amd64 and 539 MB on manylinux x86_64. On Linux its PyPI metadata also requires
    NVIDIA CUDA packages (`nvidia-cudnn-cu13`, `nvidia-nccl-cu13`, ...), several GB in total, unless the CPU index is configured.
  - The deployment target is a CPU box (plan section 17).
- **Evidence (model):**
  - The e5-small ONNX file is 470 MB on disk. It is fp32, and most of that is the 250k-token multilingual vocabulary.
  - 384 dimensions, MIT licence.
  - About 35 chunks/s on this laptop CPU. Ingesting the full corpus takes about 62 s.
  - e5 requires `query: ` / `passage: ` prefixes. fastembed does not add them for custom models, so `app/embed.py` adds them.
- **Decision:** (b). Multilingual keeps decision D1 open (Bulgarian questions over English text).
- **What would change it:** GPU hosting, or a measured recall gain from a larger model (e5-base / bge-m3) on real documents.

## D-03 Vector DB: Qdrant in local (embedded) mode
- **Date:** 2026-12-11
- **Options:** numpy brute force; Qdrant local; Qdrant server or Cloud; pgvector (PostgreSQL is not installed and is not allowed here).
- **Evidence:**
  - Dense search p50 is about 8-16 ms over 1,623 vectors.
  - Honest note from the plan: at this size, a numpy dot product would be just as fast.
- **Decision:** `qdrant-client` 1.20.1 with `QdrantClient(path=data/qdrant)`.
  - Moving to Qdrant Cloud means changing that one constructor to `QdrantClient(url=..., api_key=...)`.
    `QDRANT_URL` is not wired up yet, because no deployment was in scope.
  - Local mode locks its folder, so each process needs its own data directory. The eval keeps separate indexes
    under `eval/.index/cs<size>/` for that reason.
- **What would change it:** multiple server processes (needs a Qdrant server), or more than about 1M chunks.

## D-04 Dense vs hybrid: hybrid (dense + SQLite FTS5 BM25, Reciprocal Rank Fusion k=60)
- **Date:** 2026-12-11
- **Evidence:**
  - Ablation: hybrid ties dense on recall@8 and MRR, and wins recall@3 (1.0 vs 0.99 at 800 and 1,600).
  - It costs about 4 ms more per query (single-run latencies, noisy).
  - Keyword search catches exact strings (product codes such as `ACME-DESK-120`, policy numbers, amounts) that a small embedder blurs.
    This is the textbook reason; this corpus does not measure it separately.
- **Decision:** `RETRIEVAL_MODE=hybrid`.
- **What would change it:** a harder golden set where hybrid measurably loses.

## D-05 Reranker: no (available as `mode=hybrid_rerank`, off by default)
- **Date:** 2026-12-11
- **Options and speed (CPU, 20 query-chunk pairs, measured):**
  - `Xenova/ms-marco-MiniLM-L-6-v2` (English): loads in 4.8 s; 1.1 s per 20 pairs.
  - `BAAI/bge-reranker-v2-m3-int8` (multilingual, 0.57 GB): loads in 13.4 s; 7.3 s per 20 pairs.
  - The jina multilingual reranker is CC-BY-NC, which rules it out.
- **Evidence:**
  - In the ablation, hybrid_rerank (MiniLM, top 20 reranked, top 8 kept) gives no gain on any metric.
  - It raises retrieval p50 from about 15 ms to 530-880 ms.
- **Decision:** no reranker by default.
  - When enabled, the reranker keeps `top_k=8`, so the modes stay comparable.
  - The multilingual option is too slow on CPU.
- **What would change it:** recall@8 below about 0.9 on real documents, or a GPU.

## D-06 Citation mechanism: Claude Citations API, one plain-text document block per retrieved chunk
- **Date:** 2026-12-11
- **Options:**
  - (a) Claude Citations: `char_location` comes back with document index, character span and cited text.
  - (b) Ask the model for `[n]` markers and quotes in its text. These cannot be verified and can be invented.
  - (c) Locate quotes afterwards with PDF text search. This breaks on hyphenation and line wraps.
- **Decision:** (a). Citations are mapped to page offsets as follows:
  - Each chunk is sent as `{"type":"document","source":{"type":"text","media_type":"text/plain","data":chunk},
    "title":"<file> p.<n>","context":"<section path>","citations":{"enabled":true}}`.
  - A `citations_delta` gives `document_index` plus `start_char_index`/`end_char_index` (0-based, end exclusive).
    That maps to the chunk, then to the page offset (`chunk.char_start + start`), then to per-character boxes, then to one rectangle per line.
  - Each citation is stored with `verified = cited_text is a substring of the chunk`. If it is not, the quote is re-found inside the chunk.
  - Citations cannot be combined with structured outputs, so the answer is free text. The follow-up rewrite is a separate structured call.
- **Highlights:** rectangles come from the stored offsets, not from search. `page.search_for` (whole quote, then first and
  last 60 characters) is only a fallback for when a page's rebuilt text does not match the stored text.
- **Evidence:**
  - `tests/test_claude_adapter.py` feeds a stubbed SSE stream (thinking, cited text, `citations_delta`, uncited text) through
    the real SDK (`anthropic` 2.20.0, httpx MockTransport). The citations resolve to pages 4 and 12.
  - Live Claude was **not** called: there was no key.
- **What would change it:** the live API returning citation shapes other than the documented ones. Run the stub test
  against a recorded live stream once a key exists.

## D-07 Abstention: dense gate 0.82, plus a not-found instruction to Claude (offline: a coverage threshold of 0.3)
- **Date:** 2026-12-11
- **Mechanism:** two layers.
  1. **Gate before the LLM.** If the best dense cosine is below `ABSTAIN_THRESHOLD`, reply "I could not find this in the
     uploaded documents." with the closest sections, and do not call the LLM. A test checks the LLM is never called.
  2. **Claude** is told to reply exactly that sentence when the documents do not contain the answer.
     The **offline stand-in** instead abstains when its best paragraph covers less than 30% of the question's IDF-weighted terms.
- **Evidence:** `eval/run_eval.py --calibrate`, hybrid, chunk size 1,600, gate disabled.
  - **Best dense cosine:**
    - Answerable minimum: 0.8326.
    - Unanswerable: 0.7663, 0.7975, 0.8019, 0.8129, 0.8168, 0.8183, 0.8362.
    - A gate at 0.82 refuses 6 of 7 unanswerable and 0 of 48 answerable.
  - **Stand-in coverage:**
    - Answerable minimum: 0.325.
    - Unanswerable: 0.0 to 0.244, except "dogs in the office" at 0.407, which the gate already catches.
  - **Result:** 7/7 unanswerable refused, 0% false refusals.
  - An earlier joint-coverage rule (adding up unrelated paragraphs) let "pet insurance" through on the test subset.
    It was replaced by best-single-paragraph coverage.
- **Caveats:**
  - The margin is thin (0.8326 against 0.82). e5 cosines are compressed into roughly 0.75-0.90.
  - The threshold was calibrated on the same 55 questions it is scored on.
  - Recalibrate on real documents with `--calibrate`. The value is `ABSTAIN_THRESHOLD` in `.env`.
- **What would change it:** any false refusal on real use. Lower the gate and rely on Claude's own not-found answer.

## D-08 Model tier and effort: `claude-opus-5-5`, effort `medium` (answers) / `low` (follow-up rewrite)
- **Date:** 2026-12-11
- **Request settings:** model id in one config value (`CLAUDE_MODEL`).
  - Streaming, with `max_tokens=16000`.
  - Opus 5.5 always thinks, so no `thinking` parameter and no temperature/top_p/top_k (they return 400).
  - Effort is set explicitly, because the 5.5 default is `medium`.
  - Server-side refusal fallback: `betas=["server-side-fallback-2026-07-01"]` with `fallbacks="default"`.
  - Every response checks `stop_reason`: `refusal` throws away the partial answer; `max_tokens` adds a truncation note.
- **Cost:** $4 / $20 per million tokens in/out (cached price table, 2026-11-03).
  - **Not measured: no key.** Estimate: about 3-4k input tokens (8 chunks plus the prompt) and a few hundred output tokens,
    roughly $0.02-0.04 per question.
  - `run_eval.py` prints measured tokens and cost per question once a key is set.
- **Decision:** the plan default (D5). No cheaper tier was compared, because that comparison needs a key.
- **What would change it:** the golden-set comparison against `claude-sonnet-5-5` at effort low/medium that the plan asks for before any downgrade.

## D-09 No key on the build machine: LLM adapter with an offline stand-in
- **Date:** 2026-12-11
- **Design:** `app/answer.py` has `ClaudeLLM` (real) and `OfflineLLM` (deterministic, extractive).
  - Selection: `LLM_MODE=auto` picks Claude when `ANTHROPIC_API_KEY` is set. `LLM_MODE=claude` forces it (for `ant auth login`).
  - Every API response carries `mode`. The UI shows an **OFFLINE MODE** banner and an "offline stand-in, not Claude" tag on each answer.
- **The stand-in** quotes up to 3 whole paragraphs from the retrieved chunks.
  - Paragraphs are chosen by IDF-weighted question-term coverage, with a greedy cover for multi-part questions.
  - It skips paragraphs that look like injected instructions.
  - Its citations are real page and character spans, so highlights, the API and the UI are exercised end to end.
- **Evidence:** its key-fact score (0.938) is a test of retrieval plus extraction. **It says nothing about Claude's answer quality.**
- **What would change it:** a key. No code changes are needed.

## D-10 Corpus: synthetic, deterministic, with planted facts (decision D2(a))
- **Date:** 2026-12-11
- **Corpus:** `corpus/generate.py` builds a fictional company, "Acme Supplies Ltd": 12 PDFs (540 pages) plus a Markdown and a TXT file (542 pages in all).
  - Runs are byte-identical.
  - The filler text has no digits, so every number in the body text comes from a planted fact.
  - The refund policy is on page 4 of the customer service handbook (30 days) and restated with an exception on page 12 (digital products, 14 days).
  - There are two versions of the travel policy (2021 and 2025, five conflicting values).
  - A newsletter contains a prompt-injection paragraph.
- **Golden set:** 55 cases (35 single-passage, 8 multi-passage, 5 conflict, 7 unanswerable), generated with the corpus.
- **Deviation:** the plan asks for golden cases "written or at least verified by a human". These are machine-generated.
  `tests/test_corpus.py` verifies them automatically: every key fact is on its gold page, and no unanswerable topic word appears anywhere.
  No human has reviewed them.
- **Change log:** the unanswerable case "Does Acme accept payment in Bitcoin?" became "Are employees allowed to bring
  their dogs to the office?". The FAQ's payment paragraph made the Bitcoin question arguably answerable.
- **Consequence:** the corpus is easy. Retrieval metrics saturate (recall@8 = 1.0 everywhere), so the ablation cannot
  separate the configurations. See the README limitations.

## D-11 PDF library: PyMuPDF (AGPL-3.0), decision D4 default
- **Date:** 2026-12-11
- **Why:** PyMuPDF gives per-character boxes (`rawdict`), page rendering, PDF writing and text search in one package.
- **Obligation:** AGPL obliges a public deployment to offer its source, or to buy Artifex's commercial licence.
- **What would change it:** a closed-source deployment. Swap in pypdfium2 (rendering, Apache/BSD) plus pdfplumber (character boxes, MIT).

## D-12 Markdown and TXT are converted to PDF at upload
- **Date:** 2026-12-11
- **Why:** every document gets pages, page images and highlights through one code path. Pages are about 3,000 characters; `#` lines become headings.
- **Limitation:** base-14 Helvetica can only draw Latin-1.
  - Common typography is mapped to Latin-1 (curly quotes become straight quotes, dashes become `-`, `…` becomes `...`, `€` becomes `EUR`).
  - Text files with other scripts (Cyrillic, Greek, CJK) are **rejected with a 400** rather than silently rendered as `?`.
    PDFs in any script work.
- **What would change it:** Bulgarian text files (D1). Embed a Unicode font, for example Noto from `pymupdf-fonts`.

## D-13 Public-demo guard: built, off by default
- **Date:** 2026-12-11
- **Design:** `DEMO_GUARD=true` turns on a per-IP hourly limit (20) and a daily spend cap ($2, summed from `retrieval_logs.cost_usd`) on `/api/chat` and `/api/query`. Both return 429.
- **Why off by default:** locally, it would throttle the eval and evalbench, which call `/api/query` in bulk. Tested in `tests/test_hardening.py`.

## D-14 Out of scope by instruction
Deployment, the demo video and the GIF, and anything that needs GitHub. The plan's P8 DONE WHEN ("a stranger can open the URL") is therefore not met.
