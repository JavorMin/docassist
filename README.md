<div align="center">

<picture><img src="docs/banner.svg" width="100%" alt="docassist. Ask a question. Get the answer, the page, and the exact text."></picture>

**Ask a question about your company documents. Get an answer with the source page and the exact text in a highlight.**

[![ci](https://img.shields.io/github/actions/workflow/status/JavorMin/docassist/ci.yml?branch=main&label=ci&style=flat-square&labelColor=37353E)](https://github.com/JavorMin/docassist/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-715A5A?style=flat-square&labelColor=37353E)
![React 19](https://img.shields.io/badge/React-19-715A5A?style=flat-square&labelColor=37353E)
![License AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-715A5A?style=flat-square&labelColor=37353E)

![The docassist window: a question, an answer with two citations, and the source page with the cited text in a highlight](docs/screenshot.jpg)

</div>

> [!IMPORTANT]
> **This build operates in offline mode.** A local program replaces Claude and copies paragraphs from the documents.
> The search, the citations and the page highlights are real.
> The Claude adapter is complete, but its tests use a simulated API. It did not call the live API.

## Contents

<table>
<tr>
<td align="center" width="20%"><a href="#1-purpose"><img src="docs/icons/find.svg" width="44" alt=""><br>Purpose</a></td>
<td align="center" width="20%"><a href="#2-how-the-pipeline-operates"><img src="docs/icons/split.svg" width="44" alt=""><br>How the pipeline operates</a></td>
<td align="center" width="20%"><a href="#3-test-results"><img src="docs/icons/target.svg" width="44" alt=""><br>Test results</a></td>
<td align="center" width="20%"><a href="#4-start-the-system"><img src="docs/icons/terminal.svg" width="44" alt=""><br>Start the system</a></td>
<td align="center" width="20%"><a href="#5-use-the-system"><img src="docs/icons/ask.svg" width="44" alt=""><br>Use the system</a></td>
</tr>
<tr>
<td align="center" width="20%"><a href="#6-connect-claude"><img src="docs/icons/plug.svg" width="44" alt=""><br>Connect Claude</a></td>
<td align="center" width="20%"><a href="#7-do-the-tests"><img src="docs/icons/flask.svg" width="44" alt=""><br>Do the tests</a></td>
<td align="center" width="20%"><a href="#8-api"><img src="docs/icons/braces.svg" width="44" alt=""><br>API</a></td>
<td align="center" width="20%"><a href="#9-limits"><img src="docs/icons/nopage.svg" width="44" alt=""><br>Limits</a></td>
<td align="center" width="20%"><a href="#10-files-and-documents"><img src="docs/icons/cabinet.svg" width="44" alt=""><br>Files and documents</a></td>
</tr>
</table>

<picture><img src="docs/divider.svg" width="100%" alt=""></picture>

## <picture><img src="docs/icons/find.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;1. Purpose

A language model can give a wrong answer that looks correct. A person cannot find the error quickly without the source.

docassist solves this problem in two ways:

- Each citation opens the source page and shows the cited text in a highlight.
- If the documents do not contain the answer, the system tells you. It does not make an estimate.

The demo data is 14 documents with 542 pages. All documents are synthetic. They describe a fictional company, Acme Supplies Ltd.

## <picture><img src="docs/icons/split.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;2. How the pipeline operates

![Pipeline diagram: the system checks, parses and indexes files. A question searches the index. A gate stops weak matches before the AI step.](docs/architecture.svg)

### Add documents

| Step | File | Function |
|---|---|---|
| 1. File check | `app/index.py` | Examines the type, the size and the encryption. Rejects a file that is already in the index. |
| 2. Parse | `app/parse.py` | Reads the text and the position of each character. Removes headers and footers. |
| 3. Split | `app/chunk.py` | Makes chunks of 1,600 characters with an overlap of 200. A chunk stays on one page. |
| 4. Embed | `app/embed.py` | Changes each chunk into a vector with `multilingual-e5-small`. This step uses the CPU. |
| 5. Store | `app/index.py` | Puts the vectors in Qdrant and the text in SQLite FTS5. |

### Ask a question

| Step | File | Function |
|---|---|---|
| 1. Search | `app/retrieve.py` | Does a vector search and a keyword search. Reciprocal rank fusion (RRF) joins the two lists. |
| 2. Evidence gate | `app/retrieve.py` | Compares the best match with the limit of 0.82. If the match is too weak, the system does not call the model. |
| 3. Answer | `app/answer.py` | Sends the best 8 chunks to Claude with the Citations API. |
| 4. Map | `app/answer.py` | Compares each cited text with the stored chunk. Then it finds the page and the character positions. |
| 5. Highlight | `app/render.py` | Draws the page as an image with a highlight on the cited text. |

## <picture><img src="docs/icons/target.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;3. Test results

Date of the test: 2026-12-13. The test used a clean copy of this repository and the offline mode.

| Check | Result |
|---|---|
| Automatic tests | 38 of 38 pass |
| Documents in the index | 14 documents, 542 pages, 1,623 chunks, 93 seconds |
| Correct page in the best 8 chunks (recall@8) | 100% |
| Answers that cite a correct page | 100% |
| Citation page precision | 91% |
| Answers with the correct key fact (offline program) | 94% (45 of 48) |
| Questions with no answer in the documents | 7 of 7 refused |
| Incorrect refusals | 0 |
| Search time | 15 ms median, 18 ms at the 95th percentile |
| Browser check | Question, citation and page highlight operate correctly |

The evaluation set has 55 questions. The evidence gate stopped 6 of the 7 questions that have no answer. The answer step refused the last one.

> [!NOTE]
> The synthetic documents are easy to search. Thus these results show that the pipeline operates. They do not predict the results with real documents.

<picture><img src="docs/divider.svg" width="100%" alt=""></picture>

## <picture><img src="docs/icons/terminal.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;4. Start the system

You must have [uv](https://docs.astral.sh/uv/) and Node 20.19 or a later version.

1. Copy the repository.

   ```bash
   git clone https://github.com/JavorMin/docassist.git
   cd docassist
   ```

2. Install the Python packages.

   ```bash
   uv sync
   ```

3. Build the user interface.

   ```bash
   npm --prefix web ci
   npm --prefix web run build
   ```

4. Add the demo documents to the index. The first start downloads a model of 470 MB.

   ```bash
   uv run python -m app.index ingest corpus
   ```

5. Start the server.

   ```bash
   uv run uvicorn app.main:app --host 127.0.0.1 --port 8101
   ```

6. Open <http://127.0.0.1:8101> in a browser.

## <picture><img src="docs/icons/ask.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;5. Use the system

1. Click the example question **What is the refund policy?**
2. Read the answer.
3. Click citation number **1**. The right panel shows page 4 with the source text in a highlight.
4. Click **show retrieval** to see the chunks and their scores.
5. Ask a question about a different subject. The system tells you that the documents do not contain the answer.

To add your documents, drop PDF, MD or TXT files on the left panel.

## <picture><img src="docs/icons/plug.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;6. Connect Claude

> [!CAUTION]
> Claude calls cost money. The estimate is $0.02 to $0.04 for each question. This value is not a measurement.

1. Copy `.env.example` to `.env`.
2. Write your key in `ANTHROPIC_API_KEY`.
3. Start the server again. The offline banner goes away.

Before you put the system on a public address, set `DEMO_GUARD=true`. This setting limits the requests and the daily cost.

`.env.example` gives a description of each setting.

## <picture><img src="docs/icons/flask.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;7. Do the tests

| Task | Command |
|---|---|
| Do all automatic tests | `uv run pytest` |
| Measure the quality | `uv run python eval/run_eval.py --mode hybrid` |
| Compare 3 search modes and 3 chunk sizes | `uv run python eval/run_eval.py --ablation` |
| Calibrate the evidence gate | `uv run python eval/run_eval.py --calibrate` |
| Add a Claude judge (a key is necessary) | `uv run python eval/run_eval.py --judge` |
| Search from the terminal | `uv run python -m app.retrieve "refund policy"` |

In the comparison, all 9 configurations found the correct page. Thus the selection uses cost and time. The hybrid mode without a reranker took 17 ms. The reranker took 665 ms.

## <picture><img src="docs/icons/braces.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;8. API

| Method | Path | Function |
|---|---|---|
| POST | `/api/documents` | Adds one or more files. The answer is 202, 400, 413 or 415. |
| GET | `/api/documents`, `/api/documents/{id}` | Gives the status, the progress and the page count. |
| DELETE | `/api/documents/{id}` | Removes the rows, the vectors and the files. |
| POST | `/api/documents/{id}/retry` | Starts a failed document again. |
| GET | `/api/documents/{id}/pages/{n}/image?citation_id=` | Gives the page image with the highlight. |
| POST | `/api/chat` | Sends the answer as a stream of events (SSE). |
| POST | `/api/query` | Sends the same answer as one JSON object. |
| GET | `/api/conversations/{id}` | Gives the messages and their citations. |
| GET | `/health` | Gives the mode, the model and the document count. |

```bash
curl -X POST http://127.0.0.1:8101/api/query \
  -H "content-type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

Each answer contains `mode`, `citations` (document, page, quote, character positions), `retrieved` (chunks and scores), `timings_ms` and `cost_usd`.

## <picture><img src="docs/icons/nopage.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;9. Limits

- **The live Claude path has no real test.** The tests use a simulated API.
- The offline program gives an incomplete answer to 3 of the 48 questions. These questions have two parts.
- The limit of 0.82 comes from the same 55 questions that measure the result. Calibrate it again for your documents.
- A program made the 55 test questions. A person did not examine them.
- There is no OCR. The system shows a mark on each page that has no text layer.
- MD and TXT files must contain Latin-1 characters only. PDF files do not have this limit.
- The local Qdrant mode lets only one process use a data folder.
- There is no hosted demo.

## <picture><img src="docs/icons/cabinet.svg" width="36" align="absmiddle" alt=""></picture>&nbsp;10. Files and documents

```text
app/      server, parse, chunk, embed, search, answer, render
corpus/   demo documents and the program that makes them
eval/     test questions, evaluation program, results
web/      React user interface
tests/    automatic tests
docs/     banner, icons, diagram, screenshot, presentation
```

- [Presentation (PDF)](docs/presentation.pdf): a short description of the project with pictures.
- [DECISIONS.md](DECISIONS.md): each technical decision, the options and the data.

**Related project:** [evalbench](https://github.com/JavorMin/evalbench) does tests on docassist through `/api/query`.

<picture><img src="docs/divider.svg" width="100%" alt=""></picture>

**Language:** This file follows the writing rules of ASD-STE100 Simplified Technical English. It has no formal STE certification.

**License:** [AGPL-3.0](LICENSE), because PyMuPDF uses this license.
