"""Evaluate retrieval, citations, answers and abstention on eval/golden.jsonl.

    uv run python eval/run_eval.py --mode hybrid                 # one config, prints table, writes eval/results/*.json
    uv run python eval/run_eval.py --ablation                     # dense|hybrid|hybrid_rerank x chunk 800|1600|2400
    uv run python eval/run_eval.py --mode hybrid --calibrate      # gate off; prints threshold calibration
    uv run python eval/run_eval.py --mode hybrid --judge          # + LLM judge (needs ANTHROPIC_API_KEY)

Answers come from the configured LLM: Claude when a key is set, otherwise the
offline extractive stand-in (reported as answers=offline; its numbers say
nothing about Claude's quality). Each chunk size gets its own index under
eval/.index/, rebuilt when the corpus or the parse/chunk code changes.
"""
import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pydantic import BaseModel  # noqa: E402

from app import config, index, prompts  # noqa: E402
from app.answer import ClaudeLLM, OfflineLLM, run_turn  # noqa: E402

CORPUS = ROOT / "corpus"
RESULTS = ROOT / "eval" / "results"
CACHE = ROOT / "eval" / ".index"


def load_golden() -> list[dict]:
    return [json.loads(x) for x in (ROOT / "eval" / "golden.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


def keyfacts_ok(answer: str, facts: list[str]) -> bool:
    """Deterministic grader: every key fact (any '|' alternative) appears in the answer."""
    a = norm(answer)
    return bool(facts) and all(any(norm(alt) in a for alt in f.split("|")) for f in facts)


class Judgment(BaseModel):
    correct: bool
    reason: str


def llm_judge(llm: ClaudeLLM, question: str, facts: list[str], answer: str) -> bool:
    resp = llm.client.beta.messages.parse(
        model=config.CLAUDE_MODEL, max_tokens=16000, system=prompts.JUDGE_SYSTEM,
        messages=[{"role": "user", "content": prompts.judge_user(question, facts, answer)}],
        output_format=Judgment, output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    )
    if resp.stop_reason != "end_turn" or resp.parsed_output is None:
        raise RuntimeError(f"judge failed: {resp.stop_reason}")
    return resp.parsed_output.correct


def fingerprint(chunk_size: int) -> str:
    h = hashlib.sha256(f"{chunk_size}|{config.EMBEDDING_MODEL}|{config.CHUNK_OVERLAP}|{config.EMBED_MAX_TOKENS}".encode())
    for p in sorted(CORPUS.iterdir()):
        if p.suffix.lower() in index.EXTENSIONS:
            h.update(p.name.encode() + hashlib.sha256(p.read_bytes()).digest())
    for p in ("app/parse.py", "app/chunk.py", "app/embed.py"):
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


def get_store(chunk_size: int) -> index.Store:
    d = CACHE / f"cs{chunk_size}"
    fp = fingerprint(chunk_size)
    if not (d / "fingerprint").exists() or (d / "fingerprint").read_text() != fp:
        if d.exists():
            import shutil
            shutil.rmtree(d)
        t = time.perf_counter()
        store = index.Store(d, chunk_size)
        docs = index.ingest_folder(store, CORPUS)
        bad = [x["filename"] for x in docs if x["status"] != "ready"]
        if bad:
            raise SystemExit(f"ingest failed for {bad}")
        (d / "fingerprint").write_text(fp)
        print(f"[index] built chunk_size={chunk_size} in {time.perf_counter() - t:.0f}s", file=sys.stderr)
        return store
    return index.Store(d, chunk_size)


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def run(mode: str, chunk_size: int, top_k: int, answers: str, judge: bool = False, calibrate: bool = False) -> dict:
    cases = load_golden()
    store = get_store(chunk_size)
    llm = ClaudeLLM() if answers == "claude" else OfflineLLM(store)
    if calibrate:
        config.ABSTAIN_THRESHOLD = 0.0
    rows = []
    try:
        list(run_turn(store, OfflineLLM(store), "warm-up question about delivery", mode=mode, top_k=top_k))  # load models
        for case in cases:
            events = list(run_turn(store, llm, case["question"], mode=mode, top_k=top_k))
            sources = events[0][1]
            name, done = events[-1]
            if name != "done":
                rows.append({**case, "error": done.get("message")})
                continue
            gold = {(g["document"], g["page"]) for g in case["gold"]}
            sent = [(r["document"], r["page"]) for r in done["retrieved"]]
            ranked = [(c["document"], c["page"]) for c in sources["candidates"]]
            first = next((i for i, x in enumerate(ranked, 1) if x in gold), None)
            cited = [(c["document"], c["page"]) for c in done["citations"]]
            row = {
                **case,
                "answer": done["answer"], "abstained": done["abstained"], "best_dense": sources["best_dense"],
                "recall": len(gold & set(sent)) / len(gold) if gold else None,
                "rr": (1 / first if first else 0.0) if gold else None,
                "recall3": len(gold & set(ranked[:3])) / len(gold) if gold else None,
                "cited_pages": cited,
                "cites_gold": bool(gold & set(cited)) if gold else None,
                "cite_precision": (sum(c in gold for c in cited) / len(cited)) if gold and cited else None,
                "keyfacts_ok": keyfacts_ok(done["answer"], case["key_facts"]) if gold else None,
                "timings": done["timings_ms"], "usage": done["usage"], "cost_usd": done["cost_usd"],
            }
            if calibrate and isinstance(llm, OfflineLLM):
                row["coverage"] = llm.select(case["question"], [_Cand(r) for r in done["retrieved"]])[0]
            if judge and gold and not done["abstained"]:
                row["judge_ok"] = llm_judge(llm if isinstance(llm, ClaudeLLM) else ClaudeLLM(), case["question"], case["key_facts"], done["answer"])
            rows.append(row)
    finally:
        store.close()
    return summarize(rows, mode, chunk_size, top_k, answers, judge)


class _Cand:  # minimal Candidate view of a retrieved row for calibration
    def __init__(self, r):
        self.text, self.document, self.page = r["text"], r["document"], r["page"]


def summarize(rows, mode, chunk_size, top_k, answers, judge) -> dict:
    ans = [r for r in rows if r["type"] != "unanswerable" and "error" not in r]
    una = [r for r in rows if r["type"] == "unanswerable" and "error" not in r]
    answered = [r for r in ans if not r["abstained"]]
    conflict = [r for r in ans if r["type"] == "conflict"]
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    stages = {}
    for r in rows:
        for k, v in (r.get("timings") or {}).items():
            stages.setdefault(k, []).append(v)
    m = {
        "config": {"mode": mode, "chunk_size": chunk_size, "top_k": top_k, "answers": answers,
                   "abstain_threshold": config.ABSTAIN_THRESHOLD, "embedding_model": config.EMBEDDING_MODEL,
                   "rerank_model": config.RERANK_MODEL if mode == "hybrid_rerank" else None,
                   "prompt_version": prompts.PROMPT_VERSION, "n_cases": len(rows)},
        "retrieval": {f"recall@{top_k}": mean([r["recall"] for r in ans]), "recall@3": mean([r["recall3"] for r in ans]),
                      "mrr@20": mean([r["rr"] for r in ans]),
                      f"any_gold_page@{top_k}": mean([float(r["recall"] > 0) for r in ans])},
        "citations": {"answers_citing_a_gold_page": mean([float(r["cites_gold"]) for r in answered]),
                      "citation_page_precision": mean([r["cite_precision"] for r in answered if r["cite_precision"] is not None]),
                      "conflict_both_versions_cited": mean([float(len(set(c[0] for c in r["cited_pages"]) & {g["document"] for g in r["gold"]}) == 2) for r in conflict])},
        "answers": {"keyfact_correct": mean([float(r["keyfacts_ok"]) for r in ans])},
        "abstention": {"unanswerable_refused": f"{sum(r['abstained'] for r in una)}/{len(una)}",
                       "false_refusal_rate": mean([float(r["abstained"]) for r in ans])},
        "ops": {f"{k}_p50": round(statistics.median(v), 1) for k, v in stages.items()}
        | {f"{k}_p95": round(pct(v, 0.95), 1) for k, v in stages.items()}
        | {"input_tokens_mean": mean([r["usage"].get("input_tokens", 0) for r in rows if "usage" in r]),
           "output_tokens_mean": mean([r["usage"].get("output_tokens", 0) for r in rows if "usage" in r]),
           "cost_usd_per_question": mean([r["cost_usd"] for r in rows if "cost_usd" in r])},
        "errors": [r["id"] for r in rows if "error" in r],
    }
    if judge:
        m["answers"]["llm_judge_correct"] = mean([float(r.get("judge_ok", False)) for r in ans])
    # grader sanity: gold answers must pass, empty / "I don't know" must fail
    gold_answers = [" ".join(f.split("|")[0] for f in r["key_facts"]) for r in ans]
    m["grader_sanity"] = {
        "gold_answers_pass": mean([float(keyfacts_ok(g, r["key_facts"])) for g, r in zip(gold_answers, ans)]),
        "empty_answers_fail": mean([float(not keyfacts_ok("", r["key_facts"])) for r in ans]),
        "i_dont_know_fails": mean([float(not keyfacts_ok("I don't know.", r["key_facts"])) for r in ans]),
    }
    if any("coverage" in r for r in rows) or rows and "best_dense" in rows[0]:
        m["calibration"] = {
            "best_dense_answerable_min": round(min(r["best_dense"] for r in ans), 4) if ans else None,
            "best_dense_unanswerable_max": round(max(r["best_dense"] for r in una), 4) if una else None,
            "best_dense_unanswerable": sorted(round(r["best_dense"], 4) for r in una),
        }
        if any("coverage" in r for r in rows):
            m["calibration"] |= {
                "coverage_answerable_min": round(min(r["coverage"] for r in ans), 3),
                "coverage_answerable_lowest5": sorted(round(r["coverage"], 3) for r in ans)[:5],
                "coverage_unanswerable": sorted(round(r["coverage"], 3) for r in una),
            }
    m["cases"] = rows
    return m


def print_table(m: dict) -> None:
    c = m["config"]
    print(f"\n== mode={c['mode']} chunk_size={c['chunk_size']} top_k={c['top_k']} answers={c['answers']} "
          f"gate={c['abstain_threshold']} cases={c['n_cases']}")
    for section in ("retrieval", "citations", "answers", "abstention", "grader_sanity", "calibration"):
        if section in m:
            print(f"  {section}:")
            for k, v in m[section].items():
                print(f"    {k:<34} {v}")
    print("  ops (ms / tokens / USD):")
    for k, v in m["ops"].items():
        print(f"    {k:<34} {v}")
    if m["errors"]:
        print(f"  ERRORS: {m['errors']}")
    misses = [r["id"] for r in m["cases"] if r.get("keyfacts_ok") is False]
    if misses:
        print(f"  keyfact misses: {misses}")


def save(m: dict, tag: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}.json"
    path.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=config.RETRIEVAL_MODE, choices=["dense", "hybrid", "hybrid_rerank"])
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--answers", choices=["claude", "offline"], default=config.llm_mode())
    ap.add_argument("--judge", action="store_true", help="LLM judge for answer correctness (needs a key)")
    ap.add_argument("--calibrate", action="store_true", help="disable the gate and print threshold calibration")
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()
    if (a.answers == "claude" or a.judge) and config.llm_mode() != "claude":
        raise SystemExit("--answers claude / --judge need ANTHROPIC_API_KEY (or LLM_MODE=claude after `ant auth login`)")
    if not a.ablation:
        m = run(a.mode, a.chunk_size, a.top_k, a.answers, a.judge, a.calibrate)
        print_table(m)
        print(f"\nsaved {save(m, f'{a.mode}_cs{a.chunk_size}_{a.answers}')}")
        return
    lines = [f"| chunk size | mode | recall@{a.top_k} | recall@3 | MRR@20 | answers citing gold page | key-fact correct ({a.answers}) "
             "| unanswerable refused | false refusals | retrieve p50 ms |", "|---|---|---|---|---|---|---|---|---|---|"]
    allm = []
    for cs in (800, 1600, 2400):
        for mode in ("dense", "hybrid", "hybrid_rerank"):
            m = run(mode, cs, a.top_k, a.answers)
            allm.append({k: v for k, v in m.items() if k != "cases"})
            lines.append(f"| {cs} | {mode} | {m['retrieval'][f'recall@{a.top_k}']} | {m['retrieval']['recall@3']} | {m['retrieval']['mrr@20']} | "
                         f"{m['citations']['answers_citing_a_gold_page']} | {m['answers']['keyfact_correct']} | "
                         f"{m['abstention']['unanswerable_refused']} | {m['abstention']['false_refusal_rate']} | "
                         f"{m['ops'].get('retrieve_ms_p50')} |")
            print(lines[-1], flush=True)
    table = "\n".join(lines)
    print("\n" + table)
    path = save({"ablation": allm, "table_markdown": table}, f"ablation_{a.answers}")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
