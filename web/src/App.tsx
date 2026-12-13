import { useCallback, useEffect, useRef, useState } from "react";
import { chat, deleteDoc, getHealth, listDocs, retryDoc, uploadDocs } from "./api";
import { Icon, LOGO } from "./icons";
import type { Citation, Doc, Done, Health, Sources } from "./api";

type Assistant = {
  role: "assistant";
  blocks: Record<number, string>;
  markers: Record<number, number[]>;
  citations: Citation[];
  sources?: Sources;
  done?: Done;
  error?: string;
  streaming: boolean;
};
type Msg = { role: "user"; text: string } | Assistant;

const EXAMPLES = [
  "What is the refund policy?",
  "What is the daily meal allowance for business travel?",
  "How often are fire evacuation drills held?",
];
const BUSY = ["queued", "parsing", "chunking", "embedding"];

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [docs, setDocs] = useState<Doc[]>([]);
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [conv, setConv] = useState<number | null>(null);
  const [selected, setSelected] = useState<{ msg: number; marker: number } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshDocs = useCallback(() => listDocs().then(setDocs).catch((e) => setError(String(e.message ?? e))), []);
  useEffect(() => {
    getHealth().then(setHealth).catch(() => setError("Backend not reachable on /health"));
    refreshDocs();
  }, [refreshDocs]);
  const anyBusy = docs.some((d) => BUSY.includes(d.status));
  useEffect(() => {
    if (!anyBusy) return;
    const t = setInterval(refreshDocs, 1000);
    return () => clearInterval(t);
  }, [anyBusy, refreshDocs]);

  const offline = health?.llm_mode === "offline";
  return (
    <div className="flex h-screen flex-col">
      <header className="flex items-center gap-3 border-b-4 border-brand-600 bg-slate-800 px-4 py-2 text-white">
        <h1 className="flex items-center gap-2 text-lg font-semibold"><img src={LOGO} alt="" className="size-7" />docassist</h1>
        <span className="text-xs text-slate-300">answers cite the exact page and passage</span>
        {health && (
          <span className="ml-auto text-xs text-slate-300">
            {health.llm_mode === "claude" ? `Claude: ${health.model}` : "LLM: offline stand-in"} | retrieval: {health.retrieval_mode}
          </span>
        )}
      </header>
      {offline && (
        <div role="status" className="border-b border-amber-300 bg-amber-100 px-4 py-1.5 text-sm text-amber-900">
          <b>OFFLINE MODE</b>: no Anthropic API key is configured. Answers are extractive quotes assembled by a deterministic
          stand-in, not Claude output. Retrieval, citations and highlights are real. Set ANTHROPIC_API_KEY to use Claude.
        </div>
      )}
      {error && (
        <div role="alert" className="border-b border-red-300 bg-red-50 px-4 py-1.5 text-sm text-red-800">
          {error} <button className="ml-2 underline" onClick={() => setError(null)}>dismiss</button>
        </div>
      )}
      <main className="grid min-h-0 flex-1 grid-cols-[18rem_1fr_minmax(22rem,34rem)]">
        <Library docs={docs} refresh={refreshDocs} onError={setError} />
        <Chat
          msgs={msgs}
          setMsgs={setMsgs}
          conv={conv}
          setConv={setConv}
          onSelect={(msg, marker) => setSelected({ msg, marker })}
          selected={selected}
          noDocs={!docs.some((d) => d.status === "ready")}
        />
        <Viewer msgs={msgs} selected={selected} setSelected={setSelected} />
      </main>
    </div>
  );
}

function Library({ docs, refresh, onError }: { docs: Doc[]; refresh: () => void; onError: (e: string) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const [uploading, setUploading] = useState(false);
  const send = async (files: File[]) => {
    if (!files.length) return;
    setUploading(true);
    const r = await uploadDocs(files).finally(() => setUploading(false));
    if (r.errors.length) onError(r.errors.map((e) => `${e.filename}: ${e.error}`).join(" | "));
    refresh();
  };
  const act = (p: Promise<unknown>) => p.then(refresh).catch((e) => onError(String(e.message ?? e)));
  return (
    <aside className="flex min-h-0 flex-col border-r bg-white">
      <div
        className={`m-3 cursor-pointer rounded border-2 border-dashed p-4 text-center text-sm ${drag ? "border-brand-500 bg-brand-50" : "border-slate-300"}`}
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          send(Array.from(e.dataTransfer.files));
        }}
        role="button"
        aria-label="Upload documents"
      >
        <Icon name="upload" className="mx-auto mb-1 block! size-6 text-slate-400" />
        {uploading ? "Uploading..." : "Drop PDF, Markdown or TXT files here, or click to choose"}
        <input
          ref={input}
          type="file"
          multiple
          accept=".pdf,.md,.txt"
          className="hidden"
          onChange={(e) => {
            send(Array.from(e.target.files ?? []));
            e.target.value = "";
          }}
        />
      </div>
      <h2 className="flex items-center gap-1.5 px-3 text-xs font-semibold uppercase text-slate-500">
        <Icon name="cabinet" />
        Documents ({docs.length}, {docs.reduce((n, d) => n + d.n_pages, 0)} pages)
      </h2>
      <ul className="min-h-0 flex-1 overflow-y-auto px-3 py-2 text-sm">
        {docs.map((d) => (
          <li key={d.id} className="mb-2 rounded border p-2">
            <div className="flex items-start gap-2">
              <Icon name="page" className="mt-0.5 size-4 text-slate-400" />
              <span className="min-w-0 flex-1 break-words font-medium" title={d.filename}>{d.filename}</span>
              {d.status === "failed" && (
                <button className="inline-flex items-center gap-1.5 text-xs text-brand-700 underline" onClick={() => act(retryDoc(d.id))}><Icon name="retry" className="size-3.5" />retry</button>
              )}
              <button
                className="text-xs text-slate-500 hover:text-red-700 disabled:opacity-30"
                disabled={BUSY.slice(1).includes(d.status)}
                onClick={() => act(deleteDoc(d.id))}
                aria-label={`Delete ${d.filename}`}
                title="Delete"
              >
                <Icon name="trash" />
              </button>
            </div>
            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs">
              <StatusBadge status={d.status} />
              <span className="text-slate-500">{d.n_pages} pages</span>
              {d.no_text_pages > 0 && (
                <span className="rounded bg-amber-100 px-1 text-amber-800" title="Scanned pages are not searchable (OCR is not implemented)">
                  {d.no_text_pages} page(s) without text layer
                </span>
              )}
            </div>
            {BUSY.includes(d.status) && (
              <div className="mt-1 h-1.5 rounded bg-slate-200" aria-label={`progress ${Math.round(d.progress * 100)}%`}>
                <div className="h-1.5 rounded bg-brand-500 transition-all" style={{ width: `${Math.max(3, d.progress * 100)}%` }} />
              </div>
            )}
            {d.error && <p className="mt-1 text-xs text-red-700">{d.error}</p>}
          </li>
        ))}
      </ul>
    </aside>
  );
}

function StatusBadge({ status }: { status: Doc["status"] }) {
  const color = status === "ready" ? "bg-green-100 text-green-800" : status === "failed" ? "bg-red-100 text-red-800" : "bg-brand-100 text-brand-800";
  return <span className={`rounded px-1 ${color}`}>{status}</span>;
}

function Chat(props: {
  msgs: Msg[];
  setMsgs: React.Dispatch<React.SetStateAction<Msg[]>>;
  conv: number | null;
  setConv: (c: number | null) => void;
  onSelect: (msg: number, marker: number) => void;
  selected: { msg: number; marker: number } | null;
  noDocs: boolean;
}) {
  const { msgs, setMsgs, conv, setConv, onSelect, selected } = props;
  const [q, setQ] = useState("");
  const abort = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);
  const busy = msgs.some((m) => m.role === "assistant" && m.streaming);
  // Braces matter: scrollIntoView returns a Promise in current Chrome, and React would call a returned value as cleanup.
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth" });
  }, [msgs]);

  const update = (i: number, f: (m: Assistant) => Assistant) =>
    setMsgs((all) => all.map((m, j) => (j === i && m.role === "assistant" ? f(m) : m)));

  const ask = async (question: string) => {
    question = question.trim();
    if (!question || busy) return;
    setQ("");
    const i = msgs.length + 1;
    setMsgs((all) => [...all, { role: "user", text: question }, { role: "assistant", blocks: {}, markers: {}, citations: [], streaming: true }]);
    abort.current = new AbortController();
    try {
      for await (const [name, data] of chat(question, conv, abort.current.signal)) {
        if (name === "sources") {
          setConv(data.conversation_id);
          update(i, (m) => ({ ...m, sources: data }));
        } else if (name === "delta") {
          update(i, (m) => ({ ...m, blocks: { ...m.blocks, [data.block]: (m.blocks[data.block] ?? "") + data.text } }));
        } else if (name === "citation") {
          update(i, (m) => {
            const have = m.markers[data.block] ?? [];
            return {
              ...m,
              citations: m.citations.some((c) => c.citation_id === data.citation_id) ? m.citations : [...m.citations, data],
              markers: { ...m.markers, [data.block]: have.includes(data.marker) ? have : [...have, data.marker] },
            };
          });
        } else if (name === "replace") {
          update(i, (m) => ({ ...m, blocks: { 0: data.text }, markers: {}, citations: [] }));
        } else if (name === "error") {
          update(i, (m) => ({ ...m, error: data.message }));
        } else if (name === "done") {
          update(i, (m) => ({ ...m, done: data }));
        }
      }
    } catch (e) {
      update(i, (m) => ({ ...m, error: (e as Error).name === "AbortError" ? "Stopped." : String((e as Error).message ?? e) }));
    } finally {
      update(i, (m) => ({ ...m, streaming: false }));
    }
  };

  return (
    <section className="flex min-h-0 flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto p-4">
        {msgs.length === 0 && (
          <div className="mx-auto mt-16 max-w-md text-center text-sm text-slate-600">
            <p className="mb-3">Ask a question about the uploaded documents. Every answer links to the highlighted passage.</p>
            {props.noDocs && <p className="mb-3 text-amber-700">No documents are ready yet: upload some on the left.</p>}
            {EXAMPLES.map((e) => (
              <button key={e} className="mb-2 block w-full rounded border bg-white px-3 py-2 text-left hover:bg-slate-100" onClick={() => ask(e)}>
                <Icon name="ask" className="mr-2 size-4 align-text-bottom text-slate-400" />{e}
              </button>
            ))}
          </div>
        )}
        {msgs.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="mb-3 ml-auto max-w-[80%] rounded-lg bg-brand-600 px-3 py-2 text-white">{m.text}</div>
          ) : (
            <AnswerView key={i} m={m} active={selected?.msg === i ? selected.marker : null} onChip={(mk) => onSelect(i, mk)} />
          ),
        )}
        <div ref={end} />
      </div>
      <form
        className="flex gap-2 border-t bg-white p-3"
        onSubmit={(e) => {
          e.preventDefault();
          ask(q);
        }}
      >
        <input
          className="flex-1 rounded border px-3 py-2"
          value={q}
          maxLength={2000}
          onChange={(e) => setQ(e.target.value)}
          placeholder={conv ? "Ask a follow-up..." : "Ask a question..."}
          aria-label="Question"
        />
        {busy ? (
          <button type="button" className="inline-flex items-center gap-1.5 rounded border px-3" onClick={() => abort.current?.abort()}><Icon name="stop" />Stop</button>
        ) : (
          <button className="inline-flex items-center gap-1.5 rounded bg-brand-600 px-4 text-white disabled:opacity-40" disabled={!q.trim()}><Icon name="send" />Ask</button>
        )}
        <button
          type="button"
          className="inline-flex items-center gap-1.5 rounded border px-3 text-sm"
          onClick={() => {
            setMsgs([]);
            setConv(null);
          }}
        >
          <Icon name="newchat" />New chat
        </button>
      </form>
    </section>
  );
}

function AnswerView({ m, active, onChip }: { m: Assistant; active: number | null; onChip: (marker: number) => void }) {
  const [debug, setDebug] = useState(false);
  const notFound = m.done?.abstained;
  return (
    <div className={`mb-4 max-w-[90%] rounded-lg border px-3 py-2 ${notFound ? "border-amber-300 bg-amber-50" : "bg-white"}`}>
      {m.done?.mode === "offline" && (
        <span className="mb-1 inline-block rounded bg-amber-200 px-1 text-[10px] font-semibold uppercase text-amber-900">offline stand-in, not Claude</span>
      )}
      {m.sources?.rewritten_question && <p className="mb-1 text-xs text-slate-500">Searched for: {m.sources.rewritten_question}</p>}
      <div className="whitespace-pre-wrap">
        {Object.keys(m.blocks)
          .map(Number)
          .sort((a, b) => a - b)
          .map((b) => (
            <span key={b}>
              {m.blocks[b]}
              {(m.markers[b] ?? []).map((mk) => (
                <button
                  key={mk}
                  onClick={() => onChip(mk)}
                  className={`mx-0.5 rounded px-1 text-xs font-semibold align-super ${active === mk ? "bg-green-600 text-white" : "bg-green-100 text-green-800 hover:bg-green-200"}`}
                  aria-label={`Show source ${mk}`}
                >
                  {mk}
                </button>
              ))}
            </span>
          ))}
        {m.streaming && !Object.keys(m.blocks).length && <span className="text-slate-400">Searching...</span>}
      </div>
      {m.error && <p className="mt-1 text-sm text-red-700">{m.error}</p>}
      {m.done && (
        <button className="mt-2 inline-flex items-center gap-1.5 text-xs text-slate-500 underline" onClick={() => setDebug(!debug)}>
          <Icon name="search" className="size-3.5" />
          {debug ? "hide retrieval" : "show retrieval"}
        </button>
      )}
      {debug && m.done && m.sources && <DebugDrawer sources={m.sources} done={m.done} />}
    </div>
  );
}

function DebugDrawer({ sources, done }: { sources: Sources; done: Done }) {
  const f = (x: number | null, d = 3) => (x === null || x === undefined ? "-" : x.toFixed(d));
  return (
    <div className="mt-2 rounded bg-slate-50 p-2 text-xs">
      <p>
        mode {done.mode} | model {done.model} | best dense {f(sources.best_dense)} {sources.abstain_gate && "(below gate: abstained)"} | tokens in{" "}
        {done.usage.input_tokens ?? 0} out {done.usage.output_tokens ?? 0} | cost ${done.cost_usd.toFixed(4)}
      </p>
      <p className="mt-1">
        {Object.entries(done.timings_ms)
          .map(([k, v]) => `${k.replace("_ms", "")} ${Math.round(v)} ms`)
          .join(" | ")}
      </p>
      <table className="mt-2 w-full text-left">
        <thead>
          <tr className="text-slate-500">
            <th>sent</th><th>document</th><th>page</th><th>section</th><th>dense #/score</th><th>keyword #</th><th>RRF</th><th>rerank</th>
          </tr>
        </thead>
        <tbody>
          {sources.candidates.map((c) => (
            <tr key={c.chunk_id} className={c.sent ? "" : "text-slate-400"} title={c.text}>
              <td>{c.sent ? "yes" : ""}</td>
              <td className="max-w-40 truncate">{c.document}</td>
              <td>{c.page}</td>
              <td className="max-w-40 truncate">{c.section}</td>
              <td>{c.scores.dense_rank ?? "-"} / {f(c.scores.dense_score)}</td>
              <td>{c.scores.keyword_rank ?? "-"}</td>
              <td>{f(c.scores.fused_score, 4)}</td>
              <td>{f(c.scores.rerank_score)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Viewer({
  msgs,
  selected,
  setSelected,
}: {
  msgs: Msg[];
  selected: { msg: number; marker: number } | null;
  setSelected: (s: { msg: number; marker: number }) => void;
}) {
  const m = selected ? msgs[selected.msg] : undefined;
  const cits = m && m.role === "assistant" ? [...m.citations].sort((a, b) => a.marker - b.marker) : [];
  const idx = cits.findIndex((c) => c.marker === selected?.marker);
  const c = cits[idx];
  if (!selected || !c) {
    return <aside className="border-l bg-white p-4 text-sm text-slate-500">Click a citation number to see the source page with the passage highlighted.</aside>;
  }
  const go = (d: number) => setSelected({ msg: selected.msg, marker: cits[(idx + d + cits.length) % cits.length].marker });
  return (
    <aside className="flex min-h-0 flex-col border-l bg-white">
      <div className="flex items-center gap-2 border-b p-2 text-sm">
        <button className="rounded border p-1" onClick={() => go(-1)} aria-label="Previous cited passage"><Icon name="prev" className="block! size-4" /></button>
        <span className="min-w-0 flex-1 truncate">
          [{c.marker}] <b>{c.document}</b>, page {c.page}
          {!c.verified && <span className="ml-1 text-amber-700">(quote not verified)</span>}
        </span>
        <button className="rounded border p-1" onClick={() => go(1)} aria-label="Next cited passage"><Icon name="next" className="block! size-4" /></button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto bg-slate-100 p-2">
        <img key={c.image_url} src={c.image_url} alt={`${c.document} page ${c.page} with the cited passage highlighted`} className="mx-auto shadow" />
      </div>
      <ol className="max-h-48 overflow-y-auto border-t p-2 text-xs">
        {cits.map((x) => (
          <li key={x.citation_id} className={`mb-1 cursor-pointer rounded p-1 ${x.marker === c.marker ? "bg-green-50" : "hover:bg-slate-50"}`} onClick={() => setSelected({ msg: selected.msg, marker: x.marker })}>
            <b>[{x.marker}]</b> {x.document} p.{x.page}: "{x.quote.length > 220 ? x.quote.slice(0, 220) + "..." : x.quote}"
          </li>
        ))}
      </ol>
    </aside>
  );
}
