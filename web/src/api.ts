// Thin client for the FastAPI backend. Every call here is covered by tests/test_api.py and tests/test_hardening.py.

export type Doc = {
  id: number;
  filename: string;
  mime: string;
  status: "queued" | "parsing" | "chunking" | "embedding" | "ready" | "failed";
  progress: number;
  n_pages: number;
  no_text_pages: number;
  error: string | null;
};

export type Health = { status: string; llm_mode: "claude" | "offline"; model: string; embedding_model: string; retrieval_mode: string };

export type Scores = {
  dense_rank: number | null;
  dense_score: number | null;
  keyword_rank: number | null;
  keyword_score: number | null;
  fused_score: number;
  rerank_score: number | null;
};

export type Candidate = { chunk_id: number; document: string; page: number; section: string; text: string; sent: boolean; scores: Scores };

export type Citation = {
  marker: number;
  citation_id: number;
  document: string;
  document_id: number;
  page: number;
  quote: string;
  image_url: string;
  verified: boolean;
  block: number;
};

export type Sources = { conversation_id: number; rewritten_question: string | null; best_dense: number; abstain_gate: boolean; candidates: Candidate[] };

export type Done = {
  conversation_id: number;
  message_id: number;
  answer: string;
  abstained: boolean;
  usage: Record<string, number>;
  cost_usd: number;
  timings_ms: Record<string, number>;
  model: string;
  mode: "claude" | "offline";
  rewritten_question: string | null;
  stop_reason: string | null;
};

async function detail(r: Response): Promise<string> {
  try {
    const body = await r.json();
    return typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  } catch {
    return `${r.status} ${r.statusText}`;
  }
}

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error(await detail(r));
  return r.json() as Promise<T>;
}

export const getHealth = () => fetch("/health").then((r) => json<Health>(r));
export const listDocs = () => fetch("/api/documents").then((r) => json<Doc[]>(r));
export const deleteDoc = (id: number) => fetch(`/api/documents/${id}`, { method: "DELETE" }).then((r) => json<unknown>(r));
export const retryDoc = (id: number) => fetch(`/api/documents/${id}/retry`, { method: "POST" }).then((r) => json<unknown>(r));

export async function uploadDocs(files: File[]): Promise<{ documents: Doc[]; errors: { filename: string; error: string }[] }> {
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  const r = await fetch("/api/documents", { method: "POST", body: form });
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    return { documents: [], errors: body.errors ?? [{ filename: files[0]?.name ?? "", error: body.detail ?? r.statusText }] };
  }
  return r.json();
}

export type ChatEvent =
  | ["sources", Sources]
  | ["delta", { block: number; text: string }]
  | ["citation", Citation]
  | ["replace", { text: string }]
  | ["error", { message: string }]
  | ["done", Done];

// POST /api/chat answers with Server-Sent Events; EventSource is GET-only, so read the stream by hand.
export async function* chat(question: string, conversationId: number | null, signal: AbortSignal): AsyncGenerator<ChatEvent> {
  const r = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, conversation_id: conversationId }),
    signal,
  });
  if (!r.ok || !r.body) throw new Error(await detail(r));
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let cut: number;
    while ((cut = buf.indexOf("\n\n")) >= 0) {
      const frame = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      let name = "";
      let data = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event: ")) name = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (name && data) yield [name, JSON.parse(data)] as ChatEvent;
    }
  }
}
