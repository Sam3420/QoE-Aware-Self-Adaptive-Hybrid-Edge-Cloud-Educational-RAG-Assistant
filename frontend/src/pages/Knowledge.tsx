// Knowledge preparation (FAISS indexes) and the CRAG retrieval explorer.
import { Hammer } from "lucide-react";
import { useState, type FormEvent } from "react";
import { api, errorText } from "../api";
import { Chunks } from "../components/chat";
import { Alert, Button, Caption, Expander, Loading, Metric, PageHeader, Spinner, Table } from "../components/ui";
import { useApp } from "../state";
import type { Retrieval, Topics } from "../types";
import { useLoad } from "../useLoad";

const TOPIC_ID = /^[a-z0-9][a-z0-9_-]{0,63}$/;

interface Built {
  topic: string;
  n_chunks: number;
  embedding_model: string;
  dim: number;
}

function Indexes({ data, onChange }: { data: Topics; onChange: () => void }) {
  const { flash, refreshStatus } = useApp();
  const buildable = data.topics.filter((t) => t.source !== null);
  const missing = buildable.filter((t) => !t.compatible);
  const [chosen, setChosen] = useState(buildable[0]?.topic_id ?? "");
  const [working, setWorking] = useState<string>();

  const run = async (label: string, work: () => Promise<void>) => {
    setWorking(label);
    try {
      await work();
    } catch (e) {
      flash("error", errorText(e));
    } finally {
      setWorking(undefined);
      onChange();
      refreshStatus();
    }
  };

  return (
    <>
      <h2>Topic indexes</h2>
      <Caption>
        Embedder: <strong>{data.embedder}</strong> · indexes in <code>{data.index_dir}</code>
      </Caption>
      {!data.topics.length ? (
        <Alert kind="info">No transcripts or indexes found.</Alert>
      ) : (
        <Table
          label="Topic indexes"
          rows={data.topics}
          columns={[
            { key: "topic", render: (t) => t.label },
            { key: "index", render: (t) => (t.compatible ? "ready" : t.exists ? "unusable" : "missing") },
            { key: "chunks", render: (t) => t.n_chunks ?? "—" },
            { key: "dim", render: (t) => t.dim ?? "—" },
            { key: "embedding model", render: (t) => t.embedding_model ?? "—" },
            { key: "MCQ bank", render: (t) => t.bank ?? "not generated" },
            { key: "transcript", render: (t) => t.source ?? "—" },
            { key: "problem", wide: true, render: (t) => t.error ?? "" },
          ]}
        />
      )}
      {working && <Spinner>{working}</Spinner>}
      {missing.length > 0 && (
        <Button
          icon={Hammer}
          disabled={Boolean(working)}
          onClick={() =>
            run(`Embedding ${missing.length} topics with ${data.embedder}…`, async () => {
              const result = await api.post<{ built: string[]; failed: string[] }>("/topics/build-missing");
              if (result.built.length) flash("success", `Built ${result.built.length} index(es): ${result.built.join(", ")}.`);
              result.failed.forEach((message) => flash("error", message));
            })
          }
        >
          Build all missing indexes ({missing.length})
        </Button>
      )}
      {buildable.length > 0 && (
        <div className="row end">
          <label className="field grow">
            <span>Build or rebuild the index for</span>
            <select value={chosen} onChange={(e) => setChosen(e.target.value)}>
              {buildable.map((t) => (
                <option key={t.topic_id} value={t.topic_id}>
                  {t.label}
                </option>
              ))}
            </select>
          </label>
          <Button
            icon={Hammer}
            disabled={Boolean(working)}
            onClick={() =>
              run(`Chunking and embedding '${chosen}' with ${data.embedder}…`, async () => {
                const built = await api.post<Built>(`/topics/${encodeURIComponent(chosen)}/index`);
                flash("success", `Indexed ${built.n_chunks} chunks for '${chosen}' (${built.embedding_model}, dim ${built.dim}).`);
              })
            }
          >
            Build index
          </Button>
        </div>
      )}
    </>
  );
}

function Upload({ onChange }: { onChange: () => void }) {
  const { flash, refreshStatus } = useApp();
  const [topic, setTopic] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState<string>();
  const [saving, setSaving] = useState(false);
  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = event.currentTarget;
    if (!TOPIC_ID.test(topic)) return setError("Topic id must be lowercase letters, digits, '_' or '-'.");
    if (!file) return setError("Choose a .txt transcript.");
    let text: string;
    try {
      text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
    } catch {
      return setError("The transcript must be UTF-8 text.");
    }
    if (!text.trim()) return setError("The transcript is empty.");
    setError(undefined);
    setSaving(true);
    try {
      const built = await api.post<Built>("/topics", { topic, text });
      flash("success", `Saved ${topic}.txt and indexed ${built.n_chunks} chunks.`);
      setTopic("");
      setFile(null);
      form.reset();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setSaving(false);
      onChange();
      refreshStatus();
    }
  };
  return (
    <Expander title="Add a topic from a transcript (.txt)">
      <form className="stack" onSubmit={submit}>
        <label className="field">
          <span>Topic id</span>
          <input value={topic} maxLength={64} onChange={(e) => setTopic(e.target.value)} placeholder="e.g. water_cycle (lowercase, digits, _ or -)" />
        </label>
        <label className="field">
          <span>Transcript</span>
          <input type="file" accept=".txt,text/plain" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </label>
        {error && <Alert kind="error">{error}</Alert>}
        <Button type="submit" variant="primary" busy={saving}>
          Save and build index
        </Button>
      </form>
    </Expander>
  );
}

function Explorer({ data }: { data: Topics }) {
  const { config } = useApp();
  const ready = data.topics.filter((t) => t.compatible);
  const [topic, setTopic] = useState("");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [corrective, setCorrective] = useState(false);
  const [result, setResult] = useState<{ sent: string; data: Retrieval }>();
  const [error, setError] = useState<string>();
  const [searching, setSearching] = useState(false);
  const threshold = config.data?.crag_threshold ?? 0;
  const current = ready.some((t) => t.topic_id === topic) ? topic : (ready[0]?.topic_id ?? "");

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const sent = query.trim();
    if (!sent) return setError("Enter a query.");
    setError(undefined);
    setSearching(true);
    try {
      setResult({ sent, data: await api.post<Retrieval>("/retrieve", { topic: current, query: sent, top_k: topK, corrective }) });
    } catch (e) {
      setResult(undefined);
      setError(errorText(e));
    } finally {
      setSearching(false);
    }
  };

  const found = result?.data;
  const accepted = found ? found.top_score >= threshold : false;
  return (
    <>
      <h2>Retrieval explorer</h2>
      <Caption>
        Runs the agent's own CRAG retriever (services/crag.py) against a topic index: FAISS cosine search, then chunks below{" "}
        {config.data?.crag_min_chunk_score.toFixed(2)} are discarded. The agent accepts retrieval when the best score reaches{" "}
        {threshold.toFixed(2)}.
      </Caption>
      {!ready.length ? (
        <Alert kind="info">Build an index first.</Alert>
      ) : (
        <form className="card stack" onSubmit={submit}>
          <div className="row end">
            <label className="field">
              <span>Topic</span>
              <select value={current} onChange={(e) => setTopic(e.target.value)}>
                {ready.map((t) => (
                  <option key={t.topic_id} value={t.topic_id}>
                    {t.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="field grow">
              <span>Query</span>
              <input value={query} maxLength={2000} onChange={(e) => setQuery(e.target.value)} placeholder="e.g. What does chlorophyll do?" />
            </label>
          </div>
          <div className="row">
            <label className="field">
              <span>top_k: {topK}</span>
              <input type="range" min={1} max={10} value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
            </label>
            <label className="check">
              <input type="checkbox" checked={corrective} onChange={(e) => setCorrective(e.target.checked)} />
              Apply the corrective rewrite (as corrective_retrieve does on a retry)
            </label>
          </div>
          <Button type="submit" variant="primary" busy={searching}>
            Retrieve
          </Button>
        </form>
      )}
      {error && <Alert kind="error">{error}</Alert>}
      {found && (
        <>
          <div className="metrics">
            <Metric label="Best score" value={found.top_score.toFixed(3)} />
            <Metric label="Chunks kept" value={found.chunks.length} />
            <Metric label="Discarded (below min score)" value={found.n_discarded} />
          </div>
          {found.query !== result!.sent && (
            <Caption>
              Rewritten query sent to FAISS: <code>{found.query}</code> (chunks re-graded against the original).
            </Caption>
          )}
          <Alert kind={accepted ? "success" : "warning"}>
            CRAG verdict: {accepted ? "accept" : "below threshold"} ({found.top_score.toFixed(3)} {accepted ? "≥" : "<"}{" "}
            {threshold.toFixed(2)}).{!accepted && " In a session the agent would retry with a rewritten query if its policy allows."}
          </Alert>
          {found.chunks.length > 0 && <Chunks chunks={found.chunks} />}
        </>
      )}
    </>
  );
}

export function Knowledge() {
  const { data, error, reload } = useLoad<Topics>("topics", () => api.get("/topics"));
  return (
    <>
      <PageHeader title="Knowledge & retrieval" kicker="knowledge_prep · services/vector_store.py · services/crag.py">
        Transcript → chunks → embeddings → FAISS index per topic, and the CRAG retrieval the agent runs.
      </PageHeader>
      {!data ? (
        <Loading error={error} />
      ) : (
        <>
          <Indexes data={data} onChange={reload} />
          <Upload onChange={reload} />
          <hr />
          <Explorer data={data} />
        </>
      )}
    </>
  );
}
