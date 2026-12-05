// Video recommendations: YouTube search + transcript evidence, ranked for the learner, with feedback tracking.
import {
  CheckCircle2,
  ExternalLink,
  KeyRound,
  PlayCircle,
  Plus,
  RefreshCw,
  Search,
  SearchX,
  Star,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import { api, errorText } from "../api";
import { Alert, Badge, Button, Caption, Card, Expander, Loading, Md, PageHeader, Progress, Spinner, Table, type Tone } from "../components/ui";
import { clock, ms, pct, safeUrl, when } from "../format";
import { useApp } from "../state";
import type { Needs, Outcome, Recommendation, RecommenderStatus, Run } from "../types";
import { useLoad } from "../useLoad";
import { YouTube } from "./session/panels";

const STATUS: Record<string, [Tone, string]> = {
  ok: ["ok", "Ranked"],
  degraded: ["warn", "Ranked with reduced evidence"],
  empty: ["warn", "No suitable videos"],
  failed: ["error", "Search failed"],
};

type Record_ = (type: string, itemId: string, value?: Record<string, unknown>) => Promise<void>;

function Config({ recommender }: { recommender: RecommenderStatus }) {
  return (
    <>
      <div className="row wrap">
        <Badge tone={recommender.configured ? "ok" : "error"}>{recommender.configured ? "YouTube Data API key set" : "YOUTUBE_API_KEY missing"}</Badge>
        <Badge tone={recommender.transcripts_enabled ? "ok" : "off"}>
          {recommender.transcripts_enabled ? "Transcripts on (youtube-transcript-api)" : "Transcripts off"}
        </Badge>
        <Badge tone="ok">
          Quota estimate today: {recommender.quota_used.toLocaleString()} / {recommender.quota_daily.toLocaleString()} units
        </Badge>
      </div>
      {!recommender.configured && (
        <Alert kind="warning" icon={KeyRound}>
          Set <code>YOUTUBE_API_KEY</code> in <code>.env</code> (YouTube Data API v3 enabled in Google Cloud) and restart the
          server. See docs/recommendations.md.
        </Alert>
      )}
    </>
  );
}

function RequestForm({ learnerId, recommender }: { learnerId: string; recommender: RecommenderStatus }) {
  const { recPreset, setRecPreset, setRecRun } = useApp();
  const topics = recommender.topics;
  const [topic, setTopic] = useState(() =>
    topics.some((t) => t.topic_id === recPreset?.topic) ? recPreset!.topic : (topics[0]?.topic_id ?? ""),
  );
  const [objective, setObjective] = useState("");
  const [concepts, setConcepts] = useState("");
  const [revision, setRevision] = useState(false);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string>();
  const needs = useLoad<Needs>(topic ? `needs-${topic}` : null, () =>
    api.get(`/learners/${learnerId}/needs?${new URLSearchParams({ topic })}`),
  );
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!topic) return;
    const list = concepts.split(",").map((c) => c.trim()).filter(Boolean);
    setSearching(true);
    setError(undefined);
    try {
      const run = await api.post<Run>(`/learners/${learnerId}/recommendations`, {
        topic_id: topic,
        objective: objective.trim() || null,
        concepts: list.length ? list : null,
        session_id: recPreset?.session ?? null,
        revision,
      });
      setRecPreset(null);
      setRecRun(run.id);
    } catch (e) {
      setError(`Recommendation failed: ${errorText(e)}`);
      setSearching(false);
    }
  };
  return (
    <form className="card stack" onSubmit={submit}>
      <h2>What do you want to learn?</h2>
      <label className="field">
        <span>Topic</span>
        {topics.length ? (
          <select value={topic} onChange={(e) => setTopic(e.target.value)}>
            {topics.map((t) => (
              <option key={t.topic_id} value={t.topic_id}>
                {t.label}
              </option>
            ))}
          </select>
        ) : (
          <input value={topic} maxLength={200} onChange={(e) => setTopic(e.target.value)} />
        )}
      </label>
      <label className="field">
        <span>Learning objective (optional)</span>
        <input
          value={objective}
          maxLength={500}
          onChange={(e) => setObjective(e.target.value)}
          placeholder="Default: the topic plus the concepts you got wrong in your last test"
        />
      </label>
      <label className="field">
        <span>Concepts to look for (optional, comma-separated)</span>
        <input value={concepts} maxLength={300} onChange={(e) => setConcepts(e.target.value)} />
      </label>
      <label className="check">
        <input type="checkbox" checked={revision} onChange={(e) => setRevision(e.target.checked)} />
        Revision: allow videos I already finished or dismissed
      </label>
      {needs.data?.gap_concepts?.length ? (
        <Caption>
          From your latest {needs.data.assessment_type}-test: you missed <strong>{needs.data.gap_concepts.join(", ")}</strong>. These
          are used when you leave the fields empty.
        </Caption>
      ) : null}
      {error && <Alert kind="error">{error}</Alert>}
      {searching && <Spinner>Searching YouTube, reading transcripts of the best candidates and ranking…</Spinner>}
      <Button type="submit" variant="primary" icon={Search} disabled={!recommender.configured || searching}>
        Find videos
      </Button>
    </form>
  );
}

function RecommendationCard({ rec, record }: { rec: Recommendation; record: Record_ }) {
  const { config } = useApp();
  const [watching, setWatching] = useState(false);
  const [stars, setStars] = useState(0);
  const evidence = rec.transcript_evidence;
  const item = rec.item_id;
  const meta = [
    rec.channel_title || "Unknown channel",
    rec.duration_s ? `${Math.round(rec.duration_s / 60)} min` : "duration unknown",
    rec.published_at ? String(rec.published_at).slice(0, 10) : null,
  ].filter(Boolean);
  return (
    <Card>
      <div className="video-card">
        {safeUrl(rec.thumbnail_url) && <img src={safeUrl(rec.thumbnail_url)} alt={`Thumbnail of ${rec.title}`} loading="lazy" />}
        <div>
          <h3>
            {rec.rank}. {rec.title}
          </h3>
          <Caption>{meta.join(" · ")}</Caption>
          <div className="row wrap">
            {rec.evidence_level === "transcript" ? (
              <Badge tone="ok">
                Transcript evidence · {rec.caption_language} {rec.caption_type}
              </Badge>
            ) : (
              <Badge tone="warn">Metadata only · transcript {rec.transcript_status.replace(/_/g, " ")}</Badge>
            )}
            <Badge tone="ok">
              Score {rec.score.toFixed(2)} · evidence coverage {pct(rec.evidence_coverage)}
            </Badge>
          </div>
          <p>{rec.explanation}</p>
        </div>
      </div>
      <div className="row wrap">
        <Button
          icon={PlayCircle}
          onClick={() => {
            setWatching(true);
            void record("opened", item);
          }}
        >
          Watch here
        </Button>
        <a className="button button-default" href={safeUrl(rec.url)} target="_blank" rel="noreferrer" onClick={() => void record("opened", item)}>
          <ExternalLink size={16} aria-hidden />
          Open on YouTube
        </a>
        <Button icon={ThumbsUp} onClick={() => record("accepted", item)}>
          Helpful
        </Button>
        <Button icon={ThumbsDown} onClick={() => record("dismissed", item)}>
          Not relevant
        </Button>
        <Button icon={CheckCircle2} title="Self-reported: the app cannot observe watch time." onClick={() => record("completed", item)}>
          I finished it
        </Button>
        <span className="stars" role="group" aria-label="Rate this video">
          {[1, 2, 3, 4, 5].map((n) => (
            <button
              key={n}
              type="button"
              className="icon-button"
              aria-label={`${n} star${n > 1 ? "s" : ""}`}
              aria-pressed={stars === n}
              onClick={() => {
                setStars(n);
                void record("rated", item, { rating: n });
              }}
            >
              <Star size={18} className={n <= stars ? "filled" : ""} />
            </button>
          ))}
        </span>
      </div>
      {watching && (
        <>
          <YouTube url={rec.url} start={evidence?.excerpts?.[0]?.start ?? 0} label={`YouTube video: ${rec.title}`} />
          <Caption>Opening the player is recorded as 'opened'; it does not prove the video was watched.</Caption>
        </>
      )}
      <Expander title="Why this video">
        <Table
          label="Ranking signals for this video and whether each was available"
          rows={Object.entries(rec.score_breakdown).map(([signal, value]) => ({ signal, value }))}
          columns={[
            { key: "signal" },
            { key: "value", render: (r) => <Progress value={r.value} /> },
            { key: "used", render: (r) => (r.value === null ? "no" : "yes") },
          ]}
        />
        <Caption>
          Missing signals (empty) are unknown, not bad: they move the score toward a neutral{" "}
          {config.data?.rec_missing_feature_prior}, weighted by how much evidence is missing.
        </Caption>
        {evidence && (
          <>
            <h4>Transcript passages that match your objective</h4>
            <ul>
              {evidence.excerpts.map((e) => (
                <li key={e.start}>
                  <code>
                    {clock(e.start)}–{clock(e.end)}
                  </code>{" "}
                  (match {e.similarity.toFixed(2)}) {e.text}
                </li>
              ))}
            </ul>
            {(Object.keys(evidence.concepts_covered).length > 0 || evidence.concepts_missing.length > 0) && (
              <Md>
                {`**Concepts found:** ${
                  Object.entries(evidence.concepts_covered)
                    .map(([c, t]) => `${c} (${clock(t)})`)
                    .join(", ") || "none"
                }\n\n**Not found in transcript:** ${evidence.concepts_missing.join(", ") || "none"}`}
              </Md>
            )}
            <Caption>
              {evidence.on_topic_seconds.toFixed(0)} s of on-topic speech across {evidence.n_chunks} transcript chunks.
            </Caption>
          </>
        )}
      </Expander>
    </Card>
  );
}

function Outcomes({ run, outcome }: { run: Run; outcome?: Outcome }) {
  const { timings, rates, quota_units } = run.metrics;
  const filtered = run.request.filtered ?? [];
  return (
    <Expander title="Outcomes, QoE signals and pipeline metrics">
      {!outcome ? (
        <Loading />
      ) : (
        <>
          <h4>Learner outcomes (empty = not enough evidence yet)</h4>
          <Table
            label="Recommendation outcome metrics"
            rows={Object.entries(outcome.metrics).map(([metric, v]) => ({
              metric,
              value: v.value,
              numerator: v.numerator,
              denominator: v.denominator,
              definition: v.definition,
              note: v.note ?? "",
            }))}
          />
          <h4>QoE inputs by component (normalised 0–1; not combined into an overall QoE)</h4>
          <Table
            label="QoE input signals for this run"
            rows={Object.entries(outcome.qoe_signals).flatMap(([component, signals]) =>
              Object.entries(signals).map(([signal, value]) => ({ component, signal, value })),
            )}
          />
          <Badge tone="stub">Reward: {outcome.reward ?? "none yet"} (placeholder formula)</Badge>
          <Caption>
            The reward is set only after explicit feedback (helpful / not relevant / stars). It feeds the kNN strategy selection for
            future runs.
          </Caption>
        </>
      )}
      <h4>Pipeline</h4>
      <Table
        label="Latency and reliability of this recommendation run"
        rows={[
          {
            search: ms(timings.search_ms),
            metadata: ms(timings.metadata_ms),
            transcripts: ms(timings.transcript_ms),
            embedding: ms(timings.embedding_ms),
            ranking: ms(timings.ranking_ms),
            total: ms(timings.total_ms),
            "quota units": quota_units,
            "api failure rate": rates.api_failure_rate,
            "transcript success": rates.transcript_success_rate,
            filtered: rates.candidate_filtering_rate,
            "cache hits": rates.cache_hit_rate,
          },
        ]}
      />
      {filtered.length > 0 && (
        <>
          <h4>Candidates removed</h4>
          <Table label="Filtered candidate videos" rows={filtered} />
        </>
      )}
    </Expander>
  );
}

const displayed = new Set<string>(); // each item's first display is logged once

function RunView({ run }: { run: Run }) {
  const { setRecRun, flash } = useApp();
  const [outcome, setOutcome] = useState<Outcome>();
  const [tone, label] = STATUS[run.status] ?? ["warn", run.status];

  const record: Record_ = async (type, itemId, value) => {
    try {
      const result = await api.post<{ outcome: Outcome }>(`/recommendations/${run.id}/events`, {
        event_type: type,
        item_id: itemId,
        value: value ?? null,
      });
      setOutcome(result.outcome);
    } catch (e) {
      flash("error", `Could not record '${type}': ${errorText(e)}`);
    }
  };

  useEffect(() => {
    if (run.status === "failed") return;
    const unseen = run.recommendations.filter((r) => !displayed.has(r.item_id));
    unseen.forEach((r) => displayed.add(r.item_id));
    void (async () => {
      for (const rec of unseen) await record("displayed", rec.item_id); // one at a time: SQLite has one writer
      try {
        setOutcome(await api.get<Outcome>(`/recommendations/${run.id}/metrics`));
      } catch (e) {
        flash("error", errorText(e));
      }
    })();
  }, [run.id]);

  return (
    <>
      <Card>
        <div className="row wrap">
          <Badge tone={tone}>{label}</Badge>
          <Badge tone="ok">
            Strategy {run.strategy_id} · {run.strategy.name ?? ""}
          </Badge>
        </div>
        <Caption>
          Objective: <em>{run.objective}</em> · search: <code>{run.query}</code> · {when(run.created_at)}
        </Caption>
        <Caption>
          Strategy decision: <em>{run.decision_reason}</em>
        </Caption>
        {run.errors.map((error) => (
          <p key={error} className="caption warn-text">
            {error}
          </p>
        ))}
      </Card>
      {run.status === "failed" ? (
        <>
          <Alert kind="error">YouTube search failed, so there are no recommendations. The reason is shown above.</Alert>
          <Button icon={RefreshCw} onClick={() => setRecRun(null)}>
            Retry
          </Button>
        </>
      ) : (
        <>
          {!run.recommendations.length && (
            <Alert kind="info" icon={SearchX}>
              No video passed the relevance and availability checks. Try a broader objective or tick 'Revision'.
            </Alert>
          )}
          {run.recommendations.map((rec) => (
            <RecommendationCard key={rec.item_id} rec={rec} record={record} />
          ))}
          <Outcomes run={run} outcome={outcome} />
        </>
      )}
    </>
  );
}

function Body({ learnerId, recommender }: { learnerId: string; recommender: RecommenderStatus }) {
  const { recRun, setRecRun } = useApp();
  const run = useLoad<Run>(recRun, () => api.get(`/recommendations/${recRun}`));
  const past = useLoad<Run[]>(`runs-${recRun}`, () => api.get(`/learners/${learnerId}/recommendations?limit=20`));
  const current = run.data && run.data.student_id === learnerId ? run.data : null;
  const loading = recRun !== null && run.loading;
  return (
    <>
      <Config recommender={recommender} />
      {loading ? (
        <Loading />
      ) : current ? (
        <>
          <Button icon={Plus} onClick={() => setRecRun(null)}>
            New search
          </Button>
          <RunView key={current.id} run={current} />
        </>
      ) : (
        <>
          {run.error && <Alert kind="error">{run.error}</Alert>}
          <RequestForm learnerId={learnerId} recommender={recommender} />
        </>
      )}
      {past.data?.length ? (
        <Expander title={`Previous recommendation runs (${past.data.length})`}>
          {past.data.map((r) => (
            <div key={r.id} className="row between">
              <Caption>
                {when(r.created_at)} · {r.topic_id} · {r.strategy_id} · {r.status} · reward {r.reward ?? "—"}
              </Caption>
              <Button onClick={() => setRecRun(r.id)}>Open</Button>
            </div>
          ))}
        </Expander>
      ) : null}
    </>
  );
}

export function Recommendations() {
  const { learner } = useApp();
  const recommender = useLoad<RecommenderStatus>("recommender", () => api.get("/recommender"));
  return (
    <>
      <PageHeader title="Video recommendations" kicker="YouTube Data API v3 · youtube-transcript-api · agent/recommendations.py">
        Searches YouTube for your topic, reads the transcripts of the most promising videos, and ranks them by what they actually
        teach, your level, language and preferred length.
      </PageHeader>
      {!learner ? (
        <Alert kind="info">Select or create a learner in the sidebar first.</Alert>
      ) : !recommender.data ? (
        <Loading error={recommender.error} />
      ) : (
        <Body learnerId={learner.id} recommender={recommender.data} />
      )}
    </>
  );
}
