// System status and activity, from live checks and stored data.
import { api } from "../api";
import { Alert, Badge, Caption, Card, Loading, Metric, PageHeader } from "../components/ui";
import { ms } from "../format";
import { useApp } from "../state";
import type { Activity, Status } from "../types";
import { useLoad } from "../useLoad";

function StatusRow({ status }: { status: Status }) {
  const { health } = useApp();
  return (
    <div className="grid-4">
      <Card>
        <h3>Backend API</h3>
        <Badge tone={health.data?.ok === false ? "error" : "ok"}>{health.data?.ok === false ? "Unavailable" : "Connected"}</Badge>
        <Caption>{health.data?.ok ? `/api/health in ${ms(health.data.latency_ms)}` : health.data?.error}</Caption>
      </Card>
      <Card>
        <h3>Database</h3>
        <Badge tone={status.db.ok ? "ok" : "error"}>{status.db.ok ? "Reachable" : "Error"}</Badge>
        <Caption>{status.db.ok ? status.db.url : status.db.error}</Caption>
      </Card>
      <Card>
        <h3>LLM routes</h3>
        {status.providers.map((p) => (
          <Badge key={p.provider} tone={p.available ? "ok" : "off"}>
            {p.provider}: {p.available ? p.model : "unavailable"}
          </Badge>
        ))}
      </Card>
      <Card>
        <h3>Knowledge indexes</h3>
        <Badge tone={status.topics_ready ? "ok" : "warn"}>
          {status.topics_ready} of {status.topics_total} topics ready
        </Badge>
        <Caption>Embedder {status.embedder}</Caption>
      </Card>
    </div>
  );
}

function ActivityPanel({ status }: { status: Status }) {
  const { learner, ids, session } = useApp();
  const { data, error } = useLoad<Activity>("activity", () => api.get("/activity"));
  if (!data) return <Loading error={error} />;
  const { stats, agent_sessions: sessions } = data;
  const experiences = status.db.counts.experiences ?? 0;
  if (!status.db.counts.learners && !stats.total && !experiences && !sessions) {
    return <Alert kind="info">No interactions recorded yet. Create a learner and start a learning session.</Alert>;
  }
  const turns = learner && ids.session ? (session.view?.conversation ?? []) : null;
  return (
    <>
      <div className="metrics">
        <Metric label="Learners" value={status.db.counts.learners ?? 0} />
        <Metric label="Agent sessions" value={sessions} />
        <Metric label="Experiences stored" value={experiences} />
        <Metric
          label="API interactions"
          value={stats.total}
          help="Since the app started; History has all past sessions."
          delta={stats.failed ? `${stats.failed} failed` : undefined}
          tone="down"
        />
        <Metric label="API mean latency" value={stats.completed ? ms(stats.avg_latency_ms) : "—"} />
      </div>
      {turns && (
        <>
          <h3>Current agent session</h3>
          {turns.length ? (
            <div className="metrics">
              <Metric label="Questions asked" value={turns.length} />
              <Metric label="Mean end-to-end latency" value={ms(turns.reduce((sum, t) => sum + t.log.latency_ms, 0) / turns.length)} />
              <Metric label="Models that answered" value={[...new Set(turns.map((t) => t.log.model_used))].sort().join(", ")} />
            </div>
          ) : (
            <Caption>No questions answered yet in this session.</Caption>
          )}
        </>
      )}
    </>
  );
}

export function Dashboard() {
  const { status } = useApp();
  return (
    <>
      <PageHeader title="Dashboard" kicker="Overview">
        Live status checks and counts from the database and agent checkpoints.
      </PageHeader>
      <StatusRow status={status.data!} />
      <h2>Activity</h2>
      <ActivityPanel status={status.data!} />
      <Card>
        <h3>What this build does</h3>
        <ul>
          <li>
            <strong>Working:</strong> learner/session storage, the text assistant, LangGraph learning sessions with MCQ
            warmup/wrapup tests, FAISS + CRAG retrieval, local/cloud/extractive LLM routing, psutil/RTT monitoring, experience memory
            and kNN policy selection.
          </li>
          <li>
            <strong>Optional:</strong> voice questions (speech-to-text) and read-aloud answers (text-to-speech), when the speech
            libraries are installed.
          </li>
          <li>
            <strong>Estimated inputs:</strong> feedback sentiment (lexicon) and energy (CPU power model) inside QoE/SRE.
          </li>
        </ul>
        <p>
          See <strong>System capabilities</strong> for the evidence behind each item.
        </p>
      </Card>
    </>
  );
}
