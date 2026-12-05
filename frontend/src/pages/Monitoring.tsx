// Live psutil/RTT readings, LLM route health, and recorded latencies.
import { Gauge } from "lucide-react";
import { useEffect, useState } from "react";
import { api, errorText } from "../api";
import { Alert, Badge, Button, Caption, Card, Loading, Metric, PageHeader, Spinner, Table } from "../components/ui";
import { ms, pct } from "../format";
import { useApp } from "../state";
import type { Activity, Reading } from "../types";
import { useLoad } from "../useLoad";

const MAX_READINGS = 20;

function Live() {
  const { config, readings, setReadings } = useApp();
  const [measuring, setMeasuring] = useState(false);
  const [error, setError] = useState<string>();
  const c = config.data;
  const probe = c?.probe_method === "tcp" ? "the median of 3 TCP connects (the round trip)" : "one HTTPS HEAD request";
  const last = readings[readings.length - 1];
  const measure = async () => {
    setMeasuring(true);
    setError(undefined);
    try {
      const reading = await api.post<Reading>("/monitoring/measure");
      setReadings((all) => [...all, reading].slice(-MAX_READINGS));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setMeasuring(false);
    }
  };
  return (
    <div>
      <h2>Device and network</h2>
      <Caption>
        Same measurements <code>collect_context</code> feeds into policy selection: psutil CPU/memory and {probe} to{" "}
        <code>{c?.probe_url}</code> (timeout {c?.probe_timeout_s} s).
      </Caption>
      <Button variant="primary" icon={Gauge} busy={measuring} onClick={measure}>
        Measure now
      </Button>
      {measuring && <Spinner>Sampling CPU for 0.1 s and probing RTT…</Spinner>}
      {error && <Alert kind="error">{error}</Alert>}
      {!last ? (
        <Caption>No measurements taken yet in this browser tab.</Caption>
      ) : (
        <>
          <div className="metrics">
            <Metric label="CPU" value={pct(last.cpu)} />
            <Metric label="Memory" value={pct(last.mem)} />
            <Metric label="RTT to cloud" value={last.rtt_ms !== null ? ms(last.rtt_ms) : "probe failed"} />
          </div>
          {last.rtt_error && <Alert kind="warning">{last.rtt_error}</Alert>}
          {readings.length > 1 && (
            <Table
              label="Readings, newest first"
              rows={[...readings].reverse().map((r) => ({
                time: r.time,
                cpu: pct(r.cpu),
                mem: pct(r.mem),
                rtt_ms: r.rtt_ms === null ? "failed" : r.rtt_ms.toFixed(0),
              }))}
            />
          )}
        </>
      )}
    </div>
  );
}

function Services() {
  const { health, status } = useApp();
  return (
    <div>
      <h2>Services</h2>
      <Card>
        <Badge tone={health.data?.ok === false ? "error" : "ok"}>Backend API {location.origin}/api</Badge>
        <Caption>{health.data?.ok ? `Responded in ${ms(health.data.latency_ms)}` : health.data?.error}</Caption>
        {status.data?.providers.map((p) => (
          <div key={p.provider}>
            <Badge tone={p.available ? "ok" : "off"}>
              {p.provider} route · {p.model}
            </Badge>
            <Caption>
              {p.available ? "Available" : "Unavailable"} · checked by: {p.how_checked}
            </Caption>
          </div>
        ))}
        <Badge tone="ok">extractive fallback · always available (no model)</Badge>
      </Card>
    </div>
  );
}

function Recorded() {
  const { ids, session } = useApp();
  const { data, error } = useLoad<Activity>("activity", () => api.get("/activity"));
  const turns = ids.session ? (session.view?.conversation ?? []) : [];
  return (
    <>
      <h2>Recorded latencies</h2>
      {!data ? (
        <Loading error={error} />
      ) : data.stats.total === 0 ? (
        <Caption>Text assistant: no interactions since the app started.</Caption>
      ) : (
        <div className="metrics">
          <Metric label="API interactions" value={data.stats.total} />
          <Metric label="Failed" value={data.stats.failed} />
          <Metric label="Mean latency (completed)" value={ms(data.stats.avg_latency_ms)} />
        </div>
      )}
      {turns.length ? (
        <>
          <h3>Current agent session (qa_log)</h3>
          <Table
            label="Latency per question"
            rows={turns.map((t) => ({
              question: t.log.question_no,
              model: t.log.model_used,
              "end-to-end": ms(t.log.latency_ms),
              generation: ms(t.log.gen_latency_ms),
              "retrieval score": Number(t.log.retrieval_score.toFixed(3)),
              retries: t.log.crag_retries,
            }))}
          />
        </>
      ) : (
        <Caption>Current agent session: no questions answered yet.</Caption>
      )}
    </>
  );
}

function Quality() {
  const { ids, session } = useApp();
  const ev = ids.session ? session.view?.values.evaluation : null;
  return (
    <Card>
      <h3>QoE and resource efficiency of the active session</h3>
      {ev?.status === "completed" ? (
        <Table
          label="QoE, SRE, utility and reward of the session"
          rows={[
            {
              QoE: ev.qoe_after,
              SRE: ev.sre_after,
              utility: ev.utility_after,
              reward: ev.reward,
              ...ev.qoe_components,
              ...Object.fromEntries(Object.entries(ev.sre_components ?? {}).map(([k, v]) => [`${k} eff.`, v])),
            },
          ]}
        />
      ) : (
        <Caption>QoE and SRE are computed when a learning session finishes (after the wrapup test).</Caption>
      )}
    </Card>
  );
}

export function Monitoring() {
  const { refreshSession } = useApp();
  useEffect(() => {
    void refreshSession();
  }, [refreshSession]);
  return (
    <>
      <PageHeader title="Monitoring" kicker="services/monitoring.py · services/llm_router.py">
        Real measurements only. Values appear after a measurement or a recorded interaction.
      </PageHeader>
      <div className="columns">
        <Live />
        <Services />
      </div>
      <Recorded />
      <Quality />
    </>
  );
}
