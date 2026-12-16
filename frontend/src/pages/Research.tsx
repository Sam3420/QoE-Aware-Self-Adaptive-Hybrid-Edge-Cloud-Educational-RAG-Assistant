// Research data for the teacher: every learning session as one row (webapi/research.py), coach on vs off side by
// side, each participant's progress through the study, and the full table as CSV.
import { Download, RefreshCw } from "lucide-react";
import { api } from "../api";
import { Alert, Button, Caption, Card, Loading, PageHeader, Table } from "../components/ui";
import { when } from "../format";
import type { ResearchRow } from "../types";
import { useLoad } from "../useLoad";

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

function mean(rows: ResearchRow[], key: string): number | null {
  const values = rows.map((r) => num(r[key])).filter((v): v is number => v !== null);
  return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
}

const show = (v: number | null, digits = 2) => (v === null ? "—" : v.toFixed(digits));

const COMPARED: [string, string, number][] = [
  ["gain", "Learning gain (wrapup − warmup)", 3],
  ["normalized_gain", "Normalized gain", 3],
  ["pre_score", "Warmup score", 3],
  ["post_score", "Wrapup score", 3],
  ["qoe_after", "QoE", 3],
  ["sre_after", "SRE", 3],
  ["reward", "Reward", 3],
  ["questions", "Questions asked", 1],
  ["mean_latency_ms", "Mean answer time (ms)", 0],
  ["duration_min", "Session length (min)", 1],
  ["rating", "Rating (1–5)", 2],
  ["survey_speed", "Survey: answers fast enough", 2],
  ["survey_answer_quality", "Survey: answers correct and clear", 2],
  ["survey_learned", "Survey: helped me learn", 2],
  ["survey_coach_useful", "Survey: coach useful", 2],
  ["survey_ease", "Survey: easy to use", 2],
  ["survey_again", "Survey: would use again", 2],
  ["survey_familiarity", "Survey: knew the topic before", 2],
];

function Comparison({ rows }: { rows: ResearchRow[] }) {
  const done = rows.filter((r) => r.finished);
  const on = done.filter((r) => r.coach_mode !== "off");
  const off = done.filter((r) => r.coach_mode === "off");
  const table = COMPARED.map(([key, label, digits]) => {
    const a = mean(on, key);
    const b = mean(off, key);
    return { measure: label, "coach on": show(a, digits), "coach off": show(b, digits), "on − off": a === null || b === null ? "—" : show(a - b, digits) };
  });
  return (
    <Card>
      <h2>Coach on vs off (finished sessions)</h2>
      <Caption>
        Sessions: coach on {on.length}, coach off {off.length}. Means only; with a handful of students, report each student's
        results too and do not read small differences as an effect.
      </Caption>
      <Table label="Coach on versus off" rows={table} />
    </Card>
  );
}

function Participants({ rows }: { rows: ResearchRow[] }) {
  const names = [...new Set(rows.map((r) => r.participant))];
  const table = names.map((name) => {
    const own = rows.filter((r) => r.participant === name);
    const done = own.filter((r) => r.finished);
    return {
      participant: name,
      "sessions finished": `${done.length} of ${own.length}`,
      "coach on done": done.some((r) => r.coach_mode !== "off") ? "yes" : "no",
      "coach off done": done.some((r) => r.coach_mode === "off") ? "yes" : "no",
      topics: [...new Set(done.map((r) => r.topic).filter(Boolean))].join(", ") || "—",
      "surveys done": `${done.filter((r) => r.survey_learned !== null).length} of ${done.length}`,
      "gain on / off": `${show(mean(done.filter((r) => r.coach_mode !== "off"), "gain"))} / ${show(mean(done.filter((r) => r.coach_mode === "off"), "gain"))}`,
    };
  });
  return (
    <Card>
      <h2>Participants</h2>
      <Caption>Each student should finish one session with the coach on and one with it off, each with its survey.</Caption>
      <Table label="Participants" rows={table} />
    </Card>
  );
}

export function Research() {
  const { data, error, reload } = useLoad<{ columns: string[]; rows: ResearchRow[] }>("research", () => api.get("/research/sessions"));
  return (
    <>
      <PageHeader title="Research data" kicker="webapi/research.py · research_responses">
        Every learning session of every student as one row: condition (coach on/off), warmup and wrapup scores, QoE, SRE,
        reward, answer times, routes, coach use, rating and the survey. The CSV has every column, for analysis.
      </PageHeader>
      <div className="row">
        <Button icon={RefreshCw} onClick={reload}>
          Refresh
        </Button>
        <a className="button" href="/api/research/sessions.csv" download>
          <Download size={16} aria-hidden /> Download CSV
        </a>
      </div>
      {!data ? (
        <Loading error={error} />
      ) : !data.rows.length ? (
        <Alert kind="info">No learning sessions yet. Rows appear as soon as a student starts a session.</Alert>
      ) : (
        <>
          <Comparison rows={data.rows} />
          <Participants rows={data.rows} />
          <h2>All sessions</h2>
          <Table
            label="All sessions"
            rows={data.rows}
            columns={[
              { key: "participant" },
              { key: "session_no", label: "#" },
              { key: "started", render: (r) => when(String(r.started_at)) },
              { key: "topic" },
              { key: "coach", render: (r) => (r.coach_mode === "off" ? "off" : r.coach_mode ? "on" : "—") },
              { key: "finished" },
              { key: "pre_score", label: "warmup" },
              { key: "post_score", label: "wrapup" },
              { key: "gain" },
              { key: "qoe_after", label: "QoE" },
              { key: "sre_after", label: "SRE" },
              { key: "reward" },
              { key: "questions" },
              { key: "mean_latency_ms", label: "mean ms" },
              { key: "cloud_answers", label: "cloud" },
              { key: "local_answers", label: "local" },
              { key: "start_policy", label: "policy" },
              { key: "rating" },
              { key: "survey_learned", label: "learned" },
              { key: "duration_min", label: "min" },
            ]}
          />
        </>
      )}
    </>
  );
}
