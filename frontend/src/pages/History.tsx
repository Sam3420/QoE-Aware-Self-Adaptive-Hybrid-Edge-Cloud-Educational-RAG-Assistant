// Every stored learning session of the learner, with its agent Q&A or text questions.
import { Play } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import { ApiTurn, Turns } from "../components/chat";
import { Alert, Button, Caption, Loading, PageHeader, Table } from "../components/ui";
import { pct, shortId, when } from "../format";
import { useApp } from "../state";
import type { HistoryRow, Interaction, SessionView } from "../types";
import { useLoad } from "../useLoad";

function AgentSession({ row }: { row: HistoryRow }) {
  const { setId, setLastStep, go } = useApp();
  const { data, error } = useLoad<SessionView>(`history-${row.id}`, () => api.get(`/agent-sessions/${row.id}`));
  return (
    <>
      {!row.finished && (
        <Button
          variant="primary"
          icon={Play}
          onClick={() => {
            setId("session", row.id);
            setLastStep(null);
            go("session");
          }}
        >
          Continue this session
        </Button>
      )}
      {!data ? (
        <Loading error={error} />
      ) : (
        <>
          {!data.conversation.length && <Caption>No questions were answered in this session.</Caption>}
          <Turns turns={data.conversation} threshold={data.threshold} />
          {data.feedback.length > 0 && (
            <Caption>Stored feedback: {data.feedback.map((f) => `rating ${f.rating ?? "—"}, ${f.comment || "no comment"}`).join("; ")}</Caption>
          )}
        </>
      )}
    </>
  );
}

function ChatLog({ learnerId, row }: { learnerId: string; row: HistoryRow }) {
  const { data, error } = useLoad<Interaction[]>(`chat-${row.id}`, () => api.get(`/learners/${learnerId}/chat-sessions/${row.id}`));
  if (!data) return <Loading error={error} />;
  if (!data.length) return <Caption>This session has no interactions.</Caption>;
  return (
    <>
      {data.map((r) => (
        <ApiTurn key={r.id} row={r} />
      ))}
    </>
  );
}

function Sessions({ learnerId }: { learnerId: string }) {
  const { data, error } = useLoad<HistoryRow[]>("history", () => api.get(`/learners/${learnerId}/history`));
  const [chosen, setChosen] = useState<string>();
  if (!data) return <Loading error={error} />;
  if (!data.length) return <Caption>No sessions recorded for this learner yet.</Caption>;
  const row = data.find((r) => r.id === chosen) ?? data[0];
  return (
    <>
      <Table
        label="Sessions"
        rows={data}
        columns={[
          { key: "session", render: (r) => shortId(r.id) },
          { key: "started", render: (r) => when(r.started_at) },
          { key: "kind", label: "type" },
          { key: "topic_id", label: "topic" },
          { key: "policy_id", label: "policy" },
          { key: "questions" },
          { key: "pre", render: (r) => pct(r.pre_score) },
          { key: "post", render: (r) => pct(r.post_score) },
        ]}
      />
      <label className="field">
        <span>Open session</span>
        <select value={row.id} onChange={(e) => setChosen(e.target.value)}>
          {data.map((r) => (
            <option key={r.id} value={r.id}>
              {shortId(r.id)} · {r.kind}
            </option>
          ))}
        </select>
      </label>
      {row.is_agent ? <AgentSession key={row.id} row={row} /> : <ChatLog key={row.id} learnerId={learnerId} row={row} />}
    </>
  );
}

export function History() {
  const { learner } = useApp();
  return (
    <>
      <PageHeader title="History" kicker="learning_sessions · interactions · LangGraph checkpoints">
        Sessions stored for the selected learner. Agent sessions are read back from data/checkpoints.db; API chats from the
        interactions table.
      </PageHeader>
      {learner ? <Sessions learnerId={learner.id} /> : <Alert kind="info">Select a learner in the sidebar first.</Alert>}
    </>
  );
}
