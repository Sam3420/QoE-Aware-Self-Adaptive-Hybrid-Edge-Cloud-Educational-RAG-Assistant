// Answered questions: from the agent's qa_log, and from persisted text-question interactions.
import {
  ArrowLeftRight,
  Bot,
  GraduationCap,
  Info,
  MoveUpRight,
  Split,
  Stethoscope,
  TrendingUp,
  User,
  Zap,
} from "lucide-react";
import type { ReactNode } from "react";
import { ms, pct, when } from "../format";
import { useApp } from "../state";
import type { Interaction, Turn } from "../types";
import { ListenButton } from "./speech";
import { Alert, Caption, Expander, Json, Md, Table } from "./ui";

export function Message({ who, children }: { who: "user" | "agent" | "api"; children: ReactNode }) {
  const Icon = who === "user" ? User : who === "agent" ? GraduationCap : Bot;
  return (
    <div className={`message message-${who}`}>
      <div className="avatar" role="img" aria-label={who === "user" ? "You" : "Assistant"}>
        <Icon size={18} aria-hidden />
      </div>
      <div className="bubble">{children}</div>
    </div>
  );
}

export function AgentTurn({ turn, threshold }: { turn: Turn; threshold: number }) {
  const minChunk = useApp().config.data?.crag_min_chunk_score;
  const log = turn.log;
  const provider = log.model_used.split(":", 1)[0];
  const scaffold = log.scaffold ?? {};
  const shaped = [scaffold.style, scaffold.support]
    .filter((s): s is string => Boolean(s) && s !== "concise" && s !== "direct")
    .map((s) => s.replace(/_/g, " "));
  const grounded = log.retrieval_score >= threshold;
  const facts: [string, ReactNode][] = [
    ["Question no.", log.question_no],
    ["Model used (provider:model)", log.model_used],
    ["Policy for this answer", log.policy_id || "session policy"],
    ["Policy route (preferred)", log.preferred_route],
    ["Network when asked", log.network || "not recorded"],
    ["Delivery", log.delivery || "not recorded"],
    ["End-to-end latency", ms(log.latency_ms)],
    ["Generation latency", ms(log.gen_latency_ms)],
    ["Retrieval query", log.retrieval_query],
    ["Best retrieval score", log.retrieval_score.toFixed(3)],
    ["CRAG threshold", threshold.toFixed(2)],
    ["CRAG min chunk score", minChunk?.toFixed(2) ?? "—"],
    ["Corrective retries", log.crag_retries],
    ["Chunks passed to the model", log.n_chunks],
  ];
  if (log.preferred_route === "escalate") {
    facts.push(
      ["Escalated (P5)", `${log.escalation_stage || "no"}${log.escalation_reason ? `: ${log.escalation_reason}` : ""}`],
      [
        "Grounding check",
        log.check_supported === null || log.check_supported === undefined
          ? "not run"
          : `score ${(log.check_score ?? 0).toFixed(2)} in ${ms(log.check_ms)}`,
      ],
    );
  }

  return (
    <>
      <Message who="user">
        <p>{log.query}</p>
        {log.video_title && <Caption>About: {log.video_title}</Caption>}
      </Message>
      <Message who="agent">
        {turn.response ? (
          <>
            <Md>{turn.response}</Md>
            <ListenButton text={turn.response} />
          </>
        ) : (
          <Alert kind="warning">The answer text for this question is not in the checkpoint history.</Alert>
        )}
        {(scaffold.style === "step_by_step" || scaffold.support === "hint_first") && (
          <Caption>
            <Stethoscope size={13} aria-hidden /> Answer shaped {shaped.join(" + ")} ({scaffold.why}).
          </Caption>
        )}
        {log.policy_switch && (
          <Alert kind="info" icon={ArrowLeftRight}>
            <strong>Policy switched to {log.policy_id} for this question:</strong> {log.policy_switch}
          </Alert>
        )}
        {log.delivery === "hedge" && (
          <Alert kind="info" icon={Zap}>
            <strong>Deadline hedge:</strong> the cloud answer took longer than {((log.deadline_ms ?? 0) / 1000).toFixed(1)} s, so the
            local model, started at that moment, answered first.
          </Alert>
        )}
        {provider === "extractive" ? (
          <Alert kind="warning" icon={Info}>
            No language model produced this answer. The agent's model-free fallback (ExtractiveClient) returned{" "}
            {log.n_chunks
              ? "a verbatim extract of the best retrieved lesson chunk"
              : "its fixed 'not found' reply, because no lesson chunk passed the relevance filter"}
            . Neither the local nor the cloud route was available, or both failed.
          </Alert>
        ) : log.escalated ? (
          <Alert kind="info" icon={TrendingUp}>
            <strong>
              Escalated to the cloud model{" "}
              {log.escalation_stage === "before" ? "before answering" : `after checking the local answer (${log.draft_model})`}:
            </strong>{" "}
            {log.escalation_reason}.
          </Alert>
        ) : log.preferred_route === "escalate" ? (
          log.check_supported && (
            <Caption>
              Policy P5: local answer checked against the video ({pct(log.check_score)} of its claims supported, check took{" "}
              {ms(log.check_ms)}).
            </Caption>
          )
        ) : (
          provider !== log.preferred_route &&
          log.delivery !== "hedge" && (
            <Alert kind="info" icon={Split}>
              The policy preferred the <strong>{log.preferred_route}</strong> route; the router used <strong>{provider}</strong>{" "}
              instead (see errors below).
            </Alert>
          )
        )}
        <Caption>
          {log.policy_id && (
            <>
              policy <strong>{log.policy_id}</strong> ·{" "}
            </>
          )}
          {log.network && <>network {log.network} · </>}
          <strong>{log.model_used}</strong> · end-to-end {ms(log.latency_ms)} · generation {ms(log.gen_latency_ms)} · retrieval
          score {log.retrieval_score.toFixed(3)} ({grounded ? "≥" : "<"} threshold {threshold.toFixed(2)}:{" "}
          {grounded ? "grounded" : "low confidence"}) · CRAG retries {log.crag_retries} · chunks {log.n_chunks}
        </Caption>
        <Expander title="Technical details" icon={MoveUpRight}>
          <Table
            label="Answer details"
            rows={facts.map(([field, value]) => ({ field, value }))}
            columns={[{ key: "field" }, { key: "value", wide: true, render: (r) => r.value }]}
          />
          {log.retrieval_query !== log.query && (
            <p>
              Query rewritten by <code>corrective_retrieve</code>: <code>{log.retrieval_query}</code>
            </p>
          )}
          {log.error && <Alert kind="warning">Errors while answering: {log.error}</Alert>}
          {turn.chunks.length ? (
            <>
              <h4>Retrieved chunks (cosine similarity, FAISS)</h4>
              <Chunks chunks={turn.chunks} />
            </>
          ) : (
            <Caption>No chunks passed the relevance filter for this question.</Caption>
          )}
        </Expander>
      </Message>
    </>
  );
}

export function Chunks({ chunks }: { chunks: Turn["chunks"] }) {
  return (
    <Table
      label="Retrieved chunks"
      rows={chunks}
      columns={[
        { key: "chunk_id" },
        { key: "score", render: (c) => c.score.toFixed(3) },
        { key: "source" },
        { key: "text", wide: true },
      ]}
    />
  );
}

export function Turns({ turns, threshold }: { turns: Turn[]; threshold: number }) {
  return (
    <>
      {turns.map((turn) => (
        <AgentTurn key={turn.log.question_no} turn={turn} threshold={threshold} />
      ))}
    </>
  );
}

/** One persisted text question, as stored in the interactions table. */
export function ApiTurn({ row }: { row: Interaction }) {
  return (
    <>
      <Message who="user">
        <p>{row.user_input}</p>
      </Message>
      <Message who="api">
        {row.status === "completed" ? (
          <>
            <Md>{row.assistant_output ?? ""}</Md>
            <ListenButton text={row.assistant_output} />
            <Caption>
              <strong>
                {row.model_provider}:{row.model_name}
              </strong>{" "}
              · {ms(row.response_latency_ms)} · {when(row.occurred_at)}
            </Caption>
          </>
        ) : (
          <Alert kind="error">
            Failed: {row.error_message || "no error message stored"} (after {ms(row.response_latency_ms)}). Recorded as interaction{" "}
            <code>{row.id}</code>.
          </Alert>
        )}
        <Expander title="Technical details">
          <Json
            value={{
              interaction_id: row.id,
              status: row.status,
              response_latency_ms: row.response_latency_ms,
              model_provider: row.model_provider,
              model_name: row.model_name,
              occurred_at: when(row.occurred_at),
              runtime_configuration: row.runtime_configuration,
            }}
          />
        </Expander>
      </Message>
    </>
  );
}
