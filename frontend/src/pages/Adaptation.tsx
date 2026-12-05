// The policy catalogue, the current decision, and the stored experiences.
import { Snowflake } from "lucide-react";
import { useEffect } from "react";
import { api } from "../api";
import { Alert, Badge, Caption, Card, Loading, PageHeader, Progress, Table } from "../components/ui";
import { when } from "../format";
import { useApp } from "../state";
import type { AdaptationMemory, Experience } from "../types";
import { useLoad } from "../useLoad";

function Decision() {
  const { ids, session } = useApp();
  const view = ids.session ? session.view : undefined;
  const values = view?.values;
  if (values?.policy_id) {
    return (
      <>
        <p>
          <strong>{values.policy_id}</strong> → <code>{JSON.stringify(values.runtime_config)}</code>
          <br />
          <em>{values.decision_reason}</em>
        </p>
        <h3>Context vector</h3>
        <Table label="Context vector" rows={[values.context ?? {}]} />
        {values.similar_exps?.length ? (
          <>
            <h3>Nearest stored experiences</h3>
            <Table label="Nearest stored experiences" rows={values.similar_exps} />
          </>
        ) : (
          <Caption>No neighbours were used (cold start).</Caption>
        )}
      </>
    );
  }
  if (!view) return <Caption>No learning session is open. A policy is chosen when a session's learner picks their first video.</Caption>;
  if (view.finished) return <Caption>This session ended before a video was chosen, so no policy was selected and no experience was stored.</Caption>;
  return (
    <Caption>
      No policy selected yet: the session is at '{view.interrupt?.type ?? "starting"}'. The policy is chosen when the learner picks
      their first video (after the topic, warmup test and video recommendations).
    </Caption>
  );
}

const mean = (values: (number | null)[]): number | null => {
  const known = values.filter((v): v is number => v !== null);
  return known.length ? known.reduce((a, b) => a + b, 0) / known.length : null;
};

function PerPolicy({ experiences }: { experiences: Experience[] }) {
  const policies = [...new Set(experiences.map((e) => e.policy_id))].sort();
  return (
    <Table
      label="Mean reward and utility per policy"
      rows={policies.map((policy) => {
        const own = experiences.filter((e) => e.policy_id === policy);
        return {
          policy,
          sessions: own.filter((e) => e.reward !== null).length,
          reward: mean(own.map((e) => e.reward)),
          utility: mean(own.map((e) => e.utility_after)),
        };
      })}
      columns={[
        { key: "policy" },
        { key: "sessions" },
        { key: "reward", label: "mean reward", render: (r) => r.reward?.toFixed(3) ?? "—" },
        { key: "utility", label: "mean utility after", render: (r) => <Progress value={r.utility} digits={3} /> },
      ]}
    />
  );
}

export function Adaptation() {
  const { config, refreshSession } = useApp();
  const { data, error } = useLoad<AdaptationMemory>("adaptation", () => api.get("/adaptation"));
  useEffect(() => {
    void refreshSession();
  }, [refreshSession]);
  const c = config.data;
  return (
    <>
      <PageHeader title="Adaptation & memory" kicker="agent/policy_selection.py · app/services/experience.py">
        Case-based policy selection: the session context is compared with stored experiences (kNN) and the policy with the best mean
        reward among neighbours is chosen; ε-exploration tries others.
      </PageHeader>
      {!data || !c ? (
        <Loading error={error ?? config.error} />
      ) : (
        <>
          <h2>Policy catalogue (policies table)</h2>
          <Table label="Policy catalogue" rows={data.policies} />
          <Caption>
            Fewer than {c.min_experiences} experiences → default policy (cold start). Otherwise k={c.knn_k} nearest neighbours, ε=
            {c.epsilon}.
          </Caption>
          <h2>Current session's decision</h2>
          <Decision />
          {data.usable < c.min_experiences && (
            <Alert kind="info" icon={Snowflake}>
              <strong>Cold start:</strong> {data.usable} of {c.min_experiences} usable experiences, so every session uses the default
              policy. An experience is stored only when a session has at least one question and a submitted wrapup test.
            </Alert>
          )}
          <h2>Experience memory (experiences table)</h2>
          <Card>
            <Badge tone="ok">Rewards from measured QoE and SRE (R = μ1·ΔQoE + μ2·ΔSRE)</Badge>
            <Caption>
              Selection uses only experiences with a full transition record (experience_transitions) indexed in FAISS. Rows stored
              before this module existed have placeholder rewards and are not used.
            </Caption>
          </Card>
          {!data.experiences.length ? (
            <Caption>No experiences stored yet. Finish a learning session to store the first one.</Caption>
          ) : (
            <>
              <Caption>{data.experiences.length} stored, newest first.</Caption>
              <Table
                label="Stored experiences"
                rows={data.experiences}
                columns={[
                  { key: "created", render: (e) => when(e.created_at) },
                  { key: "session", render: (e) => e.session_id.slice(0, 8) },
                  { key: "topic_id", label: "topic" },
                  { key: "policy_id", label: "policy" },
                  { key: "utility_before" },
                  { key: "utility_after" },
                  { key: "reward" },
                  { key: "qoe_before" },
                  { key: "qoe_after" },
                  { key: "rtt_ms" },
                  { key: "cpu" },
                  { key: "mem" },
                  { key: "competency_num" },
                  { key: "last_qoe" },
                ]}
              />
              <Caption>
                Reward is the change in utility from the learner's previous session (R = μ1·ΔQoE + μ2·ΔSRE), so a small negative
                value means slightly lower than last time, not a bad session. Utility U = λ1·QoE + λ2·SRE is the session's own score.
              </Caption>
              <h3>Mean reward and utility per policy</h3>
              <PerPolicy experiences={data.experiences} />
            </>
          )}
        </>
      )}
    </>
  );
}
