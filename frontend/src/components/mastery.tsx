// Concept mastery: the concept tracker (learner_topic_strength) for one learner and topic.
import { api } from "../api";
import type { Mastery } from "../types";
import { useLoad } from "../useLoad";
import { Alert, Badge, Caption, Loading, Progress, Table, type Column } from "./ui";

const HELP =
  'mastery = (correct + 1) / (attempts + 2): it starts at 0.5 (shown blank as "not tested yet"), one right answer gives ' +
  "0.67, one wrong answer 0.33. Recorded from every warmup test and wrapup test answer.";

const marks = (results?: boolean[]): string => (results?.length ? results.map((ok) => (ok ? "✓" : "✗")).join(" ") : "—");

/** With `sessionId`, also that session's pre/post-test answers on each concept. */
export function MasteryPanel({ learnerId, topicId, sessionId }: { learnerId: string; topicId: string; sessionId?: string }) {
  const query = new URLSearchParams({ topic: topicId, ...(sessionId ? { session: sessionId } : {}) });
  const path = `/learners/${learnerId}/mastery?${query}`;
  const { data, error } = useLoad<Mastery>(path, () => api.get(path));
  if (!data) return <Loading error={error} />;
  if (data.error) return <Alert kind="warning">{data.error}</Alert>;
  if (data.vocabulary_status === null) {
    return (
      <Caption>
        This topic has no concept vocabulary yet, so mastery is not tracked (<code>scripts/extract_concepts.py</code>).
      </Caption>
    );
  }
  const tested = data.rows.filter((r) => r.attempts);
  const results = data.session_results;
  type Row = Mastery["rows"][number];
  const columns: Column<Row>[] = [
    { key: "concept", label: "Concept", render: (r) => r.concept + (r.in_vocabulary ? "" : " (no longer in the list)") },
    { key: "mastery", label: "Mastery", help: HELP, render: (r) => <Progress value={r.attempts ? r.mastery : null} /> }, // the 0.5 prior is not a measurement
    ...(sessionId
      ? [
          { key: "pre", label: "Warmup test", render: (r: Row) => marks(results[r.concept_id]?.["pre-test"]) },
          { key: "post", label: "Wrapup test", render: (r: Row) => marks(results[r.concept_id]?.["post-test"]) },
        ]
      : []),
    { key: "evidence", label: "Evidence", render: (r) => (r.attempts ? `${r.correct} / ${r.attempts} correct` : "not tested yet") },
    { key: "covered", label: "Covered", help: "Times the concept came up in a question or a video (exposure only; it does not change mastery)." },
    { key: "description", label: "What it is", wide: true },
  ];
  return (
    <>
      {data.vocabulary_status === "approved" ? (
        <Badge tone="ok">Concept list approved</Badge>
      ) : (
        <Badge tone="warn">Concept list is a draft (not yet reviewed)</Badge>
      )}
      <Table label="Concept mastery" rows={data.rows} columns={columns} />
      <Caption>
        {tested.length} of {data.rows.length} concepts have evidence. {HELP}
      </Caption>
      {sessionId && !Object.keys(results).length && tested.length > 0 && (
        <Caption>No answers from this session could be matched to a concept.</Caption>
      )}
    </>
  );
}
