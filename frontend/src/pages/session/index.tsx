// Learning session: drives the agent through its choices, tests and questions (agent/graph.py interrupts).
import { Play } from "lucide-react";
import { useEffect, useState } from "react";
import { Alert, Badge, Button, Card, Id, Loading, PageHeader, StepError, StepTrace } from "../../components/ui";
import { useApp } from "../../state";
import type { CoachMode, SessionView } from "../../types";
import { SelectTopic, SelectVideo } from "./choose";
import { PolicyPanel } from "./panels";
import { Questions } from "./questions";
import { Formative, PostTest, PreTest } from "./quizzes";
import { Summary } from "./summary";

function StartPanel({ learnerId }: { learnerId: string }) {
  const { status, config, pending, startSession } = useApp();
  const [coach, setCoach] = useState<CoachMode | null>(null);
  const coachMode = coach ?? config.data?.coach_mode ?? "rules";
  return (
    <Card>
      <h2>Start a learning session</h2>
      {status.data && !status.data.providers.some((p) => p.available) && (
        <Alert kind="warning">
          No language model is reachable (Ollama is down and GROQ_API_KEY is not set). The session will still run, but the
          warmup/wrapup test cannot be generated and answers will be lesson extracts from the model-free fallback, not generated
          text.
        </Alert>
      )}
      {config.data && !config.data.youtube_key_set && (
        <Alert kind="warning">YOUTUBE_API_KEY is not set, so no videos can be recommended and the session cannot reach the question stage.</Alert>
      )}
      <p>
        The agent will: load your profile → let you <strong>choose a topic</strong> → give a <strong>warmup test</strong> (planned
        from your past results on the topic) → <strong>recommend YouTube videos</strong> for the topic, your level and language →
        let you <strong>choose a video</strong> → turn its transcript into a searchable index (once per video) → measure{" "}
        <strong>RTT, CPU and memory</strong> → <strong>select a policy</strong> (P1–P5) → answer your questions from the video with{" "}
        <strong>CRAG</strong> retrieval and the <strong>local/cloud router</strong> → give a <strong>wrapup test</strong> on the same
        questions and store the session as an <strong>experience</strong>.
      </p>
      <fieldset className="inline-choices coach-toggle">
        <legend>
          <strong>Proactive coach</strong> for this session (learning plan, suggestions and practice checks)
        </legend>
        {(["rules", "off"] as const).map((mode) => (
          <label key={mode} className="choice">
            <input type="radio" name="coach" checked={coachMode === mode} onChange={() => setCoach(mode)} />
            <span>{mode === "rules" ? "On" : "Off"}</span>
          </label>
        ))}
      </fieldset>
      <Button variant="primary" icon={Play} disabled={Boolean(pending)} onClick={() => startSession(learnerId, coachMode)}>
        Start session
      </Button>
    </Card>
  );
}

export function CoachBadge({ mode }: { mode?: CoachMode | null }) {
  if (!mode) return null;
  return <Badge tone={mode === "off" ? "off" : "ok"}>Proactive coach {mode === "off" ? "off" : "on"}</Badge>;
}

function Step({ view, learnerId }: { view: SessionView; learnerId: string }) {
  const pause = view.interrupt;
  // the key starts a step's form afresh when the agent moves on
  switch (pause?.type) {
    case "select_topic":
      return <SelectTopic key={view.thread_id} learnerId={learnerId} pause={pause} />;
    case "select_video":
      return <SelectVideo key={view.thread_id} view={view} pause={pause} />;
    case "pre_test":
      return <PreTest key={view.thread_id} pause={pause} />;
    case "ask_question":
      return <Questions key={view.thread_id} view={view} pause={pause} />;
    case "formative_check":
      return <Formative key={pause.item.item_id} pause={pause} />;
    case "post_test_and_feedback":
      return <PostTest key={view.thread_id} view={view} pause={pause} />;
    default:
      return view.finished ? (
        <Summary view={view} />
      ) : (
        <Alert kind="error">
          Unexpected agent state: next={view.next.join(", ")}, interrupt={JSON.stringify(pause)}
        </Alert>
      );
  }
}

function Current({ learnerId }: { learnerId: string }) {
  const { ids, session, lastStep, pending } = useApp();
  const view = session.view;
  const last = lastStep && lastStep.threadId === (ids.session ?? "") ? lastStep : null;
  const result = last?.step.error ? (
    <StepError step={last.step} action={last.action} />
  ) : last?.step.trace.length ? (
    <StepTrace step={last.step} action={last.action} />
  ) : null;

  if (!ids.session) {
    return (
      <>
        {result}
        <StartPanel learnerId={learnerId} />
      </>
    );
  }
  if (!view) return <Loading error={session.error} label={pending ? pending.label : "Loading the session…"} />;
  const values = view.values;
  if (values.student_id !== learnerId) return null; // dropped by the effect below
  return (
    <>
      {result}
      <p>
        Topic <strong>{view.topic_label ?? "not chosen yet"}</strong> · session <Id value={view.thread_id} /> ·{" "}
        <CoachBadge mode={values.coach_mode} />
      </p>
      {view.interrupt?.error && <Alert kind="warning">The agent rejected the last reply and asked again: {view.interrupt.error}</Alert>}
      {values.session_errors?.length ? (
        <Card>
          <h3>Non-fatal session errors reported by the agent</h3>
          <ul>
            {values.session_errors.map((error, i) => (
              <li key={i}>{error}</li>
            ))}
          </ul>
        </Card>
      ) : null}
      <PolicyPanel view={view} />
      <Step view={view} learnerId={learnerId} />
    </>
  );
}

export function LearningSession() {
  const { learner, ids, session, refreshSession, setId, flash } = useApp();

  useEffect(() => {
    void refreshSession(); // another tab may have moved the session on
  }, [refreshSession]);

  const missing = session.missing && session.id === ids.session;
  const foreign = session.view && learner && session.view.values.student_id !== learner.id;
  useEffect(() => {
    if (missing) flash("warning", `Session ${ids.session} has no agent checkpoint (it may be an API-only session or was deleted).`);
    if (missing || foreign) setId("session", null);
  }, [missing, foreign]);

  return (
    <>
      <PageHeader title="Learning session" kicker="LangGraph agent · agent/runner.py">
        Warmup test → context → kNN policy → CRAG retrieval → local/cloud LLM router → wrapup test → experience memory. Every step
        runs the real graph and services.
      </PageHeader>
      {learner ? <Current learnerId={learner.id} /> : <Alert kind="info">Select or create a learner in the sidebar to start.</Alert>}
    </>
  );
}
