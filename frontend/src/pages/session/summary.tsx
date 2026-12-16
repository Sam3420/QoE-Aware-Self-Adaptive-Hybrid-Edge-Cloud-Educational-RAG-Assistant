// A finished session: scores, answer review, reflection, mastery and the measured evaluation.
import { BrainCircuit, CheckCircle2, CircleDashed, ClipboardList, MonitorPlay, PartyPopper, Plus, XCircle } from "lucide-react";
import { useState, type FormEvent } from "react";
import { api, errorText } from "../../api";
import { Turns } from "../../components/chat";
import { MasteryPanel } from "../../components/mastery";
import { LETTERS } from "../../components/mcq";
import { Alert, Badge, Button, Caption, Card, Expander, Md, Metric, Table } from "../../components/ui";
import { fixed, ms, pct, safeUrl, signed } from "../../format";
import { useApp } from "../../state";
import { useLoad } from "../../useLoad";
import type { Adaptation, Evaluation, Reflection, SessionValues, SessionView, Survey } from "../../types";

function Review({ values }: { values: SessionValues }) {
  const review = values.post_review;
  if (!review?.items?.length) return null;
  return (
    <>
      <h2>Answers and explanations</h2>
      {review.note && <Alert kind="warning">{review.note}</Alert>}
      {review.items.map((item) => {
        const learned = item.post_correct && !item.pre_correct;
        const slipped = item.pre_correct && !item.post_correct;
        const progress =
          item.pre_correct === null || item.pre_correct === undefined
            ? ""
            : learned
              ? " · learned this session"
              : slipped
                ? " · got it wrong after getting it right in the warmup test"
                : "";
        return (
          <Card key={item.question_no}>
            <p className="review-question">
              {item.post_correct ? (
                <CheckCircle2 size={17} className="ok-text" aria-label="Answered correctly" />
              ) : (
                <XCircle size={17} className="error-text" aria-label="Answered wrongly" />
              )}
              <strong>
                Q{item.question_no}. {item.question}
              </strong>
            </p>
            <ul className="options">
              {item.options.map((option, i) => {
                const letter = LETTERS[i];
                const tags = [
                  letter === item.answer && "correct answer",
                  letter === item.post_answer && "your wrapup test answer",
                  letter === item.pre_answer && "your warmup test answer",
                ].filter(Boolean);
                return (
                  <li key={i} className={letter === item.answer ? "ok-text strong" : letter === item.post_answer ? "error-text" : undefined}>
                    {letter}. {option}
                    {tags.length > 0 && <em> ({tags.join(", ")})</em>}
                  </li>
                );
              })}
            </ul>
            {item.explanation ? (
              <p>
                <strong>Why {item.answer} is right:</strong> {item.explanation}
              </p>
            ) : (
              <Caption>No explanation is available for this question.</Caption>
            )}
            <Caption>
              Concept: {item.concept}
              {progress}
            </Caption>
          </Card>
        );
      })}
      <Caption>
        Explanations are written by the LLM from the lesson text when the question is generated, so check them against your
        textbook.
      </Caption>
    </>
  );
}

/** End-of-session reflection (agent reflect node): summary, goals met, mastery change per concept. */
function ReflectionCard({ reflection }: { reflection: Reflection | null }) {
  if (reflection?.status !== "ok") return null;
  const goals = new Set(reflection.goals.map((g) => g.concept_id));
  const changed = reflection.concepts.filter((c) => !goals.has(c.concept_id));
  const rates = [`${reflection.formative_checks} practice check(s)`];
  if (reflection.suggestions_shown) rates.push(`${reflection.suggestions_accepted}/${reflection.suggestions_shown} suggestions taken`);
  if (reflection.goal_completion_rate !== null && reflection.goal_completion_rate !== undefined) {
    rates.push(`goal completion ${pct(reflection.goal_completion_rate)}`);
  }
  return (
    <Card>
      <h3>
        <BrainCircuit size={16} aria-hidden /> Looking back on this session
      </h3>
      <Md>{reflection.summary}</Md>
      {reflection.goals.map((goal) => (
        <p key={goal.concept_id} className="goal-result">
          {goal.met ? <CheckCircle2 size={15} aria-label="Met" /> : <CircleDashed size={15} aria-label="Not yet met" />}
          <strong>{goal.name}</strong>: {pct(goal.before)} → {pct(goal.after)}
        </p>
      ))}
      {changed.length > 0 && <Caption>Other concepts: {changed.map((c) => `${c.name} ${pct(c.before)} → ${pct(c.after)}`).join(" · ")}</Caption>}
      <Caption>
        {rates.join(" · ")} · coach mode: {reflection.coach_mode}
      </Caption>
    </Card>
  );
}

function EvaluationCard({ evaluation, weighted }: { evaluation: Evaluation | null; weighted: string[] }) {
  const ev = evaluation;
  const predicted = ev?.predicted_utility;
  const missing = Object.entries(ev?.metrics ?? {})
    .filter(([name, value]) => value === null && weighted.includes(name))
    .map(([name]) => name);
  return (
    <Card>
      <h3>Session evaluation (metrics/qoe.py, sre.py, utility.py, reward.py)</h3>
      {ev?.status !== "completed" ? (
        <Badge tone="warn">Not evaluated: {ev?.reason ?? ev?.status ?? "unknown"}</Badge>
      ) : (
        <>
          <div className="metrics">
            <Metric label="QoE" value={fixed(ev.qoe_after)} delta={signed(ev.delta_qoe)} />
            <Metric label="Resource efficiency (SRE)" value={fixed(ev.sre_after)} delta={signed(ev.delta_sre)} />
            <Metric label="Reward" value={signed(ev.reward, 3)} />
            <Metric
              label="Utility: observed vs predicted"
              value={fixed(ev.utility_after)}
              delta={predicted === null || predicted === undefined ? "no prediction (cold start)" : `${signed(ev.utility_after - predicted)} vs prediction`}
              tone="plain"
            />
          </div>
          {ev.baseline_used && <Caption>First evaluated session for this learner: the 'before' scores are the configured baseline.</Caption>}
          <Caption>
            QoE components:{" "}
            {Object.entries(ev.qoe_components ?? {})
              .map(([k, v]) => `${k} ${fixed(v)}`)
              .join(" · ")}{" "}
            · evidence coverage {pct(ev.qoe_coverage)}
          </Caption>
          {missing.length > 0 && (
            <Caption>
              Unavailable metrics (weights renormalised over the rest): {missing.join(", ")}. SQ/TQ have no data source in this
              build.
            </Caption>
          )}
          {ev.lq?.value !== null && ev.lq?.value !== undefined ? (
            <Caption>
              LQ (answer quality) {ev.lq.value.toFixed(2)}: {ev.lq.source || "Langfuse evaluator"} ({ev.lq.answers} answers).
            </Caption>
          ) : (
            ev.lq?.reason && <Caption>LQ unavailable: {ev.lq.reason}.</Caption>
          )}
          {ev.sre_notes?.map((note) => <Caption key={note}>SRE: {note}</Caption>)}
        </>
      )}
    </Card>
  );
}

/** Policy per stretch of questions (agent/question_policy.py adaptation_summary), with the session's drift. */
function Timeline({ adaptation }: { adaptation?: Adaptation | null }) {
  if (!adaptation?.segments?.length) return null;
  return (
    <Card>
      <h3>Policy timeline (the first policy is the stored action; switches followed the network)</h3>
      <Table
        label="Policy timeline"
        rows={adaptation.segments.map((s) => ({
          questions: s.first_question === s.last_question ? `${s.first_question}` : `${s.first_question}-${s.last_question}`,
          policy: s.policy_id,
          network: s.network,
          "mean latency": ms(s.mean_latency_ms),
          hedged: s.hedges,
          fallbacks: s.fallbacks,
          "why it switched": s.switch_reason ?? "",
        }))}
      />
      <Caption>
        Started on {adaptation.start_policy} ({adaptation.start_network} network) · {adaptation.switches} switch(es) ·{" "}
        {adaptation.hedges} hedged answer(s) · drift {pct(adaptation.drift)}: the share of questions asked under a different network
        than at the start. kNN counts this session as (1 − drift) of an experience for its starting conditions.
      </Caption>
    </Card>
  );
}

/** The short research survey after a session (webapi/research.py SURVEY); answers can be changed until the end. */
function SurveyCard({ threadId }: { threadId: string }) {
  const survey = useLoad<Survey>(`survey-${threadId}`, () => api.get(`/research/survey/${threadId}`));
  const [answers, setAnswers] = useState<Record<string, number>>({});
  const [comment, setComment] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string>();
  const [saved, setSaved] = useState(false);
  if (!survey.data) return survey.error ? <Alert kind="error">{survey.error}</Alert> : null;
  const stored = survey.data.answers ?? {};
  const value = (id: string) => answers[id] ?? (typeof stored[id] === "number" ? (stored[id] as number) : null);
  const text = comment ?? (typeof stored.comment === "string" ? stored.comment : "");
  const missing = survey.data.questions.filter((q) => value(q.id) === null);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (missing.length) return setError("Please answer every statement.");
    setSaving(true);
    setError(undefined);
    try {
      const all = Object.fromEntries(survey.data!.questions.map((q) => [q.id, value(q.id)!]));
      await api.put(`/research/survey/${threadId}`, { answers: all, comment: text });
      setSaved(true);
      survey.reload();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setSaving(false);
    }
  };
  return (
    <Card>
      <h2>
        <ClipboardList size={18} aria-hidden /> Quick survey (1 minute)
      </h2>
      <Caption>1 = strongly disagree · 5 = strongly agree. Your answers are used for research only.</Caption>
      <form className="stack" onSubmit={submit}>
        {survey.data.questions.map((q) => (
          <fieldset key={q.id} className="inline-choices">
            <legend>{q.text}</legend>
            {[1, 2, 3, 4, 5].map((n) => (
              <label key={n} className="choice">
                <input type="radio" name={`survey-${q.id}`} checked={value(q.id) === n}
                  onChange={() => { setAnswers({ ...answers, [q.id]: n }); setSaved(false); }} />
                <span>{n}</span>
              </label>
            ))}
          </fieldset>
        ))}
        <label className="field">
          <span>Anything else? (optional)</span>
          <textarea value={text} maxLength={2000} rows={2} onChange={(e) => { setComment(e.target.value); setSaved(false); }} />
        </label>
        {error && <Alert kind="error">{error}</Alert>}
        {(saved || (survey.data.answers && !Object.keys(answers).length && comment === null)) && (
          <Alert kind="success">Survey saved. Thank you!</Alert>
        )}
        <Button type="submit" variant="primary" busy={saving}>
          {survey.data.answers ? "Update survey" : "Submit survey"}
        </Button>
      </form>
    </Card>
  );
}

export function Summary({ view }: { view: SessionView }) {
  const { go, setId, setLastStep, setRecPreset, setRecRun, isAdmin } = useApp();
  const values = view.values;
  const { pre_score: pre, post_score: post, video } = values;
  const score = (value: number | null, counts?: { correct?: number; total?: number } | null) =>
    value === null || value === undefined ? "—" : counts?.total ? `${counts.correct} / ${counts.total} (${pct(value)})` : pct(value);
  const delta = pre === null || post === null ? undefined : `${post - pre >= 0 ? "+" : ""}${Math.round((post - pre) * 100)}%`;
  const turns = view.conversation;
  return (
    <>
      <Alert kind="success" icon={PartyPopper}>
        Session finished.
      </Alert>
      {values.resource_id && video && (
        <Caption>
          Learned from the video{" "}
          <a href={safeUrl(video.url)} target="_blank" rel="noreferrer">
            {video.title}
          </a>
          .
        </Caption>
      )}
      <div className="metrics">
        <Metric label="Warmup test" value={score(pre, values.pre_result)} />
        <Metric label="Wrapup test" value={score(post, values.post_review)} delta={delta} />
        <Metric label="Rating" value={values.rating || "—"} />
        <Metric label="Questions asked" value={values.qa_log?.length ?? 0} />
      </div>
      <Review values={values} />
      <ReflectionCard reflection={values.reflection} />
      <h2>Concept mastery after this session</h2>
      <Caption>Your warmup test and wrapup test answers on each concept of the topic, and your mastery across all sessions so far.</Caption>
      <MasteryPanel learnerId={values.student_id} topicId={values.topic_id} sessionId={view.thread_id} />
      <SurveyCard threadId={view.thread_id} />
      {isAdmin && <EvaluationCard evaluation={values.evaluation} weighted={view.weighted_metrics} />}
      {isAdmin && <Timeline adaptation={values.evaluation?.adaptation} />}
      {!isAdmin ? null : view.experience ? (
        <Caption>
          Experience stored in the database (id <code>{view.experience.id}</code>, policy {view.experience.policy_id}, reward{" "}
          {view.experience.reward ?? "—"}). Future sessions use it for kNN policy selection.
        </Caption>
      ) : (
        <Alert kind="warning">
          {values.evaluation?.reason ? `No experience was stored for this session: ${values.evaluation.reason}.` : "No experience row exists for this session."}
        </Alert>
      )}
      {turns.length > 0 && (
        <Expander title={`Conversation (${turns.length} questions)`}>
          <Turns turns={turns} threshold={view.threshold} />
        </Expander>
      )}
      <div className="row">
        {isAdmin && (
          <Button
            icon={MonitorPlay}
            onClick={() => {
              setRecPreset({ topic: values.topic_id, session: view.thread_id });
              setRecRun(null);
              go("videos");
            }}
          >
            Find videos for what I missed
          </Button>
        )}
        <Button
          variant="primary"
          icon={Plus}
          onClick={() => {
            setId("session", null);
            setLastStep(null);
          }}
        >
          Start a new session
        </Button>
      </div>
    </>
  );
}
