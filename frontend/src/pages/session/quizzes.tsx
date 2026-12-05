// The warmup test, the in-session practice check and the wrapup test. Answers are scored on the server; the
// questions arrive without their answer keys.
import { CheckCircle2, XCircle } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Turns } from "../../components/chat";
import { Choices, LETTERS, McqList } from "../../components/mcq";
import { ListenButton } from "../../components/speech";
import { Alert, Button, Caption, Card, Expander } from "../../components/ui";
import { useApp } from "../../state";
import type { FormativeFeedback, PauseOf, SessionView } from "../../types";
import { PlanBanner, PlanCard, PretestScore } from "./panels";

const UNANSWERED = "Answer every question before submitting.";

export function PreTest({ pause }: { pause: PauseOf<"pre_test"> }) {
  const { runStep, pending } = useApp();
  const [answers, setAnswers] = useState<(number | null)[]>(() => pause.items.map(() => null));
  const [error, setError] = useState<string>();
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (pause.items.some((_, i) => (answers[i] ?? null) === null)) return setError(UNANSWERED);
    setError(undefined);
    void runStep({
      action: "Submit warmup test",
      label: "Scoring and searching YouTube for videos at your level…",
      payload: { answers },
      expect: { type: "pre_test" },
    });
  };
  return (
    <>
      <h2>Warmup test</h2>
      <PlanBanner plan={pause.plan ?? {}} />
      <Caption>{pause.prompt} Questions are generated from the lesson by the LLM and scored by app/services/pretest.py.</Caption>
      <form className="stack" onSubmit={submit}>
        <McqList items={pause.items} answers={answers} onChange={setAnswers} disabled={Boolean(pending)} />
        {error && <Alert kind="error">{error}</Alert>}
        <Button type="submit" variant="primary" disabled={Boolean(pending)}>
          Submit warmup test
        </Button>
      </form>
    </>
  );
}

export function Feedback({ feedback }: { feedback: FormativeFeedback }) {
  return feedback.correct ? (
    <Alert kind="success" icon={CheckCircle2}>
      Correct: <strong>{feedback.answer}</strong>. {feedback.explanation}
    </Alert>
  ) : (
    <Alert kind="error" icon={XCircle}>
      Not quite: you chose {feedback.your_answer || "—"}, the answer is <strong>{feedback.answer}</strong>. {feedback.explanation}
    </Alert>
  );
}

/** One practice question at a time, with instant feedback on the previous answer. */
export function Formative({ pause }: { pause: PauseOf<"formative_check"> }) {
  const { runStep, pending } = useApp();
  const [choice, setChoice] = useState<number | null>(null);
  const [error, setError] = useState<string>();
  const item = pause.item;
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (choice === null) return setError("Choose an answer first.");
    setError(undefined);
    void runStep({
      action: "Practice answer",
      label: "Checking…",
      payload: { answer: LETTERS[choice] },
      expect: { type: "formative_check", index: pause.index, item },
    });
  };
  return (
    <>
      <h2>Quick check: {pause.concept}</h2>
      <Caption>
        Question {pause.index + 1} of {pause.total}. Practice only: this doesn't change your test scores, but it updates how well
        the agent thinks you know this concept.
      </Caption>
      {pause.feedback && <Feedback feedback={pause.feedback} />}
      <ListenButton text={`${item.question} ${item.options.map((o, i) => `Option ${LETTERS[i]}: ${o}.`).join(" ")}`} />
      <form className="stack" onSubmit={submit}>
        <fieldset className="card question">
          <legend>{item.question}</legend>
          <Choices name="practice" options={item.options} value={choice} onChange={setChoice} disabled={Boolean(pending)} />
        </fieldset>
        {error && <Alert kind="error">{error}</Alert>}
        <Button type="submit" variant="primary" disabled={Boolean(pending)}>
          Check my answer
        </Button>
      </form>
    </>
  );
}

export function PostTest({ view, pause }: { view: SessionView; pause: PauseOf<"post_test_and_feedback"> }) {
  const { runStep, pending } = useApp();
  const [answers, setAnswers] = useState<(number | null)[]>(() => pause.items.map(() => null));
  const [rating, setRating] = useState<number | null>(null);
  const [comment, setComment] = useState("");
  const [error, setError] = useState<string>();
  const turns = view.conversation;
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (pause.items.some((_, i) => (answers[i] ?? null) === null)) return setError(UNANSWERED);
    setError(undefined);
    void runStep({
      action: "Submit wrapup test",
      label: "Scoring, preparing the answer explanations, evaluating the session and storing the experience…",
      payload: { answers: pause.items.length ? answers : [], rating, comment: comment.trim() || null },
      expect: { type: "post_test_and_feedback" },
    });
  };
  return (
    <>
      {turns.length > 0 && (
        <Expander title={`Conversation (${turns.length} questions)`}>
          <Turns turns={turns} threshold={view.threshold} />
        </Expander>
      )}
      <PretestScore values={view.values} />
      <PlanCard values={view.values} />
      <h2>Wrapup test and feedback</h2>
      <Caption>{pause.prompt} After you submit, you will see your score, the correct answers and why they are right.</Caption>
      {!pause.items.length && (
        <Alert kind="warning">
          This topic has no question bank (warmup test generation failed earlier), so there is no wrapup test. The agent keeps your
          rating in the session state only: without a question bank, app/services/posttest.py cannot store feedback.
        </Alert>
      )}
      <form className="stack" onSubmit={submit}>
        <McqList items={pause.items} answers={answers} onChange={setAnswers} disabled={Boolean(pending)} />
        <Card>
          <fieldset className="inline-choices">
            <legend>Rate this session</legend>
            {[null, 1, 2, 3, 4, 5].map((value) => (
              <label key={String(value)} className="choice">
                <input type="radio" name="rating" checked={rating === value} onChange={() => setRating(value)} />
                <span>{value ?? "No rating"}</span>
              </label>
            ))}
          </fieldset>
          <label className="field">
            <span>Comment (optional)</span>
            <textarea value={comment} maxLength={2000} rows={3} onChange={(e) => setComment(e.target.value)} />
          </label>
        </Card>
        {error && <Alert kind="error">{error}</Alert>}
        <Button type="submit" variant="primary" disabled={Boolean(pending)}>
          Submit and finish
        </Button>
      </form>
    </>
  );
}
