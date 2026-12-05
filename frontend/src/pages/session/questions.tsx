// The question stage: the video, the conversation, the coach's suggestion and the question box.
import { Flag, Lightbulb, ListVideo, RotateCcw, Sparkles, FileQuestion, MonitorPlay, type LucideIcon } from "lucide-react";
import { Message, Turns } from "../../components/chat";
import { AutoRead, QuestionBox, SpokenNote } from "../../components/speech";
import { Button, Caption, Card, Md, Spinner } from "../../components/ui";
import { useApp } from "../../state";
import type { FormativeResult, PauseOf, SessionView, Suggestion } from "../../types";
import { PlanCard, PretestScore, VideoPanel } from "./panels";
import { Feedback } from "./quizzes";

/** The practice check just finished: score, and feedback on its last question (the earlier ones were shown). */
function PracticeResult({ result }: { result?: FormativeResult | null }) {
  if (!result) return null;
  const last = result.results?.[result.results.length - 1];
  return (
    <Card>
      {!result.total ? (
        <Caption>
          Practice check on <strong>{result.concept}</strong> skipped: {result.note}.
        </Caption>
      ) : (
        <>
          <p>
            <strong>
              Practice check on {result.concept}: {result.correct} / {result.total} correct
            </strong>
          </p>
          {last && <Feedback feedback={last} />}
        </>
      )}
    </Card>
  );
}

const SUGGESTION_ICONS: Record<string, LucideIcon> = {
  formative_check: FileQuestion,
  another_video: MonitorPlay,
  review: RotateCcw,
  post_test: Flag,
  follow_up: Lightbulb,
};

/** The coach's one optional next step (agent/coach.py). Ignoring it is fine; the agent logs whether it was taken. */
function SuggestionButton({ suggestion }: { suggestion?: Suggestion | null }) {
  const { runStep, pending } = useApp();
  if (!suggestion) return null;
  // these send a templated question: stream its answer like a typed one
  const asks = suggestion.action === "review" || suggestion.action === "follow_up";
  return (
    <>
      <Button
        variant="primary"
        icon={SUGGESTION_ICONS[suggestion.action] ?? Sparkles}
        className="wide"
        disabled={Boolean(pending)}
        onClick={() =>
          runStep({
            action: `Suggestion: ${suggestion.label}`,
            label: asks ? "Finding the answer in the video…" : "One moment…",
            payload: { accept_suggestion: true },
            expect: { type: "ask_question" },
            stream: asks,
          })
        }
      >
        {suggestion.label}
      </Button>
      <Caption>
        <Lightbulb size={13} aria-hidden /> {suggestion.reason}
      </Caption>
    </>
  );
}

export function Questions({ view, pause }: { view: SessionView; pause: PauseOf<"ask_question"> }) {
  const { runStep, pending, config } = useApp();
  const turns = view.conversation;
  const videoTitle = pause.video?.title || "the video";
  const newest = turns[turns.length - 1];
  const expect = { type: "ask_question", question_no: pause.question_no };
  const answering = pending?.stream && pending.threadId === view.thread_id ? pending : null;
  return (
    <>
      <PretestScore values={view.values} />
      <PlanCard values={view.values} />
      <VideoPanel values={view.values} />
      <Turns turns={turns} threshold={view.threshold} />
      <PracticeResult result={pause.formative_result} />
      <Message who="agent">
        <p>
          {turns.length ? (
            <>
              Any more doubts about <strong>{videoTitle}</strong>? Ask below. Or would you like to watch another video, or are you
              ready for the wrapup test?
            </>
          ) : (
            <>
              Watch <strong>{videoTitle}</strong> above, then ask me anything you didn't understand. When you're done, you can watch
              another video or take the wrapup test.
            </>
          )}
        </p>
        <SuggestionButton suggestion={pause.suggestion} />
        <div className="row split">
          <Button
            icon={ListVideo}
            disabled={Boolean(pending)}
            onClick={() => runStep({ action: "Watch another video", label: "Loading the video recommendations…", payload: { more_videos: true }, expect })}
          >
            Watch another video
          </Button>
          <Button
            variant="primary"
            icon={Flag}
            disabled={Boolean(pending)}
            onClick={() => runStep({ action: "Take the wrapup test", label: "Preparing the post-test…", payload: { end: true }, expect })}
          >
            Take the wrapup test
          </Button>
        </div>
      </Message>
      <Caption>
        Question {pause.question_no} of at most {config.data?.max_questions ?? "—"} this session.
      </Caption>
      {newest && <AutoRead key={`${view.thread_id}-${turns.length}`} id={`${view.thread_id}-${turns.length}`} text={newest.response} />}
      {answering && (
        <div aria-live="polite">
          {answering.question && (
            <Message who="user">
              <p>{answering.question}</p>
              <SpokenNote heard={answering.heard} />
            </Message>
          )}
          <Message who="agent">
            {answering.preview ? <Md>{`${answering.preview} ▌`}</Md> : <Spinner>Finding the answer in the video…</Spinner>}
          </Message>
        </div>
      )}
      <QuestionBox
        placeholder={`Ask a doubt about ${videoTitle}…`}
        disabled={Boolean(pending)}
        onAsk={(question, heard) =>
          runStep({ action: "Ask question", label: "Finding the answer in the video…", payload: { query: question }, expect, stream: true, question, heard })
        }
      />
    </>
  );
}
