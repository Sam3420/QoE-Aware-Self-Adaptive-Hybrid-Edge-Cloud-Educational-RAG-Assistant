// Steps where the learner chooses: the topic, then the video to learn from.
import { ArrowRight, Ban, CheckCircle2, Flag, Languages, ListChecks, MonitorPlay, RefreshCw, Square, WifiOff } from "lucide-react";
import { useState } from "react";
import { api } from "../../api";
import { ChatSession } from "../../components/ChatSession";
import { Alert, Button, Caption, Card, Expander, Loading } from "../../components/ui";
import { clock, pct, safeUrl } from "../../format";
import { useApp } from "../../state";
import type { Assessment, PauseOf, SessionView, Topics, VideoItem } from "../../types";
import { useLoad } from "../../useLoad";
import { PlanCard, PretestScore } from "./panels";

export function SelectTopic({ learnerId, pause }: { learnerId: string; pause: PauseOf<"select_topic"> }) {
  const { runStep, pending } = useApp();
  const [topic, setTopic] = useState(pause.topics[0]?.topic_id ?? "");
  const assessments = useLoad<Assessment[]>(`assessments-${learnerId}`, () => api.get(`/learners/${learnerId}/assessments`));
  const topics = useLoad<Topics>("topics", () => api.get("/topics"));
  const last = assessments.data?.find((a) => a.topic_id === topic);
  const index = topics.data?.topics.find((t) => t.topic_id === topic);
  return (
    <>
      <h2>Choose a topic</h2>
      <label className="field">
        <span>Topic</span>
        <select value={topic} onChange={(e) => setTopic(e.target.value)}>
          {pause.topics.map((t) => (
            <option key={t.topic_id} value={t.topic_id}>
              {t.label}
            </option>
          ))}
        </select>
      </label>
      {assessments.data && (
        <Caption>
          {last
            ? `You have studied this topic before (last ${last.type}-test ${pct(last.score)}). Your warmup test will re-check what you missed and add new questions.`
            : "First time on this topic: you will start with the standard warmup test."}
        </Caption>
      )}
      {index && !(index.exists && index.compatible) && (
        <Caption>
          The topic's lesson notes ({index.source ?? "missing"}) will be indexed first; they ground the warmup test and wrapup test
          questions.
        </Caption>
      )}
      <Button
        variant="primary"
        icon={ArrowRight}
        disabled={!topic || Boolean(pending)}
        onClick={() =>
          runStep({
            action: "Choose topic",
            label: "Preparing the topic and planning your warmup test (writing questions can take a minute)…",
            payload: { topic_id: topic },
            expect: { type: "select_topic" },
          })
        }
      >
        Continue to the warmup test
      </Button>
    </>
  );
}

function VideoCard({ item }: { item: VideoItem }) {
  const { runStep, pending } = useApp();
  const captions = item.caption_language ? ` · captions ${item.caption_language} (${item.caption_type})` : "";
  return (
    <Card className="video-card">
      {safeUrl(item.thumbnail_url) && <img src={safeUrl(item.thumbnail_url)} alt="" loading="lazy" />}
      <div>
        <h3>
          {item.rank}.{" "}
          <a href={safeUrl(item.url)} target="_blank" rel="noreferrer">
            {item.title}
          </a>
        </h3>
        <Caption>
          {item.channel_title || "—"} · {clock(item.duration_s || null)} · score {item.score.toFixed(2)} · evidence:{" "}
          {item.evidence_level}
          {captions}
        </Caption>
        {String(item.caption_type ?? "").includes("translated") && (
          <p className="caption warn-text">
            <Languages size={13} aria-hidden /> Captions are YouTube's machine translation; answers from this video may be less
            accurate.
          </p>
        )}
        {item.explanation && <Caption>{item.explanation}</Caption>}
        {item.covers && (
          <Caption>
            <ListChecks size={13} aria-hidden /> Covers: {item.covers.join(", ") || "none of your concepts"}
          </Caption>
        )}
        {item.watched && (
          <p className="caption ok-text">
            <CheckCircle2 size={13} aria-hidden /> Already watched this session
          </p>
        )}
        {item.unavailable ? (
          <Alert kind="warning" icon={Ban}>
            Can't be used for questions: {item.unavailable}
          </Alert>
        ) : (
          <Button
            variant="primary"
            icon={MonitorPlay}
            disabled={Boolean(pending)}
            onClick={() =>
              runStep({
                action: "Choose video",
                label:
                  "Fetching the transcript and building the video's index (first time only), then measuring context and selecting a policy…",
                payload: { item_id: item.item_id },
                expect: { type: "select_video" },
              })
            }
          >
            Learn from this video
          </Button>
        )}
      </div>
    </Card>
  );
}

/** Questions while choosing a video: the plain text route (no retrieval), one chat per learning session.
 *  Doubts about a video's content are asked after choosing it, where answers come from its transcript. */
function GeneralQuestions({ threadId, learnerId }: { threadId: string; learnerId: string }) {
  const { health } = useApp();
  const storageKey = `qoe.general.${threadId}`;
  const [chatId, setChatId] = useState<string | null>(() => localStorage.getItem(storageKey));
  return (
    <>
      <h2>Ask a question</h2>
      <Caption>
        Ask anything about the topic while you choose a video. Answers come from the cloud model without the lesson videos; after
        choosing a video, your doubts are answered from that video.
      </Caption>
      {health.data && !health.data.ok && <Caption>Unavailable: {health.data.error}</Caption>}
      <ChatSession
        learnerId={learnerId}
        chatId={chatId}
        onChatId={(id) => {
          setChatId(id);
          if (id) localStorage.setItem(storageKey, id);
          else localStorage.removeItem(storageKey);
        }}
        placeholder="Ask about the topic…"
        waiting="Thinking…"
        disabled={health.data?.ok === false}
      />
    </>
  );
}

export function SelectVideo({ view, pause }: { view: SessionView; pause: PauseOf<"select_video"> }) {
  const { runStep, pending, config } = useApp();
  const values = view.values;
  const watched = pause.watched ?? [];
  // videos the assistant can teach from first; those without a usable transcript are kept, but out of the way
  const usable = pause.items.filter((i) => !i.unavailable);
  const unusable = pause.items.filter((i) => i.unavailable);
  const blocked = unusable.some((i) => String(i.unavailable).toLowerCase().includes("block"));
  const endLabel = watched.length ? "Take the wrapup test" : "End session";
  if (!config.data) return <Loading error={config.error} />;
  return (
    <>
      <PretestScore values={values} />
      <PlanCard values={values} />
      {watched.length ? (
        <>
          <h2>Watch another video</h2>
          <Caption>Watched so far: {watched.map((v) => v.title || v.video_id).join(" · ")}</Caption>
        </>
      ) : (
        <h2>Choose a video to learn from</h2>
      )}
      <Caption>
        Recommended for <strong>{view.topic_title}</strong>, your level ({values.competency || "unknown"}) and language (
        {values.profile.language ?? "—"}). Strategy {pause.strategy_id || "—"}: {pause.decision_reason || "—"}
      </Caption>
      {pause.notice && <Alert kind="warning">{pause.notice}</Alert>}
      {pause.status && pause.status !== "ok" && <Alert kind="error">Recommendation status: {pause.status}</Alert>}
      {pause.errors?.map((error) => <Caption key={error}>Note: {error}</Caption>)}
      {!pause.items.length && <Alert kind="info">No videos were found. Try new recommendations or end the session.</Alert>}
      {blocked ? (
        <Alert kind="warning" icon={WifiOff}>
          YouTube is temporarily blocking caption requests from this network, so the assistant can't check or read these videos'
          transcripts right now. Requests resume automatically after about 15 minutes (then use "Find other videos"); switching
          network, e.g. to a phone hotspot, usually helps at once.
        </Alert>
      ) : (
        pause.items.length > 0 &&
        !usable.length && <Alert kind="warning">None of these videos has a transcript the assistant can use. Try "Find other videos".</Alert>
      )}
      {usable.map((item) => (
        <VideoCard key={item.item_id} item={item} />
      ))}
      {unusable.length > 0 && (
        <Expander
          icon={Ban}
          title={`${unusable.length} video(s) can't be used for questions${blocked ? " right now (YouTube block)" : " (no usable transcript)"}`}
        >
          {unusable.map((item) => (
            <VideoCard key={item.item_id} item={item} />
          ))}
        </Expander>
      )}
      <div className="row split">
        <Button
          icon={RefreshCw}
          disabled={Boolean(pending)}
          onClick={() =>
            runStep({ action: "New recommendations", label: "Searching YouTube again…", payload: { refresh: true }, expect: { type: "select_video" } })
          }
        >
          Find other videos
        </Button>
        <Button
          icon={watched.length ? Flag : Square}
          disabled={Boolean(pending)}
          onClick={() => runStep({ action: endLabel, label: "One moment…", payload: { end: true }, expect: { type: "select_video" } })}
        >
          {endLabel}
        </Button>
      </div>
      <GeneralQuestions threadId={view.thread_id} learnerId={values.student_id} />
    </>
  );
}
