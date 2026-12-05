// Panels shown above the current step of a learning session.
import {
  ArrowLeftRight,
  CheckCircle2,
  CircleDashed,
  Flag,
  History,
  MessagesSquare,
  MonitorPlay,
  WifiOff,
  type LucideIcon,
} from "lucide-react";
import { ms, pct, safeUrl, title, youtubeEmbed } from "../../format";
import type { Plan, SessionValues, SessionView } from "../../types";
import { Alert, Badge, Caption, Card, Expander, Metric, type Tone } from "../../components/ui";

export function PolicyPanel({ view }: { view: SessionView }) {
  const values = view.values;
  const config = values.runtime_config;
  if (!values.policy_id || !config) return null;
  const now = values.question_policy;
  const context = values.context;
  const down = view.start_network === "down";
  const switched = Boolean(now?.policy_id) && now?.policy_id !== values.policy_id;
  return (
    <Card>
      <div className="metrics">
        <Metric label="Policy (session start)" value={values.policy_id} />
        <Metric label="Route" value={config.route} />
        <Metric label="top_k" value={config.top_k} />
        <Metric label="CRAG retries" value={config.max_retries} />
        <Metric label="Competency" value={values.competency || "—"} />
      </div>
      <Caption>
        Engine: <strong>{view.engine}</strong> (POLICY_ENGINE) · Decision: <em>{values.decision_reason}</em>
      </Caption>
      {switched ? (
        <Alert kind="warning" icon={ArrowLeftRight}>
          <strong>
            Now answering with {now!.policy_id} ({now!.runtime_config?.route} route)
          </strong>{" "}
          since question {now!.since}: {now!.reason}. The session's first policy, {values.policy_id}, is still the one stored as the
          experience.
        </Alert>
      ) : (
        now?.network && (
          <Caption>
            Network status (background check): {now.network}. The policy switches by itself if the cloud becomes unreachable.
          </Caption>
        )
      )}
      {context && (
        <Caption>
          Context measured at session start: RTT {down ? "unreachable" : ms(context.rtt_ms)} ({view.start_network} network) · CPU{" "}
          {pct(context.cpu)} · memory {pct(context.mem)} · last QoE {context.last_qoe ?? "—"}
        </Caption>
      )}
      {context && down && config.route === "local" && !switched && (
        <Alert kind="info" icon={WifiOff}>
          The cloud was unreachable when the policy was chosen, so only local policies were allowed. Once the network is confirmed
          good again (2 checks in a row), the next question switches to the best cloud-capable policy.
        </Alert>
      )}
    </Card>
  );
}

/** The warmup test result, once scored (the answers stay hidden until the wrapup test). */
export function PretestScore({ values }: { values: SessionValues }) {
  const result = values.pre_result;
  if (values.pre_score === null || values.pre_score === undefined || result?.total === undefined) return null;
  return (
    <Card>
      <div className="metrics">
        <Metric label="Warmup test score" value={`${result.correct} / ${result.total}`} />
        <Metric label="Starting level" value={title(String(result.competency ?? "—"))} />
        <Caption>
          You got {pct(values.pre_score)} right. The correct answers and explanations are shown after the wrapup test, which asks
          these same questions again, so you can see what you learned in this session.
        </Caption>
      </div>
    </Card>
  );
}

const GOAL_STATUS: Record<string, [Tone, LucideIcon]> = {
  "not started": ["off", CircleDashed],
  "covered by video": ["info", MonitorPlay],
  discussed: ["warn", MessagesSquare],
  practised: ["ok", CheckCircle2],
};

/** This session's goals (agent plan_session) and, once questions start, progress on each (monitor_progress). */
export function PlanCard({ values }: { values: SessionValues }) {
  const goals = values.session_plan?.goals ?? [];
  if (!goals.length) return null;
  const progress = new Map((values.progress?.goals ?? []).map((g) => [g.concept_id, g.status]));
  return (
    <Card className="plan">
      <h3>
        <Flag size={16} aria-hidden /> Your goals for this session
      </h3>
      <ul className="goals">
        {goals.map((goal) => {
          const status = progress.get(goal.concept_id);
          const [tone, icon] = GOAL_STATUS[status ?? ""] ?? ["off", CircleDashed];
          return (
            <li key={goal.concept_id}>
              <div>
                <strong>{goal.name}</strong> · {goal.reason}
                <Caption>{goal.description}</Caption>
              </div>
              {status && (
                <Badge tone={tone} icon={icon}>
                  {title(status)}
                </Badge>
              )}
            </li>
          );
        })}
      </ul>
      {values.progress?.suggestion ? (
        <Caption>{values.progress.suggestion}</Caption>
      ) : (
        Boolean(values.session_plan?.query?.concepts?.length) && <Caption>The videos below were searched for these goals.</Caption>
      )}
    </Card>
  );
}

export function PlanBanner({ plan }: { plan: Plan }) {
  if (plan.mode !== "returning") {
    return (
      <Alert kind="info" icon={Flag}>
        <strong>First time on this topic.</strong> This short quiz finds your starting level, so explanations match it.
      </Alert>
    );
  }
  const previous = plan.previous ?? {};
  const scores = (
    [
      ["warmup test", previous.pre_score],
      ["wrapup test", previous.post_score],
    ] as const
  )
    .filter(([, score]) => score !== null && score !== undefined)
    .map(([label, score]) => `${label} ${pct(score)}`)
    .join(" → ");
  // Small models sometimes write a sentence as the concept name; keep the banner readable.
  const weak = (plan.weak_concepts ?? []).slice(0, 4).map((c) => (c.length <= 40 ? c : `${c.slice(0, 37).trimEnd()}…`));
  return (
    <Alert kind="info" icon={History}>
      <strong>Welcome back.</strong> Last time on this topic ({String(previous.date ?? "").slice(0, 10)}): {scores || "no score"}.{" "}
      {weak.length ? (
        <>
          This quiz re-checks what you missed and adds new questions on <strong>{weak.join(", ")}</strong>.
        </>
      ) : (
        "You got everything right last time, so this quiz uses new questions."
      )}
    </Alert>
  );
}

export function YouTube({ url, start = 0, label }: { url: string | undefined; start?: number; label: string }) {
  const src = youtubeEmbed(url, start);
  if (!src) {
    return safeUrl(url) ? (
      <a href={safeUrl(url)} target="_blank" rel="noreferrer">
        Open the video
      </a>
    ) : null;
  }
  return (
    <iframe
      className="video"
      src={src}
      title={label}
      referrerPolicy="strict-origin-when-cross-origin"
      allow="accelerometer; autoplay; encrypted-media; gyroscope; picture-in-picture; fullscreen"
      allowFullScreen
    />
  );
}

export function VideoPanel({ values }: { values: SessionValues }) {
  const video = values.video;
  if (!values.resource_id || !video) return null;
  return (
    <Expander title={`Video: ${video.title}`} icon={MonitorPlay} open>
      <YouTube url={video.url} label={`YouTube video: ${video.title}`} />
      <Caption>
        Answers are retrieved from this video's transcript (index <code>{values.resource_id}</code>
        {video.n_chunks ? `, ${video.n_chunks} chunks` : ""}
        {video.reused_index ? ", reused from an earlier session" : ""}).
      </Caption>
      {video.replaces && (
        <Alert kind="info" icon={ArrowLeftRight}>
          '{video.replaces.title}' had no usable transcript, so the next recommendation is used.
        </Alert>
      )}
    </Expander>
  );
}
