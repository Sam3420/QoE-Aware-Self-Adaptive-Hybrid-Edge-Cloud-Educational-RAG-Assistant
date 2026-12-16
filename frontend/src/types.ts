// Shapes of the JSON the Python server sends (webapi/).

export type Role = "admin" | "student";

export interface Me {
  auth_enabled: boolean;
  user: { username: string; role: Role; learner_id: string | null; display_name: string | null };
}

export interface Learner {
  id: string;
  display_name: string | null;
  preferred_language: string | null;
  competency_level: string | null;
  interests: string[];
  learning_preferences: { explanation_style?: string | null; detail_level?: string | null };
  created_at: string;
}

export interface Options {
  languages: string[];
  levels: string[];
  catalogue: { topic_id: string; label: string }[];
}

export interface Provider {
  provider: "local" | "cloud";
  model: string;
  available: boolean;
  how_checked: string;
}

export interface Status {
  db: { ok: boolean; url: string; counts: Record<string, number>; error: string | null };
  providers: Provider[];
  embedder: string;
  topics_total: number;
  topics_ready: number;
}

export interface Health {
  ok: boolean;
  latency_ms: number | null;
  error?: string;
}

export interface Config {
  embedding_backend: string;
  local_llm: string;
  cloud_llm: string;
  api_llm: string;
  crag_threshold: number;
  crag_min_chunk_score: number;
  max_questions: number;
  knn_k: number;
  coach_mode: CoachMode;
  min_experiences: number;
  epsilon: number;
  probe_method: string;
  probe_url: string;
  probe_timeout_s: number;
  youtube_key_set: boolean;
  rec_missing_feature_prior: number;
  speech: {
    stt_problem: string | null;
    tts_problem: string | null;
    stt_backend: string;
    stt_max_seconds: number;
    voices: string[];
    voice: string;
    speed: number;
  };
}

export interface Activity {
  stats: { total: number; completed: number; failed: number; avg_latency_ms: number | null };
  agent_sessions: number;
}

export interface Step {
  ok: boolean;
  thread_id: string | null;
  trace: { step: number; node: string; detail: string }[];
  elapsed_ms: number;
  error: string | null;
  error_traceback: string | null;
}

export interface QaLog {
  question_no: number;
  query: string;
  retrieval_query: string;
  model_used: string;
  policy_id?: string | null;
  network?: string | null;
  latency_ms: number;
  gen_latency_ms: number;
  retrieval_score: number;
  crag_retries: number;
  n_chunks: number;
  preferred_route: string;
  delivery?: string | null;
  deadline_ms?: number | null;
  policy_switch?: string | null;
  escalated?: boolean;
  escalation_stage?: string | null;
  escalation_reason?: string | null;
  draft_model?: string | null;
  check_supported?: boolean | null;
  check_score?: number | null;
  check_ms?: number | null;
  error?: string | null;
  video_title?: string | null;
  scaffold?: { style?: string; support?: string; why?: string } | null;
}

export interface Chunk {
  chunk_id: string | number;
  score: number;
  source: string;
  text: string;
}

export interface Turn {
  log: QaLog;
  response: string | null;
  chunks: Chunk[];
}

export interface RuntimeConfig {
  route: string;
  top_k: number;
  max_retries: number;
  threshold?: number;
}

export interface Video {
  video_id?: string;
  title?: string;
  url?: string;
  n_chunks?: number;
  reused_index?: boolean;
  replaces?: { title: string } | null;
  caption_type?: string;
}

export interface Evaluation {
  status?: string;
  reason?: string;
  qoe_after: number;
  delta_qoe: number;
  sre_after: number;
  delta_sre: number;
  reward: number;
  utility_after: number;
  predicted_utility: number | null;
  baseline_used?: boolean;
  qoe_components?: Record<string, number | null>;
  sre_components?: Record<string, number | null>;
  qoe_coverage?: number | null;
  metrics?: Record<string, number | null>;
  lq?: { value?: number | null; source?: string; answers?: number; reason?: string } | null;
  sre_notes?: string[];
  adaptation?: Adaptation | null;
}

export interface Adaptation {
  start_policy: string;
  start_network: string;
  switches: number;
  hedges: number;
  drift: number;
  segments: {
    first_question: number;
    last_question: number;
    policy_id: string;
    network: string;
    mean_latency_ms: number | null;
    hedges: number;
    fallbacks: number;
    switch_reason?: string | null;
  }[];
}

export interface ReviewItem {
  question_no: number;
  question: string;
  options: string[];
  answer: string;
  post_answer: string | null;
  pre_answer?: string | null;
  post_correct: boolean;
  pre_correct: boolean | null;
  explanation: string | null;
  concept: string;
}

export interface Reflection {
  status: string;
  summary: string;
  goals: { concept_id: string; name: string; met: boolean; before: number; after: number }[];
  concepts: { concept_id: string; name: string; before: number; after: number }[];
  formative_checks: number;
  suggestions_shown?: number;
  suggestions_accepted?: number;
  goal_completion_rate?: number | null;
  coach_mode: string;
}

export type CoachMode = "rules" | "off";

export interface SessionValues {
  student_id: string;
  coach_mode?: CoachMode | null;
  session_id: string;
  topic_id: string;
  competency: string | null;
  pre_score: number | null;
  post_score: number | null;
  pre_result: { correct?: number; total?: number; competency?: string };
  post_review: { items?: ReviewItem[]; note?: string; correct?: number; total?: number } | null;
  video: Video | null;
  resource_id: string | null;
  session_plan: {
    goals?: { concept_id: string; name: string; reason: string; description: string }[];
    query?: { concepts?: string[] };
  } | null;
  progress: { goals?: { concept_id: string; status: string }[]; suggestion?: string | null } | null;
  context: { rtt_ms: number | null; cpu: number; mem: number; last_qoe: number | null } | null;
  similar_exps: Record<string, unknown>[] | null;
  policy_id: string | null;
  runtime_config: RuntimeConfig | null;
  decision_reason: string | null;
  question_policy: {
    policy_id?: string;
    runtime_config?: RuntimeConfig;
    since?: number;
    reason?: string;
    network?: string;
  } | null;
  qa_log: QaLog[] | null;
  evaluation: Evaluation | null;
  reflection: Reflection | null;
  rating: number | null;
  session_errors: string[] | null;
  profile: { language: string | null };
}

export interface Mcq {
  question_no: number;
  question: string;
  options: string[];
  concept?: string | null;
  reason?: string | null;
}

export interface VideoItem {
  item_id: string;
  rank: number;
  title: string;
  url: string;
  thumbnail_url?: string | null;
  channel_title?: string | null;
  duration_s?: number | null;
  score: number;
  evidence_level?: string;
  caption_language?: string | null;
  caption_type?: string | null;
  explanation?: string | null;
  covers?: string[] | null;
  watched?: boolean;
  unavailable?: string | null;
}

export interface Plan {
  mode?: string;
  previous?: { pre_score?: number | null; post_score?: number | null; date?: string } | null;
  weak_concepts?: string[] | null;
}

export interface Suggestion {
  action: string;
  concept_id?: string | null;
  label: string;
  reason: string;
}

export interface FormativeFeedback {
  correct: boolean;
  answer: string;
  your_answer: string | null;
  explanation: string;
}

export interface FormativeResult {
  concept: string;
  total?: number;
  correct?: number;
  note?: string;
  results?: FormativeFeedback[];
}

type Pause<T extends string, F> = { type: T; error?: string; prompt?: string } & F;

export type Interrupt =
  | Pause<"select_topic", { topics: { topic_id: string; label: string }[] }>
  | Pause<"pre_test", { items: Mcq[]; plan?: Plan }>
  | Pause<
      "select_video",
      {
        items: VideoItem[];
        status?: string | null;
        errors?: string[];
        strategy_id?: string | null;
        decision_reason?: string | null;
        notice?: string | null;
        watched?: { video_id: string; title?: string }[];
      }
    >
  | Pause<
      "ask_question",
      {
        question_no: number;
        video?: Video | null;
        suggestion?: Suggestion | null;
        formative_result?: FormativeResult | null;
      }
    >
  | Pause<
      "formative_check",
      {
        concept: string;
        index: number;
        total: number;
        item: { item_id: string; question: string; options: string[] };
        feedback?: FormativeFeedback | null;
      }
    >
  | Pause<"post_test_and_feedback", { items: Mcq[] }>;

export type PauseOf<T extends Interrupt["type"]> = Extract<Interrupt, { type: T }>;

export interface SessionView {
  thread_id: string;
  values: SessionValues;
  interrupt: Interrupt | null;
  next: string[];
  finished: boolean;
  topic_label: string | null;
  topic_title: string | null;
  engine: string;
  start_network: string | null;
  threshold: number;
  weighted_metrics: string[];
  conversation: Turn[];
  experience: { id: string; policy_id: string; reward: number | null } | null;
  feedback: { rating: number | null; comment: string | null }[];
}

export interface Assessment {
  created_at: string;
  topic_id: string;
  type: string;
  score: number | null;
  competency: string | null;
  session_id: string | null;
}

export interface Mastery {
  vocabulary_status: string | null;
  error: string | null;
  rows: {
    concept_id: string;
    concept: string;
    description: string;
    mastery: number;
    attempts: number;
    correct: number;
    covered: number;
    in_vocabulary: boolean;
  }[];
  session_results: Record<string, { "pre-test"?: boolean[]; "post-test"?: boolean[] }>;
}

export interface Interaction {
  id: string;
  occurred_at: string;
  user_input: string;
  assistant_output: string | null;
  response_latency_ms: number | null;
  model_provider: string | null;
  model_name: string | null;
  status: string;
  error_message: string | null;
  runtime_configuration_id: string;
  runtime_configuration: Record<string, unknown> | null;
}

export interface HistoryRow {
  id: string;
  started_at: string;
  kind: string;
  is_agent: boolean;
  finished: boolean;
  topic_id: string | null;
  policy_id: string | null;
  questions: number;
  pre_score: number | null;
  post_score: number | null;
}

export interface Topics {
  embedder: string;
  index_dir: string;
  topics: {
    topic_id: string;
    label: string;
    source: string | null;
    exists: boolean;
    compatible: boolean;
    n_chunks: number | null;
    dim: number | null;
    embedding_model: string | null;
    error: string | null;
    bank: string | null;
  }[];
}

export interface Retrieval {
  query: string;
  chunks: Chunk[];
  top_score: number;
  n_discarded: number;
}

export interface Reading {
  time: string;
  cpu: number;
  mem: number;
  rtt_ms: number | null;
  rtt_error: string | null;
}

export interface Experience {
  id: string;
  created_at: string;
  session_id: string;
  topic_id: string;
  policy_id: string;
  utility_before: number | null;
  utility_after: number | null;
  reward: number | null;
  qoe_before: number | null;
  qoe_after: number | null;
  rtt_ms?: number | null;
  cpu?: number | null;
  mem?: number | null;
  competency_num?: number | null;
  last_qoe?: number | null;
}

export interface AdaptationMemory {
  policies: Record<string, unknown>[];
  experiences: Experience[];
  usable: number;
}

export interface RecommenderStatus {
  configured: boolean;
  transcripts_enabled: boolean;
  quota_used: number;
  quota_daily: number;
  topics: { topic_id: string; label: string }[];
}

export interface Needs {
  gap_concepts?: string[];
  assessment_type?: string | null;
}

export interface Recommendation {
  item_id: string;
  rank: number;
  title: string;
  url: string;
  thumbnail_url?: string | null;
  channel_title?: string | null;
  duration_s?: number | null;
  published_at?: string | null;
  evidence_level: string;
  caption_language?: string | null;
  caption_type?: string | null;
  transcript_status: string;
  score: number;
  evidence_coverage: number | null;
  explanation: string;
  score_breakdown: Record<string, number | null>;
  transcript_evidence?: {
    excerpts: { start: number; end: number; similarity: number; text: string }[];
    concepts_covered: Record<string, number>;
    concepts_missing: string[];
    on_topic_seconds: number;
    n_chunks: number;
  } | null;
}

export interface Run {
  id: string;
  student_id: string;
  topic_id: string;
  objective: string;
  query: string;
  strategy_id: string;
  decision_reason: string;
  strategy: { name?: string };
  request: { filtered?: Record<string, unknown>[] };
  status: string;
  errors: string[];
  metrics: {
    timings: Record<string, number>;
    quota_units: number;
    rates: Record<string, number | null>;
  };
  reward: number | null;
  created_at: string;
  recommendations: Recommendation[];
}

export interface Outcome {
  metrics: Record<
    string,
    { value: number | null; numerator: number | null; denominator: number | null; definition: string; note?: string | null }
  >;
  qoe_signals: Record<string, Record<string, number | null>>;
  reward: number | null;
}

export interface SurveyQuestion {
  id: string;
  text: string;
  coach_only?: boolean;
}

export interface Survey {
  questions: SurveyQuestion[];
  answers: Record<string, number | string | null> | null;
}

export type ResearchRow = Record<string, string | number | boolean | null> & {
  participant: string;
  session_id: string;
  coach_mode: CoachMode | null;
  finished: boolean;
};
