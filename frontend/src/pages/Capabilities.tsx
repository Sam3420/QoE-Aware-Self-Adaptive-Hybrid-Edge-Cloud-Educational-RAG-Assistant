// What the source code implements today.
import { PageHeader, Table } from "../components/ui";

// Verified against the source code, not the README. Update when a phase lands.
const CAPABILITIES: [string, string, string][] = [
  ["Learner profiles, sessions, interactions (Phase 1)", "Implemented", "app/db/models, app/db/repositories/learning_trace.py"],
  ["Text assistant over HTTP (Phase 2)", "Implemented", "app/api/routes/interactions.py → AssistantService → Groq"],
  ["Personalization fields (Phase 3)", "Partial", "Stored by update_learner_personalization; only preferred language reaches the agent prompt"],
  ["Topic catalogue: NCERT Class 10 biology chapters (the only topics a session offers)", "Implemented", "knowledge_prep/catalog.py + knowledge_prep/samples/*.txt (project-written lesson notes, not textbook text)"],
  ["Warmup test every session, planned from the learner's history", "Implemented", "app/services/pretest_planning.py (retest missed questions, unseen questions on weak concepts), mcq.extend_topic_items (LLM tops up the bank), agent plan_pretest node"],
  ["Wrapup test on the session's warmup test questions + feedback", "Implemented", "app/services/posttest.py (needs an LLM to generate the bank)"],
  ["YouTube recommendations (Phase 4)", "Implemented (needs YOUTUBE_API_KEY)", "services/youtube/ (Data API v3 search.list + videos.list, youtube-transcript-api adapter, ranking), agent/recommendations.py (R1-R3 strategy kNN), recommendation_* tables, /api/learners/{id}/recommendations"],
  ["Session flow: topic → warmup test → recommended video → transcript index → Q&A", "Implemented (needs YOUTUBE_API_KEY)", "agent/nodes/resources.py (select_topic, recommend_videos, select_video, prepare_knowledge), agent/knowledge.py; a video is indexed once as yt_<video_id> and stored in educational_resources"],
  ["Knowledge prep + FAISS RAG (Phase 5)", "Implemented", "Video transcripts (youtube-transcript-api) → clean → chunk → embed → FAISS; topic lesson notes (knowledge_prep/samples) are indexed only to ground the topic-level warmup/wrapup test"],
  ["CRAG grading + corrective retrieval (Phase 6)", "Implemented", "services/crag.py, agent/routing.py"],
  ["Speech-to-text: ask by voice (Phase 7)", "Implemented (needs requirements-speech.txt)", "services/speech/stt.py (SraVaani 1.0 or distil-whisper), POST /api/speech/stt, the mic in every question box"],
  ["Text-to-speech: read answers aloud (Phase 8)", "Implemented (needs requirements-speech.txt)", "services/speech/tts.py (Kokoro-82M, ONNX), POST /api/speech/tts, the Listen buttons"],
  ["Monitoring: CPU, memory, RTT (Phase 9)", "Implemented", "services/monitoring.py"],
  ["QoE / SRE / reward evaluation (Phase 9)", "Implemented (some inputs unavailable)", "metrics/qoe.py, sre.py, utility.py, reward.py, ewm.py; agent/session_metrics.py maps measurements (LLM/STT/TTS quality have no source; sentiment and energy are labelled estimates)"],
  ["Experience memory (Phase 10)", "Implemented", "app/services/experience.py, experiences table"],
  ["Adaptive policy selection (Phase 11)", "Implemented", "agent/policy_engine.py: FAISS retrieval of similar states, similarity-weighted utility per action, ε-greedy"],
  ["Confidence-aware escalation policy P5", "Implemented (check needs GROQ_API_KEY)", "agent/escalation.py: local SLM first; cloud LLM when retrieval confidence is low or a grounding check by a small cloud model rejects the local answer (docs/escalation_policy.md)"],
  ["Hybrid local/cloud routing (Phase 12)", "Implemented", "services/llm_router.py + agent llm_router node; local = Ollama, cloud = Groq, extractive fallback"],
  ["Local model hosting (Phase 13)", "Depends on setup", "Uses an Ollama server if one is running with LOCAL_LLM_MODEL pulled"],
];

export function Capabilities() {
  return (
    <>
      <PageHeader title="System capabilities" kicker="Implementation status">
        What the current source code does, verified file by file.
      </PageHeader>
      <Table
        label="Capabilities"
        rows={CAPABILITIES.map(([capability, status, evidence]) => ({ capability, status, evidence }))}
        columns={[{ key: "capability", wide: true }, { key: "status" }, { key: "evidence", wide: true }]}
      />
    </>
  );
}
