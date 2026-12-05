// Quick ask: the plain text-question route (no retrieval or personalization).
import { Plus } from "lucide-react";
import { ChatSession } from "../components/ChatSession";
import { Alert, Button, Caption, Id, PageHeader } from "../components/ui";
import { useApp } from "../state";

export function QuickAsk() {
  const { learner, ids, setId, health, config } = useApp();
  const model = config.data?.api_llm ?? "the configured model";
  const down = health.data?.ok === false;
  return (
    <>
      <PageHeader title="Quick ask" kicker="FastAPI · POST /api/sessions/{id}/interactions/text-question">
        Sends your question to the backend's AssistantService, which calls the Groq model <code>{model}</code> and stores the
        interaction. This route has no retrieval or personalization; use Learning session for the RAG agent.
      </PageHeader>
      {!learner ? (
        <Alert kind="info">Select or create a learner in the sidebar first.</Alert>
      ) : (
        <>
          {down && <Alert kind="error">Backend unavailable: {health.data?.error}</Alert>}
          {ids.api_session ? (
            <div className="row between">
              <p>
                API chat session <Id value={ids.api_session} />
              </p>
              <Button icon={Plus} onClick={() => setId("api_session", null)}>
                New API chat session
              </Button>
            </div>
          ) : (
            <Caption>A learning session is created for you when you send the first question.</Caption>
          )}
          <ChatSession
            key={learner.id}
            learnerId={learner.id}
            chatId={ids.api_session}
            onChatId={(id) => setId("api_session", id)}
            placeholder="Ask the assistant…"
            waiting={`Waiting for the backend and ${model}…`}
            disabled={down}
            emptyNote="No interactions recorded in this session yet."
          />
        </>
      )}
    </>
  );
}
