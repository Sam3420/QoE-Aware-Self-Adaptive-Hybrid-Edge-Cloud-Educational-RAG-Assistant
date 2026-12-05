// A plain text-question conversation (POST /sessions/{id}/interactions/text-question), stored per interaction.
import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, errorText, type Heard } from "../api";
import type { Interaction } from "../types";
import { ApiTurn, Message } from "./chat";
import { QuestionBox, SpokenNote } from "./speech";
import { Alert, Caption, Spinner } from "./ui";

function describe(error: unknown): { message: string; interactionId?: string } {
  if (!(error instanceof ApiError)) return { message: errorText(error) };
  if (error.status !== 503) return { message: error.message, interactionId: error.interactionId };
  const hint = error.message === "Assistant provider is not configured." ? " Set GROQ_API_KEY in the server's .env." : "";
  return { message: `LLM provider unavailable: ${error.message}${hint}`, interactionId: error.interactionId };
}

export function ChatSession({
  learnerId,
  chatId,
  onChatId,
  placeholder,
  waiting,
  disabled,
  emptyNote,
}: {
  learnerId: string;
  chatId: string | null; // a LearningSession row, created with the first question
  onChatId: (id: string | null) => void;
  placeholder: string;
  waiting: string;
  disabled?: boolean;
  emptyNote?: string;
}) {
  const [rows, setRows] = useState<Interaction[]>([]);
  const [sending, setSending] = useState<{ question: string; heard?: Heard }>();
  const [failure, setFailure] = useState<{ message: string; interactionId?: string }>();
  const latest = useRef(0);

  const load = useCallback(
    async (id: string | null) => {
      const turn = ++latest.current;
      if (!id) {
        setRows([]);
        return;
      }
      try {
        const next = await api.get<Interaction[]>(`/learners/${learnerId}/chat-sessions/${encodeURIComponent(id)}`);
        if (turn === latest.current) setRows(next);
      } catch (error) {
        if (turn !== latest.current) return;
        if (error instanceof ApiError && error.status === 404) onChatId(null);
        else setFailure(describe(error));
      }
    },
    [learnerId],
  );

  useEffect(() => {
    void load(chatId);
  }, [chatId, load]);

  const ask = async (question: string, heard?: Heard) => {
    setSending({ question, heard });
    setFailure(undefined);
    let id = chatId;
    try {
      if (!id) {
        id = (await api.post<{ session_id: string }>(`/learners/${learnerId}/chat-sessions`)).session_id;
        onChatId(id);
      }
      await api.post(`/sessions/${id}/interactions/text-question`, { question });
    } catch (error) {
      setFailure(describe(error));
    } finally {
      await load(id); // a failed question is stored too
      setSending(undefined);
    }
  };

  return (
    <>
      {chatId && !rows.length && !sending && emptyNote && <Caption>{emptyNote}</Caption>}
      {rows.map((row) => (
        <ApiTurn key={row.id} row={row} />
      ))}
      {sending && (
        <>
          <Message who="user">
            <p>{sending.question}</p>
            <SpokenNote heard={sending.heard} />
          </Message>
          <Spinner>{waiting}</Spinner>
        </>
      )}
      {failure && (
        <Alert kind="error">
          {failure.message}
          {failure.interactionId && (
            <Caption>
              The backend recorded this failure as interaction <code>{failure.interactionId}</code> (shown above).
            </Caption>
          )}
        </Alert>
      )}
      <QuestionBox placeholder={placeholder} maxLength={4000} disabled={disabled || Boolean(sending)} session={chatId} onAsk={ask} />
    </>
  );
}
