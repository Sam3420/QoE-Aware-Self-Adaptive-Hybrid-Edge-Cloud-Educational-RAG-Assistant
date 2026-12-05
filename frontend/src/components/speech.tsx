// Accessibility: ask by voice (mic button in the question box) and listen to answers (text-to-speech).
// Typing always works; the mic is offered when the server has speech-to-text installed and enabled.
import { Mic, SendHorizontal, Square, Volume2, VolumeX, MicOff } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { errorText, synthesize, transcribe, type Heard } from "../api";
import { toWav } from "../audio";
import { title } from "../format";
import { useApp } from "../state";
import { Alert, Button, Caption, Spinner } from "./ui";

function Player({ text }: { text: string }) {
  const { voice, ids } = useApp();
  const [url, setUrl] = useState<string>();
  const [error, setError] = useState<string>();

  useEffect(() => {
    let live = true;
    let made: string | undefined;
    setUrl(undefined);
    setError(undefined);
    synthesize({ text: text.slice(0, 20000), voice: voice.voice, speed: voice.speed, learner: ids.learner, session: ids.session })
      .then((blob) => {
        if (!live) return;
        made = URL.createObjectURL(blob);
        setUrl(made);
      })
      .catch((e) => live && setError(errorText(e)));
    return () => {
      live = false;
      if (made) URL.revokeObjectURL(made);
    };
    // the learner and session ids only label the trace
  }, [text, voice.voice, voice.speed]);

  if (error) return <Alert kind="error" icon={VolumeX}>{error}</Alert>;
  return url ? <audio controls autoPlay src={url} /> : <Spinner>Preparing audio…</Spinner>;
}

function useTtsReady(): boolean {
  return useApp().config.data?.speech.tts_problem === null;
}

/** "Listen" reads the text aloud (nothing when text-to-speech is unavailable). */
export function ListenButton({ text }: { text: string | null | undefined }) {
  const ready = useTtsReady();
  const [playing, setPlaying] = useState(false);
  if (!text || !ready) return null;
  return (
    <div className="listen">
      <Button variant="link" icon={Volume2} onClick={() => setPlaying(true)}>
        Listen
      </Button>
      {playing && <Player text={text} />}
    </div>
  );
}

const alreadyRead = new Set<string>();

/** Read a new answer aloud once (accessibility setting). Give it `key={id}` too. */
export function AutoRead({ text, id }: { text: string | null | undefined; id: string }) {
  const { voice } = useApp();
  const ready = useTtsReady();
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!voice.auto || !ready || !text || alreadyRead.has(id)) return;
    alreadyRead.add(id);
    setPlaying(true);
  }, [voice.auto, ready, text, id]);
  return playing && text ? <Player text={text} /> : null;
}

export function SpokenNote({ heard }: { heard?: Heard }) {
  if (!heard) return null;
  return (
    <Caption>
      <Mic size={13} aria-hidden /> Asked by voice ({heard.duration_s.toFixed(0)} s, transcribed in{" "}
      {(heard.latency_ms / 1000).toFixed(1)} s)
    </Caption>
  );
}

export function QuestionBox({
  placeholder,
  maxLength = 2000,
  disabled,
  session,
  onAsk,
}: {
  placeholder: string;
  maxLength?: number;
  disabled?: boolean;
  session?: string | null; // the session the speech trace belongs to (default: the learning session)
  onAsk: (question: string, heard?: Heard) => void;
}) {
  const { config, ids } = useApp();
  const speech = config.data?.speech;
  const mic = speech?.stt_problem === null && Boolean(navigator.mediaDevices?.getUserMedia);
  const [text, setText] = useState("");
  const [recorder, setRecorder] = useState<MediaRecorder | null>(null);
  const [listening, setListening] = useState(false);
  const [problem, setProblem] = useState<{ kind: "warning" | "error"; message: string }>();
  const latest = useRef({ text, onAsk });
  latest.current = { text, onAsk };
  const recording = useRef<MediaRecorder | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      recording.current?.stop();
    };
  }, []);

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    const question = text.trim();
    if (!question || disabled || listening || recorder) return;
    setText("");
    setProblem(undefined);
    onAsk(question);
  };

  const record = async () => {
    setProblem(undefined);
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
      setProblem({ kind: "error", message: `The microphone is not available (${errorText(e)}). You can type your question.` });
      return;
    }
    const next = new MediaRecorder(stream);
    const parts: Blob[] = [];
    // stop just before the server's limit
    const limit = setTimeout(() => next.state === "recording" && next.stop(), ((speech?.stt_max_seconds ?? 60) - 0.5) * 1000);
    next.ondataavailable = (e) => parts.push(e.data);
    next.onstop = async () => {
      clearTimeout(limit);
      stream.getTracks().forEach((t) => t.stop());
      recording.current = null;
      if (!mounted.current) return;
      setRecorder(null);
      setListening(true);
      try {
        const wav = await toWav(new Blob(parts, { type: next.mimeType }));
        const heard = await transcribe(wav, ids.learner, session === undefined ? ids.session : session);
        const question = [latest.current.text.trim(), heard.text.trim()].filter(Boolean).join(" ");
        if (!question) {
          setProblem({ kind: "warning", message: "No speech was heard in the recording. Please try again closer to the microphone, or type." });
        } else if (mounted.current) {
          setText("");
          latest.current.onAsk(question.slice(0, maxLength), heard);
        }
      } catch (e) {
        setProblem({ kind: "error", message: errorText(e) });
      } finally {
        setListening(false);
      }
    };
    next.start();
    recording.current = next;
    setRecorder(next);
  };

  return (
    <div className="question-box">
      {problem && <Alert kind={problem.kind} icon={MicOff}>{problem.message}</Alert>}
      {listening && <Spinner>Listening to your question…</Spinner>}
      <form onSubmit={submit}>
        <textarea
          aria-label={placeholder}
          placeholder={mic ? `${placeholder} (or tap the mic)` : placeholder}
          value={text}
          rows={1}
          maxLength={maxLength}
          disabled={disabled}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
          }}
        />
        {mic && (
          <button
            type="button"
            className={`icon-button ${recorder ? "recording" : ""}`}
            aria-label={recorder ? "Stop recording" : "Ask by voice"}
            title={recorder ? "Stop recording" : "Ask by voice"}
            disabled={disabled || listening}
            onClick={() => (recorder ? recorder.stop() : void record())}
          >
            {recorder ? <Square size={18} /> : <Mic size={18} />}
          </button>
        )}
        <button type="submit" className="icon-button send" aria-label="Send" title="Send" disabled={disabled || !text.trim()}>
          <SendHorizontal size={18} />
        </button>
      </form>
    </div>
  );
}

const ACCENTS: Record<string, string> = { af: "US female", am: "US male", bf: "UK female", bm: "UK male" };

export function VoiceSettings() {
  const { config, voice, setVoice } = useApp();
  const speech = config.data?.speech;
  if (!speech) return <Caption>Loading…</Caption>;
  const speed = voice.speed ?? speech.speed;
  return (
    <>
      <Caption>
        {speech.stt_problem
          ? `Voice questions unavailable: ${speech.stt_problem}.`
          : !navigator.mediaDevices
            ? "Voice questions need a secure page (http://localhost or https)."
            : `Tap the mic in the question box to ask by voice${speech.stt_backend === "sravaani" ? " in English or an Indian language." : " (English)."}`}
      </Caption>
      {speech.tts_problem ? (
        <Caption>Read-aloud unavailable: {speech.tts_problem}.</Caption>
      ) : (
        <>
          <label className="check">
            <input type="checkbox" checked={voice.auto} onChange={(e) => setVoice({ auto: e.target.checked })} />
            Read answers aloud automatically
          </label>
          <label className="field">
            <span>Voice</span>
            <select value={voice.voice ?? speech.voice} onChange={(e) => setVoice({ voice: e.target.value })}>
              {speech.voices.map((v) => (
                <option key={v} value={v}>
                  {ACCENTS[v.slice(0, 2)] ?? v} · {title(v.slice(3))}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Speaking speed: {speed.toFixed(1)}</span>
            <input type="range" min={0.6} max={1.4} step={0.1} value={speed} onChange={(e) => setVoice({ speed: Number(e.target.value) })} />
          </label>
        </>
      )}
    </>
  );
}
