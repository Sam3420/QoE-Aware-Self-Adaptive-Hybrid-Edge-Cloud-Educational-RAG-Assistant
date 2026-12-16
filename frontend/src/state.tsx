// What the whole app shares: which learner and sessions are selected (mirrored into the URL so a reload restores
// them), live status, the open learning session and the agent step that is running. Everything shown is re-read from
// the server; only ids and preferences are kept in the browser.
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { api, ApiError, checkHealth, errorText, onSignedOut, streamStep, type Heard } from "./api";
import type { CoachMode, Config, Health, Learner, Me, Reading, SessionView, Status, Step } from "./types";
import { useLoad } from "./useLoad";

export const PAGE_IDS = [
  "dashboard",
  "session",
  "quick-ask",
  "profile",
  "knowledge",
  "videos",
  "monitoring",
  "adaptation",
  "history",
  "capabilities",
  "research",
] as const;
export type PageId = (typeof PAGE_IDS)[number];

// What a student may open (the server enforces the same split: webapi/auth.py STUDENT_ROUTES).
export const STUDENT_PAGES: readonly PageId[] = ["session", "profile", "history"];

export interface Auth {
  phase: "checking" | "signed-out" | "signed-in";
  me?: Me;
  error?: string; // the server could not be reached while checking
}

export interface Ids {
  learner: string | null;
  session: string | null; // LearningSession id == agent thread id
  api_session: string | null; // LearningSession used for plain text questions
}
const ID_KEYS = ["learner", "session", "api_session"] as const;

export type FlashKind = "success" | "info" | "warning" | "error";

export interface Pending {
  threadId: string;
  label: string;
  stream: boolean; // an answer is being written
  preview: string; // answer text streamed so far
  question?: string;
  heard?: Heard;
}

export interface StepRequest {
  action: string; // shown with the result, e.g. "Submit warmup test"
  label: string; // shown while it runs
  payload: Record<string, unknown>;
  expect: Record<string, unknown>; // the interrupt being answered: the server refuses a stale reply
  stream?: boolean;
  question?: string;
  heard?: Heard;
}

export interface Voice {
  auto: boolean;
  voice: string | null;
  speed: number | null;
}

function stored<T>(key: string, fallback: T): T {
  try {
    const value = localStorage.getItem(key);
    return value ? { ...fallback, ...JSON.parse(value) } : fallback;
  } catch {
    return fallback;
  }
}

function remember(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* private mode: the URL still carries the ids */
  }
}

function readIds(): Ids {
  const query = new URLSearchParams(location.search);
  if (ID_KEYS.some((k) => query.get(k))) {
    return { learner: query.get("learner"), session: query.get("session"), api_session: query.get("api_session") };
  }
  return stored<Ids>("qoe.ids", { learner: null, session: null, api_session: null });
}

function readPage(): PageId {
  const name = location.pathname.split("/")[1] as PageId;
  return PAGE_IDS.includes(name) ? name : "dashboard";
}

function useAppState() {
  const [page, setPage] = useState<PageId>(readPage);
  const [ids, setIds] = useState<Ids>(readIds);
  const [flashes, setFlashes] = useState<{ id: number; kind: FlashKind; message: string }[]>([]);
  const flashId = useRef(0);

  const flash = useCallback((kind: FlashKind, message: string) => {
    const id = ++flashId.current;
    setFlashes((all) => [...all.filter((f) => f.message !== message), { id, kind, message }]);
  }, []);
  const dismiss = useCallback((id: number) => setFlashes((all) => all.filter((f) => f.id !== id)), []);

  useEffect(() => {
    const query = new URLSearchParams();
    for (const key of ID_KEYS) if (ids[key]) query.set(key, ids[key]!);
    const search = query.size ? `?${query}` : "";
    history.replaceState(null, "", `/${page}${search}`);
    remember("qoe.ids", ids);
  }, [page, ids]);

  useEffect(() => {
    const back = () => setPage(readPage());
    addEventListener("popstate", back);
    return () => removeEventListener("popstate", back);
  }, []);

  const go = useCallback((next: PageId) => {
    history.pushState(null, "", `/${next}${location.search}`);
    setPage(next);
    setFlashes([]);
    scrollTo(0, 0);
  }, []);

  const setId = useCallback((key: keyof Ids, value: string | null) => setIds((old) => ({ ...old, [key]: value })), []);

  // ---- sign-in ------------------------------------------------------------------------------
  const [auth, setAuth] = useState<Auth>({ phase: "checking" });
  const checkAuth = useCallback(async () => {
    try {
      setAuth({ phase: "signed-in", me: await api.get<Me>("/auth/me") });
    } catch (error) {
      setAuth(error instanceof ApiError && error.status === 401 ? { phase: "signed-out" } : { phase: "checking", error: errorText(error) });
    }
  }, []);
  useEffect(() => {
    void checkAuth();
    onSignedOut(() => setAuth({ phase: "signed-out" })); // an expired cookie mid-use brings the sign-in back
  }, [checkAuth]);
  const signedIn = auth.phase === "signed-in" ? auth.me : undefined;
  const role = signedIn?.user.role ?? null;
  const isAdmin = role === "admin";
  const allowedPages: readonly PageId[] = isAdmin ? PAGE_IDS : STUDENT_PAGES;

  const signIn = useCallback((me: Me) => setAuth({ phase: "signed-in", me }), []);
  useEffect(() => {
    // ids remembered in this browser may belong to someone else: start clean when another user signs in
    if (!signedIn) return;
    const previous = stored<{ username: string | null }>("qoe.user", { username: null }).username;
    if (previous === signedIn.user.username) return;
    remember("qoe.user", { username: signedIn.user.username });
    setIds({ learner: signedIn.user.role === "student" ? signedIn.user.learner_id : null, session: null, api_session: null });
  }, [signedIn]);
  const signOut = useCallback(async () => {
    try {
      await api.post("/auth/logout");
    } finally {
      setIds({ learner: null, session: null, api_session: null });
      setAuth({ phase: "signed-out" });
    }
  }, []);

  // ---- server status (loaded once signed in; keyed by user so another login re-reads them) ---------
  const user = signedIn?.user.username ?? null;
  const learners = useLoad<Learner[]>(user && `learners-${user}`, () => api.get("/learners"));
  const status = useLoad<Status>(user && `status-${user}`, () => api.get("/status"));
  const config = useLoad<Config>(user && `config-${user}`, () => api.get("/config"));
  const health = useLoad<Health>("health", checkHealth);
  const refreshStatus = () => {
    status.reload();
    health.reload();
    learners.reload();
  };

  // ---- the open learning session ------------------------------------------------------------
  const [session, setSession] = useState<{ id: string | null; view?: SessionView; error?: string; missing?: boolean }>({
    id: null,
  });
  const sessionRef = useRef(ids.session);
  sessionRef.current = ids.session;
  const refreshSession = useCallback(async () => {
    const id = sessionRef.current;
    if (!id) {
      setSession({ id: null });
      return;
    }
    try {
      const view = await api.get<SessionView>(`/agent-sessions/${encodeURIComponent(id)}`);
      if (sessionRef.current === id) setSession({ id, view });
    } catch (error) {
      if (sessionRef.current === id) {
        setSession({ id, error: errorText(error), missing: error instanceof ApiError && error.status === 404 });
      }
    }
  }, []);
  useEffect(() => {
    void refreshSession();
  }, [ids.session, refreshSession]);
  const current = session.id === ids.session ? session : { id: ids.session };

  // ---- agent steps --------------------------------------------------------------------------
  const [pending, setPending] = useState<Pending | null>(null);
  const [lastStep, setLastStep] = useState<{ threadId: string; action: string; step: Step } | null>(null);
  const busy = useRef(false);

  const startSession = async (learnerId: string, coachMode?: CoachMode) => {
    if (busy.current) return;
    busy.current = true;
    setPending({ threadId: "", label: "Creating the session…", stream: false, preview: "" });
    try {
      const step = await api.post<Step>("/agent-sessions", { learner_id: learnerId, coach_mode: coachMode });
      setLastStep({ threadId: step.thread_id ?? "", action: "Start session", step });
      if (step.thread_id) setId("session", step.thread_id);
    } catch (error) {
      flash("error", `Start session failed: ${errorText(error)}`);
    } finally {
      busy.current = false;
      setPending(null);
    }
  };

  const runStep = async (request: StepRequest) => {
    const threadId = ids.session;
    if (!threadId || busy.current) return;
    busy.current = true;
    const { action, label, payload, expect, stream, question, heard } = request;
    setPending({ threadId, label, stream: Boolean(stream), preview: "", question, heard });
    try {
      const step = stream
        ? await streamStep(threadId, { payload, expect }, (token) =>
            setPending((p) => p && { ...p, preview: token === null ? "" : p.preview + token }),
          )
        : await api.post<Step>(`/agent-sessions/${encodeURIComponent(threadId)}/resume`, { payload, expect });
      setLastStep({ threadId, action, step });
    } catch (error) {
      flash("error", `${action} failed: ${errorText(error)}`);
    } finally {
      await refreshSession(); // show where the agent is now before the buttons come back
      busy.current = false;
      setPending(null);
    }
  };

  // ---- page-level memory that should survive navigation -------------------------------------
  const [recRun, setRecRun] = useState<string | null>(null);
  const [recPreset, setRecPreset] = useState<{ topic: string; session: string } | null>(null);
  const [readings, setReadings] = useState<Reading[]>([]);
  const [voice, setVoiceState] = useState<Voice>(() => stored<Voice>("qoe.voice", { auto: false, voice: null, speed: null }));
  const setVoice = (next: Partial<Voice>) =>
    setVoiceState((old) => {
      const merged = { ...old, ...next };
      remember("qoe.voice", merged);
      return merged;
    });

  const switchLearner = useCallback(
    (learner: string | null) => {
      setIds((old) => (old.learner === learner ? old : { learner, session: null, api_session: null }));
      setLastStep(null);
      setRecRun(null);
      setRecPreset(null);
    },
    [],
  );

  // a student always works as their own learner
  const ownLearner = signedIn?.user.role === "student" ? signedIn.user.learner_id : null;
  useEffect(() => {
    if (ownLearner && ids.learner !== ownLearner) switchLearner(ownLearner);
  }, [ownLearner, ids.learner, switchLearner]);

  // a restored learner id that is no longer in the database (checked once, against the first list)
  const checked = useRef(false);
  useEffect(() => {
    if (checked.current || !learners.data) return;
    checked.current = true;
    if (ids.learner && !learners.data.some((l) => l.id === ids.learner)) {
      flash("warning", `Learner ${ids.learner} no longer exists in the database.`);
      switchLearner(null);
    }
  }, [ids.learner, learners.data, flash, switchLearner]);

  const learner = learners.data?.find((l) => l.id === ids.learner) ?? null;

  return {
    auth, checkAuth, signIn, signOut, role, isAdmin, allowedPages,
    page, go, ids, setId, switchLearner, flashes, flash, dismiss,
    learners, learner, status, config, health, refreshStatus,
    session: current, refreshSession,
    pending, runStep, startSession, lastStep, setLastStep,
    recRun, setRecRun, recPreset, setRecPreset, readings, setReadings, voice, setVoice,
  };
}

const AppContext = createContext<ReturnType<typeof useAppState> | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  return <AppContext.Provider value={useAppState()}>{children}</AppContext.Provider>;
}

export function useApp() {
  const value = useContext(AppContext);
  if (!value) throw new Error("useApp needs <AppProvider>");
  return value;
}
