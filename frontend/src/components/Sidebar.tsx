// Learner selection, navigation, the open sessions, live status and accessibility settings.
import {
  Accessibility,
  Activity,
  BrainCircuit,
  FlaskConical,
  GraduationCap,
  History,
  LayoutDashboard,
  Library,
  ListChecks,
  LogOut,
  MessageSquare,
  MonitorPlay,
  RefreshCw,
  User,
  UserPlus,
  type LucideIcon,
} from "lucide-react";
import { useState, type FormEvent } from "react";
import { api, errorText } from "../api";
import { ms, shortId } from "../format";
import { PAGE_IDS, useApp, type PageId } from "../state";
import { VoiceSettings } from "./speech";
import { Alert, Badge, Button, Caption, Expander, Id, Json } from "./ui";

export const PAGE_TITLES: Record<PageId, [string, LucideIcon]> = {
  dashboard: ["Dashboard", LayoutDashboard],
  session: ["Learning session", GraduationCap],
  "quick-ask": ["Quick ask (API)", MessageSquare],
  profile: ["Learner profile", User],
  knowledge: ["Knowledge & retrieval", Library],
  videos: ["Video recommendations", MonitorPlay],
  monitoring: ["Monitoring", Activity],
  adaptation: ["Adaptation & memory", BrainCircuit],
  history: ["History", History],
  capabilities: ["System capabilities", ListChecks],
  research: ["Research data", FlaskConical],
};

function LearnerPicker() {
  const { learners, ids, switchLearner, flash } = useApp();
  const [adding, setAdding] = useState(false);
  const [name, setName] = useState("");
  const [error, setError] = useState<string>();
  const [saving, setSaving] = useState(false);

  const create = async (event: FormEvent) => {
    event.preventDefault();
    if (!name.trim()) {
      setError("Enter a display name.");
      return;
    }
    setSaving(true);
    setError(undefined);
    try {
      const { id } = await api.post<{ id: string }>("/learners", { display_name: name.trim() });
      learners.reload();
      switchLearner(id);
      flash("success", `Learner '${name.trim()}' created and stored (${id}).`);
      setName("");
      setAdding(false);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="sidebar-block">
      <label className="field">
        <span>Learner</span>
        <select value={ids.learner ?? ""} onChange={(e) => switchLearner(e.target.value || null)}>
          <option value="">— Select a learner —</option>
          {learners.data?.map((l) => (
            <option key={l.id} value={l.id}>
              {l.display_name || "Unnamed"} · {shortId(l.id)}
            </option>
          ))}
        </select>
      </label>
      {learners.error && <Alert kind="error">{learners.error}</Alert>}
      <Button icon={UserPlus} onClick={() => setAdding(!adding)} aria-expanded={adding}>
        New learner
      </Button>
      {adding && (
        <form className="stack" onSubmit={create}>
          <label className="field">
            <span>Display name</span>
            <input autoFocus value={name} maxLength={80} onChange={(e) => setName(e.target.value)} />
          </label>
          {error && <Alert kind="error">{error}</Alert>}
          <Button type="submit" variant="primary" busy={saving}>
            Create learner
          </Button>
        </form>
      )}
      {ids.session && (
        <Caption>
          Active agent session <Id value={shortId(ids.session)} />
        </Caption>
      )}
      {ids.api_session && (
        <Caption>
          API chat session <Id value={shortId(ids.api_session)} />
        </Caption>
      )}
    </div>
  );
}

function SystemStatus() {
  const { status, health, refreshStatus } = useApp();
  const db = status.data?.db;
  return (
    <div className="sidebar-block">
      <h2>System status</h2>
      {health.data &&
        (health.data.ok ? (
          <Badge tone="ok">API connected · {ms(health.data.latency_ms)}</Badge>
        ) : (
          <>
            <Badge tone="error">API unavailable</Badge>
            <Caption>{health.data.error}</Caption>
          </>
        ))}
      {db &&
        (db.ok ? (
          <Badge tone="ok">Database · {db.counts.learners ?? 0} learners</Badge>
        ) : (
          <>
            <Badge tone="error">Database error</Badge>
            <Caption>{db.error}</Caption>
          </>
        ))}
      {status.data?.providers.map((p) => {
        const label = p.provider === "local" ? "Local (edge)" : "Cloud";
        return (
          <Badge key={p.provider} tone={p.available ? "ok" : "off"}>
            {label}: {p.available ? p.model : "unavailable"}
          </Badge>
        );
      })}
      <Button icon={RefreshCw} onClick={refreshStatus}>
        Refresh status
      </Button>
    </div>
  );
}

function Account() {
  const { auth, signOut, isAdmin } = useApp();
  const me = auth.me;
  if (!me?.auth_enabled) return null; // login off: nothing to sign out of
  return (
    <div className="sidebar-block">
      <Caption>
        Signed in as <strong>{me.user.display_name || me.user.username}</strong> ({isAdmin ? "admin" : "student"})
      </Caption>
      <Button icon={LogOut} onClick={() => void signOut()}>
        Sign out
      </Button>
    </div>
  );
}

export function Sidebar({ open, onNavigate }: { open: boolean; onNavigate: () => void }) {
  const { page, go, status, config, isAdmin, allowedPages } = useApp();
  const c = config.data;
  return (
    <aside className={`sidebar ${open ? "open" : ""}`}>
      <div>
        <div className="brand">QoE-Aware Educational RAG Assistant</div>
        <div className="brand-sub">Self-adaptive hybrid edge-cloud learning agent</div>
      </div>
      <nav aria-label="Pages">
        {PAGE_IDS.filter((id) => allowedPages.includes(id)).map((id) => {
          const [label, Icon] = PAGE_TITLES[id];
          return (
            <a
              key={id}
              href={`/${id}`}
              aria-current={page === id ? "page" : undefined}
              onClick={(e) => {
                if (e.ctrlKey || e.metaKey || e.shiftKey) return; // let the browser open a new tab
                e.preventDefault();
                go(id);
                onNavigate();
              }}
            >
              <Icon size={18} aria-hidden />
              {label}
            </a>
          );
        })}
      </nav>
      <Account />
      {isAdmin && <LearnerPicker />}
      {isAdmin && <SystemStatus />}
      <Expander title="Accessibility" icon={Accessibility}>
        <VoiceSettings />
      </Expander>
      {isAdmin && (
      <Expander title="Runtime configuration">
        <Caption>Read from config.py / app/core/config.py (.env). Restart the server after editing .env.</Caption>
        <Json
          value={
            c && {
              api_url: `${location.origin}/api`,
              embedding: status.data?.embedder,
              local_llm: c.local_llm,
              "cloud_llm (agent, Groq)": c.cloud_llm,
              "api_llm (text questions, Groq)": c.api_llm,
              crag_threshold: c.crag_threshold,
              max_questions: c.max_questions,
              knn_k: c.knn_k,
              min_experiences: c.min_experiences,
              epsilon: c.epsilon,
            }
          }
        />
      </Expander>
      )}
    </aside>
  );
}
