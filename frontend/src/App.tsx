import { Menu, X } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { PAGE_TITLES, Sidebar } from "./components/Sidebar";
import { Alert, Button, Caption, Spinner } from "./components/ui";
import { Adaptation } from "./pages/Adaptation";
import { Capabilities } from "./pages/Capabilities";
import { Dashboard } from "./pages/Dashboard";
import { History } from "./pages/History";
import { Knowledge } from "./pages/Knowledge";
import { Login } from "./pages/Login";
import { LearningSession } from "./pages/session";
import { Monitoring } from "./pages/Monitoring";
import { Profile } from "./pages/Profile";
import { QuickAsk } from "./pages/QuickAsk";
import { Recommendations } from "./pages/Recommendations";
import { Research } from "./pages/Research";
import { useApp, type PageId } from "./state";

const PAGES: Record<PageId, () => ReactNode> = {
  dashboard: Dashboard,
  session: LearningSession,
  "quick-ask": QuickAsk,
  profile: Profile,
  knowledge: Knowledge,
  videos: Recommendations,
  monitoring: Monitoring,
  adaptation: Adaptation,
  history: History,
  capabilities: Capabilities,
  research: Research,
};

function Content() {
  const { page, go, allowedPages, status, learners, ids, refreshStatus } = useApp();
  const allowed = allowedPages.includes(page);
  useEffect(() => {
    if (!allowed) go(allowedPages[0]); // e.g. a student opening /dashboard lands on their learning session
  }, [allowed, allowedPages, go]);
  if (!allowed) return <Spinner>Opening…</Spinner>;
  const failure = status.error ?? (learners.data ? undefined : learners.error);
  if (failure) {
    return (
      <Alert kind="error">
        <p>{failure}</p>
        <Caption>Check the server's log, that it runs from the repository root, and that data/ is writable.</Caption>
        <Button onClick={refreshStatus}>Try again</Button>
      </Alert>
    );
  }
  if (!status.data) return <Spinner>Connecting to the agent, database and vector store…</Spinner>;
  if (!status.data.db.ok) {
    return (
      <Alert kind="error">
        Database unavailable ({status.data.db.url}): {status.data.db.error}
      </Alert>
    );
  }
  if (!learners.data) return <Spinner>Loading learners…</Spinner>;
  const Page = PAGES[page];
  return <Page key={ids.learner ?? ""} />; // a learner switch starts every page afresh
}

export function App() {
  const { auth, checkAuth, signIn } = useApp();
  if (auth.phase === "signed-out") return <Login onSignedIn={signIn} />;
  if (auth.phase === "checking") {
    return (
      <div className="login">
        {auth.error ? (
          <Alert kind="error">
            <p>{auth.error}</p>
            <Button onClick={() => void checkAuth()}>Try again</Button>
          </Alert>
        ) : (
          <Spinner>Connecting…</Spinner>
        )}
      </div>
    );
  }
  return <SignedIn />;
}

function SignedIn() {
  const { page, flashes, dismiss, pending } = useApp();
  const [menu, setMenu] = useState(false);
  useEffect(() => {
    document.title = `${PAGE_TITLES[page][0]} · QoE Educational Assistant`;
  }, [page]);
  return (
    <div className="layout">
      <button type="button" className="menu-toggle" aria-label={menu ? "Close menu" : "Open menu"} aria-expanded={menu} onClick={() => setMenu(!menu)}>
        {menu ? <X size={20} /> : <Menu size={20} />}
      </button>
      <Sidebar open={menu} onNavigate={() => setMenu(false)} />
      <main>
        {flashes.map((f) => (
          <div key={f.id} className="flash">
            <Alert kind={f.kind}>{f.message}</Alert>
            <button type="button" className="icon-button" aria-label="Dismiss" onClick={() => dismiss(f.id)}>
              <X size={16} />
            </button>
          </div>
        ))}
        <Content />
        {pending && !(pending.stream && page === "session") && (
          <div className="busy-bar">
            <Spinner>{pending.label}</Spinner>
          </div>
        )}
      </main>
    </div>
  );
}
