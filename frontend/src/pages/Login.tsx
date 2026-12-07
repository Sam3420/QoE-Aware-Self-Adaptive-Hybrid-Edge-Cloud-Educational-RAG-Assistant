// Sign-in screen, shown when the server has login on and nobody is signed in (webapi/auth.py).
import { LogIn } from "lucide-react";
import { useState, type FormEvent } from "react";
import { api, errorText } from "../api";
import { Alert, Button, Caption } from "../components/ui";
import type { Me } from "../types";

export function Login({ onSignedIn }: { onSignedIn: (me: Me) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!username.trim() || !password) {
      setError("Enter your username and password.");
      return;
    }
    setBusy(true);
    setError(undefined);
    try {
      onSignedIn(await api.post<Me>("/auth/login", { username: username.trim(), password }));
    } catch (e) {
      setError(errorText(e));
      setPassword("");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login">
      <form className="card login-card stack" onSubmit={submit}>
        <div>
          <div className="brand">QoE-Aware Educational RAG Assistant</div>
          <div className="brand-sub">Sign in to continue</div>
        </div>
        <label className="field">
          <span>Username</span>
          <input autoFocus autoComplete="username" value={username} maxLength={64} onChange={(e) => setUsername(e.target.value)} />
        </label>
        <label className="field">
          <span>Password</span>
          <input type="password" autoComplete="current-password" value={password} maxLength={256} onChange={(e) => setPassword(e.target.value)} />
        </label>
        {error && <Alert kind="error">{error}</Alert>}
        <Button type="submit" variant="primary" icon={LogIn} busy={busy}>
          Sign in
        </Button>
        <Caption>Your login was given to you by the study team. Ask them if you have lost it.</Caption>
      </form>
    </div>
  );
}
