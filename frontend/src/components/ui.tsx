// Small building blocks used by every page.
import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  CircleAlert,
  Construction,
  Info,
  Loader2,
  type LucideIcon,
} from "lucide-react";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Step } from "../types";
import { ms } from "../format";

export function PageHeader({ title, kicker, children }: { title: string; kicker: string; children?: ReactNode }) {
  return (
    <header className="page-header">
      <div className="kicker">{kicker}</div>
      <h1>{title}</h1>
      {children && <p className="caption">{children}</p>}
    </header>
  );
}

export type Tone = "ok" | "warn" | "error" | "off" | "stub" | "info";
// Status is never shown by color alone: every badge has an icon and a word.
const BADGE_ICONS: Record<Tone, LucideIcon> = {
  ok: CheckCircle2, warn: AlertTriangle, error: CircleAlert, off: Ban, stub: Construction, info: Info,
};

export function Badge({ tone, children, icon }: { tone: Tone; children: ReactNode; icon?: LucideIcon }) {
  const Icon = icon ?? BADGE_ICONS[tone];
  return (
    <span className={`badge badge-${tone}`}>
      <Icon size={14} aria-hidden />
      <span>{children}</span>
    </span>
  );
}

const ALERT_ICONS = { info: Info, success: CheckCircle2, warning: AlertTriangle, error: CircleAlert };

export function Alert({
  kind,
  icon,
  children,
}: {
  kind: keyof typeof ALERT_ICONS;
  icon?: LucideIcon;
  children: ReactNode;
}) {
  const Icon = icon ?? ALERT_ICONS[kind];
  return (
    <div className={`alert alert-${kind}`} role={kind === "error" ? "alert" : "status"}>
      <Icon size={18} aria-hidden />
      <div>{children}</div>
    </div>
  );
}

export function Button({
  variant = "default",
  icon: Icon,
  busy,
  children,
  className = "",
  disabled,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "default" | "primary" | "link"; icon?: LucideIcon; busy?: boolean }) {
  return (
    <button type="button" {...props} disabled={disabled || busy} className={`button button-${variant} ${className}`}>
      {busy ? <Loader2 size={16} className="spin" aria-hidden /> : Icon && <Icon size={16} aria-hidden />}
      {children}
    </button>
  );
}

export function Spinner({ children }: { children: ReactNode }) {
  return (
    <div className="spinner" role="status">
      <Loader2 size={18} className="spin" aria-hidden />
      <span>{children}</span>
    </div>
  );
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`card ${className}`}>{children}</section>;
}

export function Metric({
  label,
  value,
  delta,
  tone,
  help,
}: {
  label: string;
  value: ReactNode;
  delta?: string;
  tone?: "up" | "down" | "plain";
  help?: string;
}) {
  const direction = tone ?? (delta?.startsWith("-") ? "down" : "up");
  return (
    <div className="metric" title={help}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      {delta && <div className={`metric-delta delta-${direction}`}>{delta}</div>}
    </div>
  );
}

export function Expander({
  title,
  icon: Icon,
  open,
  children,
}: {
  title: ReactNode;
  icon?: LucideIcon;
  open?: boolean;
  children: ReactNode;
}) {
  return (
    <details className="expander" open={open}>
      <summary>
        {Icon && <Icon size={16} aria-hidden />}
        <span>{title}</span>
      </summary>
      <div className="expander-body">{children}</div>
    </details>
  );
}

export interface Column<R> {
  key: string;
  label?: string;
  help?: string;
  render?: (row: R) => ReactNode;
  wide?: boolean; // long text: wraps and gets room
}

function cell(value: unknown): ReactNode {
  if (value === null || value === undefined || value === "") return <span className="muted">—</span>;
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "number") return Number.isInteger(value) ? value : Number(value.toFixed(4));
  if (typeof value === "object") return <code>{JSON.stringify(value)}</code>;
  return String(value);
}

/** A table; without `columns`, every key of the first row is shown. */
export function Table<R extends object>({
  rows,
  columns,
  label,
}: {
  rows: R[];
  columns?: Column<R>[];
  label: string;
}) {
  const shown: Column<R>[] = columns ?? Object.keys(rows[0] ?? {}).map((key) => ({ key }));
  return (
    <div className="table-wrap" tabIndex={0}>
      <table aria-label={label}>
        <thead>
          <tr>
            {shown.map((c) => (
              <th key={c.key} title={c.help}>
                {c.label ?? c.key}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {shown.map((c) => (
                <td key={c.key} className={c.wide ? "wide" : undefined}>
                  {c.render ? c.render(row) : cell((row as Record<string, unknown>)[c.key])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Progress({ value, digits = 2 }: { value: number | null | undefined; digits?: number }) {
  if (value === null || value === undefined) return <span className="muted">—</span>;
  return (
    <span className="progress">
      <progress max={1} value={Math.min(1, Math.max(0, value))} />
      <span>{value.toFixed(digits)}</span>
    </span>
  );
}

export const Md = ({ children }: { children: string }) => (
  <div className="markdown">
    <Markdown remarkPlugins={[remarkGfm]}>{children}</Markdown>
  </div>
);

export const Json = ({ value }: { value: unknown }) => <pre className="json">{JSON.stringify(value, null, 2)}</pre>;

export const Id = ({ value }: { value: string | null | undefined }) => <code className="id">{value || "—"}</code>;

export const Caption = ({ children }: { children: ReactNode }) => <p className="caption">{children}</p>;

/** Loading and failure of a page's data. */
export function Loading({ error, label = "Loading…" }: { error?: string; label?: string }) {
  return error ? <Alert kind="error">{error}</Alert> : <Spinner>{label}</Spinner>;
}

/** A failed agent call, exactly as it failed. */
export function StepError({ step, action }: { step: Step; action: string }) {
  return (
    <Alert kind="error">
      <strong>
        {action} failed: {step.error}
      </strong>
      {step.trace.length > 0 && <Caption>Nodes that ran before the failure: {step.trace.map((t) => t.node).join(" → ")}</Caption>}
      {step.error_traceback && (
        <Expander title="Traceback">
          <pre>{step.error_traceback}</pre>
        </Expander>
      )}
    </Alert>
  );
}

export function StepTrace({ step, action }: { step: Step; action: string }) {
  return (
    <Expander title={`Last action: ${action} · ${step.trace.length} graph nodes in ${ms(step.elapsed_ms)}`}>
      <Table label="Nodes that ran" rows={step.trace} columns={[{ key: "step" }, { key: "node" }, { key: "detail", wide: true }]} />
    </Expander>
  );
}
