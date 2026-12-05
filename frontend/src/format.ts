export const shortId = (value: string | null | undefined, n = 8): string => (value ? value.slice(0, n) : "—");

export function ms(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${value.toFixed(0)} ms`;
}

export const pct = (value: number | null | undefined): string =>
  value === null || value === undefined ? "—" : `${Math.round(value * 100)}%`;

export const fixed = (value: number | null | undefined, digits = 2): string =>
  value === null || value === undefined ? "—" : value.toFixed(digits);

export const signed = (value: number, digits = 2): string => `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;

/** A stored timestamp in local time. The app stores UTC; a value without a zone is UTC. */
export function when(value: string | null | undefined): string {
  if (!value) return "—";
  const zoned = /(Z|[+-]\d\d:?\d\d)$/.test(value) ? value : `${value}Z`;
  const d = new Date(zoned);
  if (Number.isNaN(d.getTime())) return value;
  const two = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
}

/** Seconds as m:ss or h:mm:ss. */
export function clock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return "—";
  const s = Math.floor(seconds);
  const two = (n: number) => String(n).padStart(2, "0");
  return s >= 3600 ? `${Math.floor(s / 3600)}:${two(Math.floor((s % 3600) / 60))}:${two(s % 60)}` : `${Math.floor(s / 60)}:${two(s % 60)}`;
}

export const title = (value: string): string => value.charAt(0).toUpperCase() + value.slice(1);

/** Only web links become links (video data comes from outside). */
export const safeUrl = (url: string | null | undefined): string | undefined =>
  url && /^https?:\/\//i.test(url) ? url : undefined;

export function youtubeEmbed(url: string | null | undefined, start = 0): string | null {
  try {
    const u = new URL(url ?? "");
    if (!/(^|\.)(youtube\.com|youtu\.be)$/.test(u.hostname)) return null;
    const id = u.searchParams.get("v") ?? u.pathname.split("/").filter(Boolean).pop() ?? "";
    if (!/^[\w-]{3,20}$/.test(id)) return null;
    return `https://www.youtube-nocookie.com/embed/${id}${start ? `?start=${Math.floor(start)}` : ""}`;
  } catch {
    return null;
  }
}
