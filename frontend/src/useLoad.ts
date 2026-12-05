import { useCallback, useEffect, useState } from "react";
import { errorText } from "./api";

/** Load something when `key` changes. `null` key: nothing to load. A reload keeps the old data on screen. */
export function useLoad<T>(key: string | null, load: () => Promise<T>) {
  const [state, setState] = useState<{ key: string | null; data?: T; error?: string; loading: boolean }>({
    key,
    loading: key !== null,
  });
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    if (key === null) {
      setState({ key, loading: false });
      return;
    }
    let live = true;
    setState((old) => ({ key, data: old.key === key ? old.data : undefined, loading: true }));
    load().then(
      (data) => live && setState({ key, data, loading: false }),
      (error) => live && setState({ key, error: errorText(error), loading: false }),
    );
    return () => {
      live = false;
    };
    // `load` is a new function every render; `key` says when its result changes
  }, [key, nonce]);

  const current = state.key === key;
  return {
    data: current ? state.data : undefined,
    error: current ? state.error : undefined,
    loading: current ? state.loading : key !== null,
    reload: useCallback(() => setNonce((n) => n + 1), []),
  };
}
