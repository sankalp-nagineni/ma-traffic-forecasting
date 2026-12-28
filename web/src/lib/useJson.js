import { useEffect, useState } from "react";

/**
 * Load one generated JSON file. Returns { status: "loading" | "ready" | "error", data, error }.
 * Each bundle loads separately, so a missing research.json does not break the local evidence pages.
 */
export function useJson(path) {
  const [state, setState] = useState({ status: "loading", data: null, error: null });

  useEffect(() => {
    let cancelled = false;
    setState({ status: "loading", data: null, error: null });     // never show the previous file's data for a new path
    if (!path) return undefined;
    fetch(`${import.meta.env.BASE_URL}${path}`)
      .then((response) => {
        if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
        return response.json();
      })
      .then((data) => !cancelled && setState({ status: "ready", data, error: null }))
      .catch((error) => !cancelled && setState({ status: "error", data: null, error: error.message }));
    return () => {
      cancelled = true;
    };
  }, [path]);

  return state;
}
