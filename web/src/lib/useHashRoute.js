import { useEffect, useState } from "react";

/** The current section from the URL hash (#overview, #explorer, ...), so links and the back button work. */
export function useHashRoute(sections, fallback) {
  const read = () => {
    const id = window.location.hash.replace("#", "");
    return sections.includes(id) ? id : fallback;
  };
  const [route, setRoute] = useState(read);

  useEffect(() => {
    const onChange = () => {
      setRoute(read());
      window.scrollTo({ top: 0 });
    };
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  });

  return route;
}
