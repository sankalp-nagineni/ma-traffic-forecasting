import { useLayoutEffect, useRef, useState } from "react";

/**
 * Width of an element in pixels, for responsive charts.
 * Measured once before the first paint, then kept up to date when the layout changes.
 */
export function useWidth(initial) {
  const ref = useRef(null);
  const [width, setWidth] = useState(initial);

  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return undefined;
    const measure = () => setWidth(Math.floor(element.getBoundingClientRect().width));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    window.addEventListener("resize", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);

  return [ref, width];
}
