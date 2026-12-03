import { useEffect, useRef } from 'react';

/**
 * Run `fn` now and then every `ms` milliseconds while the component is mounted.
 * Always calls the latest `fn`, so callers don't need to memoise it.
 */
export function usePolling(fn: () => unknown, ms: number, key: unknown = null) {
  const ref = useRef(fn);
  useEffect(() => {
    ref.current = fn;
  });
  useEffect(() => {
    const tick = () => {
      void ref.current();
    };
    tick();
    const id = setInterval(tick, ms);
    return () => clearInterval(id);
  }, [ms, key]);
}
