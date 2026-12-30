import { useSyncExternalStore } from "react";

/** One JSON value kept in this browser, shared by every component that reads it and by the other tabs. */
export interface LocalStore<T> {
  get: () => T;
  set: (next: T | ((now: T) => T)) => void;
  subscribe: (fn: () => void) => () => void;
}
export function localStore<T>(
  key: string,
  initial: T,
  check: (value: unknown) => value is T,
): LocalStore<T> {
  const read = (): T => {
    try {
      const raw = localStorage.getItem(key);
      const value: unknown = raw ? JSON.parse(raw) : null;
      return check(value) ? value : initial;
    } catch {
      return initial;
    }
  };
  let value = read();
  const listeners = new Set<() => void>();
  const tell = () => listeners.forEach((fn) => fn());
  globalThis.addEventListener?.("storage", (e) => {
    if (e.key !== key) return;
    value = read();
    tell();
  });
  return {
    get: () => value,
    set: (next) => {
      value =
        typeof next === "function" ? (next as (now: T) => T)(value) : next;
      try {
        localStorage.setItem(key, JSON.stringify(value));
      } catch {
        /* a private window keeps it until it closes */
      }
      tell();
    },
    subscribe: (fn) => {
      listeners.add(fn);
      return () => void listeners.delete(fn);
    },
  };
}
export const useLocalStore = <T>(store: LocalStore<T>): T =>
  useSyncExternalStore(store.subscribe, store.get);
