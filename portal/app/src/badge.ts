// The lime number on the Review tab: how many alerts wait for "real or false?".
// Home, Trips and Review all learn this number from the server; they share it here.
import { useSyncExternalStore } from 'react';

let count = 0;
const listeners = new Set<() => void>();

export function setReviewCount(n: number) {
  if (n === count) return;
  count = n;
  listeners.forEach((l) => l());
}

export function useReviewCount(): number {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => count,
    () => count,
  );
}
