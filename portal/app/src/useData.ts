// Load one screen's data from the portal, and load it again every time the screen comes
// back into view (so a review done on one tab shows on Home at once), or on pull-to-refresh.
import { useFocusEffect } from 'expo-router';
import { useCallback, useRef, useState } from 'react';

import { ApiError } from './api';

export function useData<T>(load: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const latest = useRef(0); // only the newest request may write its answer

  // eslint-disable-next-line react-hooks/exhaustive-deps
  const run = useCallback(async (pulled = false) => {
    const id = ++latest.current;
    if (pulled) setRefreshing(true);
    try {
      const value = await load();
      if (id === latest.current) {
        setData(value);
        setError(null);
      }
    } catch (e) {
      if (id === latest.current) setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      if (id === latest.current) setRefreshing(false);
    }
  }, deps);

  useFocusEffect(
    useCallback(() => {
      void run();
    }, [run]),
  );

  return { data, error, refreshing, reload: () => run(true), setData };
}
