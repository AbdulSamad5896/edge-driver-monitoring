// Who is signed in, to which portal. The token is kept in the phone's secure store, so the
// app opens straight to Home next time; the server forgets it after 30 days or on sign-out.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import { Platform } from 'react-native';

import { api, configure, normalizeServer, type User } from './api';
import { load, save } from './storage';

type Session = {
  ready: boolean; // false while the saved sign-in is being read at start
  server: string;
  user: User | null;
  signIn: (server: string, email: string, password: string) => Promise<void>;
  join: (server: string, code: string, name: string, email: string, password: string) => Promise<void>;
  signOut: () => Promise<void>;
  rememberServer: (server: string) => Promise<void>;
};
const SessionContext = createContext<Session | null>(null);

// the web version is served by the Mac itself, so the portal is the same computer
export const SUGGESTED_SERVER =
  Platform.OS === 'web' && typeof window !== 'undefined' && window.location?.hostname
    ? `${window.location.hostname}:8800`
    : '172.20.10.3';

export function SessionProvider({ children }: { children: ReactNode }) {
  const [ready, setReady] = useState(false);
  const [server, setServer] = useState('');
  const [user, setUser] = useState<User | null>(null);

  const forget = useCallback(async () => {
    configure({ token: '' });
    setUser(null);
    await save('dms.token', null);
    await save('dms.user', null);
  }, []);

  useEffect(() => {
    configure({ onSignedOut: () => void forget() }); // the server said 401: session is over
    (async () => {
      const [s, t, u] = await Promise.all([load('dms.server'), load('dms.token'), load('dms.user')]);
      if (s) setServer(s);
      if (s && t && u) {
        configure({ server: s, token: t });
        try {
          setUser(JSON.parse(u) as User);
        } catch {
          await forget();
        }
      }
      setReady(true);
    })();
  }, [forget]);

  const start = useCallback(async (base: string, token: string, who: User) => {
    configure({ server: base, token });
    setServer(base);
    setUser(who);
    await Promise.all([
      save('dms.server', base),
      save('dms.token', token),
      save('dms.user', JSON.stringify(who)),
    ]);
  }, []);

  const value = useMemo<Session>(
    () => ({
      ready,
      server,
      user,
      signIn: async (address, email, password) => {
        const base = normalizeServer(address);
        const r = await api.signIn(base, email.trim(), password);
        await start(base, r.token, r.user);
      },
      join: async (address, code, name, email, password) => {
        const base = normalizeServer(address);
        const r = await api.join(base, code, name.trim(), email.trim(), password);
        await start(base, r.token, r.user);
      },
      signOut: async () => {
        try {
          await api.signOut(); // the server deletes the session too
        } catch {
          // offline: the token is still forgotten here
        }
        await forget();
      },
      rememberServer: async (address) => {
        const base = normalizeServer(address);
        setServer(base);
        await save('dms.server', base);
      },
    }),
    [ready, server, user, start, forget],
  );
  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession(): Session {
  const s = useContext(SessionContext);
  if (!s) throw new Error('useSession outside SessionProvider');
  return s;
}
