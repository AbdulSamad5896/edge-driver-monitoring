// Talking to the portal server (portal/server, dms_portal.app). Every screen's numbers come
// from here; the app computes no scores itself, so app and server can never disagree.

export const DEFAULT_PORT = 8800;
const TIMEOUT_MS = 12000;

// ---- what the server sends (see portal.py: _trip_card, _event, summary, coaching) -----------
export type User = { id: number; email: string; name: string; role: 'owner' | 'driver' };
export type Count = { condition: string; name: string; count: number };
export type TripCard = {
  vehicle_id: string;
  drive: string;
  start_time: string | null;
  minutes: number | null;
  moving_minutes: number | null;
  distance_km: number | null;
  max_kmh: number | null;
  driver: string | null;
  score: number | null;
  score_before_review: number | null;
  to_review: number;
  counts: Count[];
};
export type Review = { verdict: 'real' | 'false'; reason: string };
export type Alert = {
  vehicle_id: string;
  drive: string;
  number: number;
  condition: string;
  name: string;
  severity: string | null;
  start_s: number | null;
  duration_s: number | null;
  speed_kmh: number | null;
  start_time: string | null;
  points: number;
  clip: string | null;
  clip_url: string | null;
  clip_offset_s: number | null;
  reviewable: boolean;
  recorded_only: boolean;
  review: Review | null;
};
export type Track = { drive: string; start_time?: string; every_s: number; kmh: (number | null)[] };
export type Trip = TripCard & { events: Alert[]; track: Track | null };
export type Goal = {
  condition: string;
  name: string;
  count: number;
  points: number;
  tip: string;
  goal: number;
  have: number;
};
export type Coaching = {
  trips: number;
  focus: Goal | null;
  goals: Goal[];
  separate: { condition: string; name: string; count: number; points: number }[];
};
export type VehicleOnline = {
  id: string;
  name: string;
  software: string | null;
  last_upload: string | null;
};
export type Home = {
  user: { name: string; role: string };
  last_trip: TripCard | null;
  change_vs_last_3: number | null;
  week: { trips: number; km: number; minutes: number; long_looks_away: number };
  to_review: number;
  focus: Goal | null;
  vehicles: VehicleOnline[] | null;
};
export type InviteInfo = { name: string; email: string; invited_by: string };

// ---- 0.9.6: the owner's fleet, pairing, live driving, notifications --------------------------
export type FleetDriver = {
  vehicle_id: string;
  car_driver_id: string | null;
  name: string;
  trips: number;
  km: number;
  alerts: number;
  average_score: number | null;
  alerts_per_100_km: number | null;
};
export type Invite = { name: string; email: string; state: 'waiting' | 'expired' | 'joined'; sent: string };
export type Fleet = {
  week: { trips: number; km: number; average_score: number | null };
  to_review: number;
  drivers: FleetDriver[];
  invites: Invite[];
  vehicles: VehicleOnline[];
};
export type Person = { id: number; email: string; name: string; role: 'owner' | 'driver'; links: string[] };
export type Profile = { vehicle_id: string; car_driver_id: string; name: string | null; trips: number; email: string | null };
export type LiveCar = {
  vehicle_id: string;
  name: string;
  kmh?: number;
  moving?: boolean;
  drive?: string;
  driver?: string;
  driver_id?: string;
  state?: string;
  lan?: string;
  started?: string;
  age_s: number;
  you: boolean;
};
export type PushPrefs = { review: boolean; weekly: boolean; every_alert: boolean };

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

// ---- the address of the portal ---------------------------------------------------------------
/** "172.20.10.3" -> "http://172.20.10.3:8800" (the same rule as the Pi's --link, 0.9.3). */
export function normalizeServer(text: string): string {
  let s = text.trim().replace(/\/+$/, '').replace(/\/api\/v1$/, '');
  if (!s) return '';
  if (!/^https?:\/\//i.test(s)) s = `http://${s}`;
  const host = s.replace(/^https?:\/\//i, '');
  if (!/:\d+$/.test(host) && !host.includes('/')) s = `${s}:${DEFAULT_PORT}`;
  return s;
}

// ---- the connection --------------------------------------------------------------------------
let server = '';
let token = '';
let onSignedOut: () => void = () => {};

export function configure(next: { server?: string; token?: string; onSignedOut?: () => void }) {
  if (next.server !== undefined) server = next.server;
  if (next.token !== undefined) token = next.token;
  if (next.onSignedOut) onSignedOut = next.onSignedOut;
}

export function absolute(path: string): string {
  return path.startsWith('http') ? path : `${server}${path}`;
}

async function call<T>(method: string, path: string, body?: unknown, base = server): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  let response: Response;
  try {
    response = await fetch(`${base}/api/v1${path}`, {
      method,
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: controller.signal,
    });
  } catch {
    throw new ApiError(
      0,
      `Can't reach the portal at ${base || 'no address'}. Is the server running on the Mac, ` +
        'and is this phone on the same Wi-Fi or hotspot?',
    );
  } finally {
    clearTimeout(timer);
  }
  let data: any = {};
  try {
    data = await response.json();
  } catch {
    // an empty or non-JSON answer: keep {}
  }
  if (!response.ok) {
    if (response.status === 401 && token && path !== '/auth/sign-in') onSignedOut();
    throw new ApiError(response.status, data?.error || `the portal answered ${response.status}`);
  }
  return data as T;
}

export const api = {
  health: (base: string) => call<{ ok: boolean; version: string }>('GET', '/health', undefined, base),
  signIn: (base: string, email: string, password: string) =>
    call<{ token: string; user: User }>('POST', '/auth/sign-in', { email, password }, base),
  inviteInfo: (base: string, code: string) =>
    call<InviteInfo>('POST', '/auth/invite', { code }, base),
  join: (base: string, code: string, name: string, email: string, password: string) =>
    call<{ token: string; user: User }>('POST', '/auth/join', { code, name, email, password }, base),
  signOut: () => call<{ ok: boolean }>('POST', '/auth/sign-out'),
  me: () => call<User>('GET', '/me'),
  home: () => call<Home>('GET', '/home'),
  trips: (days?: number) => call<{ trips: TripCard[] }>('GET', `/trips${days ? `?days=${days}` : ''}`),
  trip: (vehicle: string, drive: string) =>
    call<Trip>('GET', `/trips/${encodeURIComponent(vehicle)}/${encodeURIComponent(drive)}`),
  reviewQueue: () => call<{ alerts: Alert[] }>('GET', '/review'),
  review: (a: Pick<Alert, 'vehicle_id' | 'drive' | 'number'>, verdict: 'real' | 'false', reason = '') =>
    call<{ score: number | null; to_review: number }>('POST', '/review', {
      vehicle_id: a.vehicle_id,
      drive: a.drive,
      number: a.number,
      verdict,
      reason,
    }),
  coaching: () => call<Coaching>('GET', '/coaching'),
  fleet: () => call<Fleet>('GET', '/fleet'),
  people: () => call<{ users: Person[]; profiles: Profile[] }>('GET', '/people'),
  link: (email: string, vehicle_id: string, car_driver_id: string) =>
    call<{ ok: boolean }>('POST', '/links', { email, vehicle_id, car_driver_id }),
  invite: (name: string, email: string) =>
    call<{ code: string; name: string; email: string; expires_days: number }>('POST', '/invites', { name, email }),
  pairClaim: (code: string, name: string) =>
    call<{ vehicle_id: string; name: string }>('POST', '/pair/claim', { code, name }),
  pairSayAgain: () => call<{ cars: number }>('POST', '/pair/say-again', {}),
  live: () => call<{ cars: LiveCar[] }>('GET', '/live'),
  pushRegister: (token: string, platform: string, prefs: PushPrefs) =>
    call<PushPrefs>('POST', '/push', { token, platform, prefs }),
  pushRemove: (token: string) => call<{ ok: boolean }>('POST', '/push/remove', { token }),
  pushTest: () => call<{ phones: number }>('POST', '/push/test', {}),
};

/** In the car the Mac is out of reach: ask the car itself (dms.portal_live on the Pi, :8801). */
export async function liveFromCar(lan: string): Promise<LiveCar | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 2500);
  try {
    const r = await fetch(`http://${lan}:8801/live`, { signal: controller.signal });
    if (!r.ok) return null;
    const car = (await r.json()) as LiveCar;
    return { ...car, age_s: car.age_s ?? 0, you: true };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}
