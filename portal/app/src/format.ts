// Turning the server's numbers into the words of the mockups ("Monday night, 23:44",
// "25 min, 14.8 km", "Drive 28"). Written by hand rather than with Intl so the phone and
// the web version print exactly the same thing.

const DAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const MONTHS = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December',
];

export function when(iso: string | null | undefined): Date | null {
  if (!iso) return null;
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? null : d;
}

const two = (n: number) => String(n).padStart(2, '0');

/** 23:44 (the phone's own time zone) */
export function clock(d: Date | null): string {
  return d ? `${two(d.getHours())}:${two(d.getMinutes())}` : '--:--';
}

/** Monday 16 November */
export function dayTitle(d: Date | null): string {
  return d ? `${DAYS[d.getDay()]} ${d.getDate()} ${MONTHS[d.getMonth()]}` : 'Unknown day';
}

export function dayKey(d: Date | null): string {
  return d ? `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}` : '?';
}

function partOfDay(d: Date): string {
  const h = d.getHours();
  if (h >= 5 && h < 12) return 'morning';
  if (h >= 12 && h < 17) return 'afternoon';
  if (h >= 17 && h < 21) return 'evening';
  return 'night';
}

/** Monday night, 23:44 */
export function tripMoment(d: Date | null): string {
  return d ? `${DAYS[d.getDay()]} ${partOfDay(d)}, ${clock(d)}` : 'Unknown time';
}

/** Monday 23:44, or Today 23:44 */
export function shortMoment(d: Date | null, now = new Date()): string {
  if (!d) return '';
  if (dayKey(d) === dayKey(now)) return `today ${clock(d)}`;
  return `${DAYS[d.getDay()]} ${clock(d)}`;
}

export function greeting(now = new Date()): string {
  const h = now.getHours();
  if (h >= 5 && h < 12) return 'Good morning';
  if (h >= 12 && h < 17) return 'Good afternoon';
  return 'Good evening';
}

/** 25 min, or 2 h 54 */
export function duration(minutes: number | null | undefined): string {
  const m = Math.round(minutes ?? 0);
  if (m < 60) return `${m} min`;
  return `${Math.floor(m / 60)} h ${two(m % 60)}`;
}

export function km(value: number | null | undefined): string {
  const v = value ?? 0;
  return `${v >= 100 ? Math.round(v) : v.toFixed(1)} km`;
}

/** drive28 -> Drive 28, calib_day -> Calib day */
export function driveTitle(drive: string): string {
  const m = /^drive(\d+)$/.exec(drive);
  if (m) return `Drive ${m[1]}`;
  const s = drive.replace(/_/g, ' ');
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** "Distracted, urgent" / "Smoking, parked" - the wording of the mockup's alert list */
export function alertTitle(a: { name: string; severity: string | null; speed_kmh: number | null }): string {
  if (a.severity === 'urgent' || a.severity === 'critical') return `${a.name}, ${a.severity}`;
  if (a.speed_kmh === 0) return `${a.name}, parked`;
  return a.name;
}

export function speed(v: number | null | undefined): string {
  return v === null || v === undefined ? 'speed unknown' : `${Math.round(v)} km/h`;
}

export function countsSentence(counts: { name: string; count: number }[]): string {
  if (!counts.length) return 'No alerts.';
  return (
    counts
      .map((c, i) => `${i === 0 ? c.name : c.name.toLowerCase()} ${c.count}`)
      .join(', ') + '.'
  );
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}
