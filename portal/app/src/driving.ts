// Driving mode (0.9.6): while the car you drive is moving, the app shows only the driving
// screen. Every 4 s (app open, signed in) it asks the portal which cars are live. In the
// car the Mac is out of reach, so it then asks the car itself on the phone's hotspot, at the
// address the car reported last time (dms.portal_live on the Pi answers on port 8801).
import { router, usePathname } from 'expo-router';
import { useEffect, useRef, useSyncExternalStore } from 'react';
import { AppState } from 'react-native';

import { api, ApiError, liveFromCar, type LiveCar } from './api';
import { load, save } from './storage';

const EVERY_MS = 4000;
export const MOVING_KMH = 5;

let current: LiveCar | null = null; // the car this person drives, while it is live
let dismissed = ''; // "I'm a passenger" for this drive
const listeners = new Set<() => void>();

function set(car: LiveCar | null) {
  current = car;
  listeners.forEach((l) => l());
}

export function useLiveCar(): LiveCar | null {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current,
    () => current,
  );
}

export function isMoving(car: LiveCar | null): boolean {
  return !!car && (car.moving === true || (car.kmh ?? 0) >= MOVING_KMH);
}

export function passenger() {
  dismissed = current?.drive || 'this drive';
}

async function lookOnce(): Promise<LiveCar | null> {
  try {
    const { cars } = await api.live();
    const mine = cars.find((c) => c.you) ?? null;
    // remember the car's address on the hotspot for drives without the Mac: from the car
    // you drive, or from the only car you can see (a desk test at home is enough to learn it)
    const known = mine ?? (cars.length === 1 ? cars[0] : null);
    if (known?.lan) await save('dms.carLan', known.lan);
    return mine;
  } catch (e) {
    if (!(e instanceof ApiError) || e.status !== 0) return null; // the portal answered: not live
    const lan = await load('dms.carLan'); // no portal: maybe we are in the car
    return lan ? liveFromCar(lan) : null;
  }
}

/** Mounted once while signed in (tabs layout): watches, and opens the driving screen. */
export function useDrivingWatch() {
  const path = usePathname();
  const pathRef = useRef(path);
  pathRef.current = path;
  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      if (AppState.currentState === 'active') {
        const car = await lookOnce();
        if (stop) return;
        set(car);
        const here = pathRef.current === '/driving';
        if (isMoving(car) && !here && dismissed !== (car?.drive || 'this drive')) {
          router.push('/driving');
        }
      }
      if (!stop) timer = setTimeout(tick, EVERY_MS);
    };
    void tick();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, []);
}
