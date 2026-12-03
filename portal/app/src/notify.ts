// Phone notifications (0.9.6) through Expo's free push service. The phone gets a "push
// token" from Expo, the portal keeps it with your three switches, and the portal sends:
// alerts to review once after each trip, Monday's coaching, and (owners) every alert.
// Works in Expo Go on the iPhone once the project has an Expo project id (guide: eas init).
import Constants from 'expo-constants';
import * as Device from 'expo-device';
import * as Notifications from 'expo-notifications';
import { router } from 'expo-router';
import { Platform } from 'react-native';

import { api, type PushPrefs } from './api';
import { load, save } from './storage';

export const DEFAULT_PREFS: PushPrefs = { review: true, weekly: true, every_alert: false };

export function projectId(): string | undefined {
  return (Constants.expoConfig?.extra as any)?.eas?.projectId ?? (Constants as any).easConfig?.projectId;
}

/** Why notifications cannot work here, or null when they can. */
export function notSupportedReason(): string | null {
  if (Platform.OS === 'web') return 'Notifications come to the phone app, not to a web browser.';
  if (!Device.isDevice) return 'Notifications need a real phone, not a simulator.';
  if (!projectId()) return 'The app has no Expo project id yet: run "npx eas-cli init" once (guide, step N3).';
  return null;
}

export async function savedPrefs(): Promise<PushPrefs> {
  const raw = await load('dms.pushPrefs');
  try {
    return raw ? { ...DEFAULT_PREFS, ...JSON.parse(raw) } : DEFAULT_PREFS;
  } catch {
    return DEFAULT_PREFS;
  }
}

/** Ask the phone for permission, get the token, tell the portal the switches. */
export async function enable(prefs: PushPrefs): Promise<PushPrefs> {
  const why = notSupportedReason();
  if (why) throw new Error(why);
  if (Platform.OS === 'android') {
    await Notifications.setNotificationChannelAsync('default', {
      name: 'Trips and coaching',
      importance: Notifications.AndroidImportance.DEFAULT,
    });
  }
  let { status } = await Notifications.getPermissionsAsync();
  if (status !== 'granted') status = (await Notifications.requestPermissionsAsync()).status;
  if (status !== 'granted') throw new Error('Notifications are off for this app in the phone settings.');
  const token = (await Notifications.getExpoPushTokenAsync({ projectId: projectId() })).data;
  const saved = await api.pushRegister(token, Platform.OS, prefs);
  await save('dms.pushToken', token);
  await save('dms.pushPrefs', JSON.stringify(saved));
  return saved;
}

/** On sign-out: this phone stops getting this person's notifications. */
export async function forget(): Promise<void> {
  const token = await load('dms.pushToken');
  if (token) {
    try {
      await api.pushRemove(token);
    } catch {
      // offline: the portal drops it the first time Expo says the token is unknown
    }
  }
  await save('dms.pushToken', null);
}

/** Once at start (native): show notifications while the app is open, open the trip on tap. */
export function setUpHandlers(): () => void {
  if (Platform.OS === 'web') return () => {};
  Notifications.setNotificationHandler({
    handleNotification: async () => ({
      shouldShowBanner: true,
      shouldShowList: true,
      shouldPlaySound: true,
      shouldSetBadge: false,
    }),
  });
  const sub = Notifications.addNotificationResponseReceivedListener((response) => {
    const url = response.notification.request.content.data?.url;
    if (typeof url === 'string' && url.startsWith('/')) router.push(url as any);
  });
  return () => sub.remove();
}
