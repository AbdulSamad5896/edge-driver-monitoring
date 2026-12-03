// Where the app keeps the sign-in token and the portal address between launches.
// Phone: the token goes into the iPhone Keychain / Android Keystore (expo-secure-store),
// never into plain storage. Web (the test version in a browser): localStorage.
import * as SecureStore from 'expo-secure-store';
import { Platform } from 'react-native';

const web = Platform.OS === 'web';

export async function load(key: string): Promise<string | null> {
  try {
    if (web) return globalThis.localStorage?.getItem(key) ?? null;
    return await SecureStore.getItemAsync(key);
  } catch {
    return null; // a broken store must not stop the app: you just sign in again
  }
}

export async function save(key: string, value: string | null): Promise<void> {
  try {
    if (web) {
      if (value === null) globalThis.localStorage?.removeItem(key);
      else globalThis.localStorage?.setItem(key, value);
      return;
    }
    if (value === null) await SecureStore.deleteItemAsync(key);
    else await SecureStore.setItemAsync(key, value);
  } catch {
    // ignore: same reason as above
  }
}
