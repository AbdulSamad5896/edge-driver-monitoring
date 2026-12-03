// You: who is signed in, notifications (0.9.6), light/dark, which portal this phone talks
// to, and sign out.
import Constants from 'expo-constants';
import { useEffect, useState } from 'react';
import { View } from 'react-native';

import { api, type PushPrefs } from '@/api';
import { DEFAULT_PREFS, enable, forget, notSupportedReason, savedPrefs } from '@/notify';
import { load } from '@/storage';
import { Icon, type IconName } from '@/icons';
import { useSession } from '@/session';
import { INK, LIME, VIOLET, useTheme, type Mode } from '@/theme';
import { Header, PillButton, Screen, T, Tap, Tile } from '@/ui';

export default function You() {
  const { c, mode, setMode } = useTheme();
  const { user, server, signOut } = useSession();
  const [portal, setPortal] = useState('checking…');
  useEffect(() => {
    api
      .health(server)
      .then((h) => setPortal(`version ${h.version}, connected`))
      .catch(() => setPortal('not reachable right now'));
  }, [server]);

  const role = user?.role === 'owner' ? 'Owner' : 'Driver';
  return (
    <Screen header={<Header title="You" />}>
      <Tile style={{ flexDirection: 'row', alignItems: 'center', gap: 16 }}>
        <View
          accessibilityLabel="Profile picture"
          style={{ width: 72, height: 72, borderRadius: 999, backgroundColor: VIOLET, alignItems: 'center', justifyContent: 'center' }}
        >
          <T size={30} weight="bold" color="#FFFFFF">
            {(user?.name ?? '?').charAt(0).toUpperCase()}
          </T>
        </View>
        <View style={{ flexShrink: 1, gap: 3 }}>
          <T size={22} weight="bold">
            {user?.name}
          </T>
          <T size={14} muted>
            {role}
          </T>
          <T size={14} muted numberOfLines={1}>
            {user?.email}
          </T>
        </View>
      </Tile>

      <Notifications owner={user?.role === 'owner'} />

      <Tile style={{ gap: 12 }}>
        <T size={17} weight="semibold" accessibilityRole="header">
          Appearance
        </T>
        <View accessibilityRole="radiogroup" accessibilityLabel="Appearance" style={{ flexDirection: 'row', gap: 4, padding: 5, borderRadius: 999, backgroundColor: c.raised }}>
          {(
            [
              ['dark', 'Dark', 'moon'],
              ['light', 'Light', 'sun'],
              ['system', 'Auto', 'you'],
            ] as [Mode, string, IconName][]
          ).map(([m, label, icon]) => {
            const on = mode === m;
            return (
              <Tap
                key={m}
                accessibilityRole="radio"
                accessibilityState={{ checked: on }}
                onPress={() => setMode(m)}
                style={{ flex: 1, minHeight: 44, borderRadius: 999, backgroundColor: on ? LIME : 'transparent', flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 6 }}
              >
                <Icon name={icon} color={on ? INK : c.text} size={17} />
                <T weight="semibold" color={on ? INK : c.text}>
                  {label}
                </T>
              </Tap>
            );
          })}
        </View>
      </Tile>

      <Tile style={{ paddingTop: 8, paddingBottom: 6 }}>
        <Row icon="server" title="Portal" text={`${server.replace(/^https?:\/\//, '')}, ${portal}`} />
        <Row icon="key" title="App version" text={`${Constants.expoConfig?.version ?? '?'}`} last />
      </Tile>

      <Tile style={{ paddingTop: 6, paddingBottom: 6 }}>
        <Tap
          accessibilityRole="button"
          onPress={async () => {
            await forget(); // this phone stops getting this person's notifications
            await signOut();
          }}
          style={{ flexDirection: 'row', alignItems: 'center', gap: 14, minHeight: 56 }}>
          <View style={{ width: 40, height: 40, borderRadius: 999, backgroundColor: c.raised, alignItems: 'center', justifyContent: 'center' }}>
            <Icon name="signout" color={c.text} size={19} />
          </View>
          <T size={16} weight="semibold" style={{ flex: 1 }}>
            Sign out
          </T>
          <Icon name="chevron" color={c.muted} size={18} />
        </Tap>
      </Tile>
    </Screen>
  );
}

function Row({ icon, title, text, last }: { icon: IconName; title: string; text: string; last?: boolean }) {
  const { c } = useTheme();
  return (
    <View
      accessible
      style={{ flexDirection: 'row', alignItems: 'center', gap: 14, minHeight: 56, paddingVertical: 6, borderBottomWidth: last ? 0 : 1, borderBottomColor: c.line }}
    >
      <View style={{ width: 40, height: 40, borderRadius: 999, backgroundColor: c.raised, alignItems: 'center', justifyContent: 'center' }}>
        <Icon name={icon} color={c.text} size={19} />
      </View>
      <View style={{ flex: 1, gap: 2 }}>
        <T size={16} weight="semibold">
          {title}
        </T>
        <T size={14} muted>
          {text}
        </T>
      </View>
    </View>
  );
}

function Notifications({ owner }: { owner: boolean }) {
  const { c } = useTheme();
  const [prefs, setPrefs] = useState<PushPrefs>(DEFAULT_PREFS);
  const [on, setOn] = useState(false); // this phone is registered with the portal
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState('');
  const why = notSupportedReason();
  useEffect(() => {
    savedPrefs().then(setPrefs);
    load('dms.pushToken').then((t) => setOn(!!t));
  }, []);

  async function change(next: PushPrefs) {
    setNote('');
    if (why) {
      setNote(why);
      return;
    }
    setBusy(true);
    try {
      setPrefs(await enable(next));
      setOn(true);
    } catch (e: any) {
      setNote(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function test() {
    setNote('');
    try {
      const r = await api.pushTest();
      setNote(r.phones ? `Sent to ${r.phones === 1 ? 'this phone' : `${r.phones} phones`}. It arrives in a few seconds.` : 'No phone is registered yet.');
    } catch (e: any) {
      setNote(e.message);
    }
  }

  const rows: [keyof PushPrefs, string, string][] = [
    ['review', 'Alerts to review', 'Once after each trip, never while driving'],
    ['weekly', 'Weekly coaching', 'Monday morning'],
  ];
  if (owner) rows.push(['every_alert', 'Every alert of a trip', 'Owners only; sent when the car parks']);
  return (
    <Tile style={{ paddingTop: 8, paddingBottom: 8 }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 6, marginBottom: 2 }}>
        <Icon name="bell" color={c.accentText} size={18} />
        <T size={17} weight="semibold" accessibilityRole="header">
          Notifications
        </T>
      </View>
      {rows.map(([key, title, text], i) => {
        const value = on && prefs[key];
        return (
          <View key={key} style={{ flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 14, paddingVertical: 10, borderBottomWidth: i === rows.length - 1 ? 0 : 1, borderBottomColor: c.line }}>
            <View style={{ flex: 1, gap: 2 }}>
              <T size={16} weight="semibold">
                {title}
              </T>
              <T size={14} muted>
                {text}
              </T>
            </View>
            <Tap
              accessibilityRole="switch"
              accessibilityLabel={title}
              accessibilityState={{ checked: !!value, disabled: busy }}
              disabled={busy}
              onPress={() => change({ ...prefs, [key]: on ? !prefs[key] : true })}
              style={{ width: 60, height: 44, justifyContent: 'center' }}
            >
              <View style={{ width: 60, height: 34, borderRadius: 999, padding: 4, backgroundColor: value ? LIME : c.raised, alignItems: value ? 'flex-end' : 'flex-start' }}>
                <View style={{ width: 26, height: 26, borderRadius: 999, backgroundColor: value ? INK : c.muted }} />
              </View>
            </Tap>
          </View>
        );
      })}
      {(!!note || !!why) && (
        <T size={14} muted style={{ lineHeight: 20, paddingVertical: 6 }} accessibilityLiveRegion="polite">
          {note || why}
        </T>
      )}
      {on && !why && <PillButton label="Send me a test" kind="outline" onPress={test} style={{ marginVertical: 8 }} />}
    </Tile>
  );
}
