// Invite a driver (owner): name and email -> an 8-character code, shown once. Send it by
// text or WhatsApp with the Share button; it works once, for 7 days. No e-mail server needed.
import { router } from 'expo-router';
import { useState } from 'react';
import { Platform, Share, View } from 'react-native';

import { api } from '@/api';
import { useSession } from '@/session';
import { LILAC, VIOLET, useTheme } from '@/theme';
import { Field, Header, PillButton, Screen, T } from '@/ui';

export default function InviteScreen() {
  const { c } = useTheme();
  const { user, server } = useSession();
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const [made, setMade] = useState<{ code: string; name: string; expires_days: number } | null>(null);
  const [shared, setShared] = useState('');
  const back = () => (router.canGoBack() ? router.back() : router.replace('/fleet'));

  async function create() {
    setProblem('');
    setBusy(true);
    try {
      setMade(await api.invite(name, email));
    } catch (e: any) {
      setProblem(e.message);
    } finally {
      setBusy(false);
    }
  }

  const message = made
    ? `${user?.name ?? 'The owner'} invites you to drive with the DMS co-pilot. ` +
      `Open the DMS app, tap "Join with an invite code" and type ${made.code} ` +
      `(portal address ${server.replace(/^https?:\/\//, '')}). The code works once, for ${made.expires_days} days.`
    : '';

  async function share() {
    try {
      if (Platform.OS === 'web') {
        if ((navigator as any).share) await (navigator as any).share({ text: message });
        else {
          await navigator.clipboard.writeText(message);
          setShared('Copied. Paste it into a text message.');
        }
      } else {
        await Share.share({ message });
      }
    } catch {
      setShared('Not shared. You can also read the code out.');
    }
  }

  return (
    <Screen header={<Header title="Invite a driver" subtitle="They join with a code" onBack={back} size={24} />}>
      {!made ? (
        <>
          <T muted style={{ lineHeight: 21, paddingHorizontal: 2 }}>
            The driver gets a code to make an account in the app. Then the car learns their face (driver_enrol on the Pi),
            and you link the two in Fleet.
          </T>
          <Field label="Driver's name" value={name} onChange={setName} autoCapitalize="words" autoComplete="name" />
          <Field label="Driver's email" value={email} onChange={setEmail} keyboard="email-address" autoComplete="email" onSubmit={create} />
          {!!problem && (
            <View accessibilityLiveRegion="polite" style={{ padding: 14, borderRadius: 18, backgroundColor: c.raised }}>
              <T>{problem}</T>
            </View>
          )}
          <PillButton label="Make the invite" onPress={create} busy={busy} disabled={!name.trim() || !email.includes('@')} />
        </>
      ) : (
        <>
          <View style={{ backgroundColor: VIOLET, borderRadius: 26, padding: 22, gap: 12 }}>
            <T color={LILAC}>Invite code for {made.name}</T>
            <T size={44} weight="bold" color="#FFFFFF" style={{ letterSpacing: 2, fontVariant: ['tabular-nums'] }} selectable accessibilityLabel={`Code ${made.code.split('').join(' ')}`}>
              {made.code}
            </T>
            <T color={LILAC} style={{ lineHeight: 21 }}>
              Shown only now. Works once, for {made.expires_days} days.
            </T>
            <PillButton label="Share the invite" icon="share" onPress={share} />
          </View>
          {!!shared && <T muted>{shared}</T>}
          <View style={{ padding: 16, borderRadius: 22, backgroundColor: c.tile, gap: 6 }}>
            <T size={14} muted>
              The message
            </T>
            <T selectable style={{ lineHeight: 21 }}>
              {message}
            </T>
          </View>
          <PillButton label="Done" kind="outline" onPress={back} />
        </>
      )}
    </Screen>
  );
}
