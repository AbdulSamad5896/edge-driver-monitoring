// Sign in: the portal's address (the Mac, shown by `python -m dms_portal.serve`), your email
// and password. Drivers who were invited and have no account yet use "Join with a code".
import { router } from 'expo-router';
import { useState } from 'react';
import { KeyboardAvoidingView, Platform, ScrollView, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { api, normalizeServer } from '@/api';
import { SUGGESTED_SERVER, useSession } from '@/session';
import { useTheme } from '@/theme';
import { Field, LogoTile, PillButton, T, Tap, ThemeButton } from '@/ui';

export default function SignIn() {
  const { c } = useTheme();
  const session = useSession();
  const [server, setServer] = useState(session.server.replace(/^http:\/\//, '') || SUGGESTED_SERVER);
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const [found, setFound] = useState('');

  async function check() {
    setFound('');
    try {
      const h = await api.health(normalizeServer(server));
      setFound(`Portal ${h.version} found`);
    } catch (e: any) {
      setFound('');
      setProblem(e.message);
    }
  }

  async function submit() {
    setProblem('');
    if (!email.includes('@') || !password) {
      setProblem('Type your email and password.');
      return;
    }
    setBusy(true);
    try {
      await session.signIn(server, email, password);
    } catch (e: any) {
      setProblem(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: c.ground }}>
      <KeyboardAvoidingView style={{ flex: 1 }} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
        <ScrollView contentContainerStyle={{ padding: 22, gap: 18, flexGrow: 1 }} keyboardShouldPersistTaps="handled">
          <View style={{ flexDirection: 'row', alignItems: 'center' }}>
            <LogoTile size={52} />
            <View style={{ flex: 1 }} />
            <ThemeButton />
          </View>
          <View style={{ gap: 10, paddingTop: 18 }}>
            <T size={42} weight="bold" style={{ letterSpacing: -0.8, lineHeight: 44 }} accessibilityRole="header">
              Sign in
            </T>
            <T size={17} muted style={{ lineHeight: 25 }}>
              Your trips, scores and coaching from the car's co-pilot.
            </T>
          </View>
          <Field
            label="Portal address"
            value={server}
            onChange={(s) => {
              setServer(s);
              setFound('');
            }}
            keyboard="url"
            placeholder="172.20.10.3"
            hint={found || "The Mac's address: the server prints it when it starts."}
          />
          <Field label="Email" value={email} onChange={setEmail} keyboard="email-address" autoComplete="email" />
          <Field
            label="Password"
            value={password}
            onChange={setPassword}
            secure
            autoComplete="password"
            onSubmit={submit}
          />
          {!!problem && (
            <View accessibilityLiveRegion="polite" style={{ padding: 14, borderRadius: 18, backgroundColor: c.raised }}>
              <T style={{ lineHeight: 21 }}>{problem}</T>
            </View>
          )}
          <View style={{ flex: 1 }} />
          <PillButton label="Sign in" onPress={submit} busy={busy} style={{ minHeight: 60 }} />
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', gap: 12 }}>
            <Tap accessibilityRole="link" onPress={() => router.push({ pathname: '/join', params: { server } })} style={{ paddingVertical: 12 }}>
              <T weight="semibold" color={c.accentText}>
                Join with an invite code
              </T>
            </Tap>
            <Tap accessibilityRole="button" onPress={check} style={{ paddingVertical: 12 }}>
              <T weight="semibold" muted>
                Test the address
              </T>
            </Tap>
          </View>
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}
