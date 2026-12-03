// Join with an invite: step 1 the 8-character code the owner sent you (ABCD-EFGH), step 2
// your account. The code works once, for 7 days. The car learns your face separately
// (python -m dms.driver_enrol on the Pi), and the owner links the two.
import { router, useLocalSearchParams } from 'expo-router';
import { useState } from 'react';
import { KeyboardAvoidingView, Platform, ScrollView, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { api, normalizeServer, type InviteInfo } from '@/api';
import { Icon } from '@/icons';
import { SUGGESTED_SERVER, useSession } from '@/session';
import { LILAC, VIOLET, useTheme } from '@/theme';
import { Field, PillButton, RoundButton, T, ThemeButton } from '@/ui';

export default function Join() {
  const { c } = useTheme();
  const session = useSession();
  const params = useLocalSearchParams<{ server?: string; code?: string }>();
  const [server, setServer] = useState(params.server || SUGGESTED_SERVER);
  const [code, setCode] = useState(params.code || '');
  const [invite, setInvite] = useState<InviteInfo | null>(null);
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');

  async function checkCode() {
    setProblem('');
    setBusy(true);
    try {
      const info = await api.inviteInfo(normalizeServer(server), code);
      setInvite(info);
      setName(info.name);
      setEmail(info.email);
    } catch (e: any) {
      setProblem(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function accept() {
    setProblem('');
    if (password.length < 8) {
      setProblem('Choose a password of at least 8 characters.');
      return;
    }
    setBusy(true);
    try {
      await session.join(server, code, name, email, password);
    } catch (e: any) {
      setProblem(e.message);
    } finally {
      setBusy(false);
    }
  }

  const step = invite ? 2 : 1;
  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: c.ground }}>
      <KeyboardAvoidingView style={{ flex: 1 }} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
        <ScrollView contentContainerStyle={{ padding: 22, gap: 18, flexGrow: 1 }} keyboardShouldPersistTaps="handled">
          <View style={{ flexDirection: 'row', alignItems: 'center' }}>
            <RoundButton
              icon="back"
              label="Back"
              onPress={() => (invite ? setInvite(null) : router.canGoBack() ? router.back() : router.replace('/sign-in'))}
            />
            <View style={{ flex: 1 }} />
            <ThemeButton />
          </View>
          <View accessible accessibilityLabel={`Step ${step} of 2`} style={{ flexDirection: 'row', gap: 6 }}>
            {[1, 2].map((i) => (
              <View key={i} style={{ height: 6, flex: 1, borderRadius: 999, backgroundColor: i <= step ? c.mark : c.raised }} />
            ))}
          </View>

          {!invite ? (
            <>
              <View style={{ gap: 10, paddingTop: 10 }}>
                <T size={42} weight="bold" style={{ letterSpacing: -0.8, lineHeight: 44 }} accessibilityRole="header">
                  Join with a code
                </T>
                <T size={17} muted style={{ lineHeight: 25 }}>
                  The owner sent you an 8-character code, like ABCD-EFGH. It works once, for 7 days.
                </T>
              </View>
              <Field label="Invite code" value={code} onChange={setCode} autoCapitalize="characters" placeholder="ABCD-EFGH" onSubmit={checkCode} />
              <Field label="Portal address" value={server} onChange={setServer} keyboard="url" />
            </>
          ) : (
            <>
              <View style={{ gap: 14, paddingTop: 6 }}>
                <T size={17} muted>
                  Invite from {invite.invited_by || 'the owner'}
                </T>
                <T size={36} weight="bold" style={{ letterSpacing: -0.8, lineHeight: 39 }} accessibilityRole="header">
                  Drive with a co-pilot that watches the road with you
                </T>
                <T size={17} muted style={{ lineHeight: 25 }}>
                  It warns you about your phone, your seatbelt and long looks away. No speed tickets, no microphone.
                </T>
              </View>
              <View style={{ backgroundColor: VIOLET, borderRadius: 26, padding: 18, flexDirection: 'row', alignItems: 'center', gap: 14 }}>
                <View style={{ width: 52, height: 52, borderRadius: 999, backgroundColor: 'rgba(255,255,255,0.14)', alignItems: 'center', justifyContent: 'center' }}>
                  <Icon name="car" color="#FFFFFF" size={24} />
                </View>
                <View style={{ flexShrink: 1 }}>
                  <T size={18} weight="semibold" color="#FFFFFF">
                    {invite.invited_by ? `${invite.invited_by}'s fleet` : 'The fleet'}
                  </T>
                  <T color={LILAC}>invited by {invite.invited_by || 'the owner'}, owner</T>
                </View>
              </View>
              <Field label="Your name" value={name} onChange={setName} autoComplete="name" autoCapitalize="words" />
              <Field label="Email" value={email} onChange={setEmail} keyboard="email-address" autoComplete="email" />
              <Field
                label="Choose a password"
                value={password}
                onChange={(v) => {
                  setPassword(v);
                  setProblem('');
                }}
                secure
                autoComplete="new-password"
                hint="At least 8 characters."
                onSubmit={accept}
              />
            </>
          )}
          {!!problem && (
            <View accessibilityLiveRegion="polite" style={{ padding: 14, borderRadius: 18, backgroundColor: c.raised }}>
              <T style={{ lineHeight: 21 }}>{problem}</T>
            </View>
          )}
          <View style={{ flex: 1 }} />
          {!invite ? (
            <PillButton label="Continue" onPress={checkCode} busy={busy} disabled={code.replace(/[^A-Za-z0-9]/g, '').length < 8} style={{ minHeight: 60 }} />
          ) : (
            <PillButton label="Accept invite" onPress={accept} busy={busy} style={{ minHeight: 60 }} />
          )}
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}
