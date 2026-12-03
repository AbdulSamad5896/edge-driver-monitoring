// Add a vehicle (owner): start the car, the monitor speaks a 6-digit code twice, type it
// here with a name. The server makes the vehicle; the Pi collects its upload key by itself.
// (Pi side: python -m dms.portal_pair - 0.9.6.)
import { router } from 'expo-router';
import { useRef, useState } from 'react';
import { TextInput, View } from 'react-native';
import Svg, { Circle, Path } from 'react-native-svg';

import { api } from '@/api';
import { Icon } from '@/icons';
import { INK, LILAC, LIME, VIOLET, font, useTheme } from '@/theme';
import { Field, Header, PillButton, Screen, T, Tap } from '@/ui';

export default function Pair() {
  const { c } = useTheme();
  const [code, setCode] = useState('');
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const [note, setNote] = useState('');
  const [done, setDone] = useState<{ vehicle_id: string; name: string } | null>(null);
  const input = useRef<any>(null); // the hidden field that holds the 6 digits
  const back = () => (router.canGoBack() ? router.back() : router.replace('/fleet'));

  async function pair() {
    setProblem('');
    setBusy(true);
    try {
      setDone(await api.pairClaim(code, name));
      setNote('');
    } catch (e: any) {
      setProblem(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function sayAgain() {
    setNote('');
    try {
      const r = await api.pairSayAgain();
      setNote(r.cars ? 'The car will say the code again in a few seconds.' : 'No car is waiting to pair. Is it on, with the pairing started?');
    } catch (e: any) {
      setNote(e.message);
    }
  }

  const step = done ? 4 : code.length === 6 ? 3 : 2;
  const steps: [string, string][] = [
    ['Start the car', 'On the Pi run: python -m dms.portal_pair and the Mac\'s address, e.g. 172.20.10.3.'],
    ['Listen for the code', 'The car says six digits, twice.'],
    ['Name the vehicle', 'Drivers see this name in the app.'],
  ];

  return (
    <Screen header={<Header title="Add a vehicle" subtitle="Pair the car's monitor" onBack={back} size={24} />}>
      <View style={{ backgroundColor: c.tile, borderRadius: 26, paddingVertical: 18, paddingHorizontal: 20, gap: 14 }}>
        {steps.map(([title, text], i) => {
          const n = i + 1;
          const isDone = n < step;
          const now = n === step;
          return (
            <View key={title} style={{ flexDirection: 'row', gap: 14, alignItems: 'flex-start' }} accessible accessibilityLabel={`Step ${n}${isDone ? ', done' : ''}: ${title}. ${text}`}>
              <View style={{ width: 40, height: 40, borderRadius: 999, backgroundColor: isDone ? LIME : now ? VIOLET : c.raised, alignItems: 'center', justifyContent: 'center' }}>
                {isDone ? <Icon name="check" color={INK} size={17} width={2.6} /> : <T weight="bold" color={now ? '#FFFFFF' : c.muted}>{String(n)}</T>}
              </View>
              <View style={{ flex: 1, gap: 2, paddingTop: 8 }}>
                <T size={16} weight="semibold">
                  {title}
                </T>
                <T size={14} muted style={{ lineHeight: 20 }}>
                  {text}
                </T>
              </View>
            </View>
          );
        })}
      </View>

      {done ? (
        <View style={{ backgroundColor: LIME, borderRadius: 26, padding: 22, gap: 10 }} accessibilityLiveRegion="polite">
          <T size={26} weight="bold" color={INK}>
            {done.name} is paired
          </T>
          <T color={INK} style={{ lineHeight: 21 }}>
            The car says "paired" and starts uploading after its next drive. It is {done.vehicle_id} in the fleet.
          </T>
          <PillButton label="Back to the fleet" kind="violet" onPress={back} />
        </View>
      ) : (
        <View style={{ backgroundColor: VIOLET, borderRadius: 26, paddingVertical: 22, paddingHorizontal: 20, gap: 16, overflow: 'hidden' }}>
          <Svg width={260} height={260} style={{ position: 'absolute', right: -100, bottom: -110, opacity: 0.25 }}>
            <Circle cx={130} cy={130} r={120} fill="none" stroke={LIME} strokeWidth={2} strokeDasharray="4 14" />
          </Svg>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}>
            <Svg width={20} height={20} viewBox="0 0 24 24">
              <Path d="M4 9v6h4l5 4V5L8 9z" stroke={LIME} strokeWidth={1.8} fill="none" strokeLinejoin="round" />
              <Path d="M16 9a4 4 0 0 1 0 6M18.5 6.5a7.5 7.5 0 0 1 0 11" stroke={LIME} strokeWidth={1.8} fill="none" strokeLinecap="round" />
            </Svg>
            <T color={LILAC}>"Your pairing code is 4, 8, 1..."</T>
          </View>
          <T size={26} weight="semibold" color="#FFFFFF" accessibilityRole="header">
            Type the code the car said
          </T>
          <Tap accessibilityRole="none" onPress={() => input.current?.focus()} style={{ flexDirection: 'row', gap: 6 }}>
            {Array.from({ length: 6 }, (_, i) => (
              <View
                key={i}
                style={{ flex: 1, height: 62, borderRadius: 18, backgroundColor: '#FFFFFF', borderWidth: 2, borderColor: i === code.length ? LIME : '#FFFFFF', alignItems: 'center', justifyContent: 'center' }}
              >
                <T size={30} weight="semibold" color={INK}>
                  {code[i] ?? ''}
                </T>
              </View>
            ))}
            <TextInput
              ref={input}
              accessibilityLabel="Pairing code, 6 digits"
              value={code}
              onChangeText={(s) => setCode(s.replace(/\D/g, '').slice(0, 6))}
              keyboardType="number-pad"
              maxLength={6}
              autoComplete="one-time-code"
              textContentType="oneTimeCode"
              autoFocus
              caretHidden
              style={{ position: 'absolute', inset: 0, opacity: 0.011, color: 'transparent', fontSize: 1, fontFamily: font.regular }}
            />
          </Tap>
          <T size={14} color={LILAC}>
            The code changes every 10 minutes.
          </T>
        </View>
      )}
      {!done && (
        <>
          <Field label="Vehicle name" value={name} onChange={setName} autoCapitalize="words" placeholder="Abdul's van" onSubmit={pair} />
          {!!problem && (
            <View accessibilityLiveRegion="polite" style={{ padding: 14, borderRadius: 18, backgroundColor: c.raised }}>
              <T style={{ lineHeight: 21 }}>{problem}</T>
            </View>
          )}
          <PillButton label="Pair" onPress={pair} busy={busy} disabled={code.length !== 6 || !name.trim()} />
        </>
      )}
      {!done && (
        <Tap accessibilityRole="button" onPress={sayAgain} style={{ alignSelf: 'center', minHeight: 44, paddingHorizontal: 16, justifyContent: 'center' }}>
          <T weight="semibold" color={c.accentText}>
            Ask the car to say it again
          </T>
        </Tap>
      )}
      {!!note && (
        <T muted style={{ textAlign: 'center' }} accessibilityLiveRegion="polite">
          {note}
        </T>
      )}
    </Screen>
  );
}
