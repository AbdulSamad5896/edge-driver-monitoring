// Link (owner): "this face the car knows (profile d1 on v1) is this app account". From then
// on that account sees the profile's trips, and driving mode opens on that person's phone.
import { router, useLocalSearchParams } from 'expo-router';
import { useState } from 'react';
import { View } from 'react-native';

import { api } from '@/api';
import { Icon } from '@/icons';
import { useTheme, VIOLET } from '@/theme';
import { Header, Loading, Problem, Screen, T, Tap } from '@/ui';
import { useData } from '@/useData';

export default function Link() {
  const { c } = useTheme();
  const p = useLocalSearchParams<{ vehicle: string; profile: string; name: string }>();
  const { data, error, reload } = useData(api.people);
  const [busy, setBusy] = useState('');
  const [problem, setProblem] = useState('');
  const back = () => (router.canGoBack() ? router.back() : router.replace('/fleet'));
  const current = data?.profiles.find((x) => x.vehicle_id === p.vehicle && x.car_driver_id === p.profile)?.email;

  async function pick(email: string) {
    setBusy(email);
    setProblem('');
    try {
      await api.link(email, p.vehicle, p.profile);
      back();
    } catch (e: any) {
      setProblem(e.message);
    } finally {
      setBusy('');
    }
  }

  return (
    <Screen header={<Header title={`Who is ${p.name}?`} subtitle={`Face profile ${p.profile} on ${p.vehicle}`} onBack={back} size={24} />}>
      <T muted style={{ lineHeight: 21, paddingHorizontal: 2 }}>
        Pick the app account of the person the car recognises as {p.name}. They will see these trips.
      </T>
      {!data && !error && <Loading />}
      {error && <Problem message={error} onRetry={reload} />}
      {!!problem && <Problem message={problem} />}
      {data?.users.map((u) => {
        const on = u.email === current;
        return (
          <Tap
            key={u.id}
            onPress={() => pick(u.email)}
            disabled={!!busy}
            accessibilityState={{ selected: on }}
            accessibilityLabel={`${u.name}, ${u.email}${on ? ', linked now' : ''}`}
            style={{ flexDirection: 'row', alignItems: 'center', gap: 12, paddingVertical: 12, paddingHorizontal: 14, borderRadius: 20, backgroundColor: on ? VIOLET : c.tile }}
          >
            <View style={{ width: 44, height: 44, borderRadius: 999, backgroundColor: on ? 'rgba(255,255,255,0.18)' : c.raised, alignItems: 'center', justifyContent: 'center' }}>
              <T size={18} weight="bold" color={on ? '#FFFFFF' : c.text}>
                {u.name.charAt(0).toUpperCase()}
              </T>
            </View>
            <View style={{ flex: 1, gap: 2 }}>
              <T size={16} weight="semibold" color={on ? '#FFFFFF' : c.text}>
                {u.name}
              </T>
              <T size={14} color={on ? '#DCD3FF' : c.muted}>
                {u.email}, {u.role}
              </T>
            </View>
            {on && <Icon name="check" color="#FFFFFF" size={20} width={2.6} />}
          </Tap>
        );
      })}
    </Screen>
  );
}
