// Driving: the only screen while the car you drive moves (approved "Phone: driving" mockup).
// Big live speed from the car's OBD, what the car is doing, nothing to tap. When the car
// has stood still for a minute, or stops sending, the app goes back to where you were.
import { router } from 'expo-router';
import { useEffect, useRef, useState } from 'react';
import { BackHandler, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import Svg, { Circle, Path } from 'react-native-svg';

import { clock, when } from '@/format';
import { Icon } from '@/icons';
import { isMoving, passenger, useLiveCar } from '@/driving';
import { LIME, useTheme } from '@/theme';
import { LogoTile, T, Tap, ThemeButton } from '@/ui';

const LEAVE_AFTER_MS = 60_000; // parked this long: back to the app
const RING_MAX_KMH = 140;

export default function Driving() {
  const { c } = useTheme();
  const car = useLiveCar();
  const stillSince = useRef<number | null>(null);
  const [, tick] = useState(0);

  useEffect(() => {
    const sub = BackHandler.addEventListener('hardwareBackPress', () => true); // no leaving by back
    const t = setInterval(() => tick((n) => n + 1), 1000);
    return () => {
      sub.remove();
      clearInterval(t);
    };
  }, []);

  useEffect(() => {
    if (isMoving(car)) {
      stillSince.current = null;
      return;
    }
    stillSince.current ??= Date.now();
  });
  useEffect(() => {
    if (stillSince.current !== null && Date.now() - stillSince.current > LEAVE_AFTER_MS) leave();
  });

  function leave() {
    if (router.canGoBack()) router.back();
    else router.replace('/');
  }

  const kmh = Math.round(car?.kmh ?? 0);
  const started = when(car?.started);
  const minutes = started ? Math.max(0, Math.round((Date.now() - started.getTime()) / 60000)) : null;
  const state = !car ? 'Waiting for the car' : isMoving(car) ? 'Driving' : 'Stopped';
  const r = 106;
  const length = 2 * Math.PI * r;
  const share = Math.min(1, kmh / RING_MAX_KMH);

  return (
    <SafeAreaView style={{ flex: 1, backgroundColor: c.ground }}>
      <View style={{ paddingHorizontal: 18, paddingTop: 18, paddingBottom: 10, flexDirection: 'row', alignItems: 'center', gap: 12 }}>
        <LogoTile size={48} />
        <T size={28} weight="bold" style={{ letterSpacing: -0.4 }} accessibilityRole="header">
          Driving
        </T>
        <View style={{ flex: 1 }} />
        <ThemeButton />
      </View>
      <View style={{ flex: 1, paddingHorizontal: 18, gap: 12 }}>
        <View style={{ alignItems: 'center', gap: 14, paddingTop: 6 }}>
          <View accessible accessibilityLabel={`${kmh} kilometres an hour, from the car`} style={{ width: 236, height: 236 }}>
            <Svg width={236} height={236}>
              <Circle cx={118} cy={118} r={r} fill="none" stroke={c.raised} strokeWidth={14} />
              {share > 0 && (
                <Circle
                  cx={118}
                  cy={118}
                  r={r}
                  fill="none"
                  stroke={c.mark}
                  strokeWidth={14}
                  strokeLinecap="round"
                  strokeDasharray={`${length * share} ${length}`}
                  transform="rotate(-90 118 118)"
                />
              )}
            </Svg>
            <View style={{ position: 'absolute', inset: 0, alignItems: 'center', justifyContent: 'center', gap: 2 }}>
              <T size={76} weight="bold" style={{ letterSpacing: -2, lineHeight: 80, fontVariant: ['tabular-nums'] }}>
                {car ? String(kmh) : '–'}
              </T>
              <T size={16} muted>
                km/h, from the car
              </T>
            </View>
          </View>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10, paddingVertical: 10, paddingHorizontal: 18, borderRadius: 999, backgroundColor: c.raised }}>
            <View style={{ width: 9, height: 9, borderRadius: 999, backgroundColor: car ? LIME : c.muted }} />
            <T weight="semibold">
              {state}
              {started ? `, ${clock(started)}` : ''}
              {minutes !== null ? `, ${minutes} min in` : ''}
            </T>
          </View>
        </View>

        <View style={{ backgroundColor: c.tile, borderRadius: 26, paddingVertical: 18, paddingHorizontal: 20, gap: 14 }}>
          <Row icon="you" title={car?.driver ? `${car.driver}, recognised` : 'Driver not recognised yet'} text={car?.name ?? 'the car'} />
          <Row icon="camera" title="Watching the driver" text="clips are saved in the car" />
          <Row icon="speaker" title="Alerts speak in the car" text="the phone stays quiet" />
        </View>
        <T muted style={{ textAlign: 'center', lineHeight: 21, paddingHorizontal: 4 }}>
          While the car moves, the app shows only this screen. Trips and review open when you park.
        </T>
        <View style={{ flex: 1 }} />
        <Tap
          accessibilityRole="button"
          onPress={() => {
            passenger();
            leave();
          }}
          style={{ alignSelf: 'center', minHeight: 44, paddingHorizontal: 16, justifyContent: 'center', marginBottom: 12 }}
        >
          <T weight="semibold" muted>
            I'm a passenger
          </T>
        </Tap>
      </View>
    </SafeAreaView>
  );
}

function Row({ icon, title, text }: { icon: 'you' | 'camera' | 'speaker'; title: string; text: string }) {
  const { c } = useTheme();
  const p = { stroke: c.chipText, strokeWidth: 1.8, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const, fill: 'none' };
  return (
    <View accessible style={{ flexDirection: 'row', alignItems: 'center', gap: 14 }}>
      <View style={{ width: 40, height: 40, borderRadius: 999, backgroundColor: c.chipBg, alignItems: 'center', justifyContent: 'center' }}>
        {icon === 'you' ? (
          <Icon name="you" color={c.chipText} size={19} />
        ) : (
          <Svg width={19} height={19} viewBox="0 0 24 24">
            {icon === 'camera' ? (
              <>
                <Path d="M4 8h3l2-3h6l2 3h3v11H4z" {...p} />
                <Circle cx="12" cy="13" r="3.5" {...p} />
              </>
            ) : (
              <>
                <Path d="M4 9v6h4l5 4V5L8 9z" {...p} />
                <Path d="M16 9a4 4 0 0 1 0 6M18.5 6.5a7.5 7.5 0 0 1 0 11" {...p} />
              </>
            )}
          </Svg>
        )}
      </View>
      <View style={{ flexShrink: 1, gap: 1 }}>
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
