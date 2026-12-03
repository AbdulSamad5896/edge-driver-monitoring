// One trip: when, how long, who; the score (and what it was before reviews); speed with a
// dot per alert; and "What happened" - every alert with its clip.
import { router, useLocalSearchParams } from 'expo-router';
import { View } from 'react-native';

import { api, type Alert, type Trip } from '@/api';
import { alertTitle, clock, dayTitle, driveTitle, duration, km, plural, speed, tripMoment, when } from '@/format';
import { Icon } from '@/icons';
import { SpeedChart } from '@/SpeedChart';
import { LILAC, LIME, VIOLET, useTheme } from '@/theme';
import { Header, Loading, PillButton, Problem, ScoreRing, Screen, T, Tap, Tile } from '@/ui';
import { useData } from '@/useData';

export default function TripScreen() {
  const { vehicle, drive } = useLocalSearchParams<{ vehicle: string; drive: string }>();
  const { data, error, refreshing, reload } = useData(() => api.trip(vehicle, drive), [vehicle, drive]);
  const start = when(data?.start_time);
  const back = () => (router.canGoBack() ? router.back() : router.replace('/trips'));
  return (
    <Screen
      header={<Header title={driveTitle(drive)} subtitle={data ? dayTitle(start) : ' '} onBack={back} size={24} />}
      refreshing={refreshing}
      onRefresh={reload}
    >
      {!data && !error && <Loading />}
      {error && !data && <Problem message={error} onRetry={reload} />}
      {data && <Body t={data} start={start} />}
    </Screen>
  );
}

function Body({ t, start }: { t: Trip; start: Date | null }) {
  const { c } = useTheme();
  const alerts = t.events.filter((e) => !e.recorded_only);
  const recorded = t.events.length - alerts.length;
  const falses = t.events.filter((e) => e.review?.verdict === 'false').length;
  const who = t.driver ? `${t.driver}.` : 'Driver not recognised.';
  const moving = t.moving_minutes ?? 0;
  return (
    <>
      <View style={{ gap: 4, paddingHorizontal: 2 }}>
        <T size={26} weight="bold" style={{ letterSpacing: -0.3 }}>
          {tripMoment(start)}
        </T>
        <T muted style={{ lineHeight: 21 }}>
          {duration(t.minutes)}, {km(t.distance_km)}, top speed {Math.round(t.max_kmh ?? 0)} km/h. {who}
        </T>
      </View>

      <View
        accessibilityLabel="Score"
        style={{ backgroundColor: VIOLET, borderRadius: 26, paddingVertical: 18, paddingHorizontal: 20, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 14 }}
      >
        <View style={{ gap: 6, flexShrink: 1 }}>
          <T color={LILAC}>Trip score</T>
          <T size={16} color={LIME} style={{ lineHeight: 22 }}>
            {t.score === null
              ? `No score: the car moved ${moving < 1 ? 'less than a minute' : duration(moving)}.`
              : falses
                ? `${t.score_before_review} before ${plural(falses, 'false alarm')} came off`
                : t.to_review
                  ? `${plural(t.to_review, 'alert')} to review. False alarms come off the score.`
                  : 'Every alert reviewed.'}
          </T>
        </View>
        <ScoreRing score={t.score} size={96} stroke={8} />
      </View>

      <SpeedChart track={t.track} alerts={alerts} start={start} />

      <Tile style={{ paddingBottom: 8 }}>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 2 }}>
          <T size={19} weight="semibold" accessibilityRole="header">
            What happened
          </T>
          <T size={14} muted>
            {plural(alerts.length, 'alert')}
          </T>
        </View>
        {alerts.length === 0 && (
          <T muted style={{ paddingVertical: 10 }}>
            No alerts on this trip.
          </T>
        )}
        {alerts.map((a, i) => (
          <AlertRow key={a.number} a={a} last={i === alerts.length - 1} />
        ))}
        {recorded > 0 && (
          <T size={13} muted style={{ paddingTop: 8, paddingBottom: 6, lineHeight: 19 }}>
            Also {plural(recorded, 'event')} the car only recorded (no alarm sounded). They do not count.
          </T>
        )}
      </Tile>

      {t.to_review > 0 && (
        <PillButton
          label={`Review all ${t.to_review}`}
          icon="play"
          onPress={() => router.navigate({ pathname: '/review', params: { vehicle: t.vehicle_id, drive: t.drive } })}
        />
      )}
    </>
  );
}

function AlertRow({ a, last }: { a: Alert; last: boolean }) {
  const { c } = useTheme();
  const status = a.review
    ? a.review.verdict === 'real'
      ? ', real'
      : ', false alarm'
    : '';
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 12, paddingVertical: 10, borderBottomWidth: last ? 0 : 1, borderBottomColor: c.line }}>
      <T muted style={{ width: 46, fontVariant: ['tabular-nums'] }}>
        {clock(when(a.start_time))}
      </T>
      <View style={{ flex: 1 }}>
        <T size={16} weight="semibold" style={a.review?.verdict === 'false' ? { textDecorationLine: 'line-through', opacity: 0.6 } : undefined}>
          {alertTitle(a)}
        </T>
        <T size={14} muted>
          {speed(a.speed_kmh)}
          {status}
        </T>
      </View>
      {a.clip_url ? (
        <Tap
          onPress={() => router.push({ pathname: '/clip', params: { vehicle: a.vehicle_id, drive: a.drive, number: String(a.number) } })}
          accessibilityLabel={`Watch the ${a.name.toLowerCase()} clip at ${clock(when(a.start_time))}`}
          style={{ width: 44, height: 44, borderRadius: 999, borderWidth: 1.5, borderColor: c.line, alignItems: 'center', justifyContent: 'center' }}
        >
          <Icon name="play" color={c.text} size={16} width={2} />
        </Tap>
      ) : (
        <View style={{ width: 44 }} accessibilityLabel="no clip" />
      )}
    </View>
  );
}
