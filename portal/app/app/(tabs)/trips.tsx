// Trips: every trip, newest first, grouped by day, with its score. Filters: 7 days, 30 days,
// all, or only trips with alerts waiting for review.
import { router } from 'expo-router';
import { useMemo, useState } from 'react';
import { View } from 'react-native';

import { api, type TripCard } from '@/api';
import { clock, dayKey, dayTitle, driveTitle, duration, km, plural, when } from '@/format';
import { Empty, Header, LimeBadge, Loading, Problem, ScoreDot, Screen, Segmented, T, Tap } from '@/ui';
import { useTheme } from '@/theme';
import { useData } from '@/useData';

type Filter = '7' | '30' | 'all' | 'review';

export default function Trips() {
  const [filter, setFilter] = useState<Filter>('7');
  const days = filter === '7' ? 7 : filter === '30' ? 30 : undefined;
  const { data, error, refreshing, reload } = useData(() => api.trips(days), [days]);
  const trips = useMemo(
    () => (data?.trips ?? []).filter((t) => filter !== 'review' || t.to_review > 0),
    [data, filter],
  );
  const total = trips.reduce((s, t) => s + (t.distance_km ?? 0), 0);
  return (
    <Screen
      header={<Header title="Trips" subtitle={data ? `${plural(trips.length, 'trip')}, ${km(total)}` : ' '} />}
      refreshing={refreshing}
      onRefresh={reload}
    >
      <Segmented
        label="Which trips"
        value={filter}
        onChange={setFilter}
        options={[
          { key: '7', label: '7 days' },
          { key: '30', label: '30 days' },
          { key: 'all', label: 'All' },
          { key: 'review', label: 'To review' },
        ]}
      />
      {!data && !error && <Loading />}
      {error && !data && <Problem message={error} onRetry={reload} />}
      {data && trips.length === 0 && (
        <Empty
          title={filter === 'review' ? 'Nothing to review' : 'No trips here'}
          text={
            filter === 'review'
              ? 'Every alert with a clip has been judged.'
              : 'Trips appear a few minutes after the car parks and uploads.'
          }
        />
      )}
      {groupByDay(trips).map(([title, items]) => (
        <View key={title} style={{ gap: 12 }}>
          <T weight="semibold" muted style={{ paddingTop: 8, paddingHorizontal: 6 }} accessibilityRole="header">
            {title}
          </T>
          {items.map((t) => (
            <TripRow key={`${t.vehicle_id}/${t.drive}`} t={t} />
          ))}
        </View>
      ))}
    </Screen>
  );
}

function groupByDay(trips: TripCard[]): [string, TripCard[]][] {
  const groups = new Map<string, [string, TripCard[]]>();
  for (const t of trips) {
    const d = when(t.start_time);
    const k = dayKey(d);
    if (!groups.has(k)) groups.set(k, [dayTitle(d), []]);
    groups.get(k)![1].push(t);
  }
  return [...groups.values()];
}

function TripRow({ t }: { t: TripCard }) {
  const { c } = useTheme();
  return (
    <Tap
      onPress={() => router.push({ pathname: '/trip/[vehicle]/[drive]', params: { vehicle: t.vehicle_id, drive: t.drive } })}
      accessibilityLabel={`${driveTitle(t.drive)}, ${clock(when(t.start_time))}, ${duration(t.minutes)}, ${km(t.distance_km)}, score ${t.score ?? 'none'}${t.to_review ? `, ${t.to_review} to review` : ''}`}
      style={{ flexDirection: 'row', alignItems: 'center', gap: 14, paddingVertical: 14, paddingHorizontal: 16, borderRadius: 22, backgroundColor: c.tile }}
    >
      <T muted style={{ width: 48, fontVariant: ['tabular-nums'] }}>
        {clock(when(t.start_time))}
      </T>
      <View style={{ flex: 1, gap: 2 }}>
        <T size={17} weight="semibold">
          {driveTitle(t.drive)}
        </T>
        <T size={14} muted>
          {duration(t.minutes)}, {km(t.distance_km)}
        </T>
        {t.to_review > 0 && <LimeBadge text={`${t.to_review} to review`} />}
      </View>
      <ScoreDot score={t.score} />
    </Tap>
  );
}
