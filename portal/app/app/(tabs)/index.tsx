// Home: the last trip's score, the week in three numbers, what waits for review, this
// week's coaching focus - the approved "Phone: home" mockup, with your real numbers.
import { router } from 'expo-router';
import { useEffect } from 'react';
import { View } from 'react-native';

import { api, type Home as HomeData } from '@/api';
import { setReviewCount } from '@/badge';
import { clock, countsSentence, driveTitle, duration, greeting, km, shortMoment, when } from '@/format';
import { Icon } from '@/icons';
import { useSession } from '@/session';
import { INK, LILAC, LIME, OLIVE, VIOLET, useTheme } from '@/theme';
import { Empty, Header, Loading, Problem, ScoreDot, ScoreRing, Screen, T, Tap, Tile } from '@/ui';
import { useData } from '@/useData';

export default function Home() {
  const { user } = useSession();
  const { data, error, refreshing, reload } = useData(api.home);
  useEffect(() => {
    if (data) setReviewCount(data.to_review);
  }, [data]);
  return (
    <Screen
      header={<Header title={user?.name ?? 'Hello'} subtitle={greeting()} logo />}
      refreshing={refreshing}
      onRefresh={reload}
    >
      {!data && !error && <Loading />}
      {error && !data && <Problem message={error} onRetry={reload} />}
      {data && <Body d={data} />}
    </Screen>
  );
}

function Body({ d }: { d: HomeData }) {
  const { c } = useTheme();
  const last = d.last_trip;
  const change = d.change_vs_last_3;
  return (
    <>
      {d.vehicles?.map((v) => {
        const at = when(v.last_upload);
        const fresh = at !== null && Date.now() - at.getTime() < 15 * 60 * 1000;
        return (
          <View
            key={v.id}
            accessible
            style={{ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 52, paddingHorizontal: 18, borderRadius: 999, backgroundColor: c.raised }}
          >
            <View style={{ width: 10, height: 10, borderRadius: 999, backgroundColor: fresh ? LIME : c.muted }} />
            <T weight="semibold" numberOfLines={1} style={{ flexShrink: 1 }}>
              {v.name}
            </T>
            <T size={14} muted style={{ marginLeft: 'auto' }} numberOfLines={1}>
              {at ? `uploaded ${shortMoment(at)}` : 'nothing uploaded yet'}
            </T>
          </View>
        );
      })}

      {!last && (
        <Empty
          title="No trips yet"
          text={
            d.user.role === 'owner'
              ? 'Trips appear a few minutes after the car parks and uploads.'
              : 'Your trips appear here once the owner links your account to the face profile the car knows you by.'
          }
        />
      )}
      {last && <View
        accessibilityLabel="Safety score"
        style={{ backgroundColor: VIOLET, borderRadius: 26, paddingVertical: 20, paddingHorizontal: 22, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}
      >
        <View style={{ gap: 6, flexShrink: 1 }}>
          <T color={LILAC}>Last trip's score</T>
          <T size={30} weight="semibold" color="#FFFFFF">
            {km(d.week.km)}
          </T>
          <T color={LILAC}>driven this week</T>
          {change !== null && (
            <T color={LIME}>
              {change > 0 ? `+${change} over` : change < 0 ? `${-change} below` : 'the same as'} your last 3 trips
            </T>
          )}
        </View>
        <ScoreRing score={last.score} />
      </View>}

      {d.to_review > 0 && (
        <Tap
          onPress={() => router.navigate('/review')}
          accessibilityLabel={`${d.to_review} alerts to review`}
          style={{ backgroundColor: LIME, borderRadius: 26, paddingVertical: 18, paddingHorizontal: 20, flexDirection: 'row', alignItems: 'center', gap: 14 }}
        >
          <View style={{ flex: 1, gap: 2 }}>
            <T size={20} weight="bold" color={INK}>
              {d.to_review} {d.to_review === 1 ? 'alert' : 'alerts'} to review
            </T>
            <T color={OLIVE}>
              {last && last.to_review
                ? `${last.to_review} from ${driveTitle(last.drive).toLowerCase()}, about ${Math.max(1, Math.round(last.to_review * 0.5))} min`
                : 'From earlier trips'}
            </T>
          </View>
          <View style={{ width: 52, height: 52, borderRadius: 999, backgroundColor: INK, alignItems: 'center', justifyContent: 'center' }}>
            <Icon name="play" color={LIME} size={18} width={2.4} />
          </View>
        </Tap>
      )}

      <View style={{ flexDirection: 'row', gap: 10 }}>
        {[
          [String(d.week.trips), d.week.trips === 1 ? 'trip' : 'trips'],
          [duration(d.week.minutes), 'at the wheel'],
          [String(d.week.long_looks_away), 'long looks away'],
        ].map(([value, label]) => (
          <Tile key={label} style={{ flex: 1, paddingVertical: 14, paddingHorizontal: 14, gap: 4 }}>
            <T size={22} weight="semibold" style={{ fontVariant: ['tabular-nums'] }}>
              {value}
            </T>
            <T size={14} muted>
              {label}
            </T>
          </Tile>
        ))}
      </View>
      <T size={13} muted style={{ marginTop: -4, paddingHorizontal: 4 }}>
        The last 7 days.
      </T>

      {last && (
        <Tap
          onPress={() => router.push({ pathname: '/trip/[vehicle]/[drive]', params: { vehicle: last.vehicle_id, drive: last.drive } })}
          accessibilityLabel={`Last trip, ${driveTitle(last.drive)}, score ${last.score ?? 'none'}`}
          style={{ backgroundColor: c.tile, borderRadius: 26, paddingVertical: 18, paddingHorizontal: 20, gap: 8 }}
        >
          <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
            <T size={18} weight="semibold" style={{ flexShrink: 1 }}>
              Last trip, {shortMoment(when(last.start_time)) || clock(null)}
            </T>
            <ScoreDot score={last.score} />
          </View>
          <T muted style={{ lineHeight: 21 }}>
            {duration(last.minutes)}, {km(last.distance_km)}. {countsSentence(last.counts)}
          </T>
        </Tap>
      )}

      {d.focus && (
        <Tap
          onPress={() => router.navigate('/coaching')}
          accessibilityLabel={`This week's focus: ${d.focus.name}`}
          style={{ backgroundColor: c.tile, borderRadius: 26, paddingVertical: 18, paddingHorizontal: 20, flexDirection: 'row', alignItems: 'center', gap: 14 }}
        >
          <View style={{ width: 48, height: 48, borderRadius: 999, backgroundColor: c.chipBg, alignItems: 'center', justifyContent: 'center' }}>
            <Icon name="coach" color={c.chipText} />
          </View>
          <View style={{ flex: 1, gap: 2 }}>
            <T muted>This week's focus</T>
            <T size={17} weight="semibold">
              {d.focus.tip}
            </T>
          </View>
        </Tap>
      )}
    </>
  );
}
