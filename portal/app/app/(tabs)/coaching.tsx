// Coaching over your last 8 trips: one focus (the habit that cost the most points), up to
// three habits with a tip and a streak goal ("trips in a row without it"). Smoking is shown
// on its own and does not break a streak (decided in step 2).
import { router } from 'expo-router';
import { View } from 'react-native';
import Svg, { Circle } from 'react-native-svg';

import { api, type Goal } from '@/api';
import { plural } from '@/format';
import { LILAC, LIME, VIOLET, useTheme } from '@/theme';
import { Empty, Header, Loading, PillButton, Problem, Screen, T, Tile } from '@/ui';
import { useData } from '@/useData';

const HEADLINE: Record<string, string> = {
  DISTRACTED: 'Keep your eyes on the road',
  PHONE_USE: 'Leave the phone in its holder',
  NO_SEATBELT: 'Buckle up before you move',
  ATTENTION_SHARING: 'Keep your eyes forward while you talk',
  EYES_OFF_ROAD: 'Look down only when stopped',
  DROWSY: 'Stop when you feel tired',
  MICROSLEEP: 'Stop when you feel tired',
  SLEEP: 'Never drive tired',
};
const STREAK_LABEL: Record<string, string> = {
  NO_SEATBELT: 'Trips with the belt on',
  DISTRACTED: 'Trips in a row with none',
};

export default function Coaching() {
  const { data, error, refreshing, reload } = useData(api.coaching);
  const n = data?.goals.length ?? 0;
  return (
    <Screen
      header={<Header title="Coaching" subtitle={data ? (n ? `${plural(n, 'habit')} to work on` : 'Nothing to work on') : ' '} />}
      refreshing={refreshing}
      onRefresh={reload}
    >
      {!data && !error && <Loading />}
      {error && !data && <Problem message={error} onRetry={reload} />}
      {data && data.focus && (
        <View accessibilityLabel="This week's focus" style={{ backgroundColor: VIOLET, borderRadius: 26, padding: 22, gap: 12, overflow: 'hidden' }}>
          <Svg width={300} height={300} style={{ position: 'absolute', right: -110, top: -120, opacity: 0.22 }}>
            <Circle cx={150} cy={150} r={140} fill="none" stroke={LIME} strokeWidth={2} strokeDasharray="4 14" />
            <Circle cx={150} cy={150} r={100} fill="none" stroke="#FFFFFF" strokeWidth={2} strokeDasharray="2 10" />
          </Svg>
          <T color={LILAC}>This week, one thing</T>
          <T size={32} weight="bold" color="#FFFFFF" style={{ letterSpacing: -0.6, lineHeight: 34 }} accessibilityRole="header">
            {HEADLINE[data.focus.condition] ?? data.focus.name}
          </T>
          <T color={LILAC} style={{ lineHeight: 21 }}>
            {data.focus.name} cost you {data.focus.points} points in your last {plural(data.trips, 'trip')}, more than any other habit.
            {data.focus.have ? ` ${plural(data.focus.have, 'trip')} in a row without it so far.` : ''}
          </T>
          <PillButton label="Watch your alerts" icon="play" onPress={() => router.navigate('/review')} style={{ marginTop: 4 }} />
        </View>
      )}
      {data && !data.focus && (
        data.trips ? (
          <Empty title="Clean driving" text={`No alerts in your last ${plural(data.trips, 'trip')}. Keep it up.`} />
        ) : (
          <Empty title="No trips yet" text="Coaching starts after your first trip." />
        )
      )}
      {data?.goals.map((g) => <Habit key={g.condition} g={g} trips={data.trips} />)}
      {data?.separate.map((s) => (
        <T key={s.condition} size={14} muted style={{ paddingTop: 4, paddingHorizontal: 4, lineHeight: 20 }}>
          {s.name} ({plural(s.count, 'alert')}) is shown on its own and does not break a streak.
        </T>
      ))}
    </Screen>
  );
}

function Habit({ g, trips }: { g: Goal; trips: number }) {
  const { c } = useTheme();
  return (
    <Tile style={{ gap: 10 }}>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline', gap: 10 }}>
        <T size={19} weight="semibold" style={{ flexShrink: 1 }} accessibilityRole="header">
          {g.name}
        </T>
        <T size={14} color={c.accentText}>
          {g.points} points
        </T>
      </View>
      <T muted style={{ lineHeight: 21 }}>
        {plural(g.count, 'alert')} in {plural(trips, 'trip')}.
      </T>
      <T style={{ lineHeight: 21 }}>{g.tip}</T>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between' }}>
        <T size={14}>{STREAK_LABEL[g.condition] ?? 'Trips in a row without it'}</T>
        <T size={14} muted>
          {g.have} of {g.goal}
        </T>
      </View>
      <View accessible accessibilityLabel={`${g.have} of ${g.goal} trips`} style={{ flexDirection: 'row', gap: 5 }}>
        {Array.from({ length: g.goal }, (_, i) => (
          <View key={i} style={{ flex: 1, height: 10, borderRadius: 999, backgroundColor: i < g.have ? c.mark : c.raised }} />
        ))}
      </View>
    </Tile>
  );
}
