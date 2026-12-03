// Review: the alerts that count for the score, have a clip, and nobody has judged yet -
// one at a time. Each answer goes to the server at once and the trip's score is updated.
import { router, useLocalSearchParams } from 'expo-router';
import { useEffect, useMemo, useState } from 'react';
import { View } from 'react-native';

import { api, type Alert } from '@/api';
import { setReviewCount } from '@/badge';
import { alertTitle, clock, driveTitle, speed, when } from '@/format';
import { Icon } from '@/icons';
import { ReviewPanel, type Judged } from '@/ReviewPanel';
import { INK, LIME, VIOLET, useTheme } from '@/theme';
import { Empty, Header, Loading, Problem, Screen, T, Tap } from '@/ui';
import { useData } from '@/useData';

type Done = { alert: Alert; verdict: 'real' | 'false' };
const key = (a: Pick<Alert, 'vehicle_id' | 'drive' | 'number'>) => `${a.vehicle_id}/${a.drive}/${a.number}`;

export default function Review() {
  const { c } = useTheme();
  const params = useLocalSearchParams<{ vehicle?: string; drive?: string }>();
  const { data, error, refreshing, reload } = useData(api.reviewQueue);
  const [done, setDone] = useState<Done[]>([]);
  const [current, setCurrent] = useState<string | null>(null);
  const [note, setNote] = useState('');

  useEffect(() => {
    setDone([]); // a fresh list from the server
  }, [data]);

  const only = params.drive && params.vehicle ? { vehicle: params.vehicle, drive: params.drive } : null;
  const left = useMemo(() => {
    const judged = new Set(done.map((d) => key(d.alert)));
    return (data?.alerts ?? []).filter(
      (a) => !judged.has(key(a)) && (!only || (a.vehicle_id === only.vehicle && a.drive === only.drive)),
    );
  }, [data, done, only?.vehicle, only?.drive]);

  useEffect(() => {
    if (data) setReviewCount(data.alerts.length - done.length);
  }, [data, done]);

  const shown = left.find((a) => key(a) === current) ?? left[0] ?? null;
  const total = left.length + done.length;

  function judged(a: Alert, r: Judged) {
    setDone((d) => [...d, { alert: a, verdict: r.verdict }]);
    setCurrent(null);
    setNote(`${driveTitle(a.drive)}: score ${r.score ?? '–'} now`);
  }

  const subtitle = !data
    ? ' '
    : left.length
      ? `${left.length} left${shown ? ` from ${driveTitle(shown.drive).toLowerCase()}` : ''}`
      : 'All done';

  return (
    <Screen header={<Header title="Review" subtitle={subtitle} />} refreshing={refreshing} onRefresh={reload}>
      {!data && !error && <Loading />}
      {error && !data && <Problem message={error} onRetry={reload} />}
      {only && (
        <Tap
          onPress={() => router.setParams({ vehicle: '', drive: '' })}
          accessibilityLabel={`Showing only ${driveTitle(only.drive)}. Show every trip`}
          style={{ alignSelf: 'flex-start', flexDirection: 'row', gap: 8, alignItems: 'center', minHeight: 44, paddingHorizontal: 16, borderRadius: 999, backgroundColor: c.raised }}
        >
          <T weight="semibold">Only {driveTitle(only.drive).toLowerCase()}</T>
          <Icon name="close" color={c.muted} size={16} />
        </Tap>
      )}
      {data && total > 0 && (
        <View
          accessible
          accessibilityLabel={`${done.length} of ${total} reviewed`}
          style={{ height: 8, borderRadius: 999, backgroundColor: c.raised, overflow: 'hidden' }}
        >
          <View style={{ height: '100%', width: `${(done.length / total) * 100}%`, backgroundColor: c.mark, borderRadius: 999 }} />
        </View>
      )}
      {!!note && (
        <View accessibilityLiveRegion="polite" style={{ flexDirection: 'row', alignItems: 'center', gap: 12, paddingVertical: 14, paddingHorizontal: 18, borderRadius: 22, backgroundColor: left.length ? c.raised : LIME }}>
          <Icon name="check" color={left.length ? c.text : INK} size={20} width={2.6} />
          <T size={16} weight="bold" color={left.length ? c.text : INK} style={{ flexShrink: 1 }}>
            {left.length ? note : `All ${done.length} reviewed. Score updated.`}
          </T>
        </View>
      )}
      {data && !shown && done.length === 0 && (
        <Empty title="Nothing to review" text="Every alert with a clip has been judged. New ones arrive after each trip." />
      )}
      {shown && <ReviewPanel alert={shown} onJudged={(r) => judged(shown, r)} />}

      {data && total > 0 && (
        <>
          <T weight="semibold" muted style={{ paddingTop: 10, paddingHorizontal: 2 }}>
            {only ? `All alerts from ${driveTitle(only.drive).toLowerCase()}` : 'Waiting for review'}
          </T>
          {[...left, ...done.map((d) => d.alert)].map((a) => {
            const verdict = done.find((d) => key(d.alert) === key(a))?.verdict;
            const on = shown !== null && key(a) === key(shown);
            const fg = on ? '#FFFFFF' : c.text;
            const sub = on ? '#DCD3FF' : c.muted;
            return (
              <Tap
                key={key(a)}
                disabled={!!verdict}
                onPress={() => setCurrent(key(a))}
                accessibilityLabel={`${alertTitle(a)}, ${driveTitle(a.drive)}, ${clock(when(a.start_time))}${verdict ? `, marked ${verdict}` : ''}`}
                style={{ minHeight: 60, paddingVertical: 10, paddingHorizontal: 16, borderRadius: 20, backgroundColor: on ? VIOLET : c.tile, flexDirection: 'row', alignItems: 'center', gap: 14 }}
              >
                <T color={sub} style={{ fontVariant: ['tabular-nums'] }}>
                  {clock(when(a.start_time))}
                </T>
                <View style={{ flex: 1, gap: 2 }}>
                  <T size={16} weight="semibold" color={fg}>
                    {alertTitle(a)}
                  </T>
                  <T size={13} color={sub}>
                    {driveTitle(a.drive)}, {speed(a.speed_kmh)}
                    {verdict ? (verdict === 'real' ? ', real' : ', false alarm') : ''}
                  </T>
                </View>
                {verdict && (
                  <View style={{ width: 26, height: 26, borderRadius: 999, backgroundColor: verdict === 'real' ? VIOLET : c.muted, alignItems: 'center', justifyContent: 'center' }}>
                    <Icon name={verdict === 'real' ? 'check' : 'close'} color="#FFFFFF" size={14} width={2.6} />
                  </View>
                )}
              </Tap>
            );
          })}
        </>
      )}
    </Screen>
  );
}
