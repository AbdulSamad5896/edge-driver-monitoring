// One alert's clip, opened from a trip's "What happened" list. Alerts that count for the
// score can be judged here too (also ones already judged: you can change your answer).
import { router, useLocalSearchParams } from 'expo-router';
import { useState } from 'react';

import { api } from '@/api';
import { ClipPlayer } from '@/ClipPlayer';
import { alertTitle, driveTitle } from '@/format';
import { ReviewPanel } from '@/ReviewPanel';
import { Header, Loading, PillButton, Problem, Screen, T } from '@/ui';
import { useData } from '@/useData';

export default function Clip() {
  const p = useLocalSearchParams<{ vehicle: string; drive: string; number: string }>();
  const { data, error, reload } = useData(() => api.trip(p.vehicle, p.drive), [p.vehicle, p.drive]);
  const [saved, setSaved] = useState('');
  const alert = data?.events.find((e) => String(e.number) === p.number) ?? null;
  const close = () => (router.canGoBack() ? router.back() : router.replace('/'));
  return (
    <Screen header={<Header title={alert ? alertTitle(alert) : 'Clip'} subtitle={driveTitle(p.drive)} onBack={close} size={24} />}>
      {!data && !error && <Loading />}
      {error && !data && <Problem message={error} onRetry={reload} />}
      {data && !alert && <Problem message="This alert is not on the trip any more." />}
      {alert && !saved && (alert.reviewable ? (
        <ReviewPanel
          alert={alert}
          onJudged={(r) => {
            setSaved(`Saved. ${driveTitle(alert.drive)} score: ${r.score ?? '–'}.`);
            reload();
          }}
        />
      ) : (
        <>
          <ClipPlayer alert={alert} />
          <T muted style={{ lineHeight: 21 }}>
            {alert.name} alerts give no points, so there is nothing to review.
          </T>
        </>
      ))}
      {!!saved && (
        <>
          <T size={20} weight="semibold" accessibilityLiveRegion="polite">
            {saved}
          </T>
          <PillButton label="Back to the trip" onPress={close} />
        </>
      )}
    </Screen>
  );
}
