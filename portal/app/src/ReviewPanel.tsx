// "Was this alert right?" - watch the clip, then Yes, real / False alarm (+ what the camera
// really saw). A false alarm stops counting for the score, and its reason becomes a label
// for retraining the look-alike check (admin labels, eye chat).
import { useEffect, useState } from 'react';
import { View } from 'react-native';

import { api, type Alert } from './api';
import { ClipPlayer } from './ClipPlayer';
import { INK, LIME, useTheme } from './theme';
import { PillButton, T, Tap } from './ui';

// the server's reasons (portal.py REASONS) in words, and which fit which alert
const LABEL: Record<string, string> = {
  pen: 'A pen',
  straw: 'A straw',
  food: 'Food or a drink',
  hand: 'Hand at the face',
  glasses: 'Glasses',
  shadow: 'A shadow',
  passenger: 'Another person',
  knife: 'A knife',
  other: 'Something else',
};
const FITS: Record<string, string[]> = {
  SMOKING: ['pen', 'straw', 'food', 'hand', 'other'],
  PHONE_USE: ['hand', 'food', 'other'],
  NO_SEATBELT: ['shadow', 'other'],
  DISTRACTED: ['glasses', 'shadow', 'passenger', 'other'],
  ATTENTION_SHARING: ['glasses', 'shadow', 'passenger', 'other'],
  EYES_OFF_ROAD: ['glasses', 'shadow', 'passenger', 'other'],
  MICROSLEEP: ['glasses', 'shadow', 'other'],
  DROWSY: ['glasses', 'shadow', 'other'],
  SLEEP: ['glasses', 'shadow', 'other'],
};

export type Judged = { verdict: 'real' | 'false'; score: number | null; to_review: number };

export function ReviewPanel({ alert, onJudged }: { alert: Alert; onJudged: (r: Judged) => void }) {
  const { c } = useTheme();
  const [reason, setReason] = useState(alert.review?.reason ?? '');
  const [busy, setBusy] = useState<'real' | 'false' | null>(null);
  const [problem, setProblem] = useState('');
  useEffect(() => {
    setReason(alert.review?.reason ?? '');
    setProblem('');
  }, [alert.vehicle_id, alert.drive, alert.number, alert.review?.reason]);

  async function judge(verdict: 'real' | 'false') {
    setBusy(verdict);
    setProblem('');
    try {
      const r = await api.review(alert, verdict, verdict === 'false' ? reason : '');
      onJudged({ verdict, ...r });
    } catch (e: any) {
      setProblem(e.message);
    } finally {
      setBusy(null);
    }
  }

  const reasons = FITS[alert.condition] ?? Object.keys(LABEL);
  return (
    <View style={{ gap: 12 }}>
      {/* a new player for each alert: swapping a player's video makes it start by itself */}
      <ClipPlayer key={`${alert.clip_url}#${alert.number}`} alert={alert} />
      {alert.review && (
        <T muted>
          You said: {alert.review.verdict === 'real' ? 'real' : `false alarm${alert.review.reason ? `, ${LABEL[alert.review.reason]?.toLowerCase() ?? alert.review.reason}` : ''}`}. You can change it.
        </T>
      )}
      <T size={22} weight="semibold" style={{ marginTop: 4, paddingHorizontal: 2 }} accessibilityRole="header">
        Was this alert right?
      </T>
      <View style={{ flexDirection: 'row', gap: 10 }}>
        <PillButton label="Yes, real" icon="check" onPress={() => judge('real')} busy={busy === 'real'} disabled={!!busy} style={{ flex: 1, minHeight: 60, paddingHorizontal: 12 }} />
        <PillButton label="False alarm" icon="close" kind="outline" onPress={() => judge('false')} busy={busy === 'false'} disabled={!!busy} style={{ flex: 1, minHeight: 60, paddingHorizontal: 12 }} />
      </View>
      <T muted style={{ lineHeight: 21, paddingHorizontal: 2 }}>
        If it was false, what did the camera see? Pick one first.
      </T>
      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
        {reasons.map((r) => {
          const on = reason === r;
          return (
            <Tap
              key={r}
              accessibilityRole="button"
              accessibilityState={{ selected: on }}
              onPress={() => setReason(on ? '' : r)}
              style={{
                minHeight: 44,
                paddingHorizontal: 16,
                borderRadius: 999,
                borderWidth: 1.5,
                borderColor: on ? LIME : c.line,
                backgroundColor: on ? LIME : 'transparent',
                justifyContent: 'center',
              }}
            >
              <T weight="semibold" color={on ? INK : c.text}>
                {LABEL[r] ?? r}
              </T>
            </Tap>
          );
        })}
      </View>
      {!!problem && (
        <View accessibilityLiveRegion="polite" style={{ padding: 14, borderRadius: 18, backgroundColor: c.raised }}>
          <T style={{ lineHeight: 21 }}>{problem}</T>
        </View>
      )}
    </View>
  );
}
