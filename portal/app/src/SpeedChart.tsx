// "Speed and alerts": the trip's speed (one value a second from the car's OBD) as a black
// line on the lime tile, a violet dot where each alert started, dashed line at 50 km/h.
import { useMemo, useState } from 'react';
import { View } from 'react-native';
import Svg, { Circle, Line, Polyline } from 'react-native-svg';

import type { Alert, Track } from './api';
import { clock } from './format';
import { INK, LIME, OLIVE, VIOLET } from './theme';
import { T } from './ui';

const HEIGHT = 150;
const MAX_POINTS = 400; // enough for a sharp line on a phone, light to draw

export function SpeedChart({ track, alerts, start }: { track: Track | null; alerts: Alert[]; start: Date | null }) {
  const [width, setWidth] = useState(0);
  const kmh = track?.kmh ?? [];
  const every = track?.every_s || 1;
  const seconds = Math.max(1, kmh.length * every);
  const top = Math.max(60, ...kmh.map((v) => v ?? 0)) * 1.1;

  const line = useMemo(() => {
    if (!width || kmh.length < 2) return '';
    const step = Math.max(1, Math.ceil(kmh.length / MAX_POINTS));
    const points: string[] = [];
    for (let i = 0; i < kmh.length; i += step) {
      const v = kmh[i];
      if (v === null || v === undefined) continue; // no reading: the line jumps the gap
      points.push(`${((i * every) / seconds) * width},${HEIGHT - (v / top) * (HEIGHT - 8) - 4}`);
    }
    return points.join(' ');
  }, [width, kmh, every, seconds, top]);

  const beads = alerts
    .filter((a) => a.start_s !== null && !a.recorded_only)
    .map((a) => {
      const i = Math.min(kmh.length - 1, Math.max(0, Math.round((a.start_s ?? 0) / every)));
      const v = kmh[i] ?? a.speed_kmh ?? 0;
      return { key: a.number, x: ((a.start_s ?? 0) / seconds) * width, y: HEIGHT - (v / top) * (HEIGHT - 8) - 4 };
    });

  const end = start ? new Date(start.getTime() + seconds * 1000) : null;
  const y50 = HEIGHT - (50 / top) * (HEIGHT - 8) - 4;
  const fastest = Math.round(Math.max(0, ...kmh.map((v) => v ?? 0)));

  return (
    <View
      accessible
      accessibilityLabel={`Speed and alerts: speed over the ${Math.round(seconds / 60)}-minute trip, 0 to ${fastest} km/h, with ${beads.length} alerts`}
      style={{ backgroundColor: LIME, borderRadius: 26, paddingTop: 18, paddingHorizontal: 18, paddingBottom: 14 }}
    >
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline' }}>
        <T size={19} weight="bold" color={INK}>
          Speed and alerts
        </T>
        <T size={13} color={OLIVE}>
          a dot for each alert
        </T>
      </View>
      <View style={{ height: HEIGHT, marginTop: 16 }} onLayout={(e) => setWidth(e.nativeEvent.layout.width)}>
        {kmh.length < 2 ? (
          <T color={OLIVE} style={{ marginTop: 50, textAlign: 'center' }}>
            No speed was recorded on this trip.
          </T>
        ) : (
          !!width && (
            <Svg width={width} height={HEIGHT}>
              <Line x1={0} x2={width} y1={y50} y2={y50} stroke={OLIVE} strokeOpacity={0.35} strokeDasharray="6 6" />
              <Polyline points={line} fill="none" stroke={INK} strokeWidth={2.5} strokeLinejoin="round" />
              {beads.map((b) => (
                <Circle key={b.key} cx={b.x} cy={b.y} r={5.8} fill={VIOLET} stroke={LIME} strokeWidth={2.5} />
              ))}
            </Svg>
          )
        )}
      </View>
      <View style={{ flexDirection: 'row', justifyContent: 'space-between', marginTop: 8 }}>
        <T size={13} color={OLIVE}>
          {clock(start)}
        </T>
        <T size={13} color={OLIVE}>
          dashed, 50 km/h
        </T>
        <T size={13} color={OLIVE}>
          {clock(end)}
        </T>
      </View>
    </View>
  );
}
