// The line icons of the mockups (24 x 24, 1.8 stroke, round ends), drawn with react-native-svg.
import Svg, { Circle, Path, Rect } from 'react-native-svg';

export type IconName =
  | 'home' | 'trips' | 'review' | 'coach' | 'you' | 'sun' | 'moon' | 'back' | 'play'
  | 'check' | 'close' | 'chevron' | 'bell' | 'lock' | 'signout' | 'car' | 'server' | 'key'
  | 'pause' | 'replay' | 'send' | 'share';

export function Icon({
  name,
  size = 22,
  color,
  width = 1.8,
}: {
  name: IconName;
  size?: number;
  color: string;
  width?: number;
}) {
  const p = { stroke: color, strokeWidth: width, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const, fill: 'none' };
  return (
    <Svg width={size} height={size} viewBox="0 0 24 24">
      {name === 'home' && (
        <>
          <Rect x="4" y="4" width="6.5" height="6.5" rx="3.2" {...p} />
          <Rect x="13.5" y="4" width="6.5" height="6.5" rx="3.2" {...p} />
          <Rect x="4" y="13.5" width="6.5" height="6.5" rx="3.2" {...p} />
          <Rect x="13.5" y="13.5" width="6.5" height="6.5" rx="3.2" {...p} />
        </>
      )}
      {name === 'trips' && (
        <>
          <Circle cx="6" cy="18" r="2.2" {...p} />
          <Circle cx="18" cy="6" r="2.2" {...p} />
          <Path d="M8 18h7.5a3.5 3.5 0 0 0 0-7h-7a3.5 3.5 0 0 1 0-7H16" {...p} />
        </>
      )}
      {name === 'review' && (
        <>
          <Path d="M22 12h-6l-2 3h-4l-2-3H2" {...p} />
          <Path d="M5.5 5h13L22 12v6a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-6z" {...p} />
        </>
      )}
      {name === 'coach' && (
        <>
          <Circle cx="12" cy="12" r="9" {...p} />
          <Circle cx="12" cy="12" r="5" {...p} />
          <Circle cx="12" cy="12" r="1" {...p} />
        </>
      )}
      {name === 'you' && (
        <>
          <Circle cx="12" cy="12" r="9" {...p} />
          <Path d="M8.5 14.5a4.5 4.5 0 0 0 7 0M9 9.5h.01M15 9.5h.01" {...p} />
        </>
      )}
      {name === 'sun' && (
        <>
          <Circle cx="12" cy="12" r="4" {...p} />
          <Path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" {...p} />
        </>
      )}
      {name === 'moon' && <Path d="M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z" {...p} />}
      {name === 'back' && <Path d="M19 12H5M11 6l-6 6 6 6" {...p} />}
      {name === 'play' && <Path d="M8 5l11 7-11 7z" {...p} />}
      {name === 'pause' && <Path d="M8 5v14M16 5v14" {...p} />}
      {name === 'replay' && <Path d="M4 12a8 8 0 1 0 2.3-5.6M4 4v4h4" {...p} />}
      {name === 'check' && <Path d="M20 6L9 17l-5-5" {...p} />}
      {name === 'send' && <Path d="M21 3L10 14M21 3l-7 18-4-7-7-4z" {...p} />}
      {name === 'share' && <Path d="M12 15V4M8 8l4-4 4 4M5 13v6a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-6" {...p} />}
      {name === 'close' && <Path d="M18 6L6 18M6 6l12 12" {...p} />}
      {name === 'chevron' && <Path d="M9 6l6 6-6 6" {...p} />}
      {name === 'bell' && (
        <>
          <Path d="M6 16V11a6 6 0 0 1 12 0v5l1.5 2h-15z" {...p} />
          <Path d="M10 20.5a2 2 0 0 0 4 0" {...p} />
        </>
      )}
      {name === 'lock' && (
        <>
          <Rect x="5" y="11" width="14" height="10" rx="2.5" {...p} />
          <Path d="M8 11V8a4 4 0 0 1 8 0v3" {...p} />
        </>
      )}
      {name === 'signout' && <Path d="M14 4h5v16h-5M10 8l-4 4 4 4M6 12h10" {...p} />}
      {name === 'car' && (
        <>
          <Path d="M5 16l1.5-6A2 2 0 0 1 8.4 8.5h7.2a2 2 0 0 1 1.9 1.5L19 16" {...p} />
          <Rect x="3" y="15" width="18" height="4" rx="2" {...p} />
          <Circle cx="7.5" cy="19.5" r="1.5" {...p} />
          <Circle cx="16.5" cy="19.5" r="1.5" {...p} />
        </>
      )}
      {name === 'server' && (
        <>
          <Rect x="4" y="4" width="16" height="7" rx="2.5" {...p} />
          <Rect x="4" y="13" width="16" height="7" rx="2.5" {...p} />
          <Path d="M8 7.5h.01M8 16.5h.01" {...p} />
        </>
      )}
      {name === 'key' && (
        <>
          <Circle cx="8" cy="15" r="4" {...p} />
          <Path d="M11 12l8-8M16 7l2 2M14 9l2 2" {...p} />
        </>
      )}
    </Svg>
  );
}

/** The DMS mark: a white D with a lime bar, on the violet rounded square. */
export function Logo({ size = 48 }: { size?: number }) {
  const s = size * 0.52;
  return (
    <Svg width={s} height={s} viewBox="0 0 34 34">
      <Path d="M7 8h9a9 9 0 0 1 0 18H7z" stroke="#FFFFFF" strokeWidth={3.4} strokeLinejoin="round" fill="none" />
      <Path d="M3 17h17" stroke="#D6FF3F" strokeWidth={3.4} strokeLinecap="round" />
    </Svg>
  );
}
