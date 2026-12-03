// The building blocks every screen is made of: text, tiles, pill buttons, the score ring,
// headers, form fields, and the loading / error / empty states.
import { useEffect, useState, type ReactNode } from 'react';
import {
  AccessibilityInfo,
  ActivityIndicator,
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
  type PressableProps,
  type StyleProp,
  type TextProps,
  type TextStyle,
  type ViewStyle,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import Svg, { Circle } from 'react-native-svg';

import { Icon, Logo, type IconName } from './icons';
import { font, INK, LIME, VIOLET, useTheme } from './theme';

// ---- text -----------------------------------------------------------------------------------
type Weight = keyof typeof font;
export function T({
  size = 15,
  weight = 'regular',
  color,
  muted,
  style,
  ...rest
}: TextProps & { size?: number; weight?: Weight; color?: string; muted?: boolean }) {
  const { c } = useTheme();
  return (
    <Text
      {...rest}
      style={[
        { fontFamily: font[weight], fontSize: size, color: color ?? (muted ? c.muted : c.text) },
        style,
      ]}
    />
  );
}

// ---- pressing: everything you can tap gives a small "lift" -----------------------------------
export function Tap({
  style,
  children,
  ...rest
}: PressableProps & { style?: StyleProp<ViewStyle>; children: ReactNode }) {
  return (
    <Pressable
      accessibilityRole={rest.accessibilityRole ?? 'button'}
      {...rest}
      style={({ pressed }) => [style, pressed && { opacity: 0.85, transform: [{ scale: 0.985 }] }]}
    >
      {children}
    </Pressable>
  );
}

// ---- tiles ----------------------------------------------------------------------------------
export function Tile({ style, children }: { style?: StyleProp<ViewStyle>; children: ReactNode }) {
  const { c } = useTheme();
  return <View style={[styles.tile, { backgroundColor: c.tile }, style]}>{children}</View>;
}

// ---- the screen: header + scrolling content ---------------------------------------------------
export function Screen({
  header,
  children,
  refreshing,
  onRefresh,
  scroll = true,
}: {
  header: ReactNode;
  children: ReactNode;
  refreshing?: boolean;
  onRefresh?: () => void;
  scroll?: boolean;
}) {
  const { c } = useTheme();
  return (
    <SafeAreaView edges={['top']} style={{ flex: 1, backgroundColor: c.ground }}>
      {header}
      {scroll ? (
        <ScrollView
          style={{ flex: 1 }}
          contentContainerStyle={styles.content}
          showsVerticalScrollIndicator={false}
          refreshControl={
            onRefresh ? (
              <RefreshControl refreshing={!!refreshing} onRefresh={onRefresh} tintColor={c.muted} />
            ) : undefined
          }
        >
          {children}
        </ScrollView>
      ) : (
        <View style={[styles.content, { flex: 1 }]}>{children}</View>
      )}
    </SafeAreaView>
  );
}

export function RoundButton({
  icon,
  label,
  onPress,
}: {
  icon: IconName;
  label: string;
  onPress: () => void;
}) {
  const { c } = useTheme();
  return (
    <Tap onPress={onPress} accessibilityLabel={label} style={[styles.round, { backgroundColor: c.tile }]}>
      <Icon name={icon} color={c.text} size={21} />
    </Tap>
  );
}

export function ThemeButton() {
  const { c, toggle } = useTheme();
  const dark = c.name === 'dark';
  return (
    <RoundButton
      icon={dark ? 'sun' : 'moon'}
      label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
      onPress={toggle}
    />
  );
}

export function Header({
  title,
  subtitle,
  onBack,
  logo,
  size = 28,
}: {
  title: string;
  subtitle?: string;
  onBack?: () => void;
  logo?: boolean;
  size?: number;
}) {
  return (
    <View style={styles.header}>
      {onBack && <RoundButton icon="back" label="Back" onPress={onBack} />}
      {logo && <LogoTile size={48} />}
      <View style={{ flexShrink: 1, gap: 2 }}>
        <T size={size} weight="bold" style={{ letterSpacing: -0.4 }} accessibilityRole="header" numberOfLines={1}>
          {title}
        </T>
        {!!subtitle && (
          <T muted numberOfLines={1}>
            {subtitle}
          </T>
        )}
      </View>
      <View style={{ flex: 1 }} />
      <ThemeButton />
    </View>
  );
}

export function LogoTile({ size = 48 }: { size?: number }) {
  return (
    <View
      style={{
        width: size,
        height: size,
        borderRadius: size / 3,
        backgroundColor: VIOLET,
        alignItems: 'center',
        justifyContent: 'center',
      }}
    >
      <Logo size={size} />
    </View>
  );
}

// ---- pill buttons ----------------------------------------------------------------------------
export function PillButton({
  label,
  onPress,
  kind = 'lime',
  icon,
  disabled,
  busy,
  style,
}: {
  label: string;
  onPress: () => void;
  kind?: 'lime' | 'outline' | 'violet';
  icon?: IconName;
  disabled?: boolean;
  busy?: boolean;
  style?: StyleProp<ViewStyle>;
}) {
  const { c } = useTheme();
  const bg = kind === 'lime' ? LIME : kind === 'violet' ? VIOLET : 'transparent';
  const fg = kind === 'lime' ? INK : kind === 'violet' ? '#FFFFFF' : c.text;
  return (
    <Tap
      onPress={onPress}
      disabled={disabled || busy}
      accessibilityState={{ disabled: !!(disabled || busy), busy: !!busy }}
      style={[
        styles.pill,
        { backgroundColor: bg, opacity: disabled ? 0.45 : 1 },
        kind === 'outline' && { borderWidth: 1.5, borderColor: c.line },
        style,
      ]}
    >
      {busy ? (
        <ActivityIndicator color={fg} />
      ) : (
        <>
          {icon && <Icon name={icon} color={fg} size={19} width={2.4} />}
          <T size={17} weight={kind === 'outline' ? 'semibold' : 'bold'} color={fg} numberOfLines={1}>
            {label}
          </T>
        </>
      )}
    </Tap>
  );
}

/** "7 days | 30 days | To review" */
export function Segmented<K extends string>({
  options,
  value,
  onChange,
  label,
}: {
  options: { key: K; label: string }[];
  value: K;
  onChange: (k: K) => void;
  label: string;
}) {
  const { c } = useTheme();
  return (
    <View accessibilityRole="tablist" accessibilityLabel={label} style={[styles.segment, { backgroundColor: c.raised }]}>
      {options.map((o) => {
        const on = o.key === value;
        return (
          <Tap
            key={o.key}
            accessibilityRole="tab"
            accessibilityState={{ selected: on }}
            onPress={() => onChange(o.key)}
            style={[styles.segmentItem, on && { backgroundColor: LIME }]}
          >
            <T weight="semibold" color={on ? INK : c.accentText}>
              {o.label}
            </T>
          </Tap>
        );
      })}
    </View>
  );
}

// ---- the score ------------------------------------------------------------------------------
function useReducedMotion() {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    AccessibilityInfo.isReduceMotionEnabled()
      .then(setReduced)
      .catch(() => {});
  }, []);
  return reduced;
}

/** The white ring on violet: fills to the score, drawn in over 1.2 s. */
export function ScoreRing({ score, size = 108, stroke = 9 }: { score: number | null; size?: number; stroke?: number }) {
  const target = score ?? 0;
  const reduced = useReducedMotion();
  const [shown, setShown] = useState(reduced ? target : 0);
  useEffect(() => {
    if (reduced) {
      setShown(target);
      return;
    }
    let frame = 0;
    const t0 = Date.now();
    const step = () => {
      const k = Math.min(1, (Date.now() - t0) / 1200);
      setShown(target * (1 - Math.pow(1 - k, 3))); // ease-out
      if (k < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [target, reduced]);
  const r = (size - stroke) / 2;
  const length = 2 * Math.PI * r;
  return (
    <View
      style={{ width: size, height: size }}
      accessible
      accessibilityRole="image"
      accessibilityLabel={score === null ? 'No score' : `Score ${score} of 100`}
    >
      <Svg width={size} height={size}>
        <Circle cx={size / 2} cy={size / 2} r={r} stroke="rgba(255,255,255,0.18)" strokeWidth={stroke} fill="none" />
        {score !== null && shown > 0.5 && (
          <Circle
            cx={size / 2}
            cy={size / 2}
            r={r}
            stroke="#FFFFFF"
            strokeWidth={stroke}
            fill="none"
            strokeLinecap="round"
            strokeDasharray={`${(length * shown) / 100} ${length}`}
            transform={`rotate(-90 ${size / 2} ${size / 2})`}
          />
        )}
      </Svg>
      <View style={[StyleSheet.absoluteFill, { alignItems: 'center', justifyContent: 'center' }]}>
        <T size={size * 0.3} weight="bold" color="#FFFFFF">
          {score === null ? '–' : String(score)}
        </T>
      </View>
    </View>
  );
}

/** The small violet circle with the score, on trip rows. */
export function ScoreDot({ score }: { score: number | null }) {
  return (
    <View
      style={styles.dot}
      accessible
      accessibilityLabel={score === null ? 'no score' : `score ${score}`}
    >
      <T size={17} weight="bold" color="#FFFFFF">
        {score === null ? '–' : String(score)}
      </T>
    </View>
  );
}

export function LimeBadge({ text }: { text: string }) {
  return (
    <View style={styles.badge}>
      <T size={13} weight="bold" color={INK}>
        {text}
      </T>
    </View>
  );
}

// ---- forms ----------------------------------------------------------------------------------
export function Field({
  label,
  value,
  onChange,
  secure,
  placeholder,
  keyboard = 'default',
  autoComplete,
  hint,
  autoCapitalize = 'none',
  onSubmit,
}: {
  label: string;
  value: string;
  onChange: (s: string) => void;
  secure?: boolean;
  placeholder?: string;
  keyboard?: 'default' | 'email-address' | 'url';
  autoComplete?: 'email' | 'password' | 'new-password' | 'name' | 'off';
  hint?: string;
  autoCapitalize?: 'none' | 'words' | 'characters';
  onSubmit?: () => void;
}) {
  const { c } = useTheme();
  return (
    <View style={{ gap: 6 }}>
      <T weight="semibold" muted nativeID={`label-${label}`}>
        {label}
      </T>
      <TextInput
        accessibilityLabel={label}
        value={value}
        onChangeText={onChange}
        secureTextEntry={secure}
        placeholder={placeholder}
        placeholderTextColor={c.muted}
        keyboardType={keyboard}
        autoCapitalize={autoCapitalize}
        autoCorrect={false}
        autoComplete={autoComplete}
        onSubmitEditing={onSubmit}
        style={[
          styles.input,
          { backgroundColor: c.tile, color: c.text, borderColor: c.line, fontFamily: font.medium },
        ]}
      />
      {!!hint && <T size={13} muted>{hint}</T>}
    </View>
  );
}

// ---- states ---------------------------------------------------------------------------------
export function Loading({ label = 'Loading' }: { label?: string }) {
  const { c } = useTheme();
  return (
    <View style={styles.center} accessibilityLabel={label}>
      <ActivityIndicator color={c.muted} />
    </View>
  );
}

export function Problem({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <Tile style={{ gap: 12 }}>
      <T size={17} weight="semibold">
        Something went wrong
      </T>
      <T muted style={{ lineHeight: 21 }}>
        {message}
      </T>
      {onRetry && <PillButton label="Try again" kind="outline" onPress={onRetry} />}
    </Tile>
  );
}

export function Empty({ title, text }: { title: string; text: string }) {
  return (
    <Tile style={{ gap: 6 }}>
      <T size={17} weight="semibold">
        {title}
      </T>
      <T muted style={{ lineHeight: 21 }}>
        {text}
      </T>
    </Tile>
  );
}

export const styles = StyleSheet.create({
  content: { paddingHorizontal: 18, paddingTop: 4, paddingBottom: 24, gap: 12 },
  header: { paddingHorizontal: 18, paddingTop: 18, paddingBottom: 10, flexDirection: 'row', alignItems: 'center', gap: 12 },
  tile: { borderRadius: 26, paddingVertical: 18, paddingHorizontal: 20 },
  round: { width: 48, height: 48, borderRadius: 999, alignItems: 'center', justifyContent: 'center' },
  pill: { minHeight: 56, borderRadius: 999, paddingHorizontal: 22, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 10 },
  segment: { flexDirection: 'row', gap: 4, padding: 5, borderRadius: 999 },
  segmentItem: { flex: 1, minHeight: 44, borderRadius: 999, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 8 },
  dot: { width: 44, height: 44, borderRadius: 999, backgroundColor: VIOLET, alignItems: 'center', justifyContent: 'center' },
  badge: { alignSelf: 'flex-start', marginTop: 4, paddingVertical: 4, paddingHorizontal: 10, borderRadius: 999, backgroundColor: LIME },
  input: { minHeight: 54, borderRadius: 18, borderWidth: 1.5, paddingHorizontal: 16, fontSize: 17 },
  center: { paddingVertical: 48, alignItems: 'center', justifyContent: 'center' },
});

export type { TextStyle };
