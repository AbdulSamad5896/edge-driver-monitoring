// Colours, fonts and the light/dark switch - the exact values of the approved mockups
// (claude.ai canvas "DMS portal", phone pages): violet + lime tiles on a near-black ground.
import AsyncStorage from '@react-native-async-storage/async-storage';
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import { useColorScheme } from 'react-native';

export const VIOLET = '#5B34F2';
export const LIME = '#D6FF3F';
export const INK = '#0F0F12'; // text on lime
export const LILAC = '#DCD3FF'; // quiet text on violet
export const OLIVE = '#3B4210'; // quiet text on lime

const dark = {
  name: 'dark' as const,
  ground: '#0F0F12',
  tile: '#1B1B1F',
  raised: '#26262B',
  line: '#34343B',
  text: '#F4F4F6',
  muted: '#A1A1AA',
  accentText: LIME, // lime text on the ground (links, points)
  chipBg: '#3B4210',
  chipText: LIME,
  onBg: '#FFFFFF', // the selected tab pill
  onFg: '#0F0F12',
  mark: LIME, // progress bars
  scrim: 'rgba(5,5,8,0.62)',
};
type Palette = Omit<typeof dark, 'name'> & { name: 'dark' | 'light' };
const light: Palette = {
  name: 'light',
  ground: '#E9E9EC',
  tile: '#FFFFFF',
  raised: '#F1F1F4',
  line: '#D6D6DD',
  text: '#121216',
  muted: '#5C5C66',
  accentText: '#4A5A00',
  chipBg: '#EDFFB3',
  chipText: '#3D4A00',
  onBg: '#121216',
  onFg: '#FFFFFF',
  mark: '#6E8C00',
  scrim: 'rgba(18,18,22,0.38)',
};
export type Colors = Palette;

// Urbanist, loaded in app/_layout.tsx. Each weight is its own font file.
export const font = {
  regular: 'Urbanist_400Regular',
  medium: 'Urbanist_500Medium',
  semibold: 'Urbanist_600SemiBold',
  bold: 'Urbanist_700Bold',
  heavy: 'Urbanist_800ExtraBold',
};

export type Mode = 'system' | 'dark' | 'light';
type ThemeValue = { c: Colors; mode: Mode; setMode: (m: Mode) => void; toggle: () => void };
const ThemeContext = createContext<ThemeValue | null>(null);
const KEY = 'dms.theme';

export function ThemeProvider({ children }: { children: ReactNode }) {
  const system = useColorScheme(); // what the phone is set to
  const [mode, setModeState] = useState<Mode>('system');
  useEffect(() => {
    AsyncStorage.getItem(KEY)
      .then((m) => m && setModeState(m as Mode))
      .catch(() => {});
  }, []);
  const value = useMemo<ThemeValue>(() => {
    const isDark = mode === 'system' ? system !== 'light' : mode === 'dark';
    const setMode = (m: Mode) => {
      setModeState(m);
      AsyncStorage.setItem(KEY, m).catch(() => {});
    };
    return { c: isDark ? dark : light, mode, setMode, toggle: () => setMode(isDark ? 'light' : 'dark') };
  }, [mode, system]);
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeValue {
  const t = useContext(ThemeContext);
  if (!t) throw new Error('useTheme outside ThemeProvider');
  return t;
}
