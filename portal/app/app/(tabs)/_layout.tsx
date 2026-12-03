// The five tabs and the pill-shaped tab bar of the mockups: the open tab is a wide white
// pill with its name, the others are icons. Review carries the lime "to review" number.
import { Tabs, type BottomTabBarProps } from 'expo-router/js-tabs';
import { useEffect } from 'react';
import { View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { api } from '@/api';
import { setReviewCount, useReviewCount } from '@/badge';
import { useDrivingWatch } from '@/driving';
import { Icon, type IconName } from '@/icons';
import { useSession } from '@/session';
import { INK, LIME, useTheme } from '@/theme';
import { T, Tap } from '@/ui';

const TABS: { name: string; label: string; icon: IconName }[] = [
  { name: 'index', label: 'Home', icon: 'home' },
  { name: 'trips', label: 'Trips', icon: 'trips' },
  { name: 'review', label: 'Review', icon: 'review' },
  { name: 'coaching', label: 'Coaching', icon: 'coach' },
  { name: 'fleet', label: 'Fleet', icon: 'car' }, // owners only
  { name: 'you', label: 'You', icon: 'you' },
];

function PillTabBar({ state, navigateToTab }: BottomTabBarProps) {
  const { c } = useTheme();
  const insets = useSafeAreaInsets();
  const toReview = useReviewCount();
  const { user } = useSession();
  return (
    <View style={{ paddingHorizontal: 14, paddingTop: 8, paddingBottom: Math.max(16, insets.bottom), backgroundColor: c.ground }}>
      <View accessibilityRole="tablist" style={{ flexDirection: 'row', gap: 2, padding: 6, borderRadius: 999, backgroundColor: c.tile }}>
        {state.routes.map((route, i) => {
          const tab = TABS.find((t) => t.name === route.name);
          if (!tab || (tab.name === 'fleet' && user?.role !== 'owner')) return null;
          const on = state.index === i;
          const fg = on ? c.onFg : c.muted;
          return (
            <Tap
              key={route.key}
              accessibilityRole="tab"
              accessibilityLabel={tab.name === 'review' && toReview ? `Review, ${toReview} to review` : tab.label}
              accessibilityState={{ selected: on }}
              onPress={() => {
                if (!on) navigateToTab(route.key);
              }}
              style={{
                flex: on ? 1.9 : 1,
                minHeight: 56,
                borderRadius: 999,
                backgroundColor: on ? c.onBg : 'transparent',
                flexDirection: 'row',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 8,
              }}
            >
              <Icon name={tab.icon} color={fg} />
              {on && (
                <T weight="bold" color={fg} numberOfLines={1}>
                  {tab.label}
                </T>
              )}
              {tab.name === 'review' && toReview > 0 && !on && (
                <View
                  style={{
                    position: 'absolute',
                    top: 6,
                    left: '50%',
                    marginLeft: 4,
                    minWidth: 18,
                    height: 18,
                    paddingHorizontal: 4,
                    borderRadius: 999,
                    backgroundColor: LIME,
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}
                >
                  <T size={11} weight="heavy" color={INK}>
                    {toReview > 99 ? '99+' : String(toReview)}
                  </T>
                </View>
              )}
            </Tap>
          );
        })}
      </View>
    </View>
  );
}

export default function TabsLayout() {
  const { c } = useTheme();
  useDrivingWatch(); // opens the driving screen while your car moves (0.9.6)
  useEffect(() => {
    api
      .reviewQueue()
      .then((q) => setReviewCount(q.alerts.length))
      .catch(() => {});
  }, []);
  return (
    <Tabs
      tabBar={(props) => <PillTabBar {...props} />}
      screenOptions={{ headerShown: false, sceneStyle: { backgroundColor: c.ground } }}
    >
      {TABS.map((t) => (
        <Tabs.Screen key={t.name} name={t.name} options={{ title: t.label }} />
      ))}
    </Tabs>
  );
}
