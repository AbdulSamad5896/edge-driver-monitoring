// The whole app: fonts, light/dark theme, who is signed in, and which screens exist.
// Signed out you can only reach sign-in and join; signed in, everything else.
import { Urbanist_400Regular } from '@expo-google-fonts/urbanist/400Regular';
import { Urbanist_500Medium } from '@expo-google-fonts/urbanist/500Medium';
import { Urbanist_600SemiBold } from '@expo-google-fonts/urbanist/600SemiBold';
import { Urbanist_700Bold } from '@expo-google-fonts/urbanist/700Bold';
import { Urbanist_800ExtraBold } from '@expo-google-fonts/urbanist/800ExtraBold';
import { useFonts } from 'expo-font';
import { router, Stack, useSegments } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import * as SystemUI from 'expo-system-ui';
import { useEffect } from 'react';
import { View } from 'react-native';
import { SafeAreaProvider } from 'react-native-safe-area-context';

import { setUpHandlers } from '@/notify';
import { SessionProvider, useSession } from '@/session';
import { ThemeProvider, useTheme } from '@/theme';

// Signed out, only sign-in and join can be open; signed in, never those two. Any other
// address (an old link, a notification) goes to sign-in first.
const OPEN_WHEN_SIGNED_OUT = ['sign-in', 'join'];

function Screens() {
  const { c } = useTheme();
  const { ready, user } = useSession();
  const segments = useSegments();
  const outside = OPEN_WHEN_SIGNED_OUT.includes(segments[0] ?? '');
  useEffect(() => {
    SystemUI.setBackgroundColorAsync(c.ground).catch(() => {});
  }, [c.ground]);
  useEffect(() => setUpHandlers(), []); // notifications: show them, open the trip on tap
  useEffect(() => {
    if (!ready) return;
    if (!user && !outside) router.replace('/sign-in');
    else if (user && outside) router.replace('/');
  }, [ready, user, outside]);
  if (!ready) return <View style={{ flex: 1, backgroundColor: c.ground }} />;
  return (
    <>
      <StatusBar style={c.name === 'dark' ? 'light' : 'dark'} />
      <Stack screenOptions={{ headerShown: false, contentStyle: { backgroundColor: c.ground } }}>
        <Stack.Screen name="(tabs)" />
        <Stack.Screen name="trip/[vehicle]/[drive]" />
        <Stack.Screen name="clip" options={{ presentation: 'modal' }} />
        <Stack.Screen name="driving" options={{ presentation: 'fullScreenModal', gestureEnabled: false }} />
        <Stack.Screen name="invite" />
        <Stack.Screen name="link" />
        <Stack.Screen name="pair" />
        <Stack.Screen name="sign-in" />
        <Stack.Screen name="join" />
      </Stack>
      {!user && !outside && <View style={{ position: 'absolute', inset: 0, backgroundColor: c.ground }} />}
    </>
  );
}

export default function RootLayout() {
  const [fontsLoaded] = useFonts({
    Urbanist_400Regular,
    Urbanist_500Medium,
    Urbanist_600SemiBold,
    Urbanist_700Bold,
    Urbanist_800ExtraBold,
  });
  if (!fontsLoaded) return <View style={{ flex: 1, backgroundColor: '#0F0F12' }} />;
  return (
    <SafeAreaProvider>
      <ThemeProvider>
        <SessionProvider>
          <Screens />
        </SessionProvider>
      </ThemeProvider>
    </SafeAreaProvider>
  );
}
