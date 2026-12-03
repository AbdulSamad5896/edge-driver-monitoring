// The alert's video clip (about 30 s, recorded by the Pi around the alert). Give each alert
// its own <ClipPlayer key=...>: one player is made per clip and never handed another video. It opens a few
// seconds before the alert began, so you see what led to it. The link is a signed one from
// the server (0.9.5): it works for 1-2 hours and needs no sign-in header.
import { useEventListener } from 'expo';
import { useVideoPlayer, VideoView } from 'expo-video';
import { useEffect, useRef, useState } from 'react';
import { View } from 'react-native';

import { absolute, type Alert } from './api';
import { alertTitle, clock, speed, when } from './format';
import { Icon } from './icons';
import { INK, LIME, VIOLET } from './theme';
import { T, Tap } from './ui';

const LEAD_S = 3; // start this many seconds before the alert

export function ClipPlayer({ alert, height = 214 }: { alert: Alert; height?: number }) {
  const start = Math.max(0, (alert.clip_offset_s ?? 0) - LEAD_S);
  const player = useVideoPlayer(alert.clip_url ? absolute(alert.clip_url) : null, (p) => {
    p.loop = false;
    p.muted = true; // the car records no sound
    p.timeUpdateEventInterval = 0.25;
  });
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState(0);
  const [failed, setFailed] = useState(false);
  const [ended, setEnded] = useState(false);
  const placed = useRef(false);

  // stop playback before this clip is replaced or the screen closes (a browser complains
  // when a video is pulled away while it is starting to play)
  useEffect(
    () => () => {
      try {
        player.pause();
      } catch {
        // the player is already gone
      }
    },
    [player],
  );

  useEventListener(player, 'statusChange', ({ status }) => {
    if (status === 'error') setFailed(true);
    if (status === 'readyToPlay' && !placed.current) {
      placed.current = true;
      player.currentTime = start;
    }
  });
  useEventListener(player, 'playingChange', ({ isPlaying }) => setPlaying(isPlaying));
  useEventListener(player, 'timeUpdate', ({ currentTime }) => {
    const d = player.duration || 0;
    setProgress(d ? currentTime / d : 0);
    if (d && currentTime >= d - 0.15) setEnded(true);
  });
  useEventListener(player, 'playToEnd', () => setEnded(true));

  const toggle = () => {
    if (playing) {
      player.pause();
      return;
    }
    if (ended) {
      player.currentTime = start;
      setEnded(false);
    }
    player.play();
  };

  const alertAt = player.duration ? (alert.clip_offset_s ?? 0) / player.duration : 0.5;
  const label = `${alertTitle(alert)} clip`;

  return (
    <View style={{ height, borderRadius: 26, overflow: 'hidden', backgroundColor: '#08080A' }}>
      {alert.clip_url && !failed ? (
        <VideoView player={player} style={{ width: '100%', height: '100%' }} contentFit="contain" nativeControls={false} />
      ) : (
        <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center', padding: 24 }}>
          <T color="#FFFFFF" style={{ textAlign: 'center', lineHeight: 21 }}>
            {failed ? 'This clip could not be played. Pull down to refresh and try again.' : 'No clip was recorded for this alert.'}
          </T>
        </View>
      )}
      <View pointerEvents="none" style={{ position: 'absolute', left: 14, top: 14, right: 14, flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
        {[clock(when(alert.start_time)), speed(alert.speed_kmh)].map((s) => (
          <View key={s} style={{ paddingVertical: 6, paddingHorizontal: 12, borderRadius: 999, backgroundColor: 'rgba(0,0,0,0.6)' }}>
            <T size={14} weight="semibold" color="#FFFFFF">
              {s}
            </T>
          </View>
        ))}
        <View style={{ paddingVertical: 6, paddingHorizontal: 12, borderRadius: 999, backgroundColor: VIOLET }}>
          <T size={14} weight="bold" color="#FFFFFF">
            {alertTitle(alert)}
          </T>
        </View>
      </View>
      {alert.clip_url && !failed && (
        <>
          <Tap
            onPress={toggle}
            accessibilityLabel={playing ? `Pause the ${label}` : `Play the ${label}`}
            style={{ position: 'absolute', inset: 0, alignItems: 'center', justifyContent: 'center' }}
          >
            {!playing && (
              <View style={{ width: 72, height: 72, borderRadius: 999, backgroundColor: LIME, alignItems: 'center', justifyContent: 'center' }}>
                <Icon name={ended ? 'replay' : 'play'} color={INK} size={26} width={2.2} />
              </View>
            )}
          </Tap>
          <View pointerEvents="none" style={{ position: 'absolute', left: 16, right: 16, bottom: 18, height: 6, borderRadius: 999, backgroundColor: 'rgba(255,255,255,0.18)' }}>
            <View style={{ width: `${Math.round(progress * 100)}%`, height: '100%', borderRadius: 999, backgroundColor: '#FFFFFF' }} />
            <View
              style={{
                position: 'absolute',
                left: `${Math.round(alertAt * 100)}%`,
                top: -5,
                width: 16,
                height: 16,
                marginLeft: -8,
                borderRadius: 999,
                backgroundColor: VIOLET,
                borderWidth: 2.5,
                borderColor: '#FFFFFF',
              }}
            />
          </View>
        </>
      )}
    </View>
  );
}
