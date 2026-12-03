// Fleet (owners only): the week for every driver, invites, which account is which face in
// the car, and the vehicles - with "Invite" and "Add a vehicle" (pairing by spoken code).
import { router } from 'expo-router';
import { View } from 'react-native';

import { api, type Fleet as FleetData, type LiveCar, type Person, type Profile } from '@/api';
import { dayTitle, km, plural, shortMoment, when } from '@/format';
import { Icon } from '@/icons';
import { useSession } from '@/session';
import { INK, LILAC, LIME, VIOLET, useTheme } from '@/theme';
import { Empty, Header, Loading, PillButton, Problem, ScoreDot, ScoreRing, Screen, T, Tap, Tile } from '@/ui';
import { useData } from '@/useData';

type All = { fleet: FleetData; users: Person[]; profiles: Profile[]; live: LiveCar[] };

async function loadAll(): Promise<All> {
  const [fleet, people, live] = await Promise.all([api.fleet(), api.people(), api.live().catch(() => ({ cars: [] }))]);
  return { fleet, users: people.users, profiles: people.profiles, live: live.cars };
}

export default function Fleet() {
  const { user } = useSession();
  const { data, error, refreshing, reload } = useData(loadAll);
  if (user?.role !== 'owner') {
    return (
      <Screen header={<Header title="Fleet" />}>
        <Empty title="For owners" text="Only the owner sees the whole fleet." />
      </Screen>
    );
  }
  return (
    <Screen
      header={<Header title="Fleet" subtitle={data ? `${plural(data.fleet.drivers.length, 'driver')}, ${plural(data.fleet.vehicles.length, 'vehicle')}` : ' '} />}
      refreshing={refreshing}
      onRefresh={reload}
    >
      {!data && !error && <Loading />}
      {error && !data && <Problem message={error} onRetry={reload} />}
      {data && <Body d={data} />}
    </Screen>
  );
}

function Body({ d }: { d: All }) {
  const { c } = useTheme();
  const f = d.fleet;
  const driving = d.live.filter((x) => x.moving || (x.kmh ?? 0) >= 5);
  const linkedEmails = new Set(d.profiles.map((p) => p.email).filter(Boolean));
  const waitingAccounts = d.users.filter((u) => u.role === 'driver' && !u.links.length && !linkedEmails.has(u.email));
  return (
    <>
      <View accessibilityLabel="Fleet this week" style={{ backgroundColor: VIOLET, borderRadius: 26, paddingVertical: 20, paddingHorizontal: 22, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
        <View style={{ gap: 6, flexShrink: 1 }}>
          <T size={30} weight="semibold" color="#FFFFFF">
            {km(f.week.km)}
          </T>
          <T color={LILAC}>{plural(f.week.trips, 'trip')} this week</T>
          <T color={LILAC}>the ring is the fleet average</T>
        </View>
        <ScoreRing score={f.week.average_score} size={104} />
      </View>

      <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
        {f.to_review > 0 && (
          <Tap
            onPress={() => router.navigate('/review')}
            style={{ flexDirection: 'row', alignItems: 'center', gap: 8, minHeight: 44, paddingHorizontal: 16, borderRadius: 999, backgroundColor: c.chipBg }}
          >
            <Icon name="review" color={c.chipText} size={17} />
            <T weight="semibold" color={c.chipText}>
              {f.to_review} to review
            </T>
          </Tap>
        )}
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8, minHeight: 44, paddingHorizontal: 16, borderRadius: 999, backgroundColor: c.raised }}>
          <View style={{ width: 9, height: 9, borderRadius: 999, backgroundColor: driving.length ? LIME : c.muted }} />
          <T weight="semibold">{driving.length ? `${driving.map((x) => x.name).join(', ')} driving now` : 'No vehicle driving now'}</T>
        </View>
      </View>

      <Tile style={{ padding: 16, gap: 10 }}>
        <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingHorizontal: 4 }}>
          <T size={19} weight="semibold" accessibilityRole="header">
            Drivers
          </T>
          <Tap
            onPress={() => router.push('/invite')}
            style={{ flexDirection: 'row', alignItems: 'center', gap: 8, minHeight: 44, paddingHorizontal: 20, borderRadius: 999, backgroundColor: LIME }}
          >
            <T size={20} weight="bold" color={INK} style={{ marginTop: -2 }}>
              +
            </T>
            <T size={17} weight="bold" color={INK}>
              Invite
            </T>
          </Tap>
        </View>
        {f.drivers.map((dr) => {
          const profile = d.profiles.find((p) => p.vehicle_id === dr.vehicle_id && p.car_driver_id === dr.car_driver_id);
          const account = profile?.email ? d.users.find((u) => u.email === profile.email) : null;
          return (
            <Tap
              key={`${dr.vehicle_id}/${dr.car_driver_id}`}
              disabled={!dr.car_driver_id}
              onPress={() =>
                router.push({ pathname: '/link', params: { vehicle: dr.vehicle_id, profile: dr.car_driver_id ?? '', name: dr.name } })
              }
              accessibilityLabel={`${dr.name}, ${plural(dr.trips, 'trip')}, ${account ? `account ${account.email}` : 'no account linked'}`}
              style={{ flexDirection: 'row', alignItems: 'center', gap: 12, paddingVertical: 12, paddingHorizontal: 14, borderRadius: 20, backgroundColor: c.raised }}
            >
              <View style={{ width: 44, height: 44, borderRadius: 999, backgroundColor: VIOLET, alignItems: 'center', justifyContent: 'center' }}>
                <T size={18} weight="bold" color="#FFFFFF">
                  {dr.name.charAt(0).toUpperCase()}
                </T>
              </View>
              <View style={{ flex: 1, gap: 2 }}>
                <T size={16} weight="semibold">
                  {dr.name}
                </T>
                <T size={14} muted>
                  {plural(dr.trips, 'trip')}, {km(dr.km)}
                  {dr.alerts_per_100_km !== null ? `, ${dr.alerts_per_100_km} alerts per 100 km` : ''}
                </T>
                <T size={13} color={account ? c.muted : c.accentText} numberOfLines={1}>
                  {account ? `App: ${account.email}` : dr.car_driver_id ? 'No app account linked: tap to link' : 'Face not recognised on these trips'}
                </T>
              </View>
              <ScoreDot score={dr.average_score} />
            </Tap>
          );
        })}
        {waitingAccounts.map((u) => (
          <Dashed key={u.email} icon="you" title={u.name} text="Account made. Next: the face check in the car, then link it here." />
        ))}
        {f.invites.map((i) => (
          <Dashed
            key={`${i.email}${i.sent}`}
            icon="send"
            title={i.name}
            text={i.state === 'expired' ? `Invite expired (sent ${dayTitle(when(i.sent))}). Invite again.` : `Invited ${shortMoment(when(i.sent))}. Not used yet.`}
          />
        ))}
      </Tile>

      {f.vehicles.map((v) => {
        const now = d.live.find((x) => x.vehicle_id === v.id);
        return (
          <Tile key={v.id} style={{ gap: 12 }}>
            <View style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
              <T size={19} weight="semibold" accessibilityRole="header">
                {v.name}
              </T>
              <T size={14} muted>
                {v.id}
              </T>
            </View>
            <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: 8 }}>
              {[
                ['Software', v.software ?? '–', false],
                ['Last upload', v.last_upload ? shortMoment(when(v.last_upload)) : 'none yet', false],
                ['Now', now ? (now.moving || (now.kmh ?? 0) >= 5 ? `${Math.round(now.kmh ?? 0)} km/h` : 'On, parked') : 'Off', !!now],
              ].map(([label, value, good]) => (
                <View key={String(label)} style={{ flexGrow: 1, flexBasis: '45%', paddingVertical: 12, paddingHorizontal: 14, borderRadius: 18, backgroundColor: c.raised, gap: 2 }}>
                  <T size={13} muted>
                    {label}
                  </T>
                  <T size={19} weight="semibold" color={good ? c.accentText : c.text}>
                    {String(value)}
                  </T>
                </View>
              ))}
            </View>
          </Tile>
        );
      })}
      <PillButton label="Add a vehicle" icon="car" kind="outline" onPress={() => router.push('/pair')} />
    </>
  );
}

function Dashed({ icon, title, text }: { icon: 'you' | 'send'; title: string; text: string }) {
  const { c } = useTheme();
  return (
    <View accessible style={{ flexDirection: 'row', alignItems: 'center', gap: 12, paddingVertical: 12, paddingHorizontal: 14, borderRadius: 20, borderWidth: 1.5, borderStyle: 'dashed', borderColor: c.line }}>
      <View style={{ width: 44, height: 44, borderRadius: 999, backgroundColor: c.raised, alignItems: 'center', justifyContent: 'center' }}>
        <Icon name={icon} color={icon === 'you' ? c.accentText : c.muted} size={19} />
      </View>
      <View style={{ flex: 1, gap: 2 }}>
        <T size={16} weight="semibold">
          {title}
        </T>
        <T size={14} muted style={{ lineHeight: 19 }}>
          {text}
        </T>
      </View>
    </View>
  );
}
