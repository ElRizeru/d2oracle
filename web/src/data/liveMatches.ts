import { createEmptyDraft } from "./draftPresets";
import { HERO_ROLE_PRIORS } from "./heroRolePriors";
import type { DraftSlot, HeroMeta, RolePosition } from "../types/oracle";

const OPENDOTA_LIVE_URL = "https://api.opendota.com/api/live";
const OPENDOTA_PRO_MATCHES_URL = "https://api.opendota.com/api/proMatches";
const OPENDOTA_TEAM_URL = "https://api.opendota.com/api/teams";

const LEAGUE_NAME_CACHE_TTL_MS = 10 * 60_000;
const TEAM_LOGO_CONCURRENCY = 4;

interface LiveMatchPlayer {
  accountId: number;
  heroId: number | null;
  team: 0 | 1;
  teamSlot: number;
  fantasyRole: number;
  assignedPosition: RolePosition;
  name: string;
}

export interface LiveTournamentMatch {
  matchId: string;
  leagueId: number;
  leagueName: string;
  radiantTeamId: number;
  direTeamId: number;
  radiantName: string;
  direName: string;
  radiantLogoUrl: string | null;
  direLogoUrl: string | null;
  radiantScore: number;
  direScore: number;
  radiantLead: number;
  gameTimeSec: number;
  spectators: number;
  radiantPlayers: (LiveMatchPlayer | null)[];
  direPlayers: (LiveMatchPlayer | null)[];
  pickedCount: number;
  isDraftComplete: boolean;
}

interface RawLivePlayer {
  account_id?: unknown;
  hero_id?: unknown;
  team?: unknown;
  team_slot?: unknown;
  fantasy_role?: unknown;
  name?: unknown;
}

interface RawLiveGame {
  match_id?: unknown;
  league_id?: unknown;
  deactivate_time?: unknown;
  team_id_radiant?: unknown;
  team_id_dire?: unknown;
  team_name_radiant?: unknown;
  team_name_dire?: unknown;
  radiant_score?: unknown;
  dire_score?: unknown;
  radiant_lead?: unknown;
  game_time?: unknown;
  spectators?: unknown;
  players?: unknown;
}

interface RawProMatch {
  leagueid?: unknown;
  league_name?: unknown;
}

interface UnassignedLivePlayer {
  accountId: number;
  heroId: number | null;
  team: 0 | 1;
  teamSlot: number;
  fantasyRole: number;
  name: string;
}

let cachedLeagueNames: { map: Record<number, string>; fetchedAt: number } | null = null;
const teamLogoCache = new Map<number, string | null>();

function toSafeInt(value: unknown, fallback = 0): number {
  if (typeof value === "number" && Number.isFinite(value)) {
    return Math.trunc(value);
  }
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number.parseInt(value, 10);
    if (Number.isFinite(parsed)) {
      return parsed;
    }
  }
  return fallback;
}

function cleanTeamName(value: unknown, fallback: string): string {
  if (typeof value !== "string") return fallback;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : fallback;
}

function cleanPlayerName(value: unknown): string {
  if (typeof value !== "string") return "";
  return value.trim();
}

export function formatGameClock(gameTimeSec: number): string {
  if (!Number.isFinite(gameTimeSec)) return "0:00";
  const neg = gameTimeSec < 0;
  const abs = Math.abs(Math.trunc(gameTimeSec));
  const mins = Math.floor(abs / 60);
  const secs = abs % 60;
  const formatted = `${mins}:${String(secs).padStart(2, "0")}`;
  return neg ? `-${formatted}` : formatted;
}

export function formatGoldLead(radiantLead: number): {
  label: string;
  side: "radiant" | "dire" | "even";
} {
  if (!Number.isFinite(radiantLead) || Math.abs(radiantLead) < 500) {
    return { label: "Even gold", side: "even" };
  }
  const absK = (Math.abs(radiantLead) / 1000).toFixed(1);
  if (radiantLead > 0) {
    return { label: `Radiant +${absK}k`, side: "radiant" };
  }
  return { label: `Dire +${absK}k`, side: "dire" };
}

function scorePlayerForPosition(player: UnassignedLivePlayer, posIdx: number): number {
  let score = 0;

  if (player.heroId !== null) {
    const prior = HERO_ROLE_PRIORS[player.heroId];
    const rawShare = prior ? prior[posIdx]! : 200;
    const prob = (rawShare + 8) / 1040;
    score += 2.2 * Math.log(prob);
  }

  switch (player.fantasyRole) {
    case 4:
      score += posIdx === 1 ? 3.0 : posIdx === 0 || posIdx === 2 ? -0.5 : -3.5;
      break;
    case 3:
      score += posIdx === 2 ? 3.0 : posIdx === 0 || posIdx === 1 ? -0.2 : -3.2;
      break;
    case 1:
      score += posIdx === 0 || posIdx === 2 ? 2.0 : posIdx === 1 ? 0.7 : -3.2;
      break;
    case 5:
      score += posIdx === 4 ? 2.8 : posIdx === 3 ? 1.8 : -3.5;
      break;
    case 2:
      score += posIdx === 3 || posIdx === 4 ? 2.4 : -3.5;
      break;
    default:
      break;
  }

  if (player.teamSlot === posIdx + 1) {
    score += 0.35;
  }

  return score;
}

export function assignLiveTeamRoles(
  players: readonly UnassignedLivePlayer[],
): (LiveMatchPlayer | null)[] {
  const capped = players.slice(0, 5);
  const n = capped.length;
  if (n === 0) {
    return [null, null, null, null, null];
  }

  const matrix: number[][] = capped.map((p) => [
    scorePlayerForPosition(p, 0),
    scorePlayerForPosition(p, 1),
    scorePlayerForPosition(p, 2),
    scorePlayerForPosition(p, 3),
    scorePlayerForPosition(p, 4),
  ]);

  let bestScore = Number.NEGATIVE_INFINITY;
  let bestAssignment: number[] = [];
  const used = [false, false, false, false, false];
  const current: number[] = new Array<number>(n);

  function search(playerIdx: number, accScore: number): void {
    if (playerIdx === n) {
      if (accScore > bestScore) {
        bestScore = accScore;
        bestAssignment = current.slice();
      }
      return;
    }
    const row = matrix[playerIdx]!;
    for (let pos = 0; pos < 5; pos++) {
      if (used[pos]) continue;
      used[pos] = true;
      current[playerIdx] = pos;
      search(playerIdx + 1, accScore + row[pos]!);
      used[pos] = false;
    }
  }

  search(0, 0);

  const ordered: (LiveMatchPlayer | null)[] = [null, null, null, null, null];
  for (let i = 0; i < n; i++) {
    const pos = bestAssignment[i]!;
    const p = capped[i]!;
    ordered[pos] = {
      ...p,
      assignedPosition: (pos + 1) as RolePosition,
    };
  }
  return ordered;
}

export function buildLeagueNameMap(rawProMatches: unknown): Record<number, string> {
  const map: Record<number, string> = {};
  if (!Array.isArray(rawProMatches)) {
    return map;
  }
  for (const item of rawProMatches) {
    if (!item || typeof item !== "object") continue;
    const row = item as RawProMatch;
    const leagueId = toSafeInt(row.leagueid, 0);
    const leagueName = typeof row.league_name === "string" ? row.league_name.trim() : "";
    if (leagueId > 0 && leagueName && !map[leagueId]) {
      map[leagueId] = leagueName;
    }
  }
  return map;
}

export function parseLiveTournamentMatches(
  rawLive: unknown,
  leagueNamesById: Record<number, string>,
  validHeroIds: ReadonlySet<number>,
  teamLogosById: Readonly<Record<number, string | null>> = {},
  nowSec: number = Math.floor(Date.now() / 1000),
): LiveTournamentMatch[] {
  if (!Array.isArray(rawLive)) {
    return [];
  }

  const parsed: LiveTournamentMatch[] = [];
  const seenMatchIds = new Set<string>();

  for (const entry of rawLive) {
    if (!entry || typeof entry !== "object") continue;
    const game = entry as RawLiveGame;
    const leagueId = toSafeInt(game.league_id, 0);
    if (leagueId <= 0) continue;
    const deactivateTime = toSafeInt(game.deactivate_time, 0);
    if (deactivateTime > 0 && deactivateTime <= nowSec) continue;

    const rawMid = game.match_id;
    const matchId =
      typeof rawMid === "string"
        ? rawMid.trim()
        : typeof rawMid === "number" && Number.isFinite(rawMid)
          ? String(Math.trunc(rawMid))
          : "";
    if (!matchId || matchId === "0" || seenMatchIds.has(matchId)) continue;

    const rawPlayers = Array.isArray(game.players) ? game.players : [];
    const radiantRaw: UnassignedLivePlayer[] = [];
    const direRaw: UnassignedLivePlayer[] = [];
    const usedHeroIds = new Set<number>();

    for (let idx = 0; idx < rawPlayers.length; idx++) {
      const rp = rawPlayers[idx];
      if (!rp || typeof rp !== "object") continue;
      const p = rp as RawLivePlayer;
      const team = toSafeInt(p.team, -1);
      if (team !== 0 && team !== 1) continue;

      const rawHeroId = toSafeInt(p.hero_id, 0);
      const heroId: number | null =
        rawHeroId > 0 && validHeroIds.has(rawHeroId) && !usedHeroIds.has(rawHeroId)
          ? rawHeroId
          : null;
      if (heroId !== null) {
        usedHeroIds.add(heroId);
      }

      const rawSlot = toSafeInt(p.team_slot, 0);
      const player: UnassignedLivePlayer = {
        accountId: toSafeInt(p.account_id, 0),
        heroId,
        team: team as 0 | 1,
        teamSlot: rawSlot > 0 ? rawSlot : 10 + idx,
        fantasyRole: Math.max(0, toSafeInt(p.fantasy_role, 0)),
        name: cleanPlayerName(p.name),
      };
      if (team === 0) {
        radiantRaw.push(player);
      } else {
        direRaw.push(player);
      }
    }

    radiantRaw.sort((a, b) => a.teamSlot - b.teamSlot);
    direRaw.sort((a, b) => a.teamSlot - b.teamSlot);

    if (radiantRaw.length === 0 && direRaw.length === 0) {
      continue;
    }

    const radiantPlayers = assignLiveTeamRoles(radiantRaw);
    const direPlayers = assignLiveTeamRoles(direRaw);

    const pickedCount =
      radiantPlayers.filter((p) => p?.heroId != null).length +
      direPlayers.filter((p) => p?.heroId != null).length;

    const radiantTeamId = Math.max(0, toSafeInt(game.team_id_radiant, 0));
    const direTeamId = Math.max(0, toSafeInt(game.team_id_dire, 0));
    const radiantName = cleanTeamName(game.team_name_radiant, "Radiant");
    const direName = cleanTeamName(game.team_name_dire, "Dire");
    if (pickedCount === 0 && radiantName === "Radiant" && direName === "Dire") {
      continue;
    }

    seenMatchIds.add(matchId);
    parsed.push({
      matchId,
      leagueId,
      leagueName: leagueNamesById[leagueId] || "Pro Tournament",
      radiantTeamId,
      direTeamId,
      radiantName,
      direName,
      radiantLogoUrl: radiantTeamId > 0 ? (teamLogosById[radiantTeamId] ?? null) : null,
      direLogoUrl: direTeamId > 0 ? (teamLogosById[direTeamId] ?? null) : null,
      radiantScore: Math.max(0, toSafeInt(game.radiant_score, 0)),
      direScore: Math.max(0, toSafeInt(game.dire_score, 0)),
      radiantLead: toSafeInt(game.radiant_lead, 0),
      gameTimeSec: toSafeInt(game.game_time, 0),
      spectators: Math.max(0, toSafeInt(game.spectators, 0)),
      radiantPlayers,
      direPlayers,
      pickedCount,
      isDraftComplete: pickedCount === 10,
    });
  }

  parsed.sort((a, b) => {
    if (a.isDraftComplete !== b.isDraftComplete) {
      return a.isDraftComplete ? -1 : 1;
    }
    if (b.pickedCount !== a.pickedCount) {
      return b.pickedCount - a.pickedCount;
    }
    if (b.spectators !== a.spectators) {
      return b.spectators - a.spectators;
    }
    return b.matchId.localeCompare(a.matchId);
  });

  return parsed;
}

export function liveMatchToDraftSlots(match: LiveTournamentMatch): DraftSlot[] {
  const slots = createEmptyDraft();
  const seen = new Set<number>();

  for (let i = 0; i < 5; i++) {
    const heroId = match.radiantPlayers[i]?.heroId ?? null;
    if (heroId !== null && !seen.has(heroId)) {
      slots[i] = { ...slots[i]!, heroId };
      seen.add(heroId);
    }
  }
  for (let i = 0; i < 5; i++) {
    const heroId = match.direPlayers[i]?.heroId ?? null;
    if (heroId !== null && !seen.has(heroId)) {
      slots[5 + i] = { ...slots[5 + i]!, heroId };
      seen.add(heroId);
    }
  }
  return slots;
}

export function getLivePlayerNameForSlot(
  match: LiveTournamentMatch | null,
  slot: DraftSlot,
): string | null {
  if (!match || slot.heroId === null) return null;
  const list = slot.side === "radiant" ? match.radiantPlayers : match.direPlayers;
  const matched = list.find((p) => p?.heroId === slot.heroId);
  return matched?.name ? matched.name : null;
}

async function fetchLeagueNames(signal?: AbortSignal): Promise<Record<number, string>> {
  const now = Date.now();
  if (cachedLeagueNames && now - cachedLeagueNames.fetchedAt < LEAGUE_NAME_CACHE_TTL_MS) {
    return cachedLeagueNames.map;
  }
  try {
    const resp = await fetch(OPENDOTA_PRO_MATCHES_URL, { signal });
    if (!resp.ok) {
      return cachedLeagueNames?.map ?? {};
    }
    const data: unknown = await resp.json();
    const map = buildLeagueNameMap(data);
    cachedLeagueNames = { map, fetchedAt: Date.now() };
    return map;
  } catch {
    return cachedLeagueNames?.map ?? {};
  }
}

async function fetchTeamLogos(
  teamIds: readonly number[],
  signal?: AbortSignal,
): Promise<Record<number, string | null>> {
  const uniqueIds = Array.from(new Set(teamIds.filter((id) => id > 0)));
  const missing = uniqueIds.filter((id) => !teamLogoCache.has(id));

  if (missing.length > 0) {
    let nextIdx = 0;
    const worker = async () => {
      while (nextIdx < missing.length) {
        if (signal?.aborted) return;
        const teamId = missing[nextIdx++]!;
        try {
          const resp = await fetch(`${OPENDOTA_TEAM_URL}/${teamId}`, { signal });
          if (resp.status === 404) {
            teamLogoCache.set(teamId, null);
            continue;
          }
          if (!resp.ok) {
            continue;
          }
          const data = (await resp.json()) as { logo_url?: unknown };
          const url =
            typeof data.logo_url === "string" && data.logo_url.startsWith("https://")
              ? data.logo_url
              : null;
          teamLogoCache.set(teamId, url);
        } catch {
          // Leave transient failures uncached so later polls can retry.
        }
      }
    };
    const workerCount = Math.min(TEAM_LOGO_CONCURRENCY, missing.length);
    await Promise.all(Array.from({ length: workerCount }, () => worker()));
  }

  const resolved: Record<number, string | null> = {};
  for (const id of uniqueIds) {
    resolved[id] = teamLogoCache.get(id) ?? null;
  }
  return resolved;
}

export async function fetchLiveTournamentMatches(
  heroesById: Record<string, HeroMeta>,
  options?: { signal?: AbortSignal },
): Promise<LiveTournamentMatch[]> {
  const validHeroIds = new Set<number>(
    Object.values(heroesById)
      .map((h) => h.id)
      .filter((id) => Number.isFinite(id) && id > 0),
  );

  const [liveResp, leagueNames] = await Promise.all([
    fetch(OPENDOTA_LIVE_URL, { signal: options?.signal }),
    fetchLeagueNames(options?.signal),
  ]);

  if (!liveResp.ok) {
    throw new Error(`HTTP ${liveResp.status}`);
  }
  const rawLive: unknown = await liveResp.json();
  const baseMatches = parseLiveTournamentMatches(rawLive, leagueNames, validHeroIds);

  const teamIds: number[] = [];
  for (const m of baseMatches) {
    if (m.radiantTeamId > 0) teamIds.push(m.radiantTeamId);
    if (m.direTeamId > 0) teamIds.push(m.direTeamId);
  }
  if (teamIds.length === 0) {
    return baseMatches;
  }

  const logos = await fetchTeamLogos(teamIds, options?.signal);
  return baseMatches.map((m) => ({
    ...m,
    radiantLogoUrl: m.radiantTeamId > 0 ? (logos[m.radiantTeamId] ?? null) : null,
    direLogoUrl: m.direTeamId > 0 ? (logos[m.direTeamId] ?? null) : null,
  }));
}
