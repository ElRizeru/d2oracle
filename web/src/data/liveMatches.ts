import { createEmptyDraft } from "./draftPresets";
import { HERO_ROLE_PRIORS } from "./heroRolePriors";
import type { DraftSlot, HeroMeta, RolePosition } from "../types/oracle";

const OPENDOTA_LIVE_URL = "https://api.opendota.com/api/live";
const OPENDOTA_PRO_MATCHES_URL = "https://api.opendota.com/api/proMatches";
const OPENDOTA_MATCH_URL = "https://api.opendota.com/api/matches";
const OPENDOTA_TEAM_URL = "https://api.opendota.com/api/teams";

const LEAGUE_NAME_CACHE_TTL_MS = 10 * 60_000;
const MATCH_FALLBACK_HIT_TTL_MS = 30 * 60_000;
const MATCH_FALLBACK_MISS_TTL_MS = 60_000;
const MATCH_FALLBACK_CONCURRENCY = 3;
const KNOWN_LIVE_PLAYERS_MAX_ENTRIES = 64;
const TEAM_LOGO_CACHE_MAX_ENTRIES = 256;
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
  rawPickedCount: number;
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
  match_id?: unknown;
  leagueid?: unknown;
  league_name?: unknown;
}

interface RawMatchFallbackPlayer {
  account_id?: unknown;
  hero_id?: unknown;
  player_slot?: unknown;
  team_number?: unknown;
  team_slot?: unknown;
  name?: unknown;
}

interface UnassignedLivePlayer {
  accountId: number;
  heroId: number | null;
  hasRawHero?: boolean;
  team: 0 | 1;
  teamSlot: number;
  fantasyRole: number;
  name: string;
}

interface ProMatchMeta {
  leagueNames: Record<number, string>;
  finishedMatchIds: Set<string>;
}

let cachedProMatchMeta: (ProMatchMeta & { fetchedAt: number }) | null = null;
let inFlightProMatchMeta: Promise<ProMatchMeta> | null = null;
const teamLogoCache = new Map<number, string | null>();
const matchFallbackCache = new Map<
  string,
  { players: RawMatchFallbackPlayer[] | null; fetchedAt: number }
>();
const knownLivePlayersCache = new Map<string, RawMatchFallbackPlayer[]>();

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
  const absVal = Math.abs(radiantLead);
  const magText =
    absVal >= 1000
      ? `${(absVal / 1000).toFixed(1).replace(/\.0$/, "")}k`
      : String(Math.round(absVal / 10) * 10);
  if (radiantLead > 0) {
    return { label: `Radiant +${magText}`, side: "radiant" };
  }
  return { label: `Dire +${magText}`, side: "dire" };
}

export function isLiveMatchInProgress(
  match: Pick<LiveTournamentMatch, "gameTimeSec" | "radiantScore" | "direScore">,
): boolean {
  return match.gameTimeSec > 0 || match.radiantScore > 0 || match.direScore > 0;
}

function compareMatchIdsDesc(aId: string, bId: string): number {
  try {
    const aNum = BigInt(aId);
    const bNum = BigInt(bId);
    if (aNum !== bNum) {
      return bNum > aNum ? 1 : -1;
    }
    return 0;
  } catch {
    return bId.localeCompare(aId);
  }
}

function compareLivePlayers(a: UnassignedLivePlayer, b: UnassignedLivePlayer): number {
  const aRank = a.heroId !== null ? 0 : a.hasRawHero ? 1 : 2;
  const bRank = b.heroId !== null ? 0 : b.hasRawHero ? 1 : 2;
  return aRank - bRank || a.teamSlot - b.teamSlot;
}

function sortLiveMatches(matches: LiveTournamentMatch[]): LiveTournamentMatch[] {
  return matches.sort((a, b) => {
    if (a.isDraftComplete !== b.isDraftComplete) {
      return a.isDraftComplete ? -1 : 1;
    }
    if (b.pickedCount !== a.pickedCount) {
      return b.pickedCount - a.pickedCount;
    }
    if (b.spectators !== a.spectators) {
      return b.spectators - a.spectators;
    }
    return compareMatchIdsDesc(a.matchId, b.matchId);
  });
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
    const usedRawHeroIds = new Set<number>();

    for (let idx = 0; idx < rawPlayers.length; idx++) {
      const rp = rawPlayers[idx];
      if (!rp || typeof rp !== "object") continue;
      const p = rp as RawLivePlayer;
      const team = toSafeInt(p.team, -1);
      if (team !== 0 && team !== 1) continue;

      const rawHeroId = toSafeInt(p.hero_id, 0);
      const hasRawHero = rawHeroId > 0 && !usedRawHeroIds.has(rawHeroId);
      if (hasRawHero) {
        usedRawHeroIds.add(rawHeroId);
      }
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
        hasRawHero,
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

    radiantRaw.sort(compareLivePlayers);
    direRaw.sort(compareLivePlayers);

    if (radiantRaw.length === 0 && direRaw.length === 0) {
      continue;
    }

    const radiantPlayers = assignLiveTeamRoles(radiantRaw);
    const direPlayers = assignLiveTeamRoles(direRaw);

    const pickedCount =
      radiantPlayers.filter((p) => p?.heroId != null).length +
      direPlayers.filter((p) => p?.heroId != null).length;
    const rawPickedCount =
      Math.min(5, radiantRaw.filter((p) => p.hasRawHero).length) +
      Math.min(5, direRaw.filter((p) => p.hasRawHero).length);

    const radiantTeamId = Math.max(0, toSafeInt(game.team_id_radiant, 0));
    const direTeamId = Math.max(0, toSafeInt(game.team_id_dire, 0));
    const radiantName = cleanTeamName(game.team_name_radiant, "Radiant");
    const direName = cleanTeamName(game.team_name_dire, "Dire");
    if (pickedCount === 0 && rawPickedCount === 0 && radiantName === "Radiant" && direName === "Dire") {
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
      rawPickedCount,
      isDraftComplete: pickedCount === 10,
    });
  }

  return sortLiveMatches(parsed);
}

function parseFallbackTeamAndSlot(
  player: RawMatchFallbackPlayer,
  fallbackIdx: number,
): { team: 0 | 1; teamSlot: number } | null {
  const playerSlot = toSafeInt(player.player_slot, -1);
  if (playerSlot >= 0 && playerSlot <= 255) {
    const team: 0 | 1 = playerSlot < 128 ? 0 : 1;
    const slotOffset = playerSlot & 0x7f;
    return {
      team,
      teamSlot: slotOffset <= 4 ? slotOffset + 1 : 10 + fallbackIdx,
    };
  }

  const teamNum = toSafeInt(player.team_number, -1);
  if (teamNum !== 0 && teamNum !== 1) {
    return null;
  }
  const rawSlot = toSafeInt(player.team_slot, -1);
  return {
    team: teamNum,
    teamSlot: rawSlot >= 0 && rawSlot <= 4 ? rawSlot + 1 : 10 + fallbackIdx,
  };
}

export function backfillLiveMatchPlayers(
  match: LiveTournamentMatch,
  rawFallbackPlayers: unknown,
  validHeroIds: ReadonlySet<number>,
): LiveTournamentMatch {
  if (match.isDraftComplete || !Array.isArray(rawFallbackPlayers) || rawFallbackPlayers.length === 0) {
    return match;
  }

  const toUnassigned = (players: readonly (LiveMatchPlayer | null)[]): UnassignedLivePlayer[] =>
    players
      .filter((p): p is LiveMatchPlayer => p !== null)
      .map((p) => ({
        accountId: p.accountId,
        heroId: p.heroId,
        team: p.team,
        teamSlot: p.teamSlot,
        fantasyRole: p.fantasyRole,
        name: p.name,
      }));

  const radiantRaw = toUnassigned(match.radiantPlayers);
  const direRaw = toUnassigned(match.direPlayers);
  const usedHeroIds = new Set<number>();
  for (const p of radiantRaw) {
    if (p.heroId !== null) usedHeroIds.add(p.heroId);
  }
  for (const p of direRaw) {
    if (p.heroId !== null) usedHeroIds.add(p.heroId);
  }

  let changed = false;

  for (let idx = 0; idx < rawFallbackPlayers.length; idx++) {
    const entry = rawFallbackPlayers[idx];
    if (!entry || typeof entry !== "object") continue;
    const raw = entry as RawMatchFallbackPlayer;
    const parsedSlot = parseFallbackTeamAndSlot(raw, idx);
    if (!parsedSlot) continue;

    const rawHeroId = toSafeInt(raw.hero_id, 0);
    const candidateHeroId = rawHeroId > 0 && validHeroIds.has(rawHeroId) ? rawHeroId : null;
    const accountId = toSafeInt(raw.account_id, 0);
    const name = cleanPlayerName(raw.name);
    const sideList = parsedSlot.team === 0 ? radiantRaw : direRaw;

    const existing =
      (accountId > 0 ? sideList.find((p) => p.accountId === accountId) : undefined) ??
      (candidateHeroId !== null ? sideList.find((p) => p.heroId === candidateHeroId) : undefined) ??
      (parsedSlot.teamSlot >= 1 && parsedSlot.teamSlot <= 5
        ? sideList.find((p) => p.teamSlot === parsedSlot.teamSlot)
        : undefined);

    if (existing) {
      if (existing.heroId === null && candidateHeroId !== null && !usedHeroIds.has(candidateHeroId)) {
        existing.heroId = candidateHeroId;
        usedHeroIds.add(candidateHeroId);
        changed = true;
      }
      if (!existing.name && name) {
        existing.name = name;
        changed = true;
      }
      continue;
    }

    if (sideList.length >= 5 || candidateHeroId === null || usedHeroIds.has(candidateHeroId)) {
      continue;
    }

    usedHeroIds.add(candidateHeroId);
    sideList.push({
      accountId,
      heroId: candidateHeroId,
      team: parsedSlot.team,
      teamSlot: parsedSlot.teamSlot,
      fantasyRole: 0,
      name,
    });
    changed = true;
  }

  if (!changed) {
    return match;
  }

  radiantRaw.sort(compareLivePlayers);
  direRaw.sort(compareLivePlayers);
  const radiantPlayers = assignLiveTeamRoles(radiantRaw);
  const direPlayers = assignLiveTeamRoles(direRaw);
  const pickedCount =
    radiantPlayers.filter((p) => p?.heroId != null).length +
    direPlayers.filter((p) => p?.heroId != null).length;

  return {
    ...match,
    radiantPlayers,
    direPlayers,
    pickedCount,
    rawPickedCount: Math.max(match.rawPickedCount, pickedCount),
    isDraftComplete: pickedCount === 10,
  };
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

function buildFinishedMatchIdSet(rawProMatches: unknown): Set<string> {
  const ids = new Set<string>();
  if (!Array.isArray(rawProMatches)) {
    return ids;
  }
  for (const item of rawProMatches) {
    if (!item || typeof item !== "object") continue;
    const rawMid = (item as RawProMatch).match_id;
    const matchId =
      typeof rawMid === "string"
        ? rawMid.trim()
        : typeof rawMid === "number" && Number.isFinite(rawMid)
          ? String(Math.trunc(rawMid))
          : "";
    if (matchId && matchId !== "0") {
      ids.add(matchId);
    }
  }
  return ids;
}

async function fetchProMatchMeta(signal?: AbortSignal): Promise<ProMatchMeta> {
  const now = Date.now();
  if (cachedProMatchMeta && now - cachedProMatchMeta.fetchedAt < LEAGUE_NAME_CACHE_TTL_MS) {
    return {
      leagueNames: cachedProMatchMeta.leagueNames,
      finishedMatchIds: cachedProMatchMeta.finishedMatchIds,
    };
  }
  if (inFlightProMatchMeta) {
    return inFlightProMatchMeta;
  }

  const task = (async (): Promise<ProMatchMeta> => {
    try {
      const resp = await fetch(OPENDOTA_PRO_MATCHES_URL, { signal });
      if (!resp.ok) {
        return {
          leagueNames: cachedProMatchMeta?.leagueNames ?? {},
          finishedMatchIds: cachedProMatchMeta?.finishedMatchIds ?? new Set<string>(),
        };
      }
      const data: unknown = await resp.json();
      if (!Array.isArray(data)) {
        return {
          leagueNames: cachedProMatchMeta?.leagueNames ?? {},
          finishedMatchIds: cachedProMatchMeta?.finishedMatchIds ?? new Set<string>(),
        };
      }
      const leagueNames = buildLeagueNameMap(data);
      const finishedMatchIds = buildFinishedMatchIdSet(data);
      cachedProMatchMeta = { leagueNames, finishedMatchIds, fetchedAt: Date.now() };
      return { leagueNames, finishedMatchIds };
    } catch {
      return {
        leagueNames: cachedProMatchMeta?.leagueNames ?? {},
        finishedMatchIds: cachedProMatchMeta?.finishedMatchIds ?? new Set<string>(),
      };
    }
  })();

  inFlightProMatchMeta = task;
  try {
    return await task;
  } finally {
    if (inFlightProMatchMeta === task) {
      inFlightProMatchMeta = null;
    }
  }
}

function snapshotMatchPlayers(match: LiveTournamentMatch): RawMatchFallbackPlayer[] {
  const out: RawMatchFallbackPlayer[] = [];
  for (const p of [...match.radiantPlayers, ...match.direPlayers]) {
    if (!p || p.heroId === null) continue;
    const zeroBasedSlot = p.teamSlot >= 1 && p.teamSlot <= 5 ? p.teamSlot - 1 : -1;
    out.push({
      account_id: p.accountId,
      hero_id: p.heroId,
      team_number: p.team,
      team_slot: zeroBasedSlot,
      name: p.name,
    });
  }
  return out;
}

function rememberMatchPlayers(match: LiveTournamentMatch): void {
  if (match.pickedCount === 0) return;
  const existing = knownLivePlayersCache.get(match.matchId);
  if (existing && existing.length >= match.pickedCount) {
    return;
  }
  if (!existing && knownLivePlayersCache.size >= KNOWN_LIVE_PLAYERS_MAX_ENTRIES) {
    const oldestKey = knownLivePlayersCache.keys().next().value;
    if (oldestKey !== undefined) {
      knownLivePlayersCache.delete(oldestKey);
    }
  }
  knownLivePlayersCache.set(match.matchId, snapshotMatchPlayers(match));
}

function setMatchFallbackCache(matchId: string, players: RawMatchFallbackPlayer[] | null): void {
  if (!matchFallbackCache.has(matchId) && matchFallbackCache.size >= KNOWN_LIVE_PLAYERS_MAX_ENTRIES) {
    const oldestKey = matchFallbackCache.keys().next().value;
    if (oldestKey !== undefined) {
      matchFallbackCache.delete(oldestKey);
    }
  }
  matchFallbackCache.set(matchId, { players, fetchedAt: Date.now() });
}

function setTeamLogoCache(teamId: number, logoUrl: string | null): void {
  if (!teamLogoCache.has(teamId) && teamLogoCache.size >= TEAM_LOGO_CACHE_MAX_ENTRIES) {
    const oldestKey = teamLogoCache.keys().next().value;
    if (oldestKey !== undefined) {
      teamLogoCache.delete(oldestKey);
    }
  }
  teamLogoCache.set(teamId, logoUrl);
}

async function fetchMatchFallbackPlayers(
  matchIds: readonly string[],
  signal?: AbortSignal,
): Promise<Record<string, RawMatchFallbackPlayer[] | null>> {
  const now = Date.now();
  const uniqueIds = Array.from(new Set(matchIds.filter((id) => id.length > 0)));
  const missing = uniqueIds.filter((id) => {
    const cached = matchFallbackCache.get(id);
    if (!cached) return true;
    const ttl = cached.players ? MATCH_FALLBACK_HIT_TTL_MS : MATCH_FALLBACK_MISS_TTL_MS;
    return now - cached.fetchedAt >= ttl;
  });

  if (missing.length > 0) {
    let nextIdx = 0;
    let rateLimited = false;
    const worker = async () => {
      while (nextIdx < missing.length && !rateLimited) {
        if (signal?.aborted) return;
        const matchId = missing[nextIdx++]!;
        try {
          const resp = await fetch(`${OPENDOTA_MATCH_URL}/${encodeURIComponent(matchId)}`, {
            signal,
          });
          if (resp.status === 429) {
            rateLimited = true;
            return;
          }
          if (resp.status === 404) {
            setMatchFallbackCache(matchId, null);
            continue;
          }
          if (!resp.ok) {
            continue;
          }
          const data = (await resp.json()) as { players?: unknown };
          const players = Array.isArray(data.players)
            ? (data.players as RawMatchFallbackPlayer[])
            : null;
          setMatchFallbackCache(matchId, players && players.length > 0 ? players : null);
        } catch {
          // Leave transient failures uncached so later polls can retry.
        }
      }
    };
    const workerCount = Math.min(MATCH_FALLBACK_CONCURRENCY, missing.length);
    await Promise.all(Array.from({ length: workerCount }, () => worker()));
  }

  const resolved: Record<string, RawMatchFallbackPlayer[] | null> = {};
  for (const id of uniqueIds) {
    resolved[id] = matchFallbackCache.get(id)?.players ?? null;
  }
  return resolved;
}

async function fetchTeamLogos(
  teamIds: readonly number[],
  signal?: AbortSignal,
): Promise<Record<number, string | null>> {
  const uniqueIds = Array.from(new Set(teamIds.filter((id) => id > 0)));
  const missing = uniqueIds.filter((id) => !teamLogoCache.has(id));

  if (missing.length > 0) {
    let nextIdx = 0;
    let rateLimited = false;
    const worker = async () => {
      while (nextIdx < missing.length && !rateLimited) {
        if (signal?.aborted) return;
        const teamId = missing[nextIdx++]!;
        try {
          const resp = await fetch(`${OPENDOTA_TEAM_URL}/${teamId}`, { signal });
          if (resp.status === 429) {
            rateLimited = true;
            return;
          }
          if (resp.status === 404) {
            setTeamLogoCache(teamId, null);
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
          setTeamLogoCache(teamId, url);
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

  const [liveResp, proMeta] = await Promise.all([
    fetch(OPENDOTA_LIVE_URL, { signal: options?.signal }),
    fetchProMatchMeta(options?.signal),
  ]);

  if (!liveResp.ok) {
    throw new Error(`HTTP ${liveResp.status}`);
  }
  const rawLive: unknown = await liveResp.json();
  let matches = parseLiveTournamentMatches(rawLive, proMeta.leagueNames, validHeroIds).map((m) => {
    if (!m.isDraftComplete) {
      const remembered = knownLivePlayersCache.get(m.matchId);
      if (remembered) {
        return backfillLiveMatchPlayers(m, remembered, validHeroIds);
      }
    }
    return m;
  });

  const incompleteMatchIds = matches
    .filter(
      (m) =>
        !m.isDraftComplete &&
        m.rawPickedCount < 10 &&
        (isLiveMatchInProgress(m) || proMeta.finishedMatchIds.has(m.matchId)),
    )
    .map((m) => m.matchId);

  const teamIds: number[] = [];
  for (const m of matches) {
    if (m.radiantTeamId > 0) teamIds.push(m.radiantTeamId);
    if (m.direTeamId > 0) teamIds.push(m.direTeamId);
  }

  const [logos, fallbackPlayersByMatch] = await Promise.all([
    teamIds.length > 0 ? fetchTeamLogos(teamIds, options?.signal) : Promise.resolve({} as Record<number, string | null>),
    incompleteMatchIds.length > 0
      ? fetchMatchFallbackPlayers(incompleteMatchIds, options?.signal)
      : Promise.resolve({} as Record<string, RawMatchFallbackPlayer[] | null>),
  ]);

  matches = matches.map((m) => {
    const fallbackPlayers = fallbackPlayersByMatch[m.matchId];
    const hydrated = fallbackPlayers ? backfillLiveMatchPlayers(m, fallbackPlayers, validHeroIds) : m;
    rememberMatchPlayers(hydrated);
    return {
      ...hydrated,
      radiantLogoUrl: hydrated.radiantTeamId > 0 ? (logos[hydrated.radiantTeamId] ?? null) : null,
      direLogoUrl: hydrated.direTeamId > 0 ? (logos[hydrated.direTeamId] ?? null) : null,
    };
  });

  return sortLiveMatches(matches);
}
