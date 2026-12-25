import { afterEach, describe, expect, it, vi } from "vitest";

import {
  assignLiveTeamRoles,
  backfillLiveMatchPlayers,
  buildLeagueNameMap,
  fetchLiveTournamentMatches,
  formatGameClock,
  formatGoldLead,
  getLivePlayerNameForSlot,
  isLiveMatchInProgress,
  liveMatchToDraftSlots,
  parseLiveTournamentMatches,
} from "../src/data/liveMatches";
import type { HeroMeta } from "../src/types/oracle";

describe("liveMatches", () => {
  it("builds league name map from proMatches payload safely", () => {
    const map = buildLeagueNameMap([
      { leagueid: 20635, league_name: "DreamLeague Season 30" },
      { leagueid: 20635, league_name: "Duplicate Name" },
      { leagueid: 0, league_name: "Invalid" },
      { leagueid: 99999, league_name: "   " },
    ]);
    expect(map).toEqual({ 20635: "DreamLeague Season 30" });
  });

  it("auto-assigns scrambled pro lobby slots to Pos 1-5", () => {
    const ogAssigned = assignLiveTeamRoles([
      { accountId: 94054712, heroId: 35, team: 0, teamSlot: 1, fantasyRole: 4, name: "Topson" },
      { accountId: 100594231, heroId: 50, team: 0, teamSlot: 2, fantasyRole: 2, name: "skem" },
      { accountId: 402583877, heroId: 57, team: 0, teamSlot: 3, fantasyRole: 1, name: "SSS" },
      { accountId: 355168766, heroId: 49, team: 0, teamSlot: 4, fantasyRole: 1, name: "Natsumi" },
      { accountId: 181267255, heroId: 121, team: 0, teamSlot: 5, fantasyRole: 2, name: "OneJey" },
    ]);
    expect(ogAssigned.map((p) => p?.name)).toEqual([
      "Natsumi",
      "Topson",
      "SSS",
      "OneJey",
      "skem",
    ]);
    expect(ogAssigned.map((p) => p?.assignedPosition)).toEqual([1, 2, 3, 4, 5]);

    const spiritAssigned = assignLiveTeamRoles([
      { accountId: 321580662, heroId: 145, team: 1, teamSlot: 1, fantasyRole: 1, name: "Yatoro" },
      { accountId: 847565596, heroId: 105, team: 1, teamSlot: 2, fantasyRole: 0, name: "rue" },
      { accountId: 106305042, heroId: 17, team: 1, teamSlot: 3, fantasyRole: 4, name: "Larl" },
      { accountId: 218231587, heroId: 21, team: 1, teamSlot: 4, fantasyRole: 2, name: "not_me" },
      { accountId: 140835095, heroId: 65, team: 1, teamSlot: 5, fantasyRole: 1, name: "Batyuk" },
    ]);
    expect(spiritAssigned.map((p) => p?.name)).toEqual([
      "Yatoro",
      "Larl",
      "Batyuk",
      "not_me",
      "rue",
    ]);
  });

  it("filters pubs and deactivated games, attaches team logos, and maps DraftSlots", () => {
    const validHeroes = new Set([17, 21, 35, 49, 50, 57, 65, 105, 121, 145, 1, 5]);
    const leagueNames = { 20635: "DreamLeague Season 30" };
    const logos = {
      2586976: "https://steamcdn-a.akamaihd.net/apps/dota2/images/team_logos/2586976.png",
      7119388: "https://cdn.steamusercontent.com/ugc/1839179120711951766/logo/",
    };

    const fixedNowSec = 1796658000;
    const rawLive = [
      {
        match_id: "900001",
        league_id: 0,
        lobby_type: 7,
        players: [{ account_id: 1, hero_id: 1, team: 0, team_slot: 1 }],
      },
      {
        match_id: "900004",
        league_id: 20635,
        deactivate_time: fixedNowSec - 120,
        team_name_radiant: "OG",
        team_name_dire: "Team Spirit",
        players: [{ account_id: 1, hero_id: 1, team: 0, team_slot: 1 }],
      },
      {
        match_id: "900002",
        league_id: 20635,
        deactivate_time: fixedNowSec + 180,
        team_name_radiant: "Team A",
        team_name_dire: "Team B",
        spectators: 5000,
        game_time: -35,
        players: [
          { account_id: 10, hero_id: 1, team: 0, team_slot: 1, fantasy_role: 1, name: "CarryA" },
          { account_id: 11, hero_id: 0, team: 0, team_slot: 2, fantasy_role: 4, name: "MidA" },
          { account_id: 12, hero_id: 5, team: 1, team_slot: 5, fantasy_role: 2, name: "SupB" },
        ],
      },
      {
        match_id: "900003",
        league_id: 20635,
        deactivate_time: 0,
        team_id_radiant: 2586976,
        team_id_dire: 7119388,
        team_name_radiant: "OG",
        team_name_dire: "Team Spirit",
        radiant_score: 17,
        dire_score: 31,
        radiant_lead: -32343,
        game_time: 2496,
        spectators: 1121,
        players: [
          { account_id: 94054712, hero_id: 35, team: 0, team_slot: 1, fantasy_role: 4, name: "Topson" },
          { account_id: 100594231, hero_id: 50, team: 0, team_slot: 2, fantasy_role: 2, name: "skem" },
          { account_id: 402583877, hero_id: 57, team: 0, team_slot: 3, fantasy_role: 1, name: "SSS" },
          { account_id: 355168766, hero_id: 49, team: 0, team_slot: 4, fantasy_role: 1, name: "Natsumi" },
          { account_id: 181267255, hero_id: 121, team: 0, team_slot: 5, fantasy_role: 2, name: "OneJey" },
          { account_id: 321580662, hero_id: 145, team: 1, team_slot: 1, fantasy_role: 1, name: "Yatoro" },
          { account_id: 847565596, hero_id: 105, team: 1, team_slot: 2, fantasy_role: 0, name: "rue" },
          { account_id: 106305042, hero_id: 17, team: 1, team_slot: 3, fantasy_role: 4, name: "Larl" },
          { account_id: 218231587, hero_id: 21, team: 1, team_slot: 4, fantasy_role: 2, name: "not_me" },
          { account_id: 140835095, hero_id: 65, team: 1, team_slot: 5, fantasy_role: 1, name: "Batyuk" },
        ],
      },
    ];

    const matches = parseLiveTournamentMatches(rawLive, leagueNames, validHeroes, logos, fixedNowSec);
    expect(matches).toHaveLength(2);
    expect(matches[0]!.matchId).toBe("900003");
    expect(matches[0]!.leagueName).toBe("DreamLeague Season 30");
    expect(matches[0]!.radiantLogoUrl).toBe(logos[2586976]);
    expect(matches[0]!.direLogoUrl).toBe(logos[7119388]);
    expect(matches[0]!.isDraftComplete).toBe(true);

    const slots = liveMatchToDraftSlots(matches[0]!);
    expect(slots.map((s) => s.heroId)).toEqual([49, 35, 57, 121, 50, 145, 17, 65, 21, 105]);
    expect(getLivePlayerNameForSlot(matches[0]!, slots[0]!)).toBe("Natsumi");
    expect(getLivePlayerNameForSlot(matches[0]!, slots[1]!)).toBe("Topson");
    expect(getLivePlayerNameForSlot(matches[0]!, slots[5]!)).toBe("Yatoro");
    expect(getLivePlayerNameForSlot(matches[0]!, slots[6]!)).toBe("Larl");

    const partialSlots = liveMatchToDraftSlots(matches[1]!);
    expect(partialSlots[0]!.heroId).toBe(1);
    expect(partialSlots[9]!.heroId).toBe(5);
  });

  it("formats game clocks and gold leads safely without NaN or -0", () => {
    expect(formatGameClock(2496)).toBe("41:36");
    expect(formatGameClock(-35)).toBe("-0:35");
    expect(formatGameClock(Number.NaN)).toBe("0:00");

    expect(formatGoldLead(29444)).toEqual({ label: "Radiant +29.4k", side: "radiant" });
    expect(formatGoldLead(-32343)).toEqual({ label: "Dire +32.3k", side: "dire" });
    expect(formatGoldLead(200)).toEqual({ label: "Even gold", side: "even" });
    expect(formatGoldLead(Number.NaN)).toEqual({ label: "Even gold", side: "even" });
  });

  it("distinguishes drafting matches from in-progress matches", () => {
    expect(isLiveMatchInProgress({ gameTimeSec: -35, radiantScore: 0, direScore: 0 })).toBe(false);
    expect(isLiveMatchInProgress({ gameTimeSec: 0, radiantScore: 0, direScore: 0 })).toBe(false);
    expect(isLiveMatchInProgress({ gameTimeSec: 120, radiantScore: 0, direScore: 0 })).toBe(true);
    expect(isLiveMatchInProgress({ gameTimeSec: 0, radiantScore: 1, direScore: 0 })).toBe(true);
  });

  it("backfills a dropped player from OpenDota match details and preserves live metadata", () => {
    const validHeroes = new Set([1, 7, 21, 23, 31, 62, 78, 80, 108, 123]);
    const fixedNowSec = 1797974831;

    const [incomplete] = parseLiveTournamentMatches(
      [
        {
          match_id: "9162383682",
          league_id: 19944,
          deactivate_time: fixedNowSec + 228,
          team_name_radiant: "Zero Tenacity",
          team_name_dire: "V",
          radiant_score: 23,
          dire_score: 27,
          radiant_lead: -24922,
          game_time: 2092,
          spectators: 78,
          players: [
            { account_id: 847851833, hero_id: 21, team_slot: 5, team: 0, name: "raregods", fantasy_role: 2 },
            { account_id: 185059559, hero_id: 31, team_slot: 3, team: 0, name: "Till The End", fantasy_role: 0 },
            { account_id: 1657135701, hero_id: 1, team_slot: 1, team: 0, name: "nesfeer", fantasy_role: 0 },
            { account_id: 170809075, hero_id: 23, team_slot: 2, team: 0 },
            { account_id: 116881520, hero_id: 78, team_slot: 3, team: 1, name: "Yayo", fantasy_role: 1 },
            { account_id: 148180390, hero_id: 123, team_slot: 1, team: 1 },
            { account_id: 193884241, hero_id: 62, team_slot: 2, team: 1, name: "ponlo", fantasy_role: 2 },
            { account_id: 171097887, hero_id: 80, team_slot: 4, team: 1, name: "Nande", fantasy_role: 1 },
            { account_id: 106755427, hero_id: 7, team_slot: 5, team: 1, name: "Mo13ei", fantasy_role: 1 },
          ],
        },
      ],
      { 19944: "EPL Masters 2026" },
      validHeroes,
      {},
      fixedNowSec,
    );

    expect(incomplete).toBeDefined();
    expect(incomplete!.pickedCount).toBe(9);
    expect(incomplete!.isDraftComplete).toBe(false);

    const hydrated = backfillLiveMatchPlayers(
      incomplete!,
      [
        { player_slot: 0, team_number: 0, team_slot: 0, account_id: 1657135701, hero_id: 1, name: "nesfeer" },
        { player_slot: 1, team_number: 0, team_slot: 1, account_id: 170809075, hero_id: 23, name: null },
        { player_slot: 2, team_number: 0, team_slot: 2, account_id: 185059559, hero_id: 31, name: "Till The End" },
        { player_slot: 3, team_number: 0, team_slot: 3, account_id: 117514269, hero_id: 108, name: "laise" },
        { player_slot: 4, team_number: 0, team_slot: 4, account_id: 847851833, hero_id: 21, name: "raregods" },
        { player_slot: 128, team_number: 1, team_slot: 0, account_id: 148180390, hero_id: 123, name: null },
        { player_slot: 129, team_number: 1, team_slot: 1, account_id: 193884241, hero_id: 62, name: "ponlo" },
        { player_slot: 130, team_number: 1, team_slot: 2, account_id: 116881520, hero_id: 78, name: "Yayo" },
        { player_slot: 131, team_number: 1, team_slot: 3, account_id: 171097887, hero_id: 80, name: "Nande" },
        { player_slot: 132, team_number: 1, team_slot: 4, account_id: 106755427, hero_id: 7, name: "Mo13ei" },
      ],
      validHeroes,
    );

    expect(hydrated.pickedCount).toBe(10);
    expect(hydrated.isDraftComplete).toBe(true);
    expect(hydrated.radiantPlayers.map((p) => p?.heroId)).toEqual([1, 23, 108, 21, 31]);
    expect(hydrated.radiantPlayers[2]?.name).toBe("laise");
    expect(hydrated.radiantPlayers[3]?.fantasyRole).toBe(2);

    const slots = liveMatchToDraftSlots(hydrated);
    expect(slots.every((s) => s.heroId !== null)).toBe(true);
    expect(getLivePlayerNameForSlot(hydrated, slots[2]!)).toBe("laise");
  });

  it("fills missing heroId on an existing player without duplicating slots", () => {
    const validHeroes = new Set([1, 7, 21, 23, 31, 62, 78, 80, 108, 123]);
    const [match] = parseLiveTournamentMatches(
      [
        {
          match_id: "9162399901",
          league_id: 19944,
          deactivate_time: 0,
          team_name_radiant: "Rad",
          team_name_dire: "Dire",
          game_time: 600,
          players: [
            { account_id: 101, hero_id: 1, team_slot: 1, team: 0, name: "p1" },
            { account_id: 102, hero_id: 23, team_slot: 2, team: 0, name: "p2" },
            { account_id: 103, hero_id: 0, team_slot: 3, team: 0, name: "" },
            { account_id: 104, hero_id: 21, team_slot: 4, team: 0, name: "p4" },
            { account_id: 105, hero_id: 31, team_slot: 5, team: 0, name: "p5" },
            { account_id: 201, hero_id: 80, team_slot: 1, team: 1 },
            { account_id: 202, hero_id: 7, team_slot: 2, team: 1 },
            { account_id: 203, hero_id: 78, team_slot: 3, team: 1 },
            { account_id: 204, hero_id: 62, team_slot: 4, team: 1 },
            { account_id: 205, hero_id: 123, team_slot: 5, team: 1 },
          ],
        },
      ],
      {},
      validHeroes,
    );

    expect(match!.pickedCount).toBe(9);
    const hydrated = backfillLiveMatchPlayers(
      match!,
      [{ player_slot: 2, account_id: 103, hero_id: 108, name: "laise" }],
      validHeroes,
    );
    expect(hydrated.pickedCount).toBe(10);
    expect(hydrated.isDraftComplete).toBe(true);
    expect(hydrated.radiantPlayers.find((p) => p?.heroId === 108)?.name).toBe("laise");
  });

  describe("fetchLiveTournamentMatches fallback", () => {
    afterEach(() => {
      vi.unstubAllGlobals();
    });

    it("hydrates incomplete in-progress matches via /api/matches/{id} and skips drafting games", async () => {
      const heroIds = [1, 7, 21, 23, 31, 62, 78, 80, 108, 123];
      const heroesById: Record<string, HeroMeta> = Object.fromEntries(
        heroIds.map((id) => [
          String(id),
          {
            id,
            idx: id,
            short_name: `hero_${id}`,
            display_name: `Hero ${id}`,
            primary_attr: "str",
            attack_type: "Melee",
            roles: [],
            img: null,
            icon: null,
            skill_ability_ids: [],
            talent_tiers: { "10": [], "15": [], "20": [], "25": [] },
          },
        ]),
      );

      const requestedUrls: string[] = [];
      const mockFetch = vi.fn(async (input: string | URL | Request) => {
        const url = String(input);
        requestedUrls.push(url);
        if (url.endsWith("/api/live")) {
          return new Response(
            JSON.stringify([
              {
                match_id: "99100001",
                league_id: 19944,
                deactivate_time: 0,
                team_name_radiant: "Zero Tenacity",
                team_name_dire: "V",
                radiant_score: 23,
                dire_score: 27,
                game_time: 2092,
                players: [
                  { account_id: 1, hero_id: 1, team_slot: 1, team: 0, name: "nesfeer" },
                  { account_id: 2, hero_id: 23, team_slot: 2, team: 0 },
                  { account_id: 3, hero_id: 31, team_slot: 3, team: 0, name: "Till The End" },
                  { account_id: 5, hero_id: 21, team_slot: 5, team: 0, name: "raregods" },
                  { account_id: 6, hero_id: 123, team_slot: 1, team: 1 },
                  { account_id: 7, hero_id: 62, team_slot: 2, team: 1 },
                  { account_id: 8, hero_id: 78, team_slot: 3, team: 1 },
                  { account_id: 9, hero_id: 80, team_slot: 4, team: 1 },
                  { account_id: 10, hero_id: 7, team_slot: 5, team: 1 },
                ],
              },
              {
                match_id: "99100002",
                league_id: 19944,
                deactivate_time: 0,
                team_name_radiant: "Draft A",
                team_name_dire: "Draft B",
                radiant_score: 0,
                dire_score: 0,
                game_time: -40,
                players: [
                  { account_id: 11, hero_id: 1, team_slot: 1, team: 0 },
                  { account_id: 12, hero_id: 7, team_slot: 1, team: 1 },
                ],
              },
            ]),
            { status: 200 },
          );
        }
        if (url.endsWith("/api/proMatches")) {
          return new Response(
            JSON.stringify([{ match_id: 99100001, leagueid: 19944, league_name: "EPL Masters 2026" }]),
            { status: 200 },
          );
        }
        if (url.endsWith("/api/matches/99100001")) {
          return new Response(
            JSON.stringify({
              match_id: 99100001,
              players: [
                { player_slot: 0, account_id: 1, hero_id: 1, name: "nesfeer" },
                { player_slot: 1, account_id: 2, hero_id: 23, name: null },
                { player_slot: 2, account_id: 3, hero_id: 31, name: "Till The End" },
                { player_slot: 3, account_id: 4, hero_id: 108, name: "laise" },
                { player_slot: 4, account_id: 5, hero_id: 21, name: "raregods" },
                { player_slot: 128, account_id: 6, hero_id: 123 },
                { player_slot: 129, account_id: 7, hero_id: 62 },
                { player_slot: 130, account_id: 8, hero_id: 78 },
                { player_slot: 131, account_id: 9, hero_id: 80 },
                { player_slot: 132, account_id: 10, hero_id: 7 },
              ],
            }),
            { status: 200 },
          );
        }
        return new Response("not found", { status: 404 });
      });
      vi.stubGlobal("fetch", mockFetch);

      const matches = await fetchLiveTournamentMatches(heroesById);
      expect(matches).toHaveLength(2);
      expect(matches[0]!.matchId).toBe("99100001");
      expect(matches[0]!.pickedCount).toBe(10);
      expect(matches[0]!.isDraftComplete).toBe(true);
      expect(matches[0]!.radiantPlayers.some((p) => p?.heroId === 108 && p.name === "laise")).toBe(
        true,
      );
      expect(requestedUrls.some((u) => u.endsWith("/api/matches/99100001"))).toBe(true);
      expect(requestedUrls.some((u) => u.endsWith("/api/matches/99100002"))).toBe(false);
    });

    it("keeps all 5 picked heroes when a coach/observer occupies a team slot", () => {
      const validHeroes = new Set([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
      const [match] = parseLiveTournamentMatches(
        [
          {
            match_id: "99200001",
            league_id: 20635,
            deactivate_time: 0,
            team_name_radiant: "Team X",
            team_name_dire: "Team Y",
            game_time: 500,
            players: [
              { account_id: 100, hero_id: 0, team_slot: 1, team: 0, name: "Coach" },
              { account_id: 1, hero_id: 1, team_slot: 2, team: 0, name: "P1" },
              { account_id: 2, hero_id: 2, team_slot: 3, team: 0, name: "P2" },
              { account_id: 3, hero_id: 3, team_slot: 4, team: 0, name: "P3" },
              { account_id: 4, hero_id: 4, team_slot: 5, team: 0, name: "P4" },
              { account_id: 5, hero_id: 5, team_slot: 0, team: 0, name: "P5" },
              { account_id: 6, hero_id: 6, team_slot: 1, team: 1 },
              { account_id: 7, hero_id: 7, team_slot: 2, team: 1 },
              { account_id: 8, hero_id: 8, team_slot: 3, team: 1 },
              { account_id: 9, hero_id: 9, team_slot: 4, team: 1 },
              { account_id: 10, hero_id: 10, team_slot: 5, team: 1 },
            ],
          },
        ],
        {},
        validHeroes,
      );

      expect(match!.pickedCount).toBe(10);
      expect(match!.isDraftComplete).toBe(true);
      expect(match!.radiantPlayers.map((p) => p?.heroId).sort((a, b) => a! - b!)).toEqual([
        1, 2, 3, 4, 5,
      ]);
    });

    it("skips /api/matches fallback when Day-0 hero makes pickedCount 9 but rawPickedCount is 10, and stops logo pool on 429", async () => {
      const heroIds = [1, 2, 3, 4, 5, 6, 7, 8, 9];
      const heroesById: Record<string, HeroMeta> = Object.fromEntries(
        heroIds.map((id) => [
          String(id),
          {
            id,
            idx: id,
            short_name: `hero_${id}`,
            display_name: `Hero ${id}`,
            primary_attr: "str",
            attack_type: "Melee",
            roles: [],
            img: null,
            icon: null,
            skill_ability_ids: [],
            talent_tiers: { "10": [], "15": [], "20": [], "25": [] },
          },
        ]),
      );

      const requestedUrls: string[] = [];
      const mockFetch = vi.fn(async (input: string | URL | Request) => {
        const url = String(input);
        requestedUrls.push(url);
        if (url.endsWith("/api/live")) {
          return new Response(
            JSON.stringify([
              {
                match_id: "99300001",
                league_id: 19944,
                deactivate_time: 0,
                team_id_radiant: 9101,
                team_id_dire: 9102,
                team_name_radiant: "A",
                team_name_dire: "B",
                game_time: 600,
                players: [
                  { account_id: 1, hero_id: 1, team_slot: 1, team: 0 },
                  { account_id: 2, hero_id: 2, team_slot: 2, team: 0 },
                  { account_id: 3, hero_id: 3, team_slot: 3, team: 0 },
                  { account_id: 4, hero_id: 4, team_slot: 4, team: 0 },
                  { account_id: 5, hero_id: 999, team_slot: 5, team: 0 }, // Day-0 unknown hero
                  { account_id: 6, hero_id: 5, team_slot: 1, team: 1 },
                  { account_id: 7, hero_id: 6, team_slot: 2, team: 1 },
                  { account_id: 8, hero_id: 7, team_slot: 3, team: 1 },
                  { account_id: 9, hero_id: 8, team_slot: 4, team: 1 },
                  { account_id: 10, hero_id: 9, team_slot: 5, team: 1 },
                ],
              },
              {
                match_id: "99300002",
                league_id: 19944,
                deactivate_time: 0,
                team_id_radiant: 9103,
                team_id_dire: 9104,
                team_name_radiant: "C",
                team_name_dire: "D",
                game_time: 600,
                players: [
                  { account_id: 11, hero_id: 1, team_slot: 1, team: 0 },
                  { account_id: 12, hero_id: 2, team_slot: 2, team: 0 },
                  { account_id: 13, hero_id: 3, team_slot: 3, team: 0 },
                  { account_id: 14, hero_id: 4, team_slot: 4, team: 0 },
                  { account_id: 15, hero_id: 5, team_slot: 5, team: 0 },
                  { account_id: 16, hero_id: 6, team_slot: 1, team: 1 },
                  { account_id: 17, hero_id: 7, team_slot: 2, team: 1 },
                  { account_id: 18, hero_id: 8, team_slot: 3, team: 1 },
                  { account_id: 19, hero_id: 9, team_slot: 4, team: 1 },
                  { account_id: 20, hero_id: 999, team_slot: 5, team: 1 },
                ],
              },
            ]),
            { status: 200 },
          );
        }
        if (url.endsWith("/api/proMatches")) {
          return new Response(JSON.stringify({ error: "rate limited" }), { status: 200 });
        }
        if (url.includes("/api/teams/")) {
          return new Response("too many requests", { status: 429 });
        }
        return new Response("not found", { status: 404 });
      });
      vi.stubGlobal("fetch", mockFetch);

      const matches = await fetchLiveTournamentMatches(heroesById);
      expect(matches).toHaveLength(2);
      expect(requestedUrls.some((u) => u.includes("/api/matches/"))).toBe(false);
    });
  });
});
