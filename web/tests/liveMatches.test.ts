import { describe, expect, it } from "vitest";

import {
  assignLiveTeamRoles,
  buildLeagueNameMap,
  formatGameClock,
  formatGoldLead,
  getLivePlayerNameForSlot,
  liveMatchToDraftSlots,
  parseLiveTournamentMatches,
} from "../src/data/liveMatches";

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
});
