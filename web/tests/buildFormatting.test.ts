import { describe, expect, it } from "vitest";

import {
  formatHeroBuildText,
  formatTotalGold,
  getUltCheckpointsForHero,
  isQuietHeal,
  layoutTimelineItems,
  summarizeTeamCombat,
} from "../src/data/buildFormatting";
import type { HeroPrediction, PredictedItem } from "../src/types/oracle";

function makeItem(itemId: number, displayName: string, expectedMinute: number): PredictedItem {
  return {
    itemId,
    itemToken: itemId,
    shortName: `item_${itemId}`,
    displayName,
    cost: 2000,
    img: null,
    expectedMinute,
  };
}

function makeHeroPrediction(overrides: Partial<HeroPrediction> = {}): HeroPrediction {
  return {
    slotIdx: 0,
    side: "radiant",
    position: 1,
    hero: {
      id: 1,
      idx: 1,
      short_name: "antimage",
      display_name: "Anti-Mage",
      primary_attr: "agi",
      attack_type: "Melee",
      roles: [],
      img: null,
      icon: null,
      skill_ability_ids: [],
      talent_tiers: { "10": [], "15": [], "20": [], "25": [] },
    },
    economy: {
      gpm: { low: 550, mid: 620, high: 700 },
      xpm: { low: 600, mid: 680, high: 760 },
      csPerMin: { low: 8.5, mid: 10.2, high: 11.4 },
      csTotal: { low: 300, mid: 360, high: 410 },
      kills: { low: 5, mid: 8, high: 11 },
      deaths: { low: 2, mid: 3, high: 5 },
      assists: { low: 6, mid: 9, high: 13 },
    },
    combat: {
      heroDamage: { dpm: 400, teamShare: 0.25 },
      towerDamage: { dpm: 120, teamShare: 0.4 },
      damageTaken: { dpm: 500, teamShare: 0.2 },
      healing: { dpm: 0, teamShare: 0 },
      showHealingShare: false,
    },
    skills: [
      {
        level: 1,
        kind: "ability",
        slotClass: 0,
        abilityId: 5003,
        label: "Mana Break",
        shortTag: "Q",
        img: null,
      },
      {
        level: 2,
        kind: "attribute",
        slotClass: 5,
        abilityId: 0,
        label: "+2 All Attributes",
        shortTag: "+2",
        img: null,
      },
    ],
    talents: [
      {
        tier: 15,
        chosenSide: 1,
        abilityId: 102,
        displayName: "+15% Magic Resistance",
        options: [],
      },
      {
        tier: 10,
        chosenSide: 0,
        abilityId: 101,
        displayName: "+10 Agility",
        options: [],
      },
    ],
    items: [makeItem(145, "Battle Fury", 14.2), makeItem(147, "Manta Style", 21.8)],
    ...overrides,
  };
}

describe("buildFormatting", () => {
  it("returns hero-specific ultimate checkpoints", () => {
    expect(Array.from(getUltCheckpointsForHero(74))).toEqual([]);
    expect(Array.from(getUltCheckpointsForHero(82))).toEqual([2, 10, 17]);
    expect(Array.from(getUltCheckpointsForHero(1))).toEqual([6, 12, 18]);
  });

  it("formats hero build text with sorted talents and None fallback", () => {
    const withItems = formatHeroBuildText(makeHeroPrediction());
    expect(withItems).toContain("Anti-Mage (Radiant · Safe carry)");
    expect(withItems).toContain("Items: Battle Fury (14m) → Manta Style (22m)");
    expect(withItems).toContain("Skills (1–18): Q +2");
    expect(withItems).toContain("Talents: Lv10: +10 Agility | Lv15: +15% Magic Resistance");

    const withoutItems = formatHeroBuildText(makeHeroPrediction({ items: [] }));
    expect(withoutItems).toContain("Items: None");
  });

  it("formats gold totals cleanly without trailing .0", () => {
    expect(formatTotalGold(0)).toBe("0 g");
    expect(formatTotalGold(950)).toBe("950 g");
    expect(formatTotalGold(1000)).toBe("1k g");
    expect(formatTotalGold(14500)).toBe("14.5k g");
  });

  it("identifies quiet healing stats", () => {
    expect(isQuietHeal({ dpm: 20, teamShare: 0.5 }, false)).toBe(true);
    expect(isQuietHeal({ dpm: 4.4, teamShare: 0.2 }, true)).toBe(true);
    expect(isQuietHeal({ dpm: 5, teamShare: 0.2 }, true)).toBe(false);
  });

  it("summarizes team economy and combat without NaN on empty input", () => {
    const empty = summarizeTeamCombat([]);
    expect(empty.gpmAvg).toBe(0);
    expect(empty.showHeal).toBe(false);

    const h1 = makeHeroPrediction();
    const h2 = makeHeroPrediction({
      slotIdx: 1,
      position: 5,
      combat: {
        heroDamage: { dpm: 200, teamShare: 0.15 },
        towerDamage: { dpm: 30, teamShare: 0.1 },
        damageTaken: { dpm: 300, teamShare: 0.15 },
        healing: { dpm: 45, teamShare: 0.9 },
        showHealingShare: true,
      },
    });
    const sum = summarizeTeamCombat([h1, h2]);
    expect(sum.gpmTotal).toBe(1240);
    expect(sum.gpmAvg).toBe(620);
    expect(sum.heroDmg).toBe(600);
    expect(sum.heal).toBe(45);
    expect(sum.showHeal).toBe(true);
  });

  it("staggers overlapping timeline items across two rows within bounds", () => {
    const laidOut = layoutTimelineItems(
      [
        makeItem(1, "Boots", 0),
        makeItem(2, "Wand", 1),
        makeItem(3, "Blink", 2),
        makeItem(4, "Aghanim", 60),
      ],
      40,
    );
    expect(laidOut).toHaveLength(4);
    expect(laidOut[0]).toMatchObject({ leftPct: 3, tierRow: 0 });
    expect(laidOut[1]).toMatchObject({ leftPct: 3, tierRow: 1 });
    expect(laidOut[2]).toMatchObject({ leftPct: 10, tierRow: 0 });
    expect(laidOut[3]).toMatchObject({ leftPct: 96, tierRow: 0 });
  });
});
