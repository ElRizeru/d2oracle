import { ROLE_NAMES } from "./draftPresets";
import { formatTimingShort } from "./itemDisplay";
import type { CombatShareStat, HeroPrediction, PredictedItem } from "../types/oracle";

export const STANDARD_ULT_LEVEL_CHECKPOINTS: ReadonlySet<number> = new Set([6, 12, 18]);
const MEEPO_ULT_LEVEL_CHECKPOINTS: ReadonlySet<number> = new Set([2, 10, 17]);
const EMPTY_ULT_LEVEL_CHECKPOINTS: ReadonlySet<number> = new Set();

export const LEVELS_1_TO_18: readonly number[] = Array.from({ length: 18 }, (_, i) => i + 1);

export interface PositionedTimelineItem {
  item: PredictedItem;
  leftPct: number;
  tierRow: 0 | 1;
}

export interface TeamCombatSummary {
  gpmTotal: number;
  gpmAvg: number;
  xpmTotal: number;
  xpmAvg: number;
  csTotal: number;
  csPerMin: string;
  kills: number;
  deaths: number;
  assists: number;
  heroDmg: number;
  towerDmg: number;
  taken: number;
  heal: number;
  showHeal: boolean;
}

export function getUltCheckpointsForHero(heroId: number): ReadonlySet<number> {
  if (heroId === 74) return EMPTY_ULT_LEVEL_CHECKPOINTS;
  if (heroId === 82) return MEEPO_ULT_LEVEL_CHECKPOINTS;
  return STANDARD_ULT_LEVEL_CHECKPOINTS;
}

export function formatHeroBuildText(hp: HeroPrediction): string {
  const sideLabel = hp.side === "radiant" ? "Radiant" : "Dire";
  const roleLabel = ROLE_NAMES[hp.position].full;
  const header = `${hp.hero.display_name} (${sideLabel} · ${roleLabel})`;

  const itemsText =
    hp.items.length > 0
      ? hp.items
          .map((it) => `${it.displayName} (${formatTimingShort(it.expectedMinute)})`)
          .join(" → ")
      : "None";

  const skillsText = hp.skills
    .map((st) => (st.kind === "attribute" ? "+2" : st.shortTag))
    .join(" ");

  const talentsText = [...hp.talents]
    .sort((a, b) => a.tier - b.tier)
    .map((t) => `Lv${t.tier}: ${t.displayName}`)
    .join(" | ");

  return [
    header,
    `Items: ${itemsText}`,
    `Skills (1–18): ${skillsText}`,
    `Talents: ${talentsText}`,
  ].join("\n");
}

export function isQuietHeal(stat: CombatShareStat, showShare: boolean): boolean {
  if (!showShare) {
    return true;
  }
  return Math.round(stat.dpm) < 5;
}

export function formatTotalGold(costSum: number): string {
  if (costSum >= 1000) {
    return `${(costSum / 1000).toFixed(1).replace(/\.0$/, "")}k g`;
  }
  return `${costSum.toLocaleString()} g`;
}

export function summarizeTeamCombat(heroes: readonly HeroPrediction[]): TeamCombatSummary {
  const gpmSum = heroes.reduce((s, h) => s + h.economy.gpm.mid, 0);
  const xpmSum = heroes.reduce((s, h) => s + h.economy.xpm.mid, 0);
  const csSum = heroes.reduce((s, h) => s + h.economy.csTotal.mid, 0);
  const csPerMinSum = heroes.reduce((s, h) => s + h.economy.csPerMin.mid, 0);
  const kSum = heroes.reduce((s, h) => s + h.economy.kills.mid, 0);
  const dSum = heroes.reduce((s, h) => s + h.economy.deaths.mid, 0);
  const aSum = heroes.reduce((s, h) => s + h.economy.assists.mid, 0);
  const heroDmgSum = heroes.reduce((s, h) => s + h.combat.heroDamage.dpm, 0);
  const towerDmgSum = heroes.reduce((s, h) => s + h.combat.towerDamage.dpm, 0);
  const takenSum = heroes.reduce((s, h) => s + h.combat.damageTaken.dpm, 0);
  const healSum = heroes.reduce((s, h) => s + h.combat.healing.dpm, 0);
  const showHeal = heroes.some((h) => h.combat.showHealingShare) && Math.round(healSum) >= 10;

  return {
    gpmTotal: Math.round(gpmSum),
    gpmAvg: Math.round(gpmSum / Math.max(1, heroes.length)),
    xpmTotal: Math.round(xpmSum),
    xpmAvg: Math.round(xpmSum / Math.max(1, heroes.length)),
    csTotal: Math.round(csSum),
    csPerMin: csPerMinSum.toFixed(1),
    kills: Math.round(kSum),
    deaths: Math.round(dSum),
    assists: Math.round(aSum),
    heroDmg: Math.round(heroDmgSum),
    towerDmg: Math.round(towerDmgSum),
    taken: Math.round(takenSum),
    heal: Math.round(healSum),
    showHeal,
  };
}

export function layoutTimelineItems(
  items: readonly PredictedItem[],
  axisMaxMin: number,
): PositionedTimelineItem[] {
  const safeMax = Math.max(25, axisMaxMin);
  let lastRow0Pct = -100;
  let lastRow1Pct = -100;

  return items.map((item) => {
    const rawPct = (Math.max(0, item.expectedMinute) / safeMax) * 100;
    const clampedPct = Math.min(96, Math.max(3, rawPct));
    let tierRow: 0 | 1 = 0;
    let adjustedPct = clampedPct;

    if (clampedPct - lastRow0Pct < 7.0) {
      if (clampedPct - lastRow1Pct >= 7.0) {
        tierRow = 1;
      } else {
        if (lastRow0Pct <= lastRow1Pct) {
          tierRow = 0;
          adjustedPct = Math.min(96, lastRow0Pct + 7.0);
        } else {
          tierRow = 1;
          adjustedPct = Math.min(96, lastRow1Pct + 7.0);
        }
      }
    }

    if (tierRow === 0) {
      lastRow0Pct = adjustedPct;
    } else {
      lastRow1Pct = adjustedPct;
    }

    return {
      item,
      leftPct: adjustedPct,
      tierRow,
    };
  });
}
