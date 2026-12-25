import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import * as ort from "onnxruntime-web/wasm";
import { describe, expect, it, vi } from "vitest";

import {
  NON_LEVELABLE_ABILITY_NAMES,
  getAbilityColorKey,
  getAbilityPickedLevels,
  getLevelableSkillEntries,
  getMaxAbilityRanks,
  isLevelableAbility,
} from "../src/data/abilityDisplay";
import {
  formatTimingShort,
  isBootItemShortName,
  splitBootsAndCoreItems,
} from "../src/data/itemDisplay";
import {
  assignHeroToSlot,
  createEmptyDraft,
  createRandomDraft,
  parseDraftFromSearch,
  sanitizeModelUrlParam,
  serializeDraftToSearch,
  swapSides,
  swapSlotHeroes,
} from "../src/data/draftPresets";
import { matchesHeroQuery, normalizeHeroSearchText } from "../src/data/heroSearch";
import {
  BOS_ITEM_ID,
  EOS_ITEM_ID,
  ForecastCancelledError,
  PAD_ITEM_ID,
  computeCombatSharePercentages,
  decodeCombatStats,
  decodeEconomyStatsForDuration,
  decodeItemsGreedy,
  decodeLanes,
  decodeSkillBuild1To18,
  decodeTalentChoices,
  formatLead10m,
  formatRangeText,
  formatWinOddsPair,
  getMaxUltRankForLevel,
  resolveEosStopProbForSlot,
  roundPercentagesTo100,
  sanitizeDisplayText,
  selectNextItemToken,
  summarizeEarlySkillBuild,
} from "../src/ml/decoder";
import {
  clearInferenceCaches,
  predictDraft,
  suggestHeroesForSlot,
  validateBundleMetadata,
  type LoadedOracleBundle,
} from "../src/ml/inference";
import { formatHeroBuildText, getUltCheckpointsForHero } from "../src/data/buildFormatting";
import { buildModelInfoViewData } from "../src/components/ModelInfoModal";
import { configureOrtEnvironment, normalizeModelBaseUrl } from "../src/ml/ortSetup";
import type { AbilityMeta, HeroMeta, ModelConfigJson, VocabJson } from "../src/types/oracle";

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const MODELS_DIR = path.resolve(THIS_DIR, "../public/models");
const ORT_DIR = path.resolve(THIS_DIR, "../public/ort");

function makeStandardHero(overrides: Partial<HeroMeta> = {}): HeroMeta {
  return {
    idx: 0,
    id: 2,
    short_name: "axe",
    display_name: "Axe",
    primary_attr: "str",
    attack_type: "Melee",
    roles: ["Initiator"],
    img: null,
    icon: null,
    skill_ability_ids: [5007, 5008, 5009, 5010],
    talent_tiers: {
      "10": [601, 602],
      "15": [603, 604],
      "20": [605, 606],
      "25": [607, 608],
    },
    ...overrides,
  };
}

function makeAbilitiesMap(): Record<string, AbilityMeta> {
  return {
    "5007": { id: 5007, name: "axe_berserkers_call", display_name: "Berserker's Call", is_talent: false, img: null },
    "5008": { id: 5008, name: "axe_battle_hunger", display_name: "Battle Hunger", is_talent: false, img: null },
    "5009": { id: 5009, name: "axe_counter_helix", display_name: "Counter Helix", is_talent: false, img: null },
    "5010": { id: 5010, name: "axe_culling_blade", display_name: "Culling Blade", is_talent: false, img: null },
    "601": { id: 601, name: "tal_10_l", display_name: "+10 Str", is_talent: true, img: null },
    "602": { id: 602, name: "tal_10_r", display_name: "+25 MS", is_talent: true, img: null },
    "603": { id: 603, name: "tal_15_dup", display_name: "+30 Damage", is_talent: true, img: null },
    "604": { id: 604, name: "tal_15_dup", display_name: "+30 Damage", is_talent: true, img: null },
    "605": { id: 605, name: "tal_15_alt", display_name: "+120 Battle Hunger DPS", is_talent: true, img: null },
  };
}

describe("selectNextItemToken & decodeItemsGreedy", () => {
  it("blocks PAD, BOS, and already picked >=3 tokens", () => {
    const logits = new Float32Array([99, 88, 1.5, 10, 8, 5]);
    expect(selectNextItemToken(logits, 0, 6, [], BOS_ITEM_ID)).toBe(3);
    expect(selectNextItemToken(logits, 0, 6, [3], BOS_ITEM_ID)).toBe(4);
    expect(selectNextItemToken(logits, 0, 6, [3, 4, 5], BOS_ITEM_ID)).toBe(EOS_ITEM_ID);
    expect(selectNextItemToken(logits, 0, 6, [], PAD_ITEM_ID)).not.toBe(PAD_ITEM_ID);
  });

  it("stops streams at EOS while decoding unfinished streams cleanly", async () => {
    const dModel = 4;
    const vocabSize = 6;
    const mem = new Float32Array(10 * dModel).fill(0.1);

    const decoded = await decodeItemsGreedy(
      async (_mem, batchSize, _d, _target, _seq, seqLen) => {
        const logits = new Float32Array(batchSize * seqLen * vocabSize).fill(-10);
        const minutes = new Float32Array(batchSize * seqLen).fill(15);
        for (let s = 0; s < batchSize; s++) {
          const offset = (s * seqLen + (seqLen - 1)) * vocabSize;
          if (seqLen === 1) {
            logits[offset + (s === 0 ? 3 : 4)] = 5.0;
            minutes[s * seqLen + (seqLen - 1)] = 12.5 + s;
          } else if (seqLen === 2) {
            logits[offset + (s === 0 ? 3 : EOS_ITEM_ID)] = 6.0;
            if (s === 0) {
              logits[offset + 5] = 4.0;
            }
            minutes[s * seqLen + (seqLen - 1)] = 21.0;
          } else {
            logits[offset + EOS_ITEM_ID] = 9.0;
          }
        }
        return { logits, minutes };
      },
      mem,
      dModel,
      vocabSize,
      4,
      BOS_ITEM_ID,
      EOS_ITEM_ID,
    );

    expect(decoded).toHaveLength(10);
    // Stream 0 tried to pick 3 again on step 2 -> duplicate masked -> picks 5, then EOS.
    expect(decoded[0]).toEqual([
      { itemToken: 3, expectedMinute: 12.5 },
      { itemToken: 5, expectedMinute: 21.0 },
    ]);
    // Streams 1..9 picked 4 on step 1 and EOS on step 2.
    expect(decoded[1]).toEqual([{ itemToken: 4, expectedMinute: 13.5 }]);
  });

  it("reads per-token [N, T, V] item minutes and clamps monotonically across steps", async () => {
    const dModel = 4;
    const vocabSize = 6;
    const mem = new Float32Array(10 * dModel).fill(0.1);

    const decoded = await decodeItemsGreedy(
      async (_mem, batchSize, _d, _target, _seq, seqLen) => {
        const logits = new Float32Array(batchSize * seqLen * vocabSize).fill(-10);
        // [N, T, V] flattened per-token minute predictions.
        const minutes = new Float32Array(batchSize * seqLen * vocabSize).fill(5);
        for (let s = 0; s < batchSize; s++) {
          const logitOffset = (s * seqLen + (seqLen - 1)) * vocabSize;
          const minOffset = logitOffset;
          if (seqLen === 1) {
            logits[logitOffset + 3] = 8.0;
            // Distractor token 4 has huge minute, selected token 3 has 14.0.
            minutes[minOffset + 3] = 14.0;
            minutes[minOffset + 4] = 55.0;
          } else if (seqLen === 2) {
            logits[logitOffset + 4] = 8.0;
            // Selected token 4 dips below 14.0 -> monotonic clamp lifts it to 14.0.
            minutes[minOffset + 4] = 11.2;
          } else if (seqLen === 3) {
            logits[logitOffset + 5] = 8.0;
            minutes[minOffset + 5] = 24.5;
          } else {
            logits[logitOffset + EOS_ITEM_ID] = 9.0;
          }
        }
        return { logits, minutes };
      },
      mem,
      dModel,
      vocabSize,
      5,
      BOS_ITEM_ID,
      EOS_ITEM_ID,
    );

    expect(decoded[0]).toEqual([
      { itemToken: 3, expectedMinute: 14.0 },
      { itemToken: 4, expectedMinute: 14.0 },
      { itemToken: 5, expectedMinute: 24.5 },
    ]);
  });

  it("applies eosPenalty, eosStopProb, and maxMinute cutoff after step 0", async () => {
    const logits = new Float32Array([-10, -10, 4.5, 4.0, 3.8, -5]);
    // Without penalty, EOS (4.5) wins over item 3 (4.0); with penalty 0.75, item 3 wins (4.0 > 3.75).
    expect(selectNextItemToken(logits, 0, 6, [], BOS_ITEM_ID, EOS_ITEM_ID, 0)).toBe(EOS_ITEM_ID);
    expect(selectNextItemToken(logits, 0, 6, [], BOS_ITEM_ID, EOS_ITEM_ID, 0.75)).toBe(3);

    // Diffuse support item logits: P(EOS) ~ 0.36 < 0.48 -> eosStopProb=0.48 suppresses premature EOS
    const diffuseLogits = new Float32Array([-100, -100, 1.0, 0.45, 0.4, 0.35]);
    expect(selectNextItemToken(diffuseLogits, 0, 6, [], BOS_ITEM_ID, EOS_ITEM_ID, 0, 0)).toBe(EOS_ITEM_ID);
    expect(selectNextItemToken(diffuseLogits, 0, 6, [], BOS_ITEM_ID, EOS_ITEM_ID, 0, 0.48)).toBe(3);

    const dModel = 4;
    const vocabSize = 6;
    const mem = new Float32Array(10 * dModel).fill(0.1);
    const decodedShort = await decodeItemsGreedy(
      async (_mem, batchSize, _d, _target, _seq, seqLen) => {
        const stepLogits = new Float32Array(batchSize * seqLen * vocabSize).fill(-10);
        const stepMins = new Float32Array(batchSize * seqLen * vocabSize).fill(0);
        for (let s = 0; s < batchSize; s++) {
          const offset = (s * seqLen + (seqLen - 1)) * vocabSize;
          if (seqLen === 1) {
            stepLogits[offset + 3] = 5.0;
            stepMins[offset + 3] = 14.0;
          } else if (seqLen === 2) {
            stepLogits[offset + 4] = 5.0;
            stepMins[offset + 4] = 22.5;
          } else if (seqLen === 3) {
            stepLogits[offset + 5] = 5.0;
            stepMins[offset + 5] = 28.0; // Exceeds maxMinute=25
          } else {
            stepLogits[offset + EOS_ITEM_ID] = 8.0;
          }
        }
        return { logits: stepLogits, minutes: stepMins };
      },
      mem,
      dModel,
      vocabSize,
      5,
      BOS_ITEM_ID,
      EOS_ITEM_ID,
      0.75,
      25,
    );

    expect(decodedShort[0]).toEqual([
      { itemToken: 3, expectedMinute: 14.0 },
      { itemToken: 4, expectedMinute: 22.5 },
    ]);
  });

  it("guards against NaN/Infinity minutes, compacts finished streams, and honors per-position eos_stop_prob_by_pos", async () => {
    const dModel = 4;
    const vocabSize = 6;
    const mem = new Float32Array(10 * dModel).fill(0.1);
    const observedBatchSizes: number[] = [];

    // Per-position thresholds: pos1 (slot 0 & 5) has high 0.60 stop prob (keeps decoding),
    // pos5 (slot 4 & 9) has 0.10 stop prob (stops early on EOS).
    const posThresholds = [0.6, 0.25, 0.25, 0.25, 0.1];
    expect(resolveEosStopProbForSlot(posThresholds, 0)).toBeCloseTo(0.6, 5);
    expect(resolveEosStopProbForSlot(posThresholds, 5)).toBeCloseTo(0.6, 5);
    expect(resolveEosStopProbForSlot(posThresholds, 4)).toBeCloseTo(0.1, 5);
    expect(resolveEosStopProbForSlot(posThresholds, 9)).toBeCloseTo(0.1, 5);

    const decoded = await decodeItemsGreedy(
      async (_mem, batchSize, _d, targetSlots, _seq, seqLen) => {
        observedBatchSizes.push(batchSize);
        const logits = new Float32Array(batchSize * seqLen * vocabSize).fill(-10);
        const minutes = new Float32Array(batchSize * seqLen * vocabSize).fill(0);
        for (let b = 0; b < batchSize; b++) {
          const slotIdx = Number(targetSlots[b]!);
          const offset = (b * seqLen + (seqLen - 1)) * vocabSize;
          if (seqLen === 1) {
            logits[offset + 3] = 5.0;
            minutes[offset + 3] = 10.0 + slotIdx;
          } else if (seqLen === 2) {
            // Diffuse EOS (~0.42 prob): pos1 (0.60 threshold) ignores EOS and picks item 4;
            // other positions (<=0.25 threshold) stop at EOS.
            logits[offset + EOS_ITEM_ID] = 1.0;
            logits[offset + 4] = 0.6;
            logits[offset + 5] = 0.5;
            // Inject NaN on slot 0 and Infinity on slot 5 to test NaN guard.
            minutes[offset + 4] = slotIdx === 0 ? Number.NaN : Number.POSITIVE_INFINITY;
          } else if (seqLen === 3) {
            logits[offset + 5] = 6.0;
            minutes[offset + 5] = 24.0;
          } else {
            logits[offset + EOS_ITEM_ID] = 9.0;
          }
        }
        return { logits, minutes };
      },
      mem,
      dModel,
      vocabSize,
      5,
      BOS_ITEM_ID,
      EOS_ITEM_ID,
      0,
      null,
      posThresholds,
    );

    // Step 0: all 10 active; Step 1: all 10 active (8 finish); Step 2: only slots 0 & 5 active (batchSize=2)!
    expect(observedBatchSizes[0]).toBe(10);
    expect(observedBatchSizes[1]).toBe(10);
    expect(observedBatchSizes[2]).toBe(2);
    expect(observedBatchSizes[3]).toBe(2);

    // Slots 0 and 5 survived NaN/Infinity minute on step 2 by falling back cleanly to step 1 minute.
    expect(decoded[0]).toEqual([
      { itemToken: 3, expectedMinute: 10.0 },
      { itemToken: 4, expectedMinute: 10.0 },
      { itemToken: 5, expectedMinute: 24.0 },
    ]);
    expect(decoded[5]).toEqual([
      { itemToken: 3, expectedMinute: 15.0 },
      { itemToken: 4, expectedMinute: 15.0 },
      { itemToken: 5, expectedMinute: 24.0 },
    ]);
    // Support slots stopped after step 1.
    expect(decoded[4]).toEqual([{ itemToken: 3, expectedMinute: 14.0 }]);
    expect(decoded[9]).toEqual([{ itemToken: 3, expectedMinute: 19.0 }]);
  });

  it("aborts decodeItemsGreedy via isCancelled, stops calling runner, and disposes step outputs", async () => {
    const dModel = 4;
    const vocabSize = 6;
    const mem = new Float32Array(10 * dModel).fill(0.1);
    let cancelled = false;
    let runnerCalls = 0;
    const disposeSpy = vi.fn();

    await expect(
      decodeItemsGreedy(
        async (_mem, batchSize, _d, _target, _seq, seqLen) => {
          runnerCalls += 1;
          const logits = new Float32Array(batchSize * seqLen * vocabSize).fill(-10);
          const minutes = new Float32Array(batchSize * seqLen * vocabSize).fill(10);
          for (let b = 0; b < batchSize; b++) {
            logits[(b * seqLen + (seqLen - 1)) * vocabSize + 3] = 5.0;
          }
          if (runnerCalls === 2) {
            cancelled = true;
          }
          return { logits, minutes, dispose: disposeSpy };
        },
        mem,
        dModel,
        vocabSize,
        5,
        BOS_ITEM_ID,
        EOS_ITEM_ID,
        0,
        null,
        0,
        () => cancelled,
      ),
    ).rejects.toBeInstanceOf(ForecastCancelledError);

    expect(runnerCalls).toBe(2);
    expect(disposeSpy).toHaveBeenCalledTimes(2);
  });
});

describe("decodeSkillBuild1To18 & decodeTalentChoices", () => {
  it("enforces ult level 6/12/18 locks and ceil(level/2) basic caps on 4-skill heroes", () => {
    const hero = makeStandardHero();
    const numClasses = 16;
    const slotTalent = 14;
    const slotAttr = 15;
    const logits = new Float32Array(18 * numClasses).fill(-2);

    // Try spamming ult (3) and skill 0 at every level to test legal masking.
    for (let lvl = 0; lvl < 18; lvl++) {
      logits[lvl * numClasses + 3] = 10.0;
      logits[lvl * numClasses + 0] = 8.0;
      logits[lvl * numClasses + 1] = 6.0;
      logits[lvl * numClasses + 2] = 4.0;
      logits[lvl * numClasses + slotTalent] = 9.0;
      logits[lvl * numClasses + slotAttr] = 1.0;
    }

    const steps = decodeSkillBuild1To18(hero, logits, 0, numClasses, slotTalent, slotAttr, makeAbilitiesMap());
    expect(steps).toHaveLength(18);
    // Under 7.40+ rules, all 18 hero levels receive a skill/attribute point (talents use separate Talent Points).
    expect(steps.every((s) => s.kind === "ability" || s.kind === "attribute")).toBe(true);
    expect(steps[16]!.level).toBe(17);
    expect(steps[16]!.kind).toBe("attribute");
    // First ult must occur exactly at level 6, second at level 12, third at level 18.
    expect(steps.filter((s) => s.slotClass === 3).map((s) => s.level)).toEqual([6, 12, 18]);
    // Level 1 cannot take Q rank 2 at level 2 because ceil(2/2) = 1.
    expect(steps[0]!.shortTag).toBe("Q");
    expect(steps[1]!.shortTag).toBe("W");

    // Legacy shifted pre-7.40 ONNX stream (11=Talent, 13=Ult2, 16=Talent, 17=-10000, 18=Ult3)
    // must unshift cleanly onto true hero levels (10=skill, 12=Ult2, 15=+2, 17=+2, 18=Ult3).
    const shiftedLogits = new Float32Array(18 * numClasses).fill(-4);
    for (let li = 0; li < 18; li++) {
      if (li === 16) {
        shiftedLogits.fill(-10000, li * numClasses, (li + 1) * numClasses);
        continue;
      }
      shiftedLogits[li * numClasses + slotAttr] = 0.2;
      if (li === 5 || li === 12 || li === 17) {
        shiftedLogits[li * numClasses + 3] = 8.0; // Ult at raw steps 6, 13, 18
      } else if (li === 10 || li === 15) {
        shiftedLogits[li * numClasses + slotTalent] = 8.0; // Shifted Tier 10 & Tier 15 talents
      } else {
        shiftedLogits[li * numClasses + (li % 3)] = 5.0;
        shiftedLogits[li * numClasses + ((li + 1) % 3)] = 3.0;
        shiftedLogits[li * numClasses + ((li + 2) % 3)] = 1.0;
      }
    }
    const unshifted = decodeSkillBuild1To18(hero, shiftedLogits, 0, numClasses, slotTalent, slotAttr, makeAbilitiesMap());
    expect(unshifted).toHaveLength(18);
    expect(unshifted.every((s) => s.kind === "ability" || s.kind === "attribute")).toBe(true);
    expect(unshifted.filter((s) => s.slotClass === 3).map((s) => s.level)).toEqual([6, 12, 18]);
    expect(unshifted[9]!.kind).toBe("ability");
    expect(unshifted[16]!.kind).toBe("attribute");
  });

  it("allows Attribute Bonus from level 6 when encoder logits prefer early stats, capped at 7", () => {
    const hero = makeStandardHero();
    const numClasses = 16;
    const slotTalent = 14;
    const slotAttr = 15;
    const logits = new Float32Array(18 * numClasses).fill(-2);

    for (let lvl = 0; lvl < 18; lvl++) {
      logits[lvl * numClasses + 3] = 8.0; // Ult
      logits[lvl * numClasses + 0] = 6.0;
      logits[lvl * numClasses + 1] = 5.0;
      logits[lvl * numClasses + 2] = 4.0;
      logits[lvl * numClasses + slotTalent] = 7.0;
      // Strongly prefer Attribute Bonus everywhere, should unlock at level 6+ up to 7 ranks.
      logits[lvl * numClasses + slotAttr] = 12.0;
    }

    const steps = decodeSkillBuild1To18(hero, logits, 0, numClasses, slotTalent, slotAttr, makeAbilitiesMap());
    const attrLevels = steps.filter((s) => s.kind === "attribute").map((s) => s.level);
    expect(attrLevels.every((lvl) => lvl >= 6)).toBe(true);
    expect(attrLevels).toHaveLength(7);
    expect(attrLevels.some((lvl) => lvl < 15)).toBe(true);
  });

  it("supports non-4-skill heroes (Anti-Mage 5 skills & Invoker 8-rank orbs) safely", () => {
    const invoker = makeStandardHero({
      id: 74,
      short_name: "invoker",
      display_name: "Invoker",
      skill_ability_ids: Array.from({ length: 14 }, (_, i) => 5370 + i),
    });
    const numClasses = 16;
    const logits = new Float32Array(18 * numClasses).fill(-5);
    for (let lvl = 0; lvl < 18; lvl++) {
      // Mask invokable slots 3..13 below -5000, keep orbs 0,1,2 high.
      for (let s = 3; s < 14; s++) {
        logits[lvl * numClasses + s] = -10000;
      }
      logits[lvl * numClasses + 0] = 10;
      logits[lvl * numClasses + 1] = 8;
      logits[lvl * numClasses + 2] = 6;
    }

    const steps = decodeSkillBuild1To18(invoker, logits, 0, numClasses, 14, 15, {});
    expect(steps).toHaveLength(18);
    // Invoker learns an ability on every level 1..18 including level 17.
    expect(steps.every((s) => s.kind === "ability")).toBe(true);
    expect(steps[16]!.kind).toBe("ability");
    // In 7.41+, Invoker orbs (Q/W/E) can reach 8 ranks (8 + 8 + 2 = 18 levels).
    expect(steps.filter((s) => s.slotClass === 0)).toHaveLength(8);
    expect(steps.filter((s) => s.slotClass === 1)).toHaveLength(8);
    expect(steps.filter((s) => s.slotClass === 2)).toHaveLength(2);
  });

  it("filters innate abilities while keeping ult level locks and Q/W/E/R badges intact", () => {
    const underlord = makeStandardHero({
      id: 108,
      short_name: "abyssal_underlord",
      display_name: "Underlord",
      skill_ability_ids: [5613, 5614, 5615, 5617, 5616],
    });
    const underlordAbilities: Record<string, AbilityMeta> = {
      "5613": { id: 5613, name: "abyssal_underlord_firestorm", display_name: "Firestorm", is_talent: false, img: null },
      "5614": { id: 5614, name: "abyssal_underlord_pit_of_malice", display_name: "Pit of Malice", is_talent: false, img: null },
      "5615": { id: 5615, name: "abyssal_underlord_atrophy_aura", display_name: "Atrophy Aura", is_talent: false, img: null },
      "5617": { id: 5617, name: "abyssal_underlord_raid_boss", display_name: "Invading Force", is_talent: false, img: null },
      "5616": { id: 5616, name: "abyssal_underlord_dark_portal", display_name: "Fiend's Gate", is_talent: false, img: null },
    };

    const levelable = getLevelableSkillEntries(underlord, underlordAbilities);
    expect(levelable.map((e) => [e.origSlotIdx, e.shortTag])).toEqual([
      [0, "Q"],
      [1, "W"],
      [2, "E"],
      [4, "R"],
    ]);

    const numClasses = 16;
    const logits = new Float32Array(18 * numClasses).fill(-2);
    for (let lvl = 0; lvl < 18; lvl++) {
      // Give the innate ability (slot 3) the highest logit and ult (slot 4) next highest.
      logits[lvl * numClasses + 3] = 20.0;
      logits[lvl * numClasses + 4] = 10.0;
      logits[lvl * numClasses + 0] = 8.0;
      logits[lvl * numClasses + 1] = 6.0;
      logits[lvl * numClasses + 2] = 4.0;
      logits[lvl * numClasses + 14] = 9.0;
      logits[lvl * numClasses + 15] = 1.0;
    }

    const steps = decodeSkillBuild1To18(underlord, logits, 0, numClasses, 14, 15, underlordAbilities);
    expect(steps).toHaveLength(18);
    expect(steps.some((s) => s.abilityId === 5617)).toBe(false);
    expect(steps.filter((s) => s.abilityId === 5616).map((s) => s.level)).toEqual([6, 12, 18]);
    expect(steps.find((s) => s.level === 6)?.shortTag).toBe("R");
  });

  it("deduplicates reworked talent entries sharing internal ability name", () => {
    const hero = makeStandardHero({
      talent_tiers: {
        "10": [601, 602],
        "15": [603, 604, 605],
        "20": [601, 602],
        "25": [601, 602],
      },
    });
    const logits = new Float32Array([1.0, 0.2, -0.5, 2.0, 0.5, 0.5, 0.1, -0.1]);
    const talents = decodeTalentChoices(hero, logits, 0, makeAbilitiesMap());
    expect(talents[0]!.chosenSide).toBe(0);
    expect(talents[1]!.chosenSide).toBe(1);
    expect(talents[1]!.options.map((o) => o.id)).toEqual([603, 605]);
    expect(talents[1]!.abilityId).toBe(605);
  });

  it("sanitizes %% talent text, tracks earned ability ranks, and summarizes early skill builds", () => {
    expect(sanitizeDisplayText("+30%% Rip Tide Damage")).toBe("+30% Rip Tide Damage");
    expect(sanitizeDisplayText("-50%% Viper Strike Mana Cost / Cooldown")).toBe(
      "-50% Viper Strike Mana Cost / Cooldown",
    );

    const hero = makeStandardHero();
    const abilities = {
      ...makeAbilitiesMap(),
      "601": { id: 601, name: "tal_10_l", display_name: "+30%% Rip Tide Damage", is_talent: true, img: null },
    };
    const talentLogits = new Float32Array([2.0, 0.1, 1.0, 0.2, 1.0, 0.2, 1.0, 0.2]);
    const talents = decodeTalentChoices(hero, talentLogits, 0, abilities);
    expect(talents[0]!.displayName).toBe("+30% Rip Tide Damage");
    expect(talents[0]!.options[0]!.displayName).toBe("+30% Rip Tide Damage");

    const numClasses = 16;
    const skillLogits = new Float32Array(18 * numClasses).fill(-2);
    for (let lvl = 0; lvl < 18; lvl++) {
      skillLogits[lvl * numClasses + 3] = 10.0;
      skillLogits[lvl * numClasses + 0] = 8.0;
      skillLogits[lvl * numClasses + 1] = 6.0;
      skillLogits[lvl * numClasses + 2] = 4.0;
      skillLogits[lvl * numClasses + 14] = 9.0;
      skillLogits[lvl * numClasses + 15] = 1.0;
    }
    const steps = decodeSkillBuild1To18(hero, skillLogits, 0, numClasses, 14, 15, abilities);
    const qRanks = steps.filter((s) => s.shortTag === "Q").map((s) => s.rank);
    expect(qRanks).toEqual([1, 2, 3, 4]);
    const rRanks = steps.filter((s) => s.shortTag === "R").map((s) => s.rank);
    expect(rRanks).toEqual([1, 2, 3]);
    expect(summarizeEarlySkillBuild(hero, steps, abilities, 6)).toBe("3-2-0-1");
  });

  it("audits vocab.json heroes and enforces slot/ultimate rules for Morphling, Dark Willow, Meepo, and 5-skill heroes", () => {
    const vocab = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "vocab.json"), "utf8")) as VocabJson;
    const byId = vocab.abilities.by_id;

    // Only Invoker (3 orbs) differs from 4 levelable skills; paired skills (Dark Willow, Kez, Morphling, Troll, etc.) collapse cleanly.
    const nonStandard = Object.values(vocab.heroes.by_id)
      .map((hero) => ({ hero, entries: getLevelableSkillEntries(hero, byId) }))
      .filter(({ entries }) => entries.length !== 4)
      .map(({ hero, entries }) => [hero.id, entries.length]);
    expect(nonStandard).toEqual([[74, 3]]);

    for (const hid of [10, 11, 64, 95, 114, 145]) {
      const hero = vocab.heroes.by_id[String(hid)]!;
      const entries = getLevelableSkillEntries(hero, byId);
      expect(entries.map((e) => e.shortTag)).toEqual(["Q", "W", "E", "R"]);
      expect(entries.map((e) => e.isUltimate)).toEqual([false, false, false, true]);
    }

    // Regression: 5-skill hero (4 basic skills Q/W/E/D + ultimate R at index 4) must not mark D as ult
    // or unlock R before levels 6, 12, 18.
    const fiveSkillHero = makeStandardHero({
      id: 999,
      skill_ability_ids: [7101, 7102, 7103, 7104, 7105],
    });
    const fiveSkillAbilities: Record<string, AbilityMeta> = {
      "7101": { id: 7101, name: "custom_skill_q", display_name: "Wave", is_talent: false, img: null },
      "7102": { id: 7102, name: "custom_skill_w", display_name: "Strike", is_talent: false, img: null },
      "7103": { id: 7103, name: "custom_skill_e", display_name: "Shift", is_talent: false, img: null },
      "7104": { id: 7104, name: "custom_skill_d", display_name: "Stance", is_talent: false, img: null },
      "7105": { id: 7105, name: "custom_ult_r", display_name: "Morph", is_talent: false, img: null },
    };
    const fiveEntries = getLevelableSkillEntries(fiveSkillHero, fiveSkillAbilities);
    expect(fiveEntries.map((e) => e.shortTag)).toEqual(["Q", "W", "E", "D", "R"]);
    expect(fiveEntries.map((e) => e.isUltimate)).toEqual([false, false, false, false, true]);
    expect(fiveEntries.map((e) => e.colorKey)).toEqual(["q", "w", "e", "extra", "r"]);

    const numClasses = 16;
    const fiveLogits = new Float32Array(18 * numClasses).fill(-2);
    for (let lvl = 0; lvl < 18; lvl++) {
      // Force highest logit onto ult (slot 4) and second highest onto 4th basic skill (slot 3).
      fiveLogits[lvl * numClasses + 4] = 30.0;
      fiveLogits[lvl * numClasses + 3] = 20.0;
      fiveLogits[lvl * numClasses + 0] = 10.0;
      fiveLogits[lvl * numClasses + 1] = 8.0;
      fiveLogits[lvl * numClasses + 2] = 6.0;
      fiveLogits[lvl * numClasses + 14] = 9.0;
      fiveLogits[lvl * numClasses + 15] = 1.0;
    }
    const fiveSteps = decodeSkillBuild1To18(fiveSkillHero, fiveLogits, 0, numClasses, 14, 15, fiveSkillAbilities);
    expect(fiveSteps.filter((s) => s.abilityId === 7105).map((s) => s.level)).toEqual([6, 12, 18]);
    expect(fiveSteps.filter((s) => s.abilityId === 7105).every((s) => s.isUltimate && s.shortTag === "R")).toBe(true);
    const dSteps = fiveSteps.filter((s) => s.abilityId === 7104);
    expect(dSteps.every((s) => !s.isUltimate && s.shortTag === "D")).toBe(true);
    expect(dSteps.length).toBeLessThanOrEqual(4);
    expect(dSteps[0]?.level).toBe(1);

    // Dark Willow (id=119): Bedlam (D) is canonical ult (idx 3), paired Terrorize (idx 5) collapsed cleanly.
    const willow = vocab.heroes.by_id["119"]!;
    const willowEntries = getLevelableSkillEntries(willow, byId);
    expect(willowEntries.map((e) => e.shortTag)).toEqual(["Q", "W", "E", "D"]);
    expect(willowEntries.map((e) => e.isUltimate)).toEqual([false, false, false, true]);
    expect(willowEntries.map((e) => e.colorKey)).toEqual(["q", "w", "e", "r"]);

    const willowLogits = new Float32Array(18 * numClasses).fill(-2);
    for (let lvl = 0; lvl < 18; lvl++) {
      willowLogits[lvl * numClasses + 3] = 30.0; // Bedlam
      willowLogits[lvl * numClasses + 5] = 25.0; // Terrorize
      willowLogits[lvl * numClasses + 0] = 10.0;
      willowLogits[lvl * numClasses + 1] = 8.0;
      willowLogits[lvl * numClasses + 2] = 6.0;
      willowLogits[lvl * numClasses + 14] = 4.0;
      willowLogits[lvl * numClasses + 15] = 1.0;
    }
    const willowSteps = decodeSkillBuild1To18(willow, willowLogits, 0, numClasses, 14, 15, byId);
    expect(willowSteps.filter((s) => s.isUltimate).map((s) => s.level)).toEqual([6, 12, 18]);

    // Meepo (id=82): Divided We Stand unlocks at levels 2, 10, 17 and continues cleanly at level 18.
    expect(getMaxUltRankForLevel(82, 1)).toBe(0);
    expect(getMaxUltRankForLevel(82, 2)).toBe(1);
    expect(getMaxUltRankForLevel(82, 10)).toBe(2);
    expect(getMaxUltRankForLevel(82, 17)).toBe(3);
    const meepo = vocab.heroes.by_id["82"]!;
    const meepoLogits = new Float32Array(18 * numClasses).fill(-2);
    for (let lvl = 0; lvl < 18; lvl++) {
      meepoLogits[lvl * numClasses + 5] = 30.0; // meepo_divided_we_stand
      meepoLogits[lvl * numClasses + 0] = 10.0;
      meepoLogits[lvl * numClasses + 1] = 8.0;
      meepoLogits[lvl * numClasses + 2] = 6.0;
      meepoLogits[lvl * numClasses + 14] = 4.0;
      meepoLogits[lvl * numClasses + 15] = 1.0;
    }
    const meepoSteps = decodeSkillBuild1To18(meepo, meepoLogits, 0, numClasses, 14, 15, byId);
    expect(meepoSteps.filter((s) => s.isUltimate).map((s) => s.level)).toEqual([2, 10, 17]);
    expect(meepoSteps[17]!.level).toBe(18);
    expect(meepoSteps[17]!.kind).toBe("attribute");
    expect(meepoSteps[17]!.abilityId).toBeNull();
  });

  it("treats NaN and non-finite logits as -Infinity in skill and talent decoders", () => {
    const hero = makeStandardHero();
    const abilities = makeAbilitiesMap();
    const numClasses = 16;
    const skillLogits = new Float32Array(18 * numClasses).fill(-2);

    // Put NaN on slot 0 at level 1 so finite slot 1 (W) must win instead of NaN poisoning argmax.
    skillLogits[0] = Number.NaN;
    skillLogits[1] = 5.0;
    skillLogits[2] = 1.0;

    // Make level 2 all-NaN to verify graceful fallback to a valid skill entry.
    skillLogits.fill(Number.NaN, numClasses, 2 * numClasses);

    const steps = decodeSkillBuild1To18(hero, skillLogits, 0, numClasses, 14, 15, abilities);
    expect(steps).toHaveLength(18);
    expect(steps[0]!.shortTag).toBe("W");
    expect(steps[1]!.kind).toBe("ability");

    // NaN on left must pick finite right (even negative); NaN on right must pick finite left; both NaN defaults to left (0).
    const talentLogits = new Float32Array([
      Number.NaN, -3.0,
      -3.0, Number.NaN,
      Number.NaN, Number.NaN,
      Number.POSITIVE_INFINITY, 2.0,
    ]);
    const talents = decodeTalentChoices(hero, talentLogits, 0, abilities);
    expect(talents.map((t) => t.chosenSide)).toEqual([1, 0, 0, 1]);
  });
});

describe("draftPresets & ortSetup", () => {
  it("keeps 10 heroes unique across assignments, swaps, random drafts, and URL serialization", () => {
    const heroes = Array.from({ length: 12 }, (_, i) =>
      makeStandardHero({ id: i + 1, idx: i, short_name: `hero_${i + 1}`, display_name: `Hero ${i + 1}` }),
    );
    const heroesById = Object.fromEntries(heroes.map((h) => [String(h.id), h]));

    let draft = createEmptyDraft();
    draft = assignHeroToSlot(draft, 0, 5);
    draft = assignHeroToSlot(draft, 6, 5);
    // Re-assigning hero 5 to slot 6 removes hero 5 from slot 0.
    expect(draft[0]!.heroId).toBeNull();
    expect(draft[6]!.heroId).toBe(5);

    draft = swapSlotHeroes(draft, 0, 6);
    expect(draft[0]!.heroId).toBe(5);
    expect(draft[6]!.heroId).toBeNull();

    const full = createRandomDraft(heroes);
    const ids = full.map((s) => s.heroId);
    expect(new Set(ids).size).toBe(10);

    // swapSides mirrors Radiant (0..4) <-> Dire (5..9) while preserving slot indices and positions.
    const mirrored = swapSides(full);
    expect(mirrored.slice(0, 5).map((s) => s.heroId)).toEqual(ids.slice(5, 10));
    expect(mirrored.slice(5, 10).map((s) => s.heroId)).toEqual(ids.slice(0, 5));
    expect(mirrored.map((s) => s.position)).toEqual([1, 2, 3, 4, 5, 1, 2, 3, 4, 5]);

    const searchDefault = serializeDraftToSearch(full, 0);
    expect(searchDefault).not.toContain("pace=");
    expect(searchDefault).not.toContain("pro=");
    const parsedDefault = parseDraftFromSearch(searchDefault, heroesById);
    expect(parsedDefault).not.toBeNull();
    expect(parsedDefault!.matchPace).toBe(0);

    // Preserve safe relative ?model= query param and reject unsafe cross-origin / scheme URLs.
    expect(sanitizeModelUrlParam("./models/v5")).toBe("./models/v5");
    expect(sanitizeModelUrlParam("https://d2oracle.example/models", "https://d2oracle.example")).toBe(
      "https://d2oracle.example/models",
    );
    expect(sanitizeModelUrlParam("https://evil.example/models", "https://d2oracle.example")).toBeNull();
    expect(sanitizeModelUrlParam("//evil.example/models")).toBeNull();
    expect(sanitizeModelUrlParam("javascript:alert(1)")).toBeNull();

    const searchWithModel = serializeDraftToSearch(full, 35, "./models/v5");
    expect(searchWithModel).toContain("model=.%2Fmodels%2Fv5");
    expect(searchWithModel).toContain("pace=35");

    const search50 = serializeDraftToSearch(full, 50);
    expect(search50).toContain("pace=50");
    const parsed = parseDraftFromSearch(search50, heroesById);
    expect(parsed).not.toBeNull();
    expect(parsed!.matchPace).toBe(50);
    expect(parsed!.slots.map((s) => s.heroId)).toEqual(ids);

    // Invalid pace parameter safely defaults to 0 (Auto)
    const parsedInvalidPace = parseDraftFromSearch(`${searchDefault}&pace=99`, heroesById);
    expect(parsedInvalidPace!.matchPace).toBe(0);
  });

  it("rounds win odds, lane probabilities, 10m leads, and duration-scaled KDA/CS cleanly", () => {
    const winPair = formatWinOddsPair(0.5004);
    expect(Number(winPair.radPctText) + Number(winPair.direPctText)).toBeCloseTo(100, 1);

    const rounded = roundPercentagesTo100([0.3334, 0.3334, 0.3332]);
    expect(rounded.reduce((a, b) => a + b, 0)).toBe(100);
    expect(roundPercentagesTo100([0, 0, 0, 0, 0])).toEqual([0, 0, 0, 0, 0]);
    expect(roundPercentagesTo100([-1, Number.NaN, 0])).toEqual([0, 0, 0]);

    const laneArr = new Float32Array([
      0.52, 0.28, 0.20,
      0.34, 0.34, 0.32,
      0.18, 0.27, 0.55,
    ]);
    const lanes = decodeLanes(laneArr);
    expect(lanes.map((l) => l.verdictSide)).toEqual(["radiant", "even", "dire"]);
    for (const lane of lanes) {
      expect(lane.radiantPct + lane.evenPct + lane.direPct).toBe(100);
    }

    expect(formatLead10m(1842)).toEqual({ side: "radiant", label: "Radiant +1.8k" });
    expect(formatLead10m(-64)).toEqual({ side: "even", label: "Even" });
    expect(formatLead10m(-952)).toEqual({ side: "dire", label: "Dire +950" });

    // Slot 0 floats: [gpm q25/50/75, xpm, cs/min, k/10m, d/10m, a/10m]
    const econArr = new Float32Array(10 * 6 * 3);
    econArr.set([510, 560, 610, 580, 640, 700, 6.0, 7.0, 8.0, 1.5, 2.0, 2.5, 0.8, 1.0, 1.4, 2.2, 3.0, 4.0], 0);
    const econ25 = decodeEconomyStatsForDuration(econArr, 0, 25);
    const econ50 = decodeEconomyStatsForDuration(econArr, 0, 50);

    expect(econ25.csTotal).toEqual({ low: 150, mid: 175, high: 200 });
    expect(econ50.csTotal).toEqual({ low: 300, mid: 350, high: 400 });
    expect(econ50.csTotal.mid).toBe(econ25.csTotal.mid * 2);
    expect(econ50.kills.mid).toBeGreaterThan(econ25.kills.mid);
    expect(Number.isInteger(econ50.csTotal.low)).toBe(true);
    expect(Number.isInteger(econ50.kills.high)).toBe(true);
    expect(formatRangeText(econ25.gpm)).toBe("510–610");

    const rates = new Float32Array(10 * 4);
    rates.set([620, 190, 810, 0], 0);
    const shares = new Float32Array(2 * 5 * 4);
    shares.set([0.32, 0.45, 0.24, 1.0], 0);
    const combatHiddenHeal = decodeCombatStats(rates, shares, 0, false);
    expect(combatHiddenHeal.showHealingShare).toBe(false);
    expect(combatHiddenHeal.heroDamage.teamShare).toBeCloseTo(0.32, 4);
  });

  it("forces single-threaded WASM when crossOriginIsolated is unavailable", () => {
    const mockEnv = { env: { wasm: {} as { numThreads?: number; proxy?: boolean; wasmPaths?: string } } };
    configureOrtEnvironment(mockEnv);
    expect(mockEnv.env.wasm.numThreads).toBe(1);
    expect(mockEnv.env.wasm.proxy).toBe(false);
    expect(normalizeModelBaseUrl("  ")).toBe("./models");
    expect(normalizeModelBaseUrl("https://example.com/models///")).toBe("https://example.com/models");
    expect(normalizeModelBaseUrl("HTTPS://Example.COM:443/a/../models///")).toBe(
      "https://example.com/models",
    );
    expect(normalizeModelBaseUrl("https://example.com/")).toBe("https://example.com");
  });

  it("maps ability color keys and excludes sub-abilities via suffix pattern", () => {
    expect(getAbilityColorKey("Q")).toBe("q");
    expect(getAbilityColorKey("W")).toBe("w");
    expect(getAbilityColorKey("E")).toBe("e");
    expect(getAbilityColorKey("R")).toBe("r");
    expect(getAbilityColorKey("D")).toBe("extra");
    expect(getAbilityColorKey("D", true)).toBe("r");
    expect(getAbilityColorKey("4")).toBe("extra");
    expect(getAbilityColorKey("5")).toBe("extra");

    expect(
      isLevelableAbility({ id: 1, name: "puck_illusory_orb", display_name: "Orb", is_talent: false, img: null }),
    ).toBe(true);
    expect(
      isLevelableAbility({ id: 2, name: "crystal_maiden_freezing_field_stop", display_name: "Stop", is_talent: false, img: null }),
    ).toBe(false);
    expect(
      isLevelableAbility({ id: 3, name: "phoenix_icarus_dive_stop", display_name: "Stop", is_talent: false, img: null }),
    ).toBe(false);
    expect(
      isLevelableAbility({ id: 4, name: "elder_titan_ancestral_spirit_cancel", display_name: "Cancel", is_talent: false, img: null }),
    ).toBe(false);
    expect(
      isLevelableAbility({ id: 5, name: "pangolier_gyroshell_release", display_name: "Release", is_talent: false, img: null }),
    ).toBe(false);
    expect(
      isLevelableAbility({ id: 6, name: "some_hero_skill_hidden1", display_name: "Hidden", is_talent: false, img: null }),
    ).toBe(false);
  });

  it("matches Dota 2 hero search aliases and folds apostrophes/hyphens cleanly", () => {
    const antiMage = makeStandardHero({ id: 1, short_name: "antimage", display_name: "Anti-Mage" });
    const furion = makeStandardHero({ id: 53, short_name: "furion", display_name: "Nature's Prophet" });
    const qop = makeStandardHero({ id: 39, short_name: "queenofpain", display_name: "Queen of Pain" });
    const sf = makeStandardHero({ id: 11, short_name: "nevermore", display_name: "Shadow Fiend" });
    const kotl = makeStandardHero({ id: 90, short_name: "keeper_of_the_light", display_name: "Keeper of the Light" });
    const zeus = makeStandardHero({ id: 22, short_name: "zuus", display_name: "Zeus" });

    expect(normalizeHeroSearchText("Nature's Prophet")).toBe("natures prophet");
    expect(matchesHeroQuery(furion, "natures")).toBe(true);
    expect(matchesHeroQuery(furion, "np")).toBe(true);
    expect(matchesHeroQuery(antiMage, "am")).toBe(true);
    expect(matchesHeroQuery(antiMage, "anti mage")).toBe(true);
    expect(matchesHeroQuery(antiMage, "antimage")).toBe(true);
    expect(matchesHeroQuery(qop, "qop")).toBe(true);
    expect(matchesHeroQuery(sf, "sf")).toBe(true);
    expect(matchesHeroQuery(kotl, "kotl")).toBe(true);
    expect(matchesHeroQuery(zeus, "zeus")).toBe(true);
    expect(matchesHeroQuery(antiMage, "qop")).toBe(false);
  });
});

describe("real v2 ONNX bundle inference in Node/WASM", () => {
  it("validates bundle metadata schema versions and rejects v1 config", () => {
    const vocab = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "vocab.json"), "utf8")) as VocabJson;
    const modelConfig = JSON.parse(
      fs.readFileSync(path.join(MODELS_DIR, "model_config.json"), "utf8"),
    ) as ModelConfigJson;

    expect(() => validateBundleMetadata(vocab, modelConfig)).not.toThrow();
    expect(() =>
      validateBundleMetadata(vocab, { ...modelConfig, encoder_arch_version: 3 }),
    ).not.toThrow();
    expect(() =>
      validateBundleMetadata(vocab, { ...modelConfig, encoder_arch_version: 4 }),
    ).not.toThrow();
    expect(() =>
      validateBundleMetadata(vocab, { ...modelConfig, encoder_arch_version: 2 }),
    ).toThrow(/Incompatible encoder architecture version/);
    expect(() =>
      validateBundleMetadata(vocab, { ...modelConfig, encoder_arch_version: 5 }),
    ).not.toThrow();
    expect(() =>
      validateBundleMetadata(vocab, { ...modelConfig, encoder_arch_version: 6 }),
    ).not.toThrow();
    expect(() =>
      validateBundleMetadata(vocab, { ...modelConfig, encoder_arch_version: 7 }),
    ).toThrow(/Incompatible encoder architecture version/);
    expect(() =>
      validateBundleMetadata(vocab, { ...modelConfig, encoder_arch_version: undefined }),
    ).toThrow(/Incompatible encoder architecture version/);
    expect(() =>
      validateBundleMetadata(vocab, { ...modelConfig, model_schema_version: 1 }),
    ).toThrow(/Incompatible model bundle version/);
  });

  it("loads exported v2 ONNX models and runs predictDraft with Auto vs Late 50m pace", async () => {
    const vocab = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "vocab.json"), "utf8")) as VocabJson;
    const modelConfig = JSON.parse(
      fs.readFileSync(path.join(MODELS_DIR, "model_config.json"), "utf8"),
    ) as ModelConfigJson;

    validateBundleMetadata(vocab, modelConfig);

    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = `${pathToFileURL(ORT_DIR).toString()}/`;

    const encBytes = new Uint8Array(fs.readFileSync(path.join(MODELS_DIR, "d2oracle_encoder.onnx")));
    const decBytes = new Uint8Array(fs.readFileSync(path.join(MODELS_DIR, "d2oracle_item_decoder.onnx")));

    const [encoderSession, decoderSession] = await Promise.all([
      ort.InferenceSession.create(encBytes, { executionProviders: ["wasm"] }),
      ort.InferenceSession.create(decBytes, { executionProviders: ["wasm"] }),
    ]);

    const bundle: LoadedOracleBundle = {
      baseUrl: MODELS_DIR,
      vocab,
      modelConfig,
      cacheVersionKey: `${modelConfig.game_version_id}_test`,
      encoderSession,
      decoderSession,
      heroesList: Object.values(vocab.heroes.by_id).sort((a, b) =>
        a.display_name.localeCompare(b.display_name),
      ),
    };

    // Include Anti-Mage (id=1, 5 skills w/ innate), Invoker (id=74, 14 skills), Meepo (id=82), and Io (id=91).
    const fixedHeroIds = [1, 74, 82, 14, 91, 6, 11, 29, 84, 86];
    for (const hid of fixedHeroIds) {
      expect(vocab.heroes.by_id[String(hid)]).toBeDefined();
    }

    const slots = createEmptyDraft().map((s, i) => ({ ...s, heroId: fixedHeroIds[i]! }));
    const predAuto = await predictDraft(bundle, slots, 0);

    expect(predAuto.matchPaceMinutes).toBe(0);
    expect(predAuto.radiantWinProb).toBeGreaterThan(0);
    expect(predAuto.radiantWinProb).toBeLessThan(1);
    expect(predAuto.radiantWinProb + predAuto.direWinProb).toBeCloseTo(1, 5);
    expect(predAuto.durationP25).toBeLessThanOrEqual(predAuto.durationP50);
    expect(predAuto.durationP50).toBeLessThanOrEqual(predAuto.durationP75);
    expect(predAuto.effectiveDurationMinutes).toBeCloseTo(predAuto.durationP50, 4);

    // Laning predictions sum cleanly to 100% per lane
    expect(predAuto.lanes).toHaveLength(3);
    for (const lane of predAuto.lanes) {
      expect(lane.radiantPct + lane.evenPct + lane.direPct).toBe(100);
      expect(lane.radiantProb + lane.evenProb + lane.direProb).toBeCloseTo(1, 4);
    }
    expect(Number.isFinite(predAuto.goldLead10m)).toBe(true);
    expect(Number.isFinite(predAuto.xpLead10m)).toBe(true);

    // 10 hero predictions with valid skills, talents, items, combat & economy
    expect(predAuto.heroes).toHaveLength(10);
    for (const heroPred of predAuto.heroes) {
      expect(heroPred.skills).toHaveLength(18);
      expect(heroPred.skills.every((s) => s.kind === "ability" || s.kind === "attribute")).toBe(true);
      expect(heroPred.talents).toHaveLength(4);
      expect(heroPred.items.length).toBeGreaterThan(0);
      expect(heroPred.items.length).toBeLessThanOrEqual(modelConfig.max_item_len - 1);
      expect(heroPred.economy.gpm.low).toBeLessThanOrEqual(heroPred.economy.gpm.mid);
      expect(heroPred.economy.gpm.mid).toBeLessThanOrEqual(heroPred.economy.gpm.high);
      expect(heroPred.economy.csTotal.low).toBeLessThanOrEqual(heroPred.economy.csTotal.high);
      expect(heroPred.combat.heroDamage.dpm).toBeGreaterThanOrEqual(0);
      for (const step of heroPred.skills) {
        if (step.abilityId !== null) {
          const ab = vocab.abilities.by_id[String(step.abilityId)];
          expect(ab).toBeDefined();
          expect(NON_LEVELABLE_ABILITY_NAMES.has(ab!.name)).toBe(false);
        }
      }
      if (heroPred.hero.id !== 74) {
        const abilitySteps = heroPred.skills.filter((s) => s.kind === "ability");
        expect(abilitySteps.every((s) => ["Q", "W", "E", "R"].includes(s.shortTag))).toBe(true);
        expect(abilitySteps.every((s) => s.isUltimate === (s.shortTag === "R"))).toBe(true);
      }
    }

    // Team shares across each 5-hero side sum to ~1.0 AND rounded integer combat shares sum to exact 100%.
    const roundedShares = computeCombatSharePercentages(predAuto.heroes);
    for (const teamSlice of [predAuto.heroes.slice(0, 5), predAuto.heroes.slice(5, 10)]) {
      const heroDmgSum = teamSlice.reduce((s, h) => s + h.combat.heroDamage.teamShare, 0);
      const towerDmgSum = teamSlice.reduce((s, h) => s + h.combat.towerDamage.teamShare, 0);
      const takenSum = teamSlice.reduce((s, h) => s + h.combat.damageTaken.teamShare, 0);
      expect(heroDmgSum).toBeCloseTo(1.0, 2);
      expect(towerDmgSum).toBeCloseTo(1.0, 2);
      expect(takenSum).toBeCloseTo(1.0, 2);

      const sumMetric = (key: "heroDamage" | "towerDamage" | "damageTaken" | "healing") =>
        teamSlice.reduce((acc, h) => acc + (roundedShares.get(h.slotIdx)?.[key] ?? 0), 0);
      expect(sumMetric("heroDamage")).toBe(100);
      expect(sumMetric("towerDamage")).toBe(100);
      expect(sumMetric("damageTaken")).toBe(100);
      expect(sumMetric("healing")).toBe(100);
    }

    // Copy build formatter produces clean human-readable build text.
    const buildCopy = formatHeroBuildText(predAuto.heroes[0]!);
    expect(buildCopy).toContain(predAuto.heroes[0]!.hero.display_name);
    expect(buildCopy).toContain("Items:");
    expect(buildCopy).toContain("Skills (1–18):");
    expect(buildCopy).toContain("Talents:");

    // Batched last-pick & replacement suggestions on real ONNX encoder.
    const nineSlotDraft = assignHeroToSlot(slots, 9, null);
    const direLastPicks = await suggestHeroesForSlot(bundle, nineSlotDraft, 9, 6, 0);
    expect(direLastPicks).toHaveLength(6);
    const taken9 = new Set(nineSlotDraft.map((s) => s.heroId).filter((id): id is number => id !== null));
    for (let i = 0; i < direLastPicks.length; i++) {
      const s = direLastPicks[i]!;
      expect(taken9.has(s.hero.id)).toBe(false);
      expect(s.winProb).toBeGreaterThan(0);
      expect(s.winProb).toBeLessThan(1);
      expect(Number.isFinite(s.deltaProb)).toBe(true);
      if (i > 0) {
        expect(direLastPicks[i - 1]!.winProb).toBeGreaterThanOrEqual(s.winProb);
      }
    }

    // Slot-replacement suggestions on 10/10 draft exclude current slot hero and compare against it.
    const radReplacePicks = await suggestHeroesForSlot(bundle, slots, 0, 6, 0);
    expect(radReplacePicks).toHaveLength(6);
    expect(radReplacePicks.some((s) => s.hero.id === slots[0]!.heroId)).toBe(false);
    // Spot check top suggestion matches single-draft predictDraft Radiant winProb closely.
    const topReplacedSlots = assignHeroToSlot(slots, 0, radReplacePicks[0]!.hero.id);
    const singleCheck = await predictDraft(bundle, topReplacedSlots, 0);
    expect(radReplacePicks[0]!.winProb).toBeCloseTo(singleCheck.radiantWinProb, 4);

    // Switching pace to Late 50m preserves Stage 1 outputs identically and sets effective duration to 50m
    const predLate = await predictDraft(bundle, slots, 50);
    expect(predLate.matchPaceMinutes).toBe(50);
    expect(predLate.effectiveDurationMinutes).toBe(50);
    expect(predLate.radiantWinProb).toBeCloseTo(predAuto.radiantWinProb, 6);
    expect(predLate.durationP50).toBeCloseTo(predAuto.durationP50, 6);
    expect(predLate.goldLead10m).toBeCloseTo(predAuto.goldLead10m, 4);
    expect(predLate.xpLead10m).toBeCloseTo(predAuto.xpLead10m, 4);
    for (let i = 0; i < 3; i++) {
      expect(predLate.lanes[i]!.radiantProb).toBeCloseTo(predAuto.lanes[i]!.radiantProb, 5);
    }
    expect(predLate.heroes[0]!.economy.csTotal.mid).toBeGreaterThanOrEqual(
      predAuto.heroes[0]!.economy.csTotal.mid,
    );

    expect(modelConfig.encoder_arch_version).toBe(5);
    expect(modelConfig.eos_stop_prob_by_pos).toHaveLength(5);
    expect(modelConfig.model_summary?.total_matches).toBeGreaterThan(0);

    // LRU caches reuse predictions and suggestions on repeat calls without re-running sessions.
    const encRunSpy = vi.spyOn(encoderSession, "run");
    const decRunSpy = vi.spyOn(decoderSession, "run");

    const cachedAuto = await predictDraft(bundle, slots, 0);
    expect(cachedAuto).toBe(predAuto);
    expect(encRunSpy).not.toHaveBeenCalled();
    expect(decRunSpy).not.toHaveBeenCalled();

    // Cancelled forecast throws ForecastCancelledError immediately without running sessions.
    await expect(predictDraft(bundle, slots, 35, () => true)).rejects.toBeInstanceOf(
      ForecastCancelledError,
    );
    expect(encRunSpy).not.toHaveBeenCalled();

    // Repeat suggestion query hits suggestion LRU cache; fresh query fetches only ["win_prob"].
    const cachedSuggestions = await suggestHeroesForSlot(bundle, nineSlotDraft, 9, 6, 0);
    expect(cachedSuggestions).toEqual(direLastPicks);
    expect(encRunSpy).not.toHaveBeenCalled();

    const slot4Suggestions = await suggestHeroesForSlot(bundle, slots, 4, 6, 0);
    expect(slot4Suggestions).toHaveLength(6);
    expect(encRunSpy).toHaveBeenCalledTimes(1);
    expect(encRunSpy.mock.calls[0]?.[1]).toEqual(["win_prob"]);

    clearInferenceCaches();
    await Promise.all([encoderSession.release(), decoderSession.release()]);
  });

  it("formats model info summary cleanly with and without optional model_summary", () => {
    const vocab = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "vocab.json"), "utf8")) as VocabJson;
    const modelConfig = JSON.parse(
      fs.readFileSync(path.join(MODELS_DIR, "model_config.json"), "utf8"),
    ) as ModelConfigJson;

    const fullView = buildModelInfoViewData(vocab, modelConfig);
    expect(fullView.patchName).toBe(modelConfig.game_version_name);
    const summary = modelConfig.model_summary!;
    expect(fullView.overviewTiles.map((t) => t.value)).toContain(
      summary.total_matches!.toLocaleString("en-US"),
    );
    expect(fullView.overviewTiles.some((t) => t.label === "Browser Footprint")).toBe(false);
    expect(fullView.validationCaption).toContain("Tested on");
    expect(fullView.validationCaption).not.toContain("holdout");
    expect(fullView.accuracyTiles.length).toBeGreaterThanOrEqual(5);
    expect(
      fullView.overviewTiles.concat(fullView.accuracyTiles).every(
        (t) => !t.value.includes("NaN") && (!t.sub || !t.sub.includes("NaN")),
      ),
    ).toBe(true);

    const minimalView = buildModelInfoViewData(vocab, {
      ...modelConfig,
      model_summary: undefined,
    });
    expect(minimalView.patchName).toBe(vocab.game_version_name);
    expect(minimalView.overviewTiles.some((t) => t.value.includes("heroes"))).toBe(true);
    expect(minimalView.accuracyTiles).toHaveLength(0);
  });

  it("partitions boots cleanly and computes per-ability picked levels and rank caps", () => {
    expect(isBootItemShortName("power_treads")).toBe(true);
    expect(isBootItemShortName("guardian_greaves")).toBe(true);
    expect(isBootItemShortName("black_king_bar")).toBe(false);
    expect(formatTimingShort(6.4)).toBe("6m");
    expect(formatTimingShort(16.6)).toBe("17m");

    const { bootItem, coreItems } = splitBootsAndCoreItems([
      {
        itemToken: 10,
        itemId: 180,
        shortName: "arcane_boots",
        displayName: "Arcane Boots",
        cost: 1500,
        img: null,
        expectedMinute: 6.2,
      },
      {
        itemToken: 11,
        itemId: 1,
        shortName: "blink",
        displayName: "Blink Dagger",
        cost: 2250,
        img: null,
        expectedMinute: 12.8,
      },
      {
        itemToken: 12,
        itemId: 231,
        shortName: "guardian_greaves",
        displayName: "Guardian Greaves",
        cost: 4450,
        img: null,
        expectedMinute: 23.4,
      },
    ]);
    expect(bootItem?.shortName).toBe("arcane_boots");
    expect(coreItems.map((i) => i.shortName)).toEqual(["blink", "guardian_greaves"]);

    const hero = makeStandardHero();
    const abilities = makeAbilitiesMap();
    const entries = getLevelableSkillEntries(hero, abilities);
    const numClasses = 16;
    const logits = new Float32Array(18 * numClasses).fill(-2);
    for (let lvl = 0; lvl < 18; lvl++) {
      logits[lvl * numClasses + 3] = 10;
      logits[lvl * numClasses + 0] = 8;
      logits[lvl * numClasses + 1] = 6;
      logits[lvl * numClasses + 2] = 4;
      logits[lvl * numClasses + 14] = 9;
      logits[lvl * numClasses + 15] = 1;
    }
    const steps = decodeSkillBuild1To18(hero, logits, 0, numClasses, 14, 15, abilities);
    const qLevels = getAbilityPickedLevels(entries[0]!, entries, steps);
    const rLevels = getAbilityPickedLevels(entries[3]!, entries, steps);
    expect(qLevels).toHaveLength(4);
    expect(rLevels).toEqual([6, 12, 18]);
    expect(getMaxAbilityRanks(hero.id, entries[0]!, qLevels.length)).toBe(4);
    expect(getMaxAbilityRanks(hero.id, entries[3]!, rLevels.length)).toBe(3);

    // Invoker (id=74) orbs scale to rank 8; Meepo (id=82) ult checkpoints are [2, 10, 17].
    const invokerOrbEntry = {
      abilityId: 5370,
      origSlotIdx: 0,
      ability: undefined,
      shortTag: "Q",
      isUltimate: false,
      colorKey: "q" as const,
    };
    expect(getMaxAbilityRanks(74, invokerOrbEntry, 4)).toBe(8);
    expect(Array.from(getUltCheckpointsForHero(82))).toEqual([2, 10, 17]);
    expect(Array.from(getUltCheckpointsForHero(74))).toEqual([]);
    expect(Array.from(getUltCheckpointsForHero(2))).toEqual([6, 12, 18]);
  });
});
