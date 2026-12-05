import type { DraftSlot, HeroMeta, MatchPaceOption, RolePosition } from "../types/oracle";

const POSITIONS: readonly RolePosition[] = [1, 2, 3, 4, 5];

export const ROLE_NAMES: Record<RolePosition, { full: string; short: string }> = {
  1: { full: "Safe carry", short: "Carry" },
  2: { full: "Mid lane", short: "Mid" },
  3: { full: "Offlane", short: "Offlane" },
  4: { full: "Soft support", short: "Soft supp" },
  5: { full: "Hard support", short: "Hard supp" },
};

export const VALID_MATCH_PACES: readonly MatchPaceOption[] = [0, 25, 35, 50];

/**
 * Typical Immortal-meta role pools used by `createRandomDraft` so generated
 * drafts look like realistic Dota 2 lineups rather than 5 hard supports vs 5 carries.
 */
const ROLE_HERO_POOLS: Readonly<Record<RolePosition, ReadonlySet<string>>> = {
  1: new Set([
    "alchemist",
    "antimage",
    "bloodseeker",
    "chaos_knight",
    "clinkz",
    "dragon_knight",
    "drow_ranger",
    "faceless_void",
    "gyrocopter",
    "juggernaut",
    "kez",
    "life_stealer",
    "lina",
    "lone_druid",
    "luna",
    "medusa",
    "monkey_king",
    "morphling",
    "muerta",
    "naga_siren",
    "nevermore",
    "phantom_assassin",
    "phantom_lancer",
    "razor",
    "riki",
    "skeleton_king",
    "slark",
    "sniper",
    "spectre",
    "sven",
    "templar_assassin",
    "terrorblade",
    "troll_warlord",
    "ursa",
    "weaver",
    "windrunner",
  ]),
  2: new Set([
    "arc_warden",
    "batrider",
    "broodmother",
    "death_prophet",
    "dragon_knight",
    "earth_spirit",
    "ember_spirit",
    "huskar",
    "invoker",
    "kez",
    "kunkka",
    "leshrac",
    "lina",
    "lone_druid",
    "meepo",
    "monkey_king",
    "necrolyte",
    "nevermore",
    "obsidian_destroyer",
    "pangolier",
    "primal_beast",
    "puck",
    "pugna",
    "queenofpain",
    "razor",
    "sniper",
    "storm_spirit",
    "templar_assassin",
    "tiny",
    "viper",
    "visage",
    "void_spirit",
    "windrunner",
    "zuus",
  ]),
  3: new Set([
    "abaddon",
    "abyssal_underlord",
    "axe",
    "beastmaster",
    "brewmaster",
    "bristleback",
    "centaur",
    "dark_seer",
    "dawnbreaker",
    "death_prophet",
    "doom_bringer",
    "dragon_knight",
    "enigma",
    "kunkka",
    "largo",
    "legion_commander",
    "lycan",
    "magnataur",
    "mars",
    "necrolyte",
    "night_stalker",
    "omniknight",
    "pangolier",
    "primal_beast",
    "pudge",
    "razor",
    "sand_king",
    "shredder",
    "slardar",
    "spirit_breaker",
    "tidehunter",
    "viper",
    "visage",
  ]),
  4: new Set([
    "batrider",
    "bounty_hunter",
    "dark_willow",
    "earth_spirit",
    "earthshaker",
    "elder_titan",
    "grimstroke",
    "hoodwink",
    "invoker",
    "keeper_of_the_light",
    "lion",
    "marci",
    "mirana",
    "muerta",
    "nyx_assassin",
    "phoenix",
    "pudge",
    "pugna",
    "rattletrap",
    "ringmaster",
    "rubick",
    "shadow_demon",
    "shadow_shaman",
    "skywrath_mage",
    "snapfire",
    "spirit_breaker",
    "techies",
    "tiny",
    "tusk",
    "venomancer",
    "weaver",
    "windrunner",
    "winter_wyvern",
    "zuus",
  ]),
  5: new Set([
    "abaddon",
    "ancient_apparition",
    "bane",
    "chen",
    "crystal_maiden",
    "dazzle",
    "disruptor",
    "elder_titan",
    "enchantress",
    "furion",
    "grimstroke",
    "jakiro",
    "lich",
    "lion",
    "ogre_magi",
    "omniknight",
    "oracle",
    "phoenix",
    "pugna",
    "rattletrap",
    "ringmaster",
    "shadow_demon",
    "shadow_shaman",
    "silencer",
    "snapfire",
    "tinker",
    "treant",
    "undying",
    "vengefulspirit",
    "venomancer",
    "warlock",
    "winter_wyvern",
    "wisp",
    "witch_doctor",
  ]),
};

export function createEmptyDraft(): DraftSlot[] {
  const slots: DraftSlot[] = [];
  for (let i = 0; i < 5; i++) {
    slots.push({ slotIdx: i, side: "radiant", position: POSITIONS[i]!, heroId: null });
  }
  for (let i = 0; i < 5; i++) {
    slots.push({ slotIdx: 5 + i, side: "dire", position: POSITIONS[i]!, heroId: null });
  }
  return slots;
}

export function assignHeroToSlot(
  slots: readonly DraftSlot[],
  targetSlotIdx: number,
  heroId: number | null,
): DraftSlot[] {
  return slots.map((slot) => {
    if (slot.slotIdx === targetSlotIdx) {
      return { ...slot, heroId };
    }
    // Enforce uniqueness: move hero cleanly if selected in another slot.
    if (heroId !== null && slot.heroId === heroId) {
      return { ...slot, heroId: null };
    }
    return slot;
  });
}

export function swapSlotHeroes(
  slots: readonly DraftSlot[],
  slotA: number,
  slotB: number,
): DraftSlot[] {
  if (slotA === slotB) {
    return [...slots];
  }
  const a = slots.find((s) => s.slotIdx === slotA);
  const b = slots.find((s) => s.slotIdx === slotB);
  if (!a || !b) {
    return [...slots];
  }
  return slots.map((slot) => {
    if (slot.slotIdx === slotA) {
      return { ...slot, heroId: b.heroId };
    }
    if (slot.slotIdx === slotB) {
      return { ...slot, heroId: a.heroId };
    }
    return slot;
  });
}

/**
 * Mirror Radiant (slots 0..4) and Dire (slots 5..9) while keeping each role position intact.
 */
export function swapSides(slots: readonly DraftSlot[]): DraftSlot[] {
  if (slots.length !== 10) {
    return [...slots];
  }
  const byIdx = new Map(slots.map((s) => [s.slotIdx, s]));
  return slots.map((slot) => {
    const mirrorIdx = slot.slotIdx < 5 ? slot.slotIdx + 5 : slot.slotIdx - 5;
    const mirrorSlot = byIdx.get(mirrorIdx);
    return {
      ...slot,
      heroId: mirrorSlot ? mirrorSlot.heroId : slot.heroId,
    };
  });
}

function pickRandomFromPool<T>(items: readonly T[]): T | undefined {
  if (items.length === 0) return undefined;
  return items[Math.floor(Math.random() * items.length)];
}

export function createRandomDraft(heroes: readonly HeroMeta[]): DraftSlot[] {
  const base = createEmptyDraft();
  if (heroes.length < 10) {
    return base;
  }

  const usedIds = new Set<number>();

  // Sample role-plausible heroes per position across both sides, falling back to any unused hero.
  return base.map((slot) => {
    const roleSet = ROLE_HERO_POOLS[slot.position];
    const roleCandidates = heroes.filter(
      (h) => !usedIds.has(h.id) && roleSet.has(h.short_name),
    );
    const fallbackCandidates =
      roleCandidates.length > 0
        ? roleCandidates
        : heroes.filter((h) => !usedIds.has(h.id));
    const chosen = pickRandomFromPool(fallbackCandidates);
    if (!chosen) {
      return slot;
    }
    usedIds.add(chosen.id);
    return {
      ...slot,
      heroId: chosen.id,
    };
  });
}

/**
 * Restrict optional `?model=` query param to relative paths or same-origin URLs
 * so untrusted links cannot redirect model fetches to arbitrary external hosts.
 */
export function sanitizeModelUrlParam(
  raw: string | null,
  currentOrigin?: string,
): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.startsWith("//") || /^[a-z]+:/i.test(trimmed)) {
    // Allow explicit http(s) ONLY if same-origin
    if (/^https?:\/\//i.test(trimmed)) {
      const origin =
        currentOrigin ??
        (typeof window !== "undefined" ? window.location.origin : undefined);
      if (!origin) return null;
      try {
        const parsed = new URL(trimmed);
        if (parsed.origin === origin) {
          return parsed.toString().replace(/\/+$/, "");
        }
      } catch {
        return null;
      }
    }
    return null;
  }
  // Safe relative path (e.g., "./models", "models/v5", "/models")
  if (trimmed.includes("\\") || trimmed.includes("\0")) {
    return null;
  }
  return trimmed;
}

export function serializeDraftToSearch(
  slots: readonly DraftSlot[],
  matchPace: MatchPaceOption = 0,
  modelParam?: string | null,
): string {
  const rad = slots.slice(0, 5).map((s) => (s.heroId ?? 0)).join(",");
  const dire = slots.slice(5, 10).map((s) => (s.heroId ?? 0)).join(",");
  const params = new URLSearchParams();
  params.set("r", rad);
  params.set("d", dire);
  if (matchPace !== 0) {
    params.set("pace", String(matchPace));
  }
  if (modelParam) {
    params.set("model", modelParam);
  }
  return `?${params.toString()}`;
}

export function parseDraftFromSearch(
  search: string,
  heroesById: Record<string, HeroMeta>,
): { slots: DraftSlot[]; matchPace: MatchPaceOption } | null {
  const params = new URLSearchParams(search);
  const rRaw = params.get("r");
  const dRaw = params.get("d");
  if (!rRaw || !dRaw) {
    return null;
  }
  const rIds = rRaw.split(",").map((x) => Number.parseInt(x, 10));
  const dIds = dRaw.split(",").map((x) => Number.parseInt(x, 10));
  if (rIds.length !== 5 || dIds.length !== 5) {
    return null;
  }
  const combined = [...rIds, ...dIds];
  const seen = new Set<number>();
  const base = createEmptyDraft();
  for (let i = 0; i < 10; i++) {
    const hid = combined[i] ?? 0;
    if (Number.isFinite(hid) && hid > 0 && heroesById[String(hid)] && !seen.has(hid)) {
      seen.add(hid);
      base[i] = { ...base[i]!, heroId: hid };
    }
  }

  const paceRaw = Number.parseInt(params.get("pace") ?? "0", 10);
  const matchPace: MatchPaceOption = VALID_MATCH_PACES.includes(paceRaw as MatchPaceOption)
    ? (paceRaw as MatchPaceOption)
    : 0;

  return {
    slots: base,
    matchPace,
  };
}
