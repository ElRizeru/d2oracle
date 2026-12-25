import { HERO_ROLE_PRIORS } from "./heroRolePriors";
import type { DraftSlot, HeroMeta, MatchPaceOption, RolePosition } from "../types/oracle";

const POSITIONS: readonly RolePosition[] = [1, 2, 3, 4, 5];
const MIN_ROLE_PRIOR_SHARE = 150;
const UNKNOWN_HERO_ROLE_SHARE = 200;
const URI_SCHEME_RE = /^[a-z][a-z0-9+.-]*:/i;

export const ROLE_NAMES: Record<RolePosition, { full: string; short: string }> = {
  1: { full: "Safe carry", short: "Carry" },
  2: { full: "Mid lane", short: "Mid" },
  3: { full: "Offlane", short: "Offlane" },
  4: { full: "Soft support", short: "Soft supp" },
  5: { full: "Hard support", short: "Hard supp" },
};

export const VALID_MATCH_PACES: readonly MatchPaceOption[] = [0, 25, 35, 50];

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

function pickWeightedHeroForRole(
  heroes: readonly HeroMeta[],
  usedIds: ReadonlySet<number>,
  position: RolePosition,
): HeroMeta | undefined {
  const posIdx = position - 1;
  const weighted: Array<{ hero: HeroMeta; weight: number }> = [];
  let totalWeight = 0;

  for (const hero of heroes) {
    if (usedIds.has(hero.id)) continue;
    const prior = HERO_ROLE_PRIORS[hero.id];
    const share = prior ? (prior[posIdx] ?? 0) : UNKNOWN_HERO_ROLE_SHARE;
    if (share >= MIN_ROLE_PRIOR_SHARE) {
      weighted.push({ hero, weight: share });
      totalWeight += share;
    }
  }

  if (weighted.length === 0) {
    const remaining = heroes.filter((h) => !usedIds.has(h.id));
    if (remaining.length === 0) return undefined;
    return remaining[Math.floor(Math.random() * remaining.length)];
  }

  let threshold = Math.random() * totalWeight;
  for (const entry of weighted) {
    threshold -= entry.weight;
    if (threshold < 0) {
      return entry.hero;
    }
  }
  return weighted[weighted.length - 1]!.hero;
}

export function createRandomDraft(heroes: readonly HeroMeta[]): DraftSlot[] {
  const base = createEmptyDraft();
  if (heroes.length < 10) {
    return base;
  }

  const usedIds = new Set<number>();

  return base.map((slot) => {
    const chosen = pickWeightedHeroForRole(heroes, usedIds, slot.position);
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

export function sanitizeModelUrlParam(
  raw: string | null,
  currentOrigin?: string,
): string | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (
    !trimmed ||
    trimmed.includes("\\") ||
    trimmed.includes("\0") ||
    trimmed.includes("?") ||
    trimmed.includes("#")
  ) {
    return null;
  }
  if (trimmed.startsWith("//") || URI_SCHEME_RE.test(trimmed)) {
    if (/^https?:\/\//i.test(trimmed)) {
      const origin =
        currentOrigin ??
        (typeof window !== "undefined" ? window.location.origin : undefined);
      if (!origin) return null;
      try {
        const parsed = new URL(trimmed);
        if (parsed.origin === origin && !parsed.search && !parsed.hash) {
          parsed.pathname = parsed.pathname.replace(/\/+$/, "") || "/";
          return parsed.toString().replace(/\/+$/, "");
        }
      } catch {
        return null;
      }
    }
    return null;
  }
  return trimmed;
}

export function serializeDraftToSearch(
  slots: readonly DraftSlot[],
  matchPace: MatchPaceOption = 0,
  modelParam?: string | null,
): string {
  const ordered = [...slots].sort((a, b) => a.slotIdx - b.slotIdx);
  const rad = ordered.slice(0, 5).map((s) => (s.heroId ?? 0)).join(",");
  const dire = ordered.slice(5, 10).map((s) => (s.heroId ?? 0)).join(",");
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

  if (seen.size === 0) {
    return null;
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
