import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createEmptyDraft } from "../src/data/draftPresets";
import {
  clearRecentDrafts,
  loadRecentDrafts,
  recentEntryToSlots,
  saveRecentDraft,
} from "../src/data/recentDrafts";
import type { DraftSlot, HeroMeta } from "../src/types/oracle";

function makeHero(id: number): HeroMeta {
  return {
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
  };
}

function makeHeroesById(ids: number[]): Record<string, HeroMeta> {
  return Object.fromEntries(ids.map((id) => [String(id), makeHero(id)]));
}

function makeFilledSlots(ids: number[]): DraftSlot[] {
  return createEmptyDraft().map((slot, idx) => ({
    ...slot,
    heroId: ids[idx] ?? null,
  }));
}

function createMemoryStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear() {
      store.clear();
    },
    getItem(key: string) {
      return store.get(key) ?? null;
    },
    key(index: number) {
      return Array.from(store.keys())[index] ?? null;
    },
    removeItem(key: string) {
      store.delete(key);
    },
    setItem(key: string, value: string) {
      store.set(key, value);
    },
  };
}

describe("recentDrafts", () => {
  let storage: Storage;

  beforeEach(() => {
    storage = createMemoryStorage();
    vi.stubGlobal("window", { localStorage: storage });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("saves, deduplicates (LRU), caps at 5 entries, and restores slots", () => {
    const heroesById = makeHeroesById(Array.from({ length: 20 }, (_, i) => i + 1));

    for (let i = 0; i < 6; i++) {
      const ids = Array.from({ length: 10 }, (_, j) => i + j + 1);
      saveRecentDraft(makeFilledSlots(ids), i % 2 === 0 ? 0 : 35, heroesById, 0.55);
    }

    const loaded = loadRecentDrafts(heroesById);
    expect(loaded).toHaveLength(5);
    expect(loaded[0]!.radiantIds).toEqual([6, 7, 8, 9, 10]);

    // Re-saving an existing signature moves it to front without duplicating
    const dupIds = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    saveRecentDraft(makeFilledSlots(dupIds), 50, heroesById, 0.62);
    const deduped = loadRecentDrafts(heroesById);
    expect(deduped).toHaveLength(5);
    expect(deduped[0]!.radiantIds).toEqual([2, 3, 4, 5, 6]);
    expect(deduped[0]!.matchPace).toBe(50);
    expect(deduped[0]!.radiantWinProb).toBe(0.62);

    const restored = recentEntryToSlots(deduped[0]!);
    expect(restored.map((s) => s.heroId)).toEqual(dupIds);
  });

  it("filters corrupt JSON, duplicate hero IDs, removed heroes, and invalid pace/winProb", () => {
    const heroesById = makeHeroesById([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);

    storage.setItem("d2oracle-recent-drafts-v1", "{bad json");
    expect(loadRecentDrafts(heroesById)).toEqual([]);

    storage.setItem(
      "d2oracle-recent-drafts-v1",
      JSON.stringify([
        // Duplicate hero across teams
        {
          id: "dup",
          radiantIds: [1, 2, 3, 4, 5],
          direIds: [5, 6, 7, 8, 9],
          matchPace: 0,
          savedAt: 1,
        },
        // Removed hero 99
        {
          id: "missing",
          radiantIds: [1, 2, 3, 4, 99],
          direIds: [6, 7, 8, 9, 10],
          matchPace: 0,
          savedAt: 2,
        },
        // Invalid pace
        {
          id: "bad-pace",
          radiantIds: [1, 2, 3, 4, 5],
          direIds: [6, 7, 8, 9, 10],
          matchPace: 42,
          savedAt: 3,
        },
        // Invalid radiantWinProb
        {
          id: "bad-prob",
          radiantIds: [1, 2, 3, 4, 5],
          direIds: [6, 7, 8, 9, 10],
          matchPace: 25,
          savedAt: 4,
          radiantWinProb: 1.5,
        },
        // Valid entry
        {
          id: "ok",
          radiantIds: [1, 2, 3, 4, 5],
          direIds: [6, 7, 8, 9, 10],
          matchPace: 25,
          savedAt: 5,
          radiantWinProb: 0.48,
        },
      ]),
    );

    const valid = loadRecentDrafts(heroesById);
    expect(valid).toHaveLength(1);
    expect(valid[0]!.id).toBe("ok");
  });

  it("handles QuotaExceededError and clearRecentDrafts safely", () => {
    const heroesById = makeHeroesById([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    vi.spyOn(storage, "setItem").mockImplementation(() => {
      throw new DOMException("Quota exceeded", "QuotaExceededError");
    });

    const updated = saveRecentDraft(
      makeFilledSlots([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
      0,
      heroesById,
      0.5,
    );
    expect(updated).toHaveLength(1);

    clearRecentDrafts();
    expect(loadRecentDrafts(heroesById)).toEqual([]);
  });
});
