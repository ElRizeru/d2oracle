import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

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
import type { HeroMeta, VocabJson } from "../src/types/oracle";

const vocabPath = resolve(__dirname, "../public/models/vocab.json");
const vocab = JSON.parse(readFileSync(vocabPath, "utf8")) as VocabJson;
const allHeroes: HeroMeta[] = Object.values(vocab.heroes.by_id);

describe("draftPresets", () => {
  it("creates valid 10-hero random drafts using HERO_ROLE_PRIORS without duplicates", () => {
    const draft = createRandomDraft(allHeroes);
    expect(draft).toHaveLength(10);
    const heroIds = draft.map((s) => s.heroId).filter((id): id is number => id !== null);
    expect(heroIds).toHaveLength(10);
    expect(new Set(heroIds).size).toBe(10);
    for (const id of heroIds) {
      expect(vocab.heroes.by_id[String(id)]).toBeDefined();
    }
  });

  it("handles unknown/new heroes without crashing in createRandomDraft", () => {
    const synthetic: HeroMeta[] = Array.from({ length: 12 }, (_, idx) => ({
      id: 9000 + idx,
      idx: idx + 1,
      short_name: `new_hero_${idx}`,
      display_name: `New Hero ${idx}`,
      primary_attr: "all",
      attack_type: "Melee",
      roles: [],
      img: null,
      icon: null,
      skill_ability_ids: [],
      talent_tiers: { "10": [], "15": [], "20": [], "25": [] },
    }));
    const draft = createRandomDraft(synthetic);
    expect(new Set(draft.map((s) => s.heroId)).size).toBe(10);
  });

  it("assigns, swaps slots, and swaps sides cleanly", () => {
    let slots = createEmptyDraft();
    slots = assignHeroToSlot(slots, 0, 1);
    slots = assignHeroToSlot(slots, 5, 2);
    // Moving hero 1 to slot 2 clears slot 0
    slots = assignHeroToSlot(slots, 2, 1);
    expect(slots[0]!.heroId).toBeNull();
    expect(slots[2]!.heroId).toBe(1);

    slots = swapSlotHeroes(slots, 2, 5);
    expect(slots[2]!.heroId).toBe(2);
    expect(slots[5]!.heroId).toBe(1);

    const mirrored = swapSides(slots);
    expect(mirrored[0]!.heroId).toBe(1);
    expect(mirrored[7]!.heroId).toBe(2);
  });

  it("serializes unsorted slots in slotIdx order and parses partial/invalid URLs safely", () => {
    const base = createEmptyDraft();
    base[0]!.heroId = 1;
    base[5]!.heroId = 2;
    const reversed = [...base].reverse();
    const search = serializeDraftToSearch(reversed, 50);
    expect(search).toBe("?r=1%2C0%2C0%2C0%2C0&d=2%2C0%2C0%2C0%2C0&pace=50");

    const parsed = parseDraftFromSearch(search, vocab.heroes.by_id);
    expect(parsed).not.toBeNull();
    expect(parsed!.matchPace).toBe(50);
    expect(parsed!.slots[0]!.heroId).toBe(1);
    expect(parsed!.slots[5]!.heroId).toBe(2);

    // All-zero / all-unknown URLs must return null so matchPace is not mutated
    expect(parseDraftFromSearch("?r=0,0,0,0,0&d=0,0,0,0,0&pace=50", vocab.heroes.by_id)).toBeNull();
    expect(
      parseDraftFromSearch("?r=99999,0,0,0,0&d=0,0,0,0,0&pace=25", vocab.heroes.by_id),
    ).toBeNull();

    // Duplicate hero across teams keeps only first occurrence
    const dup = parseDraftFromSearch("?r=1,1,0,0,0&d=1,2,0,0,0", vocab.heroes.by_id);
    expect(dup!.slots[0]!.heroId).toBe(1);
    expect(dup!.slots[1]!.heroId).toBeNull();
    expect(dup!.slots[5]!.heroId).toBeNull();
    expect(dup!.slots[6]!.heroId).toBe(2);
  });

  it("rejects unsafe model URLs including query/hash injections and extended schemes", () => {
    expect(sanitizeModelUrlParam("./models")).toBe("./models");
    expect(sanitizeModelUrlParam("./models?foo=1")).toBeNull();
    expect(sanitizeModelUrlParam("./models#frag")).toBeNull();
    expect(sanitizeModelUrlParam("foo+bar://evil/models")).toBeNull();
    expect(sanitizeModelUrlParam("custom.scheme:models")).toBeNull();
    expect(sanitizeModelUrlParam("javascript:alert(1)")).toBeNull();
    expect(sanitizeModelUrlParam("//evil.example/models")).toBeNull();
    expect(
      sanitizeModelUrlParam("https://elrizeru.github.io/d2oracle/models/", "https://elrizeru.github.io"),
    ).toBe("https://elrizeru.github.io/d2oracle/models");
    expect(
      sanitizeModelUrlParam("https://evil.example/models", "https://elrizeru.github.io"),
    ).toBeNull();
  });
});
