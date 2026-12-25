import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { matchesHeroQuery, scoreHeroQuery } from "../src/data/heroSearch";
import type { HeroMeta, VocabJson } from "../src/types/oracle";

const vocabPath = resolve(__dirname, "../public/models/vocab.json");
const vocab = JSON.parse(readFileSync(vocabPath, "utf8")) as VocabJson;
const allHeroes: HeroMeta[] = Object.values(vocab.heroes.by_id);

function pickTopHero(query: string): HeroMeta | undefined {
  return [...allHeroes]
    .filter((h) => matchesHeroQuery(h, query))
    .sort((a, b) => {
      const diff = scoreHeroQuery(b, query) - scoreHeroQuery(a, query);
      if (diff !== 0) return diff;
      return a.display_name.localeCompare(b.display_name);
    })[0];
}

describe("heroSearch relevance ranking", () => {
  it("ranks all 15 standard short aliases ahead of incidental substring matches", () => {
    const expectedTop: Array<[string, string[]]> = [
      ["io", ["Io"]],
      ["ta", ["Templar Assassin"]],
      ["od", ["Outworld Destroyer"]],
      ["lc", ["Legion Commander"]],
      ["ck", ["Chaos Knight"]],
      ["tb", ["Terrorblade"]],
      ["sk", ["Sand King"]],
      ["ss", ["Shadow Shaman", "Storm Spirit"]],
      ["wd", ["Witch Doctor"]],
      ["et", ["Elder Titan"]],
      ["ds", ["Dark Seer"]],
      ["dw", ["Dark Willow"]],
      ["ld", ["Lone Druid"]],
      ["wr", ["Windranger"]],
      ["dr", ["Drow Ranger"]],
    ];

    for (const [query, validTopNames] of expectedTop) {
      const top = pickTopHero(query);
      expect(top, `expected match for "${query}"`).toBeDefined();
      expect(validTopNames, `query "${query}" picked "${top?.display_name}"`).toContain(
        top!.display_name,
      );
    }
  });

  it("ranks exact hero names above prefix and substring matches", () => {
    expect(pickTopHero("Axe")?.display_name).toBe("Axe");
    expect(pickTopHero("anti mage")?.display_name).toBe("Anti-Mage");
    expect(pickTopHero("qop")?.display_name).toBe("Queen of Pain");
    expect(pickTopHero("np")?.display_name).toBe("Nature's Prophet");
    expect(pickTopHero("am")?.display_name).toBe("Anti-Mage");
  });

  it("matches every hero on empty query and rejects unrelated queries", () => {
    expect(allHeroes.every((h) => matchesHeroQuery(h, "   "))).toBe(true);
    expect(pickTopHero("zzzznotahero")).toBeUndefined();
  });
});
