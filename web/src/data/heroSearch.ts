import type { HeroMeta } from "../types/oracle";

/**
 * Common Dota 2 community abbreviations and legacy names keyed by hero `short_name`.
 */
export const HERO_SEARCH_ALIASES: Readonly<Record<string, readonly string[]>> = {
  ancient_apparition: ["aa"],
  antimage: ["am", "magina"],
  arc_warden: ["aw"],
  bloodseeker: ["bs"],
  bounty_hunter: ["bh"],
  bristleback: ["bb"],
  chaos_knight: ["ck"],
  crystal_maiden: ["cm"],
  dark_seer: ["ds"],
  dark_willow: ["dw"],
  death_prophet: ["dp"],
  dragon_knight: ["dk"],
  drow_ranger: ["dr"],
  earth_spirit: ["es"],
  earthshaker: ["es", "shaker"],
  elder_titan: ["et"],
  ember_spirit: ["es", "ember"],
  faceless_void: ["fv", "void"],
  furion: ["np", "prophet", "furion"],
  keeper_of_the_light: ["kotl"],
  legion_commander: ["lc"],
  life_stealer: ["ls", "naix"],
  lone_druid: ["ld"],
  monkey_king: ["mk"],
  naga_siren: ["naga"],
  night_stalker: ["ns"],
  nyx_assassin: ["nyx"],
  obsidian_destroyer: ["od", "outworld"],
  ogre_magi: ["ogre"],
  phantom_assassin: ["pa"],
  phantom_lancer: ["pl"],
  primal_beast: ["pb"],
  queenofpain: ["qop"],
  rattletrap: ["cw", "clock"],
  sand_king: ["sk"],
  shadow_demon: ["sd"],
  shadow_shaman: ["ss", "rhasta"],
  nevermore: ["sf", "fiend"],
  shredder: ["timber"],
  skeleton_king: ["wk", "sk", "wraith"],
  skywrath_mage: ["swm", "sky"],
  spirit_breaker: ["sb", "bara"],
  storm_spirit: ["ss", "storm"],
  templar_assassin: ["ta"],
  terrorblade: ["tb"],
  troll_warlord: ["tw", "troll"],
  vengefulspirit: ["vs", "venge"],
  void_spirit: ["vs"],
  windrunner: ["wr", "wind"],
  winter_wyvern: ["ww"],
  wisp: ["io"],
  witch_doctor: ["wd"],
  zuus: ["zeus"],
};

/**
 * Normalize user search input or hero names by lowercasing, stripping apostrophes/periods,
 * folding hyphens/underscores into spaces, and collapsing whitespace.
 */
export function normalizeHeroSearchText(input: string): string {
  return input
    .toLowerCase()
    .replace(/['’`.]/g, "")
    .replace(/[-_]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function matchesHeroQuery(hero: HeroMeta, rawQuery: string): boolean {
  const q = normalizeHeroSearchText(rawQuery);
  if (!q) {
    return true;
  }

  const displayNorm = normalizeHeroSearchText(hero.display_name);
  if (displayNorm.includes(q)) {
    return true;
  }

  const shortNorm = normalizeHeroSearchText(hero.short_name);
  if (shortNorm.includes(q)) {
    return true;
  }

  const qCompact = q.replace(/\s+/g, "");
  if (qCompact.length >= 2 && displayNorm.replace(/\s+/g, "").includes(qCompact)) {
    return true;
  }

  const aliases = HERO_SEARCH_ALIASES[hero.short_name];
  if (aliases) {
    for (const alias of aliases) {
      if (alias === q || (q.length >= 3 && alias.startsWith(q))) {
        return true;
      }
    }
  }

  return false;
}
