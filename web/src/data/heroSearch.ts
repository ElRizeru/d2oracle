import type { HeroMeta } from "../types/oracle";

const HERO_SEARCH_ALIASES: Readonly<Record<string, readonly string[]>> = {
  ancient_apparition: ["aa"],
  antimage: ["am", "magina"],
  arc_warden: ["aw"],
  bex: ["bex and bogg"],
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
  earthshaker: ["es"],
  elder_titan: ["et"],
  ember_spirit: ["es"],
  faceless_void: ["fv"],
  furion: ["np"],
  keeper_of_the_light: ["kotl"],
  legion_commander: ["lc"],
  life_stealer: ["ls", "naix"],
  lone_druid: ["ld"],
  monkey_king: ["mk"],
  night_stalker: ["ns"],
  obsidian_destroyer: ["od"],
  phantom_assassin: ["pa"],
  phantom_lancer: ["pl"],
  primal_beast: ["pb"],
  queenofpain: ["qop"],
  rattletrap: ["cw"],
  sand_king: ["sk"],
  shadow_demon: ["sd"],
  shadow_shaman: ["ss", "rhasta"],
  nevermore: ["sf"],
  skeleton_king: ["wk"],
  skywrath_mage: ["swm"],
  spirit_breaker: ["sb", "bara"],
  storm_spirit: ["ss"],
  templar_assassin: ["ta"],
  terrorblade: ["tb"],
  troll_warlord: ["tw"],
  vengefulspirit: ["vs"],
  void_spirit: ["vs"],
  windrunner: ["wr"],
  winter_wyvern: ["ww"],
  witch_doctor: ["wd"],
};

export function normalizeHeroSearchText(input: string): string {
  return input
    .toLowerCase()
    .replace(/['’`.]/g, "")
    .replace(/[-_]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function scoreHeroQuery(hero: HeroMeta, rawQuery: string): number {
  const q = normalizeHeroSearchText(rawQuery);
  if (!q) {
    return 1;
  }

  const displayNorm = normalizeHeroSearchText(hero.display_name);
  const shortNorm = normalizeHeroSearchText(hero.short_name);
  const qCompact = q.replace(/\s+/g, "");
  const displayCompact = displayNorm.replace(/\s+/g, "");

  let best = 0;

  if (displayNorm === q) {
    best = 1050;
  } else if (qCompact.length >= 2 && displayCompact === qCompact) {
    best = 1000;
  }

  const aliases = HERO_SEARCH_ALIASES[hero.short_name];
  if (aliases) {
    for (const alias of aliases) {
      if (alias === q) {
        best = Math.max(best, 1000);
      } else if (q.length >= 3 && alias.startsWith(q)) {
        best = Math.max(best, 750);
      }
    }
  }

  if (displayNorm.startsWith(q)) {
    best = Math.max(best, 850);
  } else if (displayNorm.includes(` ${q}`)) {
    best = Math.max(best, 600);
  } else if (
    shortNorm.startsWith(q) ||
    (qCompact.length >= 2 && displayCompact.startsWith(qCompact))
  ) {
    best = Math.max(best, 400);
  } else if (displayNorm.includes(q)) {
    best = Math.max(best, 200);
  } else if (qCompact.length >= 2 && displayCompact.includes(qCompact)) {
    best = Math.max(best, 150);
  } else if (shortNorm.includes(q)) {
    best = Math.max(best, 100);
  }

  return best;
}

export function matchesHeroQuery(hero: HeroMeta, rawQuery: string): boolean {
  return scoreHeroQuery(hero, rawQuery) > 0;
}
