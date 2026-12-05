import { useEffect, useMemo, useRef, useState } from "react";
import { Loader2, Search, Sparkles, X } from "lucide-react";

import { ROLE_NAMES } from "../data/draftPresets";
import { matchesHeroQuery } from "../data/heroSearch";
import type { DraftSlot, HeroMeta, HeroSuggestion } from "../types/oracle";
import { AttributeIcon } from "./DotaIcons";
import { HeroPortraitImg } from "./HeroPortraitImg";

interface HeroPickerModalProps {
  isOpen: boolean;
  targetSlot: DraftSlot | null;
  heroes: readonly HeroMeta[];
  allSlots: readonly DraftSlot[];
  suggestions?: readonly HeroSuggestion[];
  loadingSuggestions?: boolean;
  onSelectHero: (heroId: number) => void;
  onClose: () => void;
}

const ATTR_FILTERS: ReadonlyArray<{ key: string; label: string; attrIcon?: string }> = [
  { key: "all_filter", label: "All attributes" },
  { key: "str", label: "Strength", attrIcon: "str" },
  { key: "agi", label: "Agility", attrIcon: "agi" },
  { key: "int", label: "Intelligence", attrIcon: "int" },
  { key: "all", label: "Universal", attrIcon: "all" },
];

const ATTR_GROUPS: ReadonlyArray<{
  attr: "str" | "agi" | "int" | "all";
  label: string;
}> = [
  { attr: "str", label: "Strength" },
  { attr: "agi", label: "Agility" },
  { attr: "int", label: "Intelligence" },
  { attr: "all", label: "Universal" },
];

function formatAttrShort(attr: string | null): string {
  if (attr === "str") return "Str";
  if (attr === "agi") return "Agi";
  if (attr === "int") return "Int";
  if (attr === "all") return "Uni";
  return "Hero";
}

function formatWinPct(prob: number): string {
  return `${(Math.min(1, Math.max(0, prob)) * 100).toFixed(1)}%`;
}

function formatDeltaPct(delta: number): string {
  const pct = delta * 100;
  if (Math.abs(pct) < 0.05) {
    return "0.0%";
  }
  return `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`;
}

export function HeroPickerModal({
  isOpen,
  targetSlot,
  heroes,
  allSlots,
  suggestions = [],
  loadingSuggestions = false,
  onSelectHero,
  onClose,
}: HeroPickerModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const [query, setQuery] = useState("");
  const [attrFilter, setAttrFilter] = useState("all_filter");

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (isOpen && !dialog.open) {
      setQuery("");
      setAttrFilter("all_filter");
      dialog.showModal();
      requestAnimationFrame(() => {
        searchRef.current?.focus({ preventScroll: true });
      });
    } else if (!isOpen && dialog.open) {
      dialog.close();
    }
  }, [isOpen]);

  const takenHeroMap = useMemo(() => {
    const map = new Map<number, DraftSlot>();
    for (const s of allSlots) {
      if (s.heroId !== null && s.slotIdx !== targetSlot?.slotIdx) {
        map.set(s.heroId, s);
      }
    }
    return map;
  }, [allSlots, targetSlot]);

  const filteredHeroes = useMemo(() => {
    return heroes.filter((h) => {
      if (attrFilter !== "all_filter" && h.primary_attr !== attrFilter) {
        return false;
      }
      return matchesHeroQuery(h, query);
    });
  }, [heroes, query, attrFilter]);

  const groupedHeroes = useMemo(() => {
    if (attrFilter !== "all_filter") {
      return [];
    }
    const buckets: Record<string, HeroMeta[]> = {
      str: [],
      agi: [],
      int: [],
      all: [],
    };
    for (const hero of filteredHeroes) {
      const key =
        hero.primary_attr === "str" ||
        hero.primary_attr === "agi" ||
        hero.primary_attr === "int" ||
        hero.primary_attr === "all"
          ? hero.primary_attr
          : "all";
      buckets[key]!.push(hero);
    }
    return ATTR_GROUPS.map((g) => ({
      ...g,
      heroes: buckets[g.attr]!,
    })).filter((g) => g.heroes.length > 0);
  }, [filteredHeroes, attrFilter]);

  const visualOrderHeroes = useMemo(() => {
    if (attrFilter === "all_filter") {
      return groupedHeroes.flatMap((g) => g.heroes);
    }
    return filteredHeroes;
  }, [attrFilter, groupedHeroes, filteredHeroes]);

  const firstPickableHero = useMemo(
    () => visualOrderHeroes.find((h) => !takenHeroMap.has(h.id)) ?? null,
    [visualOrderHeroes, takenHeroMap],
  );

  const slotTitle = targetSlot
    ? `Select hero for ${targetSlot.side === "radiant" ? "Radiant" : "Dire"} · ${ROLE_NAMES[targetSlot.position].full}`
    : "Select hero";

  const showAttrMetaInCard = query.trim().length > 0;
  const showSuggestionsStrip =
    query.trim().length === 0 &&
    attrFilter === "all_filter" &&
    (loadingSuggestions || suggestions.length > 0);

  const renderHeroOption = (hero: HeroMeta) => {
    const owner = takenHeroMap.get(hero.id);
    const isCurrent = targetSlot?.heroId === hero.id;
    const isEnterTarget =
      query.trim().length > 0 && firstPickableHero?.id === hero.id;
    const ownerTag = owner
      ? `${owner.side === "radiant" ? "Rad" : "Dir"} · ${ROLE_NAMES[owner.position].short}`
      : null;
    const ownerFullLabel = owner
      ? `${owner.side === "radiant" ? "Radiant" : "Dire"} ${ROLE_NAMES[owner.position].full}`
      : null;

    return (
      <button
        key={hero.id}
        type="button"
        role="option"
        aria-selected={isCurrent}
        disabled={owner !== undefined}
        title={
          ownerFullLabel
            ? `${hero.display_name} is assigned to ${ownerFullLabel}`
            : hero.display_name
        }
        className={`hero-option ${isCurrent ? "is-current" : ""} ${isEnterTarget ? "is-enter-target" : ""} ${owner ? `is-taken-${owner.side}` : ""}`}
        onClick={() => onSelectHero(hero.id)}
      >
        <span className="hero-option__thumb">
          <HeroPortraitImg
            src={hero.img}
            alt={hero.display_name}
            fallbackText={hero.display_name.slice(0, 2)}
            width={44}
            height={25}
            decorative
          />
        </span>
        <span className="hero-option__meta">
          <span className="hero-option__name">{hero.display_name}</span>
          {ownerTag && owner ? (
            <span className={`hero-option__taken hero-option__taken--${owner.side} measured`}>
              {ownerTag}
            </span>
          ) : showAttrMetaInCard ? (
            <span className="hero-option__sub">
              <AttributeIcon attr={hero.primary_attr} size={13} />
              <span>{formatAttrShort(hero.primary_attr)}</span>
            </span>
          ) : null}
        </span>
      </button>
    );
  };

  return (
    <dialog
      ref={dialogRef}
      className="picker-dialog"
      onClose={onClose}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) {
          onClose();
        }
      }}
    >
      <div className="picker-dialog__shell">
        <div className="picker-dialog__header">
          <div>
            <h3 className="picker-dialog__title">{slotTitle}</h3>
            <p className="muted-note">
              Type a name or shorthand (am, qop, np), then press Enter to pick.
            </p>
          </div>
          <button
            type="button"
            className="btn btn--icon"
            onClick={onClose}
            aria-label="Close hero picker"
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        <div className="picker-dialog__filters">
          <label htmlFor="hero-search-input" className="visually-hidden">
            Search heroes by name
          </label>
          <div className="search-wrap">
            <Search size={15} className="search-wrap__icon" aria-hidden="true" />
            <input
              ref={searchRef}
              id="hero-search-input"
              type="search"
              className="input search-wrap__input"
              placeholder="Search hero name…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && firstPickableHero) {
                  e.preventDefault();
                  onSelectHero(firstPickableHero.id);
                }
              }}
            />
            {query.trim().length > 0 && firstPickableHero ? (
              <span className="search-wrap__hint measured">
                Enter: {firstPickableHero.display_name}
              </span>
            ) : null}
          </div>

          <div className="attr-tabs" role="group" aria-label="Filter by primary attribute">
            {ATTR_FILTERS.map((f) => (
              <button
                key={f.key}
                type="button"
                className={`chip-btn ${attrFilter === f.key ? "is-selected" : ""}`}
                aria-pressed={attrFilter === f.key}
                onClick={() => setAttrFilter(f.key)}
              >
                {f.attrIcon ? (
                  <AttributeIcon attr={f.attrIcon} size={14} />
                ) : null}
                <span>{f.label}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="picker-body" role="listbox" aria-label="Available heroes">
          {showSuggestionsStrip ? (
            <section className="best-fits-strip" aria-label="Best hero fits for this slot">
              <header className="best-fits-strip__head">
                <span className="best-fits-strip__title">
                  <Sparkles size={13} aria-hidden="true" />
                  <span>Best fits</span>
                </span>
                {loadingSuggestions ? (
                  <span className="best-fits-strip__status">
                    <Loader2 size={12} className="spin-icon" aria-hidden="true" />
                    <span>Checking matchups…</span>
                  </span>
                ) : (
                  <span className="best-fits-strip__sub">
                    {targetSlot?.heroId !== null
                      ? "Highest win odds vs current pick"
                      : "Highest win odds for this slot"}
                  </span>
                )}
              </header>

              {suggestions.length > 0 ? (
                <div className="best-fits-strip__grid">
                  {suggestions.map((item) => {
                    const positiveDelta = item.deltaProb !== null && item.deltaProb > 0.0005;
                    const negativeDelta = item.deltaProb !== null && item.deltaProb < -0.0005;
                    return (
                      <button
                        key={item.hero.id}
                        type="button"
                        className={`best-fit-chip best-fit-chip--${targetSlot?.side ?? "radiant"}`}
                        onClick={() => onSelectHero(item.hero.id)}
                        title={`Pick ${item.hero.display_name} (${formatWinPct(item.winProb)} win odds)`}
                      >
                        <span className="best-fit-chip__thumb">
                          <HeroPortraitImg
                            src={item.hero.img}
                            alt={item.hero.display_name}
                            fallbackText={item.hero.display_name.slice(0, 2)}
                            width={40}
                            height={23}
                            decorative
                          />
                        </span>
                        <span className="best-fit-chip__meta">
                          <span className="best-fit-chip__name">{item.hero.display_name}</span>
                          <span className="best-fit-chip__odds measured">
                            <span>{formatWinPct(item.winProb)}</span>
                            {item.deltaProb !== null ? (
                              <span
                                className={`best-fit-chip__delta ${
                                  positiveDelta
                                    ? "is-pos"
                                    : negativeDelta
                                      ? "is-neg"
                                      : ""
                                }`}
                              >
                                {formatDeltaPct(item.deltaProb)}
                              </span>
                            ) : null}
                          </span>
                        </span>
                      </button>
                    );
                  })}
                </div>
              ) : null}
            </section>
          ) : null}

          {filteredHeroes.length === 0 ? (
            <div className="empty-inline">
              <p>No heroes match your current filter.</p>
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setQuery("");
                  setAttrFilter("all_filter");
                }}
              >
                Reset filters
              </button>
            </div>
          ) : attrFilter === "all_filter" ? (
            <div className="picker-groups">
              {groupedHeroes.map((group) => (
                <section
                  key={group.attr}
                  className="picker-group"
                  aria-label={`${group.label} heroes`}
                >
                  <header className="picker-group__head">
                    <AttributeIcon attr={group.attr} size={15} />
                    <span className={`picker-group__title picker-group__title--${group.attr}`}>
                      {group.label}
                    </span>
                    <span className="measured picker-group__count">{group.heroes.length}</span>
                  </header>
                  <div className="picker-group__grid">
                    {group.heroes.map(renderHeroOption)}
                  </div>
                </section>
              ))}
            </div>
          ) : (
            <div className="picker-group__grid">
              {filteredHeroes.map(renderHeroOption)}
            </div>
          )}
        </div>
      </div>
    </dialog>
  );
}
