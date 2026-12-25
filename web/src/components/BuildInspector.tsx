import {
  Fragment,
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FocusEvent,
  type KeyboardEvent,
  type MouseEvent,
  type PointerEvent,
} from "react";
import { ChevronDown, ChevronRight, ChevronUp } from "lucide-react";

import { getLevelableSkillEntries } from "../data/abilityDisplay";
import { summarizeTeamCombat } from "../data/buildFormatting";
import { ROLE_NAMES } from "../data/draftPresets";
import { splitBootsAndCoreItems } from "../data/itemDisplay";
import { useMediaQuery } from "../hooks/useMediaQuery";
import {
  computeCombatSharePercentages,
  summarizeEarlySkillBuild,
  type RoundedCombatShares,
} from "../ml/decoder";
import type {
  DraftPrediction,
  HeroPrediction,
  PredictedItem,
  TeamSide,
  VocabJson,
} from "../types/oracle";
import { AbilityPipSummary, ItemTileChip } from "./BuildMetricCells";
import { BuildsAbilitiesView } from "./BuildsAbilitiesView";
import { BuildsTimelineView } from "./BuildsTimelineView";
import { FactionEmblem, RoleIcon, TalentTreeGlyph } from "./DotaIcons";
import {
  FloatingTooltipOverlay,
  type FloatingTooltipHandle,
  type TooltipPayload,
} from "./FloatingTooltipOverlay";
import { HeroDetailContent } from "./HeroDetailContent";
import { HeroPortraitImg } from "./HeroPortraitImg";
import { ScoreboardView } from "./ScoreboardView";

interface BuildInspectorProps {
  prediction: DraftPrediction | null;
  vocab: VocabJson | null;
}

type TeamFilter = "all" | "radiant" | "dire";
type PrimaryTab = "builds" | "scoreboard" | "focus";
type BuildsSubTab = "summary" | "timeline" | "abilities";

const DEFAULT_SHARES: RoundedCombatShares = {
  heroDamage: 0,
  towerDamage: 0,
  damageTaken: 0,
  healing: 0,
};

export const BuildInspector = memo(function BuildInspector({
  prediction,
  vocab,
}: BuildInspectorProps) {
  const [primaryTab, setPrimaryTab] = useState<PrimaryTab>("builds");
  const [buildsSubTab, setBuildsSubTab] = useState<BuildsSubTab>("summary");
  const [teamFilter, setTeamFilter] = useState<TeamFilter>("all");
  const [selectedSlotIdx, setSelectedSlotIdx] = useState<number>(0);
  const [expandedSlotIdx, setExpandedSlotIdx] = useState<number | null>(null);
  const tooltipRef = useRef<FloatingTooltipHandle | null>(null);
  const focusTabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const isMobile = useMediaQuery("(max-width: 56rem)");

  const hideTooltip = useCallback(() => {
    tooltipRef.current?.hide();
  }, []);

  useEffect(() => {
    if (prediction && !prediction.heroes.some((h) => h.slotIdx === selectedSlotIdx)) {
      setSelectedSlotIdx(0);
    }
    hideTooltip();
  }, [prediction, selectedSlotIdx, hideTooltip]);

  const bindTip = useCallback(
    (data: TooltipPayload) => ({
      onPointerEnter: (e: PointerEvent<HTMLElement>) => {
        if (e.pointerType !== "touch") {
          tooltipRef.current?.showFromElement(e.currentTarget, data);
        }
      },
      onPointerLeave: (e: PointerEvent<HTMLElement>) => {
        if (e.pointerType !== "touch") {
          tooltipRef.current?.hide();
        }
      },
      onClick: (e: MouseEvent<HTMLElement>) => {
        if (typeof window !== "undefined" && window.matchMedia("(hover: none)").matches) {
          e.stopPropagation();
          tooltipRef.current?.toggleFromTouch(e.currentTarget, data);
        }
      },
      onFocus: (e: FocusEvent<HTMLElement>) =>
        tooltipRef.current?.showFromElement(e.currentTarget, data),
      onBlur: () => tooltipRef.current?.hide(),
    }),
    [],
  );

  const derived = useMemo(() => {
    if (!prediction || !vocab) return null;
    const radHeroesAll = prediction.heroes.filter((h) => h.side === "radiant");
    const direHeroesAll = prediction.heroes.filter((h) => h.side === "dire");
    const radTotalsAll = summarizeTeamCombat(radHeroesAll);
    const direTotalsAll = summarizeTeamCombat(direHeroesAll);
    const combatSharePcts = computeCombatSharePercentages(prediction.heroes);
    const maxHeroGpm = Math.max(
      1,
      ...prediction.heroes.map((h) => Math.round(h.economy.gpm.mid)),
    );
    const maxHeroXpm = Math.max(
      1,
      ...prediction.heroes.map((h) => Math.round(h.economy.xpm.mid)),
    );
    const maxItemMinute = Math.max(
      30,
      Math.ceil(
        Math.max(
          prediction.effectiveDurationMinutes,
          ...prediction.heroes.flatMap((h) => h.items.map((it) => it.expectedMinute)),
        ) / 10,
      ) * 10,
    );
    const timelineTicks = Array.from(
      { length: Math.floor(maxItemMinute / 10) + 1 },
      (_, i) => i * 10,
    );
    const heroBuildMeta = new Map(
      prediction.heroes.map((hp) => {
        const earlySummary = summarizeEarlySkillBuild(hp.hero, hp.skills, vocab.abilities.by_id);
        const skillEntries = getLevelableSkillEntries(hp.hero, vocab.abilities.by_id);
        const { bootItem, coreItems } = splitBootsAndCoreItems(hp.items);
        const descendingTalents = [...hp.talents].sort((a, b) => b.tier - a.tier);
        return [
          hp.slotIdx,
          { earlySummary, skillEntries, bootItem, coreItems, descendingTalents },
        ];
      }),
    );

    return {
      radHeroesAll,
      direHeroesAll,
      radTotalsAll,
      direTotalsAll,
      combatSharePcts,
      maxHeroGpm,
      maxHeroXpm,
      maxItemMinute,
      timelineTicks,
      heroBuildMeta,
    };
  }, [prediction, vocab]);

  const teamSections = useMemo(() => {
    if (!derived) return [];
    const sections: Array<{
      side: TeamSide;
      label: string;
      heroes: HeroPrediction[];
      totals: ReturnType<typeof summarizeTeamCombat>;
    }> = [];
    if (teamFilter !== "dire" && derived.radHeroesAll.length > 0) {
      sections.push({
        side: "radiant",
        label: "Radiant",
        heroes: derived.radHeroesAll,
        totals: derived.radTotalsAll,
      });
    }
    if (teamFilter !== "radiant" && derived.direHeroesAll.length > 0) {
      sections.push({
        side: "dire",
        label: "Dire",
        heroes: derived.direHeroesAll,
        totals: derived.direTotalsAll,
      });
    }
    return sections;
  }, [derived, teamFilter]);

  if (!prediction || !vocab || !derived) {
    return null;
  }

  const {
    radHeroesAll,
    direHeroesAll,
    radTotalsAll,
    direTotalsAll,
    combatSharePcts,
    maxHeroGpm,
    maxHeroXpm,
    maxItemMinute,
    timelineTicks,
    heroBuildMeta,
  } = derived;

  const getSharePcts = (slotIdx: number): RoundedCombatShares =>
    combatSharePcts.get(slotIdx) ?? DEFAULT_SHARES;

  const inspectedHero: HeroPrediction =
    prediction.heroes.find((h) => h.slotIdx === selectedSlotIdx) ??
    teamSections[0]?.heroes[0] ??
    prediction.heroes[0]!;

  const focusOrderHeroes = [...radHeroesAll, ...direHeroesAll];

  const handleFocusTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, currentIdx: number) => {
    let nextIdx: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      nextIdx = (currentIdx + 1) % focusOrderHeroes.length;
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      nextIdx = (currentIdx - 1 + focusOrderHeroes.length) % focusOrderHeroes.length;
    } else if (e.key === "Home") {
      nextIdx = 0;
    } else if (e.key === "End") {
      nextIdx = focusOrderHeroes.length - 1;
    }
    if (nextIdx !== null) {
      e.preventDefault();
      const target = focusOrderHeroes[nextIdx];
      if (target) {
        setSelectedSlotIdx(target.slotIdx);
        hideTooltip();
        focusTabRefs.current[nextIdx]?.focus();
      }
    }
  };

  const handleFilterChange = (nextFilter: TeamFilter) => {
    setTeamFilter(nextFilter);
    hideTooltip();
    const matching = prediction.heroes.filter((h) =>
      nextFilter === "all" ? true : h.side === nextFilter,
    );
    if (matching.length > 0 && !matching.some((h) => h.slotIdx === selectedSlotIdx)) {
      setSelectedSlotIdx(matching[0]!.slotIdx);
    }
    if (
      expandedSlotIdx !== null &&
      !matching.some((h) => h.slotIdx === expandedSlotIdx)
    ) {
      setExpandedSlotIdx(null);
    }
  };

  const toggleRowExpand = (slotIdx: number) => {
    hideTooltip();
    setSelectedSlotIdx(slotIdx);
    setExpandedSlotIdx((prev) => (prev === slotIdx ? null : slotIdx));
  };

  const renderItemChip = (item: PredictedItem, idx: number, kicker: string) => (
    <ItemTileChip key={`${item.itemToken}-${idx}`} item={item} kicker={kicker} bindTip={bindTip} />
  );

  const renderFocusSide = (heroes: readonly HeroPrediction[], side: TeamSide, indexOffset: number) => (
    <div className="focus-hero-bar__side" role="none">
      {heroes.map((hp, localIdx) => {
        const orderIdx = indexOffset + localIdx;
        const isSelected = hp.slotIdx === inspectedHero.slotIdx;
        return (
          <button
            key={hp.slotIdx}
            ref={(el) => {
              focusTabRefs.current[orderIdx] = el;
            }}
            type="button"
            role="tab"
            id={`focus-hero-tab-${hp.slotIdx}`}
            aria-selected={isSelected}
            aria-controls="focus-hero-tabpanel"
            tabIndex={isSelected ? 0 : -1}
            className={`focus-circle-btn focus-circle-btn--${side} ${isSelected ? "is-selected" : ""}`}
            onClick={() => {
              setSelectedSlotIdx(hp.slotIdx);
              hideTooltip();
            }}
            onKeyDown={(e) => handleFocusTabKeyDown(e, orderIdx)}
          >
            <span className="focus-circle-btn__avatar">
              <HeroPortraitImg
                src={hp.hero.img}
                alt={hp.hero.display_name}
                fallbackText={hp.hero.display_name.slice(0, 2)}
                width={44}
                height={44}
                decorative
              />
              <span className="focus-circle-btn__role" aria-hidden="true">
                <RoleIcon position={hp.position} size={11} />
              </span>
            </span>
            <span className="focus-circle-btn__name">{hp.hero.display_name}</span>
          </button>
        );
      })}
    </div>
  );

  return (
    <section className="builds-section" aria-labelledby="builds-heading">
      <div className="forecast-nav-bar">
        <div className="forecast-nav-bar__left">
          <h2 id="builds-heading" className="visually-hidden">
            Hero forecast
          </h2>

          <nav className="forecast-tabs" aria-label="Forecast view">
            <div className={`forecast-tab-group ${primaryTab === "builds" ? "is-open" : ""}`}>
              <button
                type="button"
                className={`forecast-tab ${primaryTab === "builds" ? "is-active" : ""}`}
                aria-pressed={primaryTab === "builds"}
                onClick={() => {
                  setPrimaryTab("builds");
                  hideTooltip();
                }}
              >
                <span>Builds</span>
                <ChevronRight size={13} className="forecast-tab__chev" aria-hidden="true" />
              </button>

              {primaryTab === "builds" ? (
                <div className="forecast-subtabs" role="group" aria-label="Builds view mode">
                  <button
                    type="button"
                    className={`forecast-subtab ${buildsSubTab === "summary" ? "is-active" : ""}`}
                    aria-pressed={buildsSubTab === "summary"}
                    onClick={() => {
                      setBuildsSubTab("summary");
                      hideTooltip();
                    }}
                  >
                    Summary
                  </button>
                  <button
                    type="button"
                    className={`forecast-subtab ${buildsSubTab === "timeline" ? "is-active" : ""}`}
                    aria-pressed={buildsSubTab === "timeline"}
                    onClick={() => {
                      setBuildsSubTab("timeline");
                      hideTooltip();
                    }}
                  >
                    Timeline
                  </button>
                  <button
                    type="button"
                    className={`forecast-subtab ${buildsSubTab === "abilities" ? "is-active" : ""}`}
                    aria-pressed={buildsSubTab === "abilities"}
                    onClick={() => {
                      setBuildsSubTab("abilities");
                      hideTooltip();
                    }}
                  >
                    Abilities
                  </button>
                </div>
              ) : null}
            </div>

            <button
              type="button"
              className={`forecast-tab ${primaryTab === "scoreboard" ? "is-active" : ""}`}
              aria-pressed={primaryTab === "scoreboard"}
              onClick={() => {
                setPrimaryTab("scoreboard");
                hideTooltip();
              }}
            >
              Scoreboard
            </button>

            <button
              type="button"
              className={`forecast-tab ${primaryTab === "focus" ? "is-active" : ""}`}
              aria-pressed={primaryTab === "focus"}
              onClick={() => {
                setPrimaryTab("focus");
                hideTooltip();
              }}
            >
              Focus
            </button>
          </nav>
        </div>

        <div className="forecast-nav-bar__right">
          {primaryTab !== "focus" ? (
            <div className="segmented" role="group" aria-label="Filter team builds">
              <button
                type="button"
                className={`segmented__btn ${teamFilter === "all" ? "is-active" : ""}`}
                aria-pressed={teamFilter === "all"}
                onClick={() => handleFilterChange("all")}
              >
                All 10
              </button>
              <button
                type="button"
                className={`segmented__btn ${teamFilter === "radiant" ? "is-active" : ""}`}
                aria-pressed={teamFilter === "radiant"}
                onClick={() => handleFilterChange("radiant")}
              >
                Radiant
              </button>
              <button
                type="button"
                className={`segmented__btn ${teamFilter === "dire" ? "is-active" : ""}`}
                aria-pressed={teamFilter === "dire"}
                onClick={() => handleFilterChange("dire")}
              >
                Dire
              </button>
            </div>
          ) : null}
        </div>
      </div>

      {primaryTab === "focus" ? (
        <div className="hero-details-view">
          <div className="focus-hero-bar" role="tablist" aria-label="Select hero focus">
            {renderFocusSide(radHeroesAll, "radiant", 0)}
            <span className="focus-hero-bar__divider" aria-hidden="true" />
            {renderFocusSide(direHeroesAll, "dire", radHeroesAll.length)}
          </div>

          <div
            id="focus-hero-tabpanel"
            role="tabpanel"
            aria-labelledby={`focus-hero-tab-${inspectedHero.slotIdx}`}
          >
            <HeroDetailContent
              hp={inspectedHero}
              prediction={prediction}
              vocab={vocab}
              sharePcts={getSharePcts(inspectedHero.slotIdx)}
              bindTip={bindTip}
            />
          </div>
        </div>
      ) : null}

      {primaryTab === "builds" && buildsSubTab === "summary" ? (
        !isMobile ? (
          <div className="builds-table-wrap">
            <table className="builds-table builds-summary-table">
              <thead>
                <tr>
                  <th scope="col">Hero</th>
                  <th scope="col">Ability Build</th>
                  <th scope="col">Boots</th>
                  <th scope="col">Key Items</th>
                  <th scope="col" className="expand-th">
                    <span className="visually-hidden">Details</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {teamSections.map((section, sIdx) => (
                  <Fragment key={section.side}>
                    {sIdx > 0 ? (
                      <tr className="team-spacer-row" aria-hidden="true">
                        <td colSpan={5} />
                      </tr>
                    ) : null}
                    <tr className={`team-band-row team-band-row--${section.side}`}>
                      <th scope="colgroup" colSpan={5}>
                        <span className="team-band-row__inner">
                          <FactionEmblem side={section.side} size={15} />
                          <span className="team-band-row__label">{section.label}</span>
                        </span>
                      </th>
                    </tr>
                    {section.heroes.map((hp) => {
                      const isExpanded = expandedSlotIdx === hp.slotIdx;
                      const meta = heroBuildMeta.get(hp.slotIdx)!;

                      return (
                        <Fragment key={hp.slotIdx}>
                          <tr
                            className={`row-side--${hp.side} ${isExpanded ? "is-expanded-row" : ""}`}
                          >
                            <th scope="row" className="hero-cell">
                              <button
                                type="button"
                                className="hero-row-trigger"
                                aria-expanded={isExpanded}
                                onClick={() => toggleRowExpand(hp.slotIdx)}
                              >
                                <span className="hero-cell__role-icon" aria-hidden="true">
                                  <RoleIcon position={hp.position} size={17} />
                                </span>
                                <span className="hero-cell__thumb">
                                  <HeroPortraitImg
                                    src={hp.hero.img}
                                    alt={hp.hero.display_name}
                                    fallbackText={hp.hero.display_name.slice(0, 2)}
                                    width={60}
                                    height={34}
                                    decorative
                                  />
                                </span>
                                <span className="hero-cell__meta">
                                  <span className="hero-cell__name">{hp.hero.display_name}</span>
                                  <span className="hero-cell__sub">
                                    <span className="hero-cell__role">
                                      {ROLE_NAMES[hp.position].short}
                                    </span>
                                    {meta.earlySummary ? (
                                      <span className="hero-cell__build-code measured">
                                        {meta.earlySummary}
                                      </span>
                                    ) : null}
                                  </span>
                                </span>
                              </button>
                            </th>

                            <td>
                              <div className="ability-build-cluster">
                                <span
                                  tabIndex={0}
                                  className="talent-glyph-trigger"
                                  aria-label={`Talent choices: ${meta.descendingTalents.map((t) => `Lvl ${t.tier} ${t.displayName}`).join(", ")}`}
                                  {...bindTip({
                                    talents: meta.descendingTalents,
                                  })}
                                >
                                  <TalentTreeGlyph talents={hp.talents} size={36} />
                                </span>
                                <span className="ability-build-sep" aria-hidden="true" />
                                <AbilityPipSummary
                                  hp={hp}
                                  entries={meta.skillEntries}
                                  bindTip={bindTip}
                                  iconSize={34}
                                />
                              </div>
                            </td>

                            <td className="boots-cell">
                              {meta.bootItem ? (
                                renderItemChip(meta.bootItem, 0, "Boots")
                              ) : (
                                <span
                                  className="empty-item-slot"
                                  title="No boots expected"
                                  aria-label="No boots expected"
                                />
                              )}
                            </td>

                            <td>
                              {meta.coreItems.length === 0 ? (
                                <span className="muted-note">No key items</span>
                              ) : (
                                <ol
                                  className="items-row"
                                  aria-label={`Key items for ${hp.hero.display_name}`}
                                >
                                  {meta.coreItems.map((item, idx) => (
                                    <li key={`${item.itemToken}-${idx}`}>
                                      {renderItemChip(item, idx, `#${idx + 1} Key item`)}
                                    </li>
                                  ))}
                                </ol>
                              )}
                            </td>

                            <td className="expand-cell">
                              <button
                                type="button"
                                className="btn btn--icon expand-row-btn"
                                aria-expanded={isExpanded}
                                aria-label={
                                  isExpanded
                                    ? `Hide ${hp.hero.display_name} details`
                                    : `Inspect ${hp.hero.display_name} details`
                                }
                                onClick={() => toggleRowExpand(hp.slotIdx)}
                              >
                                {isExpanded ? (
                                  <ChevronUp size={15} aria-hidden="true" />
                                ) : (
                                  <ChevronDown size={15} aria-hidden="true" />
                                )}
                              </button>
                            </td>
                          </tr>
                          {isExpanded ? (
                            <tr className="detail-drawer-row">
                              <td colSpan={5} className="detail-drawer-cell">
                                <HeroDetailContent
                                  hp={hp}
                                  prediction={prediction}
                                  vocab={vocab}
                                  sharePcts={getSharePcts(hp.slotIdx)}
                                  bindTip={bindTip}
                                  onCloseInline={() => setExpandedSlotIdx(null)}
                                />
                              </td>
                            </tr>
                          ) : null}
                        </Fragment>
                      );
                    })}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="mobile-forecast-cards">
            {teamSections.map((section) => (
              <div key={section.side} className="mobile-team-group">
                <div className={`mobile-team-group__head mobile-team-group__head--${section.side}`}>
                  <FactionEmblem side={section.side} size={14} />
                  <span>{section.label}</span>
                </div>

                {section.heroes.map((hp) => {
                  const isExpanded = expandedSlotIdx === hp.slotIdx;
                  const meta = heroBuildMeta.get(hp.slotIdx)!;

                  return (
                    <article
                      key={hp.slotIdx}
                      className={`mobile-hero-card mobile-hero-card--${hp.side} ${isExpanded ? "is-expanded" : ""}`}
                    >
                      <button
                        type="button"
                        className="mobile-hero-card__head"
                        aria-expanded={isExpanded}
                        onClick={() => toggleRowExpand(hp.slotIdx)}
                      >
                        <span className="mobile-hero-card__id">
                          <RoleIcon position={hp.position} size={15} />
                          <span className="hero-cell__thumb">
                            <HeroPortraitImg
                              src={hp.hero.img}
                              alt={hp.hero.display_name}
                              fallbackText={hp.hero.display_name.slice(0, 2)}
                              width={48}
                              height={27}
                              decorative
                            />
                          </span>
                          <span className="hero-cell__meta">
                            <span className="hero-cell__name">{hp.hero.display_name}</span>
                            <span className="hero-cell__sub">
                              <span className="hero-cell__role">
                                {ROLE_NAMES[hp.position].short}
                              </span>
                              {meta.earlySummary ? (
                                <span className="hero-cell__build-code measured">
                                  {meta.earlySummary}
                                </span>
                              ) : null}
                            </span>
                          </span>
                        </span>

                        <span className="mobile-hero-card__chevron" aria-hidden="true">
                          {isExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                        </span>
                      </button>

                      <div className="mobile-hero-card__body">
                        <div className="mobile-ability-summary">
                          <span
                            tabIndex={0}
                            className="talent-glyph-trigger"
                            aria-label={`Talent choices: ${meta.descendingTalents.map((t) => `Lvl ${t.tier} ${t.displayName}`).join(", ")}`}
                            {...bindTip({
                              talents: meta.descendingTalents,
                            })}
                          >
                            <TalentTreeGlyph talents={hp.talents} size={30} />
                          </span>
                          <AbilityPipSummary
                            hp={hp}
                            entries={meta.skillEntries}
                            bindTip={bindTip}
                            compact
                          />
                        </div>
                        {hp.items.length === 0 ? (
                          <span className="muted-note">No key items</span>
                        ) : (
                          <ol className="items-row">
                            {hp.items.map((item, idx) => (
                              <li key={`${item.itemToken}-${idx}`}>
                                {renderItemChip(item, idx, `#${idx + 1} Key item`)}
                              </li>
                            ))}
                          </ol>
                        )}
                      </div>

                      {isExpanded ? (
                        <div className="mobile-hero-card__drawer">
                          <HeroDetailContent
                            hp={hp}
                            prediction={prediction}
                            vocab={vocab}
                            sharePcts={getSharePcts(hp.slotIdx)}
                            bindTip={bindTip}
                            compact
                          />
                        </div>
                      ) : null}
                    </article>
                  );
                })}
              </div>
            ))}
          </div>
        )
      ) : null}

      {primaryTab === "builds" && buildsSubTab === "timeline" ? (
        <BuildsTimelineView
          prediction={prediction}
          vocab={vocab}
          isMobile={isMobile}
          teamSections={teamSections}
          maxItemMinute={maxItemMinute}
          timelineTicks={timelineTicks}
          expandedSlotIdx={expandedSlotIdx}
          getSharePcts={getSharePcts}
          bindTip={bindTip}
          onToggleRowExpand={toggleRowExpand}
          onCloseInline={() => setExpandedSlotIdx(null)}
        />
      ) : null}

      {primaryTab === "builds" && buildsSubTab === "abilities" ? (
        <BuildsAbilitiesView
          vocab={vocab}
          isMobile={isMobile}
          teamSections={teamSections}
          bindTip={bindTip}
          onSelectHeroFocus={(slotIdx) => {
            setSelectedSlotIdx(slotIdx);
            setPrimaryTab("focus");
            hideTooltip();
          }}
        />
      ) : null}

      {primaryTab === "scoreboard" ? (
        <ScoreboardView
          prediction={prediction}
          vocab={vocab}
          teamFilter={teamFilter}
          isMobile={isMobile}
          teamSections={teamSections}
          radTotalsAll={radTotalsAll}
          direTotalsAll={direTotalsAll}
          maxHeroGpm={maxHeroGpm}
          maxHeroXpm={maxHeroXpm}
          expandedSlotIdx={expandedSlotIdx}
          getSharePcts={getSharePcts}
          bindTip={bindTip}
          onToggleRowExpand={toggleRowExpand}
          onCloseInline={() => setExpandedSlotIdx(null)}
        />
      ) : null}

      <FloatingTooltipOverlay ref={tooltipRef} />
    </section>
  );
});
