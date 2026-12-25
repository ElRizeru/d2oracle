import { Fragment } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";

import { isQuietHeal, type TeamCombatSummary } from "../data/buildFormatting";
import { ROLE_NAMES } from "../data/draftPresets";
import { formatRangeText, type RoundedCombatShares } from "../ml/decoder";
import type { DraftPrediction, HeroPrediction, TeamSide, VocabJson } from "../types/oracle";
import { CombatCellContent } from "./BuildMetricCells";
import { FactionEmblem, RoleIcon } from "./DotaIcons";
import type { TooltipPayload } from "./FloatingTooltipOverlay";
import { HeroDetailContent } from "./HeroDetailContent";
import { HeroPortraitImg } from "./HeroPortraitImg";

export interface TeamSectionData {
  side: TeamSide;
  label: string;
  heroes: HeroPrediction[];
  totals: TeamCombatSummary;
}

interface ScoreboardViewProps {
  prediction: DraftPrediction;
  vocab: VocabJson;
  teamFilter: "all" | "radiant" | "dire";
  isMobile: boolean;
  teamSections: readonly TeamSectionData[];
  radTotalsAll: TeamCombatSummary;
  direTotalsAll: TeamCombatSummary;
  maxHeroGpm: number;
  maxHeroXpm: number;
  expandedSlotIdx: number | null;
  getSharePcts: (slotIdx: number) => RoundedCombatShares;
  bindTip: (data: TooltipPayload) => Record<string, unknown>;
  onToggleRowExpand: (slotIdx: number) => void;
  onCloseInline: () => void;
}

function TeamCompareCards({
  radTotalsAll,
  direTotalsAll,
}: {
  radTotalsAll: TeamCombatSummary;
  direTotalsAll: TeamCombatSummary;
}) {
  const comparisons = [
    {
      label: "Team Gold / min",
      radVal: radTotalsAll.gpmTotal,
      direVal: direTotalsAll.gpmTotal,
      unit: "GPM",
    },
    {
      label: "Projected Kills",
      radVal: radTotalsAll.kills,
      direVal: direTotalsAll.kills,
      unit: "Kills",
    },
    {
      label: "Hero Damage / min",
      radVal: radTotalsAll.heroDmg,
      direVal: direTotalsAll.heroDmg,
      unit: "DPM",
    },
    {
      label: "Tower Damage / min",
      radVal: radTotalsAll.towerDmg,
      direVal: direTotalsAll.towerDmg,
      unit: "DPM",
    },
  ];

  return (
    <div className="scoreboard-compare-grid" aria-label="Team totals comparison">
      {comparisons.map((cmp) => {
        const total = cmp.radVal + cmp.direVal;
        const radPct = total > 0 ? (cmp.radVal / total) * 100 : 0;
        const direPct = total > 0 ? 100 - radPct : 0;
        const radLeads = cmp.radVal > cmp.direVal;
        const direLeads = cmp.direVal > cmp.radVal;
        return (
          <div key={cmp.label} className="compare-kpi-card">
            <div className="compare-kpi-card__head">
              <span className="compare-kpi-card__label">{cmp.label}</span>
              <span className="compare-kpi-card__unit measured">{cmp.unit}</span>
            </div>
            <div className="compare-kpi-card__nums measured">
              <span className={`compare-num compare-num--radiant ${radLeads ? "is-leader" : ""}`}>
                {cmp.radVal.toLocaleString()}
              </span>
              <span className={`compare-num compare-num--dire ${direLeads ? "is-leader" : ""}`}>
                {cmp.direVal.toLocaleString()}
              </span>
            </div>
            <div className="compare-kpi-card__bar" aria-hidden="true">
              <span className="compare-bar__rad" style={{ width: `${radPct}%` }} />
              <span className="compare-bar__dire" style={{ width: `${direPct}%` }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ScoreboardView({
  prediction,
  vocab,
  teamFilter,
  isMobile,
  teamSections,
  radTotalsAll,
  direTotalsAll,
  maxHeroGpm,
  maxHeroXpm,
  expandedSlotIdx,
  getSharePcts,
  bindTip,
  onToggleRowExpand,
  onCloseInline,
}: ScoreboardViewProps) {
  return (
    <>
      {teamFilter === "all" ? (
        <TeamCompareCards radTotalsAll={radTotalsAll} direTotalsAll={direTotalsAll} />
      ) : null}

      {!isMobile ? (
        <div className="builds-table-wrap">
          <table className="builds-table combat-table">
            <thead>
              <tr>
                <th scope="col">Hero</th>
                <th scope="col" className="num-col">K / D / A</th>
                <th scope="col" className="num-col">GPM</th>
                <th scope="col" className="num-col">XPM</th>
                <th scope="col" className="num-col">CS</th>
                <th scope="col" className="num-col">Hero dmg</th>
                <th scope="col" className="num-col">Tower dmg</th>
                <th scope="col" className="num-col">Taken</th>
                <th scope="col" className="num-col">Heal</th>
                <th scope="col" className="expand-th">
                  <span className="visually-hidden">Details</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {teamSections.map((section, sIdx) => {
                const { totals } = section;
                return (
                  <Fragment key={section.side}>
                    {sIdx > 0 ? (
                      <tr className="team-spacer-row" aria-hidden="true">
                        <td colSpan={10} />
                      </tr>
                    ) : null}
                    <tr className={`team-band-row team-band-row--${section.side}`}>
                      <th scope="colgroup" colSpan={10}>
                        <span className="team-band-row__inner">
                          <FactionEmblem side={section.side} size={15} />
                          <span className="team-band-row__label">{section.label}</span>
                          <span className="team-band-row__score measured">
                            {totals.kills} Kills · {totals.gpmTotal.toLocaleString()} Team GPM
                          </span>
                        </span>
                      </th>
                    </tr>
                    {section.heroes.map((hp) => {
                      const isExpanded = expandedSlotIdx === hp.slotIdx;
                      const shares = getSharePcts(hp.slotIdx);
                      const teamMaxGpm = Math.max(...section.heroes.map((h) => Math.round(h.economy.gpm.mid)));
                      const teamMaxXpm = Math.max(...section.heroes.map((h) => Math.round(h.economy.xpm.mid)));
                      const teamMaxHeroDmg = Math.max(...section.heroes.map((h) => Math.round(h.combat.heroDamage.dpm)));
                      const teamMaxTowerDmg = Math.max(...section.heroes.map((h) => Math.round(h.combat.towerDamage.dpm)));
                      const isGpmLeader = Math.round(hp.economy.gpm.mid) === teamMaxGpm && teamMaxGpm > 0;
                      const isXpmLeader = Math.round(hp.economy.xpm.mid) === teamMaxXpm && teamMaxXpm > 0;
                      const isHeroDmgLeader = Math.round(hp.combat.heroDamage.dpm) === teamMaxHeroDmg && teamMaxHeroDmg > 0;
                      const isTowerDmgLeader = Math.round(hp.combat.towerDamage.dpm) === teamMaxTowerDmg && teamMaxTowerDmg > 0;
                      const gpmRatio = Math.min(
                        100,
                        Math.max(8, (hp.economy.gpm.mid / maxHeroGpm) * 100),
                      );
                      const xpmRatio = Math.min(
                        100,
                        Math.max(8, (hp.economy.xpm.mid / maxHeroXpm) * 100),
                      );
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
                                onClick={() => onToggleRowExpand(hp.slotIdx)}
                              >
                                <span className="hero-cell__role-icon" aria-hidden="true">
                                  <RoleIcon position={hp.position} size={15} />
                                </span>
                                <span className="hero-cell__thumb">
                                  <HeroPortraitImg
                                    src={hp.hero.img}
                                    alt={hp.hero.display_name}
                                    fallbackText={hp.hero.display_name.slice(0, 2)}
                                    width={44}
                                    height={25}
                                    decorative
                                  />
                                </span>
                                <span className="hero-cell__meta">
                                  <span className="hero-cell__name">
                                    {hp.hero.display_name}
                                  </span>
                                  <span className="hero-cell__role">
                                    {ROLE_NAMES[hp.position].full}
                                  </span>
                                </span>
                              </button>
                            </th>

                            <td className="metric-cell measured">
                              <span className="metric-cell__main kda-inline">
                                <span className="kda-k">
                                  {Math.round(hp.economy.kills.mid)}
                                </span>
                                <span className="kda-sep">/</span>
                                <span className="kda-d">
                                  {Math.round(hp.economy.deaths.mid)}
                                </span>
                                <span className="kda-sep">/</span>
                                <span className="kda-a">
                                  {Math.round(hp.economy.assists.mid)}
                                </span>
                              </span>
                              <span className="metric-cell__sub">
                                {formatRangeText(hp.economy.kills)} ·{" "}
                                {formatRangeText(hp.economy.deaths)} ·{" "}
                                {formatRangeText(hp.economy.assists)}
                              </span>
                            </td>

                            <td
                              className={`metric-cell metric-cell--bar measured ${isGpmLeader ? "is-team-leader" : ""}`}
                            >
                              <span className="metric-cell__main metric-cell__main--gold">
                                {formatRangeText(hp.economy.gpm)}
                              </span>
                              <div className="micro-bar" aria-hidden="true">
                                <span
                                  className="micro-bar__fill micro-bar__fill--gold"
                                  style={{ width: `${gpmRatio}%` }}
                                />
                              </div>
                            </td>

                            <td
                              className={`metric-cell metric-cell--bar measured ${isXpmLeader ? "is-team-leader" : ""}`}
                            >
                              <span className="metric-cell__main metric-cell__main--xp">
                                {formatRangeText(hp.economy.xpm)}
                              </span>
                              <div className="micro-bar" aria-hidden="true">
                                <span
                                  className="micro-bar__fill micro-bar__fill--xp"
                                  style={{ width: `${xpmRatio}%` }}
                                />
                              </div>
                            </td>

                            <td className="metric-cell measured">
                              <span className="metric-cell__main">
                                {formatRangeText(hp.economy.csTotal)}
                              </span>
                              <span className="metric-cell__sub">
                                {formatRangeText(hp.economy.csPerMin, 1)}/min
                              </span>
                            </td>

                            <td
                              className={`combat-cell measured ${isHeroDmgLeader ? "is-team-leader" : ""}`}
                            >
                              <CombatCellContent
                                stat={hp.combat.heroDamage}
                                sharePct={shares.heroDamage}
                                side={hp.side}
                                showShare
                              />
                            </td>
                            <td
                              className={`combat-cell measured ${isTowerDmgLeader ? "is-team-leader" : ""}`}
                            >
                              <CombatCellContent
                                stat={hp.combat.towerDamage}
                                sharePct={shares.towerDamage}
                                side={hp.side}
                                showShare
                              />
                            </td>
                            <td className="combat-cell measured">
                              <CombatCellContent
                                stat={hp.combat.damageTaken}
                                sharePct={shares.damageTaken}
                                side={hp.side}
                                showShare
                              />
                            </td>
                            <td className="combat-cell measured">
                              <CombatCellContent
                                stat={hp.combat.healing}
                                sharePct={shares.healing}
                                side={hp.side}
                                showShare={hp.combat.showHealingShare}
                                unit="HPM"
                              />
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
                                onClick={() => onToggleRowExpand(hp.slotIdx)}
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
                              <td colSpan={10} className="detail-drawer-cell">
                                <HeroDetailContent
                                  hp={hp}
                                  prediction={prediction}
                                  vocab={vocab}
                                  sharePcts={shares}
                                  bindTip={bindTip}
                                  onCloseInline={onCloseInline}
                                />
                              </td>
                            </tr>
                          ) : null}
                        </Fragment>
                      );
                    })}
                    <tr className={`team-totals-row team-totals-row--${section.side}`}>
                      <th scope="row" className="team-totals-row__head">
                        {section.label} totals
                      </th>
                      <td className="metric-cell measured">
                        <span className="metric-cell__main kda-inline">
                          <span className="kda-k">{totals.kills}</span>
                          <span className="kda-sep">/</span>
                          <span className="kda-d">{totals.deaths}</span>
                          <span className="kda-sep">/</span>
                          <span className="kda-a">{totals.assists}</span>
                        </span>
                      </td>
                      <td className="metric-cell measured">
                        <span className="metric-cell__main metric-cell__main--gold">
                          {totals.gpmTotal.toLocaleString()}
                        </span>
                        <span className="metric-cell__sub">{totals.gpmAvg} avg</span>
                      </td>
                      <td className="metric-cell measured">
                        <span className="metric-cell__main metric-cell__main--xp">
                          {totals.xpmTotal.toLocaleString()}
                        </span>
                        <span className="metric-cell__sub">{totals.xpmAvg} avg</span>
                      </td>
                      <td className="metric-cell measured">
                        <span className="metric-cell__main">
                          {totals.csTotal.toLocaleString()}
                        </span>
                        <span className="metric-cell__sub">{totals.csPerMin}/min</span>
                      </td>
                      <td className="metric-cell measured">
                        <span className="metric-cell__main">
                          {totals.heroDmg.toLocaleString()} DPM
                        </span>
                      </td>
                      <td className="metric-cell measured">
                        <span className="metric-cell__main">
                          {totals.towerDmg.toLocaleString()} DPM
                        </span>
                      </td>
                      <td className="metric-cell measured">
                        <span className="metric-cell__main">
                          {totals.taken.toLocaleString()} DPM
                        </span>
                      </td>
                      <td className="metric-cell measured">
                        <span className="metric-cell__main">
                          {totals.showHeal ? `${totals.heal.toLocaleString()} HPM` : "—"}
                        </span>
                      </td>
                      <td className="expand-cell" />
                    </tr>
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="mobile-forecast-cards">
          {teamSections.map((section) => (
            <div key={section.side} className="mobile-team-group">
              <div className={`mobile-team-group__head mobile-team-group__head--${section.side}`}>
                <span className="mobile-team-group__brand">
                  <FactionEmblem side={section.side} size={14} />
                  <span>{section.label}</span>
                </span>
                <span className="mobile-team-group__summary measured">
                  {section.totals.kills}K · {section.totals.gpmTotal.toLocaleString()} GPM
                </span>
              </div>

              {section.heroes.map((hp) => {
                const isExpanded = expandedSlotIdx === hp.slotIdx;
                const shares = getSharePcts(hp.slotIdx);
                const quietHeal = isQuietHeal(
                  hp.combat.healing,
                  hp.combat.showHealingShare,
                );
                return (
                  <article
                    key={hp.slotIdx}
                    className={`mobile-hero-card mobile-hero-card--${hp.side} ${isExpanded ? "is-expanded" : ""}`}
                  >
                    <button
                      type="button"
                      className="mobile-hero-card__head"
                      aria-expanded={isExpanded}
                      onClick={() => onToggleRowExpand(hp.slotIdx)}
                    >
                      <span className="mobile-hero-card__id">
                        <RoleIcon position={hp.position} size={14} />
                        <span className="hero-cell__thumb">
                          <HeroPortraitImg
                            src={hp.hero.img}
                            alt={hp.hero.display_name}
                            fallbackText={hp.hero.display_name.slice(0, 2)}
                            width={44}
                            height={25}
                            decorative
                          />
                        </span>
                        <span className="hero-cell__meta">
                          <span className="hero-cell__name">{hp.hero.display_name}</span>
                          <span className="hero-cell__role">
                            {ROLE_NAMES[hp.position].full}
                          </span>
                        </span>
                      </span>
                      <span className="mobile-hero-card__chevron" aria-hidden="true">
                        {isExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                      </span>
                    </button>

                    <div className="mobile-hero-card__combat measured">
                      <div className="mobile-stat-pill">
                        <span className="mobile-stat-pill__k">K/D/A</span>
                        <strong className="mobile-stat-pill__v kda-inline">
                          <span className="kda-k">{Math.round(hp.economy.kills.mid)}</span>
                          <span className="kda-sep">/</span>
                          <span className="kda-d">{Math.round(hp.economy.deaths.mid)}</span>
                          <span className="kda-sep">/</span>
                          <span className="kda-a">{Math.round(hp.economy.assists.mid)}</span>
                        </strong>
                      </div>
                      <div className="mobile-stat-pill">
                        <span className="mobile-stat-pill__k">GPM</span>
                        <strong className="mobile-stat-pill__v metric-cell__main--gold">
                          {formatRangeText(hp.economy.gpm)}
                        </strong>
                      </div>
                      <div className="mobile-stat-pill">
                        <span className="mobile-stat-pill__k">XPM</span>
                        <strong className="mobile-stat-pill__v metric-cell__main--xp">
                          {formatRangeText(hp.economy.xpm)}
                        </strong>
                      </div>
                      <div className="mobile-stat-pill">
                        <span className="mobile-stat-pill__k">CS</span>
                        <span className="mobile-stat-pill__stack">
                          <strong className="mobile-stat-pill__v">
                            {formatRangeText(hp.economy.csTotal)}
                          </strong>
                          <span className="mobile-stat-pill__sub">
                            {formatRangeText(hp.economy.csPerMin, 1)}/min
                          </span>
                        </span>
                      </div>
                      <div className="mobile-stat-pill">
                        <span className="mobile-stat-pill__k">Hero dmg</span>
                        <span className="mobile-stat-pill__stack">
                          <strong className="mobile-stat-pill__v">
                            {Math.round(hp.combat.heroDamage.dpm)} DPM
                          </strong>
                          <span className="mobile-stat-pill__sub">{shares.heroDamage}%</span>
                        </span>
                      </div>
                      <div className="mobile-stat-pill">
                        <span className="mobile-stat-pill__k">Tower dmg</span>
                        <span className="mobile-stat-pill__stack">
                          <strong className="mobile-stat-pill__v">
                            {Math.round(hp.combat.towerDamage.dpm)} DPM
                          </strong>
                          <span className="mobile-stat-pill__sub">{shares.towerDamage}%</span>
                        </span>
                      </div>
                      <div className="mobile-stat-pill">
                        <span className="mobile-stat-pill__k">Taken</span>
                        <span className="mobile-stat-pill__stack">
                          <strong className="mobile-stat-pill__v">
                            {Math.round(hp.combat.damageTaken.dpm)} DPM
                          </strong>
                          <span className="mobile-stat-pill__sub">{shares.damageTaken}%</span>
                        </span>
                      </div>
                      <div className="mobile-stat-pill">
                        <span className="mobile-stat-pill__k">Heal</span>
                        {quietHeal ? (
                          <strong className="mobile-stat-pill__v">—</strong>
                        ) : (
                          <span className="mobile-stat-pill__stack">
                            <strong className="mobile-stat-pill__v">
                              {Math.round(hp.combat.healing.dpm)} HPM
                            </strong>
                            <span className="mobile-stat-pill__sub">{shares.healing}%</span>
                          </span>
                        )}
                      </div>
                    </div>

                    {isExpanded ? (
                      <div className="mobile-hero-card__drawer">
                        <HeroDetailContent
                          hp={hp}
                          prediction={prediction}
                          vocab={vocab}
                          sharePcts={shares}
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
      )}
    </>
  );
}
