import { useEffect, useMemo, useRef, useState } from "react";
import { Check, Copy, X } from "lucide-react";

import { getAbilityColorKey, getLevelableSkillEntries } from "../data/abilityDisplay";
import {
  formatHeroBuildText,
  formatTotalGold,
  getUltCheckpointsForHero,
} from "../data/buildFormatting";
import { ROLE_NAMES } from "../data/draftPresets";
import {
  formatRangeText,
  summarizeEarlySkillBuild,
  type RoundedCombatShares,
} from "../ml/decoder";
import type { DraftPrediction, HeroPrediction, VocabJson } from "../types/oracle";
import { copyTextToClipboard } from "../utils/clipboard";
import { AbilityPipSummary, CombatMeterRow } from "./BuildMetricCells";
import { RoleIcon, TalentTreeGlyph } from "./DotaIcons";
import { renderSlashBreakText, type TooltipPayload } from "./FloatingTooltipOverlay";
import { HeroPortraitImg } from "./HeroPortraitImg";

export function HeroDetailContent({
  hp,
  prediction,
  vocab,
  sharePcts,
  bindTip,
  compact = false,
  onCloseInline,
}: {
  hp: HeroPrediction;
  prediction: DraftPrediction;
  vocab: VocabJson;
  sharePcts: RoundedCombatShares;
  bindTip: (data: TooltipPayload) => Record<string, unknown>;
  compact?: boolean;
  onCloseInline?: () => void;
}) {
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    setCopyState("idle");
  }, [hp.slotIdx, hp.hero.id]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopyBuild = async () => {
    const ok = await copyTextToClipboard(formatHeroBuildText(hp));
    setCopyState(ok ? "copied" : "failed");
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopyState("idle");
    }, 1800);
  };

  const skillEntries = getLevelableSkillEntries(hp.hero, vocab.abilities.by_id);
  const earlySummary = summarizeEarlySkillBuild(hp.hero, hp.skills, vocab.abilities.by_id);
  const totalItemsCost = hp.items.reduce((sum, it) => sum + it.cost, 0);
  const descendingTalents = [...hp.talents].sort((a, b) => b.tier - a.tier);
  const talentByLevelMap = useMemo(() => {
    const map = new Map<number, (typeof hp.talents)[number]>();
    for (const tal of hp.talents) {
      if (tal.tier === 10 || tal.tier === 15) {
        map.set(tal.tier, tal);
      }
    }
    return map;
  }, [hp.talents]);

  const ultCheckpoints = getUltCheckpointsForHero(hp.hero.id);
  const hasBonusTrack =
    talentByLevelMap.size > 0 || hp.skills.some((s) => s.kind === "attribute");

  return (
    <div className={`hero-detail-panel ${compact ? "hero-detail-panel--compact" : ""}`}>
      {compact ? (
        <div className="hero-detail-panel__compact-bar">
          <div className="hero-detail-panel__summary-chips">
            <span className="detail-kpi-chip measured">
              <span className="detail-kpi-chip__k">K/D/A</span>
              <strong>
                {Math.round(hp.economy.kills.mid)}/{Math.round(hp.economy.deaths.mid)}/
                {Math.round(hp.economy.assists.mid)}
              </strong>
            </span>
            <span className="detail-kpi-chip detail-kpi-chip--gold measured">
              <span className="detail-kpi-chip__k">GPM</span>
              <strong>{formatRangeText(hp.economy.gpm)}</strong>
            </span>
            <span className="detail-kpi-chip detail-kpi-chip--xp measured">
              <span className="detail-kpi-chip__k">XPM</span>
              <strong>{formatRangeText(hp.economy.xpm)}</strong>
            </span>
            <button
              type="button"
              className={`btn btn--quiet detail-copy-btn ${copyState === "copied" ? "is-copied" : ""}`}
              onClick={() => void handleCopyBuild()}
              aria-label={`Copy ${hp.hero.display_name} build summary`}
              title="Copy build summary"
            >
              {copyState === "copied" ? (
                <Check size={13} aria-hidden="true" />
              ) : (
                <Copy size={13} aria-hidden="true" />
              )}
              <span>
                {copyState === "copied"
                  ? "Copied!"
                  : copyState === "failed"
                    ? "Copy failed"
                    : "Copy build"}
              </span>
            </button>
          </div>
        </div>
      ) : (
        <div className={`hero-detail-panel__head hero-detail-panel__head--${hp.side}`}>
          <div className="hero-detail-panel__identity">
            <span className="hero-detail-panel__portrait">
              <HeroPortraitImg
                src={hp.hero.img}
                alt={hp.hero.display_name}
                fallbackText={hp.hero.display_name.slice(0, 2)}
                width={80}
                height={45}
                decorative
              />
            </span>
            <div className="hero-detail-panel__title-block">
              <div className="hero-detail-panel__name-row">
                <h3>{hp.hero.display_name}</h3>
                {earlySummary ? (
                  <span
                    className="early-build-pill measured"
                    title="Skill ranks by level 6"
                  >
                    {earlySummary} @ 6
                  </span>
                ) : null}
              </div>
              <p className="hero-detail-panel__subline">
                <span className={`side-label--${hp.side}`}>
                  {hp.side === "radiant" ? "Radiant" : "Dire"}
                </span>
                <span aria-hidden="true">·</span>
                <RoleIcon position={hp.position} size={13} />
                <span>{ROLE_NAMES[hp.position].full}</span>
              </p>
            </div>
          </div>

          <div className="hero-detail-panel__summary-chips">
            <span className="detail-kpi-chip measured">
              <span className="detail-kpi-chip__k">K/D/A</span>
              <strong>
                {Math.round(hp.economy.kills.mid)}/{Math.round(hp.economy.deaths.mid)}/
                {Math.round(hp.economy.assists.mid)}
              </strong>
            </span>
            <span className="detail-kpi-chip detail-kpi-chip--gold measured">
              <span className="detail-kpi-chip__k">GPM</span>
              <strong>{formatRangeText(hp.economy.gpm)}</strong>
            </span>
            <span className="detail-kpi-chip detail-kpi-chip--xp measured">
              <span className="detail-kpi-chip__k">XPM</span>
              <strong>{formatRangeText(hp.economy.xpm)}</strong>
            </span>
            {totalItemsCost > 0 ? (
              <span className="detail-kpi-chip measured">
                <span className="detail-kpi-chip__k">Items</span>
                <strong>{formatTotalGold(totalItemsCost)}</strong>
              </span>
            ) : null}
            <button
              type="button"
              className={`btn btn--quiet detail-copy-btn ${copyState === "copied" ? "is-copied" : ""}`}
              onClick={() => void handleCopyBuild()}
              aria-label={`Copy ${hp.hero.display_name} build summary`}
              title="Copy build summary"
            >
              {copyState === "copied" ? (
                <Check size={13} aria-hidden="true" />
              ) : (
                <Copy size={13} aria-hidden="true" />
              )}
              <span>
                {copyState === "copied"
                  ? "Copied!"
                  : copyState === "failed"
                    ? "Copy failed"
                    : "Copy build"}
              </span>
            </button>
            {onCloseInline ? (
              <button
                type="button"
                className="btn btn--icon detail-inline-close"
                onClick={onCloseInline}
                aria-label={`Collapse ${hp.hero.display_name} details`}
                title="Collapse details"
              >
                <X size={15} aria-hidden="true" />
              </button>
            ) : null}
          </div>
        </div>
      )}

      <div className="focus-bento">
        <div className="detail-block detail-block--staircase">
          <div className="detail-block__head">
            <h4>Skill build</h4>
            <span className="detail-block__sub">Levels 1–18 &amp; Talents</span>
          </div>

          <div className="focus-skill-split">
            <div className="focus-skill-summary">
              <div className="focus-skill-summary__icons">
                <div
                  className="talent-glyph-box"
                  tabIndex={0}
                  aria-label={`Talent choices: ${descendingTalents.map((t) => `Lvl ${t.tier} ${t.displayName}`).join(", ")}`}
                  {...bindTip({
                    talents: descendingTalents,
                  })}
                >
                  <TalentTreeGlyph talents={hp.talents} size={34} />
                </div>
                <AbilityPipSummary hp={hp} entries={skillEntries} bindTip={bindTip} />
              </div>

              <div className="talent-tree">
                {descendingTalents.map((tal) => {
                  const leftOpt = tal.options[0];
                  const rightOpt = tal.options[1];
                  return (
                    <div key={tal.tier} className="talent-tree__row">
                      {leftOpt ? (
                        <span
                          className={`talent-opt talent-opt--left ${leftOpt.chosen ? "is-chosen" : "is-unchosen"}`}
                        >
                          {leftOpt.chosen ? (
                            <Check size={12} className="talent-opt__check" aria-hidden="true" />
                          ) : null}
                          <span>{renderSlashBreakText(leftOpt.displayName)}</span>
                        </span>
                      ) : (
                        <span className="talent-opt is-unchosen">{tal.displayName}</span>
                      )}

                      <span
                        className="talent-tree__tier measured"
                        title={`Level ${tal.tier} talent`}
                      >
                        {tal.tier}
                      </span>

                      {rightOpt ? (
                        <span
                          className={`talent-opt talent-opt--right ${rightOpt.chosen ? "is-chosen" : "is-unchosen"}`}
                        >
                          {rightOpt.chosen ? (
                            <Check size={12} className="talent-opt__check" aria-hidden="true" />
                          ) : null}
                          <span>{renderSlashBreakText(rightOpt.displayName)}</span>
                        </span>
                      ) : (
                        <span className="talent-opt is-unchosen">—</span>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="staircase-wrap">
              <table className="staircase-grid" aria-label={`Level 1 to 18 skill grid for ${hp.hero.display_name}`}>
                <thead>
                  <tr>
                    <th scope="col" className="staircase-grid__head-label">
                      Skill
                    </th>
                    {hp.skills.map((st) => {
                      const isUltCol = ultCheckpoints.has(st.level);
                      return (
                        <th
                          key={st.level}
                          scope="col"
                          className={`measured ${isUltCol ? "is-ult-col" : ""}`}
                        >
                          {st.level}
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  {skillEntries.map((entry) => {
                    const abName =
                      entry.ability?.display_name ||
                      entry.ability?.name ||
                      `Ability ${entry.shortTag}`;
                    const colorKey = getAbilityColorKey(entry.shortTag, entry.isUltimate);
                    return (
                      <tr key={entry.abilityId}>
                        <th scope="row" className="staircase-grid__row-head">
                          <span className="staircase-label">
                            <span
                              className={`ability-matrix__key ability-matrix__key--${colorKey} measured`}
                            >
                              {entry.shortTag}
                            </span>
                            <span className="staircase-label__name">{abName}</span>
                          </span>
                        </th>
                        {hp.skills.map((st) => {
                          const hit =
                            st.kind === "ability" && st.slotClass === entry.origSlotIdx;
                          const isUltCol = ultCheckpoints.has(st.level);
                          return (
                            <td
                              key={st.level}
                              className={`${hit ? "is-picked" : ""} ${isUltCol ? "is-ult-col" : ""}`}
                            >
                              {hit ? (
                                <>
                                  <span
                                    tabIndex={0}
                                    className={`stair-icon ${entry.isUltimate ? "is-ult" : ""}`}
                                    aria-label={`${abName}${st.rank ? ` rank ${st.rank}` : ""} at level ${st.level}`}
                                    {...bindTip({
                                      kicker: `Level ${st.level} · ${entry.shortTag}`,
                                      title: abName,
                                      detail: st.rank ? `Rank ${st.rank}` : undefined,
                                    })}
                                  >
                                    <HeroPortraitImg
                                      src={entry.ability?.img}
                                      alt={abName}
                                      fallbackText={entry.shortTag}
                                      width={24}
                                      height={24}
                                      decorative
                                    />
                                  </span>
                                  <span
                                    className={`matrix-lvl-tag matrix-lvl-tag--slot-${colorKey} measured`}
                                  >
                                    {st.level}
                                  </span>
                                </>
                              ) : null}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}

                  {hasBonusTrack ? (
                    <tr>
                      <th scope="row" className="staircase-grid__row-head">
                        <span className="staircase-label">
                          <span className="ability-matrix__key ability-matrix__key--talent measured">
                            T
                          </span>
                          <span className="staircase-label__name">Talents / Stats</span>
                        </span>
                      </th>
                      {hp.skills.map((st) => {
                        const isAttr = st.kind === "attribute";
                        const matchedTal = talentByLevelMap.get(st.level);
                        const hasTalent = Boolean(matchedTal);
                        const isUltCol = ultCheckpoints.has(st.level);
                        return (
                          <td
                            key={st.level}
                            className={`${hasTalent ? "is-picked-talent" : ""} ${isAttr ? "is-picked-attr" : ""} ${isUltCol ? "is-ult-col" : ""}`}
                          >
                            {hasTalent && isAttr ? (
                              <div className="stair-dual-bonus">
                                <span
                                  tabIndex={0}
                                  className="stair-talent-badge"
                                  aria-label={`Level ${st.level} talent${matchedTal ? `: ${matchedTal.displayName}` : ""}`}
                                  {...bindTip({
                                    kicker: `Level ${st.level} Talent`,
                                    title: matchedTal?.displayName ?? "Talent choice",
                                  })}
                                >
                                  <TalentTreeGlyph
                                    talents={hp.talents}
                                    size={18}
                                    highlightTier={matchedTal?.tier}
                                  />
                                </span>
                                <span
                                  tabIndex={0}
                                  className="stair-attr-badge measured"
                                  aria-label={`Level ${st.level}: All attributes +2`}
                                  {...bindTip({
                                    kicker: `Level ${st.level}`,
                                    title: "Attribute Bonus (+2)",
                                  })}
                                >
                                  +2
                                </span>
                                <span className="matrix-lvl-tag matrix-lvl-tag--talent measured">
                                  {st.level}T
                                </span>
                                <span className="matrix-lvl-tag matrix-lvl-tag--attr measured">
                                  +2
                                </span>
                              </div>
                            ) : hasTalent ? (
                              <>
                                <span
                                  tabIndex={0}
                                  className="stair-talent-badge"
                                  aria-label={`Level ${st.level} talent${matchedTal ? `: ${matchedTal.displayName}` : ""}`}
                                  {...bindTip({
                                    kicker: `Level ${st.level} Talent`,
                                    title: matchedTal?.displayName ?? "Talent choice",
                                  })}
                                >
                                  <TalentTreeGlyph
                                    talents={hp.talents}
                                    size={20}
                                    highlightTier={matchedTal?.tier}
                                  />
                                </span>
                                <span className="matrix-lvl-tag matrix-lvl-tag--talent measured">
                                  {st.level}T
                                </span>
                                <span className="matrix-lvl-tag matrix-lvl-tag--attr measured">
                                  +2
                                </span>
                              </>
                            ) : isAttr ? (
                              <>
                                <span
                                  tabIndex={0}
                                  className="stair-attr-badge measured"
                                  aria-label={`Level ${st.level}: All attributes +2`}
                                  {...bindTip({
                                    kicker: `Level ${st.level}`,
                                    title: "Attribute Bonus (+2)",
                                  })}
                                >
                                  +2
                                </span>
                                <span className="matrix-lvl-tag matrix-lvl-tag--attr measured">
                                  {st.level}
                                </span>
                              </>
                            ) : null}
                          </td>
                        );
                      })}
                    </tr>
                  ) : null}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div className="detail-block detail-block--items">
          <div className="detail-block__head">
            <h4>Item progression</h4>
            {totalItemsCost > 0 ? (
              <span className="detail-block__sub measured">
                {totalItemsCost.toLocaleString()} g total
              </span>
            ) : null}
          </div>
          {hp.items.length === 0 ? (
            <p className="muted-note">No key items in this build.</p>
          ) : (
            <ol className="detail-items-list">
              {hp.items.map((item, idx) => (
                <li key={`${item.itemToken}-${idx}`} className="detail-item-row">
                  <span className="detail-item-row__step measured">{idx + 1}</span>
                  <span className="detail-item-row__img">
                    <HeroPortraitImg
                      src={item.img}
                      alt={item.displayName}
                      fallbackText={item.displayName.slice(0, 2)}
                      width={36}
                      height={26}
                      decorative
                    />
                  </span>
                  <span className="detail-item-row__name">{item.displayName}</span>
                  <span className="detail-item-row__leader" aria-hidden="true" />
                  <span className="detail-item-row__meta measured">
                    <span className="detail-item-row__cost">{item.cost.toLocaleString()} g</span>
                    <span className="detail-item-row__time">
                      {item.expectedMinute.toFixed(1)} min
                    </span>
                  </span>
                </li>
              ))}
            </ol>
          )}
        </div>

        <div className="detail-block detail-block--stats">
          <div className="detail-block__head">
            <h4>Economy &amp; combat impact</h4>
            <span className="detail-block__sub measured">
              {prediction.matchPaceMinutes === 0
                ? `Over ~${Math.round(prediction.effectiveDurationMinutes)} min`
                : `Over ${prediction.matchPaceMinutes} min`}
            </span>
          </div>

          <div className="econ-grid">
            <div className="econ-stat econ-stat--gold">
              <span className="econ-stat__label">GPM</span>
              <span className="econ-stat__val measured">
                {formatRangeText(hp.economy.gpm)}
              </span>
            </div>
            <div className="econ-stat econ-stat--xp">
              <span className="econ-stat__label">XPM</span>
              <span className="econ-stat__val measured">
                {formatRangeText(hp.economy.xpm)}
              </span>
            </div>
            <div className="econ-stat">
              <span className="econ-stat__label">CS</span>
              <span className="econ-stat__val measured">
                {formatRangeText(hp.economy.csTotal)}
              </span>
              <span className="econ-stat__sub measured">
                {formatRangeText(hp.economy.csPerMin, 1)}/min
              </span>
            </div>
            <div className="econ-stat">
              <span className="econ-stat__label">Kills</span>
              <span className="econ-stat__val econ-stat__val--k measured">
                {formatRangeText(hp.economy.kills)}
              </span>
            </div>
            <div className="econ-stat">
              <span className="econ-stat__label">Deaths</span>
              <span className="econ-stat__val econ-stat__val--d measured">
                {formatRangeText(hp.economy.deaths)}
              </span>
            </div>
            <div className="econ-stat">
              <span className="econ-stat__label">Assists</span>
              <span className="econ-stat__val measured">
                {formatRangeText(hp.economy.assists)}
              </span>
            </div>
          </div>

          <div className="combat-meters">
            <CombatMeterRow
              label="Hero damage"
              stat={hp.combat.heroDamage}
              sharePct={sharePcts.heroDamage}
              side={hp.side}
              unit="DPM"
              showShare
            />
            <CombatMeterRow
              label="Tower damage"
              stat={hp.combat.towerDamage}
              sharePct={sharePcts.towerDamage}
              side={hp.side}
              unit="DPM"
              showShare
            />
            <CombatMeterRow
              label="Damage taken"
              stat={hp.combat.damageTaken}
              sharePct={sharePcts.damageTaken}
              side={hp.side}
              unit="DPM"
              showShare
            />
            <CombatMeterRow
              label="Healing"
              stat={hp.combat.healing}
              sharePct={sharePcts.healing}
              side={hp.side}
              unit="HPM"
              showShare={hp.combat.showHealingShare}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
