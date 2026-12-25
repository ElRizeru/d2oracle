import { Fragment } from "react";
import { ChevronRight } from "lucide-react";

import { getAbilityColorKey } from "../data/abilityDisplay";
import {
  LEVELS_1_TO_18,
  STANDARD_ULT_LEVEL_CHECKPOINTS,
  getUltCheckpointsForHero,
} from "../data/buildFormatting";
import { ROLE_NAMES } from "../data/draftPresets";
import { summarizeEarlySkillBuild } from "../ml/decoder";
import type { HeroPrediction, VocabJson } from "../types/oracle";
import { FactionEmblem, RoleIcon, TalentTreeGlyph } from "./DotaIcons";
import type { TooltipPayload } from "./FloatingTooltipOverlay";
import { HeroPortraitImg } from "./HeroPortraitImg";
import type { TeamSectionData } from "./ScoreboardView";

interface BuildsAbilitiesViewProps {
  vocab: VocabJson;
  isMobile: boolean;
  teamSections: readonly TeamSectionData[];
  bindTip: (data: TooltipPayload) => Record<string, unknown>;
  onSelectHeroFocus: (slotIdx: number) => void;
}

function AbilitiesLevelCells({
  hp,
  bindTip,
}: {
  hp: HeroPrediction;
  bindTip: (data: TooltipPayload) => Record<string, unknown>;
}) {
  const talentByTier = new Map<number, (typeof hp.talents)[number]>(
    hp.talents.map((t) => [t.tier, t]),
  );
  const ultCheckpoints = getUltCheckpointsForHero(hp.hero.id);

  return (
    <>
      {hp.skills.map((step) => {
        const isUltCol = ultCheckpoints.has(step.level);
        const pairedTalent =
          step.level === 10 || step.level === 15 ? talentByTier.get(step.level) : undefined;
        const renderPairedTalent = () =>
          pairedTalent ? (
            <span
              tabIndex={0}
              className="ab-grid__talent ab-grid__talent--paired"
              aria-label={`Level ${step.level} talent: ${pairedTalent.displayName}`}
              {...bindTip({
                kicker: `Level ${step.level} Talent`,
                title: pairedTalent.displayName,
              })}
            >
              <TalentTreeGlyph
                talents={hp.talents}
                size={16}
                highlightTier={pairedTalent.tier}
              />
            </span>
          ) : null;

        if (step.kind === "attribute") {
          const attrNode = (
            <span
              tabIndex={0}
              className="ab-grid__attr measured"
              aria-label={`Level ${step.level}: Attribute Bonus +2`}
              {...bindTip({
                kicker: `Level ${step.level}`,
                title: "Attribute Bonus (+2)",
              })}
            >
              +2
            </span>
          );
          return (
            <td key={step.level} className={`ab-grid__cell ${isUltCol ? "is-ult-col" : ""}`}>
              {pairedTalent ? (
                <div className="ab-grid__stack">
                  {attrNode}
                  {renderPairedTalent()}
                </div>
              ) : (
                attrNode
              )}
            </td>
          );
        }

        const colorKey = getAbilityColorKey(step.shortTag, step.isUltimate);
        const skillNode = (
          <span
            tabIndex={0}
            className={`ab-grid__skill ${step.isUltimate ? "is-ult" : ""}`}
            aria-label={`Level ${step.level}: ${step.label}${step.rank ? ` (Rank ${step.rank})` : ""}`}
            {...bindTip({
              kicker: `Level ${step.level} · ${step.shortTag}`,
              title: step.label,
              detail: step.rank ? `Rank ${step.rank}` : undefined,
            })}
          >
            <HeroPortraitImg
              src={step.img}
              alt={step.label}
              fallbackText={step.shortTag}
              width={26}
              height={26}
              decorative
            />
            <span className={`ab-grid__tag ab-grid__tag--${colorKey} measured`} aria-hidden="true">
              {step.shortTag}
            </span>
          </span>
        );
        return (
          <td key={step.level} className={`ab-grid__cell ${isUltCol ? "is-ult-col" : ""}`}>
            {pairedTalent ? (
              <div className="ab-grid__stack">
                {skillNode}
                {renderPairedTalent()}
              </div>
            ) : (
              skillNode
            )}
          </td>
        );
      })}
    </>
  );
}

export function BuildsAbilitiesView({
  vocab,
  isMobile,
  teamSections,
  bindTip,
  onSelectHeroFocus,
}: BuildsAbilitiesViewProps) {
  if (isMobile) {
    return (
      <div className="mobile-forecast-cards">
        {teamSections.map((section) => (
          <div key={section.side} className="mobile-team-group">
            <div className={`mobile-team-group__head mobile-team-group__head--${section.side}`}>
              <FactionEmblem side={section.side} size={14} />
              <span>{section.label}</span>
            </div>
            {section.heroes.map((hp) => {
              const earlySummary = summarizeEarlySkillBuild(
                hp.hero,
                hp.skills,
                vocab.abilities.by_id,
              );
              return (
                <article key={hp.slotIdx} className={`mobile-hero-card mobile-hero-card--${hp.side}`}>
                  <button
                    type="button"
                    className="mobile-hero-card__head"
                    onClick={() => onSelectHeroFocus(hp.slotIdx)}
                  >
                    <span className="mobile-hero-card__id">
                      <RoleIcon position={hp.position} size={14} />
                      <span className="hero-cell__thumb">
                        <HeroPortraitImg
                          src={hp.hero.img}
                          alt={hp.hero.display_name}
                          fallbackText={hp.hero.display_name.slice(0, 2)}
                          width={40}
                          height={22}
                          decorative
                        />
                      </span>
                      <span className="hero-cell__meta">
                        <span className="hero-cell__name">{hp.hero.display_name}</span>
                        {earlySummary ? (
                          <span className="hero-cell__build-code measured">{earlySummary}</span>
                        ) : null}
                      </span>
                    </span>
                    <ChevronRight
                      size={15}
                      className="mobile-hero-card__chevron"
                      aria-hidden="true"
                    />
                  </button>
                  <div className="mobile-hero-card__body">
                    <ol className="mobile-skill-sequence">
                      {hp.skills.flatMap((step) => {
                        const colorKey =
                          step.kind === "ability"
                            ? getAbilityColorKey(step.shortTag, step.isUltimate)
                            : step.kind;
                        const nodes = [
                          <li
                            key={step.level}
                            className={`mobile-skill-chip mobile-skill-chip--${colorKey} measured`}
                            title={
                              step.kind === "attribute"
                                ? `Level ${step.level}: Attribute Bonus (+2)`
                                : `Level ${step.level}: ${step.label}${step.rank ? ` (Rank ${step.rank})` : ""}`
                            }
                          >
                            <span className="mobile-skill-chip__lvl">{step.level}</span>
                            <span>{step.shortTag}</span>
                          </li>,
                        ];
                        const pairedTal =
                          step.level === 10 || step.level === 15
                            ? hp.talents.find((t) => t.tier === step.level)
                            : undefined;
                        if (pairedTal) {
                          nodes.push(
                            <li
                              key={`${step.level}-talent`}
                              className="mobile-skill-chip mobile-skill-chip--talent measured"
                              title={`Level ${step.level} Talent: ${pairedTal.displayName}`}
                            >
                              <span className="mobile-skill-chip__lvl">{step.level}</span>
                              <span>T</span>
                            </li>,
                          );
                        }
                        return nodes;
                      })}
                    </ol>
                  </div>
                </article>
              );
            })}
          </div>
        ))}
      </div>
    );
  }

  return (
    <div className="builds-table-wrap">
      <table className="builds-table abilities-grid-table">
        <thead>
          <tr>
            <th scope="col">Hero</th>
            {LEVELS_1_TO_18.map((lvl) => (
              <th
                key={lvl}
                scope="col"
                className={`ab-grid__th measured ${STANDARD_ULT_LEVEL_CHECKPOINTS.has(lvl) ? "is-ult-col" : ""}`}
              >
                {lvl}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {teamSections.map((section, sIdx) => (
            <Fragment key={section.side}>
              {sIdx > 0 ? (
                <tr className="team-spacer-row" aria-hidden="true">
                  <td colSpan={19} />
                </tr>
              ) : null}
              <tr className={`team-band-row team-band-row--${section.side}`}>
                <th scope="colgroup" colSpan={19}>
                  <span className="team-band-row__inner">
                    <FactionEmblem side={section.side} size={15} />
                    <span className="team-band-row__label">{section.label}</span>
                  </span>
                </th>
              </tr>
              {section.heroes.map((hp) => {
                const earlySummary = summarizeEarlySkillBuild(
                  hp.hero,
                  hp.skills,
                  vocab.abilities.by_id,
                );
                return (
                  <tr key={hp.slotIdx} className={`row-side--${hp.side}`}>
                    <th scope="row" className="hero-cell">
                      <button
                        type="button"
                        className="hero-row-trigger"
                        onClick={() => onSelectHeroFocus(hp.slotIdx)}
                        title={`Open ${hp.hero.display_name} in Focus`}
                      >
                        <span className="hero-cell__role-icon" aria-hidden="true">
                          <RoleIcon position={hp.position} size={14} />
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
                          <span className="hero-cell__name">{hp.hero.display_name}</span>
                          <span className="hero-cell__sub">
                            {earlySummary ? (
                              <span className="hero-cell__build-code measured">
                                {earlySummary}
                              </span>
                            ) : (
                              <span className="hero-cell__role">
                                {ROLE_NAMES[hp.position].short}
                              </span>
                            )}
                          </span>
                        </span>
                      </button>
                    </th>
                    <AbilitiesLevelCells hp={hp} bindTip={bindTip} />
                  </tr>
                );
              })}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  );
}
