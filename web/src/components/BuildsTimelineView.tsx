import { ChevronDown, ChevronRight, ChevronUp } from "lucide-react";

import { layoutTimelineItems } from "../data/buildFormatting";
import { ROLE_NAMES } from "../data/draftPresets";
import { formatTimingShort } from "../data/itemDisplay";
import type { RoundedCombatShares } from "../ml/decoder";
import type { DraftPrediction, VocabJson } from "../types/oracle";
import { ItemTileChip } from "./BuildMetricCells";
import { FactionEmblem, RoleIcon } from "./DotaIcons";
import type { TooltipPayload } from "./FloatingTooltipOverlay";
import { HeroDetailContent } from "./HeroDetailContent";
import { HeroPortraitImg } from "./HeroPortraitImg";
import type { TeamSectionData } from "./ScoreboardView";

interface BuildsTimelineViewProps {
  prediction: DraftPrediction;
  vocab: VocabJson;
  isMobile: boolean;
  teamSections: readonly TeamSectionData[];
  maxItemMinute: number;
  timelineTicks: readonly number[];
  expandedSlotIdx: number | null;
  getSharePcts: (slotIdx: number) => RoundedCombatShares;
  bindTip: (data: TooltipPayload) => Record<string, unknown>;
  onToggleRowExpand: (slotIdx: number) => void;
  onCloseInline: () => void;
}

export function BuildsTimelineView({
  prediction,
  vocab,
  isMobile,
  teamSections,
  maxItemMinute,
  timelineTicks,
  expandedSlotIdx,
  getSharePcts,
  bindTip,
  onToggleRowExpand,
  onCloseInline,
}: BuildsTimelineViewProps) {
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
              const isExpanded = expandedSlotIdx === hp.slotIdx;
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
                          width={40}
                          height={22}
                          decorative
                        />
                      </span>
                      <span className="hero-cell__meta">
                        <span className="hero-cell__name">{hp.hero.display_name}</span>
                        <span className="hero-cell__role">
                          {ROLE_NAMES[hp.position].short}
                        </span>
                      </span>
                    </span>
                    <span className="mobile-hero-card__chevron" aria-hidden="true">
                      {isExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                    </span>
                  </button>
                  <div className="mobile-hero-card__body">
                    {hp.items.length === 0 ? (
                      <span className="muted-note">No key items</span>
                    ) : (
                      <ol className="item-chevron-strip">
                        {hp.items.map((item, idx) => (
                          <li key={`${item.itemToken}-m-${idx}`} className="item-chevron-strip__node">
                            {idx > 0 ? (
                              <ChevronRight
                                size={11}
                                className="item-chevron-strip__arrow"
                                aria-hidden="true"
                              />
                            ) : null}
                            <ItemTileChip
                              item={item}
                              kicker={`${hp.hero.display_name} · #${idx + 1}`}
                              bindTip={bindTip}
                            />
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
    );
  }

  return (
    <div className="timeline-panel builds-table-wrap">
      <div className="timeline-axis-row">
        <div className="timeline-axis-row__corner">Hero</div>
        <div className="timeline-axis-row__scale">
          {timelineTicks.map((tick) => {
            const pct = (tick / maxItemMinute) * 100;
            return (
              <span
                key={tick}
                className={`timeline-axis-tick measured ${tick === 0 ? "is-start" : tick === maxItemMinute ? "is-end" : ""}`}
                style={{ left: `${pct}%` }}
              >
                {tick}m
              </span>
            );
          })}
        </div>
      </div>

      {teamSections.map((section) => (
        <div key={section.side} className="timeline-team-group">
          <div className={`timeline-team-band timeline-team-band--${section.side}`}>
            <FactionEmblem side={section.side} size={14} />
            <span>{section.label}</span>
          </div>

          {section.heroes.map((hp) => {
            const positioned = layoutTimelineItems(hp.items, maxItemMinute);
            const isExpanded = expandedSlotIdx === hp.slotIdx;
            return (
              <div key={hp.slotIdx} className="timeline-hero-block">
                <div className={`timeline-hero-row row-side--${hp.side}`}>
                  <button
                    type="button"
                    className="timeline-hero-row__id"
                    onClick={() => onToggleRowExpand(hp.slotIdx)}
                    aria-expanded={isExpanded}
                  >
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
                        {ROLE_NAMES[hp.position].short}
                      </span>
                    </span>
                  </button>

                  <div className="timeline-lane">
                    {timelineTicks.map((tick) => (
                      <span
                        key={tick}
                        className="timeline-lane__gridline"
                        style={{ left: `${(tick / maxItemMinute) * 100}%` }}
                        aria-hidden="true"
                      />
                    ))}
                    <span className="timeline-lane__baseline" aria-hidden="true" />
                    {positioned.map(({ item, leftPct, tierRow }, idx) => (
                      <span
                        key={`${item.itemToken}-tl-${idx}`}
                        tabIndex={0}
                        className={`timeline-node ${tierRow === 1 ? "is-staggered" : ""}`}
                        style={{ left: `${leftPct}%` }}
                        aria-label={`${hp.hero.display_name}: ${item.displayName} at ${item.expectedMinute.toFixed(1)} min`}
                        {...bindTip({
                          kicker: `${hp.hero.display_name} · #${idx + 1}`,
                          title: item.displayName,
                          detail: `${item.cost.toLocaleString()} g · ${item.expectedMinute.toFixed(1)} min`,
                        })}
                      >
                        <span className="timeline-node__img">
                          <HeroPortraitImg
                            src={item.img}
                            alt={item.displayName}
                            fallbackText={item.displayName.slice(0, 2)}
                            width={32}
                            height={23}
                            decorative
                          />
                        </span>
                        <span className="timeline-node__min measured">
                          {formatTimingShort(item.expectedMinute)}
                        </span>
                      </span>
                    ))}
                  </div>
                </div>

                {isExpanded ? (
                  <div className="timeline-drawer-wrap">
                    <HeroDetailContent
                      hp={hp}
                      prediction={prediction}
                      vocab={vocab}
                      sharePcts={getSharePcts(hp.slotIdx)}
                      bindTip={bindTip}
                      onCloseInline={onCloseInline}
                    />
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}
