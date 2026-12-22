import {
  getAbilityColorKey,
  getAbilityPickedLevels,
  getMaxAbilityRanks,
  type LevelableSkillEntry,
} from "../data/abilityDisplay";
import { isQuietHeal } from "../data/buildFormatting";
import { formatTimingShort } from "../data/itemDisplay";
import type { CombatShareStat, HeroPrediction, PredictedItem, TeamSide } from "../types/oracle";
import { HeroPortraitImg } from "./HeroPortraitImg";
import type { TooltipPayload } from "./FloatingTooltipOverlay";

export function CombatCellContent({
  stat,
  sharePct,
  side,
  showShare,
  unit = "DPM",
}: {
  stat: CombatShareStat;
  sharePct: number;
  side: TeamSide;
  showShare: boolean;
  unit?: "DPM" | "HPM";
}) {
  const rate = Math.round(stat.dpm);
  const pct = Math.max(0, Math.min(100, sharePct));
  const quietHeal = unit === "HPM" && isQuietHeal(stat, showShare);

  if (quietHeal) {
    return <span className="combat-cell__quiet">—</span>;
  }

  return (
    <div className="combat-cell__wrap">
      <div className="combat-cell__top">
        <span className="combat-cell__rate">{rate}</span>
        <span className="combat-cell__unit">{unit}</span>
      </div>
      {showShare ? (
        <div className="combat-cell__share">
          <div className="share-bar">
            <span
              className={`share-bar__fill share-bar__fill--${side}`}
              style={{ width: `${pct}%` }}
            />
          </div>
          <span className="combat-cell__pct">{pct}%</span>
        </div>
      ) : (
        <span className="combat-cell__quiet">—</span>
      )}
    </div>
  );
}

export function CombatMeterRow({
  label,
  stat,
  sharePct,
  side,
  unit,
  showShare,
}: {
  label: string;
  stat: CombatShareStat;
  sharePct: number;
  side: TeamSide;
  unit: "DPM" | "HPM";
  showShare: boolean;
}) {
  const rate = Math.round(stat.dpm);
  const pct = Math.max(0, Math.min(100, sharePct));
  const quietHeal = unit === "HPM" && isQuietHeal(stat, showShare);

  return (
    <div className="combat-meter">
      <div className="combat-meter__head">
        <span className="combat-meter__label">{label}</span>
        {quietHeal ? (
          <span className="combat-meter__quiet">Minimal healing</span>
        ) : (
          <span className="combat-meter__vals measured">
            <strong>{rate}</strong> {unit}
            {showShare ? (
              <span className="combat-meter__share-tag"> · {pct}% of team</span>
            ) : null}
          </span>
        )}
      </div>
      {!quietHeal && showShare ? (
        <div className="share-bar share-bar--wide">
          <span
            className={`share-bar__fill share-bar__fill--${side}`}
            style={{ width: `${pct}%` }}
          />
        </div>
      ) : null}
    </div>
  );
}

export function ItemTileChip({
  item,
  kicker,
  bindTip,
}: {
  item: PredictedItem;
  kicker: string;
  bindTip: (data: TooltipPayload) => Record<string, unknown>;
}) {
  return (
    <span
      tabIndex={0}
      className="item-tile"
      aria-label={`${item.displayName}, ${item.cost.toLocaleString()} gold, ${item.expectedMinute.toFixed(1)} min`}
      {...bindTip({
        kicker,
        title: item.displayName,
        detail: `${item.cost.toLocaleString()} g · ${item.expectedMinute.toFixed(1)} min`,
      })}
    >
      <span className="item-tile__icon">
        <HeroPortraitImg
          src={item.img}
          alt={item.displayName}
          fallbackText={item.displayName.slice(0, 2)}
          width={46}
          height={33}
          decorative
        />
      </span>
      <span className="item-tile__min measured">
        {formatTimingShort(item.expectedMinute)}
      </span>
    </span>
  );
}

export function AbilityPipSummary({
  hp,
  entries,
  bindTip,
  compact = false,
  iconSize,
}: {
  hp: HeroPrediction;
  entries: readonly LevelableSkillEntry[];
  bindTip: (data: TooltipPayload) => Record<string, unknown>;
  compact?: boolean;
  iconSize?: number;
}) {
  const size = iconSize ?? (compact ? 28 : 34);
  return (
    <div className={`ability-pip-row ${compact ? "is-compact" : ""}`}>
      {entries.map((entry) => {
        const pickedLevels = getAbilityPickedLevels(entry, entries, hp.skills);
        const earlyRanks = pickedLevels.filter((lvl) => lvl <= 6).length;
        const totalRanks = getMaxAbilityRanks(hp.hero.id, entry, pickedLevels.length);
        const abName =
          entry.ability?.display_name || entry.ability?.name || `Ability ${entry.shortTag}`;
        const colorKey = getAbilityColorKey(entry.shortTag, entry.isUltimate);
        const levelList =
          pickedLevels.length > 0 ? `Leveled at ${pickedLevels.join(", ")}` : "Not leveled";

        return (
          <div
            key={entry.abilityId}
            tabIndex={0}
            className={`ability-pip-item ${entry.isUltimate ? "is-ult" : ""}`}
            aria-label={`${abName} (${entry.shortTag}): ${levelList}`}
            {...bindTip({
              kicker: entry.isUltimate ? "Ultimate" : undefined,
              title: abName,
              skillBadge: entry.shortTag,
              skillColorKey: colorKey,
              skillLevels: pickedLevels,
            })}
          >
            <span className="ability-pip-item__icon">
              <HeroPortraitImg
                src={entry.ability?.img}
                alt={abName}
                fallbackText={entry.shortTag}
                width={size}
                height={size}
                decorative
              />
            </span>
            <span className="ability-pip-item__dots" aria-hidden="true">
              {Array.from({ length: totalRanks }, (_, idx) => (
                <span
                  key={idx}
                  className={`pip-dot ${idx < earlyRanks ? "is-lit" : ""}`}
                />
              ))}
            </span>
          </div>
        );
      })}
    </div>
  );
}
