import * as ort from "onnxruntime-web/wasm";

import type {
  DraftPrediction,
  DraftSlot,
  HeroMeta,
  HeroPrediction,
  HeroSuggestion,
  MatchPaceOption,
  ModelConfigJson,
  VocabJson,
} from "../types/oracle";
import {
  BOS_ITEM_ID,
  EOS_ITEM_ID,
  decodeCombatStats,
  decodeEconomyStatsForDuration,
  decodeItemsGreedy,
  decodeLanes,
  decodeSkillBuild1To18,
  decodeTalentChoices,
  resolvePredictedItems,
  sanitizeFinite,
  type ItemDecoderRunner,
} from "./decoder";
import { configureOrtEnvironment, normalizeModelBaseUrl } from "./ortSetup";

export const EXPECTED_MODEL_SCHEMA_VERSION = 2;
export const EXPECTED_ENCODER_ARCH_VERSION = 5;
export const SUPPORTED_ENCODER_ARCH_VERSIONS = new Set<number>([3, 4, 5]);
export const EXPECTED_PARQUET_SCHEMA_VERSION = 2;
export const EXPECTED_VOCAB_SCHEMA_VERSION = 2;

export const MODEL_CACHE_NAME = "d2oracle-models-v2";
const LEGACY_MODEL_CACHE_NAMES = ["d2oracle-models-v1"] as const;
let legacyCachesPurged = false;

export interface LoadedOracleMetadata {
  baseUrl: string;
  vocab: VocabJson;
  modelConfig: ModelConfigJson;
  heroesList: HeroMeta[];
  cacheVersionKey: string;
}

export interface LoadedOracleBundle extends LoadedOracleMetadata {
  encoderSession: ort.InferenceSession;
  decoderSession: ort.InferenceSession;
}

const metadataCache = new Map<string, LoadedOracleMetadata>();
const inFlightMetadata = new Map<string, Promise<LoadedOracleMetadata>>();

const bundleCache = new Map<string, LoadedOracleBundle>();
const inFlightBundles = new Map<string, Promise<LoadedOracleBundle>>();

export function makeCacheVersionKey(modelConfig: ModelConfigJson): string {
  const trainedAt = modelConfig.model_summary?.trained_at_utc ?? "0";
  const arch = modelConfig.encoder_arch_version ?? 0;
  return `${modelConfig.game_version_id}_a${arch}_${trainedAt}`;
}

export function makeVersionedCacheUrl(assetUrl: string, versionKey: string): string {
  const sep = assetUrl.includes("?") ? "&" : "?";
  return `${assetUrl}${sep}v=${encodeURIComponent(versionKey)}`;
}

async function openModelCache(): Promise<Cache | null> {
  if (typeof caches === "undefined" || !caches?.open) {
    return null;
  }
  if (!legacyCachesPurged) {
    legacyCachesPurged = true;
    void Promise.all(
      LEGACY_MODEL_CACHE_NAMES.map((name) => caches.delete(name).catch(() => false)),
    );
  }
  try {
    return await caches.open(MODEL_CACHE_NAME);
  } catch {
    return null;
  }
}

async function deleteCachedAsset(assetUrl: string, versionKey: string): Promise<void> {
  const cache = await openModelCache();
  if (!cache) return;
  try {
    await cache.delete(makeVersionedCacheUrl(assetUrl, versionKey));
  } catch {
    // Non-fatal cache housekeeping failure.
  }
}

async function evictStaleCacheEntries(
  cache: Cache,
  assetUrl: string,
  activeCacheUrl: string,
): Promise<void> {
  try {
    const keys = await cache.keys();
    const sep = assetUrl.includes("?") ? "&" : "?";
    const prefix = `${assetUrl}${sep}v=`;
    await Promise.all(
      keys
        .filter((req) => req.url.startsWith(prefix) && req.url !== activeCacheUrl)
        .map((req) => cache.delete(req)),
    );
  } catch {
    // Non-fatal cache housekeeping failure.
  }
}

async function fetchJsonChecked<T>(
  url: string,
  label: string,
  init?: RequestInit,
): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${label} (${res.status} ${res.statusText}) at ${url}`);
  }
  return (await res.json()) as T;
}

async function fetchJsonCached<T>(
  url: string,
  label: string,
  versionKey: string,
  forceReload: boolean,
): Promise<T> {
  const cache = await openModelCache();
  const cacheUrl = makeVersionedCacheUrl(url, versionKey);

  if (cache && !forceReload) {
    try {
      const hit = await cache.match(cacheUrl);
      if (hit && hit.ok) {
        return (await hit.json()) as T;
      }
    } catch {
      // Fall through to network fetch.
    }
  }

  // Fetch the versioned URL with no-cache so browser HTTP disk cache or CDN
  // edge cache from an earlier deploy can never poison CacheStorage under a new versionKey.
  const res = await fetch(cacheUrl, { cache: "no-cache" });
  if (!res.ok) {
    throw new Error(`Failed to fetch ${label} (${res.status} ${res.statusText}) at ${url}`);
  }
  if (cache) {
    try {
      await cache.put(cacheUrl, res.clone());
      void evictStaleCacheEntries(cache, url, cacheUrl);
    } catch {
      // Quota or opaque response errors are non-fatal.
    }
  }
  return (await res.json()) as T;
}

async function fetchBinaryCached(
  url: string,
  label: string,
  versionKey: string,
  forceReload: boolean,
): Promise<Uint8Array> {
  const cache = await openModelCache();
  const cacheUrl = makeVersionedCacheUrl(url, versionKey);

  if (cache && !forceReload) {
    try {
      const hit = await cache.match(cacheUrl);
      if (hit && hit.ok) {
        const buf = await hit.arrayBuffer();
        return new Uint8Array(buf);
      }
    } catch {
      // Fall through to network fetch.
    }
  }

  // Fetch the versioned URL with no-cache so stale HTTP/CDN binaries from an
  // earlier deploy can never be stored under the new versionKey.
  const res = await fetch(cacheUrl, { cache: "no-cache" });
  if (!res.ok) {
    throw new Error(`Failed to fetch ${label} (${res.status} ${res.statusText}) at ${url}`);
  }
  if (cache) {
    try {
      await cache.put(cacheUrl, res.clone());
      void evictStaleCacheEntries(cache, url, cacheUrl);
    } catch {
      // Quota or opaque response errors are non-fatal.
    }
  }
  const buf = await res.arrayBuffer();
  return new Uint8Array(buf);
}

function releaseSessionsSafely(bundle: LoadedOracleBundle | undefined): void {
  if (!bundle) return;
  try {
    void bundle.encoderSession.release?.().catch(() => {});
  } catch {
    // Ignore session release errors.
  }
  try {
    void bundle.decoderSession.release?.().catch(() => {});
  } catch {
    // Ignore session release errors.
  }
}

export function validateBundleMetadata(
  vocab: VocabJson,
  modelConfig: ModelConfigJson,
): void {
  if (!vocab.heroes?.by_id || !vocab.items?.idx_to_id || !vocab.abilities?.by_id) {
    throw new Error("Loaded vocab.json is missing heroes, items, or abilities lookup tables.");
  }
  if (vocab.schema_version !== EXPECTED_VOCAB_SCHEMA_VERSION) {
    throw new Error(
      `Unsupported vocab schema version ${String(vocab.schema_version)} (expected v${EXPECTED_VOCAB_SCHEMA_VERSION}).`,
    );
  }
  if (modelConfig.model_schema_version !== EXPECTED_MODEL_SCHEMA_VERSION) {
    throw new Error(
      `Incompatible model bundle version (${String(modelConfig.model_schema_version ?? 1)}); expected v${EXPECTED_MODEL_SCHEMA_VERSION}. Reload with updated v2 patch bundle files.`,
    );
  }
  if (
    typeof modelConfig.encoder_arch_version !== "number" ||
    !SUPPORTED_ENCODER_ARCH_VERSIONS.has(modelConfig.encoder_arch_version)
  ) {
    throw new Error(
      `Incompatible encoder architecture version (${String(modelConfig.encoder_arch_version)}); expected v3, v4, or v${EXPECTED_ENCODER_ARCH_VERSION}. Reload with updated v2 patch bundle files.`,
    );
  }
  if (modelConfig.parquet_schema_version !== EXPECTED_PARQUET_SCHEMA_VERSION) {
    throw new Error(
      `Incompatible dataset schema version (${String(modelConfig.parquet_schema_version)}); expected v${EXPECTED_PARQUET_SCHEMA_VERSION}.`,
    );
  }
  if (modelConfig.vocab_schema_version !== EXPECTED_VOCAB_SCHEMA_VERSION) {
    throw new Error(
      `Incompatible bundle vocab schema version (${String(modelConfig.vocab_schema_version)}); expected v${EXPECTED_VOCAB_SCHEMA_VERSION}.`,
    );
  }
  if (
    typeof modelConfig.d_model !== "number" ||
    typeof modelConfig.max_item_len !== "number" ||
    typeof modelConfig.num_skill_classes !== "number" ||
    !modelConfig.target_scales ||
    typeof modelConfig.target_scales.heal_share_min_team_sum !== "number"
  ) {
    throw new Error("Loaded model_config.json has invalid architecture or target_scales metadata.");
  }
  if (vocab.game_version_id !== modelConfig.game_version_id) {
    throw new Error(
      `Patch mismatch: vocab is patch ${vocab.game_version_name}, model is patch ${modelConfig.game_version_name}.`,
    );
  }
}

export async function loadOracleMetadata(
  rawBaseUrl: string = "./models",
  forceReload: boolean = false,
): Promise<LoadedOracleMetadata> {
  const baseUrl = normalizeModelBaseUrl(rawBaseUrl);

  if (!forceReload) {
    const cached = metadataCache.get(baseUrl);
    if (cached) {
      return cached;
    }
    const existing = inFlightMetadata.get(baseUrl);
    if (existing) {
      return existing;
    }
  }

  const task = (async (): Promise<LoadedOracleMetadata> => {
    const modelConfig = await fetchJsonChecked<ModelConfigJson>(
      `${baseUrl}/model_config.json`,
      "model_config.json",
      { cache: "no-cache" },
    );
    const cacheVersionKey = makeCacheVersionKey(modelConfig);
    const vocabUrl = `${baseUrl}/vocab.json`;
    const vocab = await fetchJsonCached<VocabJson>(
      vocabUrl,
      "vocab.json",
      cacheVersionKey,
      forceReload,
    );

    try {
      validateBundleMetadata(vocab, modelConfig);
    } catch (err) {
      await deleteCachedAsset(vocabUrl, cacheVersionKey);
      throw err;
    }

    const heroesList = Object.values(vocab.heroes.by_id).sort((a, b) =>
      a.display_name.localeCompare(b.display_name),
    );

    const meta: LoadedOracleMetadata = {
      baseUrl,
      vocab,
      modelConfig,
      heroesList,
      cacheVersionKey,
    };
    metadataCache.set(baseUrl, meta);
    return meta;
  })();

  inFlightMetadata.set(baseUrl, task);
  try {
    return await task;
  } finally {
    if (inFlightMetadata.get(baseUrl) === task) {
      inFlightMetadata.delete(baseUrl);
    }
  }
}

export async function loadOracleSessions(
  meta: LoadedOracleMetadata,
  forceReload: boolean = false,
): Promise<LoadedOracleBundle> {
  configureOrtEnvironment(ort);
  const { baseUrl, cacheVersionKey } = meta;

  if (!forceReload) {
    const cached = bundleCache.get(baseUrl);
    if (cached && cached.cacheVersionKey === cacheVersionKey) {
      return cached;
    }
    const existing = inFlightBundles.get(baseUrl);
    if (existing) {
      return existing;
    }
  }

  const task = (async (): Promise<LoadedOracleBundle> => {
    const encoderUrl = `${baseUrl}/d2oracle_encoder.onnx`;
    const decoderUrl = `${baseUrl}/d2oracle_item_decoder.onnx`;
    const [encoderBytes, decoderBytes] = await Promise.all([
      fetchBinaryCached(
        encoderUrl,
        "d2oracle_encoder.onnx",
        cacheVersionKey,
        forceReload,
      ),
      fetchBinaryCached(
        decoderUrl,
        "d2oracle_item_decoder.onnx",
        cacheVersionKey,
        forceReload,
      ),
    ]);

    const sessionOptions: ort.InferenceSession.SessionOptions = {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    };

    let encoderSession: ort.InferenceSession;
    let decoderSession: ort.InferenceSession;
    try {
      [encoderSession, decoderSession] = await Promise.all([
        ort.InferenceSession.create(encoderBytes, sessionOptions),
        ort.InferenceSession.create(decoderBytes, sessionOptions),
      ]);
    } catch (err) {
      await Promise.all([
        deleteCachedAsset(encoderUrl, cacheVersionKey),
        deleteCachedAsset(decoderUrl, cacheVersionKey),
      ]);
      throw err;
    }

    const prevBundle = bundleCache.get(baseUrl);
    const bundle: LoadedOracleBundle = {
      ...meta,
      encoderSession,
      decoderSession,
    };
    bundleCache.set(baseUrl, bundle);

    if (prevBundle && prevBundle !== bundle) {
      releaseSessionsSafely(prevBundle);
    }
    return bundle;
  })();

  inFlightBundles.set(baseUrl, task);
  try {
    return await task;
  } finally {
    if (inFlightBundles.get(baseUrl) === task) {
      inFlightBundles.delete(baseUrl);
    }
  }
}

export async function loadOracleBundle(
  rawBaseUrl: string = "./models",
  forceReload: boolean = false,
): Promise<LoadedOracleBundle> {
  const baseUrl = normalizeModelBaseUrl(rawBaseUrl);

  if (!forceReload) {
    const cached = bundleCache.get(baseUrl);
    if (cached) {
      return cached;
    }
    const existing = inFlightBundles.get(baseUrl);
    if (existing) {
      return existing;
    }
  }

  const meta = await loadOracleMetadata(baseUrl, forceReload);
  return loadOracleSessions(meta, forceReload);
}

export async function predictDraft(
  bundle: LoadedOracleBundle,
  slots: readonly DraftSlot[],
  matchPace: MatchPaceOption = 0,
): Promise<DraftPrediction> {
  if (slots.length !== 10) {
    throw new Error(`Expected 10 draft slots, received ${slots.length}.`);
  }

  const ordered = [...slots].sort((a, b) => a.slotIdx - b.slotIdx);
  const resolvedHeroes: HeroMeta[] = [];
  const heroIdxArr = new BigInt64Array(10);
  const isRadArr = new BigInt64Array(10);
  const posIdxArr = new BigInt64Array(10);

  for (let i = 0; i < 10; i++) {
    const slot = ordered[i]!;
    if (slot.heroId === null) {
      throw new Error(`Draft slot ${slot.side} Pos ${slot.position} has no hero selected.`);
    }
    const heroMeta = bundle.vocab.heroes.by_id[String(slot.heroId)];
    const mappedIdx = bundle.vocab.heroes.id_to_idx[String(slot.heroId)];
    if (!heroMeta || mappedIdx === undefined) {
      throw new Error(`Hero ID ${slot.heroId} was not found in active patch vocabulary.`);
    }
    resolvedHeroes.push(heroMeta);
    heroIdxArr[i] = BigInt(mappedIdx);
    isRadArr[i] = BigInt(slot.side === "radiant" ? 1 : 0);
    posIdxArr[i] = BigInt(slot.position - 1);
  }

  const durOverrideArr = new Float32Array([matchPace]);

  const encOutputs = await bundle.encoderSession.run({
    hero_idx: new ort.Tensor("int64", heroIdxArr, [1, 10]),
    is_radiant: new ort.Tensor("int64", isRadArr, [1, 10]),
    pos_idx: new ort.Tensor("int64", posIdxArr, [1, 10]),
    duration_override: new ort.Tensor("float32", durOverrideArr, [1]),
  });

  const winProbTensor = encOutputs.win_prob;
  const durTensor = encOutputs.duration_quantiles;
  const laneTensor = encOutputs.lane_probs;
  const lead10Tensor = encOutputs.lead10;
  const combatRatesTensor = encOutputs.combat_rates;
  const combatSharesTensor = encOutputs.combat_shares;
  const econTensor = encOutputs.econ_kda_quantiles;
  const skillTensor = encOutputs.skill_logits;
  const talentTensor = encOutputs.talent_logits;
  const memTensor = encOutputs.slot_memory;

  if (
    !winProbTensor ||
    !durTensor ||
    !laneTensor ||
    !lead10Tensor ||
    !combatRatesTensor ||
    !combatSharesTensor ||
    !econTensor ||
    !skillTensor ||
    !talentTensor ||
    !memTensor
  ) {
    throw new Error("Model outputs are incomplete for v2 draft bundle.");
  }

  const winProbArr = winProbTensor.data as Float32Array;
  const durArr = durTensor.data as Float32Array;
  const laneArr = laneTensor.data as Float32Array;
  const lead10Arr = lead10Tensor.data as Float32Array;
  const combatRatesArr = combatRatesTensor.data as Float32Array;
  const combatSharesArr = combatSharesTensor.data as Float32Array;
  const econArr = econTensor.data as Float32Array;
  const skillArr = skillTensor.data as Float32Array;
  const talentArr = talentTensor.data as Float32Array;
  const memArr = memTensor.data as Float32Array;

  const decoderRunner: ItemDecoderRunner = async (
    slotMemoryFlat,
    batchSize,
    dModel,
    targetSlotIdx,
    itemSeq,
    seqLen,
  ) => {
    const decOut = await bundle.decoderSession.run({
      slot_memory: new ort.Tensor("float32", slotMemoryFlat, [batchSize, 10, dModel]),
      target_slot_idx: new ort.Tensor("int64", targetSlotIdx, [batchSize]),
      item_seq: new ort.Tensor("int64", itemSeq, [batchSize, seqLen]),
    });
    const logitsT = decOut.next_item_logits;
    const minT = decOut.next_item_minutes;
    if (!logitsT || !minT) {
      throw new Error("Item decoder outputs are incomplete.");
    }
    return {
      logits: logitsT.data as Float32Array,
      minutes: minT.data as Float32Array,
    };
  };

  const maxSteps = Math.max(1, bundle.modelConfig.max_item_len - 1);
  const eosPenalty = bundle.modelConfig.eos_logit_penalty ?? 0;
  const eosStopProb: number | readonly number[] =
    Array.isArray(bundle.modelConfig.eos_stop_prob_by_pos) &&
    bundle.modelConfig.eos_stop_prob_by_pos.length >= 5
      ? bundle.modelConfig.eos_stop_prob_by_pos
      : (bundle.modelConfig.eos_stop_prob ?? 0.25);
  const maxMinute = matchPace > 0 ? matchPace : null;
  const decodedItemsPerSlot = await decodeItemsGreedy(
    decoderRunner,
    memArr,
    bundle.modelConfig.d_model,
    bundle.modelConfig.item_vocab_size,
    maxSteps,
    BOS_ITEM_ID,
    EOS_ITEM_ID,
    eosPenalty,
    maxMinute,
    eosStopProb,
  );

  const minDur = Math.max(
    5,
    sanitizeFinite(bundle.modelConfig.target_scales.min_match_duration_min, 15),
  );
  const durP50 = Math.max(minDur, sanitizeFinite(durArr[1], 35));
  const durP25 = Math.max(minDur, Math.min(durP50, sanitizeFinite(durArr[0], 28)));
  const durP75 = Math.max(durP50, sanitizeFinite(durArr[2], 42));
  const effectiveDurationMinutes = matchPace > 0 ? matchPace : durP50;

  // Hide healing team share % when predicted team total healing is below threshold (avoids junk 100%).
  const minTeamHeal = bundle.modelConfig.target_scales.heal_share_min_team_sum;
  const teamHealTotal = [0, 0];
  for (let s = 0; s < 10; s++) {
    const hpm = Math.max(0, sanitizeFinite(combatRatesArr[s * 4 + 3], 0));
    teamHealTotal[s < 5 ? 0 : 1]! += hpm * effectiveDurationMinutes;
  }
  const showRadHealShare = teamHealTotal[0]! >= minTeamHeal;
  const showDireHealShare = teamHealTotal[1]! >= minTeamHeal;

  const numSkillClasses = bundle.modelConfig.num_skill_classes;
  const slotTalent = bundle.modelConfig.slot_talent;
  const slotAttr = bundle.modelConfig.slot_attr;

  const heroes: HeroPrediction[] = [];
  for (let s = 0; s < 10; s++) {
    const slot = ordered[s]!;
    const hero = resolvedHeroes[s]!;
    const items = resolvePredictedItems(
      decodedItemsPerSlot[s] ?? [],
      bundle.vocab.items.idx_to_id,
      bundle.vocab.items.by_id,
    );
    const skills = decodeSkillBuild1To18(
      hero,
      skillArr,
      s * 18 * numSkillClasses,
      numSkillClasses,
      slotTalent,
      slotAttr,
      bundle.vocab.abilities.by_id,
    );
    const talents = decodeTalentChoices(
      hero,
      talentArr,
      s * 4 * 2,
      bundle.vocab.abilities.by_id,
    );
    const combat = decodeCombatStats(
      combatRatesArr,
      combatSharesArr,
      s,
      s < 5 ? showRadHealShare : showDireHealShare,
    );
    const economy = decodeEconomyStatsForDuration(
      econArr,
      s,
      effectiveDurationMinutes,
      minDur,
    );

    heroes.push({
      slotIdx: slot.slotIdx,
      side: slot.side,
      position: slot.position,
      hero,
      items,
      skills,
      talents,
      combat,
      economy,
    });
  }

  const radWin = Math.min(1, Math.max(0, sanitizeFinite(winProbArr[0], 0.5)));

  return {
    radiantWinProb: radWin,
    direWinProb: 1 - radWin,
    durationP25: durP25,
    durationP50: durP50,
    durationP75: durP75,
    lanes: decodeLanes(laneArr),
    goldLead10m: sanitizeFinite(lead10Arr[0], 0),
    xpLead10m: sanitizeFinite(lead10Arr[1], 0),
    matchPaceMinutes: matchPace,
    effectiveDurationMinutes,
    heroes,
  };
}

/**
 * Batch-score all remaining candidate heroes for `targetSlotIdx` in a single encoder pass
 * when the other 9 draft slots are already filled (last-pick or 10/10 replacement).
 */
export async function suggestHeroesForSlot(
  bundle: LoadedOracleBundle,
  slots: readonly DraftSlot[],
  targetSlotIdx: number,
  topK: number = 6,
  matchPace: MatchPaceOption = 0,
): Promise<HeroSuggestion[]> {
  if (slots.length !== 10 || targetSlotIdx < 0 || targetSlotIdx >= 10) {
    return [];
  }

  const ordered = [...slots].sort((a, b) => a.slotIdx - b.slotIdx);
  const targetSlot = ordered[targetSlotIdx];
  if (!targetSlot) {
    return [];
  }

  const baseHeroIdx = new BigInt64Array(10);
  const baseIsRad = new BigInt64Array(10);
  const basePosIdx = new BigInt64Array(10);
  const takenHeroIds = new Set<number>();

  for (let i = 0; i < 10; i++) {
    const slot = ordered[i]!;
    baseIsRad[i] = BigInt(slot.side === "radiant" ? 1 : 0);
    basePosIdx[i] = BigInt(slot.position - 1);
    if (i === targetSlotIdx) {
      continue;
    }
    if (slot.heroId === null) {
      return [];
    }
    const mappedIdx = bundle.vocab.heroes.id_to_idx[String(slot.heroId)];
    if (mappedIdx === undefined) {
      return [];
    }
    takenHeroIds.add(slot.heroId);
    baseHeroIdx[i] = BigInt(mappedIdx);
  }

  const currentHeroId = targetSlot.heroId;
  const candidates: Array<{ hero: HeroMeta; mappedIdx: number }> = [];
  for (const hero of bundle.heroesList) {
    if (takenHeroIds.has(hero.id)) {
      continue;
    }
    const mappedIdx = bundle.vocab.heroes.id_to_idx[String(hero.id)];
    if (mappedIdx === undefined) {
      continue;
    }
    candidates.push({ hero, mappedIdx });
  }

  if (candidates.length === 0) {
    return [];
  }

  const batchSize = candidates.length;
  const heroIdxBatch = new BigInt64Array(batchSize * 10);
  const isRadBatch = new BigInt64Array(batchSize * 10);
  const posIdxBatch = new BigInt64Array(batchSize * 10);
  const durBatch = new Float32Array(batchSize).fill(matchPace);

  for (let b = 0; b < batchSize; b++) {
    const offset = b * 10;
    heroIdxBatch.set(baseHeroIdx, offset);
    isRadBatch.set(baseIsRad, offset);
    posIdxBatch.set(basePosIdx, offset);
    heroIdxBatch[offset + targetSlotIdx] = BigInt(candidates[b]!.mappedIdx);
  }

  const encOutputs = await bundle.encoderSession.run({
    hero_idx: new ort.Tensor("int64", heroIdxBatch, [batchSize, 10]),
    is_radiant: new ort.Tensor("int64", isRadBatch, [batchSize, 10]),
    pos_idx: new ort.Tensor("int64", posIdxBatch, [batchSize, 10]),
    duration_override: new ort.Tensor("float32", durBatch, [batchSize]),
  });

  const winProbTensor = encOutputs.win_prob;
  if (!winProbTensor) {
    return [];
  }
  const winProbArr = winProbTensor.data as Float32Array;
  const isRadiantTarget = targetSlot.side === "radiant";

  let currentHeroWinProb: number | null = null;
  let probSum = 0;
  const scored: Array<{ hero: HeroMeta; winProb: number }> = [];

  for (let b = 0; b < batchSize; b++) {
    const radProb = Math.min(1, Math.max(0, sanitizeFinite(winProbArr[b], 0.5)));
    const teamWinProb = isRadiantTarget ? radProb : 1 - radProb;
    const hero = candidates[b]!.hero;
    probSum += teamWinProb;
    if (currentHeroId !== null && hero.id === currentHeroId) {
      currentHeroWinProb = teamWinProb;
      continue;
    }
    scored.push({ hero, winProb: teamWinProb });
  }

  const baselineProb =
    currentHeroWinProb !== null ? currentHeroWinProb : probSum / batchSize;

  scored.sort(
    (a, b) =>
      b.winProb - a.winProb || a.hero.display_name.localeCompare(b.hero.display_name),
  );

  return scored.slice(0, Math.max(1, topK)).map((entry) => ({
    hero: entry.hero,
    winProb: entry.winProb,
    deltaProb: entry.winProb - baselineProb,
  }));
}
