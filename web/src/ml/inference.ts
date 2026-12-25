import * as ort from "onnxruntime-web/wasm";

import { HERO_ROLE_PRIORS } from "../data/heroRolePriors";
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
  ForecastCancelledError,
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

export { ForecastCancelledError };

export const EXPECTED_MODEL_SCHEMA_VERSION = 2;
export const EXPECTED_ENCODER_ARCH_VERSION = 6;
const SUPPORTED_ENCODER_ARCH_VERSIONS = new Set<number>([3, 4, 5, 6]);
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
const inFlightBundles = new Map<
  string,
  { cacheVersionKey: string; promise: Promise<LoadedOracleBundle> }
>();

const PREDICTION_CACHE_MAX_ENTRIES = 12;
const SUGGESTION_CACHE_MAX_ENTRIES = 16;

interface CachedSuggestionPool {
  canonicalScored: Array<{ hero: HeroMeta; winProb: number }>;
  canonicalById: Map<number, number>;
  canonicalProbSum: number;
  extraWinProbs: Map<number, number>;
  usedAllCandidates: boolean;
}

let predictionCaches = new WeakMap<ort.InferenceSession, Map<string, DraftPrediction>>();
let suggestionCaches = new WeakMap<ort.InferenceSession, Map<string, CachedSuggestionPool>>();

export function clearInferenceCaches(): void {
  predictionCaches = new WeakMap();
  suggestionCaches = new WeakMap();
}

function getSessionLruMap<V>(
  root: WeakMap<ort.InferenceSession, Map<string, V>>,
  session: ort.InferenceSession,
): Map<string, V> {
  let map = root.get(session);
  if (!map) {
    map = new Map<string, V>();
    root.set(session, map);
  }
  return map;
}

function lruGet<V>(map: Map<string, V>, key: string): V | undefined {
  const value = map.get(key);
  if (value === undefined) {
    return undefined;
  }
  map.delete(key);
  map.set(key, value);
  return value;
}

function lruSet<V>(map: Map<string, V>, key: string, value: V, maxEntries: number): void {
  if (map.has(key)) {
    map.delete(key);
  } else if (map.size >= maxEntries) {
    const oldestKey = map.keys().next().value;
    if (oldestKey !== undefined) {
      map.delete(oldestKey);
    }
  }
  map.set(key, value);
}

function disposeTensorMap(
  map: Record<string, { dispose?: () => void } | undefined> | undefined,
): void {
  if (!map) return;
  for (const tensor of Object.values(map)) {
    try {
      tensor?.dispose?.();
    } catch {
      /* ignore already-disposed tensors */
    }
  }
}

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
    return;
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
    return;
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
  validate?: (parsed: T) => void,
): Promise<T> {
  const cache = await openModelCache();
  const cacheUrl = makeVersionedCacheUrl(url, versionKey);

  if (cache && !forceReload) {
    try {
      const hit = await cache.match(cacheUrl);
      if (hit && hit.ok) {
        const parsed = (await hit.json()) as T;
        validate?.(parsed);
        return parsed;
      }
    } catch {
      await cache.delete(cacheUrl).catch(() => false);
    }
  }

  const res = await fetch(cacheUrl, { cache: "no-cache" });
  if (!res.ok) {
    throw new Error(`Failed to fetch ${label} (${res.status} ${res.statusText}) at ${url}`);
  }
  const text = await res.text();
  const parsed = JSON.parse(text) as T;
  try {
    validate?.(parsed);
  } catch (err) {
    if (forceReload && cache) {
      await cache.delete(cacheUrl).catch(() => false);
    }
    throw err;
  }
  if (cache) {
    try {
      await cache.put(
        cacheUrl,
        new Response(text, {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
      void evictStaleCacheEntries(cache, url, cacheUrl);
    } catch {
      /* ignore cache write failure */
    }
  }
  return parsed;
}

interface FetchedBinaryAsset {
  bytes: Uint8Array<ArrayBuffer>;
  fromCache: boolean;
  cache: Cache | null;
  cacheUrl: string;
  assetUrl: string;
}

async function fetchBinaryAsset(
  url: string,
  label: string,
  versionKey: string,
  forceReload: boolean,
): Promise<FetchedBinaryAsset> {
  const cache = await openModelCache();
  const cacheUrl = makeVersionedCacheUrl(url, versionKey);

  if (cache && !forceReload) {
    try {
      const hit = await cache.match(cacheUrl);
      if (hit && hit.ok) {
        const buf = await hit.arrayBuffer();
        return {
          bytes: new Uint8Array(buf),
          fromCache: true,
          cache,
          cacheUrl,
          assetUrl: url,
        };
      }
    } catch {
      /* cache miss */
    }
  }

  const res = await fetch(cacheUrl, { cache: "no-cache" });
  if (!res.ok) {
    throw new Error(`Failed to fetch ${label} (${res.status} ${res.statusText}) at ${url}`);
  }
  const buf = await res.arrayBuffer();
  return {
    bytes: new Uint8Array(buf),
    fromCache: false,
    cache,
    cacheUrl,
    assetUrl: url,
  };
}

async function persistBinaryToCache(asset: FetchedBinaryAsset): Promise<void> {
  if (asset.fromCache || !asset.cache) return;
  try {
    await asset.cache.put(
      asset.cacheUrl,
      new Response(asset.bytes, {
        status: 200,
        headers: { "Content-Type": "application/octet-stream" },
      }),
    );
    void evictStaleCacheEntries(asset.cache, asset.assetUrl, asset.cacheUrl);
  } catch {
    /* ignore cache write failure */
  }
}

function releaseSessionSafely(session: ort.InferenceSession | null | undefined): void {
  if (!session) return;
  try {
    void session.release?.().catch(() => {});
  } catch {
    /* ignore */
  }
}

function releaseSessionsSafely(bundle: LoadedOracleBundle | undefined): void {
  if (!bundle) return;
  releaseSessionSafely(bundle.encoderSession);
  releaseSessionSafely(bundle.decoderSession);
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
      (parsedVocab) => validateBundleMetadata(parsedVocab, modelConfig),
    );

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
    if (existing && existing.cacheVersionKey === cacheVersionKey) {
      return existing.promise;
    }
  }

  const task = (async (): Promise<LoadedOracleBundle> => {
    const encoderUrl = `${baseUrl}/d2oracle_encoder.onnx`;
    const decoderUrl = `${baseUrl}/d2oracle_item_decoder.onnx`;

    // Download both models in parallel, but create the smaller decoder session first to warm up
    // the WASM runtime while encoder bytes are still transferring and avoid concurrent peak RAM.
    const encoderAssetPromise = fetchBinaryAsset(
      encoderUrl,
      "d2oracle_encoder.onnx",
      cacheVersionKey,
      forceReload,
    );
    const decoderAssetPromise = fetchBinaryAsset(
      decoderUrl,
      "d2oracle_item_decoder.onnx",
      cacheVersionKey,
      forceReload,
    );
    void encoderAssetPromise.catch(() => {});

    const sessionOptions: ort.InferenceSession.SessionOptions = {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    };

    let decoderSession: ort.InferenceSession | null = null;
    let encoderSession: ort.InferenceSession | null = null;

    try {
      const decoderAsset = await decoderAssetPromise;
      decoderSession = await ort.InferenceSession.create(
        decoderAsset.bytes,
        sessionOptions,
      );
      void persistBinaryToCache(decoderAsset);

      const encoderAsset = await encoderAssetPromise;
      encoderSession = await ort.InferenceSession.create(
        encoderAsset.bytes,
        sessionOptions,
      );
      void persistBinaryToCache(encoderAsset);
    } catch (err) {
      releaseSessionSafely(decoderSession);
      releaseSessionSafely(encoderSession);
      await Promise.all([
        !decoderSession ? deleteCachedAsset(decoderUrl, cacheVersionKey) : Promise.resolve(),
        !encoderSession ? deleteCachedAsset(encoderUrl, cacheVersionKey) : Promise.resolve(),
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

  const inFlightEntry = { cacheVersionKey, promise: task };
  inFlightBundles.set(baseUrl, inFlightEntry);
  try {
    return await task;
  } finally {
    if (inFlightBundles.get(baseUrl) === inFlightEntry) {
      inFlightBundles.delete(baseUrl);
    }
  }
}

export async function predictDraft(
  bundle: LoadedOracleBundle,
  slots: readonly DraftSlot[],
  matchPace: MatchPaceOption = 0,
  isCancelled?: () => boolean,
): Promise<DraftPrediction> {
  if (isCancelled?.()) {
    throw new ForecastCancelledError();
  }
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

  const cacheKey = `${bundle.cacheVersionKey}|${matchPace}|${ordered
    .map((s) => `${s.side === "radiant" ? "r" : "d"}${s.position}:${s.heroId}`)
    .join(",")}`;
  const predictionMap = getSessionLruMap(predictionCaches, bundle.encoderSession);
  const cachedPrediction = lruGet(predictionMap, cacheKey);
  if (cachedPrediction) {
    return cachedPrediction;
  }

  const durOverrideArr = new Float32Array([matchPace]);
  const encFeeds = {
    hero_idx: new ort.Tensor("int64", heroIdxArr, [1, 10]),
    is_radiant: new ort.Tensor("int64", isRadArr, [1, 10]),
    pos_idx: new ort.Tensor("int64", posIdxArr, [1, 10]),
    duration_override: new ort.Tensor("float32", durOverrideArr, [1]),
  };

  let encOutputs: ort.InferenceSession.ReturnType | undefined;
  try {
    try {
      encOutputs = await bundle.encoderSession.run(encFeeds);
    } finally {
      disposeTensorMap(encFeeds);
    }

    if (isCancelled?.()) {
      throw new ForecastCancelledError();
    }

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
      const decFeeds = {
        slot_memory: new ort.Tensor("float32", slotMemoryFlat, [batchSize, 10, dModel]),
        target_slot_idx: new ort.Tensor("int64", targetSlotIdx, [batchSize]),
        item_seq: new ort.Tensor("int64", itemSeq, [batchSize, seqLen]),
      };
      let decOut: ort.InferenceSession.ReturnType | undefined;
      try {
        decOut = await bundle.decoderSession.run(decFeeds);
        const logitsT = decOut.next_item_logits;
        const minT = decOut.next_item_minutes;
        if (!logitsT || !minT) {
          throw new Error("Item decoder outputs are incomplete.");
        }
        const outputsToDispose = decOut;
        return {
          logits: logitsT.data as Float32Array,
          minutes: minT.data as Float32Array,
          dispose: () => disposeTensorMap(outputsToDispose),
        };
      } catch (err) {
        disposeTensorMap(decOut);
        throw err;
      } finally {
        disposeTensorMap(decFeeds);
      }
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
      isCancelled,
    );

    if (isCancelled?.()) {
      throw new ForecastCancelledError();
    }

    const minDur = Math.max(
      5,
      sanitizeFinite(bundle.modelConfig.target_scales.min_match_duration_min, 15),
    );
    const durP50 = Math.max(minDur, sanitizeFinite(durArr[1], 35));
    const durP25 = Math.max(minDur, Math.min(durP50, sanitizeFinite(durArr[0], 28)));
    const durP75 = Math.max(durP50, sanitizeFinite(durArr[2], 42));
    const effectiveDurationMinutes = matchPace > 0 ? matchPace : durP50;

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

    const prediction: DraftPrediction = {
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

    if (isCancelled?.()) {
      throw new ForecastCancelledError();
    }
    lruSet(predictionMap, cacheKey, prediction, PREDICTION_CACHE_MAX_ENTRIES);
    return prediction;
  } finally {
    disposeTensorMap(encOutputs);
  }
}

function formatSuggestionsFromPool(
  pool: CachedSuggestionPool,
  currentHeroId: number | null,
  topK: number,
): HeroSuggestion[] {
  const currentWinProb =
    currentHeroId !== null
      ? (pool.canonicalById.get(currentHeroId) ?? pool.extraWinProbs.get(currentHeroId) ?? null)
      : null;
  const baselineProb =
    currentWinProb !== null
      ? currentWinProb
      : pool.canonicalScored.length > 0
        ? pool.canonicalProbSum / pool.canonicalScored.length
        : 0.5;
  const limit = Math.max(1, topK);
  const results: HeroSuggestion[] = [];
  for (const entry of pool.canonicalScored) {
    if (currentHeroId !== null && entry.hero.id === currentHeroId) {
      continue;
    }
    results.push({
      hero: entry.hero,
      winProb: entry.winProb,
      deltaProb: entry.winProb - baselineProb,
    });
    if (results.length >= limit) {
      break;
    }
  }
  return results;
}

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
  const targetPosIdx = targetSlot.position - 1;
  const allCandidates: Array<{ hero: HeroMeta; mappedIdx: number }> = [];
  const roleCandidates: Array<{ hero: HeroMeta; mappedIdx: number }> = [];
  let currentHeroEntry: { hero: HeroMeta; mappedIdx: number } | null = null;

  for (const hero of bundle.heroesList) {
    if (takenHeroIds.has(hero.id)) {
      continue;
    }
    const mappedIdx = bundle.vocab.heroes.id_to_idx[String(hero.id)];
    if (mappedIdx === undefined) {
      continue;
    }
    const entry = { hero, mappedIdx };
    allCandidates.push(entry);
    if (hero.id === currentHeroId) {
      currentHeroEntry = entry;
    }
    const roleShare = HERO_ROLE_PRIORS[hero.id]?.[targetPosIdx] ?? 50;
    if (roleShare >= 35) {
      roleCandidates.push(entry);
    }
  }

  const minNeeded = Math.max(1, topK) + (currentHeroId !== null ? 1 : 0);
  const useAllCandidates = roleCandidates.length < minNeeded;
  const canonicalCandidates = useAllCandidates ? allCandidates : roleCandidates;

  if (canonicalCandidates.length === 0) {
    return [];
  }

  const otherSlotsKey = ordered
    .map((s, idx) =>
      idx === targetSlotIdx
        ? `${s.side === "radiant" ? "r" : "d"}${s.position}:*`
        : `${s.side === "radiant" ? "r" : "d"}${s.position}:${s.heroId}`,
    )
    .join(",");
  const cacheKey = `${bundle.cacheVersionKey}|${targetSlotIdx}|${otherSlotsKey}`;
  const suggestionMap = getSessionLruMap(suggestionCaches, bundle.encoderSession);
  const cachedPool = lruGet(suggestionMap, cacheKey);
  const canReuseCanonical =
    cachedPool !== undefined && (!useAllCandidates || cachedPool.usedAllCandidates);

  if (
    canReuseCanonical &&
    (currentHeroId === null ||
      cachedPool.canonicalById.has(currentHeroId) ||
      cachedPool.extraWinProbs.has(currentHeroId))
  ) {
    return formatSuggestionsFromPool(cachedPool, currentHeroId, topK);
  }

  const batchEntries: Array<{ hero: HeroMeta; mappedIdx: number; isExtra: boolean }> = [];
  if (canReuseCanonical && currentHeroEntry) {
    batchEntries.push({ ...currentHeroEntry, isExtra: true });
  } else {
    const canonicalIds = new Set<number>();
    for (const c of canonicalCandidates) {
      canonicalIds.add(c.hero.id);
      batchEntries.push({ ...c, isExtra: false });
    }
    if (currentHeroEntry && !canonicalIds.has(currentHeroEntry.hero.id)) {
      batchEntries.push({ ...currentHeroEntry, isExtra: true });
    }
  }

  const batchSize = batchEntries.length;
  const heroIdxBatch = new BigInt64Array(batchSize * 10);
  const isRadBatch = new BigInt64Array(batchSize * 10);
  const posIdxBatch = new BigInt64Array(batchSize * 10);
  const durBatch = new Float32Array(batchSize).fill(matchPace);

  for (let b = 0; b < batchSize; b++) {
    const offset = b * 10;
    heroIdxBatch.set(baseHeroIdx, offset);
    isRadBatch.set(baseIsRad, offset);
    posIdxBatch.set(basePosIdx, offset);
    heroIdxBatch[offset + targetSlotIdx] = BigInt(batchEntries[b]!.mappedIdx);
  }

  const feeds = {
    hero_idx: new ort.Tensor("int64", heroIdxBatch, [batchSize, 10]),
    is_radiant: new ort.Tensor("int64", isRadBatch, [batchSize, 10]),
    pos_idx: new ort.Tensor("int64", posIdxBatch, [batchSize, 10]),
    duration_override: new ort.Tensor("float32", durBatch, [batchSize]),
  };

  let encOutputs: ort.InferenceSession.ReturnType | undefined;
  let winProbs: Float32Array;
  try {
    encOutputs = await bundle.encoderSession.run(feeds, ["win_prob"]);
    const winProbTensor = encOutputs.win_prob;
    if (!winProbTensor) {
      return [];
    }
    winProbs = new Float32Array(winProbTensor.data as Float32Array);
  } finally {
    disposeTensorMap(feeds);
    disposeTensorMap(encOutputs);
  }

  const isRadiantTarget = targetSlot.side === "radiant";

  if (canReuseCanonical) {
    const radProb = Math.min(1, Math.max(0, sanitizeFinite(winProbs[0], 0.5)));
    const teamWinProb = isRadiantTarget ? radProb : 1 - radProb;
    cachedPool.extraWinProbs.set(batchEntries[0]!.hero.id, teamWinProb);
    return formatSuggestionsFromPool(cachedPool, currentHeroId, topK);
  }

  const canonicalScored: Array<{ hero: HeroMeta; winProb: number }> = [];
  const canonicalById = new Map<number, number>();
  const extraWinProbs = new Map<number, number>();
  let canonicalProbSum = 0;

  for (let b = 0; b < batchSize; b++) {
    const radProb = Math.min(1, Math.max(0, sanitizeFinite(winProbs[b], 0.5)));
    const teamWinProb = isRadiantTarget ? radProb : 1 - radProb;
    const entry = batchEntries[b]!;
    if (entry.isExtra) {
      extraWinProbs.set(entry.hero.id, teamWinProb);
    } else {
      canonicalProbSum += teamWinProb;
      canonicalById.set(entry.hero.id, teamWinProb);
      canonicalScored.push({ hero: entry.hero, winProb: teamWinProb });
    }
  }

  canonicalScored.sort(
    (a, b) =>
      b.winProb - a.winProb || a.hero.display_name.localeCompare(b.hero.display_name),
  );

  const pool: CachedSuggestionPool = {
    canonicalScored,
    canonicalById,
    canonicalProbSum,
    extraWinProbs,
    usedAllCandidates: useAllCandidates,
  };
  lruSet(suggestionMap, cacheKey, pool, SUGGESTION_CACHE_MAX_ENTRIES);

  return formatSuggestionsFromPool(pool, currentHeroId, topK);
}
