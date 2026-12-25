import * as ort from "onnxruntime-web/wasm";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  EXPECTED_ENCODER_ARCH_VERSION,
  EXPECTED_MODEL_SCHEMA_VERSION,
  EXPECTED_PARQUET_SCHEMA_VERSION,
  EXPECTED_VOCAB_SCHEMA_VERSION,
  MODEL_CACHE_NAME,
  loadOracleMetadata,
  loadOracleSessions,
  makeCacheVersionKey,
  makeVersionedCacheUrl,
} from "../src/ml/inference";
import type { ModelConfigJson, VocabJson } from "../src/types/oracle";

function makeModelConfig(overrides: Partial<ModelConfigJson> = {}): ModelConfigJson {
  return {
    model_schema_version: EXPECTED_MODEL_SCHEMA_VERSION,
    encoder_arch_version: EXPECTED_ENCODER_ARCH_VERSION,
    parquet_schema_version: EXPECTED_PARQUET_SCHEMA_VERSION,
    vocab_schema_version: EXPECTED_VOCAB_SCHEMA_VERSION,
    game_version_id: 192,
    game_version_name: "7.42a",
    num_heroes: 127,
    item_vocab_size: 109,
    max_item_len: 12,
    max_hero_skills: 14,
    num_skill_classes: 16,
    slot_talent: 14,
    slot_attr: 15,
    d_model: 192,
    nhead: 6,
    num_encoder_layers: 2,
    num_decoder_layers: 2,
    dim_feedforward: 384,
    dropout: 0.1,
    target_scales: {
      duration_center_min: 35,
      duration_scale_min: 10,
      min_match_duration_min: 15,
      max_duration_override_min: 120,
      gold_xp_lead_scale: 1000,
      dpm_hpm_scale: 100,
      gpm_xpm_scale: 100,
      item_time_scale_min: 10,
      heal_share_min_team_sum: 500,
    },
    model_summary: {
      trained_at_utc: "2026-12-05T22:03:58.497980+00:00",
    },
    ...overrides,
  };
}

function makeVocab(gameVersionId: number = 192, gameVersionName: string = "7.42a"): VocabJson {
  return {
    schema_version: EXPECTED_VOCAB_SCHEMA_VERSION,
    game_version_id: gameVersionId,
    game_version_name: gameVersionName,
    as_of_datetime: 1764960000,
    generated_at: "2026-12-05T22:00:00Z",
    heroes: {
      by_id: {
        "2": {
          idx: 0,
          id: 2,
          short_name: "axe",
          display_name: "Axe",
          primary_attr: "str",
          attack_type: "Melee",
          roles: ["Initiator"],
          img: null,
          icon: null,
          skill_ability_ids: [5007, 5008, 5009, 5010],
          talent_tiers: {
            "10": [],
            "15": [],
            "20": [],
            "25": [],
          },
        },
      },
      id_to_idx: { "2": 0 },
      idx_to_id: [2],
      num_heroes: 1,
    },
    items: {
      special_tokens: { "<PAD>": 0, "<BOS>": 1, "<EOS>": 2 },
      by_id: {},
      id_to_idx: {},
      idx_to_id: [0, 0, 0],
      aliases: {},
      vocab_size: 3,
      num_key_items: 0,
    },
    abilities: {
      by_id: {},
      talent_ids: [],
      attribute_bonus_id: 730,
    },
  };
}

function createMockCacheStorage() {
  const stores = new Map<string, Map<string, Response>>();
  const deletedCaches: string[] = [];

  const mockCaches = {
    async open(name: string): Promise<Cache> {
      let store = stores.get(name);
      if (!store) {
        store = new Map<string, Response>();
        stores.set(name, store);
      }
      return {
        async match(req: RequestInfo | URL) {
          const key = typeof req === "string" ? req : req.toString();
          const hit = store!.get(key);
          return hit ? hit.clone() : undefined;
        },
        async put(req: RequestInfo | URL, res: Response) {
          const key = typeof req === "string" ? req : req.toString();
          store!.set(key, res.clone());
        },
        async delete(req: RequestInfo | URL) {
          const key = typeof req === "string" ? req : req.toString();
          return store!.delete(key);
        },
        async keys() {
          return Array.from(store!.keys()).map((url) => ({ url }) as Request);
        },
      } as unknown as Cache;
    },
    async delete(name: string) {
      deletedCaches.push(name);
      return stores.delete(name);
    },
  };

  return { mockCaches, stores, deletedCaches };
}

describe("model bundle cache busting", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("includes game version, encoder arch, and trained timestamp in versioned asset URLs", () => {
    const cfg = makeModelConfig();
    const key = makeCacheVersionKey(cfg);
    expect(key).toBe(`192_a${EXPECTED_ENCODER_ARCH_VERSION}_2026-12-05T22:03:58.497980+00:00`);

    const url = makeVersionedCacheUrl("https://example.com/models/d2oracle_encoder.onnx", key);
    expect(url).toBe(
      `https://example.com/models/d2oracle_encoder.onnx?v=${encodeURIComponent(key)}`,
    );

    const urlWithQuery = makeVersionedCacheUrl("https://example.com/models/vocab.json?foo=1", key);
    expect(urlWithQuery).toBe(
      `https://example.com/models/vocab.json?foo=1&v=${encodeURIComponent(key)}`,
    );
  });

  it("fetches vocab.json using the versioned URL with no-cache, purges legacy v1 cache, and reuses v2 CacheStorage", async () => {
    const { mockCaches, stores, deletedCaches } = createMockCacheStorage();
    stores.set("d2oracle-models-v1", new Map());
    vi.stubGlobal("caches", mockCaches);

    const cfg = makeModelConfig();
    const vocab = makeVocab(192, "7.42a");
    const fetchCalls: Array<{ url: string; cache: RequestCache | undefined }> = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        fetchCalls.push({ url, cache: init?.cache });
        if (url.includes("model_config.json")) {
          return new Response(JSON.stringify(cfg), { status: 200 });
        }
        if (url.includes("vocab.json")) {
          return new Response(JSON.stringify(vocab), { status: 200 });
        }
        return new Response("not found", { status: 404 });
      }),
    );

    const baseUrl = "https://cache-test.invalid/run1";
    const meta1 = await loadOracleMetadata(baseUrl, false);
    expect(meta1.modelConfig.game_version_name).toBe("7.42a");

    // Legacy v1 cache must be purged on open.
    expect(deletedCaches).toContain("d2oracle-models-v1");

    // Both model_config.json and versioned vocab.json must bypass stale HTTP caches.
    const versionKey = makeCacheVersionKey(cfg);
    const expectedVocabUrl = makeVersionedCacheUrl(`${baseUrl}/vocab.json`, versionKey);
    expect(fetchCalls).toEqual([
      { url: `${baseUrl}/model_config.json`, cache: "no-cache" },
      { url: expectedVocabUrl, cache: "no-cache" },
    ]);

    // Entry is stored in v2 CacheStorage under the exact versioned URL.
    expect(stores.get(MODEL_CACHE_NAME)?.has(expectedVocabUrl)).toBe(true);

    // Repeating loadOracleMetadata reuses the cached metadata without re-fetching.
    const meta2 = await loadOracleMetadata(baseUrl, false);
    expect(meta2).toBe(meta1);
    expect(fetchCalls).toHaveLength(2);

    // Re-importing with a cold in-memory cache still reuses vocab.json from v2 CacheStorage.
    vi.resetModules();
    const freshInference = await import("../src/ml/inference");
    const meta3 = await freshInference.loadOracleMetadata(baseUrl, false);
    expect(meta3.modelConfig.game_version_name).toBe("7.42a");
    expect(fetchCalls).toEqual([
      { url: `${baseUrl}/model_config.json`, cache: "no-cache" },
      { url: expectedVocabUrl, cache: "no-cache" },
      { url: `${baseUrl}/model_config.json`, cache: "no-cache" },
    ]);
  });

  it("evicts vocab.json from CacheStorage if metadata validation fails due to patch mismatch", async () => {
    const { mockCaches, stores } = createMockCacheStorage();
    vi.stubGlobal("caches", mockCaches);

    const cfg = makeModelConfig({ game_version_id: 192, game_version_name: "7.42a" });
    const staleVocab = makeVocab(191, "7.42");

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("model_config.json")) {
          return new Response(JSON.stringify(cfg), { status: 200 });
        }
        return new Response(JSON.stringify(staleVocab), { status: 200 });
      }),
    );

    const baseUrl = "https://cache-test.invalid/mismatch";
    await expect(loadOracleMetadata(baseUrl, true)).rejects.toThrow(/Patch mismatch/i);

    const versionKey = makeCacheVersionKey(cfg);
    const vocabCacheUrl = makeVersionedCacheUrl(`${baseUrl}/vocab.json`, versionKey);
    expect(stores.get(MODEL_CACHE_NAME)?.has(vocabCacheUrl)).toBe(false);
  });

  it("fetches ONNX binaries via versioned URLs with no-cache and evicts corrupted binaries if session creation fails", async () => {
    const { mockCaches, stores } = createMockCacheStorage();
    vi.stubGlobal("caches", mockCaches);

    const cfg = makeModelConfig();
    const vocab = makeVocab(192, "7.42a");
    const versionKey = makeCacheVersionKey(cfg);
    const baseUrl = "https://cache-test.invalid/sessions";
    const fetchCalls: Array<{ url: string; cache: RequestCache | undefined }> = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        fetchCalls.push({ url, cache: init?.cache });
        return new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 });
      }),
    );

    const createSpy = vi
      .spyOn(ort.InferenceSession, "create")
      .mockRejectedValueOnce(new Error("corrupted onnx"));

    await expect(
      loadOracleSessions(
        {
          baseUrl,
          vocab,
          modelConfig: cfg,
          heroesList: [],
          cacheVersionKey: versionKey,
        },
        false,
      ),
    ).rejects.toThrow(/corrupted onnx/);

    expect(createSpy).toHaveBeenCalledTimes(1);
    const expectedEncUrl = makeVersionedCacheUrl(`${baseUrl}/d2oracle_encoder.onnx`, versionKey);
    const expectedDecUrl = makeVersionedCacheUrl(
      `${baseUrl}/d2oracle_item_decoder.onnx`,
      versionKey,
    );
    expect(fetchCalls).toEqual([
      { url: expectedEncUrl, cache: "no-cache" },
      { url: expectedDecUrl, cache: "no-cache" },
    ]);

    // Corrupted binaries must not remain cached under the new versionKey.
    expect(stores.get(MODEL_CACHE_NAME)?.has(expectedEncUrl)).toBe(false);
    expect(stores.get(MODEL_CACHE_NAME)?.has(expectedDecUrl)).toBe(false);
  });

  it("releases the first WASM session on partial failure and never caches the corrupted encoder", async () => {
    const { mockCaches, stores } = createMockCacheStorage();
    vi.stubGlobal("caches", mockCaches);

    const cfg = makeModelConfig();
    const vocab = makeVocab(192, "7.42a");
    const versionKey = makeCacheVersionKey(cfg);
    const baseUrl = "https://cache-test.invalid/partial-release";

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 })),
    );

    const decoderRelease = vi.fn(async () => {});
    const createSpy = vi
      .spyOn(ort.InferenceSession, "create")
      .mockResolvedValueOnce({ release: decoderRelease } as unknown as ort.InferenceSession)
      .mockRejectedValueOnce(new Error("corrupted encoder onnx"));

    await expect(
      loadOracleSessions(
        {
          baseUrl,
          vocab,
          modelConfig: cfg,
          heroesList: [],
          cacheVersionKey: versionKey,
        },
        false,
      ),
    ).rejects.toThrow(/corrupted encoder onnx/);

    expect(createSpy).toHaveBeenCalledTimes(2);
    expect(decoderRelease).toHaveBeenCalledTimes(1);

    const expectedEncUrl = makeVersionedCacheUrl(`${baseUrl}/d2oracle_encoder.onnx`, versionKey);
    expect(stores.get(MODEL_CACHE_NAME)?.has(expectedEncUrl)).toBe(false);
  });

  it("does not poison CacheStorage when a 200 response returns HTML instead of JSON", async () => {
    const { mockCaches, stores } = createMockCacheStorage();
    vi.stubGlobal("caches", mockCaches);

    const cfg = makeModelConfig();
    const versionKey = makeCacheVersionKey(cfg);
    const baseUrl = "https://cache-test.invalid/html-200";

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("model_config.json")) {
          return new Response(JSON.stringify(cfg), { status: 200 });
        }
        return new Response("<!doctype html><html><body>Fallback</body></html>", {
          status: 200,
          headers: { "Content-Type": "text/html" },
        });
      }),
    );

    await expect(loadOracleMetadata(baseUrl, false)).rejects.toThrow();

    const vocabCacheUrl = makeVersionedCacheUrl(`${baseUrl}/vocab.json`, versionKey);
    expect(stores.get(MODEL_CACHE_NAME)?.has(vocabCacheUrl)).toBe(false);
  });

  it("canonicalizes https:// base URLs to match CacheStorage keys and isolates in-flight bundle versions", async () => {
    const { mockCaches, stores } = createMockCacheStorage();
    vi.stubGlobal("caches", mockCaches);

    const cfg = makeModelConfig();
    const vocab = makeVocab(192, "7.42a");
    const versionKey = makeCacheVersionKey(cfg);

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("model_config.json")) {
          return new Response(JSON.stringify(cfg), { status: 200 });
        }
        if (url.includes("vocab.json")) {
          return new Response(JSON.stringify(vocab), { status: 200 });
        }
        return new Response(new Uint8Array([9, 8, 7]), { status: 200 });
      }),
    );

    const meta = await loadOracleMetadata(
      "HTTPS://Cache-Test.Invalid:443/old/../canonical///",
      false,
    );
    expect(meta.baseUrl).toBe("https://cache-test.invalid/canonical");
    const canonicalVocabUrl = makeVersionedCacheUrl(
      "https://cache-test.invalid/canonical/vocab.json",
      versionKey,
    );
    expect(stores.get(MODEL_CACHE_NAME)?.has(canonicalVocabUrl)).toBe(true);

    let resolveFirstSession!: (s: ort.InferenceSession) => void;
    const firstSessionPromise = new Promise<ort.InferenceSession>((resolve) => {
      resolveFirstSession = resolve;
    });
    const makeFakeSession = (tag: string) =>
      ({ tag, release: vi.fn(async () => {}) }) as unknown as ort.InferenceSession;

    vi.spyOn(ort.InferenceSession, "create")
      .mockReturnValueOnce(firstSessionPromise)
      .mockResolvedValueOnce(makeFakeSession("v2-dec"))
      .mockResolvedValueOnce(makeFakeSession("v2-enc"))
      .mockResolvedValueOnce(makeFakeSession("v1-enc"));

    const pV1 = loadOracleSessions({ ...meta, cacheVersionKey: "v1_key" }, false);
    const pV2 = loadOracleSessions({ ...meta, cacheVersionKey: "v2_key" }, false);

    const bundleV2 = await pV2;
    expect(bundleV2.cacheVersionKey).toBe("v2_key");

    resolveFirstSession(makeFakeSession("v1-dec"));
    const bundleV1 = await pV1;
    expect(bundleV1.cacheVersionKey).toBe("v1_key");
  });
});
