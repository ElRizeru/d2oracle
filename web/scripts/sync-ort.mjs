import { copyFileSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = resolve(HERE, "..");
const SRC_DIST = join(WEB_ROOT, "node_modules", "onnxruntime-web", "dist");
const OUT_ORT = join(WEB_ROOT, "public", "ort");

// Only the standard SIMD WASM runtime is needed when importing onnxruntime-web/wasm.
const REQUIRED_ORT_FILES = new Set([
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
]);

function filesMatch(srcPath, dstPath) {
  try {
    const srcStat = statSync(srcPath);
    const dstStat = statSync(dstPath);
    if (srcStat.size !== dstStat.size) {
      return false;
    }
    return readFileSync(srcPath).equals(readFileSync(dstPath));
  } catch {
    return false;
  }
}

mkdirSync(OUT_ORT, { recursive: true });
for (const existing of readdirSync(OUT_ORT)) {
  if (!REQUIRED_ORT_FILES.has(existing)) {
    rmSync(join(OUT_ORT, existing), { force: true });
  }
}

const copied = [];
for (const entry of REQUIRED_ORT_FILES) {
  const srcPath = join(SRC_DIST, entry);
  const dstPath = join(OUT_ORT, entry);
  if (!filesMatch(srcPath, dstPath)) {
    copyFileSync(srcPath, dstPath);
    copied.push(entry);
  }
}

if (copied.length > 0) {
  console.log(`Synced ${copied.length} onnxruntime-web WASM assets to ${OUT_ORT}`);
} else {
  console.log(`onnxruntime-web WASM assets in ${OUT_ORT} are up to date`);
}
