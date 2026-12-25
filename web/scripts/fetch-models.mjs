import { createHash } from "node:crypto";
import { mkdir, readFile, rename, unlink, writeFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const MODELS_DIR = resolve(HERE, "..", "public", "models");
const MANIFEST_PATH = join(MODELS_DIR, "weights-manifest.json");
const MAX_ATTEMPTS = 3;
const TIMEOUT_MS = 60_000;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;

class NonRetryableHttpError extends Error {}

function sha256Hex(buffer) {
  return createHash("sha256").update(buffer).digest("hex");
}

function validateManifest(manifest) {
  if (
    !manifest ||
    typeof manifest !== "object" ||
    typeof manifest.base_url !== "string" ||
    manifest.base_url.trim().length === 0 ||
    !Array.isArray(manifest.files) ||
    manifest.files.length === 0
  ) {
    throw new Error(`Invalid weights manifest at ${MANIFEST_PATH}`);
  }

  const seenNames = new Set();
  for (const entry of manifest.files) {
    if (!entry || typeof entry !== "object") {
      throw new Error(`Invalid file entry in ${MANIFEST_PATH}`);
    }
    const { name, sha256, bytes } = entry;
    if (
      typeof name !== "string" ||
      name.length === 0 ||
      basename(name) !== name ||
      name === "." ||
      name === ".." ||
      name.includes("\\")
    ) {
      throw new Error(`Unsafe or invalid model filename "${String(name)}" in ${MANIFEST_PATH}`);
    }
    if (seenNames.has(name)) {
      throw new Error(`Duplicate model filename "${name}" in ${MANIFEST_PATH}`);
    }
    seenNames.add(name);
    if (typeof sha256 !== "string" || !SHA256_HEX_RE.test(sha256)) {
      throw new Error(`Invalid SHA-256 checksum for "${name}" in ${MANIFEST_PATH}`);
    }
    if (typeof bytes !== "number" || !Number.isInteger(bytes) || bytes <= 0) {
      throw new Error(`Invalid byte length for "${name}" in ${MANIFEST_PATH}`);
    }
  }
}

async function isValidLocalFile(filePath, expectedSha256, expectedBytes) {
  let data;
  try {
    data = await readFile(filePath);
  } catch (err) {
    if (err && err.code === "ENOENT") {
      return false;
    }
    throw err;
  }
  return data.byteLength === expectedBytes && sha256Hex(data) === expectedSha256;
}

async function downloadBuffer(url) {
  let lastErr;
  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt += 1) {
    try {
      const response = await fetch(url, {
        redirect: "follow",
        signal: AbortSignal.timeout(TIMEOUT_MS),
        headers: { "User-Agent": "d2oracle-fetch-models" },
      });
      if (!response.ok) {
        const message = `HTTP ${response.status} ${response.statusText} for ${url}`;
        if (response.status === 403 || response.status === 404) {
          throw new NonRetryableHttpError(message);
        }
        throw new Error(message);
      }
      return Buffer.from(await response.arrayBuffer());
    } catch (err) {
      if (err instanceof NonRetryableHttpError) {
        throw err;
      }
      lastErr = err;
      if (attempt < MAX_ATTEMPTS) {
        const delayMs = attempt * 1000;
        console.warn(`Attempt ${attempt}/${MAX_ATTEMPTS} failed for ${url}: ${err.message}. Retrying in ${delayMs}ms...`);
        await new Promise((r) => setTimeout(r, delayMs));
      }
    }
  }
  throw lastErr;
}

async function fetchModelFile(baseUrl, entry) {
  const { name, bytes } = entry;
  const expectedSha256 = entry.sha256.toLowerCase();
  const destPath = join(MODELS_DIR, name);

  if (await isValidLocalFile(destPath, expectedSha256, bytes)) {
    console.log(`Cached ${name} (SHA-256 verified)`);
    return;
  }

  const url = `${baseUrl.replace(/\/+$/, "")}/${name}`;
  console.log(`Downloading ${name} from ${url}...`);
  const payload = await downloadBuffer(url);

  const actualBytes = payload.byteLength;
  const actualSha256 = sha256Hex(payload);
  if (actualBytes !== bytes) {
    throw new Error(
      `Byte length mismatch for ${name}: expected ${bytes}, got ${actualBytes}`
    );
  }
  if (actualSha256 !== expectedSha256) {
    throw new Error(
      `SHA-256 mismatch for ${name}: expected ${expectedSha256}, got ${actualSha256}`
    );
  }

  const tmpPath = `${destPath}.${process.pid}.tmp`;
  try {
    await writeFile(tmpPath, payload);
    await rename(tmpPath, destPath);
    console.log(`Verified ${name} (${actualBytes} bytes)`);
  } catch (err) {
    await unlink(tmpPath).catch(() => {});
    throw err;
  }
}

async function main() {
  const manifest = JSON.parse(await readFile(MANIFEST_PATH, "utf8"));
  validateManifest(manifest);

  await mkdir(MODELS_DIR, { recursive: true });
  await Promise.all(manifest.files.map((entry) => fetchModelFile(manifest.base_url, entry)));
}

main().catch((err) => {
  console.error(`fetch-models failed: ${err.message}`);
  process.exit(1);
});
