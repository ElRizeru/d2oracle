import { createHash } from "node:crypto";
import { mkdir, readFile, rename, unlink, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const MODELS_DIR = resolve(HERE, "..", "public", "models");
const MANIFEST_PATH = join(MODELS_DIR, "weights-manifest.json");
const MAX_ATTEMPTS = 3;
const TIMEOUT_MS = 60_000;

function sha256Hex(buffer) {
  return createHash("sha256").update(buffer).digest("hex");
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
        throw new Error(`HTTP ${response.status} ${response.statusText} for ${url}`);
      }
      return Buffer.from(await response.arrayBuffer());
    } catch (err) {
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
  const { name, sha256, bytes } = entry;
  const destPath = join(MODELS_DIR, name);

  if (await isValidLocalFile(destPath, sha256, bytes)) {
    console.log(`Cached ${name} (SHA-256 verified)`);
    return;
  }

  const url = `${baseUrl.replace(/\/+$/, "")}/${name}`;
  console.log(`Downloading ${name} from ${url}...`);
  const payload = await downloadBuffer(url);

  const tmpPath = `${destPath}.${process.pid}.tmp`;
  try {
    await writeFile(tmpPath, payload);
    const written = await readFile(tmpPath);
    const actualBytes = written.byteLength;
    const actualSha256 = sha256Hex(written);

    if (actualBytes !== bytes) {
      throw new Error(
        `Byte length mismatch for ${name}: expected ${bytes}, got ${actualBytes}`
      );
    }
    if (actualSha256 !== sha256) {
      throw new Error(
        `SHA-256 mismatch for ${name}: expected ${sha256}, got ${actualSha256}`
      );
    }

    await rename(tmpPath, destPath);
    console.log(`Verified ${name} (${actualBytes} bytes)`);
  } catch (err) {
    await unlink(tmpPath).catch(() => {});
    throw err;
  }
}

async function main() {
  const manifest = JSON.parse(await readFile(MANIFEST_PATH, "utf8"));
  if (!manifest.base_url || !Array.isArray(manifest.files) || manifest.files.length === 0) {
    throw new Error(`Invalid weights manifest at ${MANIFEST_PATH}`);
  }

  await mkdir(MODELS_DIR, { recursive: true });
  for (const entry of manifest.files) {
    await fetchModelFile(manifest.base_url, entry);
  }
}

main().catch((err) => {
  console.error(`fetch-models failed: ${err.message}`);
  process.exit(1);
});
