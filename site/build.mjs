#!/usr/bin/env node
/**
 * Build the static DeepCursive showcase & MCP guide site into site/dist/.
 * Copies static sources from site/ and public gallery assets from docs/gallery/
 * so binary PNG/PDF/rmdoc samples are never duplicated in git.
 */

import { cpSync, existsSync, mkdirSync, readdirSync, rmSync } from "node:fs";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const SITE_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(SITE_DIR, "..");
const DIST_DIR = join(SITE_DIR, "dist");
const GALLERY_SRC = join(REPO_ROOT, "docs", "gallery");
const GALLERY_DST = join(DIST_DIR, "gallery");
const SHOWCASE_SRC = join(SITE_DIR, "showcase");
const SHOWCASE_DST = join(DIST_DIR, "showcase");

const STATIC_FILES = ["index.html", "styles.css", "app.js", "favicon.svg"];
const GALLERY_EXTS = new Set([".png", ".pdf", ".rmdoc"]);

rmSync(DIST_DIR, { recursive: true, force: true });
mkdirSync(GALLERY_DST, { recursive: true });
mkdirSync(SHOWCASE_DST, { recursive: true });

for (const name of STATIC_FILES) {
  const src = join(SITE_DIR, name);
  if (!existsSync(src)) {
    throw new Error(`Missing required site source file: ${src}`);
  }
  cpSync(src, join(DIST_DIR, name));
}

if (!existsSync(GALLERY_SRC)) {
  throw new Error(`Missing docs/gallery directory: ${GALLERY_SRC}`);
}

let copied = 0;
for (const entry of readdirSync(GALLERY_SRC, { withFileTypes: true })) {
  if (!entry.isFile()) continue;
  if (!GALLERY_EXTS.has(extname(entry.name).toLowerCase())) continue;
  cpSync(join(GALLERY_SRC, entry.name), join(GALLERY_DST, entry.name));
  copied += 1;
}

if (copied === 0) {
  throw new Error(`No gallery assets found in ${GALLERY_SRC}`);
}

let showcaseCopied = 0;
if (existsSync(SHOWCASE_SRC)) {
  for (const entry of readdirSync(SHOWCASE_SRC, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    if (!GALLERY_EXTS.has(extname(entry.name).toLowerCase())) continue;
    cpSync(join(SHOWCASE_SRC, entry.name), join(SHOWCASE_DST, entry.name));
    showcaseCopied += 1;
  }
}

console.log(
  `Built DeepCursive site -> ${DIST_DIR} (${STATIC_FILES.length} site files, ${copied} gallery assets, ${showcaseCopied} showcase assets)`
);
