// Rank every eval query with the real Fuse.js, using the site's exact config.
// Source of truth: ~/projects/blog/layouts/partials/extend_footer.html
import { readFileSync, writeFileSync } from "node:fs";
import Fuse from "fuse.js";

const [, , indexPath, queriesPath, outPath] = process.argv;
if (!outPath) {
  console.error("usage: node rank_fuse.mjs <index.json> <queries.yaml> <out.json>");
  process.exit(1);
}

const docs = JSON.parse(readFileSync(indexPath, "utf8"));

// Minimal YAML reader for our flat `- query: ...` list; avoids a dependency.
// Lines look like `- query: "text"`, so strip the leading `- ` before testing
// for the `query:` key (a bare `.startsWith("query:")` never matches the `-`
// list marker and silently drops every line).
const queries = readFileSync(queriesPath, "utf8")
  .split("\n")
  .map((l) => l.trim().replace(/^-\s*/, ""))
  .filter((l) => l.startsWith("query:"))
  .map((l) => l.slice(l.indexOf(":") + 1).trim().replace(/^["']|["']$/g, ""));

// This must stay byte-for-byte equivalent to the site's fuseOptions, or the
// keyword arm of the eval measures a search engine nobody runs.
//
// `ignoreLocation` is load-bearing. Fuse's default location/distance scoring
// only rewards matches near the start of a field, so `pydub` (first occurrence
// at char 3712 of a 14803-char post) scored 0 hits under the original
// `location: 0, distance: 1000`. Same for `mmh3` and `hnsw`. Benchmarking
// semantic search against that would have been beating a strawman.
const fuse = new Fuse(docs, {
  isCaseSensitive: false,
  shouldSort: true,
  ignoreLocation: true,
  threshold: 0.2,
  minMatchCharLength: 2,
  keys: [
    { name: "title", weight: 0.8 },
    { name: "content", weight: 0.5 },
    { name: "categories", weight: 0.3 },
  ],
});

const slugOf = (href) => new URL(href, "https://bart.degoe.de").pathname.replace(/^\/|\/$/g, "");

const rankings = Object.fromEntries(
  queries.map((q) => [q, fuse.search(q).map((r) => slugOf(r.item.href))]),
);

writeFileSync(outPath, JSON.stringify(rankings, null, 2));
console.error(`ranked ${queries.length} queries over ${docs.length} docs -> ${outPath}`);
