// Embed chunks AND queries with the same ternlight WASM encoder the browser will run.
// Mirrors build_minilm.mjs's shape exactly so downstream assembly is model-agnostic.
import { readFileSync, writeFileSync } from "node:fs";

const [, , inPath, outPath, pkg] = process.argv;
if (!pkg) {
  console.error("usage: node build_ternlight.mjs <in.json> <out.json> <@ternlight/base|@ternlight/mini>");
  process.exit(1);
}
const { chunks, queries } = JSON.parse(readFileSync(inPath, "utf8"));

const { embed: rawEmbed } = await import(pkg);
const embed = (text) => {
  const v = rawEmbed(text);
  const norm = Math.hypot(...v);
  if (Math.abs(norm - 1) > 1e-3) {
    throw new Error(`${pkg} embed() returned non-unit-norm vector (norm=${norm}) for text: ${text.slice(0, 60)}`);
  }
  return Array.from(v);
};

const vectors = [];
for (const { text } of chunks) vectors.push(embed(text));

const queryVectors = {};
for (const q of queries ?? []) queryVectors[q] = embed(q);

writeFileSync(
  outPath,
  JSON.stringify({
    model: pkg,
    dims: vectors[0].length,
    posts: chunks.map((c) => c.post),
    vectors,
    queryVectors,
  }),
);
console.error(`embedded ${vectors.length} chunks + ${Object.keys(queryVectors).length} queries at ${vectors[0].length}d`);
