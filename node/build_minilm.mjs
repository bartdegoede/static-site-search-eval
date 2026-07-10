// Embed chunks AND queries with the same ONNX q8 weights the browser will download.
import { readFileSync, writeFileSync } from "node:fs";
import { pipeline } from "@huggingface/transformers";

const [, , inPath, outPath] = process.argv;
const { chunks, queries } = JSON.parse(readFileSync(inPath, "utf8"));

const extract = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", { dtype: "q8" });
const embed = async (text) => {
  const out = await extract(text, { pooling: "mean", normalize: true });
  return Array.from(out.data);
};

const vectors = [];
for (const { text } of chunks) vectors.push(await embed(text));

const queryVectors = {};
for (const q of queries ?? []) queryVectors[q] = await embed(q);

writeFileSync(
  outPath,
  JSON.stringify({
    model: "Xenova/all-MiniLM-L6-v2",
    dims: vectors[0].length,
    posts: chunks.map((c) => c.post),
    vectors,
    queryVectors,
  }),
);
console.error(`embedded ${vectors.length} chunks + ${Object.keys(queryVectors).length} queries at ${vectors[0].length}d`);
