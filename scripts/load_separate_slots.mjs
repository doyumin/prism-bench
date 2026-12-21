// Load one model on a remote LM Studio with a separate KV cache per slot (the CLI has no such option).
// Usage: node load.mjs <host> <model key>
import { LMStudioClient } from "@lmstudio/sdk";
const [host, key] = process.argv.slice(2);
const client = new LMStudioClient({ baseUrl: `ws://${host}:1234` });
for (const m of await client.llm.listLoaded()) await m.unload();
const model = await client.llm.load(key, {
  verbose: false,
  config: { contextLength: 20480, maxParallelPredictions: 2, gpu: { ratio: "max" }, useUnifiedKvCache: false },
});
const c = await model.getLoadConfig();
console.log(key, "context", c.contextLength, "slots", c.maxParallelPredictions, "unified", c.useUnifiedKvCache);
process.exit(c.useUnifiedKvCache === false ? 0 : 1);
