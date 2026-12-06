/**
 * Chapter 08's animation: how the KV cache builds up. The states come from
 * `genStates` (the generation loop of chapter 07, greedy here so the same
 * prompt always gives the same run), keeping only each round's forward
 * pass: the K and V rows of the traced model are the cache, and the
 * attention weights of the newest position's query (from the same traced
 * pass, rerun here) are the row that reads it. Each round is two steps:
 *
 *   write   the round's new keys and values join the cache: every prompt
 *           position at once in round 1 (the "prefill"), one column per
 *           block and head in each later round (a "decode" step)
 *   read    the newest position's query attends over the whole cache
 *
 * preceded by an empty cache. Next to the cache the states carry a counter:
 * positions cached, bytes used, and the positions run through the model so
 * far with the cache and without it.
 */
import { tracedForward } from "@/lib/compute/traces";
import { genStates, type GenState, type KvBlock } from "@/lib/anim/gen-steps";
import { promptIds } from "@/lib/anim/overview-steps";
import type { ModelConfig, ModelWeights } from "@/lib/transformer/model";

/** Bytes per cached number in the counter: 32-bit floats. */
export const KV_BYTES_PER_NUMBER = 4;

/**
 * Llama 3 8B's published shape (the Llama 3 paper,
 * arXiv 2407.21783, Table 3, and Meta's model card): 32 layers, 32 query heads and 8 key-value
 * heads (grouped-query attention) of 128 numbers each, BF16 weights, so
 * 2 bytes per cached number.
 */
export const LLAMA3_8B = {
  layers: 32,
  queryHeads: 32,
  kvHeads: 8,
  dHead: 128,
  bytesPerNumber: 2,
} as const;

export type KvPhase = "empty" | "write" | "read";

export type KvState = {
  phase: KvPhase;
  /** Prompt-reading round 0, then one round per generated token. */
  round: number;
  /** The newest position (-1 while the cache is empty). */
  pos: number;
  context: number[];
  seqLen: number;
  nBlocks: number;
  nHeads: number;
  /** Numbers per head in a key (and in a value). */
  dHead: number;
  /** The cache: per block, one K row and one V row per cached position. */
  cache: KvBlock[];
  /** Positions whose keys and values were written this round. */
  fresh: number[];
  /** `attn[block][head][position]`: the newest query's weights. */
  attn: number[][][];
  /** Positions in the cache. */
  positions: number;
  /** Cache size at KV_BYTES_PER_NUMBER bytes per number. */
  bytes: number;
  /** Positions run through the model so far, with the cache. */
  workCached: number;
  /** The same without a cache: every round reruns the whole context. */
  workNaive: number;
};

/**
 * Bytes of KV cache for `positions` positions:
 * 2 (K and V) × layers × KV heads × head dimension × positions × bytes.
 */
export function kvBytes(
  layers: number,
  kvHeads: number,
  dHead: number,
  positions: number,
  bytesPerNumber: number,
): number {
  return 2 * layers * kvHeads * dHead * positions * bytesPerNumber;
}

/** All states of the build-up for `text`. */
export function kvStates(
  text: string,
  config: ModelConfig,
  weights: ModelWeights,
): KvState[] {
  const S = config.seq_len;
  const dHead = config.d_model / config.n_heads;
  const common = {
    seqLen: S,
    nBlocks: config.n_blocks,
    nHeads: config.n_heads,
    dHead,
  };
  const size = (positions: number) =>
    kvBytes(
      config.n_blocks,
      config.n_heads,
      dHead,
      positions,
      KV_BYTES_PER_NUMBER,
    );
  const out: KvState[] = [
    {
      ...common,
      phase: "empty",
      round: 0,
      pos: -1,
      context: promptIds(text, S),
      cache: Array.from({ length: config.n_blocks }, () => ({ K: [], V: [] })),
      fresh: [],
      attn: [],
      positions: 0,
      bytes: 0,
      workCached: 0,
      workNaive: 0,
    },
  ];
  const rounds = genStates(text, config, weights, {
    mode: "top-k",
    temperature: 1,
    k: 1,
    p: 1,
    rounds: S,
  }).filter((s: GenState) => s.phase === "forward");
  let workCached = 0;
  let workNaive = 0;
  for (const r of rounds) {
    const L = r.pos + 1;
    workCached += r.fresh.length;
    workNaive += L;
    // the newest query's attention weights: the traced pass over the same
    // context (padded to the model's length, as `genStates` does)
    const ids = r.context.concat(new Array<number>(S - L).fill(0));
    const tr = tracedForward(ids, config, weights);
    const attn = tr.blocks.map((bt) =>
      bt.attn.weights.map((m) => m[r.pos]!.slice(0, L)),
    );
    const base: KvState = {
      ...common,
      phase: "write",
      round: r.round,
      pos: r.pos,
      context: r.context,
      cache: r.cache,
      fresh: r.fresh,
      attn,
      positions: L,
      bytes: size(L),
      workCached,
      workNaive,
    };
    out.push(base, { ...base, phase: "read" });
  }
  return out;
}

const plural = (n: number, one: string, many: string) =>
  `${n} ${n === 1 ? one : many}`;

/** The caption for one state. */
export function kvCaption(s: KvState): string {
  if (s.phase === "empty")
    return `Before the first token the cache is empty: ${plural(s.nBlocks, "block", "blocks")}, each with ${plural(s.nHeads, "head", "heads")}, each head with a K grid and a V grid that can hold ${s.seqLen} positions.`;
  const heads = s.nBlocks * s.nHeads;
  const L = s.positions;
  if (s.phase === "write")
    return s.round === 0
      ? `Prefill: one pass over the ${L}-token prompt writes a key and a value for every prompt position, in all ${heads} heads at once (${L} columns each, ${s.bytes} bytes).`
      : `Decode: the new token at position ${s.pos} writes one key and one value column in each of the ${heads} heads. The ${L - 1} earlier columns are untouched (${s.bytes} bytes now).`;
  return `The query at position ${s.pos} scores against all ${plural(L, "cached key", "cached keys")} in each head and blends the cached values by those weights; the cache is read, not rewritten.`;
}
