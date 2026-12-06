/**
 * Chapter 03's "splitting the model dimension over heads" animation as a
 * list of model states. For one position of block 0 the states follow a
 * single vector through attention:
 *
 *   stream   the position's stream after LayerNorm: d_model numbers
 *   project  one matrix (W_k, W_q or W_v) makes d_model numbers from them
 *   split    the d_model numbers are cut into one slice per head
 *   attend   each head runs attention on its own slice (weights over the
 *            positions up to this one) and returns d_head numbers
 *   join     the heads' outputs are put side by side: d_model numbers again
 *   update   W_o mixes them into the attention output for this position
 *
 * Every number comes from the `/api/compute/attention` trace (`computeAttention`
 * in the browser): `ln1` is the stream, `K`/`Q`/`V` the projected vectors,
 * `weights` each head's row, `concatHeads` the joined outputs and `output`
 * the result of W_o. Only the slicing is done here.
 */
import { concatHeads, type AttentionTrace } from "@/lib/anim/attention-steps";

export type HeadsPhase =
  | "stream"
  | "project"
  | "split"
  | "attend"
  | "join"
  | "update";

/** Which of the three projected vectors the animation follows. */
export type HeadsKind = "K" | "Q" | "V";

export const HEADS_KINDS: readonly HeadsKind[] = ["K", "Q", "V"];

/** The phases in order: the step list repeats this for one position. */
export const HEADS_PHASES: readonly HeadsPhase[] = [
  "stream",
  "project",
  "split",
  "attend",
  "join",
  "update",
];

/** What the animation needs from the attention trace. */
export type HeadsTrace = AttentionTrace & {
  /** The stream the projections read (after LayerNorm), [S, d_model]. */
  ln1: number[][];
  tokens: string[];
  nHeads: number;
};

export type HeadsState = {
  phase: HeadsPhase;
  kind: HeadsKind;
  pos: number;
  dModel: number;
  nHeads: number;
  dHead: number;
  /** The position's stream: d_model numbers. */
  stream: number[];
  /** The projected vector (key, query or value): d_model numbers, from `project` on. */
  vec: number[] | null;
  /** `attn[h][j]`: head h's weight on position j ≤ pos, from `attend` on. */
  attn: number[][] | null;
  /** `headOut[h]`: head h's d_head output numbers, from `attend` on. */
  headOut: number[][] | null;
  /** The heads' outputs side by side: d_model numbers, from `join` on. */
  joined: number[] | null;
  /** The attention output after W_o: d_model numbers, at `update`. */
  update: number[] | null;
};

/** Slice `h` of `v`: numbers `h * d` to `(h + 1) * d - 1`. */
export function headSlice(
  v: readonly number[],
  h: number,
  d: number,
): number[] {
  return v.slice(h * d, (h + 1) * d);
}

/** All states for position `pos` and the vector `kind`. */
export function headsStates(
  tr: HeadsTrace,
  pos: number,
  kind: HeadsKind,
): HeadsState[] {
  const dModel = tr.Q[0]!.length;
  const dHead = dModel / tr.nHeads;
  const projected = (tr as Record<HeadsKind, number[][]>)[kind][pos]!;
  const attn = tr.weights.map((m) => m[pos]!.slice(0, pos + 1));
  const joined = concatHeads(tr)[pos]!;
  const headOut = Array.from({ length: tr.nHeads }, (_, h) =>
    headSlice(joined, h, dHead),
  );
  const base = {
    kind,
    pos,
    dModel,
    nHeads: tr.nHeads,
    dHead,
    stream: tr.ln1[pos]!,
  };
  const none = { vec: null, attn: null, headOut: null, joined: null };
  return [
    { ...base, phase: "stream", ...none, update: null },
    { ...base, phase: "project", ...none, vec: projected, update: null },
    { ...base, phase: "split", ...none, vec: projected, update: null },
    {
      ...base,
      phase: "attend",
      vec: projected,
      attn,
      headOut,
      joined: null,
      update: null,
    },
    {
      ...base,
      phase: "join",
      vec: projected,
      attn,
      headOut,
      joined,
      update: null,
    },
    {
      ...base,
      phase: "update",
      vec: projected,
      attn,
      headOut,
      joined,
      update: tr.output[pos]!,
    },
  ];
}

/** The name of the projection matrix for a kind. */
export const HEADS_MATRIX: Record<HeadsKind, string> = {
  K: "W_k",
  Q: "W_q",
  V: "W_v",
};

const NAME: Record<HeadsKind, string> = {
  K: "key",
  Q: "query",
  V: "value",
};

/** The vector's name in the caption. */
export function headsKindName(kind: HeadsKind): string {
  return NAME[kind];
}

/** The caption for one state. */
export function headsCaption(s: HeadsState): string {
  const d = s.dModel;
  const dh = s.dHead;
  const n = s.nHeads;
  const m = HEADS_MATRIX[s.kind];
  const name = NAME[s.kind];
  const pieces = Array.from({ length: n }, () => dh).join(" + ");
  switch (s.phase) {
    case "stream":
      return `Position ${s.pos}'s stream, after LayerNorm: ${d} numbers, the model dimension. Every head will read all ${d} of them.`;
    case "project":
      return `One matrix, ${m}, turns the ${d} stream numbers into the position's ${name}: ${d} numbers. Each of them is computed from all ${d} stream numbers.`;
    case "split":
      return `The ${d} ${name} numbers are cut into ${n} slices of ${dh}, one per head: numbers 1 to ${dh} are head 1's, ${dh + 1} to ${d} are head 2's${n > 2 ? ", and so on" : ""}. Each head's d_head = ${d} / ${n} = ${dh}. The queries and values are cut the same way.`;
    case "attend":
      return `Each head runs attention on its own slices: its ${dh}-number query slice scores against the earlier positions' ${dh}-number key slices, and the softmax weights blend their value slices. Each head returns ${dh} numbers.`;
    case "join":
      return `The heads' outputs are put side by side: ${pieces} = ${d} numbers, the model dimension again.`;
    default:
      return `One more matrix, W_o, mixes the ${d} joined numbers into the attention output for position ${s.pos}: ${d} numbers, added back to the stream.`;
  }
}
