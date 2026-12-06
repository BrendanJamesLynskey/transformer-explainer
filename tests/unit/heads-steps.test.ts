/**
 * Chapter 03's heads animation shows the model's own numbers: the stream
 * is the trace's LayerNorm output, the projected vector is the trace's
 * K, Q or V row, the slices are equal cuts of it, the heads' outputs
 * joined are the trace's concatenation, and the last step is the trace's
 * attention output.
 */
import { describe, expect, it } from "vitest";

import { concatHeads } from "@/lib/anim/attention-steps";
import {
  HEADS_KINDS,
  headSlice,
  headsCaption,
  headsStates,
} from "@/lib/anim/heads-steps";
import { DEFAULT_PARAMS, computeAttention } from "@/lib/compute/traces";

const tr = computeAttention({ ...DEFAULT_PARAMS, weights: "trained" });
const dModel = DEFAULT_PARAMS.dModel;

describe("headsStates", () => {
  it("has six steps in order, for every position and kind", () => {
    for (const kind of HEADS_KINDS)
      for (let pos = 0; pos < tr.tokens.length; pos++) {
        const st = headsStates(tr, pos, kind);
        expect(st.map((s) => s.phase)).toEqual([
          "stream",
          "project",
          "split",
          "attend",
          "join",
          "update",
        ]);
      }
  });

  it("starts from the trace's stream and projected vector", () => {
    for (const kind of HEADS_KINDS) {
      const st = headsStates(tr, 3, kind);
      expect(st[0]!.stream).toEqual(tr.ln1[3]);
      expect(st[0]!.vec).toBeNull();
      expect(st[1]!.vec).toEqual(tr[kind][3]);
      expect(st[1]!.vec).toHaveLength(dModel);
    }
  });

  it("cuts the vector into equal slices, one per head", () => {
    const s = headsStates(tr, 3, "K")[2]!;
    expect(s.nHeads).toBe(2);
    expect(s.dHead).toBe(dModel / 2);
    expect(headSlice(s.vec!, 0, s.dHead)).toEqual(s.vec!.slice(0, 8));
    expect(headSlice(s.vec!, 1, s.dHead)).toEqual(s.vec!.slice(8, 16));
  });

  it("gives each head causal weights that sum to one and d_head outputs", () => {
    const s = headsStates(tr, 3, "V")[3]!;
    expect(s.attn).toHaveLength(2);
    for (const w of s.attn!) {
      expect(w).toHaveLength(4);
      expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
    }
    for (const o of s.headOut!) expect(o).toHaveLength(8);
    expect(s.joined).toBeNull();
  });

  it("joins the head outputs into d_model numbers, then applies W_o", () => {
    const st = headsStates(tr, 5, "Q");
    const join = st[4]!;
    expect(join.joined).toEqual(concatHeads(tr)[5]);
    expect([...join.headOut![0]!, ...join.headOut![1]!]).toEqual(join.joined);
    expect(join.joined).toHaveLength(dModel);
    expect(st[5]!.update).toEqual(tr.output[5]);
    expect(st[3]!.update).toBeNull();
  });

  it("describes every step in words that carry the model's sizes", () => {
    const st = headsStates(tr, 3, "K");
    expect(headsCaption(st[2]!)).toContain("d_head = 16 / 2 = 8");
    expect(headsCaption(st[4]!)).toContain("8 + 8 = 16");
    for (const s of st) expect(headsCaption(s).length).toBeGreaterThan(20);
  });
});
