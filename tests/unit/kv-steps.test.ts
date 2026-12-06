/**
 * Chapter 08's KV-cache animation shows the model's own keys, values and
 * attention weights: the cache is the traced forward pass's K and V, each
 * round writes only the new positions, the old columns never change, the
 * query's weights are a causal row that sums to one, and the counter's
 * bytes follow 2 x layers x heads x d_head x positions x bytes per number.
 */
import { describe, expect, it } from "vitest";

import {
  KV_BYTES_PER_NUMBER,
  LLAMA3_8B,
  kvBytes,
  kvCaption,
  kvStates,
} from "@/lib/anim/kv-steps";
import { tracedForward } from "@/lib/compute/traces";
import { learnValue } from "@/lib/learn/values";
import { encode } from "@/lib/transformer/tokenizer";
import { TRAINED_CONFIG, trainedWeights } from "@/lib/transformer/trained";

const config = TRAINED_CONFIG;
const w = trainedWeights();

describe("kvStates", () => {
  const st = kvStates("the", config, w);

  it("starts empty, then a write and a read step per round", () => {
    expect(st.map((s) => s.phase)).toEqual([
      "empty",
      ...Array.from({ length: 5 }, () => ["write", "read"]).flat(),
    ]);
    expect(st[0]!.positions).toBe(0);
    expect(st[0]!.bytes).toBe(0);
    expect(st.map((s) => s.positions)).toEqual([
      0, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
    ]);
  });

  it("the prefill writes every prompt position, each decode step one", () => {
    const writes = st.filter((s) => s.phase === "write");
    expect(writes.map((s) => s.fresh)).toEqual([[0, 1, 2], [3], [4], [5], [6]]);
    for (const s of st.filter((x) => x.phase === "read"))
      expect(s.fresh.length).toBeGreaterThan(0);
  });

  it("the cache is the traced forward pass's K and V", () => {
    const last = st[st.length - 1]!;
    const ids = last.context.concat([0]);
    const tr = tracedForward(ids, config, w);
    last.cache.forEach((c, b) => {
      expect(c.K).toEqual(tr.blocks[b]!.attn.K.slice(0, 7));
      expect(c.V).toEqual(tr.blocks[b]!.attn.V.slice(0, 7));
    });
    expect(encode("the", 3)).toEqual(st[1]!.context);
  });

  it("a cached column never changes when later ones are added", () => {
    const writes = st.filter((s) => s.phase === "write");
    for (let r = 1; r < writes.length; r++)
      writes[r - 1]!.cache.forEach((c, b) => {
        expect(writes[r]!.cache[b]!.K.slice(0, c.K.length)).toEqual(c.K);
        expect(writes[r]!.cache[b]!.V.slice(0, c.V.length)).toEqual(c.V);
      });
  });

  it("each head's attention row covers the cache and sums to one", () => {
    for (const s of st.filter((x) => x.phase === "read")) {
      expect(s.attn).toHaveLength(config.n_blocks);
      for (const heads of s.attn) {
        expect(heads).toHaveLength(config.n_heads);
        for (const row of heads) {
          expect(row).toHaveLength(s.positions);
          expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
        }
      }
    }
  });

  it("the counter's bytes are 2 x layers x heads x d_head x positions x 4", () => {
    const dHead = config.d_model / config.n_heads;
    for (const s of st)
      expect(s.bytes).toBe(
        2 *
          config.n_blocks *
          config.n_heads *
          dHead *
          s.positions *
          KV_BYTES_PER_NUMBER,
      );
    expect(st[1]!.bytes).toBe(768);
    expect(st[st.length - 1]!.bytes).toBe(1792);
  });

  it("work: the cache runs each position once, no cache reruns the context", () => {
    const last = st[st.length - 1]!;
    expect(last.workCached).toBe(7);
    expect(last.workNaive).toBe(3 + 4 + 5 + 6 + 7);
    expect(learnValue("decoder.kvWorkCached")).toBe(7);
    expect(learnValue("decoder.kvWorkNaive")).toBe(25);
  });

  it("every state has a caption", () => {
    for (const s of st) expect(kvCaption(s).length).toBeGreaterThan(30);
  });
});

describe("the cache sizes the chapter quotes", () => {
  it("the toy model: 256 bytes a position, 2,048 when full", () => {
    expect(learnValue("decoder.kvBytesPerPosition")).toBe(256);
    expect(learnValue("decoder.kvBytesFull")).toBe(2048);
  });
  it("Llama 3 8B: 131,072 bytes (128 KiB) a token, 1 GiB at 8,192, 16 GiB at 131,072", () => {
    const m = LLAMA3_8B;
    expect(m.layers * m.queryHeads).toBe(32 * 32);
    expect(kvBytes(m.layers, m.kvHeads, m.dHead, 1, m.bytesPerNumber)).toBe(
      131072,
    );
    expect(learnValue("decoder.kvLlamaKiBPerToken")).toBe(128);
    expect(learnValue("decoder.kvLlamaGiB8k")).toBe(1);
    expect(learnValue("decoder.kvLlamaGiB128k")).toBe(16);
    expect(learnValue("decoder.kvLlamaGqaSaving")).toBe(4);
  });
});
