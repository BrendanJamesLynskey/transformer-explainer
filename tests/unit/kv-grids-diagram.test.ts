/**
 * Chapter 08's "where the grids come from" diagram states the byte sums
 * with the learn values the chapter's prose uses, and draws one cell per
 * head and per grouped-query group.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { KvGridsDiagram } from "@/components/viz/KvGridsDiagram";
import { learnValue } from "@/lib/learn/values";

const html = renderToStaticMarkup(KvGridsDiagram());

describe("KvGridsDiagram", () => {
  it("quotes the toy model's and Llama's bytes from the learn values", () => {
    expect(html).toContain(
      `= ${learnValue("decoder.kvBytesPerPosition")} B per position`,
    );
    expect(html).toContain(
      `= ${learnValue("decoder.kvLlamaKiBPerToken")} KiB per token`,
    );
  });

  it("draws every head and every key-value group", () => {
    expect(html.match(/data-testid="kv-diagram-head-/g)).toHaveLength(4);
    expect(html.match(/data-testid="kv-diagram-gqa-/g)).toHaveLength(8);
    expect(html).toContain("32 query heads");
    expect(html).toContain("8 key-value heads");
  });

  it("has a label that says what it shows", () => {
    expect(html).toMatch(/role="img" aria-label="Where the cache grids/);
  });
});
