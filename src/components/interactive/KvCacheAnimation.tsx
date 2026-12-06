"use client";

/**
 * Chapter 08's animation: how the KV cache builds up. The prompt is read in
 * one pass (the prefill), writing a key and a value for every prompt
 * position in every block and head; then each generated token writes one
 * more column per head, and the newest query reads across the whole cache.
 * Every state comes from `kvStates` (the generation loop's traced forward
 * pass, in the browser), so the grids hold the model's own keys and values
 * and the strips the model's own attention weights. A counter shows the
 * positions cached and the bytes they take.
 */
import { useId, useMemo, useState, type ReactNode } from "react";

import { AnimationPanel } from "@/components/anim/AnimationPanel";
import { useStepper } from "@/components/anim/useStepper";
import {
  PHONE_BELOW,
  useContainerWidth,
} from "@/components/viz/useContainerWidth";
import { useSvgFont } from "@/components/viz/useSvgFont";
import { showChar } from "@/lib/anim/format";
import { kvCaption, kvStates } from "@/lib/anim/kv-steps";
import { DEFAULT_PARAMS, configFor } from "@/lib/compute/traces";
import { ALPHABET } from "@/lib/transformer/tokenizer";
import { weightsFor } from "@/lib/transformer/trained";
import { LEVEL_COLOUR, MUTED, PART_COLOUR, heat } from "@/lib/viz/palette";

import { usePreset } from "./usePreset";
import { WeightsToggle, useWeightKind } from "./WeightsToggle";

const chr = (id: number) => showChar(ALPHABET[id] ?? "?");
const fmt = (n: number) => n.toLocaleString("en-GB");

export default function KvCacheAnimation({
  testId = "kv-cache-animation",
  title = "How the KV cache builds up",
  children,
}: {
  testId?: string;
  title?: string;
  children?: ReactNode;
}): JSX.Element {
  const [text, setText] = useState("the");
  const [seed, setSeed] = useState(DEFAULT_PARAMS.seed);
  const [hover, setHover] = useState<string | null>(null);
  const [kind, setKind] = useWeightKind();
  usePreset(setText, setSeed);
  const config = useMemo(() => configFor({ ...DEFAULT_PARAMS, seed }), [seed]);
  const weights = useMemo(() => weightsFor(config, kind), [config, kind]);
  const states = useMemo(
    () => kvStates(text, config, weights),
    [text, config, weights],
  );
  const st = useStepper(states.length, {
    stepMs: 1100,
    resetKey: `${text}|${seed}|${kind}`,
  });
  const box = useContainerWidth();
  const phone = box.width > 0 && box.width < PHONE_BELOW;
  const W = phone ? 360 : 720;
  const font = useSvgFont(W);
  const fs = font.fs;
  const s = states[st.step]!;
  const hl = s.phase === "empty" ? "" : s.phase;
  const lit = (key: string) => hl === key || hover === key;
  const S = s.seqLen;
  const hatch = `kv-hatch-${useId().replace(/:/g, "")}`;

  // ─── layout: one cell per (block, head): a K grid, a V grid and, under
  // the K grid, the newest query's attention weights ───────────────────────
  const kc = 18;
  const kr = 8;
  const gutter = 18;
  const gw = S * kc;
  const gh = s.dHead * kr;
  const stripH = 12;
  // under each grid: the column-axis line and the callout line
  const axisH = 2 * (fs(10) + 3);
  const cellH = fs(11) + 8 + gh + axisH + 8 + stripH + fs(11) + 14;
  const perRow = phone ? 1 : s.nHeads;
  const cellW = 2 * gw + gutter;
  const gapX = (W - perRow * cellW) / (perRow + 1);
  const cells = Array.from({ length: s.nBlocks * s.nHeads }, (_, ci) => ({
    b: Math.floor(ci / s.nHeads),
    h: ci % s.nHeads,
    // phone: one cell per row; desktop: one block per row
    x: phone ? (W - cellW) / 2 : gapX + (ci % s.nHeads) * (cellW + gapX),
    y: (phone ? ci : Math.floor(ci / s.nHeads)) * cellH,
  }));
  const rows = phone ? cells.length : s.nBlocks;
  const H = rows * cellH + 4;
  const kvMax = Math.max(
    1e-9,
    ...s.cache.flatMap((c) => [...c.K.flat(), ...c.V.flat()].map(Math.abs)),
  );
  const fullBytes = states[states.length - 1]!.bytes;
  const reading = s.phase === "read";

  const visual = (
    <div ref={box.ref} className="min-w-0">
      <div className="mb-3 space-y-1 text-sm" data-testid="kv-counter">
        <p>
          Cached: <strong data-testid="kv-positions">{s.positions}</strong> of{" "}
          {S} positions · <strong data-testid="kv-bytes">{fmt(s.bytes)}</strong>{" "}
          bytes ({fmt(fullBytes)} at the end: the last token drawn is never run,
          so it is never cached)
        </p>
        <div
          aria-hidden="true"
          className="h-2 w-full rounded bg-neutral-200 dark:bg-neutral-800"
        >
          <div
            className="h-2 rounded"
            style={{
              width: `${fullBytes > 0 ? (100 * s.bytes) / fullBytes : 0}%`,
              backgroundColor: LEVEL_COLOUR.hbm,
            }}
          />
        </div>
        <p data-testid="kv-work">
          Positions run through the model so far: with the cache{" "}
          <strong>{s.workCached}</strong>, without it{" "}
          <strong>{s.workNaive}</strong>
        </p>
        <p className="text-neutral-600 dark:text-neutral-400">
          Context:{" "}
          <span className="font-mono">
            {s.context.slice(0, Math.max(s.positions, 0)).map(chr).join(" ") ||
              "(none yet)"}
          </span>
        </p>
      </div>
      <svg
        ref={font.ref}
        viewBox={`0 0 ${W} ${H}`}
        className="mx-auto w-full text-neutral-800 dark:text-neutral-200"
        role="img"
        aria-label="The KV cache of every block and head: a grid of keys and a grid of values with one column per cached position, empty slots dashed, and the newest column outlined, and under each key grid one attention weight per cached position from the newest query"
      >
        <defs>
          <pattern
            id={hatch}
            width={5}
            height={5}
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <rect width={5} height={5} fill={MUTED.light} fillOpacity={0.2} />
          </pattern>
        </defs>
        {cells.map(({ b, h, x, y }) => {
          const c = s.cache[b]!;
          const lo = h * s.dHead;
          return (
            <g key={`${b}-${h}`} data-testid={`kv-cell-${b}-${h}`}>
              {(["K", "V"] as const).map((k, j) => {
                const gx = x + j * (gw + gutter);
                const gy = y + fs(11) + 8;
                return (
                  <g key={k} data-testid={`kv-${b}-${h}-${k}`}>
                    <text
                      x={gx}
                      y={gy - 5}
                      fontSize={fs(11)}
                      fill="currentColor"
                    >
                      block {b + 1} head {h + 1} {k}
                    </text>
                    {/* the room for the whole context, empty until written */}
                    <rect
                      x={gx - 1}
                      y={gy - 1}
                      width={gw + 2}
                      height={gh + 2}
                      fill={`url(#${hatch})`}
                      stroke={LEVEL_COLOUR.hbm}
                      strokeWidth={lit("write") ? 2.5 : 1.2}
                      strokeDasharray="3 3"
                    />
                    <text
                      transform={`translate(${gx - 5} ${gy + gh / 2}) rotate(-90)`}
                      textAnchor="middle"
                      fontSize={fs(10)}
                      fill="currentColor"
                      data-testid={`kv-row-axis-${b}-${h}-${k}`}
                    >
                      {s.dHead} numbers
                    </text>
                    <text
                      x={gx}
                      y={gy + gh + fs(10) + 2}
                      fontSize={fs(10)}
                      fill="currentColor"
                      data-testid={`kv-col-axis-${b}-${h}-${k}`}
                    >
                      {phone ? "positions →" : "cached positions →"}
                    </text>
                    {s.positions > 0 && b === 0 && h === 0 && (
                      <text
                        x={
                          gx +
                          (s.positions - 1 >= S - 3
                            ? s.positions * kc - 1
                            : (s.positions - 1) * kc)
                        }
                        y={gy + gh + 2 * (fs(10) + 3) - 1}
                        textAnchor={s.positions - 1 >= S - 3 ? "end" : "start"}
                        fontSize={fs(10)}
                        fontWeight={600}
                        fill="currentColor"
                        data-testid={`kv-callout-${k}`}
                      >
                        {phone
                          ? `↑ ${k === "K" ? "key" : "value"}`
                          : `↑ one token's ${k === "K" ? "key" : "value"}`}
                      </text>
                    )}
                    {c[k].map((row, i) => (
                      <g
                        key={i}
                        data-testid={`kv-${b}-${h}-${k}-col-${i}`}
                        data-fresh={
                          (s.phase === "write" && s.fresh.includes(i)) ||
                          undefined
                        }
                      >
                        {row.slice(lo, lo + s.dHead).map((v, d) => {
                          const hc = heat(v, kvMax);
                          return (
                            <rect
                              key={d}
                              x={gx + i * kc}
                              y={gy + d * kr}
                              width={kc - 1}
                              height={kr - 0.5}
                              fill={hc.fill}
                              fillOpacity={hc.fillOpacity}
                            />
                          );
                        })}
                        {i === s.positions - 1 && (
                          <rect
                            x={gx + i * kc - 1}
                            y={gy - 1}
                            width={kc + 1}
                            height={gh + 2}
                            fill="none"
                            stroke={PART_COLOUR.attn}
                            strokeWidth={2}
                            data-testid={`kv-newest-${b}-${h}-${k}`}
                          />
                        )}
                        {s.phase === "write" && s.fresh.includes(i) && (
                          <rect
                            x={gx + i * kc - 0.5}
                            y={gy - 0.5}
                            width={kc}
                            height={gh + 1}
                            fill="none"
                            stroke="currentColor"
                            strokeWidth={1.5}
                          />
                        )}
                      </g>
                    ))}
                  </g>
                );
              })}
              {/* the newest query's attention over the cache */}
              <g data-testid={`kv-attn-${b}-${h}`}>
                {Array.from({ length: S }, (_, i) => {
                  const w = reading ? (s.attn[b]?.[h]?.[i] ?? 0) : 0;
                  const ay = y + fs(11) + 8 + gh + axisH + 8;
                  return (
                    <g key={i}>
                      <rect
                        x={x + i * kc}
                        y={ay}
                        width={kc - 1}
                        height={stripH}
                        fill="none"
                        stroke={MUTED.light}
                        strokeWidth={0.6}
                      />
                      {w > 0 && (
                        <rect
                          x={x + i * kc}
                          y={ay}
                          width={kc - 1}
                          height={stripH}
                          fill={PART_COLOUR.attn}
                          fillOpacity={0.1 + 0.9 * w}
                          data-testid={`kv-attn-${b}-${h}-${i}`}
                        />
                      )}
                    </g>
                  );
                })}
                <text
                  x={x}
                  y={y + fs(11) + 8 + gh + axisH + 8 + stripH + fs(11) + 2}
                  data-testid={`kv-attn-label-${b}-${h}`}
                  fontSize={fs(11)}
                  fill="currentColor"
                  fontWeight={lit("read") ? 700 : 400}
                >
                  {phone
                    ? "one weight per cached position"
                    : "newest query: one weight per cached position"}
                </text>
              </g>
            </g>
          );
        })}
      </svg>
    </div>
  );

  const select =
    "focus-ring h-11 rounded border border-neutral-300 bg-white px-2 font-mono text-sm dark:border-neutral-700 dark:bg-neutral-950";
  const labelText = "font-medium text-neutral-700 dark:text-neutral-300";
  return (
    <AnimationPanel
      testId={testId}
      title={title}
      summary="The prompt is read in one pass that fills the KV cache for every prompt position; then each new token adds one column per head and its query reads the whole cache. In each grid a column is one position's key (or value), a vector of 8 numbers, one per row. A counter shows the positions and bytes held. Every number is the model's, on your prompt."
      stepper={st}
      stepLabel="step"
      caption={kvCaption(s)}
      visual={visual}
      equation={children}
      hl={hl}
      onEquationHover={setHover}
      params={
        <>
          <label className="flex min-w-0 flex-col gap-1 text-sm">
            <span className={labelText}>
              Your prompt (up to {S - 1} characters)
            </span>
            <input
              type="text"
              value={text}
              maxLength={S - 1}
              onChange={(e) => setText(e.target.value.toLowerCase())}
              aria-label="Cache prompt"
              className={select}
            />
          </label>
          <label className="flex min-w-0 flex-col gap-1 text-sm">
            <span className={labelText}>
              {kind === "trained"
                ? "Seed (unused with trained weights)"
                : "Seed (the weights)"}
            </span>
            <input
              type="number"
              value={seed}
              onChange={(e) => setSeed(Math.trunc(Number(e.target.value || 0)))}
              aria-label="Cache seed"
              className={select}
            />
          </label>
          <WeightsToggle
            value={kind}
            onChange={setKind}
            label="Cache weights"
          />
        </>
      }
    />
  );
}
