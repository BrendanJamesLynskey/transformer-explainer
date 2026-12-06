"use client";

/**
 * Chapter 03's "splitting the model dimension over heads" animation: one
 * position's stream (d_model numbers) goes through W_k (or W_q, W_v), the
 * d_model numbers that come out are cut into one coloured slice per head,
 * each head runs attention on its slice, the heads' d_head outputs are put
 * side by side again and W_o mixes them into the attention output. Every
 * state comes from `headsStates` over the `/api/compute/attention` trace,
 * computed in the browser (`computeAttention`), so the cells hold the
 * model's own numbers for the position and prompt chosen.
 */
import { useMemo, useState, type ReactNode } from "react";

import { AnimationPanel } from "@/components/anim/AnimationPanel";
import { useStepper } from "@/components/anim/useStepper";
import { VectorStrip } from "@/components/viz/VectorStrip";
import {
  PHONE_BELOW,
  useContainerWidth,
} from "@/components/viz/useContainerWidth";
import { useSvgFont } from "@/components/viz/useSvgFont";
import { maxAbs, showChar } from "@/lib/anim/format";
import {
  HEADS_KINDS,
  HEADS_MATRIX,
  headsCaption,
  headsKindName,
  headsStates,
  type HeadsKind,
  type HeadsPhase,
} from "@/lib/anim/heads-steps";
import { DEFAULT_PARAMS, computeAttention } from "@/lib/compute/traces";
import { OKABE_ITO, PART_COLOUR } from "@/lib/viz/palette";

import { WeightsToggle, useWeightKind } from "./WeightsToggle";

/** One outline colour per head (the heat fill keeps the sign of each number). */
const HEAD_COLOUR = [
  OKABE_ITO.purple,
  OKABE_ITO.green,
  OKABE_ITO.sky,
  OKABE_ITO.yellow,
];

const ORDER: HeadsPhase[] = [
  "stream",
  "project",
  "split",
  "attend",
  "join",
  "update",
];

export default function HeadsSplitAnimation({
  testId = "heads-split-animation",
  title = "Splitting the model dimension over heads",
  children,
}: {
  testId?: string;
  title?: string;
  children?: ReactNode;
}): JSX.Element {
  const [text, setText] = useState(DEFAULT_PARAMS.text);
  const [pos, setPos] = useState(3);
  const [kind, setKind] = useState<HeadsKind>("K");
  const [weights, setWeights] = useWeightKind();
  const tr = useMemo(
    () => computeAttention({ ...DEFAULT_PARAMS, text, weights }),
    [text, weights],
  );
  const states = useMemo(() => headsStates(tr, pos, kind), [tr, pos, kind]);
  const st = useStepper(states.length, {
    stepMs: 1400,
    resetKey: `${text}|${pos}|${kind}|${weights}`,
  });
  const box = useContainerWidth();
  const phone = box.width > 0 && box.width < PHONE_BELOW;
  const W = phone ? 360 : 720;
  const font = useSvgFont(W);
  const fs = font.fs;
  const s = states[st.step]!;
  const at = (p: HeadsPhase) => ORDER.indexOf(s.phase) >= ORDER.indexOf(p);
  const S = tr.tokens.length;

  // ─── layout: rows of d_model cells, one block per stage ──────────────
  const cell = phone ? 19 : 36;
  const rowW = s.dModel * cell;
  const x0 = (W - rowW) / 2;
  const rowH = phone ? 22 : 26;
  const labH = fs(11) + 5;
  const gap = phone ? 12 : 14;
  const sliceW = s.dHead * cell;
  const matrix = HEADS_MATRIX[kind];
  const name = headsKindName(kind);
  const max = Math.max(
    1e-9,
    maxAbs(s.stream),
    maxAbs(s.vec ?? []),
    maxAbs(s.joined ?? []),
    maxAbs(s.update ?? []),
  );

  // y of each row's top
  const yStream = labH;
  const yVec = yStream + rowH + gap + labH + 2;
  const yAttn = yVec + rowH + gap + labH + (at("split") ? 8 : 0);
  const yOut = yAttn + rowH + gap + labH;
  const yJoin = yOut + rowH + gap + labH;
  const yUpd = yJoin + rowH + gap + labH;
  const H = yUpd + rowH + 6;

  const short = font.narrow || phone;
  const label = (full: string, brief: string) => (short ? brief : full);
  const headOutline = (h: number) => HEAD_COLOUR[h % HEAD_COLOUR.length]!;
  // the cell index that starts head h's slice: its outline marks the slice
  const sliceBrackets = (y: number, tid: string) =>
    Array.from({ length: s.nHeads }, (_, h) => (
      <g key={h} data-testid={`${tid}-${h}`}>
        <rect
          x={x0 + h * sliceW}
          y={y - 2}
          width={sliceW}
          height={rowH + 4}
          rx={3}
          fill="none"
          stroke={headOutline(h)}
          strokeWidth={2.5}
        />
      </g>
    ));
  const bracketLabel = (y: number, h: number) => (
    <text
      key={h}
      x={x0 + h * sliceW + sliceW / 2}
      y={y}
      textAnchor="middle"
      fontSize={fs(11)}
      fontWeight={600}
      fill={headOutline(h)}
    >
      {label(
        `head ${h + 1}: numbers ${h * s.dHead + 1} to ${(h + 1) * s.dHead}`,
        `head ${h + 1}`,
      )}
    </text>
  );

  const visual = (
    <div ref={box.ref} className="min-w-0">
      <svg
        ref={font.ref}
        viewBox={`0 0 ${W} ${H}`}
        className="mx-auto w-full text-neutral-800 dark:text-neutral-200"
        role="img"
        aria-label={`One position's ${s.dModel} stream numbers become ${s.dModel} ${name} numbers through ${matrix}; those are cut into ${s.nHeads} slices of ${s.dHead}, one per head; each head runs attention on its slice; the ${s.nHeads} outputs of ${s.dHead} are joined into ${s.dModel} numbers and mixed by W_o. The cells are the model's numbers, orange negative and blue positive.`}
        data-phase={s.phase}
      >
        <VectorStrip
          testId="heads-stream"
          x={x0}
          y={yStream}
          values={s.stream}
          cell={cell}
          height={rowH}
          max={max}
          fontSize={fs(11)}
          label={label(
            `the stream at position ${s.pos} (${s.dModel} numbers, the model dimension)`,
            `stream, ${s.dModel} numbers`,
          )}
        />
        <text
          x={W / 2}
          y={yVec - 6}
          textAnchor="middle"
          fontSize={fs(11)}
          fontWeight={at("project") ? 700 : 400}
          fill="currentColor"
        >
          {label(
            `× ${matrix} (every number is computed from all ${s.dModel})`,
            `× ${matrix}`,
          )}
        </text>
        <VectorStrip
          testId="heads-vec"
          x={x0}
          y={yVec}
          values={s.vec ?? new Array<null>(s.dModel).fill(null)}
          cell={cell}
          height={rowH}
          max={max}
          fontSize={fs(11)}
        />
        {at("split") && (
          <g data-testid="heads-slices">
            {sliceBrackets(yVec, "heads-slice")}
            {Array.from({ length: s.nHeads }, (_, h) =>
              bracketLabel(yVec + rowH + 15, h),
            )}
          </g>
        )}
        {/* each head's attention over the positions up to this one */}
        {Array.from({ length: s.nHeads }, (_, h) => {
          const a = s.attn?.[h];
          const ws = sliceW / S;
          return (
            <g key={h} data-testid={`heads-attn-${h}`} data-filled={!!a}>
              <text
                x={x0 + h * sliceW}
                y={yAttn - 4}
                fontSize={fs(11)}
                fill="currentColor"
              >
                {label(
                  `head ${h + 1}'s attention over positions 0 to ${s.pos}`,
                  `head ${h + 1} attention`,
                )}
              </text>
              {Array.from({ length: S }, (_, j) => {
                const w = a?.[j];
                return (
                  <g key={j}>
                    <rect
                      x={x0 + h * sliceW + j * ws + 0.5}
                      y={yAttn}
                      width={ws - 1}
                      height={rowH}
                      rx={2}
                      fill={w === undefined ? "none" : PART_COLOUR.attn}
                      fillOpacity={w === undefined ? 0 : 0.08 + 0.9 * w}
                      stroke={headOutline(h)}
                      strokeOpacity={at("attend") ? 1 : 0.25}
                      strokeDasharray={w === undefined ? "3 2" : undefined}
                    />
                    <text
                      x={x0 + h * sliceW + j * ws + ws / 2}
                      y={yAttn + rowH / 2 + fs(10) / 3}
                      textAnchor="middle"
                      fontSize={fs(10)}
                      fill="currentColor"
                    >
                      {showChar(tr.tokens[j] ?? "?")}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
        {/* each head's output: d_head numbers */}
        <g data-testid="heads-out" data-filled={!!s.headOut}>
          <text x={x0} y={yOut - 4} fontSize={fs(11)} fill="currentColor">
            {label(
              `each head's output (${s.dHead} numbers each)`,
              `head outputs, ${s.dHead} each`,
            )}
          </text>
          {Array.from({ length: s.nHeads }, (_, h) => (
            <g key={h}>
              <VectorStrip
                x={x0 + h * sliceW}
                y={yOut}
                values={s.headOut?.[h] ?? new Array<null>(s.dHead).fill(null)}
                cell={cell}
                height={rowH}
                max={max}
                fontSize={fs(11)}
              />
              <rect
                x={x0 + h * sliceW}
                y={yOut - 2}
                width={sliceW}
                height={rowH + 4}
                rx={3}
                fill="none"
                stroke={headOutline(h)}
                strokeWidth={2.5}
                strokeOpacity={at("attend") ? 1 : 0.25}
              />
            </g>
          ))}
        </g>
        <VectorStrip
          testId="heads-joined"
          x={x0}
          y={yJoin}
          values={s.joined ?? new Array<null>(s.dModel).fill(null)}
          cell={cell}
          height={rowH}
          max={max}
          fontSize={fs(11)}
          label={label(
            `joined side by side: ${s.nHeads} × ${s.dHead} = ${s.dModel} numbers`,
            `joined: ${s.nHeads} × ${s.dHead} = ${s.dModel}`,
          )}
        />
        {at("join") && (
          <g data-testid="heads-joined-slices">
            {sliceBrackets(yJoin, "heads-join-slice")}
          </g>
        )}
        <VectorStrip
          testId="heads-update"
          x={x0}
          y={yUpd}
          values={s.update ?? new Array<null>(s.dModel).fill(null)}
          cell={cell}
          height={rowH}
          max={max}
          fontSize={fs(11)}
          label={label(
            `× W_o: the attention output for position ${s.pos} (${s.dModel} numbers)`,
            `× W_o: the update, ${s.dModel} numbers`,
          )}
        />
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
      summary={`One position's ${s.dModel}-number stream becomes a key, query or value of ${s.dModel} numbers, is cut into ${s.nHeads} slices of ${s.dHead} (one per head), each head runs attention on its slice, and the outputs are joined back to ${s.dModel} numbers and mixed by W_o. The queries and values are cut the same way as the keys: choose which to follow. Every number is the model's, for your prompt and position.`}
      stepper={st}
      stepLabel="step"
      caption={headsCaption(s)}
      visual={visual}
      equation={children}
      params={
        <>
          <label className="flex min-w-0 flex-col gap-1 text-sm">
            <span className={labelText}>Your prompt</span>
            <input
              type="text"
              value={text}
              maxLength={S - 1}
              onChange={(e) => {
                setText(e.target.value.toLowerCase());
                setPos((p) =>
                  Math.min(p, Math.max(e.target.value.length - 1, 0)),
                );
              }}
              aria-label="Heads prompt"
              className={select}
            />
          </label>
          <label className="flex min-w-0 flex-col gap-1 text-sm">
            <span className={labelText}>Position</span>
            <select
              value={s.pos}
              onChange={(e) => setPos(Number(e.target.value))}
              aria-label="Heads position"
              className={select}
            >
              {Array.from({ length: Math.max(text.length, 1) }, (_, j) => (
                <option key={j} value={j}>
                  {j} ({showChar(tr.tokens[j] ?? "?")})
                </option>
              ))}
            </select>
          </label>
          <label className="flex min-w-0 flex-col gap-1 text-sm">
            <span className={labelText}>Vector</span>
            <select
              value={kind}
              onChange={(e) => setKind(e.target.value as HeadsKind)}
              aria-label="Heads vector"
              className={select}
            >
              {HEADS_KINDS.map((k) => (
                <option key={k} value={k}>
                  {headsKindName(k)} ({k})
                </option>
              ))}
            </select>
          </label>
          <WeightsToggle
            value={weights}
            onChange={setWeights}
            label="Heads weights"
          />
        </>
      }
    />
  );
}
