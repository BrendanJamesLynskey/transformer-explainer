/**
 * Chapter 08's "where the grids come from": the toy model as a tree (model,
 * blocks, heads, one K grid and one V grid per head) with the bytes one
 * position adds, and below it Llama 3 8B's sum and its grouped-query
 * attention (32 query heads sharing 8 key-value heads).
 *
 * Server Component, drawn in a 360-unit viewBox so the labels stay at least
 * 11 px on a phone. The toy model's shape comes from `TRAINED_CONFIG` and
 * the cache constants from `kv-steps`, the same ones the counter and the
 * chapter's `<V>` values use; nothing is typed in.
 */
import { KV_BYTES_PER_NUMBER, LLAMA3_8B, kvBytes } from "@/lib/anim/kv-steps";
import { TRAINED_CONFIG } from "@/lib/transformer/trained";
import { OKABE_ITO, LEVEL_COLOUR } from "@/lib/viz/palette";

const W = 360;
const FS = 11.5;
const K_FILL = OKABE_ITO.sky;
const V_FILL = OKABE_ITO.orange;

const fmt = (n: number) => n.toLocaleString("en-GB");

/** A rounded label box centred on `cx`. */
function Box({
  cx,
  y,
  w,
  h = 20,
  text,
}: {
  cx: number;
  y: number;
  w: number;
  h?: number;
  text: string;
}): JSX.Element {
  return (
    <g>
      <rect
        x={cx - w / 2}
        y={y}
        width={w}
        height={h}
        rx={4}
        fill="none"
        stroke="currentColor"
        strokeOpacity={0.6}
      />
      <text
        x={cx}
        y={y + h / 2 + FS / 3}
        textAnchor="middle"
        fontSize={FS}
        fill="currentColor"
      >
        {text}
      </text>
    </g>
  );
}

/** A line from (x1, y1) to (x2, y2). */
function Link({
  x1,
  y1,
  x2,
  y2,
}: {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}): JSX.Element {
  return (
    <line
      x1={x1}
      y1={y1}
      x2={x2}
      y2={y2}
      stroke="currentColor"
      strokeOpacity={0.4}
    />
  );
}

/** One head's grid: a column of `n` numbers (one cached position's key or value). */
function Column({
  x,
  y,
  n,
  fill,
}: {
  x: number;
  y: number;
  n: number;
  fill: string;
}): JSX.Element {
  return (
    <g>
      {Array.from({ length: n }, (_, d) => (
        <rect
          key={d}
          x={x}
          y={y + d * 6}
          width={24}
          height={5.5}
          fill={fill}
          fillOpacity={0.35 + 0.05 * (d % 4)}
        />
      ))}
      <rect
        x={x - 1}
        y={y - 1}
        width={26}
        height={n * 6 + 1.5}
        fill="none"
        stroke={LEVEL_COLOUR.hbm}
        strokeDasharray="3 3"
      />
    </g>
  );
}

export function KvGridsDiagram(): JSX.Element {
  const C = TRAINED_CONFIG;
  const nB = C.n_blocks;
  const nH = C.n_heads;
  const dHead = C.d_model / nH;
  const perPos = kvBytes(nB, nH, dHead, 1, KV_BYTES_PER_NUMBER);
  const L = LLAMA3_8B;
  const llamaKiB =
    kvBytes(L.layers, L.kvHeads, L.dHead, 1, L.bytesPerNumber) / 1024;
  const grids = nB * nH * 2;

  // ─── toy model tree ──────────────────────────────────────────────
  const heads = nB * nH;
  const slot = W / heads;
  const hx = (i: number) => slot * (i + 0.5);
  const yModel = 4;
  const yBlock = 44;
  const yHead = 84;
  const yGrid = 124;
  const gridH = dHead * 6;
  const yKV = yGrid + gridH + 14;
  const ySum = yKV + 22;
  const toyLines = [
    `${nB} blocks × ${nH} heads × 2 (K and V)`,
    `× ${dHead} numbers × ${KV_BYTES_PER_NUMBER} B = ${perPos} B per position`,
  ];

  // ─── Llama 3 8B ──────────────────────────────────────────────────
  const yLl = ySum + toyLines.length * 16 + 28;
  const group = L.queryHeads / L.kvHeads;
  const gslot = W / L.kvHeads;
  const yQ = yLl + 76;
  const yKvBox = yQ + 40;
  const llLines = [
    `${L.layers} layers × ${L.kvHeads} key-value heads × 2 (K and V)`,
    `× ${L.dHead} numbers × ${L.bytesPerNumber} B = ${fmt(llamaKiB)} KiB per token`,
  ];
  const H = yKvBox + 20 + 22;

  return (
    <figure className="my-6" data-testid="kv-grids-diagram">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="mx-auto w-full max-w-[560px] text-neutral-800 dark:text-neutral-200"
        role="img"
        aria-label={`Where the cache grids come from. The toy model has ${nB} blocks, each with ${nH} heads, and each head has one K grid and one V grid: ${grids} grids. One cached position adds a column of ${dHead} numbers to each, ${nB} times ${nH} times 2 times ${dHead} times ${KV_BYTES_PER_NUMBER} bytes, ${perPos} bytes. Llama 3 8B has ${L.layers} layers and ${L.kvHeads} key-value heads of ${L.dHead} numbers at ${L.bytesPerNumber} bytes, ${fmt(llamaKiB)} KiB per token, with ${L.queryHeads} query heads sharing the ${L.kvHeads} key-value heads.`}
      >
        <Box cx={W / 2} y={yModel} w={90} text="toy model" />
        {Array.from({ length: nB }, (_, b) => {
          const bx = (hx(b * nH) + hx(b * nH + nH - 1)) / 2;
          return (
            <g key={b}>
              <Link x1={W / 2} y1={yModel + 20} x2={bx} y2={yBlock} />
              <Box cx={bx} y={yBlock} w={90} text={`block ${b + 1}`} />
              {Array.from({ length: nH }, (_, h) => {
                const i = b * nH + h;
                return (
                  <g key={h} data-testid={`kv-diagram-head-${b}-${h}`}>
                    <Link x1={bx} y1={yBlock + 20} x2={hx(i)} y2={yHead} />
                    <Box cx={hx(i)} y={yHead} w={68} text={`head ${h + 1}`} />
                    <Link
                      x1={hx(i)}
                      y1={yHead + 20}
                      x2={hx(i)}
                      y2={yGrid - 4}
                    />
                    <Column x={hx(i) - 27} y={yGrid} n={dHead} fill={K_FILL} />
                    <Column x={hx(i) + 3} y={yGrid} n={dHead} fill={V_FILL} />
                    <text
                      x={hx(i) - 15}
                      y={yKV}
                      textAnchor="middle"
                      fontSize={FS}
                      fill="currentColor"
                    >
                      K
                    </text>
                    <text
                      x={hx(i) + 15}
                      y={yKV}
                      textAnchor="middle"
                      fontSize={FS}
                      fill="currentColor"
                    >
                      V
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
        {toyLines.map((t, i) => (
          <text
            key={i}
            x={W / 2}
            y={ySum + i * 16}
            textAnchor="middle"
            fontSize={FS}
            fontWeight={i === toyLines.length - 1 ? 700 : 400}
            fill="currentColor"
          >
            {t}
          </text>
        ))}
        <line
          x1={0}
          x2={W}
          y1={yLl - 28}
          y2={yLl - 28}
          stroke="currentColor"
          strokeOpacity={0.2}
        />
        <text
          x={W / 2}
          y={yLl - 8}
          textAnchor="middle"
          fontSize={FS}
          fontWeight={600}
          fill="currentColor"
        >
          Llama 3 8B
        </text>
        {llLines.map((t, i) => (
          <text
            key={i}
            x={W / 2}
            y={yLl + 10 + i * 16}
            textAnchor="middle"
            fontSize={FS}
            fontWeight={i === llLines.length - 1 ? 700 : 400}
            fill="currentColor"
          >
            {t}
          </text>
        ))}
        <text
          x={W / 2}
          y={yQ - 8}
          textAnchor="middle"
          fontSize={FS}
          fill="currentColor"
        >
          grouped-query attention, per layer
        </text>
        {Array.from({ length: L.kvHeads }, (_, g) => {
          const cx = gslot * (g + 0.5);
          return (
            <g key={g} data-testid={`kv-diagram-gqa-${g}`}>
              {Array.from({ length: group }, (_, q) => {
                const qx = cx + (q - (group - 1) / 2) * 7;
                return (
                  <g key={q}>
                    <line
                      x1={qx}
                      y1={yQ + 6}
                      x2={cx}
                      y2={yKvBox}
                      stroke="currentColor"
                      strokeOpacity={0.3}
                    />
                    <circle cx={qx} cy={yQ} r={3} fill={OKABE_ITO.vermillion} />
                  </g>
                );
              })}
              <rect
                x={cx - 8}
                y={yKvBox}
                width={16}
                height={16}
                rx={2}
                fill={LEVEL_COLOUR.hbm}
                fillOpacity={0.6}
              />
            </g>
          );
        })}
        <text
          x={W / 2}
          y={yKvBox + 34}
          textAnchor="middle"
          fontSize={FS}
          fill="currentColor"
        >
          {`${L.queryHeads} query heads (dots) share ${L.kvHeads} key-value heads (squares)`}
        </text>
      </svg>
      <figcaption className="mt-2 text-center text-sm text-neutral-600 dark:text-neutral-400">
        Each head holds one K grid and one V grid, so the toy model has {grids}{" "}
        grids. Every cached position adds one column of {dHead} numbers to each.
      </figcaption>
    </figure>
  );
}
