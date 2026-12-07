/**
 * A display equation rendered by KaTeX on the server, for an animation's
 * panel. Terms wrapped in \htmlClass{hl-<key>}{…} are coloured like the
 * thing they stand for and highlighted when the animation is on them (the
 * widget sets `data-hl="<key>"` on the panel; see globals.css), and hovering
 * a term highlights the matching part of the picture.
 *
 * Server Component: no KaTeX JavaScript reaches the browser.
 */
import katex from "katex";

/** Inline KaTeX for the $...$ pieces of a "where ..." line; the rest is text. */
function Where({ text }: { text: string }): JSX.Element {
  return (
    <>
      {text.split("$").map((part, i) =>
        i % 2 === 1 ? (
          <span
            key={i}
            dangerouslySetInnerHTML={{
              __html: katex.renderToString(part, {
                displayMode: false,
                throwOnError: true,
                output: "html",
                strict: "ignore",
              }),
            }}
          />
        ) : (
          <span key={i}>{part}</span>
        ),
      )}
    </>
  );
}

export function Eq({
  tex,
  label,
  where,
}: {
  tex: string;
  label: string;
  /** What every symbol stands for, printed under the equation. */
  where?: string;
}): JSX.Element {
  const html = katex
    .renderToString(tex, {
      displayMode: true,
      throwOnError: true,
      output: "html",
      strict: "ignore",
      trust: (ctx) => ctx.command === "\\htmlClass",
    })
    .replace(
      // a wide equation scrolls on a phone: make it keyboard-reachable
      '<span class="katex-display">',
      '<span class="katex-display" tabindex="0">',
    );
  return (
    <>
      <div
        role="math"
        aria-label={label}
        className="eq"
        dangerouslySetInnerHTML={{ __html: html }}
      />
      {where && (
        <p className="eq-where px-1 pb-1 text-xs text-neutral-600 dark:text-neutral-400">
          <Where text={where} />
        </p>
      )}
    </>
  );
}
