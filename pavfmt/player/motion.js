// What moves, as functions of the time t in seconds. Nothing here keeps a state, so any moment can be drawn on its own.

const POWER = { sine: 1.6, quad: 2, cubic: 3, quart: 4, expo: 6 };
const between = (a, b, p) => a + (b - a) * p;
const share = (t, start, end) => (end > start ? Math.min(1, Math.max(0, (t - start) / (end - start))) : Number(t >= start));

/** Where a function that only rises has this value, between 0 and 100. */
function solve(rising, value) {
  let low = 0, high = 100;
  for (let i = 0; i < 40; i++) rising((low + high) / 2) < value ? (low = (low + high) / 2) : (high = (low + high) / 2);
  return low;
}

/** How far something has come, 0 to 1, when the share p of its time is over. `how`: "linear", "in cubic", "out quad", "in-out quart", "overshoot 10" (percent past the end), "spring 25 2" (percent, swings). */
export function ease(how, p) {
  const [kind, by, swings] = how.split(" ");
  const n = POWER[by] || 3;
  if (kind === "in") return p ** n;
  if (kind === "out") return 1 - (1 - p) ** n;
  if (kind === "in-out") return p < 0.5 ? (2 * p) ** n / 2 : 1 - (2 - 2 * p) ** n / 2;
  if (kind === "overshoot") {
    const back = solve((s) => (4 * s ** 3) / (27 * (s + 1) ** 2), by / 100);
    return 1 + (back + 1) * (p - 1) ** 3 + back * (p - 1) ** 2;
  }
  if (kind === "spring" && p < 1) {
    const turn = 2 * Math.PI * swings;
    const fade = solve((f) => -Math.exp((-f * (Math.PI - Math.atan(f / turn))) / turn) * Math.cos(Math.atan(f / turn)), -by / 100);
    return 1 - Math.exp(-fade * p) * Math.cos(turn * p);
  }
  return p;
}

/** Where a layer is at t, from its place at rest: x and y in pixels, scale, turn in degrees. Before its first move it waits where that begins. */
export function pose(layer, t) {
  let at = { x: 0, y: 0, scale: 1, turn: 0 };
  (layer.moves || []).forEach((m, i) => {
    if (i && t < m.start) return;
    const from = { x: 0, y: 0, scale: 1, turn: 0, ...m.from };
    const to = { x: 0, y: 0, scale: 1, turn: 0, ...m.to };
    const p = ease(m.ease, share(t, m.start, m.end));
    at = Object.fromEntries(Object.keys(to).map((k) => [k, between(from[k], to[k], p)]));
  });
  return at;
}

/** Is it on screen? */
export const shown = (layer, t) => t > layer.start - 0.001 && t < layer.end - 0.001;

const SIDE = { right: 1, left: 3, down: 2, up: 0 };
/** Cut a box so that the share p of it shows, uncovered towards `way`. `room` in percent lets through what reaches over the box, such as an outline. */
function clip(way, p, room = 0) {
  const sides = [-room, -room, -room, -room];
  sides[SIDE[way] ?? 1] = (100 + 2 * room) * (1 - p) - room;
  return `inset(${sides.map((part) => `${part.toFixed(2)}%`).join(" ")})`;
}

/** The CSS of a layer at t: its moves, and how it enters and leaves. */
export function style(layer, t) {
  const { x, y, scale, turn } = pose(layer, t);
  const css = { transform: `translate(${x.toFixed(2)}px, ${y.toFixed(2)}px) rotate(${turn.toFixed(2)}deg) scale(${Math.max(0, scale).toFixed(4)})`, opacity: 1, clipPath: "none" };
  for (const [how, p] of [
    [layer.enter, share(t, layer.start, layer.start + (layer.enter?.lasts || 0))],
    [layer.exit, 1 - share(t, layer.end - (layer.exit?.lasts || 0), layer.end)],
  ]) {
    if (!how || p >= 1) continue;
    if (how.style === "fade") css.opacity *= p;
    if (how.style === "wipe") css.clipPath = clip(how.way, p, 10);
    if (how.style === "pop") css.transform += ` scale(${between(0.3, 1, ease(how.ease || "out cubic", p)).toFixed(4)})`;
    if (how.style === "slide") css.transform += ` translate(0, ${(60 * (1 - ease(how.ease || "out cubic", p))).toFixed(2)}%)`;
  }
  return css;
}

/** The pieces of a text at t as [words, CSS]: what is not there yet is only invisible, so that nothing jumps when it comes. */
export function pieces(text, t) {
  const typed = [
    [text.enter, share(t, text.start, text.start + (text.enter?.lasts || 0))],
    [text.exit, 1 - share(t, text.end - (text.exit?.lasts || 0), text.end)],
  ].find(([how, p]) => how?.style === "type" && p < 1);
  if (typed) {
    const letters = [...text.text];
    const n = 1 + Math.floor((letters.length - 1) * typed[1] + 0.001);
    return [[letters.slice(0, n).join(""), {}], [letters.slice(n).join(""), { opacity: 0 }]];
  }
  if (!text.words) return [[text.text, {}]];
  const active = text.words.findLastIndex(([start]) => t > start - 0.001);
  return text.words.map(([start, word], i) => [word, { opacity: text.fixed || i <= active ? 1 : 0, color: i === active && text.highlight ? text.highlight : text.colour }]);
}

const pen = typeof document === "undefined" ? null : document.createElement("canvas").getContext("2d");

const face = ({ slant = "normal", weight = 400, size, font }) => `${slant} ${weight} ${size}px "${font}", sans-serif`;

/** How far the line the letters stand on is below the top of the text. */
function baseline(text) {
  pen.font = face(text);
  const ink = pen.measureText("x");
  return (text.leading || text.size * 1.2) / 2 + (ink.fontBoundingBoxAscent - ink.fontBoundingBoxDescent) / 2;
}

/** The CSS that puts a text so that its first line stands on y, and x is its middle, or its left or right edge as `align` says. */
export function type(text) {
  const { x, y, size, leading = size * 1.2, align = "center", outline } = text;
  const base = baseline(text);
  const lines = text.text.split("\n").length;
  return {
    position: "absolute",
    left: `${x}px`,
    top: `${y - base}px`,
    translate: { center: "-50%", left: "0", right: "-100%" }[align],
    transformOrigin: `50% ${base - size * 0.35 + ((lines - 1) * leading) / 2}px`,
    font: face(text),
    lineHeight: `${leading}px`,
    letterSpacing: `${text.spacing || 0}px`,
    textAlign: align,
    whiteSpace: "pre",
    width: "max-content",
    color: text.colour,
    WebkitTextStroke: outline ? `${2 * outline[0]}px ${outline[1]}` : "",
    paintOrder: "stroke fill",
    textShadow: text.shadow || "none",
  };
}

/** The CSS of the box of colour a text stands on: `up` and `down` from its base lines, `sides` beyond its ends. */
export const ground = (text) => {
  const { up, down, sides, round = 0, colour } = text.ground;
  const top = baseline(text) - up;
  const leading = text.leading || text.size * 1.2;
  return { position: "absolute", zIndex: -1, left: `${-sides}px`, right: `${-sides}px`, top: `${top}px`, height: `${up + (text.text.split("\n").length - 1) * leading + down}px`, background: colour, borderRadius: `${round}px` };
};

/** The box of the letters themselves where a text rests: left, top, right, bottom. */
function ink(text) {
  pen.font = face(text);
  pen.letterSpacing = `${text.spacing || 0}px`;
  pen.textAlign = text.align || "center";
  const lines = text.text.split("\n").map((line) => pen.measureText(line));
  const leading = text.leading || text.size * 1.2;
  const box = [
    text.x - Math.max(...lines.map((l) => l.actualBoundingBoxLeft)), text.y - lines[0].actualBoundingBoxAscent,
    text.x + Math.max(...lines.map((l) => l.actualBoundingBoxRight)), text.y + (lines.length - 1) * leading + lines.at(-1).actualBoundingBoxDescent,
  ];
  pen.letterSpacing = "0px";
  return box;
}

/** Whether this computer lacks a font: then the letters come out as those that were named in its place. */
function lacks(font) {
  const wide = (names) => { pen.font = `72px ${names}`; return pen.measureText("mmmmmmmlli0O@").width; };
  return ["monospace", "serif"].every((other) => wide(`"${font}", ${other}`) === wide(other));
}

/** What is wrong with the texts of a page, each in a line that says what to do. Where they rest: what they pass on their way is meant. */
export function faults({ width, height, texts }, box = ink, missing = lacks) {
  const name = (t) => `“${t.text.replaceAll("\n", " ")}”`;
  const when = (from, to) => `${from.toFixed(2)}-${to.toFixed(2)}`;
  const boxes = texts.map(box), found = [];
  for (const font of new Set(texts.map((t) => t.font)))
    if (missing(font)) found.push(`The font ${font} is not on this computer, so ${name(texts.find((t) => t.font === font))} is drawn in other letters, and its size does not fit. Take one that is here.`);
  texts.forEach((t, i) => {
    const [left, top, right, bottom] = boxes[i];
    const over = Math.max(-left, -top, right - width, bottom - height);
    if (!t.withCamera && over > 0.01 * width) {
      const fits = t.align === "left" ? (width - t.x) / (right - t.x) : t.align === "right" ? t.x / (t.x - left) : Math.min(t.x, width - t.x) / Math.max(t.x - left, right - t.x);
      found.push(`${name(t)} ${when(t.start, t.end)} reaches ${Math.round(over)} px out of the picture.${fits > 0 && fits < 1 ? ` With size ${Math.floor(t.size * fits * 0.97)} it fits.` : " Give it another place."}`);
    }
    texts.slice(i + 1).forEach((o, k) => {
      const [l, u, r, b] = boxes[i + 1 + k], from = Math.max(t.start, o.start), to = Math.min(t.end, o.end);
      const wide = Math.min(right, r) - Math.max(left, l), high = Math.min(bottom, b) - Math.max(top, u);
      if (!t.withCamera === !o.withCamera && to - from > 0.1 && wide > 0 && high > 0.1 * Math.min(bottom - top, b - u)) found.push(`${name(t)} and ${name(o)} lie on each other from ${when(from, to)}, ${Math.round(high)} px high. Move one of them or make it smaller.`);
    });
  });
  return found;
}

/** What the camera does to a picture at t, as a CSS transform about the top left corner. */
export function camera(shot, t) {
  return (shot?.camera || [])
    .map((m) => {
      if (m.shake) {
        const left = t < m.start || t > m.end ? 0 : m.shake * (1 - share(t, m.start, m.end));
        const n = Math.round(t * 30);
        return `translate(${(left * Math.sin(n * 12.9898)).toFixed(2)}px, ${(left * Math.sin(n * 78.233)).toFixed(2)}px)`;
      }
      const { x, y, scale, turn } = pose({ moves: [m] }, t);
      const [cx, cy] = m.at;
      return `translate(${(cx + x).toFixed(2)}px, ${(cy + y).toFixed(2)}px) rotate(${turn.toFixed(3)}deg) scale(${scale.toFixed(5)}) translate(${-cx}px, ${-cy}px)`;
    })
    .join(" ");
}

/** How a picture of one's own has to be enlarged and shifted so that it fills the screen at every moment of these camera moves: a CSS transform about its middle. */
export function cover(shot, width, height) {
  const seen = [[0, width], [0, height]];
  const moves = shot.camera || [];
  const shake = Math.max(0, ...moves.map((m) => m.shake || 0));
  for (let i = 0; i <= 60; i++) {
    const t = between(shot.start, shot.end, i / 60);
    for (const corner of [[0, 0], [width, 0], [0, height], [width, height]]) {
      // where on the picture a corner of the screen lies
      const at = moves.filter((m) => !m.shake).reduce(([a, b], m) => {
        const { x, y, scale, turn } = pose({ moves: [m] }, t);
        const [cx, cy] = m.at;
        const [u, v, back] = [(a - cx - x) / scale, (b - cy - y) / scale, (-turn * Math.PI) / 180];
        return [u * Math.cos(back) - v * Math.sin(back) + cx, u * Math.sin(back) + v * Math.cos(back) + cy];
      }, corner);
      at.forEach((v, k) => (seen[k] = [Math.min(seen[k][0], v), Math.max(seen[k][1], v)]));
    }
  }
  const [x, y] = [(seen[0][0] + seen[0][1] - width) / 2, (seen[1][0] + seen[1][1] - height) / 2];
  const scale = Math.max((seen[0][1] - seen[0][0] + 2 * shake) / width, (seen[1][1] - seen[1][0] + 2 * shake) / height);
  return `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) scale(${scale.toFixed(4)})`;
}

const WAY = { left: [-1, 0], right: [1, 0], up: [0, -1], down: [0, 1] };

/** CSS of the shot that comes (`into`) and of the one that goes, while a join is under way. */
export function join(how, t) {
  const p = share(t, how.start, how.end);
  const [x, y] = WAY[how.way] || WAY.left;
  const slide = (by) => ({ transform: `translate(${(100 * x * by).toFixed(3)}%, ${(100 * y * by).toFixed(3)}%)` });
  const quick = ease("in-out cubic", p);
  if (how.type === "push") return { into: slide(quick - 1), out: slide(quick) };
  if (how.type === "whip") {
    const filter = `blur(${(30 * Math.sin(Math.PI * p)).toFixed(1)}px)`;
    return { into: { ...slide(quick - 1), filter }, out: { ...slide(quick), filter } };
  }
  if (how.type === "wipe") return { into: { clipPath: clip(how.way, p) }, out: {} };
  if (how.type === "zoom") return { into: { opacity: p, transform: `scale(${between(0.7, 1, quick).toFixed(4)})` }, out: { transform: `scale(${between(1, 1.6, quick).toFixed(4)})` } };
  return { into: { opacity: p }, out: {} };
}

/** How dense a fade or a flash lies over the picture at t, 0 to 1. */
export const veil = (v, t) => (t > v.start - 0.001 && t < v.end - 0.001 ? between(v.from, v.to, share(t, v.start, v.end)) : 0);
