/* The ring, the conversation and the step chart: the run console's three pictures.
 *
 * JSON in, DOM out, nothing else. No library, no server path, no fetch: a page hands each component an
 * answer it already has -- /api/activity/<run> (multivac_rsi.activity.feed), the `chart` of /api/run/<run>
 * (run_facts.chart), a card of /api/overview -- or the same JSON saved to a file, which is how a recorded
 * run is replayed somewhere else. Every word drawn comes from that JSON, and is set as text, never as HTML.
 *
 * Colours follow the Multivac-RSI white-paper editorial palette; a position is drawn two ways, recorded by
 * the platform (solid) or inferred from the kind of tool call (dashed, and the word "inferred"), so the
 * difference never rests on colour alone.
 */
(function (root) {
  "use strict";

  /* The SVG namespace, taken from an <svg> the HTML parser made: the components name no address at all. */
  let namespace = null;
  function NS() {
    if (!namespace) {
      const holder = document.createElement("div");
      holder.innerHTML = "<svg></svg>";
      namespace = holder.firstChild.namespaceURI;
    }
    return namespace;
  }
  const COLOURS = {
    canvas: "#FFFFFF", surface: "#F8FAFC", sub: "#F1F5F9", line: "#E2E8F0", strong: "#CBD5E1",
    ink: "#0F172A", body: "#334155", soft: "#475569", faint: "#64748B",
    amber: "#B45309", amberWarm: "#D97706", amberBg: "#FEF3C7", amberInk: "#92400E",
    teal: "#0F766E", blue: "#1D4ED8", violet: "#6D28D9", green: "#15803D", red: "#DC2626"
  };
  /* The three blocks: observe teal, change blue, experiment amber. */
  const BLOCKS = { observe: COLOURS.teal, change: COLOURS.blue, experiment: COLOURS.amber };
  /* Where each block sits on a ring, in degrees from the top: three 90° arcs, three 30° hand-offs. */
  const ARCS = { observe: [-45, 45], change: [75, 165], experiment: [195, 285] };
  const HANDOFFS = [[45, 75], [165, 195], [285, 315]];
  /* The logo's spiral, as docs/assets/readme/hero.svg draws it. */
  const SPIRAL = "M666.00 97.62 L667.63 97.81 L669.22 98.17 L670.76 98.71 L672.20 99.42 L673.55 100.28 L674.79 101.29 L675.89 102.43 L676.85 103.67 L677.66 105.01 L678.30 106.43 L678.78 107.89 L679.08 109.40 L679.20 110.92 L679.15 112.43 L678.93 113.92 L678.54 115.36 L678.00 116.74 L677.30 118.04 L676.46 119.24 L675.50 120.33 L674.43 121.30 L673.26 122.13 L672.01 122.82 L670.70 123.36 L669.35 123.73 L667.97 123.96 L666.59 124.02 L665.22 123.92 L663.88 123.66 L662.58 123.26 L661.35 122.72 L660.20 122.04 L659.14 121.24 L658.19 120.34 L657.36 119.33 L656.65 118.25 L656.07 117.10 L655.64 115.90 L655.34 114.67 L655.19 113.42 L655.19 112.18 L655.32 110.95 L655.60 109.75 L656.01 108.61 L656.54 107.52 L657.19 106.52 L657.94 105.60 L658.78 104.78 L659.71 104.07 L660.70 103.48 L661.75 103.01 L662.83 102.66 L663.94 102.45 L665.05 102.36 L666.16 102.40 L667.24 102.57 L668.29 102.86 L669.29 103.26 L670.23 103.77 L671.09 104.38 L671.87 105.08 L672.56 105.85 L673.15 106.70 L673.64 107.59 L674.01 108.53 L674.27 109.49 L674.42 110.47 L674.45 111.45 L674.37 112.41 L674.18 113.35 L673.89 114.25 L673.50 115.11 L673.02 115.90 L672.46 116.63 L671.82 117.28 L671.13 117.85 L670.38 118.32 L669.58 118.70 L668.76 118.99 L667.92 119.17 L667.08 119.26 L666.24 119.25 L665.41 119.14 L664.62 118.94 L663.86 118.66 L663.15 118.29 L662.49 117.85 L661.90 117.34 L661.38 116.78 L660.93 116.16 L660.56 115.51 L660.27 114.82 L660.07 114.12 L659.95 113.41 L659.92 112.70 L659.96 112.00";

  function node(tag, attrs, parent, text) {
    const element = document.createElementNS(NS(), tag);
    for (const key in attrs || {}) if (attrs[key] != null) element.setAttribute(key, attrs[key]);
    if (text != null) element.textContent = text;
    if (parent) parent.appendChild(element);
    return element;
  }

  function html(tag, className, parent, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text != null) element.textContent = text;
    if (parent) parent.appendChild(element);
    return element;
  }

  function clear(element) { while (element.firstChild) element.removeChild(element.firstChild); }

  function point(cx, cy, degrees, radius) {
    const angle = (degrees - 90) * Math.PI / 180;
    return [cx + radius * Math.cos(angle), cy + radius * Math.sin(angle)];
  }

  function arc(cx, cy, from, to, radius) {
    const [x0, y0] = point(cx, cy, from, radius), [x1, y1] = point(cx, cy, to, radius);
    return `M${x0.toFixed(2)} ${y0.toFixed(2)} A${radius} ${radius} 0 ${to - from > 180 ? 1 : 0} 1 `
      + `${x1.toFixed(2)} ${y1.toFixed(2)}`;
  }

  /* Labels for values that must read differently when they differ: the fewest significant digits (at
   * least `least`) that tell every distinct value apart, up to 10. Equal values share one label. */
  function labels(values, least) {
    const distinct = [...new Set(values.filter(v => v != null && isFinite(v)))];
    for (let digits = least || 2; digits <= 10; digits += 1) {
      const shown = distinct.map(v => Number(Number(v).toPrecision(digits)).toString());
      if (new Set(shown).size === distinct.length) {
        const by = new Map(distinct.map((v, i) => [v, shown[i]]));
        return values.map(v => by.has(v) ? by.get(v) : "");
      }
    }
    return values.map(v => v == null ? "" : String(v));
  }

  function tokens(n) {
    if (n == null || !isFinite(n)) return "-";
    const units = [[1e9, "B"], [1e6, "M"], [1e3, "k"]];
    for (const [size, unit] of units) if (Math.abs(n) >= size) return (n / size).toFixed(n / size >= 10 ? 0 : 1) + unit;
    return String(Math.round(n));
  }

  /* ------------------------------------------------------------------ logo */
  function logo(size) {
    const svg = node("svg", { viewBox: "651 94 32 34", width: size || 27, height: size || 27, "aria-hidden": "true",
                              class: "brand-logo" });
    node("path", { d: SPIRAL, fill: "none", stroke: COLOURS.amber, "stroke-width": 2.4, "stroke-linecap": "round" }, svg);
    return svg;
  }

  /* ------------------------------------------------------------------ ring */
  /* Draw one run's ring into `svg`.
   * `state`: {ring: {block, how_known, position} or null, lap: number or null,
   *           laps: [{n, scored, current}], filter: block or null, onBlock(block)}. */
  function ring(svg, state) {
    clear(svg);
    svg.setAttribute("viewBox", "0 0 380 380");
    const C = 190, R = 106, place = state.ring;
    for (const [a, b] of HANDOFFS) {
      node("path", { d: arc(C, C, a + 5, b - 5, R), fill: "none", stroke: COLOURS.strong,
                     "stroke-width": 2, "stroke-dasharray": "2 5" }, svg);
    }
    /* Minimalist single inner guide track with delicate radial lap ticks (zero nested C-arcs). */
    const innerR = R - 18;
    node("path", { d: `M ${C} ${C - innerR} A ${innerR} ${innerR} 0 1 1 ${C} ${C + innerR} A ${innerR} ${innerR} 0 1 1 ${C} ${C - innerR}`,
                   fill: "none", stroke: COLOURS.line, "stroke-width": 1 }, svg);
    const laps = state.laps || [];
    if (laps.length) {
      const shown = laps.slice(-24);
      const step = 360 / Math.max(shown.length, 12);
      shown.forEach((lap, index) => {
        const deg = index * step;
        const [x0, y0] = point(C, C, deg, innerR - 3.5);
        const [x1, y1] = point(C, C, deg, innerR + 3.5);
        node("line", {
          x1: x0.toFixed(2), y1: y0.toFixed(2), x2: x1.toFixed(2), y2: y1.toFixed(2),
          stroke: lap.scored ? COLOURS.amber : COLOURS.strong,
          "stroke-width": lap.current ? 2.2 : (lap.scored ? 1.7 : 1.3),
          "stroke-linecap": "round",
          opacity: lap.scored ? 0.9 : 0.65,
        }, svg);
      });
    }
    for (const block of Object.keys(ARCS)) {
      const [a, b] = ARCS[block];
      const here = place && place.block === block;
      const picked = state.filter === block;
      const path = node("path", { d: arc(C, C, a + 5, b - 5, R), fill: "none", stroke: BLOCKS[block],
        "stroke-width": here || picked ? 11 : 7, "stroke-linecap": "round", "data-block": block,
        opacity: state.filter && !picked ? 0.25 : here ? 1 : 0.55, style: "cursor:pointer" }, svg);
      const mid = (a + b) / 2;
      const labelR = block === "observe" ? R + 26 : R + 22;
      const [lx, ly] = point(C, C, mid, labelR);
      const anchor = block === "change" ? "start" : block === "experiment" ? "end" : "middle";
      const label = node("text", { x: lx.toFixed(1), y: (ly + 4).toFixed(1), "text-anchor": anchor,
        fill: here || picked ? COLOURS.ink : COLOURS.faint, "data-block": block,
        style: "font:600 10.5px ui-monospace,monospace;letter-spacing:.11em;cursor:pointer" }, svg, block.toUpperCase());
      if (state.onBlock) [path, label].forEach(e => e.addEventListener("click", () => state.onBlock(block)));
    }
    node("text", { x: C, y: C - 10, "text-anchor": "middle", fill: COLOURS.faint,
                   style: "font:600 10px ui-monospace,monospace;letter-spacing:.18em" }, svg, "LAP");
    node("text", { x: C, y: C + 24, "text-anchor": "middle", fill: COLOURS.ink,
                   style: "font:700 32px system-ui,sans-serif" }, svg, state.lap == null ? "-" : String(state.lap));
    const scoredCount = laps.filter(l => l && l.scored).length;
    if (laps.length) {
      node("text", { x: C, y: C + 44, "text-anchor": "middle", fill: COLOURS.faint,
                     style: "font:10px ui-monospace,monospace" }, svg,
           scoredCount + " scored");
    }
    if (place && ARCS[place.block]) {
      const [a, b] = ARCS[place.block], [x, y] = point(C, C, (a + b) / 2, R);
      const inferred = place.how_known === "inferred";
      node("circle", { cx: x, cy: y, r: 6.5, fill: inferred ? COLOURS.canvas : COLOURS.ink,
                       stroke: inferred ? COLOURS.ink : COLOURS.canvas, "stroke-width": 2,
                       "stroke-dasharray": inferred ? "3 3" : null }, svg);
    }
    node("text", { x: C, y: 360, "text-anchor": "middle", fill: COLOURS.faint,
                   style: "font:10.5px ui-monospace,monospace" }, svg,
         !place ? "no place known" : place.how_known === "inferred" ? "inferred from the tool call"
           : place.how_known === "defined" ? "platform operation · by definition" : "recorded by the platform");
    return svg;
  }

  /* A small ring for a card: the block it is in bright, a dot (dashed when inferred), the lap. */
  function miniRing(svg, place, lap) {
    clear(svg);
    svg.setAttribute("viewBox", "0 0 92 92");
    const c = 46, r = 33;
    for (const block of Object.keys(ARCS)) {
      const [a, b] = ARCS[block], here = place && place.block === block;
      node("path", { d: arc(c, c, a + 5, b - 5, r), fill: "none", stroke: BLOCKS[block],
                     "stroke-width": here ? 7 : 4, "stroke-linecap": "round", opacity: here ? 1 : 0.28 }, svg);
      if (here) {
        const [x, y] = point(c, c, (a + b) / 2, r), inferred = place.how_known === "inferred";
        node("circle", { cx: x, cy: y, r: 5.5, fill: inferred ? COLOURS.canvas : COLOURS.ink,
                         stroke: inferred ? COLOURS.ink : COLOURS.canvas, "stroke-width": 1.8,
                         "stroke-dasharray": inferred ? "2.4 2.4" : null }, svg);
      }
    }
    node("text", { x: c, y: c - 3, "text-anchor": "middle", fill: COLOURS.faint,
                   style: "font:600 8px ui-monospace,monospace;letter-spacing:.16em" }, svg, "LAP");
    node("text", { x: c, y: c + 15, "text-anchor": "middle", fill: COLOURS.ink,
                   style: "font:700 18px system-ui,sans-serif" }, svg, lap == null ? "-" : String(lap));
    return svg;
  }

  /* --------------------------------------------------------- step charts */
  /* The best-so-far line of `steps` ([[tokens, best], ...], as run_facts.summary_steps gives it), small. */
  function spark(svg, steps, w, h) {
    clear(svg);
    w = w || 160; h = h || 30;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("preserveAspectRatio", "none");
    steps = (steps || []).filter(p => p && isFinite(p[0]) && isFinite(p[1]));
    if (!steps.length) return svg;
    const xs = steps.map(p => p[0]), vs = steps.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), v0 = Math.min(...vs), v1 = Math.max(...vs);
    const X = t => 3 + (w - 10) * (x1 === x0 ? 0.1 : (t - x0) / (x1 - x0));
    const Y = v => h - 3 - (h - 6) * (v1 === v0 ? 0.5 : (v - v0) / (v1 - v0));
    let d = "";
    steps.forEach((p, i) => { d += i ? ` H${X(p[0]).toFixed(1)} V${Y(p[1]).toFixed(1)}` : `M${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`; });
    d += ` H${w - 3}`;
    node("path", { d, fill: "none", stroke: COLOURS.amber, "stroke-width": 1.8, "vector-effect": "non-scaling-stroke" }, svg);
    return svg;
  }

  /* The score-against-tokens chart of one run: every scored attempt where the whole stack's tokens stood
   * when it was submitted, the best so far as an amber line, the reference dashed. `chart` is run_facts.chart:
   *   {status, metric, direction, points: [{kind, index, stack_tokens, score, best, label}], total_tokens}
   * `options`: {budget: token cap or null, onPoint(point), selected: index}. */
  function stepChart(svg, chart, options) {
    options = options || {};
    clear(svg);
    svg.setAttribute("viewBox", "0 0 400 190");
    const X0 = 46, X1 = 388, Y0 = 14, Y1 = 150;
    const points = ((chart && chart.points) || []).filter(p => p.stack_tokens != null && isFinite(p.stack_tokens) && p.score != null && isFinite(p.score));
    if (!chart || chart.status !== "ok" || !points.length) {
      node("text", { x: 200, y: 95, "text-anchor": "middle", fill: COLOURS.faint,
                     style: "font:11px ui-monospace,monospace" }, svg,
           chart && chart.status && chart.status !== "ok" ? "no scored attempt yet (" + chart.status + ")"
             : "no scored attempt yet");
      return svg;
    }
    const scores = points.map(p => p.score).concat(points.map(p => p.best).filter(v => v != null && isFinite(v)));
    let lo = Math.min(...scores), hi = Math.max(...scores);
    if (lo === hi) { lo -= Math.abs(lo) * 0.05 || 0.5; hi += Math.abs(hi) * 0.05 || 0.5; }
    const pad = (hi - lo) * 0.08;
    lo -= pad; hi += pad;
    const top = Math.max(options.budget || 0, chart.total_tokens || 0, ...points.map(p => p.stack_tokens)) || 1;
    const xs = t => X0 + (X1 - X0) * t / top;
    const lower = chart.direction === "minimize";
    const ys = v => lower ? Y0 + (Y1 - Y0) * (v - lo) / (hi - lo) : Y1 - (Y1 - Y0) * (v - lo) / (hi - lo);
    const ticks = [lo + pad, (lo + hi) / 2, hi - pad];
    labels(ticks, 2).forEach((text, i) => {
      node("line", { x1: X0, x2: X1, y1: ys(ticks[i]), y2: ys(ticks[i]), stroke: COLOURS.line, "stroke-width": 1 }, svg);
      node("text", { x: X0 - 6, y: ys(ticks[i]) + 3, "text-anchor": "end", fill: COLOURS.faint,
                     style: "font:10px ui-monospace,monospace" }, svg, text);
    });
    [0, 0.25, 0.5, 0.75, 1].forEach(f => node("text", { x: xs(top * f), y: Y1 + 14, "text-anchor": "middle",
      fill: COLOURS.faint, style: "font:10px ui-monospace,monospace" }, svg, tokens(top * f)));
    node("text", { x: X1, y: Y1 + 30, "text-anchor": "end", fill: COLOURS.faint, style: "font:10px ui-monospace,monospace" },
         svg, "tokens used by the whole stack" + (options.budget ? " · cap " + tokens(options.budget) : ""));
    const reference = points.find(p => p.kind === "reference");
    if (reference) {
      node("line", { x1: X0, x2: X1, y1: ys(reference.score), y2: ys(reference.score), stroke: COLOURS.faint,
                     "stroke-width": 1, "stroke-dasharray": "4 4" }, svg);
      node("text", { x: X1, y: ys(reference.score) - 4, "text-anchor": "end", fill: COLOURS.faint,
                     style: "font:10px ui-monospace,monospace" }, svg, "reference " + labels([reference.score], 4)[0]);
    }
    let d = "";
    points.filter(p => p.best != null && isFinite(p.best)).forEach((p, i) => {
      d += i ? ` H${xs(p.stack_tokens).toFixed(1)} V${ys(p.best).toFixed(1)}`
             : `M${xs(p.stack_tokens).toFixed(1)} ${ys(p.best).toFixed(1)}`;
    });
    if (d) node("path", { d: d + ` H${xs(chart.total_tokens || points[points.length - 1].stack_tokens).toFixed(1)}`,
                          fill: "none", stroke: COLOURS.amber, "stroke-width": 2.4, "stroke-linejoin": "round" }, svg);
    points.filter(p => p.kind !== "reference").forEach(p => {
      const dot = node("circle", { cx: xs(p.stack_tokens), cy: ys(p.score), r: 5,
        fill: p.improved ? COLOURS.amber : COLOURS.soft, stroke: COLOURS.canvas,
        "stroke-width": options.selected === p.index ? 3 : 1.5, style: "cursor:pointer" }, svg);
      node("title", {}, dot, "#" + p.index + " · " + labels([p.score], 4)[0]
           + (p.pool_rank != null && p.pool_size != null ? " · #" + p.pool_rank + "/" + p.pool_size : "")
           + (p.score_at_submit != null ? " (at-submit " + labels([p.score_at_submit], 4)[0] + ")" : "")
           + " at " + tokens(p.stack_tokens)
           + " tokens" + (p.label ? " · " + p.label : ""));
      node("text", { x: xs(p.stack_tokens), y: ys(p.score) - 9, "text-anchor": "middle", fill: COLOURS.ink,
                     style: "font:600 10px ui-monospace,monospace" }, svg, "#" + p.index);
      if (options.onPoint) dot.addEventListener("click", () => options.onPoint(p));
    });
    return svg;
  }

  /* ---------------------------------------------------------- conversation */
  /* Which block a row is in, and how that is known: the place the platform recorded or matched by time
   * (where.position, when it is a block), else the block a rule inferred from the tool call, else none. */
  function placeOf(row, call) {
    const where = (row && row.where) || {};
    if (where.position && BLOCKS[where.position]) return { block: where.position, how_known: where.how_known || "recorded" };
    if (call && call.block && BLOCKS[call.block]) return { block: call.block, how_known: call.inferred ? "inferred" : "recorded" };
    return { block: null, how_known: where.how_known || "unknown" };
  }

  function when(row) {
    const t = row.started_at || row.ended_at || "";
    return t.length >= 19 ? t.slice(11, 19) : t;
  }

  function duration(s) {
    if (s == null || !isFinite(s)) return "";
    return s < 10 ? s.toFixed(1) + "s" : s < 60 ? Math.round(s) + "s" : Math.round(s / 60) + "m";
  }

  function drawRow(id, row, call) {
    const place = placeOf(row, call), colour = BLOCKS[place.block] || COLOURS.strong;
    if (row.kind === "platform_cmd" || row.kind === "loop_step") {
      const box = html("div", "host row");
      box.dataset.id = id;
      if (place.block) box.dataset.block = place.block;
      const bits = [row.kind === "loop_step" ? "loop " + (row.name || "") : "platform ran"];
      if (row.target) bits.push(row.target);
      if (row.status) bits.push(row.status);
      if (row.exit_code != null) bits.push("exit " + row.exit_code);
      if (row.duration_s != null) bits.push(duration(row.duration_s));
      if (when(row)) bits.push(when(row));
      box.textContent = bits.join(" · ");
      return box;
    }
    const box = html("div", "row");
    box.dataset.id = id;
    if (place.block) box.dataset.block = place.block;
    const gutter = html("div", place.how_known === "inferred" ? "gutter inf" : "gutter", box);
    gutter.style.setProperty("--c", colour);
    const body = html("div", "body", box);
    const meta = html("div", "who", body);
    const who = row.kind === "gate" ? "platform · " + (row.name || "")
      : row.kind === "tool" ? (row.engine || "agent") + " · tool"
      : row.kind === "model_turn" ? (row.model || "model")
      : (row.engine || "agent") + (row.name && row.name !== "text" ? " · " + row.name : "");
    html("span", "", meta, who);
    if (when(row)) html("time", "", meta, when(row));
    if (place.how_known === "inferred" && place.block) {
      const tag = html("span", "tag", meta, "inferred " + place.block);
      tag.title = (call && call.rule ? "inferred by rule " + call.rule : "inferred from the tool call");
    }
    if (row.kind === "agent_text") {
      const text = (row.output && row.output.text) || "";
      html("div", row.name === "text" ? "say" : "quiet", body, text);
    } else if (row.kind === "tool" || row.kind === "gate") {
      const details = html("details", "tool", body);
      const summary = html("summary", "", details);
      html("span", "tname", summary, row.name || row.kind);
      html("span", "targs", summary, row.target || "");
      const res = [row.outcome_word || row.status || "", row.exit_code != null ? "exit " + row.exit_code : "",
                   duration(row.duration_s)].filter(Boolean).join(" · ");
      html("span", row.status === "failed" || row.status === "error" ? "tres bad" : "tres", summary, res);
      if (row.input != null) html("pre", "", details, typeof row.input === "string" ? row.input : JSON.stringify(row.input, null, 2));
      const out = (row.output && row.output.text) || row.error || "";
      if (out) html("pre", "", details, out);
    } else if (row.kind === "model_turn") {
      const tok = row.tokens || {};
      const parts = [tok["in"] != null ? tokens(tok["in"]) + " in" : "", tok.out != null ? tokens(tok.out) + " out" : "",
                     row.status || ""].filter(Boolean);
      html("div", "quiet", body, parts.join(" · ") || "turn");
    }
    return box;
  }

  /* A live conversation that applies Feed.answer(since) deltas in place. */
  class Conversation {
    constructor(container) {
      this.container = container;
      this.gen = 0;
      this.order = [];
      this.rows = new Map();
      this.calls = new Map();
      this.elements = new Map();
      this.filter = null;
      this.timer = null;
    }

    apply(answer) {
      if (!answer || answer.pending || answer.error) return this;
      this.gen = answer.gen || this.gen;
      const inferred = answer.inferred || {};
      if (answer.full) {
        clear(this.container);
        this.order = []; this.rows.clear(); this.calls.clear(); this.elements.clear();
      }
      for (const id of answer.removed || []) {
        const element = this.elements.get(id);
        if (element) element.remove();
        this.elements.delete(id); this.rows.delete(id); this.calls.delete(id);
      }
      if (answer.removed && answer.removed.length) {
        const gone = new Set(answer.removed);
        this.order = this.order.filter(id => !gone.has(id));
      }
      for (const entry of answer.rows_upsert || []) {
        const id = entry.id, row = entry.row, call = inferred[id] || null;
        const element = drawRow(id, row, call);
        const old = this.elements.get(id);
        if (old) old.replaceWith(element);
        else { this.container.appendChild(element); this.order.push(id); }
        this.rows.set(id, row); this.calls.set(id, call); this.elements.set(id, element);
      }
      if (answer.order) {
        this.order = answer.order.filter(id => this.elements.has(id));
        for (const id of this.order) this.container.appendChild(this.elements.get(id));
      }
      this.redrawDividers();
      this.applyFilter();
      return this;
    }

    /* The latest place a row shows, for a ring with no recorded one. */
    lastPlace() {
      for (let i = this.order.length - 1; i >= 0; i -= 1) {
        const place = placeOf(this.rows.get(this.order[i]), this.calls.get(this.order[i]));
        if (place.block) return { block: place.block, how_known: place.how_known === "inferred" || place.how_known === "defined"
                                                                 ? place.how_known : "recorded" };
      }
      return null;
    }

    redrawDividers() {
      for (const old of [...this.container.querySelectorAll(".divider")]) old.remove();
      let last = "";
      for (const id of this.order) {
        const row = this.rows.get(id), place = placeOf(row, this.calls.get(id));
        const round = (row.where || {}).round;
        const key = (round == null ? "" : round) + "|" + (place.block || "");
        if (place.block && key !== last) {
          const divider = html("div", "divider", null, (round == null ? "" : "lap " + round + " · ") + place.block
                               + (place.how_known === "inferred" ? " · inferred" : ""));
          divider.style.color = BLOCKS[place.block];
          divider.dataset.block = place.block;
          this.container.insertBefore(divider, this.elements.get(id));
          last = key;
        }
      }
    }

    setFilter(block) { this.filter = block || null; this.applyFilter(); }

    applyFilter() {
      for (const element of this.container.children) {
        element.classList.toggle("hide", !!this.filter && element.dataset.block !== this.filter);
      }
    }

    /* Show the rows one after another from the first, as they happened. `onRow(row, place)` is told each. */
    replay(onRow, everyMs) {
      this.stop();
      const ids = this.order.slice();
      for (const element of this.container.children) element.style.visibility = "hidden";
      let i = 0;
      const step = () => {
        if (i >= ids.length) { this.stop(); return; }
        const id = ids[i++], element = this.elements.get(id);
        if (element) {
          let before = element.previousElementSibling;
          while (before && before.classList.contains("divider")) { before.style.visibility = ""; before = before.previousElementSibling; }
          element.style.visibility = "";
          element.scrollIntoView({ block: "nearest" });
        }
        if (onRow) onRow(this.rows.get(id), placeOf(this.rows.get(id), this.calls.get(id)));
      };
      this.timer = setInterval(step, everyMs || 400);
    }

    stop() {
      if (this.timer) clearInterval(this.timer);
      this.timer = null;
      for (const element of this.container.children) element.style.visibility = "";
    }
  }

  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (c) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c];
    });
  }

  function lineageBadgesHTML(lineage, resumeCount) {
    const parts = [];
    if (lineage && (lineage.parent_run_id || lineage.forked_after_attempt)) {
      const parent = esc(lineage.parent_run_id || "?");
      const attempt = lineage.forked_after_attempt ? "@" + esc(lineage.forked_after_attempt) : "";
      const wall = lineage.forked_at_wall != null && Number.isFinite(Number(lineage.forked_at_wall))
        ? ' title="forked ' + esc(new Date(Number(lineage.forked_at_wall) * 1000).toISOString().slice(5, 16).replace("T", " ")) + '"'
        : "";
      parts.push('<span class="pill lineage"' + wall + '>forked from ' + parent + attempt + '</span>');
    }
    const count = Number(resumeCount || 0);
    if (Number.isFinite(count) && count > 0) {
      parts.push('<span class="pill resumed">resumed \u00d7' + esc(Math.trunc(count)) + '</span>');
    }
    return parts.join(" ");
  }

  function lineageBadges(parent, lineage, resumeCount) {
    const created = [];
    if (lineage && (lineage.parent_run_id || lineage.forked_after_attempt)) {
      const text = "forked from " + String(lineage.parent_run_id || "?")
        + (lineage.forked_after_attempt ? "@" + String(lineage.forked_after_attempt) : "");
      const el = html("span", "pill lineage", parent, text);
      if (lineage.forked_at_wall != null && Number.isFinite(Number(lineage.forked_at_wall))) {
        el.title = "forked " + new Date(Number(lineage.forked_at_wall) * 1000).toISOString().slice(5, 16).replace("T", " ");
      }
      created.push(el);
    }
    const count = Number(resumeCount || 0);
    if (Number.isFinite(count) && count > 0) {
      created.push(html("span", "pill resumed", parent, "resumed \u00d7" + String(Math.trunc(count))));
    }
    return created;
  }

  root.MultivacRsiUI = { COLOURS, BLOCKS, SPIRAL, logo, ring, miniRing, spark, stepChart, labels, tokens, placeOf,
                      esc, lineageBadges, lineageBadgesHTML, Conversation };
})(typeof window !== "undefined" ? window : globalThis);
