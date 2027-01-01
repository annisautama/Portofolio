// One template for every project deck in the portfolio: theme, layouts and slide types.
// A deck is a list of slide specs (see decks/*.js); build.js turns each into a .pptx and a .pdf.
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const AUTHOR = "Annisa Utama Berliana";
const ROLE = "Credit risk and applied AI";
const REPO = "github.com/annisautama/Portofolio";

const THEME = {
  name: "Portfolio",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2328", // ink
    lt1: "FFFFFF",
    dk2: "14213D", // navy: cover, dividers, callouts
    lt2: "F2F4F7", // panel
    accent1: "257DE0", // data blue, as in the figures
    accent2: "E8651F", // highlight orange
    accent3: "5F6B7A", // muted text and comparison bars
    accent4: "1E7F52", // good
    accent5: "B42318", // critical
    accent6: "9A5B00", // caution
    hlink: "257DE0",
    folHlink: "5F6B7A",
  },
};
const HEX = THEME.colors;
const SECTIONS = ["The problem", "The evidence", "The value", "The plan", "Appendix"];

const W = 13.333; // LAYOUT_WIDE, 13.333 x 7.5 in
const L = 0.6; // side margin
const CW = W - 2 * L; // content width
const TOP = 1.6; // content starts below the title
const BOTTOM = 6.7; // and ends above the footer
const GAP = 0.3;

function pngSize(file) {
  const b = fs.readFileSync(file);
  if (b.readUInt32BE(0) !== 0x89504e47) throw new Error(`${file}: only PNG images are supported`);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

// "**bold** text" -> runs; bold runs also take `strong`.
function runs(str, base = {}, strong = {}) {
  // keep a number with its unit on one line
  return String(str).replace(/(\d) (%|×|pp|M|bn|km|min)(?![a-z])/g, "$1\u00A0$2")
    .split(/(\*\*[^*]+\*\*)/)
    .filter(Boolean)
    .map((part) => {
      const b = part.startsWith("**") && part.endsWith("**");
      return { text: b ? part.slice(2, -2) : part, options: { ...base, ...(b ? { bold: true, ...strong } : {}) } };
    });
}

function paras(items, base = {}, { strong = {}, bullet = true, space = 8 } = {}) {
  const out = [];
  items.forEach((item, i) => {
    const rs = runs(item, base, strong);
    rs[0].options = { ...rs[0].options, paraSpaceAfter: space, ...(bullet ? { bullet: { indent: 15 } } : {}) };
    if (i < items.length - 1) rs[rs.length - 1].options = { ...rs[rs.length - 1].options, breakLine: true };
    out.push(...rs);
  });
  return out;
}

class Deck {
  constructor(spec) {
    this.spec = spec;
    this.pres = new pptxgen();
    this.C = this.pres.SchemeColor;
    const p = this.pres;
    p.layout = "LAYOUT_WIDE";
    p.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
    p.author = AUTHOR;
    p.company = AUTHOR;
    p.title = spec.title;
    p.subject = spec.subject || spec.title;
    this.defineLayouts();
    this.current = null;
    this.n = 0;
  }

  defineLayouts() {
    const { pres, C } = this;
    const footer = `${AUTHOR}  ·  ${this.spec.footer}  ·  Portfolio case study`;
    pres.defineSlideMaster({
      title: "Content",
      background: { color: C.background1 },
      margin: [0.5, L, 0.9, L],
      objects: [
        { text: { text: footer, options: { x: L, y: 6.98, w: 10, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
        {
          placeholder: {
            options: { name: "title", type: "title", x: L, y: 0.66, w: CW, h: 0.75, fontSize: 28, color: C.text1, align: "left",
                       valign: "top", margin: 0, fontFace: THEME.headFontFace },
            text: "",
          },
        },
      ],
      slideNumber: { x: W - L - 0.8, y: 6.98, w: 0.8, h: 0.3, fontSize: 10, color: C.accent3, align: "right", margin: 0 },
    });
    pres.defineSlideMaster({
      title: "Dark",
      background: { color: C.text2 },
      objects: [
        {
          placeholder: {
            options: { name: "title", type: "title", x: 0.9, y: 1.7, w: W - 1.8, h: 1.9, fontSize: 40, color: C.background1, align: "left",
                       valign: "bottom", margin: 0, fontFace: THEME.headFontFace },
            text: "",
          },
        },
      ],
    });
  }

  add(sec, master = "Content") {
    const { pres } = this;
    if (sec !== this.current) {
      pres.addSection({ title: sec });
      this.current = sec;
    }
    this.n += 1;
    return pres.addSlide({ masterName: master, sectionTitle: sec });
  }

  // Section tracker above the title.
  nav(slide, sec) {
    const { C } = this;
    const parts = [];
    SECTIONS.forEach((s, i) => {
      if (s === "Appendix" && !this.spec.appendix) return;
      const on = s === sec;
      parts.push({ text: `${i + 1}  ${s}`, options: { bold: on, color: on ? C.accent2 : C.accent3 } });
      parts.push({ text: "       ", options: {} });
    });
    parts.pop();
    slide.addText(parts, { x: L, y: 0.28, w: CW, h: 0.3, fontSize: 11, margin: 0, isTextBox: true, objectName: "Section tracker" });
  }

  content(s) {
    const slide = this.add(s.sec);
    this.nav(slide, s.sec);
    slide.addText(s.title, { placeholder: "title" });
    if (s.notes) slide.addNotes(s.notes);
    return slide;
  }

  // ---------- building blocks ----------

  text(slide, str, o) {
    const { C } = this;
    slide.addText(runs(str, { color: o.color || C.text1 }, o.strong || {}), {
      x: o.x, y: o.y, w: o.w, h: o.h, fontSize: o.size || 14, margin: 0, valign: o.valign || "top",
      italic: o.italic, align: o.align || "left", isTextBox: true, fit: "none", objectName: o.name,
    });
  }

  bullets(slide, items, o) {
    const { C } = this;
    slide.addText(paras(items, { color: C.text1 }, { space: o.space || 8 }), {
      x: o.x, y: o.y, w: o.w, h: o.h, fontSize: o.size || 14, margin: 0, valign: "top", isTextBox: true,
      objectName: o.name || "Points",
    });
  }

  heading(slide, str, o) {
    this.text(slide, str, { ...o, h: 0.35, size: 14, color: this.C.accent3, strong: {}, name: "Heading" });
  }

  caption(slide, str, o) {
    this.text(slide, str, { ...o, size: 11, color: this.C.accent3, name: "Caption" });
  }

  panel(slide, x, y, w, h, fill) {
    slide.addShape(this.pres.shapes.ROUNDED_RECTANGLE, {
      x, y, w, h, rectRadius: 0.08, fill: { color: fill || this.C.background2 }, line: { type: "none" }, objectName: "Panel",
    });
  }

  // A navy box: the one sentence the reader must take away.
  callout(slide, str, o) {
    const { C } = this;
    slide.addShape(this.pres.shapes.ROUNDED_RECTANGLE, {
      x: o.x, y: o.y, w: o.w, h: o.h, rectRadius: 0.08, fill: { color: C.text2 }, line: { type: "none" }, objectName: "Callout",
    });
    slide.addText(runs(str, { color: C.background1 }, { color: "F6A26B" }), {
      x: o.x + 0.25, y: o.y, w: o.w - 0.5, h: o.h, fontSize: o.size || 14, margin: 0, valign: "middle", isTextBox: true,
      objectName: "Callout text",
    });
  }

  stat(slide, st, o) {
    const { C } = this;
    this.panel(slide, o.x, o.y, o.w, o.h);
    const color = st.tone === "bad" ? C.accent5 : st.tone === "blue" ? C.accent1 : C.accent2;
    slide.addText(st.value, { x: o.x + 0.25, y: o.y + 0.2, w: o.w - 0.5, h: 0.8, fontSize: o.big || 38, bold: true, color,
                               fontFace: THEME.headFontFace, margin: 0, valign: "middle", isTextBox: true, objectName: "Stat value" });
    this.text(slide, `**${st.label}**`, { x: o.x + 0.25, y: o.y + 1.05, w: o.w - 0.5, h: 0.55, size: 15 });
    if (st.sub) this.text(slide, st.sub, { x: o.x + 0.25, y: o.y + 1.6, w: o.w - 0.5, h: o.h - 1.75, size: 12.5, color: C.accent3 });
  }

  image(slide, file, box, align = "center") {
    const { w, h } = pngSize(file);
    const s = Math.min(box.w / w, box.h / h);
    const iw = w * s;
    const ih = h * s;
    const x = align === "left" ? box.x : box.x + (box.w - iw) / 2;
    slide.addImage({ path: file, x, y: box.y + (box.h - ih) / 2 * (box.valign === "top" ? 0 : 1), w: iw, h: ih,
                     altText: box.alt || "", objectName: "Figure" });
    return { x, y: box.y, w: iw, h: ih };
  }

  // Native chart. c: {kind: bar|col|line, cats, series: [{name, values, color}], fmt, max, min, highlight, legend}
  chart(slide, c, box) {
    const { pres } = this;
    const kind = c.kind || "bar";
    const type = kind === "line" ? pres.charts.LINE : pres.charts.BAR;
    const base = {
      x: box.x, y: box.y, w: box.w, h: box.h, objectName: "Chart",
      barDir: kind === "bar" ? "bar" : "col", barGapWidthPct: 60,
      catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent3, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
      catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
      titleFontFace: "+mn-lt",
      valGridLine: { color: "E3E6EA", size: 0.75 }, catGridLine: { style: "none" },
      catAxisLineShow: true, valAxisLineShow: false, catAxisLineColor: "C9CED6",
      valAxisLabelFormatCode: c.fmt || "General", dataLabelFormatCode: c.labelFmt || c.fmt || "General",
      showValue: c.values !== false, dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
      showLegend: !!c.legend, legendPos: "t", legendFontSize: 12, legendColor: HEX.dk1,
      showTitle: !!c.title, title: c.title, titleFontSize: 13, titleColor: HEX.dk1,
      catAxisOrientation: kind === "bar" ? "maxMin" : "minMax",
      valAxisHidden: c.hideAxis !== undefined ? c.hideAxis : kind !== "line" && c.values !== false,
    };
    if (c.max !== undefined) base.valAxisMaxVal = c.max;
    if (c.min !== undefined) base.valAxisMinVal = c.min;
    if (kind === "line") {
      base.lineSize = 2;
      base.lineDataSymbol = "circle";
      base.lineDataSymbolSize = 8;
      base.showValue = !!c.lineValues;
      base.dataLabelPosition = "t";
    } else {
      base.dataLabelPosition = "outEnd";
    }
    let series = c.series;
    let colors = series.map((s) => s.color || HEX.accent1);
    // One series with highlighted categories: split into two stacked series so each keeps its own color.
    if (c.highlight && series.length === 1) {
      const s = series[0];
      const hi = new Set(c.highlight);
      series = [
        { name: s.name, labels: c.cats, values: s.values.map((v, i) => (hi.has(i) ? 0 : v)) },
        { name: s.name, labels: c.cats, values: s.values.map((v, i) => (hi.has(i) ? v : 0)) },
      ];
      colors = [s.color || HEX.accent3, c.highlightColor || HEX.accent2];
      base.barOverlapPct = 100;
      const f = c.labelFmt || c.fmt || "General";
      base.dataLabelFormatCode = `${f};-${f};;`;
      base.showLegend = false;
    } else {
      series = series.map((s) => ({ name: s.name, labels: c.cats, values: s.values }));
    }
    base.chartColors = colors;
    slide.addChart(type, series, base);
  }

  table(slide, t, box) {
    const { C } = this;
    const size = t.size || 13;
    const align = t.align || [];
    const border = (bottom) => [{ type: "none" }, { type: "none" }, bottom ? { pt: 0.75, color: "D5DAE1" } : { type: "none" }, { type: "none" }];
    const cell = (v, j, head, last) => {
      let text = v === null || v === undefined ? "" : String(v);
      let bold = head;
      let color = head ? C.accent3 : C.text1;
      let fill;
      if (text.startsWith("**") && text.endsWith("**")) { text = text.slice(2, -2); bold = true; }
      const tone = t.tones && !head && t.tones[text];
      if (tone) { color = { good: C.accent4, caution: C.accent6, bad: C.accent5, hi: C.accent2 }[tone]; bold = true; }
      if (head) fill = { color: C.background2 };
      return { text, options: { bold, color, fill, align: align[j] || "left", valign: "middle", fontSize: head ? size - 1 : size,
                                border: border(!last), margin: [3, 6, 3, 6] } };
    };
    const rows = [];
    if (t.head) rows.push(t.head.map((v, j) => cell(v, j, true, false)));
    t.rows.forEach((r, i) => {
      const hiRow = t.hiRows && t.hiRows.includes(i);
      rows.push(r.map((v, j) => {
        const c = cell(v, j, false, i === t.rows.length - 1);
        if (hiRow) { c.options.bold = true; c.options.fill = { color: "FDEBDD" }; }
        return c;
      }));
    });
    slide.addTable(rows, { x: box.x, y: box.y, w: box.w, colW: t.widths ? t.widths.map((f) => f * box.w) : undefined,
                           rowH: t.rowH || 0.36, autoPage: false, objectName: t.name || "Table" });
  }

  // ---------- slide types ----------

  cover(s) {
    const { C } = this;
    const slide = this.add("Cover", "Dark");
    slide.addText(s.title, { placeholder: "title" });
    this.text(slide, s.subtitle, { x: 0.9, y: 3.8, w: W - 1.8, h: 1.0, size: 18, color: "C9D6EA", italic: true });
    this.text(slide, `**${AUTHOR}**`, { x: 0.9, y: 5.35, w: 8, h: 0.35, size: 16, color: C.background1, strong: { color: C.background1 } });
    this.text(slide, `${ROLE}  ·  ${s.kind || "Business briefing"}  ·  ${s.date}`, { x: 0.9, y: 5.72, w: 10, h: 0.3, size: 13, color: "C9D6EA" });
    this.text(slide, s.note || `Code, data sources and tests: ${REPO}`, { x: 0.9, y: 6.6, w: W - 1.8, h: 0.3, size: 11, color: "9FB0C8" });
    if (s.notes) slide.addNotes(s.notes);
  }

  // Executive summary: three numbers, then the recommendation.
  summary(s) {
    const slide = this.content(s);
    const n = s.stats.length;
    const w = (CW - GAP * (n - 1)) / n;
    s.stats.forEach((st, i) => this.stat(slide, st, { x: L + i * (w + GAP), y: TOP + 0.1, w, h: 2.55 }));
    this.callout(slide, s.rec, { x: L, y: TOP + 3.0, w: CW, h: 1.05, size: 16 });
    if (s.foot) this.caption(slide, s.foot, { x: L, y: TOP + 4.3, w: CW, h: 0.6 });
  }

  // Figure or chart on the left, points or a table on the right.
  split(s) {
    const slide = this.content(s);
    const fw = s.figW || 7.4;
    const box = { x: L, y: TOP, w: fw, h: s.caption ? 4.55 : 5.0, alt: s.caption || s.title };
    if (s.chart) this.chart(slide, s.chart, box);
    else this.image(slide, s.image, box);
    if (s.caption) this.caption(slide, s.caption, { x: L, y: TOP + 4.65, w: fw, h: 0.45 });
    const x = L + fw + 0.45;
    const w = CW - fw - 0.45;
    let y = TOP;
    if (s.heading) { this.heading(slide, s.heading, { x, y, w }); y += 0.4; }
    if (s.table) {
      this.table(slide, s.table, { x, y, w });
      y += (s.table.rows.length + (s.table.head ? 1 : 0)) * (s.table.rowH || 0.36) + 0.3;
    }
    if (s.points) this.bullets(slide, s.points, { x, y, w, h: BOTTOM - y - (s.callout ? 1.25 : 0), size: s.size || 14 });
    if (s.callout) this.callout(slide, s.callout, { x, y: BOTTOM - 1.15, w, h: 1.15, size: 13 });
  }

  // A wide figure or chart, with up to four short takeaways under it.
  wide(s) {
    const slide = this.content(s);
    const fh = s.figH || 3.5;
    const box = { x: L, y: TOP, w: CW, h: fh, alt: s.caption || s.title };
    if (s.chart) this.chart(slide, s.chart, box);
    else this.image(slide, s.image, box);
    let y = TOP + fh + 0.08;
    if (s.caption) { this.caption(slide, s.caption, { x: L, y, w: CW, h: 0.4 }); y += 0.45; }
    if (s.takeaways) {
      const n = s.takeaways.length;
      const w = (CW - GAP * (n - 1)) / n;
      const h = BOTTOM - y;
      s.takeaways.forEach((t, i) => {
        const x = L + i * (w + GAP);
        this.panel(slide, x, y, w, h);
        this.text(slide, t.value, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.5, size: 22, color: this.C.accent2,
                                    strong: {}, name: "Takeaway value" });
        this.text(slide, t.text, { x: x + 0.2, y: y + 0.62, w: w - 0.4, h: h - 0.7, size: 12.5 });
      });
    }
  }

  // A table across the slide, with optional points or callout below.
  tableSlide(s) {
    const slide = this.content(s);
    let y = TOP;
    if (s.heading) { this.heading(slide, s.heading, { x: L, y, w: CW }); y += 0.4; }
    const tw = s.tableW || CW;
    this.table(slide, s.table, { x: L, y, w: tw });
    const th = (s.table.rows.length + (s.table.head ? 1 : 0)) * (s.table.rowH || 0.36);
    if (s.side) {
      const x = L + tw + 0.45;
      const w = CW - tw - 0.45;
      let yy = TOP;
      if (s.sideHeading) { this.heading(slide, s.sideHeading, { x, y: yy, w }); yy += 0.4; }
      if (s.sideTable) {
        this.table(slide, s.sideTable, { x, y: yy, w });
        yy += (s.sideTable.rows.length + 1) * (s.sideTable.rowH || 0.36) + 0.3;
      }
      if (s.side.length) this.bullets(slide, s.side, { x, y: yy, w, h: BOTTOM - yy, size: 14 });
    }
    y += th + 0.35;
    if (s.callout) { this.callout(slide, s.callout, { x: L, y, w: CW, h: s.calloutH || 0.9, size: 14 }); y += (s.calloutH || 0.9) + 0.25; }
    if (s.foot) this.caption(slide, s.foot, { x: L, y, w: CW, h: BOTTOM - y });
  }

  // Three or four cards: a number or label, a heading, a body, an optional footer.
  cards(s) {
    const slide = this.content(s);
    const n = s.cards.length;
    const w = (CW - GAP * (n - 1)) / n;
    const h = s.cardH || 3.9;
    s.cards.forEach((c, i) => {
      const x = L + i * (w + GAP);
      this.panel(slide, x, TOP, w, h);
      let y = TOP + 0.25;
      if (c.kicker) {
        this.text(slide, c.kicker, { x: x + 0.25, y, w: w - 0.5, h: 0.6, size: c.kickerSize || 26, color: this.C.accent2,
                                     strong: {}, name: "Card number" });
        y += 0.7;
      }
      this.text(slide, `**${c.head}**`, { x: x + 0.25, y, w: w - 0.5, h: 0.65, size: 16 });
      y += 0.62;
      this.text(slide, c.body, { x: x + 0.25, y, w: w - 0.5, h: TOP + h - y - (c.foot ? 0.75 : 0.2), size: 13.5 });
      if (c.foot) this.text(slide, c.foot, { x: x + 0.25, y: TOP + h - 0.75, w: w - 0.5, h: 0.6, size: 12.5, color: this.C.accent3,
                                             strong: { color: this.C.text1 } });
    });
    let y = TOP + h + 0.3;
    if (s.callout) { this.callout(slide, s.callout, { x: L, y, w: CW, h: 0.8, size: 14 }); y += 1.0; }
    if (s.foot) this.caption(slide, s.foot, { x: L, y, w: CW, h: BOTTOM - y });
  }

  // Steps from data to decision, as numbered circles on a line.
  flow(s) {
    const slide = this.content(s);
    const { C, pres } = this;
    const n = s.steps.length;
    const w = CW / n;
    const cy = TOP + 0.55;
    slide.addShape(pres.shapes.LINE, { x: L + w / 2, y: cy, w: CW - w, h: 0, line: { color: "C9CED6", width: 1.5 }, objectName: "Flow line" });
    s.steps.forEach((st, i) => {
      const cx = L + i * w + w / 2;
      slide.addShape(pres.shapes.OVAL, { x: cx - 0.38, y: cy - 0.38, w: 0.76, h: 0.76, fill: { color: i === s.accent ? C.accent2 : C.text2 },
                                         line: { color: C.background1, width: 2 }, objectName: "Step marker" });
      slide.addText(String(i + 1), { x: cx - 0.38, y: cy - 0.38, w: 0.76, h: 0.76, fontSize: 18, bold: true, color: C.background1,
                                     align: "center", valign: "middle", margin: 0, fontFace: THEME.headFontFace, isTextBox: true });
      this.text(slide, `**${st.head}**`, { x: cx - w / 2 + 0.12, y: cy + 0.58, w: w - 0.24, h: 0.6, size: 15, align: "center" });
      this.text(slide, st.body, { x: cx - w / 2 + 0.12, y: cy + 1.2, w: w - 0.24, h: 1.6, size: 12.5, align: "center", color: C.accent3 });
    });
    let y = TOP + 3.45;
    if (s.callout) { this.callout(slide, s.callout, { x: L, y, w: CW, h: s.calloutH || 1.0, size: 14 }); y += (s.calloutH || 1.0) + 0.25; }
    if (s.foot) this.caption(slide, s.foot, { x: L, y, w: CW, h: BOTTOM - y });
  }

  // An excerpt of a document the tool writes, next to what to notice in it.
  doc(s) {
    const slide = this.content(s);
    const { C } = this;
    const dw = s.docW || 6.6;
    this.panel(slide, L, TOP, dw, BOTTOM - TOP);
    const lines = [];
    s.lines.forEach((ln, i) => {
      const head = ln.startsWith("# ");
      const quote = ln.startsWith("> ");
      const flag = ln.startsWith("!");
      const text = head ? ln.slice(2) : quote ? ln.slice(2) : flag ? ln.slice(1) : ln;
      const base = { color: flag ? C.accent5 : head ? C.text2 : C.text1, italic: quote, fontSize: head ? 14 : 12.5 };
      const rs = runs(text, base, {});
      rs[0].options = { ...rs[0].options, paraSpaceBefore: head && i > 0 ? 8 : 0, paraSpaceAfter: 3, bold: head || rs[0].options.bold };
      if (i < s.lines.length - 1) rs[rs.length - 1].options = { ...rs[rs.length - 1].options, breakLine: true };
      lines.push(...rs);
    });
    slide.addText(lines, { x: L + 0.3, y: TOP + 0.2, w: dw - 0.6, h: BOTTOM - TOP - 0.4, margin: 0, valign: "top", isTextBox: true,
                           objectName: "Document excerpt" });
    const x = L + dw + 0.45;
    const w = CW - dw - 0.45;
    let y = TOP;
    if (s.heading) { this.heading(slide, s.heading, { x, y, w }); y += 0.4; }
    if (s.points) this.bullets(slide, s.points, { x, y, w, h: BOTTOM - y - (s.callout ? 1.3 : 0), size: 14 });
    if (s.callout) this.callout(slide, s.callout, { x, y: BOTTOM - 1.15, w, h: 1.15, size: 13 });
  }

  // What is measured, what is simulated, what is assumed.
  proven(s) {
    const tones = { Real: "good", Measured: "good", "Real, out of sample": "good", "Real, small sample": "caution", Modelled: "caution", Proxy: "caution",
                    Simulation: "caution", Scenario: "caution", Synthetic: "caution", Assumed: "caution", "Not run": "bad",
                    "Needs your data": "bad", "Needs a pilot": "bad", "Needs plant data": "bad", "Needs billing data": "bad",
                    "Needs field data": "bad", "Needs your book": "bad", "Not modelled": "bad", ...(s.tones || {}) };
    this.tableSlide({ ...s, table: { head: ["Result", "Data", "Nature"], widths: [0.42, 0.4, 0.18], rows: s.rows, tones, size: 13, rowH: s.rowH || 0.42 } });
  }

  // Phases on a timeline, each with an exit criterion.
  roadmap(s) {
    const slide = this.content(s);
    const { C, pres } = this;
    const n = s.phases.length;
    const w = CW / n;
    const y0 = TOP + 0.35;
    slide.addShape(pres.shapes.LINE, { x: L + 0.2, y: y0, w: CW - 0.4, h: 0, line: { color: "C9CED6", width: 2 }, objectName: "Timeline" });
    s.phases.forEach((p, i) => {
      const x = L + i * w;
      slide.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y0 - 0.16, w: 0.32, h: 0.32, fill: { color: C.accent2 }, line: { type: "none" },
                                         objectName: "Phase marker" });
      this.text(slide, p.when, { x: x + 0.2, y: y0 + 0.35, w: w - 0.45, h: 0.3, size: 12, color: C.accent3 });
      this.text(slide, `**${p.head}**`, { x: x + 0.2, y: y0 + 0.7, w: w - 0.45, h: 0.45, size: 18 });
      this.text(slide, p.body, { x: x + 0.2, y: y0 + 1.2, w: w - 0.45, h: 1.6, size: 13.5 });
      if (p.exit) this.text(slide, `**Exit:** ${p.exit}`, { x: x + 0.2, y: y0 + 2.9, w: w - 0.45, h: 0.95, size: 12.5,
                                                              color: C.text1, strong: { color: C.accent2 } });
    });
    if (s.foot) this.callout(slide, s.foot, { x: L, y: BOTTOM - 0.85, w: CW, h: 0.85, size: 13 });
  }

  // What a counterpart provides, what they get, and why to trust it.
  next(s) {
    const slide = this.content(s);
    const half = (CW - GAP) / 2;
    [["You provide", s.provide], ["You get", s.get]].forEach(([h, items], i) => {
      const x = L + i * (half + GAP);
      this.panel(slide, x, TOP, half, 2.75);
      this.text(slide, `**${h}**`, { x: x + 0.3, y: TOP + 0.2, w: half - 0.6, h: 0.4, size: 16 });
      this.bullets(slide, items, { x: x + 0.3, y: TOP + 0.7, w: half - 0.6, h: 1.95, size: 14, space: 6 });
    });
    this.callout(slide, s.trust, { x: L, y: TOP + 3.05, w: CW, h: 1.35, size: 13 });
    this.text(slide, `**${REPO}**  ·  ${s.path}`, { x: L, y: TOP + 4.6, w: CW, h: 0.35, size: 13, color: this.C.accent1,
                                                    strong: { color: this.C.accent1 } });
  }

  divider(s) {
    const slide = this.add(s.sec || "Appendix", "Dark");
    slide.addText(s.title, { placeholder: "title" });
    this.text(slide, s.subtitle, { x: 0.9, y: 3.8, w: W - 1.8, h: 1.0, size: 18, color: "C9D6EA", italic: true });
  }

  // Closing: what the work shows about the person who did it.
  closing(s) {
    const { C } = this;
    const slide = this.add(s.sec || "The plan", "Dark");
    this.text(slide, "What this project demonstrates", { x: 0.9, y: 0.55, w: W - 1.8, h: 0.7, size: 30, color: C.background1, name: "Closing title" });
    const cols = 3;
    const w = (W - 1.8 - GAP * (cols - 1)) / cols;
    const h = 1.75;
    s.skills.forEach((k, i) => {
      const x = 0.9 + (i % cols) * (w + GAP);
      const y = 1.55 + Math.floor(i / cols) * (h + GAP);
      slide.addShape(this.pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: "22345A" }, line: { type: "none" },
                                                             objectName: "Skill tile" });
      this.text(slide, `**${k.head}**`, { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.4, size: 16, color: "F6A26B", strong: { color: "F6A26B" } });
      this.text(slide, k.body, { x: x + 0.25, y: y + 0.65, w: w - 0.5, h: h - 0.8, size: 13, color: "E6ECF5" });
    });
    this.text(slide, `**${AUTHOR}**  ·  ${ROLE}`, { x: 0.9, y: 6.35, w: 7.5, h: 0.35, size: 15, color: C.background1, strong: { color: C.background1 } });
    this.text(slide, `${REPO}  ·  ${s.path}`, { x: 0.9, y: 6.75, w: W - 1.8, h: 0.3, size: 12, color: "9FB0C8" });
  }

  build() {
    for (const s of this.spec.slides) {
      const f = { tableSlide: "tableSlide", table: "tableSlide" }[s.type] || s.type;
      if (!this[f]) throw new Error(`unknown slide type ${s.type}`);
      this[f](s);
    }
    return this.pres;
  }
}

module.exports = { Deck, THEME, HEX, AUTHOR, REPO };
