// pptxgenjs writes Office's colour scheme into the theme; replace it with the portfolio's,
// so scheme colours on every slide resolve to the portfolio palette and the deck can be restyled in one place.
const fs = require("fs");
const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));

const SLOTS = ["dk1", "lt1", "dk2", "lt2", "accent1", "accent2", "accent3", "accent4", "accent5", "accent6", "hlink", "folHlink"];

async function applyTheme(file, theme) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  const part = "ppt/theme/theme1.xml";
  const scheme = `<a:clrScheme name="${theme.name}">${SLOTS.map((k) => `<a:${k}><a:srgbClr val="${theme.colors[k]}"/></a:${k}>`).join("")}</a:clrScheme>`;
  const xml = (await zip.file(part).async("string"))
    .replace(/<a:clrScheme\b[\s\S]*?<\/a:clrScheme>/, () => scheme)
    .replace(/(<a:(?:theme|fontScheme)\b[^>]*?\bname=")[^"]*"/g, (_, h) => `${h}${theme.name}"`);
  zip.file(part, xml);
  for (const name of Object.keys(zip.files)) {
    if (zip.files[name].dir) { delete zip.files[name]; continue; }
    if (!name.endsWith(".xml")) continue;
    const x = await zip.file(name).async("string");
    const bad = x.match(/<a:srgbClr val="((?![0-9A-Fa-f]{6}")[^"]*)"/);
    if (bad) throw new Error(`${name}: colour "${bad[1]}" is not hex; a scheme colour went to a hex-only option`);
    let y = x.replaceAll('<c:crossesAt val="autoZero"/>', '<c:crosses val="autoZero"/>');
    // pptxgenjs repeats <a:pPr> before every run of a multi-run paragraph; only the first is valid,
    // and the later ones switch bullets off. Keep the first of each paragraph.
    if (name.startsWith("ppt/slides/slide")) {
      y = y.replace(/<a:p>([\s\S]*?)<\/a:p>/g, (para, inner) => {
        let seen = false;
        return "<a:p>" + inner.replace(/<a:pPr\b[^>]*?(?:\/>|>[\s\S]*?<\/a:pPr>)/g, (m) => (seen ? "" : ((seen = true), m))) + "</a:p>";
      });
    }
    if (y !== x) zip.file(name, y);
  }
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

module.exports = { applyTheme };
