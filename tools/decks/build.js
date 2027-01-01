// Build every project deck: node build.js [name ...]
// Writes <project>/reports/deck.pptx; convert to PDF with: soffice --headless --convert-to pdf deck.pptx
const fs = require("fs");
const path = require("path");
const { Deck, THEME } = require("./lib");
const { applyTheme } = require("./theme");

const ROOT = path.resolve(__dirname, "..", "..");

async function main() {
  const only = process.argv.slice(2);
  const files = fs.readdirSync(path.join(__dirname, "decks")).filter((f) => f.endsWith(".js")).sort();
  for (const f of files) {
    const name = f.replace(/\.js$/, "");
    if (only.length && !only.includes(name)) continue;
    const spec = require(`./decks/${f}`);
    const at = (p) => path.join(ROOT, spec.project, p);
    spec.slides.forEach((s) => { if (s.image) s.image = at(s.image); });
    const out = at("reports/deck.pptx");
    fs.mkdirSync(path.dirname(out), { recursive: true });
    await new Deck(spec).build().writeFile({ fileName: out });
    await applyTheme(out, THEME);
    console.log(`${name}: ${spec.slides.length} slides -> ${path.relative(ROOT, out)}`);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
