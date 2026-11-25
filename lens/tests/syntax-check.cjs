// Syntax check for every Lens script (Lens Studio types are not available in Node, so this only
// catches syntax errors; the pure modules are fully type-checked and tested by `npm test`).
const ts = require("typescript"), fs = require("fs"), path = require("path");
const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
let bad = 0;
for (const f of walk(path.join(__dirname, "..", "Scripts")).filter((f) => f.endsWith(".ts"))) {
  const r = ts.transpileModule(fs.readFileSync(f, "utf8"), { reportDiagnostics: true, fileName: f, compilerOptions: { experimentalDecorators: true, target: ts.ScriptTarget.ES2020 } });
  for (const d of r.diagnostics) { bad++; console.log(f, ts.flattenDiagnosticMessageText(d.messageText, "\n")); }
}
console.log(bad ? `${bad} syntax error(s)` : "all Lens scripts parse");
process.exit(bad ? 1 : 0);
