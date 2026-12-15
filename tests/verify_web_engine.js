// Checks that the browser engine reproduces the Python model on the preset patients.
// Run after src/export_web_demo.py:  node tests/verify_web_engine.js
const fs = require("fs");
const vm = require("vm");
const ctx = { window: {} };
vm.runInNewContext(fs.readFileSync(__dirname + "/../docs/assets/data.js", "utf8"), ctx);
const Engine = require("../docs/assets/engine.js");
const engine = new Engine(ctx.window.MODEL);
let worst = 0;
for (const p of ctx.window.UI.presets) {
  const r = { ...p };
  ["BlooddpressurSystol", "BlooddpressurDiastol", "PulseRate", "RespiratoryRate", "O2Saturation"].forEach(k => { if (r[k] === null) r[k] = NaN; });
  const js = engine.predict(r);
  const phi = engine.shap(engine.encode(r)).reduce((a, b) => a + b, 0);
  worst = Math.max(worst, Math.abs(js - p.p_python));
  console.log(p.name.padEnd(32), "python", p.p_python.toFixed(4), "browser", js.toFixed(4));
}
console.log("max difference:", worst.toExponential(2));
if (worst > 1e-4) process.exit(1);
