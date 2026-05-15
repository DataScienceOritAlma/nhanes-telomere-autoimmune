/* app.js — DOM wiring for the interactive predictor.
 * Pure inference lives in infer.js (window.NHANESInfer); this file only
 * reads the form, chains Model A → Model B, and renders. */
(function () {
  "use strict";
  var INF = window.NHANESInfer;

  function num(id) {
    var el = document.getElementById(id);
    if (!el) return null;
    var v = el.value;
    return v === "" || v === null ? null : Number(v);
  }
  function val(id) {
    var el = document.getElementById(id);
    return el && el.value !== "" ? el.value : null;
  }
  function fmt(x, d) { return Number(x).toFixed(d); }

  var spec = null;

  /* Build the shared raw feature object from the form. Features the form
     does not collect are simply omitted → infer.js fills the training
     median / mode (faithful to common.Preprocessor). */
  function readForm() {
    var ai = val("autoimmune");                 // none | broad | strict
    var strict = ai === "strict" ? 1 : 0;
    var broad = (ai === "strict" || ai === "broad") ? 1 : 0;
    return {
      RIDAGEYR: num("RIDAGEYR"),
      sex: val("sex"),
      BMXBMI: num("BMXBMI"),
      ever_smoker: num("ever_smoker"),
      ever_heavy_drinker: num("ever_heavy_drinker"),
      HSD010: num("HSD010"),
      stress_days_sum: num("stress_days_sum"),
      DMDEDUC2: val("DMDEDUC2"),
      BMXWAIST: num("BMXWAIST"),
      INDFMPIR: num("INDFMPIR"),
      _strict: strict, _broad: broad
    };
  }

  function render() {
    if (!spec) return;
    var f = readForm();

    // Model A — telomere. Disease status is a legitimate A predictor.
    var rawA = Object.assign({}, f, {
      autoimmune_strict: f._strict, autoimmune_broad: f._broad
    });
    var a = INF.predict(spec.modelA, rawA);
    var ts = a.value;
    var sd = spec.modelA.resid_sd;

    document.getElementById("teloVal").textContent = fmt(ts, 3);
    document.getElementById("teloBand").textContent =
      "± " + fmt(sd, 2) + "  (CV R² ≈ " + fmt(spec.modelA.cv_r2, 2) + ")";
    // Meter: map ~0.6–1.5 T/S to 0–100%.
    var pct = Math.max(0, Math.min(100, ((ts - 0.6) / 0.9) * 100));
    document.getElementById("teloMeter").style.width = pct + "%";
    var med = 1.0, diff = ts - med;
    document.getElementById("teloCtx").textContent =
      (Math.abs(diff) < 0.03
        ? "סביב חציון האוכלוסייה (≈1.00)."
        : (diff > 0 ? "ארוך מהחציון " : "קצר מהחציון ")
          + "ב-" + fmt(Math.abs(diff), 2) + " יח' T/S.")
      + " הטווח רחב — האות הביולוגי חלש, וזה ביושר.";

    // Model B — autoimmune risk. Chain: predicted telomere feeds B.
    var rawB = Object.assign({}, f, { TELOMEAN: ts });
    var b = INF.predict(spec.modelB, rawB);
    var p = b.value, base = spec.modelB.base_rate;
    document.getElementById("riskVal").textContent = fmt(p * 100, 1);
    var g = Math.max(2, Math.min(100, (p / 0.4) * 100));
    var gf = document.getElementById("riskGauge");
    gf.style.width = g + "%";
    gf.style.background = p < base ? "#43A047"
      : p < base * 2 ? "#F9A825" : "#E53935";
    var rel = p / base;
    document.getElementById("riskCtx").textContent =
      "שכיחות באוכלוסייה ≈ " + fmt(base * 100, 1) + "%. "
      + "הציון שלך פי " + fmt(rel, 1) + " מהבסיס "
      + (rel >= 1 ? "(גבוה יותר)." : "(נמוך יותר).")
      + " ציון אסוציאטיבי בלבד — לא אבחון.";

    // Model C — diabetes risk. Same chain: predicted telomere feeds C.
    var rawC = Object.assign({}, f, { TELOMEAN: ts });
    var c = INF.predict(spec.modelC, rawC);
    var pc = c.value, baseC = spec.modelC.base_rate;
    document.getElementById("dmVal").textContent = fmt(pc * 100, 1);
    var gc = Math.max(2, Math.min(100, (pc / 0.6) * 100));
    var dgf = document.getElementById("dmGauge");
    dgf.style.width = gc + "%";
    dgf.style.background = pc < baseC ? "#43A047"
      : pc < baseC * 2 ? "#F9A825" : "#E53935";
    var relC = pc / baseC;
    document.getElementById("dmCtx").textContent =
      "שכיחות באוכלוסייה ≈ " + fmt(baseC * 100, 1) + "%. "
      + "הציון שלך פי " + fmt(relC, 1) + " מהבסיס "
      + (relC >= 1 ? "(גבוה יותר). " : "(נמוך יותר). ")
      + "סוכרת צפויה הרבה יותר טוב מאוטואימוניות — בקרת-חיוב כנה.";
  }

  function wire() {
    document.getElementById("ageOut").textContent =
      document.getElementById("RIDAGEYR").value;
    document.getElementById("stressOut").textContent =
      document.getElementById("stress_days_sum").value;
    var ids = ["RIDAGEYR", "sex", "BMXBMI", "ever_smoker",
      "ever_heavy_drinker", "HSD010", "stress_days_sum",
      "autoimmune", "DMDEDUC2", "BMXWAIST", "INDFMPIR"];
    ids.forEach(function (id) {
      var el = document.getElementById(id);
      if (!el) return;
      el.addEventListener("input", function () {
        if (id === "RIDAGEYR")
          document.getElementById("ageOut").textContent = el.value;
        if (id === "stress_days_sum")
          document.getElementById("stressOut").textContent = el.value;
        render();
      });
    });
  }

  fetch("model.json")
    .then(function (r) {
      if (!r.ok) throw new Error("model.json HTTP " + r.status);
      return r.json();
    })
    .then(function (j) { spec = j; wire(); render(); })
    .catch(function (e) {
      var el = document.getElementById("teloVal");
      if (el) el.textContent = "⚠";
      var c = document.getElementById("teloCtx");
      if (c) c.textContent =
        "טעינת model.json נכשלה (" + e.message +
        "). הריצו דרך שרת מקומי / GitHub Pages, לא file://.";
    });
})();
