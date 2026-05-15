/* infer.js — pure, dependency-free inference for model.json.
 *
 * Mirrors scripts/common.py Preprocessor.transform EXACTLY:
 *   1. categorical: use given value, else the training mode
 *   2. one-hot via the exported value→dummy map (unseen → all zero)
 *   3. numeric: use given value, else the training median
 *   4. standard-scale, dot with coef + intercept
 *   5. link: "log10" → 10**z ; "platt" → sigmoid(a*z + b)
 *
 * Validated against sklearn to ~1e-16 (see WORK_LOG / parity test).
 * Works in the browser (window.NHANESInfer) and in Node (module.exports).
 */
(function (root) {
  "use strict";

  function isMissing(v) {
    return v === null || v === undefined || v === "" ||
      (typeof v === "number" && isNaN(v));
  }

  /* raw: { RIDAGEYR: 50, sex: "Male", DMDEDUC2: "4.0", ... }
     Missing keys fall back to the exported median / mode. */
  function predict(block, raw) {
    var fo = block.feature_order;
    var numset = {};
    block.numeric_cols.forEach(function (c) { numset[c] = true; });

    var x = new Array(fo.length);
    var idx = {};
    for (var i = 0; i < fo.length; i++) {
      idx[fo[i]] = i;
      x[i] = numset[fo[i]]
        ? (isMissing(raw[fo[i]]) ? block.medians[fo[i]] : Number(raw[fo[i]]))
        : 0;                                   // dummies set below
    }

    Object.keys(block.categoricals).forEach(function (cc) {
      var info = block.categoricals[cc];
      var chosen = isMissing(raw[cc]) ? info.mode : String(raw[cc]);
      var dcol = info.dummies[chosen];          // unseen → undefined → skip
      if (dcol !== undefined && idx[dcol] !== undefined) x[idx[dcol]] = 1;
    });

    var z = block.intercept;
    var mean = block.scaler_mean, scale = block.scaler_scale,
      coef = block.coef;
    for (var k = 0; k < x.length; k++) {
      z += ((x[k] - mean[k]) / scale[k]) * coef[k];
    }

    if (block.link === "log10") {
      return { value: Math.pow(10, z), z: z };
    }
    // platt-calibrated probability
    var p = 1 / (1 + Math.exp(-(block.platt_a * z + block.platt_b)));
    return { value: p, z: z };
  }

  var api = { predict: predict, isMissing: isMissing };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.NHANESInfer = api;
})(typeof window !== "undefined" ? window : this);
