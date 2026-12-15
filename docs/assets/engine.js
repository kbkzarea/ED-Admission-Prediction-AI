// Runs the trained XGBoost model in the browser: encoding, prediction and TreeSHAP explanations.
(function (root) {
  const NUM = ["age", "BlooddpressurSystol", "BlooddpressurDiastol", "PulseRate", "RespiratoryRate", "O2Saturation", "hour_sin", "hour_cos"];
  const FLAGS = ["bp_measured", "PulseRate_measured", "RespiratoryRate_measured", "O2Saturation_measured", "operational_patient", "weekend", "covid_period"];
  const CATS = ["gender", "arrival_type", "TriageGrade", "CriticalStatus", "StuporStatus", "MentalDistress", "MaterialDistress", "pain_cat", "avpu_cat", "cc_letter"];

  function Engine(model) {
    this.m = model;
    this.n = model.names.length;
    this.idx = {};
    model.names.forEach((nm, i) => (this.idx[nm] = i));
    this.ccOther = this.idx["cc3__cc3_infrequent_sklearn"];
    this.base = Math.log(model.base_score / (1 - model.base_score));
    // which original feature each encoded column belongs to
    this.owner = model.names.map((nm) => {
      const s = nm.split("__")[1];
      for (const f of [...NUM, ...FLAGS]) if (s === f) return f;
      if (nm.startsWith("cc3__")) return "cc3";
      for (const f of CATS) if (s.startsWith(f + "_")) return f;
      return s;
    });
  }

  Engine.prototype.encode = function (r) {
    const x = new Float64Array(this.n);
    const f32 = (v) => Math.fround(v);
    NUM.forEach((f) => {
      const v = r[f];
      x[this.idx["num__" + f]] = v === null || v === undefined || Number.isNaN(v) ? NaN : f32(v);
    });
    FLAGS.forEach((f) => (x[this.idx["flags__" + f]] = f32(+r[f] || 0)));
    CATS.forEach((f) => {
      const k = this.idx["cat__" + f + "_" + String(r[f])];
      if (k !== undefined) x[k] = 1;
    });
    const c = this.idx["cc3__cc3_" + String(r.cc3)];
    x[c !== undefined ? c : this.ccOther] = 1;
    return x;
  };

  Engine.prototype.margin = function (x) {
    let s = this.base;
    for (const t of this.m.trees) {
      const [L, R, F, C, D] = t;
      let i = 0;
      while (L[i] !== -1) {
        const v = x[F[i]];
        i = Number.isNaN(v) ? (D[i] ? L[i] : R[i]) : v < C[i] ? L[i] : R[i];
      }
      s += C[i];
    }
    return s;
  };

  Engine.prototype.predict = function (r) {
    return 1 / (1 + Math.exp(-this.margin(this.encode(r))));
  };

  // Path-dependent TreeSHAP (Lundberg et al.), returns one value per encoded column (log-odds).
  Engine.prototype.shap = function (x) {
    const phi = new Float64Array(this.n);
    for (const t of this.m.trees) treeShap(t, x, phi);
    return phi;
  };

  function treeShap(t, x, phi) {
    const [L, R, F, C, D, H] = t;
    const maxd = 64;
    const mk = () => ({ d: new Int32Array(maxd), z: new Float64Array(maxd), o: new Float64Array(maxd), w: new Float64Array(maxd) });
    function copy(p, n) {
      const q = mk();
      for (let i = 0; i < n; i++) { q.d[i] = p.d[i]; q.z[i] = p.z[i]; q.o[i] = p.o[i]; q.w[i] = p.w[i]; }
      return q;
    }
    function extend(m, u, pz, po, pi) {
      m.d[u] = pi; m.z[u] = pz; m.o[u] = po; m.w[u] = u === 0 ? 1 : 0;
      for (let i = u - 1; i >= 0; i--) {
        m.w[i + 1] += (po * m.w[i] * (i + 1)) / (u + 1);
        m.w[i] = (pz * m.w[i] * (u - i)) / (u + 1);
      }
    }
    function unwind(m, u, pi) {
      const o = m.o[pi], z = m.z[pi];
      let next = m.w[u];
      for (let i = u - 1; i >= 0; i--) {
        if (o !== 0) {
          const tmp = m.w[i];
          m.w[i] = (next * (u + 1)) / ((i + 1) * o);
          next = tmp - (m.w[i] * z * (u - i)) / (u + 1);
        } else {
          m.w[i] = (m.w[i] * (u + 1)) / (z * (u - i));
        }
      }
      for (let i = pi; i < u; i++) { m.d[i] = m.d[i + 1]; m.z[i] = m.z[i + 1]; m.o[i] = m.o[i + 1]; }
    }
    function unwoundSum(m, u, pi) {
      const o = m.o[pi], z = m.z[pi];
      let next = m.w[u], total = 0;
      for (let i = u - 1; i >= 0; i--) {
        if (o !== 0) {
          const tmp = (next * (u + 1)) / ((i + 1) * o);
          total += tmp;
          next = m.w[i] - (tmp * z * (u - i)) / (u + 1);
        } else {
          total += m.w[i] / z / ((u - i) / (u + 1));
        }
      }
      return total;
    }
    function recurse(node, u, parent, pz, po, pf) {
      const m = copy(parent, u);
      extend(m, u, pz, po, pf);
      if (L[node] === -1) {
        for (let i = 1; i <= u; i++) {
          const w = unwoundSum(m, u, i);
          phi[m.d[i]] += w * (m.o[i] - m.z[i]) * C[node];
        }
        return;
      }
      const f = F[node], v = x[f];
      const goLeft = Number.isNaN(v) ? !!D[node] : v < C[node];
      const hot = goLeft ? L[node] : R[node], cold = goLeft ? R[node] : L[node];
      const hz = H[hot] / H[node], cz = H[cold] / H[node];
      let iz = 1, io = 1, k = 1;
      for (; k <= u; k++) if (m.d[k] === f) break;
      if (k <= u) { iz = m.z[k]; io = m.o[k]; unwind(m, u, k); u -= 1; }
      recurse(hot, u + 1, m, hz * iz, io, f);
      recurse(cold, u + 1, m, cz * iz, 0, f);
    }
    recurse(0, 0, mk(), 1, 1, -1);
  }

  // Sum SHAP values into readable groups.
  Engine.prototype.explain = function (r, groups) {
    const phi = this.shap(this.encode(r));
    const out = {};
    for (let i = 0; i < this.n; i++) {
      const g = groups[this.owner[i]] || this.owner[i];
      out[g] = (out[g] || 0) + phi[i];
    }
    return out;
  };

  Engine.NUM = NUM; Engine.FLAGS = FLAGS; Engine.CATS = CATS;
  if (typeof module !== "undefined") module.exports = Engine;
  else root.EDEngine = Engine;
})(this);
