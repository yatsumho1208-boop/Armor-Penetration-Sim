/**
 * APS Terminal Ballistics Lab — 2D Web MLS-MPM Hydrocode Engine (V9.0 Web Edition)
 * ===============================================================================
 * Hybrid of V7 2D shell/armor cross-section profiles and V9.0 3D hydrocode physics:
 *   - 2D MLS-MPM Structure-of-Arrays (TypedArrays) for 30-60 FPS browser execution
 *   - 3-Field Bardenhagen Contact: Field 0 (Armor), Field 1 (Penetrator), Field 2 (ERA Flyer)
 *   - Exact exponential Jacobian J*exp(dt*tr D) & Mie-Gruneisen Shock Hugoniot EOS
 *   - Johnson-Cook plasticity & fracture, Max Principal Tensile Spallation
 *   - JH-2 ceramic dwell, Mooney-Rivlin NERA, asymmetric Kevlar, DU shear banding
 *   - JWL detonation for ERA flyers, APHE base-fuze cavity, HESH squash & HEAT copper jet
 *   - True Multi-Hit Follow-Up (preserves full armor velocity, stress, damage & spent ERA)
 */

const MAT = {
  RHA: 0,
  WHA: 1,
  AL: 2,
  HE: 3,
  SOFT_STEEL: 4,
  COPPER: 5,
  FUZE: 6,
  DU: 7,
  CERAMIC: 8,
  PROJ_STEEL: 9,
  RUBBER: 10,
  KEVLAR: 11,
  HHS: 12,
};

// Calibrated from V9.0 material_models_3d.py
// { name, rgb, rho, A, B, n, G, C0, S, spall, epsF, Tm, Cp }
const MAT_LIB = {
  [MAT.RHA]:        { name: "RHA Steel (300 HB)",        rgb: [110, 128, 148], rho: 7850,  A: 820e6,  B: 520e6, n: 0.30, G: 79e9,  C0: 4570, S: 1.49, spall: 1.85e9, epsF: 0.55, Tm: 1780, Cp: 452 },
  [MAT.WHA]:        { name: "Tungsten (WHA)",            rgb: [72,  82,  96],  rho: 17600, A: 1750e6, B: 650e6, n: 0.12, G: 160e9, C0: 4030, S: 1.24, spall: 2.80e9, epsF: 0.42, Tm: 3695, Cp: 134 },
  [MAT.AL]:         { name: "Aluminum 7075",             rgb: [195, 206, 218], rho: 2700,  A: 520e6,  B: 477e6, n: 0.52, G: 27e9,  C0: 5330, S: 1.34, spall: 0.95e9, epsF: 0.45, Tm: 893,  Cp: 910 },
  [MAT.HE]:         { name: "High Explosive (Comp B)",   rgb: [242, 168, 38],  rho: 1700,  A: 4e6,    B: 0,     n: 1.00, G: 0.4e9, C0: 2700, S: 1.80, spall: 0.15e9, epsF: 0.25, Tm: 520,  Cp: 1200 },
  [MAT.SOFT_STEEL]: { name: "Structural Steel (A36)",    rgb: [132, 144, 156], rho: 7850,  A: 250e6,  B: 350e6, n: 0.36, G: 78e9,  C0: 4570, S: 1.49, spall: 0.90e9, epsF: 0.72, Tm: 1750, Cp: 450 },
  [MAT.COPPER]:     { name: "Copper Liner",              rgb: [226, 134, 62],  rho: 8960,  A: 90e6,   B: 292e6, n: 0.31, G: 48e9,  C0: 3940, S: 1.49, spall: 1.10e9, epsF: 1.20, Tm: 1356, Cp: 385 },
  [MAT.FUZE]:       { name: "Fuze Brass",                rgb: [220, 200, 90],  rho: 2200,  A: 15e6,   B: 0,     n: 1.00, G: 1.0e9, C0: 3000, S: 1.50, spall: 0.20e9, epsF: 0.30, Tm: 600,  Cp: 1000 },
  [MAT.DU]:         { name: "Depleted Uranium (DU)",     rgb: [88,  118, 82],  rho: 18600, A: 1050e6, B: 850e6, n: 0.25, G: 84e9,  C0: 2490, S: 1.51, spall: 2.60e9, epsF: 0.38, Tm: 1405, Cp: 130 },
  [MAT.CERAMIC]:    { name: "SiC Ceramic (JH-2)",        rgb: [64,  210, 224], rho: 3200,  A: 2600e6, B: 700e6, n: 0.10, G: 150e9, C0: 8200, S: 1.05, spall: 0.45e9, epsF: 0.12, Tm: 2300, Cp: 750 },
  [MAT.PROJ_STEEL]: { name: "Hardened Shell Steel",      rgb: [74,  106, 148], rho: 7850,  A: 1550e6, B: 550e6, n: 0.20, G: 81e9,  C0: 4600, S: 1.48, spall: 2.30e9, epsF: 0.50, Tm: 1750, Cp: 450 },
  [MAT.RUBBER]:     { name: "NERA Elastomer",            rgb: [64,  70,  78],  rho: 1100,  A: 20e6,   B: 35e6,  n: 0.40, G: 0.15e9,C0: 1500, S: 2.00, spall: 0.25e9, epsF: 2.20, Tm: 550,  Cp: 1800 },
  [MAT.KEVLAR]:     { name: "Kevlar Aramid Spall Liner", rgb: [198, 178, 92],  rho: 1440,  A: 320e6,  B: 420e6, n: 0.45, G: 12e9,  C0: 2650, S: 1.45, spall: 1.25e9, epsF: 0.95, Tm: 773,  Cp: 1420 },
  [MAT.HHS]:        { name: "High-Hardness (500 HB)",    rgb: [84,  112, 142], rho: 7850,  A: 1450e6, B: 620e6, n: 0.20, G: 81e9,  C0: 4580, S: 1.49, spall: 1.65e9, epsF: 0.34, Tm: 1780, Cp: 452 },
};

const SHELL_PRESETS = {
  dm53:       { name: "120mm DM53 APFSDS (WHA)", type: "APFSDS", calMm: 24,  lenMm: 460, vel: 1750, mat: MAT.WHA,        drag: 0.000048 },
  m829a3:     { name: "120mm M829A3 APFSDS (DU)",type: "APFSDS", calMm: 25,  lenMm: 480, vel: 1680, mat: MAT.DU,         drag: 0.000048 },
  pzgr39:     { name: "88mm PzGr 39/43 APHECBC", type: "APHE",   calMm: 88,  lenMm: 250, vel: 1000, mat: MAT.PROJ_STEEL, drag: 0.00018, fuzeDelayUs: 130 },
  hesh105:    { name: "105mm L35 HESH",          type: "HESH",   calMm: 105, lenMm: 240, vel: 730,  mat: MAT.HE,         drag: 0.00024, fuzeDelayUs: 95  },
  hesh183:    { name: "183mm FV4005 HESH",       type: "HESH",   calMm: 165, lenMm: 290, vel: 715,  mat: MAT.HE,         drag: 0.00026, fuzeDelayUs: 115 },
  pg7vl:      { name: "PG-7VL RPG-7 HEAT",       type: "HEAT",   calMm: 93,  lenMm: 230, vel: 300,  mat: MAT.COPPER,     drag: 0.00030, fuzeDelayUs: 12  },
};

const QUICK_MATCHUPS = {
  super_pershing: {
    name: "Super Pershing vs 88mm PzGr 39/43",
    shell: "pzgr39",
    rangeM: 300,
    slope: 46,
    layers: [
      { mat: MAT.SOFT_STEEL, thickMm: 38, gapMm: 45 },
      { mat: MAT.SOFT_STEEL, thickMm: 38, gapMm: 50 },
      { mat: MAT.RHA,        thickMm: 102, gapMm: 0 },
    ],
  },
  dm53_ceramic: {
    name: "120mm DM53 vs SiC Ceramic + RHA",
    shell: "dm53",
    rangeM: 500,
    slope: 55,
    layers: [
      { mat: MAT.HHS,     thickMm: 35, gapMm: 0 },
      { mat: MAT.CERAMIC, thickMm: 75, gapMm: 0 },
      { mat: MAT.RHA,     thickMm: 95, gapMm: 0 },
      { mat: MAT.KEVLAR,  thickMm: 25, gapMm: 0 },
    ],
  },
  era_vs_heat: {
    name: "PG-7VL RPG-7 HEAT vs Kontakt-5 ERA",
    shell: "pg7vl",
    rangeM: 150,
    slope: 58,
    layers: [
      { mat: MAT.HHS, thickMm: 16, gapMm: 0,  isEra: true },
      { mat: MAT.HE,  thickMm: 18, gapMm: 0,  isEra: true },
      { mat: MAT.RHA, thickMm: 14, gapMm: 55, isEra: true },
      { mat: MAT.RHA, thickMm: 110, gapMm: 0 },
    ],
  },
  hesh_183: {
    name: "183mm FV4005 HESH vs 120mm RHA",
    shell: "hesh183",
    rangeM: 400,
    slope: 45,
    layers: [
      { mat: MAT.RHA, thickMm: 120, gapMm: 0 },
    ],
  },
  m829_du_kevlar: {
    name: "120mm M829A3 DU vs Heavy RHA + Kevlar",
    shell: "m829a3",
    rangeM: 1000,
    slope: 60,
    layers: [
      { mat: MAT.RHA,    thickMm: 150, gapMm: 0 },
      { mat: MAT.KEVLAR, thickMm: 35,  gapMm: 0 },
    ],
  },
};

class MPM2DSolver {
  constructor(lx = 1.60, ly = 0.90, dx = 0.009) {
    this.lx = lx;
    this.ly = ly;
    this.dx = dx;
    this.invDx = 1.0 / dx;
    this.nx = Math.ceil(lx / dx) + 4;
    this.ny = Math.ceil(ly / dx) + 4;
    this.nCells = this.nx * this.ny;

    // 3-Field Eulerian Grids: 0=Armor(t), 1=Penetrator(c), 2=ERA(e)
    this.gm  = new Float32Array(this.nCells);
    this.gvx = new Float32Array(this.nCells);
    this.gvy = new Float32Array(this.nCells);

    this.gmT  = new Float32Array(this.nCells);
    this.gvxT = new Float32Array(this.nCells);
    this.gvyT = new Float32Array(this.nCells);

    this.gmC  = new Float32Array(this.nCells);
    this.gvxC = new Float32Array(this.nCells);
    this.gvyC = new Float32Array(this.nCells);

    this.gmE  = new Float32Array(this.nCells);
    this.gvxE = new Float32Array(this.nCells);
    this.gvyE = new Float32Array(this.nCells);

    this.gDet = new Uint8Array(this.nCells);
    this.gActive = new Uint8Array(this.nCells);

    // Particle capacity (up to 32k particles)
    this.cap = 32768;
    this.n = 0;
    this._allocParticles(this.cap);

    this.time = 0.0;
    this.stepCount = 0;
    this.initialProjCount = 0;
    this.armorRearX = lx * 0.72;

    // Live telemetry
    this.stats = { vPen: 0, vMax: 0, pMaxGPa: 0, tMaxK: 298, dMax: 0, projPastRearPct: 0 };
  }

  _allocParticles(cap) {
    this.px = new Float32Array(cap);
    this.py = new Float32Array(cap);
    this.vx = new Float32Array(cap);
    this.vy = new Float32Array(cap);
    this.c00 = new Float32Array(cap);
    this.c01 = new Float32Array(cap);
    this.c10 = new Float32Array(cap);
    this.c11 = new Float32Array(cap);
    this.s00 = new Float32Array(cap);
    this.s01 = new Float32Array(cap);
    this.s11 = new Float32Array(cap);
    this.pres = new Float32Array(cap);
    this.J = new Float32Array(cap);
    this.vol0 = new Float32Array(cap);
    this.mass = new Float32Array(cap);
    this.dmg = new Float32Array(cap);
    this.epPl = new Float32Array(cap);
    this.temp = new Float32Array(cap);
    this.mat = new Uint8Array(cap);
    this.field = new Uint8Array(cap);     // 0=Armor, 1=Penetrator, 2=ERA
    this.isProj = new Uint8Array(cap);
    this.fuzeDelay = new Float32Array(cap);
    this.detTimer = new Float32Array(cap);
    this.trig = new Uint8Array(cap);
    this.detonated = new Uint8Array(cap);
    this.flaw = new Float32Array(cap);
    this.detached = new Uint8Array(cap);  // Pass-0 2D spatial-isolation spall flag
  }

  clear() {
    this.n = 0;
    this.time = 0.0;
    this.stepCount = 0;
    this.initialProjCount = 0;
    this.stats = { vPen: 0, vMax: 0, pMaxGPa: 0, tMaxK: 298, dMax: 0, projPastRearPct: 0 };
  }

  addParticle(x, y, vx, vy, matId, spacing, fieldId, isProj, fuzeDelay = 0.0) {
    if (this.n >= this.cap) return;
    if (x < 2 * this.dx || x > this.lx - 2 * this.dx || y < 2 * this.dx || y > this.ly - 2 * this.dx) return;
    const i = this.n++;
    const mp = MAT_LIB[matId] || MAT_LIB[MAT.RHA];
    const vol = spacing * spacing;
    this.px[i] = x;
    this.py[i] = y;
    this.vx[i] = vx;
    this.vy[i] = vy;
    this.c00[i] = 0; this.c01[i] = 0; this.c10[i] = 0; this.c11[i] = 0;
    this.s00[i] = 0; this.s01[i] = 0; this.s11[i] = 0;
    this.pres[i] = 0;
    this.J[i] = 1.0;
    this.vol0[i] = vol;
    this.mass[i] = mp.rho * vol;
    this.dmg[i] = 0.0;
    this.epPl[i] = 0.0;
    this.temp[i] = 298.0;
    this.mat[i] = matId;
    this.field[i] = fieldId;
    this.isProj[i] = isProj ? 1 : 0;
    this.fuzeDelay[i] = fuzeDelay;
    this.detTimer[i] = fuzeDelay;
    this.trig[i] = 0;
    this.detonated[i] = 0;
    // Spatially coherent deterministic Weibull flaw heterogeneity (coherent chunks!)
    const h = Math.sin(x * 95.0 + y * 137.0) * Math.cos(x * 61.0 - y * 83.0);
    this.flaw[i] = 0.80 + 0.40 * (0.5 + 0.5 * h);
    this.detached[i] = 0;
  }

  spawnArmorStack(layers, slopeDeg, spacing = 0.0062) {
    const cx = this.lx * 0.62;
    const cy = this.ly * 0.50;
    const plateH = 0.56;
    const rad = (slopeDeg * Math.PI) / 180.0;
    const nx = Math.cos(rad);
    const ny = Math.sin(rad);
    const tx = -Math.sin(rad);
    const ty = Math.cos(rad);

    let totalThick = 0;
    for (const l of layers) totalThick += (l.thickMm + (l.gapMm || 0)) * 0.001;
    let curN = -totalThick * 0.5;
    let maxX = cx;

    for (const lyr of layers) {
      const th = Math.max(0.008, lyr.thickMm * 0.001);
      const isEra = Boolean(lyr.isEra || lyr.mat === MAT.HE);
      const fId = isEra ? 2 : 0;
      const nT = Math.max(2, Math.round(th / spacing));
      const nH = Math.max(8, Math.round(plateH / spacing));

      for (let it = 0; it < nT; it++) {
        const dn = curN + (it + 0.5) * (th / nT);
        for (let ih = 0; ih < nH; ih++) {
          const dt = -plateH * 0.5 + (ih + 0.5) * (plateH / nH);
          const x = cx + dn * nx + dt * tx;
          const y = cy + dn * ny + dt * ty;
          if (x > maxX) maxX = x;
          this.addParticle(x, y, 0, 0, lyr.mat, spacing, fId, false, 0.0);
        }
      }
      curN += th + (lyr.gapMm || 0) * 0.001;
    }
    this.armorRearX = maxX + 0.025;
  }

  spawnProjectile(shellKey, velocityOverride = null, rangeM = 0, spacing = 0.0062) {
    const sp = SHELL_PRESETS[shellKey] || SHELL_PRESETS.dm53;
    const v0 = velocityOverride != null ? velocityOverride : sp.vel;
    const vImp = v0 * Math.exp(-(sp.drag || 0.0001) * rangeM);
    const cal = sp.calMm * 0.001;
    const halfR = cal * 0.5;
    const len = sp.lenMm * 0.001;
    const noseX = this.lx * 0.44;
    const baseX = Math.max(0.06, noseX - len);
    const cy = this.ly * 0.50;
    const delayS = (sp.fuzeDelayUs || 0) * 1e-6;

    const pSp = Math.min(spacing, Math.max(0.0042, halfR * 0.42));
    const nX = Math.max(6, Math.round(len / pSp));
    const nY = Math.max(3, Math.round(cal / pSp));
    let spawned = 0;

    for (let ix = 0; ix < nX; ix++) {
      const u = (ix + 0.5) / nX; // 0 = base, 1 = nose tip
      const x = baseX + u * len;
      for (let iy = 0; iy < nY; iy++) {
        const v = ((iy + 0.5) / nY) * 2.0 - 1.0; // -1..1
        const rAbs = Math.abs(v) * halfR;
        let maxR = halfR;
        let matId = sp.mat;

        if (sp.type === "APFSDS") {
          // Pointed conical nose + tail fins
          if (u > 0.80) maxR = halfR * Math.max(0.12, (1.0 - u) / 0.20);
          else if (u < 0.14) maxR = halfR * 1.55;
        } else if (sp.type === "APHE") {
          // Ogive nose + soft steel cap + internal HE cavity + base fuze
          if (u > 0.65) {
            const t = (u - 0.65) / 0.35;
            maxR = halfR * Math.sqrt(Math.max(0.02, 1.0 - t * t));
            if (u > 0.84) matId = MAT.SOFT_STEEL;
          } else if (u > 0.14 && u < 0.56 && rAbs < halfR * 0.54) {
            matId = MAT.HE;
          } else if (u <= 0.14 && rAbs < halfR * 0.42) {
            matId = MAT.FUZE;
          }
        } else if (sp.type === "HESH") {
          // Thin steel casing + huge plastic HE squash nose
          if (u > 0.72) {
            const t = (u - 0.72) / 0.28;
            maxR = halfR * Math.sqrt(Math.max(0.05, 1.0 - 0.75 * t * t));
          }
          if (u > 0.12 && rAbs < maxR * 0.84) matId = MAT.HE;
          else if (u <= 0.12 && rAbs < halfR * 0.45) matId = MAT.FUZE;
          else matId = MAT.SOFT_STEEL;
        } else if (sp.type === "HEAT") {
          // Bulbous RPG warhead with hollow conical copper liner facing forward
          if (u > 0.72) {
            const t = (u - 0.72) / 0.28;
            maxR = halfR * Math.max(0.16, 1.0 - 0.84 * t);
            if (rAbs < maxR * 0.82) continue; // hollow standoff nose cone
            matId = MAT.AL;
          } else if (u > 0.26 && u <= 0.72) {
            const coneR = halfR * ((u - 0.26) / 0.46);
            if (rAbs < coneR - pSp * 1.35) continue; // hollow cavity inside cone
            else if (Math.abs(rAbs - coneR) <= pSp * 1.45) matId = MAT.COPPER;
            else matId = MAT.HE;
          } else {
            matId = u < 0.12 ? MAT.FUZE : MAT.HE;
          }
        }

        if (rAbs <= maxR) {
          this.addParticle(x, cy + v * halfR, vImp, 0.0, matId, pSp, 1, true, delayS);
          spawned++;
        }
      }
    }
    this.initialProjCount = spawned;
  }

  /** V9.0 True Multi-Hit Follow-Up: keep surviving armor with full vel/stress/damage/ERA, spawn fresh shell! */
  prepareFollowUp(shellKey, velocityOverride = null, rangeM = 0, spacing = 0.0062) {
    let w = 0;
    const m = 2.5 * this.dx;
    for (let i = 0; i < this.n; i++) {
      if (this.isProj[i] === 0 && this.mass[i] > 0 &&
          this.px[i] > m && this.px[i] < this.lx - m &&
          this.py[i] > m && this.py[i] < this.ly - m) {
        if (w !== i) {
          this.px[w] = this.px[i]; this.py[w] = this.py[i];
          this.vx[w] = this.vx[i]; this.vy[w] = this.vy[i];
          this.c00[w] = this.c00[i]; this.c01[w] = this.c01[i];
          this.c10[w] = this.c10[i]; this.c11[w] = this.c11[i];
          this.s00[w] = this.s00[i]; this.s01[w] = this.s01[i]; this.s11[w] = this.s11[i];
          this.pres[w] = this.pres[i]; this.J[w] = this.J[i];
          this.vol0[w] = this.vol0[i]; this.mass[w] = this.mass[i];
          this.dmg[w] = this.dmg[i]; this.epPl[w] = this.epPl[i];
          this.temp[w] = this.temp[i]; this.mat[w] = this.mat[i];
          this.field[w] = this.field[i]; this.isProj[w] = 0;
          this.fuzeDelay[w] = this.fuzeDelay[i]; this.detTimer[w] = this.detTimer[i];
          this.trig[w] = this.trig[i]; this.detonated[w] = this.detonated[i];
          this.flaw[w] = this.flaw[i];
        }
        w++;
      }
    }
    this.n = w;
    this.spawnProjectile(shellKey, velocityOverride, rangeM, spacing);
  }

  _resolvePair2D(mA, mB, vxA, vyA, vxB, vyB, gx, gy, mu) {
    const gMag = Math.hypot(gx, gy);
    if (gMag < 1e-10) return [vxA, vyA, vxB, vyB];
    const nx = gx / gMag;
    const ny = gy / gMag;
    const dvx = vxB - vxA;
    const dvy = vyB - vyA;
    const vn = dvx * nx + dvy * ny;
    if (vn >= 0.0) return [vxA, vyA, vxB, vyB]; // separating

    const invSum = 1.0 / (mA + mB);
    const impN = -vn * (mA * mB) * invSum;
    let nvxA = vxA - (impN / mA) * nx;
    let nvyA = vyA - (impN / mA) * ny;
    let nvxB = vxB + (impN / mB) * nx;
    let nvyB = vyB + (impN / mB) * ny;

    // Tangential Coulomb friction + high-velocity hydrodynamic bite
    const tx = dvx - vn * nx;
    const ty = dvy - vn * ny;
    const tMag = Math.hypot(tx, ty);
    if (tMag > 1e-6) {
      const impStick = tMag * (mA * mB) * invSum;
      const impF = Math.min(mu * impN, impStick);
      const ux = tx / tMag;
      const uy = ty / tMag;
      nvxA += (impF / mA) * ux;
      nvyA += (impF / mA) * uy;
      nvxB -= (impF / mB) * ux;
      nvyB -= (impF / mB) * uy;
    }
    return [nvxA, nvyA, nvxB, nvyB];
  }

  substep(dt) {
    const n = this.n;
    const nx = this.nx, ny = this.ny;
    const dx = this.dx, invDx = this.invDx;
    const invDxSq4 = 4.0 * invDx * invDx;

    // 1. Clear active grid cells
    const gm = this.gm, gvx = this.gvx, gvy = this.gvy;
    const gmT = this.gmT, gvxT = this.gvxT, gvyT = this.gvyT;
    const gmC = this.gmC, gvxC = this.gvxC, gvyC = this.gvyC;
    const gmE = this.gmE, gvxE = this.gvxE, gvyE = this.gvyE;
    const gDet = this.gDet, gAct = this.gActive;

    for (let c = 0; c < this.nCells; c++) {
      if (gAct[c]) {
        gAct[c] = 0;
        gm[c] = 0; gvx[c] = 0; gvy[c] = 0;
        gmT[c] = 0; gvxT[c] = 0; gvyT[c] = 0;
        gmC[c] = 0; gvxC[c] = 0; gvyC[c] = 0;
        gmE[c] = 0; gvxE[c] = 0; gvyE[c] = 0;
        gDet[c] = 0;
      }
    }

    // 2. P2G (Quadratic B-spline MLS-MPM)
    const wx = new Float32Array(3), wy = new Float32Array(3);
    const dpx = new Float32Array(3), dpy = new Float32Array(3);

    for (let p = 0; p < n; p++) {
      const mP = this.mass[p];
      if (mP <= 0) continue;
      const x = this.px[p], y = this.py[p];
      const fx = x * invDx, fy = y * invDx;
      const bx = Math.floor(fx - 0.5);
      const by = Math.floor(fy - 0.5);
      if (bx < 1 || bx >= nx - 3 || by < 1 || by >= ny - 3) {
        this.mass[p] = 0; // open void boundary
        continue;
      }

      const fx0 = fx - bx, fy0 = fy - by;
      wx[0] = 0.5 * (1.5 - fx0) * (1.5 - fx0);
      wx[1] = 0.75 - (fx0 - 1.0) * (fx0 - 1.0);
      wx[2] = 0.5 * (fx0 - 0.5) * (fx0 - 0.5);
      wy[0] = 0.5 * (1.5 - fy0) * (1.5 - fy0);
      wy[1] = 0.75 - (fy0 - 1.0) * (fy0 - 1.0);
      wy[2] = 0.5 * (fy0 - 0.5) * (fy0 - 0.5);

      dpx[0] = -fx0 * dx; dpx[1] = (1.0 - fx0) * dx; dpx[2] = (2.0 - fx0) * dx;
      dpy[0] = -fy0 * dx; dpy[1] = (1.0 - fy0) * dx; dpy[2] = (2.0 - fy0) * dx;

      const volP = this.vol0[p] * this.J[p];
      const coef = -dt * invDxSq4 * volP;
      const pVal = this.pres[p];
      const sig00 = -pVal + this.s00[p];
      const sig01 = this.s01[p];
      const sig11 = -pVal + this.s11[p];

      const a00 = mP * this.c00[p] + coef * sig00;
      const a01 = mP * this.c01[p] + coef * sig01;
      const a10 = mP * this.c10[p] + coef * sig01;
      const a11 = mP * this.c11[p] + coef * sig11;
      const vxP = this.vx[p], vyP = this.vy[p];
      const fld = this.field[p];
      const isDet = this.detonated[p];

      for (let i = 0; i < 3; i++) {
        const gx = bx + i;
        const wi = wx[i];
        const dxI = dpx[i];
        for (let j = 0; j < 3; j++) {
          const gy = by + j;
          const w = wi * wy[j];
          const c = gy * nx + gx;
          const dyJ = dpy[j];
          const incM = w * mP;
          const momX = w * (mP * vxP + a00 * dxI + a01 * dyJ);
          const momY = w * (mP * vyP + a10 * dxI + a11 * dyJ);

          gAct[c] = 1;
          gm[c] += incM;
          gvx[c] += momX;
          gvy[c] += momY;

          if (fld === 0) {
            gmT[c] += incM; gvxT[c] += momX; gvyT[c] += momY;
          } else if (fld === 1) {
            gmC[c] += incM; gvxC[c] += momX; gvyC[c] += momY;
          } else {
            gmE[c] += incM; gvxE[c] += momX; gvyE[c] += momY;
            if (isDet) gDet[c] = 1;
          }
        }
      }
    }

    // 3. Grid Operation + 3-Field Bardenhagen Contact
    for (let gy = 1; gy < ny - 1; gy++) {
      const row = gy * nx;
      for (let gx = 1; gx < nx - 1; gx++) {
        const c = row + gx;
        if (!gAct[c]) continue;
        const mTot = gm[c];
        if (mTot < 1e-12) continue;

        const invM = 1.0 / mTot;
        const vcmX = gvx[c] * invM;
        const vcmY = gvy[c] * invM;

        const mT = gmT[c], mC = gmC[c], mE = gmE[c];
        let vtX = mT > 1e-12 ? gvxT[c] / mT : vcmX;
        let vtY = mT > 1e-12 ? gvyT[c] / mT : vcmY;
        let vcX = mC > 1e-12 ? gvxC[c] / mC : vcmX;
        let vcY = mC > 1e-12 ? gvyC[c] / mC : vcmY;
        let veX = mE > 1e-12 ? gvxE[c] / mE : vcmX;
        let veY = mE > 1e-12 ? gvyE[c] / mE : vcmY;

        // Armor vs Penetrator Core contact
        if (mT > 1e-12 && mC > 1e-12) {
          const gnx = (gmC[c + 1] - gmC[c - 1]) - (gmT[c + 1] - gmT[c - 1]);
          const gny = (gmC[c + nx] - gmC[c - nx]) - (gmT[c + nx] - gmT[c - nx]);
          [vtX, vtY, vcX, vcY] = this._resolvePair2D(mT, mC, vtX, vtY, vcX, vcY, gnx, gny, 0.08);
        }
        // ERA Flyer vs Penetrator Core
        if (mE > 1e-12 && mC > 1e-12) {
          const gnx = (gmC[c + 1] - gmC[c - 1]) - (gmE[c + 1] - gmE[c - 1]);
          const gny = (gmC[c + nx] - gmC[c - nx]) - (gmE[c + nx] - gmE[c - nx]);
          [veX, veY, vcX, vcY] = this._resolvePair2D(mE, mC, veX, veY, vcX, vcY, gnx, gny, 0.10);
        }
        // ERA Flyer vs Main Armor
        if (mE > 1e-12 && mT > 1e-12) {
          const gnx = (gmE[c + 1] - gmE[c - 1]) - (gmT[c + 1] - gmT[c - 1]);
          const gny = (gmE[c + nx] - gmE[c - nx]) - (gmT[c + nx] - gmT[c - nx]);
          [vtX, vtY, veX, veY] = this._resolvePair2D(mT, mE, vtX, vtY, veX, veY, gnx, gny, 0.15);
        }

        gvxT[c] = vtX; gvyT[c] = vtY;
        gvxC[c] = vcX; gvyC[c] = vcY;
        gvxE[c] = veX; gvyE[c] = veY;
      }
    }

    // 4. G2P + Constitutive Stress, Mie-Gruneisen EOS, Johnson-Cook Fracture & JWL Detonation
    let vPenSum = 0, vPenCnt = 0, vMax = 0, pMax = 0, tMax = 298, dMax = 0, projPast = 0;
    let projTriggered = false;

    for (let p = 0; p < n; p++) {
      if (this.mass[p] <= 0) continue;
      const x = this.px[p], y = this.py[p];
      const fx = x * invDx, fy = y * invDx;
      const bx = Math.floor(fx - 0.5);
      const by = Math.floor(fy - 0.5);
      if (bx < 1 || bx >= nx - 3 || by < 1 || by >= ny - 3) {
        this.mass[p] = 0;
        continue;
      }

      const fx0 = fx - bx, fy0 = fy - by;
      wx[0] = 0.5 * (1.5 - fx0) * (1.5 - fx0);
      wx[1] = 0.75 - (fx0 - 1.0) * (fx0 - 1.0);
      wx[2] = 0.5 * (fx0 - 0.5) * (fx0 - 0.5);
      wy[0] = 0.5 * (1.5 - fy0) * (1.5 - fy0);
      wy[1] = 0.75 - (fy0 - 1.0) * (fy0 - 1.0);
      wy[2] = 0.5 * (fy0 - 0.5) * (fy0 - 0.5);

      dpx[0] = -fx0 * dx; dpx[1] = (1.0 - fx0) * dx; dpx[2] = (2.0 - fx0) * dx;
      dpy[0] = -fy0 * dx; dpy[1] = (1.0 - fy0) * dx; dpy[2] = (2.0 - fy0) * dx;

      const fld = this.field[p];
      const gvxUse = fld === 0 ? gvxT : (fld === 1 ? gvxC : gvxE);
      const gvyUse = fld === 0 ? gvyT : (fld === 1 ? gvyC : gvyE);

      let nvx = 0, nvy = 0;
      let nc00 = 0, nc01 = 0, nc10 = 0, nc11 = 0;
      let nearDet = 0;
      let nearProj = 0;

      for (let i = 0; i < 3; i++) {
        const gx = bx + i;
        const wi = wx[i];
        const dxI = dpx[i];
        for (let j = 0; j < 3; j++) {
          const gy = by + j;
          const w = wi * wy[j];
          const c = gy * nx + gx;
          const vxG = gvxUse[c], vyG = gvyUse[c];
          nvx += w * vxG;
          nvy += w * vyG;
          const dyJ = dpy[j];
          nc00 += w * vxG * dxI;
          nc01 += w * vxG * dyJ;
          nc10 += w * vyG * dxI;
          nc11 += w * vyG * dyJ;
          if (gDet[c]) nearDet = 1;
          if (gmC[c] > 1e-12) nearProj = 1;
        }
      }

      nc00 *= invDxSq4; nc01 *= invDxSq4; nc10 *= invDxSq4; nc11 *= invDxSq4;
      const spd = Math.hypot(nvx, nvy);
      if (spd > 9000.0) {
        const s = 9000.0 / spd;
        nvx *= s; nvy *= s;
      }

      this.vx[p] = nvx; this.vy[p] = nvy;
      this.c00[p] = nc00; this.c01[p] = nc01; this.c10[p] = nc10; this.c11[p] = nc11;
      this.px[p] = x + nvx * dt;
      this.py[p] = y + nvy * dt;

      // Exact exponential 2D Jacobian update
      const trD = nc00 + nc11;
      const jNew = Math.max(0.45, Math.min(3.5, this.J[p] * Math.exp(Math.max(-0.25, Math.min(0.25, dt * trD)))));
      this.J[p] = jNew;

      const mid = this.mat[p];
      const mp = MAT_LIB[mid] || MAT_LIB[MAT.RHA];
      const rhoP = mp.rho / jNew;

      // ERA & Explosive detonation logic
      if (mid === MAT.HE) {
        if (fld === 2) {
          // ERA explosive: triggers on direct projectile contact or neighboring detonation wave
          if (!this.detonated[p] && (nearDet || (nearProj && Math.abs(this.pres[p]) > 0.35e9))) {
            this.detonated[p] = 1;
            this.temp[p] = 3600.0;
            this.dmg[p] = 1.0;
          }
        } else if (this.isProj[p]) {
          if (!this.trig[p] && (Math.abs(this.pres[p]) > 0.45e9 || this.epPl[p] > 0.08)) {
            this.trig[p] = 1;
            projTriggered = true;
          }
          if (this.trig[p] && !this.detonated[p]) {
            this.detTimer[p] -= dt;
            if (this.detTimer[p] <= 0) {
              this.detonated[p] = 1;
              this.temp[p] = 3800.0;
              this.dmg[p] = 1.0;
            }
          }
        }
      }

      let pVal = 0.0;
      if (mid === MAT.HE && this.detonated[p]) {
        // JWL high-explosive detonation expansion
        const V = Math.max(0.55, jNew);
        pVal = 524.2e9 * Math.exp(-4.2 * V) + 7.678e9 * Math.exp(-1.1 * V) + (1.2e9 / Math.pow(V, 1.34));
        pVal = Math.min(32e9, pVal);
        this.s00[p] = 0; this.s01[p] = 0; this.s11[p] = 0;
        this.pres[p] = pVal;
      } else {
        // True Mie-Gruneisen Shock Hugoniot EOS (mu = 1/J - 1)
        const mu = (1.0 / jNew) - 1.0;
        const K = mp.rho * mp.C0 * mp.C0;
        if (mu >= 0) {
          const denom = Math.max(0.22, 1.0 - mp.S * Math.min(mu, 0.45));
          pVal = (K * mu) / (denom * denom);
        } else {
          pVal = K * mu;
        }
        // Von Neumann-Richtmyer shock bulk viscosity
        if (trD < 0) {
          const qBulk = Math.min(4.0e9, rhoP * (0.25 * dx * dx * trD * trD - 0.05 * dx * mp.C0 * trD));
          pVal += qBulk;
          this.temp[p] = Math.min(3800.0, this.temp[p] + Math.min(120.0, (qBulk * Math.abs(trD) * dt) / (rhoP * mp.Cp + 1e-6)));
        }

        // Tension-compression asymmetric Kevlar
        if (mid === MAT.KEVLAR && pVal < 0) {
          pVal *= 1.45; // strong membrane tensile arrest
        }

        const dmgP = this.dmg[p];
        if (dmgP >= 1.0 && pVal < 0) pVal = 0.0; // failed rubble cannot pull tension

        // Deviatoric 2D stress + spin rotation
        const d00 = nc00 - 0.5 * trD;
        const d11 = nc11 - 0.5 * trD;
        const d01 = 0.5 * (nc01 + nc10);
        const w01 = 0.5 * (nc01 - nc10);

        let s00 = this.s00[p], s01 = this.s01[p], s11 = this.s11[p];
        const twoGdt = 2.0 * mp.G * dt * (1.0 - 0.85 * dmgP);
        // Jaumann spin + elastic trial
        const ns00 = s00 + dt * (2.0 * w01 * s01) + twoGdt * d00;
        const ns11 = s11 - dt * (2.0 * w01 * s01) + twoGdt * d11;
        const ns01 = s01 + dt * (w01 * (s11 - s00)) + twoGdt * d01;

        const sEff = Math.sqrt(1.5 * (ns00 * ns00 + ns11 * ns11 + 2.0 * ns01 * ns01) + 1e-12);
        const tStar = Math.max(0.0, Math.min(0.98, (this.temp[p] - 298.0) / Math.max(200.0, mp.Tm - 298.0)));
        let yld = (mp.A + mp.B * Math.pow(Math.max(1e-6, this.epPl[p]), mp.n)) * (1.0 - tStar);

        // JH-2 Ceramic pressure-dependent dwell hardening
        if (mid === MAT.CERAMIC && pVal > 0 && dmgP < 0.35) {
          yld += Math.min(3.0e9, 0.85 * pVal);
        }
        // Asymmetric Kevlar: soft in compression
        if (mid === MAT.KEVLAR && pVal > 0) {
          yld = Math.min(yld, 180e6);
        }
        yld = Math.max(20e6, yld * (1.0 - 0.92 * dmgP));

        if (sEff > yld) {
          const scale = yld / sEff;
          this.s00[p] = ns00 * scale;
          this.s11[p] = ns11 * scale;
          this.s01[p] = ns01 * scale;
          const deps = (sEff - yld) / (3.0 * mp.G + 1e-6);
          this.epPl[p] += deps;
          // Taylor-Quinney adiabatic heating
          this.temp[p] = Math.min(3800.0, this.temp[p] + (0.9 * yld * deps) / (rhoP * mp.Cp + 1e-6));

          // Johnson-Cook ductile fracture + DU adiabatic shear banding
          let epsF = mp.epsF * this.flaw[p];
          if (mid === MAT.DU && tStar > 0.35) epsF *= 0.30;
          if (pVal < 1.35 * yld || this.epPl[p] > 1.15) {
            this.dmg[p] = Math.min(1.0, dmgP + (deps / Math.max(0.02, epsF)) * (dmgP > 0.55 ? 2.4 : 1.0));
          }
        } else {
          this.s00[p] = ns00; this.s11[p] = ns11; this.s01[p] = ns01;
        }

        // Maximum Principal Tensile Stress Spallation
        const sig1 = -pVal + 0.6667 * Math.min(sEff, yld);
        const pSpall = mp.spall * this.flaw[p];
        if (pVal < 0 && sig1 > pSpall) {
          const ov = (sig1 - pSpall) / Math.max(1e6, pSpall);
          this.dmg[p] = Math.min(1.0, this.dmg[p] + Math.min(4.5e4, 2.5e3 * (1.0 + ov * ov)) * dt);
        }

        // Pyrophoric DU behind-armor fireball
        if (mid === MAT.DU && this.dmg[p] > 0.88 && this.temp[p] > 800 && jNew > 1.12) {
          this.temp[p] = Math.min(3100.0, this.temp[p] + 1.8e7 * dt);
        }

        this.pres[p] = Math.max(-6e9, Math.min(60e9, pVal));
      }

      // Telemetry accumulation
      if (this.isProj[p]) {
        vPenSum += spd;
        vPenCnt++;
        if (this.px[p] > this.armorRearX) projPast++;
      }
      if (spd > vMax) vMax = spd;
      const pGPa = Math.abs(this.pres[p]) * 1e-9;
      if (pGPa > pMax) pMax = pGPa;
      if (this.temp[p] > tMax) tMax = this.temp[p];
      if (this.dmg[p] > dMax) dMax = this.dmg[p];
    }

    // Propagate projectile fuze trigger to all HE particles in the shell
    if (projTriggered) {
      for (let p = 0; p < n; p++) {
        if (this.isProj[p] && this.mat[p] === MAT.HE && !this.trig[p]) {
          this.trig[p] = 1;
        }
      }
    }

    this.time += dt;
    this.stepCount++;
    this.stats.vPen = vPenCnt > 0 ? vPenSum / vPenCnt : 0;
    this.stats.vMax = vMax;
    this.stats.pMaxGPa = pMax;
    this.stats.tMaxK = tMax;
    this.stats.dMax = dMax;
    this.stats.projPastRearPct = this.initialProjCount > 0 ? (100.0 * projPast) / this.initialProjCount : 0;
  }

  /** 2D Spatial-Isolation Detached-Spall Classifier (matches V9.0 3D Pass 0!) */
  updateDetachedSpallMask() {
    const cell = 0.016;
    const gnx = Math.ceil(this.lx / cell) + 2;
    const gny = Math.ceil(this.ly / cell) + 2;
    const intact = new Uint16Array(gnx * gny);
    const invC = 1.0 / cell;

    for (let p = 0; p < this.n; p++) {
      if (this.mass[p] > 0 && this.dmg[p] < 0.78) {
        const gx = Math.floor(this.px[p] * invC) + 1;
        const gy = Math.floor(this.py[p] * invC) + 1;
        if (gx >= 0 && gx < gnx && gy >= 0 && gy < gny) {
          intact[gy * gnx + gx]++;
        }
      }
    }

    for (let p = 0; p < this.n; p++) {
      if (this.mass[p] > 0 && this.dmg[p] >= 0.80) {
        const gx = Math.floor(this.px[p] * invC) + 1;
        const gy = Math.floor(this.py[p] * invC) + 1;
        let nb = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = gy + dy;
          if (yy < 0 || yy >= gny) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = gx + dx;
            if (xx >= 0 && xx < gnx) nb += intact[yy * gnx + xx];
          }
        }
        this.detached[p] = nb < 3 ? 1 : 0;
      } else {
        this.detached[p] = 0;
      }
    }
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { MAT, MAT_LIB, SHELL_PRESETS, QUICK_MATCHUPS, MPM2DSolver };
}
