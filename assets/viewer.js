/*!
 * 轻量分子三维预览（Canvas 2D，无第三方依赖）
 * 支持拖动旋转、滚轮缩放、双击复位；自动按共价半径推断成键。
 */
(function (global) {
  'use strict';

  const COLORS = {
    H: '#f4f6fb', C: '#5d6470', N: '#3b6ef5', O: '#ef4444', F: '#22c55e',
    P: '#f97316', S: '#eab308', Cl: '#22c55e', Br: '#b45309', I: '#7c3aed',
    B: '#f59e0b', Si: '#94a3b8', Cr: '#8b5cf6', Mn: '#d97706', Fe: '#e2582b',
    Co: '#2563eb', Ni: '#16a34a', Cu: '#ea580c', Zn: '#71717a', Ti: '#0ea5e9',
    Zr: '#38bdf8', Hf: '#60a5fa', Pd: '#0d9488', Ru: '#0f766e',
  };

  const RADII = {
    H: 0.31, B: 0.84, C: 0.76, N: 0.71, O: 0.66, F: 0.57, Si: 1.11, P: 1.07,
    S: 1.05, Cl: 1.02, Br: 1.2, I: 1.39, Cr: 1.39, Mn: 1.39, Fe: 1.32, Co: 1.26,
    Ni: 1.24, Cu: 1.32, Zn: 1.22, Ti: 1.6, Zr: 1.75, Hf: 1.75, Pd: 1.39,
  };

  const DRAW_RADIUS = { H: 5.2, C: 8.4, N: 8.2, O: 8.0, F: 7.6, P: 9.6, S: 9.4, Cl: 9.6, Br: 10.4, I: 11 };

  function hexToRgb(hex) {
    const v = parseInt(hex.slice(1), 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }

  class MoleculeViewer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.atoms = [];
      this.bonds = [];
      this.yaw = 0.42;
      this.pitch = -0.22;
      this.zoom = 1;
      this.autoRotate = true;
      this.dragging = false;
      this.radius = 1;
      this.raf = null;

      this._onDown = this._onDown.bind(this);
      this._onMove = this._onMove.bind(this);
      this._onUp = this._onUp.bind(this);
      this._onWheel = this._onWheel.bind(this);
      this._onDbl = this._onDbl.bind(this);
      this._onResize = this._onResize.bind(this);

      canvas.addEventListener('pointerdown', this._onDown);
      canvas.addEventListener('pointermove', this._onMove);
      canvas.addEventListener('pointerup', this._onUp);
      canvas.addEventListener('pointercancel', this._onUp);
      canvas.addEventListener('wheel', this._onWheel, { passive: false });
      canvas.addEventListener('dblclick', this._onDbl);
      if (typeof ResizeObserver !== 'undefined') {
        this._ro = new ResizeObserver(this._onResize);
        this._ro.observe(canvas.parentElement || canvas);
      } else {
        global.addEventListener('resize', this._onResize);
      }
      this._resize();
      this._loop();
    }

    setMolecule(atoms) {
      this.atoms = atoms || [];
      this.bonds = [];
      const n = this.atoms.length;
      if (!n) { this._draw(); return; }

      let cx = 0, cy = 0, cz = 0;
      for (const a of this.atoms) { cx += a.x; cy += a.y; cz += a.zc; }
      cx /= n; cy /= n; cz /= n;
      let maxR = 0.1;
      for (const a of this.atoms) {
        a._x = a.x - cx; a._y = a.y - cy; a._z = a.zc - cz;
        maxR = Math.max(maxR, Math.hypot(a._x, a._y, a._z));
      }
      this.radius = maxR;

      // 成键推断：共价半径之和 × 1.28
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const a = this.atoms[i], b = this.atoms[j];
          const d = Math.hypot(a._x - b._x, a._y - b._y, a._z - b._z);
          const r1 = RADII[a.symbol] ?? 1.2;
          const r2 = RADII[b.symbol] ?? 1.2;
          if (d > 0.4 && d < (r1 + r2) * 1.28) {
            this.bonds.push({ i, j, d });
          }
        }
      }
      // 金属中心索引（用于高亮）
      this.metalIndex = this.atoms.findIndex((a) => ['Cr', 'Fe', 'Co', 'Ni', 'Ti', 'Zr', 'Hf', 'Mn', 'Ru', 'Pd'].includes(a.symbol));
      this._draw();
    }

    refresh() { this._draw(); }

    reset() {
      this.yaw = 0.42;
      this.pitch = -0.22;
      this.zoom = 1;
      this._draw();
    }

    _resize() {
      const dpr = global.devicePixelRatio || 1;
      const rect = this.canvas.getBoundingClientRect();
      const w = Math.max(1, Math.round(rect.width));
      const h = Math.max(1, Math.round(rect.height));
      if (this.canvas.width !== w * dpr || this.canvas.height !== h * dpr) {
        this.canvas.width = w * dpr;
        this.canvas.height = h * dpr;
      }
      this._w = w; this._h = h; this._dpr = dpr;
      this._draw();
    }

    _onDown(e) {
      this.dragging = true;
      this.autoRotate = false;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this.canvas.setPointerCapture?.(e.pointerId);
    }

    _onMove(e) {
      if (!this.dragging) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this.yaw += dx * 0.011;
      this.pitch += dy * 0.011;
      this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch));
      this._draw();
    }

    _onUp() { this.dragging = false; }

    _onWheel(e) {
      e.preventDefault();
      const factor = Math.exp(-e.deltaY * 0.0012);
      this.zoom = Math.max(0.45, Math.min(3.2, this.zoom * factor));
      this.autoRotate = false;
      this._draw();
    }

    _onDbl() {
      this.reset();
      this.autoRotate = true;
    }

    _onResize() { this._resize(); }

    _loop() {
      const tick = () => {
        if (this.autoRotate && this.atoms.length) {
          this.yaw += 0.0042;
          this._draw();
        }
        this.raf = requestAnimationFrame(tick);
      };
      this.raf = requestAnimationFrame(tick);
    }

    _draw() {
      const ctx = this.ctx;
      if (!ctx || !this._w) return;
      const W = this._w, H = this._h, dpr = this._dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      if (!this.atoms.length) {
        ctx.fillStyle = '#94a3b8';
        ctx.font = '13px -apple-system, "Segoe UI", sans-serif';
        ctx.textAlign = 'center';
        const empty = (global.I18N && global.I18N.t('viewer.empty')) || '尚未载入结构';
        ctx.fillText(empty, W / 2, H / 2);
        return;
      }

      const cosY = Math.cos(this.yaw), sinY = Math.sin(this.yaw);
      const cosP = Math.cos(this.pitch), sinP = Math.sin(this.pitch);
      const base = Math.min(W, H) * 0.44 / this.radius * this.zoom;
      const fov = this.radius * 3.4;
      const cx = W / 2, cy = H / 2;

      const project = (x, y, z) => {
        // 先绕 Y 轴，再绕 X 轴
        const rx = x * cosY + z * sinY;
        const rz = -x * sinY + z * cosY;
        const ry = y * cosP - rz * sinP;
        const rz2 = y * sinP + rz * cosP;
        const persp = fov / (fov + rz2 + fov * 0.55);
        return {
          x: cx + rx * base * persp,
          y: cy - ry * base * persp,
          z: rz2,
          p: persp,
        };
      };

      const pts = this.atoms.map((a) => project(a._x, a._y, a._z));

      // ---- 键 ----
      ctx.lineCap = 'round';
      const bondList = this.bonds.map((b) => {
        const A = pts[b.i], B = pts[b.j];
        return { A, B, z: (A.z + B.z) / 2 };
      }).sort((a, b) => a.z - b.z);

      for (const { A, B } of bondList) {
        const depth = (A.p + B.p) / 2;
        ctx.strokeStyle = `rgba(120, 130, 150, ${0.18 + 0.34 * depth})`;
        ctx.lineWidth = Math.max(1, 3.1 * base / 26 * depth * 1.6);
        ctx.beginPath();
        ctx.moveTo(A.x, A.y);
        ctx.lineTo(B.x, B.y);
        ctx.stroke();
      }

      // ---- 原子（按深度排序）----
      const order = pts.map((p, i) => i).sort((a, b) => pts[a].z - pts[b].z);
      for (const i of order) {
        const a = this.atoms[i];
        const p = pts[i];
        const color = COLORS[a.symbol] || '#8b93a1';
        const scale = base / 26;
        const r = Math.max(2.2, (DRAW_RADIUS[a.symbol] || 8.6) * scale * p.p * 1.35);
        const g = ctx.createRadialGradient(p.x - r * 0.35, p.y - r * 0.38, r * 0.12, p.x, p.y, r * 1.05);
        const [rr, gg, bb] = hexToRgb(color);
        g.addColorStop(0, `rgba(${Math.min(255, rr + 70)}, ${Math.min(255, gg + 70)}, ${Math.min(255, bb + 70)}, 1)`);
        g.addColorStop(0.55, color);
        g.addColorStop(1, `rgba(${Math.round(rr * 0.62)}, ${Math.round(gg * 0.62)}, ${Math.round(bb * 0.62)}, 1)`);
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fill();
        if (a.symbol !== 'H') {
          ctx.strokeStyle = 'rgba(15, 23, 42, 0.10)';
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
        if (i === this.metalIndex) {
          ctx.beginPath();
          ctx.arc(p.x, p.y, r + 3.2, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(79, 70, 229, .55)';
          ctx.lineWidth = 1.4;
          ctx.setLineDash([3, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
    }
  }

  global.MoleculeViewer = MoleculeViewer;
})(typeof window !== 'undefined' ? window : globalThis);
