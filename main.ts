import * as fs from "node:fs";
import * as path from "node:path";

// Nonogram solver: propagation (DP line solver) + deterministic DFS search.
// Grid cells: 0 = unknown, 1 = empty, 2 = filled.
// No clock, no randomness, no network. Env reads: only the two directory paths.

const IN_DIR: string = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUT_DIR: string = process.env.MAKEFUN_OUTPUT_DIR || "/output";
const NODE_BUDGET = 2000; // placements tried per puzzle, counted, never seconds
// (big puzzles need far more than this to solve — pure DFS failed at 500k —
// so a failing puzzle fails fast instead of eating the 60 s wall)
const ENUM_CAP = 4096; // max placements enumerated for one branch line
const PROBE_BUDGET = 20000; // probe propagations per puzzle, counted

let nodes = 0;
let aborted = false;
let probeWork = 0;
let probeEnabled = true;
let probeCalls = 0;

// Reused propagation scratch: queues and membership flags.
const qR: number[] = [];
const qC: number[] = [];
let inRQ = new Uint8Array(0);
let inCQ = new Uint8Array(0);
let lineBuf = new Uint8Array(0);

// ---- scratch buffers, reused across line solves ----
let FW = new Uint8Array(0);
let BW = new Uint8Array(0);
let CNT = new Float64Array(0);
let PREF = new Int32Array(0); // prefix count of empty (1) cells
let PFILL = new Int32Array(0); // prefix count of filled (2) cells
let DIFF = new Int32Array(0);
let FORCED = new Int8Array(0);

function ensureScratch(m: number, n: number): void {
  const need = (m + 1) * (n + 1);
  if (FW.length < need) {
    FW = new Uint8Array(need * 2 + 16);
    BW = new Uint8Array(need * 2 + 16);
    CNT = new Float64Array(need * 2 + 16);
  }
  if (PREF.length < n + 2) {
    PREF = new Int32Array((n + 2) * 2);
    PFILL = new Int32Array((n + 2) * 2);
    DIFF = new Int32Array((n + 2) * 2);
  }
  if (FORCED.length < n) FORCED = new Int8Array(n * 2 + 16);
}

function prepPref(cells: Uint8Array, n: number): void {
  PREF[0] = 0;
  PFILL[0] = 0;
  for (let i = 0; i < n; i++) {
    PREF[i + 1] = PREF[i] + (cells[i] === 1 ? 1 : 0);
    PFILL[i + 1] = PFILL[i] + (cells[i] === 2 ? 1 : 0);
  }
}

// A block of length L may start at s: no empty cell inside, separator cells
// (if any) not filled.
function placeable(cells: Uint8Array, n: number, s: number, L: number): boolean {
  if (PREF[s + L] - PREF[s] !== 0) return false;
  if (s > 0 && cells[s - 1] === 2) return false;
  if (s + L < n && cells[s + L] === 2) return false;
  return true;
}

// Forward/backward DP over the blocks. FW[k][i]: first k blocks fit in cells
// 0..i-1. BW[k][i]: last k blocks fit in cells i..n-1. Returns false when no
// placement is consistent with the known cells.
function lineDP(cells: Uint8Array, n: number, blocks: number[]): boolean {
  const m = blocks.length;
  ensureScratch(m, n);
  prepPref(cells, n);
  const W = n + 1;
  FW[0] = 1;
  for (let i = 1; i <= n; i++) FW[i] = cells[i - 1] !== 2 && FW[i - 1] ? 1 : 0;
  for (let k = 1; k <= m; k++) {
    const L = blocks[k - 1];
    const base = k * W;
    FW[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = cells[i - 1] !== 2 && FW[base + i - 1] ? 1 : 0;
      if (v === 0 && i >= L) {
        const s = i - L;
        if (placeable(cells, n, s, L)) {
          const pre = s === 0 ? (k === 1 ? 1 : 0) : FW[(k - 1) * W + s - 1];
          if (pre) v = 1;
        }
      }
      FW[base + i] = v;
    }
  }
  BW[n] = 1; // BW[0][n]: empty suffix fits after the last cell
  for (let i = n - 1; i >= 0; i--) BW[i] = cells[i] !== 2 && BW[i + 1] ? 1 : 0;
  for (let k = 1; k <= m; k++) {
    const L = blocks[m - k];
    const base = k * W;
    BW[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = cells[i] !== 2 && BW[base + i + 1] ? 1 : 0;
      if (v === 0 && i + L <= n && placeable(cells, n, i, L)) {
        const suf = i + L === n ? (k === 1 ? 1 : 0) : BW[(k - 1) * W + i + L + 1];
        if (suf) v = 1;
      }
      BW[base + i] = v;
    }
  }
  return FW[m * W + n] === 1;
}

// Line solver. Fills FORCED[i] (0 = no info, 1 = force empty, 2 = force
// filled) for unknown cells. Returns 0 ok, 1 contradiction.
function solveLine(cells: Uint8Array, n: number, blocks: number[]): number {
  const m = blocks.length;
  for (let i = 0; i < n; i++) FORCED[i] = 0;
  if (m === 0) {
    for (let i = 0; i < n; i++) {
      if (cells[i] === 2) return 1;
      if (cells[i] === 0) FORCED[i] = 1;
    }
    return 0;
  }
  if (!lineDP(cells, n, blocks)) return 1;
  const W = n + 1;
  for (let i = 0; i <= n; i++) DIFF[i] = 0;
  for (let k = 0; k < m; k++) {
    const L = blocks[k];
    for (let s = 0; s + L <= n; s++) {
      if (!placeable(cells, n, s, L)) continue;
      const pre = s === 0 ? (k === 0 ? 1 : 0) : FW[k * W + s - 1];
      if (!pre) continue;
      const suf = s + L === n ? (k === m - 1 ? 1 : 0) : BW[(m - k - 1) * W + s + L + 1];
      if (!suf) continue;
      DIFF[s]++;
      DIFF[s + L]--;
    }
  }
  let cov = 0;
  for (let j = 0; j < n; j++) {
    cov += DIFF[j];
    if (cells[j] !== 0) continue;
    let possEmpty = 0;
    for (let k = 0; k <= m; k++) {
      if (FW[k * W + j] && BW[(m - k) * W + j + 1]) { possEmpty = 1; break; }
    }
    if (cov > 0 && possEmpty === 0) FORCED[j] = 2;
    else if (cov === 0 && possEmpty === 1) FORCED[j] = 1;
    else if (cov === 0 && possEmpty === 0) return 1;
  }
  return 0;
}

// Number of consistent placements of this line (capped at 1e9).
function countLine(cells: Uint8Array, n: number, blocks: number[]): number {
  const m = blocks.length;
  if (m === 0) {
    for (let i = 0; i < n; i++) if (cells[i] === 2) return 0;
    return 1;
  }
  ensureScratch(m, n);
  prepPref(cells, n);
  const W = n + 1;
  const CAP = 1000000000;
  CNT[0] = 1;
  for (let i = 1; i <= n; i++) CNT[i] = cells[i - 1] !== 2 ? CNT[i - 1] : 0;
  for (let k = 1; k <= m; k++) {
    const L = blocks[k - 1];
    const base = k * W;
    CNT[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = cells[i - 1] !== 2 ? CNT[base + i - 1] : 0;
      if (i >= L) {
        const s = i - L;
        if (placeable(cells, n, s, L)) {
          const pre = s === 0 ? (k === 1 ? 1 : 0) : CNT[(k - 1) * W + s - 1];
          v += pre;
          if (v > CAP) v = CAP;
        }
      }
      CNT[base + i] = v;
    }
  }
  return CNT[m * W + n];
}

// Enumerate consistent placements (arrays of block starts) in fixed
// leftmost-first order, up to cap entries. FW/BW must be filled by lineDP.
function enumPlacements(cells: Uint8Array, n: number, blocks: number[], cap: number): number[][] {
  const m = blocks.length;
  const out: number[][] = [];
  const cur: number[] = new Array<number>(m);
  const dfs = (k: number, minS: number): void => {
    if (out.length >= cap) return;
    if (k === m) {
      // Trailing cells [minS, n) must hold no filled cell; minS can be n+1
      // when the last block ends exactly at n-1, so clamp before indexing.
      if (minS >= n || PFILL[n] - PFILL[minS] === 0) out.push(cur.slice());
      return;
    }
    const L = blocks[k];
    const W = n + 1;
    for (let s = minS; s + L <= n; s++) {
      if (out.length >= cap) return;
      if (PFILL[s] - PFILL[minS] !== 0) continue; // gap must hold no filled cell
      if (!placeable(cells, n, s, L)) continue;
      const pre = s === 0 ? (k === 0 ? 1 : 0) : FW[k * W + s - 1];
      if (!pre) continue;
      const suf = s + L === n ? (k === m - 1 ? 1 : 0) : BW[(m - k - 1) * W + s + L + 1];
      if (!suf) continue;
      cur[k] = s;
      dfs(k + 1, s + L + 1);
    }
  };
  dfs(0, 0);
  return out;
}

// ---- puzzle-level solving ----

interface Puzzle {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split("\n").map((l) => l.trim()).filter((l) => l.length > 0);
  const wh = lines[0].split(/\s+/);
  const W = parseInt(wh[0], 10);
  const H = parseInt(wh[1], 10);
  const clue = (line: string): number[] => {
    if (line === "0") return [];
    return line.split(/\s+/).map((x) => parseInt(x, 10));
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < H; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < W; c++) cols.push(clue(lines[1 + H + c]));
  return { W, H, rows, cols };
}

// Propagate to a fixpoint. Mutates grid. Returns false on contradiction.
// Only the lines in initR/initC are queued at the start (null = all lines):
// callers that changed a few cells pass just the affected lines, so a probe
// or a search step costs a cascade, not a full re-solve. The fixpoint is
// unique, so the starting set does not change the result as long as every
// line whose known cells changed is queued.
function propagate(grid: Uint8Array, p: Puzzle, initR: number[] | null, initC: number[] | null): boolean {
  const { W, H, rows, cols } = p;
  if (inRQ.length < H) inRQ = new Uint8Array(H);
  if (inCQ.length < W) inCQ = new Uint8Array(W);
  inRQ.fill(0);
  inCQ.fill(0);
  qR.length = 0;
  qC.length = 0;
  if (initR === null) {
    for (let r = 0; r < H; r++) { qR.push(r); inRQ[r] = 1; }
  } else {
    for (const r of initR) if (!inRQ[r]) { qR.push(r); inRQ[r] = 1; }
  }
  if (initC === null) {
    for (let c = 0; c < W; c++) { qC.push(c); inCQ[c] = 1; }
  } else {
    for (const c of initC) if (!inCQ[c]) { qC.push(c); inCQ[c] = 1; }
  }
  if (lineBuf.length < Math.max(W, H)) lineBuf = new Uint8Array(Math.max(W, H));
  const line = lineBuf;
  while (qR.length > 0 || qC.length > 0) {
    if (qR.length > 0) {
      const r = qR.pop() as number;
      inRQ[r] = 0;
      for (let c = 0; c < W; c++) line[c] = grid[r * W + c];
      if (solveLine(line, W, rows[r]) === 1) return false;
      for (let c = 0; c < W; c++) {
        if (FORCED[c] !== 0 && grid[r * W + c] === 0) {
          grid[r * W + c] = FORCED[c];
          if (!inCQ[c]) { qC.push(c); inCQ[c] = 1; }
        }
      }
    } else {
      const c = qC.pop() as number;
      inCQ[c] = 0;
      for (let r = 0; r < H; r++) line[r] = grid[r * W + c];
      if (solveLine(line, H, cols[c]) === 1) return false;
      for (let r = 0; r < H; r++) {
        if (FORCED[r] !== 0 && grid[r * W + c] === 0) {
          grid[r * W + c] = FORCED[r];
          if (!inRQ[r]) { qR.push(r); inRQ[r] = 1; }
        }
      }
    }
  }
  return true;
}

// Single-cell probing: for each unknown cell, try it filled and empty on a
// copy; a value whose propagation contradicts proves the cell is the other
// value. One pass over the grid in row-major order. Returns 1 if at least
// one cell was fixed, 0 if nothing changed, -1 on contradiction.
function probe(grid: Uint8Array, p: Puzzle): number {
  const { W, H } = p;
  probeCalls++;
  let fixed = 0;
  for (let i = 0; i < W * H; i++) {
    if (grid[i] !== 0) continue;
    const r = Math.floor(i / W);
    const c = i % W;
    for (const v of [2, 1]) {
      if (probeWork >= PROBE_BUDGET) return fixed > 0 ? 1 : 0;
      const g2 = grid.slice();
      g2[i] = v;
      probeWork++;
      if (!propagate(g2, p, [r], [c])) {
        grid[i] = v === 2 ? 1 : 2;
        fixed++;
        if (!propagate(grid, p, [r], [c])) return -1;
        break;
      }
    }
  }
  // Adaptive rule: if the very first probe pass of a puzzle fixes nothing,
  // single-cell probing is useless on it (its grid is too under-constrained);
  // disable probing for the rest of that puzzle so the search does not burn
  // its budget on full scans that fix nothing.
  if (probeCalls === 1 && fixed === 0) probeEnabled = false;
  return fixed > 0 ? 1 : 0;
}

// DFS search. Mutates grid; on success grid holds a full solution.
// dirtyR/dirtyC are the lines whose known cells changed since the last
// fixpoint (null = all lines, used at the root). After propagation, probing
// runs to a fixpoint while the probe budget lasts; only then do we branch.
function search(grid: Uint8Array, p: Puzzle, dirtyR: number[] | null, dirtyC: number[] | null): boolean {
  if (aborted) return false;
  if (!propagate(grid, p, dirtyR, dirtyC)) return false;
  const { W, H, rows, cols } = p;
  // Probe to a fixpoint while probing is enabled and the budget lasts.
  for (;;) {
    let hasUnknown = false;
    for (let i = 0; i < W * H; i++) {
      if (grid[i] === 0) { hasUnknown = true; break; }
    }
    if (!hasUnknown) return true;
    if (!probeEnabled || probeWork >= PROBE_BUDGET) break;
    const pr = probe(grid, p);
    if (pr === -1) return false;
    if (pr === 0) break;
  }
  let firstUnknown = -1;
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === 0) { firstUnknown = i; break; }
  }
  if (firstUnknown === -1) return true;
  // Pick the unknown line with the fewest consistent placements (> 1).
  // Stop scanning as soon as a line with exactly 2 placements is found:
  // nothing can beat it, and counting every line at every node is wasteful.
  const line = new Uint8Array(Math.max(W, H));
  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIdx = 0;
  for (let r = 0; r < H; r++) {
    let hasUnknown = false;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === 0) { hasUnknown = true; break; }
    if (!hasUnknown) continue;
    for (let c = 0; c < W; c++) line[c] = grid[r * W + c];
    const cnt = countLine(line, W, rows[r]);
    if (cnt < bestCount) {
      bestCount = cnt; bestIsRow = true; bestIdx = r;
      if (cnt <= 2) break;
    }
  }
  if (bestCount > 2) {
    for (let c = 0; c < W; c++) {
      let hasUnknown = false;
      for (let r = 0; r < H; r++) if (grid[r * W + c] === 0) { hasUnknown = true; break; }
      if (!hasUnknown) continue;
      for (let r = 0; r < H; r++) line[r] = grid[r * W + c];
      const cnt = countLine(line, H, cols[c]);
      if (cnt < bestCount) {
        bestCount = cnt; bestIsRow = false; bestIdx = c;
        if (cnt <= 2) break;
      }
    }
  }
  if (bestCount === Infinity) return false;
  // Enumerate placements of the chosen line.
  const n = bestIsRow ? W : H;
  const blocks = bestIsRow ? rows[bestIdx] : cols[bestIdx];
  for (let i = 0; i < n; i++) {
    line[i] = bestIsRow ? grid[bestIdx * W + i] : grid[i * W + bestIdx];
  }
  if (!lineDP(line, n, blocks)) return false;
  const placements = enumPlacements(line, n, blocks, ENUM_CAP);
  if (placements.length === 0) return false;
  // Perpendicular lines of the branched line are the dirty set for the
  // child — but only the ones crossing cells the placement actually changed
  // (much of the line is usually already known).
  const childR: number[] = [];
  const childC: number[] = [];
  if (placements.length >= ENUM_CAP && bestCount > ENUM_CAP) {
    // Too many placements to enumerate: fall back to a single-cell branch.
    let cell = -1;
    for (let i = 0; i < n; i++) if (line[i] === 0) { cell = i; break; }
    if (cell === -1) return false;
    for (const v of [2, 1]) {
      if (aborted) return false;
      nodes++;
      if (nodes > NODE_BUDGET) { aborted = true; return false; }
      const g2 = grid.slice();
      if (bestIsRow) g2[bestIdx * W + cell] = v;
      else g2[cell * W + bestIdx] = v;
      // The changed cell dirties exactly its own row and column.
      const dR = bestIsRow ? [bestIdx] : [cell];
      const dC = bestIsRow ? [cell] : [bestIdx];
      if (search(g2, p, dR, dC)) { grid.set(g2); return true; }
    }
    return false;
  }
  for (const pl of placements) {
    if (aborted) return false;
    nodes++;
    if (nodes > NODE_BUDGET) { aborted = true; return false; }
    const g2 = grid.slice();
    childR.length = 0;
    childC.length = 0;
    for (let i = 0; i < n; i++) {
      const filled = pl.some((s, k) => i >= s && i < s + blocks[k]);
      const val = filled ? 2 : 1;
      if (bestIsRow) {
        if (g2[bestIdx * W + i] !== val) { g2[bestIdx * W + i] = val; childC.push(i); }
      } else {
        if (g2[i * W + bestIdx] !== val) { g2[i * W + bestIdx] = val; childR.push(i); }
      }
    }
    if (search(g2, p, childR, childC)) { grid.set(g2); return true; }
  }
  return false;
}

function solvePuzzle(p: Puzzle): Uint8Array {
  const grid = new Uint8Array(p.W * p.H);
  nodes = 0;
  aborted = false;
  probeWork = 0;
  probeEnabled = true;
  probeCalls = 0;
  search(grid, p, null, null);
  return grid;
}

function main(): void {
  const ids = fs.readdirSync(IN_DIR).sort();
  for (const id of ids) {
    const inFile = path.join(IN_DIR, id, "puzzle.txt");
    if (!fs.existsSync(inFile)) continue;
    const text = fs.readFileSync(inFile, "utf8");
    const p = parsePuzzle(text);
    const grid = solvePuzzle(p);
    const outDir = path.join(OUT_DIR, id);
    fs.mkdirSync(outDir, { recursive: true });
    let out = "";
    for (let r = 0; r < p.H; r++) {
      for (let c = 0; c < p.W; c++) out += grid[r * p.W + c] === 2 ? "#" : ".";
      out += "\n";
    }
    fs.writeFileSync(path.join(outDir, "solution.txt"), out);
  }
}

main();
