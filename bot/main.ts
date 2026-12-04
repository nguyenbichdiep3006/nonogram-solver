// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
//
// Strategy: exact line solving (forward/backward DP over block placements,
// marking every cell all consistent placements agree on) to a fixed point,
// then depth-first search over single-cell guesses. Branching picks the
// first unknown cell of the row or column with the fewest unknown cells,
// trying FILLED first (planted density is ~0.5-0.66, so filled is the
// likelier value). For puzzles up to 2500 cells each search node is
// settled by probing instead: every unknown cell is tried both ways, a
// value that contradicts is ruled out, and cells both trials agree on are
// set. Probing is skipped for larger puzzles, where it burns the budget
// without settling anything. All budgets are counted in line solves, never
// in wall-clock time, so two runs write identical bytes. Every puzzle
// always gets a well-formed solution.txt, even when the budget runs out
// (unknown cells written '.').
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", row clues, col clues)
// Output: /output/<id>/solution.txt ('#' filled, '.' empty, one row a line)
// Env: MAKEFUN_INPUT_DIR (default /input), MAKEFUN_OUTPUT_DIR (/output).
// Runs as: node /bot/main.ts  (Node 22, erasable TypeScript syntax only).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const SOLVED = 0;
const STUCK = 1;
const CONTRA = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

// Solve one line exactly: `line` against `clue`. Writes into `out` the
// cells every placement consistent with the clue agrees on. Returns false
// when no placement fits (contradiction).
function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j][i]: first j blocks fit in [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1] as number;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 fit in [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j] as number;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell can be filled when some block placement covers it.
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j] as number;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function lineClue(cells: Int8Array): Clue {
  const out: Clue = [];
  let n = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) n++;
    else if (n > 0) {
      out.push(n);
      n = 0;
    }
  }
  if (n > 0) out.push(n);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  const H = p.height;
  const same = (a: Clue, b: Clue): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y] as Clue)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x] as number;
    if (!same(lineClue(col), p.cols[x] as Clue)) return false;
  }
  return true;
}

interface Ctx {
  work: number; // line solves spent
  limit: number; // work budget for this puzzle
  nodes: number; // DFS nodes visited
  out: boolean; // budget exhausted
  probe: boolean; // settle nodes with probing (only worth it below ~2500 cells)
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
}

// Line solving to a fixed point on `grid` (changed in place), starting
// from the dirty lines given (all of them when null).
function lineSolve(
  p: Puzzle,
  grid: Int8Array,
  ctx: Ctx,
  dirtyRowsIn: Uint8Array | null,
  dirtyColsIn: Uint8Array | null,
): number {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyRowsIn ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyColsIn ?? new Uint8Array(W).fill(1);
  const rowBuf = ctx.rowBuf;
  const rowOut = ctx.rowOut;
  const colBuf = ctx.colBuf;
  const colOut = ctx.colOut;
  for (;;) {
    let more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x] as number;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return STUCK;
      if (!solveLine(rowBuf, p.rows[y] as Clue, rowOut)) return CONTRA;
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x] as number;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x] as number;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.limit) return STUCK;
      if (!solveLine(colBuf, p.cols[x] as Clue, colOut)) return CONTRA;
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y] as number;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
    if (!more) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return STUCK;
  return verify(p, grid) ? SOLVED : CONTRA;
}


// Trial: set one cell and line-solve the copy (dirty = its row/col only).
function trial(p, grid, ctx, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const W = p.width;
  const H = p.height;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[((cell / W) | 0) as number] = 1;
  dc[cell % W] = 1;
  const status = lineSolve(p, g, ctx, dr, dc);
  return { grid: g, status };
}

// Probing: line solving, then each unknown cell tried both ways; a value
// that contradicts is ruled out, cells both trials agree on are set.
// Returns SOLVED / STUCK / CONTRA. Work counts against ctx.limit.
function probe(p, grid, ctx, _dr?: Uint8Array | null, _dc?: Uint8Array | null): number {
  let r = lineSolve(p, grid, ctx, null, null);
  if (r !== STUCK) return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.work > ctx.limit) return STUCK;
      const a = trial(p, grid, ctx, cell, FILLED);
      if (a.status === SOLVED) {
        grid.set(a.grid);
        return SOLVED;
      }
      const b = trial(p, grid, ctx, cell, EMPTY);
      if (ctx.work > ctx.limit) return STUCK;
      if (b.status === SOLVED && a.status === CONTRA) {
        grid.set(b.grid);
        return SOLVED;
      }
      if (a.status === CONTRA && b.status === CONTRA) return CONTRA;
      let changed = false;
      if (a.status === CONTRA) {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === CONTRA) {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const rr = lineSolve(p, grid, ctx, null, null);
          if (rr !== STUCK) return rr;
        }
      }
      if (changed) moved = true;
    }
  }
  return STUCK;
}

// First unknown cell of the row or column with the fewest unknown cells.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function dfs(
  p: Puzzle,
  grid: Int8Array,
  ctx: Ctx,
  dirtyRows: Uint8Array | null,
  dirtyCols: Uint8Array | null,
): boolean {
  if (ctx.out) return false;
  ctx.nodes++;
  const status = ctx.probe ? probe(p, grid, ctx, dirtyRows, dirtyCols) : lineSolve(p, grid, ctx, dirtyRows, dirtyCols);
  if (status === SOLVED) return true;
  if (status === CONTRA) return false;
  if (ctx.work > ctx.limit) {
    ctx.out = true;
    return false;
  }
  const cell = branchCell(p, grid);
  if (cell < 0) return false;
  const W = p.width;
  const H = p.height;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[((cell / W) | 0) as number] = 1;
    dc[cell % W] = 1;
    if (dfs(p, g, ctx, dr, dc)) {
      grid.set(g);
      return true;
    }
    if (ctx.out) return false;
  }
  return false;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/).map(Number);
  const width = parts[0] as number;
  const height = parts[1] as number;
  const clue = (l: string): Clue =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work budget per puzzle, in line solves. Scales with grid size so the
// whole set stays far inside the 60 s wall on a slower machine, and is a
// fixed count, never a clock reading, so runs are deterministic.
function workLimit(p: Puzzle): number {
  const cells = p.width * p.height;
  return cells <= 2500 ? 30000 + cells * 40 : 20000 + cells * 6;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const ctx: Ctx = {
    work: 0,
    limit: workLimit(puzzle),
    nodes: 0,
    out: false,
    probe: puzzle.width * puzzle.height <= 2500,
    rowBuf: new Int8Array(puzzle.width),
    rowOut: new Int8Array(puzzle.width),
    colBuf: new Int8Array(puzzle.height),
    colOut: new Int8Array(puzzle.height),
  };
  dfs(puzzle, grid, ctx, null, null);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
