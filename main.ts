// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// One program, one run: reads every /input/<id>/puzzle.txt and writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line a row).
//
// Method: exact line solving by dynamic programming (forward/backward
// reachability over block placements, with prefix sums so a line solve is
// O(blocks * length)), driven to a fixpoint through a worklist; probing at
// every search node (each unknown cell tried both ways, adopting a whole
// trial grid when the other side contradicts, and keeping every cell both
// trials agree on); depth-first search branching on a single cell — the
// first unknown cell of the line with the fewest unknowns. All budgets
// count work, never the clock, so two executions on one set are
// byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

/** Shared work meter: every line solve costs one unit. */
type Meter = { used: number; limit: number; nodes: number };

const DEBUG = process.env.NONO_DEBUG === '1';

// Scratch tables, reused by every line solve (single-threaded, no re-entry):
// lines are at most 128 cells, clues at most 64 blocks.
const MAXL = 128;
const MAXK = 64;
const pref = new Uint8Array((MAXK + 1) * (MAXL + 1));
const suff = new Uint8Array((MAXK + 1) * (MAXL + 1));
const emptyPref = new Int32Array(MAXL + 1);
const filledPref = new Int32Array(MAXL + 1);
const canEmpty = new Uint8Array(MAXL);
const cover = new Int32Array(MAXL + 1);

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/).map(Number);
  const width = parts[0]!;
  const height = parts[1]!;
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]!));
  return { width, height, rows, cols };
}

/**
 * One exact line solve. `cells` holds the line's current states; `clue` its
 * block lengths. Writes every cell all consistent placements agree on into
 * `out` (only cells that change) and answers true, or false on contradiction.
 * A placement is a choice of start positions for the blocks, separated by at
 * least one empty cell, never covering a known EMPTY and never leaving a known
 * FILLED uncovered.
 */
function solveLine(cells: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = cells.length;
  const k = clue.length;
  const W = L + 1;
  // The scratch tables are reused across calls: clear the region this call
  // uses first. The recurrences never write pref[j][0] (j >= 1) or
  // suff[j][L] (j < k) — those cells must read 0 (no blocks fit in an empty
  // stretch), and a stale 1 left by an earlier line of another length would
  // make the DP claim placements fit that do not, so no cell is ever forced.
  pref.fill(0, 0, (k + 1) * W);
  suff.fill(0, 0, (k + 1) * W);
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i <= L; i++) {
    emptyPref[i + 1] = emptyPref[i]! + (i < L && cells[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i]! + (i < L && cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyPref[b]! - emptyPref[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledPref[b]! - filledPref[a]! === 0;
  // pref[j * W + i]: blocks 0..j-1 fit inside cells [0, i).
  for (let i = 0; i <= L; i++) pref[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = pref[j * W + i - 1] === 1 && cells[i - 1] !== FILLED ? 1 : 0;
      if (ok === 0) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = pref[s] === 1 ? 1 : 0;
          else if (s >= 1 && cells[s - 1] !== FILLED) ok = pref[(j - 1) * W + s - 1] === 1 ? 1 : 0;
        }
      }
      pref[j * W + i] = ok;
    }
  }
  if (pref[k * W + L] !== 1) return false;
  // suff[j * W + i]: blocks j..k-1 fit inside cells [i, L).
  for (let i = 0; i <= L; i++) suff[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = suff[j * W + i + 1] === 1 && cells[i] !== FILLED ? 1 : 0;
      if (ok === 0) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = suff[k * W + e] === 1 ? 1 : 0;
          else if (e < L && cells[e] !== FILLED) ok = suff[(j + 1) * W + e + 1] === 1 ? 1 : 0;
        }
      }
      suff[j * W + i] = ok;
    }
  }
  // A cell can be empty iff some split of the blocks around it fits.
  for (let c = 0; c < L; c++) {
    if (cells[c] === FILLED) { canEmpty[c] = 0; continue; }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (pref[j * W + c] === 1 && suff[j * W + c + 1] === 1) { e = 1; break; }
    }
    canEmpty[c] = e;
  }
  // A cell is covered by a placement iff some block can start so it spans it.
  cover.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? pref[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && pref[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? suff[k * W + e] === 1 : e < L && cells[e] !== FILLED && suff[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      cover[s]!++;
      cover[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c]!;
    if (cells[c] !== UNKNOWN) continue;
    if (run > 0 && canEmpty[c] === 0) out[c] = FILLED;
    else if (run === 0 && canEmpty[c] === 1) out[c] = EMPTY;
  }
  return true;
}

/** Copy one grid line into `buf` (row y or column x), solve it, write back.
 * Changed cell indices are appended to `changedCells` when given. */
function solveGridLine(p: Puzzle, grid: Int8Array, isRow: boolean, idx: number, buf: Int8Array, out: Int8Array, meter: Meter, changedCells?: number[]): number {
  const n = isRow ? p.width : p.height;
  // A line with no unknown cell is already settled: nothing to learn from a
  // DP solve — but it still must be checked, because a trial assignment or
  // a crossing line may have completed it against its clue. Skipping the
  // check would hide contradictions from probing (and probing would then
  // adopt a contradictory trial's grid). The check is a plain scan.
  let unknown = 0;
  for (let i = 0; i < n; i++) if (grid[isRow ? idx * p.width + i : i * p.width + idx] === UNKNOWN) { unknown++; break; }
  if (unknown === 0) {
    const clue = isRow ? p.rows[idx]! : p.cols[idx]!;
    let run = 0;
    let b = 0;
    for (let i = 0; i < n; i++) {
      const v = grid[isRow ? idx * p.width + i : i * p.width + idx]!;
      if (v === FILLED) run++;
      else if (run > 0) {
        if (b >= clue.length || clue[b] !== run) return -1;
        b++;
        run = 0;
      }
    }
    if (run > 0) {
      if (b >= clue.length || clue[b] !== run) return -1;
      b++;
    }
    return b === clue.length ? 0 : -1;
  }
  if (meter.used >= meter.limit) return -2;
  meter.used++;
  const clue = isRow ? p.rows[idx]! : p.cols[idx]!;
  for (let i = 0; i < n; i++) buf[i] = grid[isRow ? idx * p.width + i : i * p.width + idx]!;
  out.fill(UNKNOWN);
  const ok = solveLine(buf.subarray(0, n), clue, out.subarray(0, n));
  if (!ok) return -1;
  let changed = 0;
  for (let i = 0; i < n; i++) {
    if (out[i] !== UNKNOWN && buf[i] === UNKNOWN) {
      const cell = isRow ? idx * p.width + i : i * p.width + idx;
      grid[cell] = out[i]!;
      if (changedCells !== undefined) changedCells.push(cell);
      changed++;
    }
  }
  return changed;
}

/**
 * Propagate line solving over the grid through a worklist: a line is
 * re-solved only when a crossing line changed one of its cells. `seeds` are
 * the lines to start from (all of them when omitted: a fresh propagation).
 * Answers 'solved' | 'stuck' | 'contradiction' | 'budget'.
 */
function propagate(p: Puzzle, grid: Int8Array, meter: Meter, seeds?: number[], changedCells?: number[]): string {
  const total = p.width + p.height;
  const queue: number[] = [];
  const inQueue = new Uint8Array(total);
  const start = seeds ?? Array.from({ length: total }, (_, i) => i);
  for (const i of start) { queue.push(i); inQueue[i] = 1; }
  const buf = new Int8Array(Math.max(p.width, p.height));
  const out = new Int8Array(Math.max(p.width, p.height));
  let head = 0;
  while (head < queue.length) {
    const line = queue[head++]!;
    inQueue[line] = 0;
    const isRow = line < p.height;
    const idx = isRow ? line : line - p.height;
    const r = solveGridLine(p, grid, isRow, idx, buf, out, meter, changedCells);
    if (r === -2) return 'budget';
    if (r === -1) return 'contradiction';
    if (r > 0) {
      const n = isRow ? p.width : p.height;
      for (let i = 0; i < n; i++) {
        if (out[i] !== UNKNOWN) {
          const cross = isRow ? p.height + i : i;
          if (inQueue[cross] === 0) { queue.push(cross); inQueue[cross] = 1; }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  // No unknown cell left: the grid is solved only if every clue holds.
  // (A line skipped as fully determined could still break its clue, so the
  // check must run here rather than trusting the absence of unknowns.)
  return gridSatisfies(p, grid) ? 'solved' : 'contradiction';
}

/** One trial: the grid with `cell` set to `value`, propagated from its lines. */
function trial(p: Puzzle, grid: Int8Array, cell: number, value: number, meter: Meter): { grid: Int8Array; status: string; changed: number[] } {
  const g = grid.slice();
  g[cell] = value;
  const y = Math.floor(cell / p.width);
  const x = cell % p.width;
  const changed: number[] = [cell];
  const status = propagate(p, g, meter, [y, p.height + x], changed);
  return { grid: g, status, changed };
}

/**
 * Probing, in place: line solving to a fixpoint, then every unknown cell
 * tried filled and empty. A value whose trial contradicts is ruled out and
 * the whole other trial's grid is adopted (every cell it settled is forced);
 * when neither trial contradicts, every cell both trials agree on is kept.
 * Repeats until a full pass moves nothing. `nodeBudget` caps the work this
 * one call may spend: hitting it just ends probing early and the search
 * branches instead. Answers 'solved' | 'stuck' | 'contradiction' | 'budget'.
 * `grid` may be replaced by a solved trial grid.
 */
function probe(p: Puzzle, grid: Int8Array, meter: Meter, nodeBudget: number): { status: string; grid: Int8Array } {
  const start = meter.used;
  const overNode = (): boolean => meter.used - start >= nodeBudget;
  let status = propagate(p, grid, meter);
  if (status !== 'stuck') return { status, grid };
  let trials = 0;
  let passes = 0;
  for (let pass = 0; pass < 40; pass++) {
    passes = pass + 1;
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (meter.used >= meter.limit) return { status: 'budget', grid };
      if (overNode()) return { status: 'stuck', grid };
      trials++;
      const a = trial(p, grid, cell, FILLED, meter);
      if (a.status === 'solved') return { status: 'solved', grid: a.grid };
      if (meter.used >= meter.limit) return { status: 'budget', grid };
      if (overNode()) return { status: 'stuck', grid };
      const b = trial(p, grid, cell, EMPTY, meter);
      if (b.status === 'solved' && a.status === 'contradiction') return { status: 'solved', grid: b.grid };
      if (meter.used >= meter.limit) return { status: 'budget', grid };
      if (overNode()) return { status: 'stuck', grid };
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', grid };
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
        continue;
      }
      // Neither side contradicts: keep what both trials agree on. Only the
      // cells either trial settled can newly agree, so scan those alone
      // instead of the whole grid.
      let changed = false;
      const seen = new Set<number>();
      for (const i of a.changed) seen.add(i);
      for (const i of b.changed) seen.add(i);
      for (const i of seen) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i]!;
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        status = propagate(p, grid, meter);
        if (status !== 'stuck') return { status, grid };
      }
    }
    if (!moved) {
      if (DEBUG) {
        let unk = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
        console.error(`  probe: passes=${passes} trials=${trials} work=${meter.used - start} unknownLeft=${unk}`);
      }
      return { status: 'stuck', grid };
    }
  }
  if (DEBUG) console.error(`  probe: passes=${passes} trials=${trials} work=${meter.used - start} (pass cap)`);
  return { status: 'stuck', grid };
}

/** The branch cell: the first unknown cell of the line with the fewest unknowns. */
function branchCell(p: Puzzle, grid: Int8Array): number {
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < p.height; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < p.width; x++) {
      if (grid[y * p.width + x] === UNKNOWN) { n++; if (first < 0) first = y * p.width + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < p.width; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < p.height; y++) {
      if (grid[y * p.width + x] === UNKNOWN) { n++; if (first < 0) first = y * p.width + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

/** Depth-first search; probing runs to completion at every node (capping it
 * mid-pass only repeats the same trials at the next node). The per-instance
 * work budget is the backstop. */
function search(p: Puzzle, grid: Int8Array, meter: Meter, depth: number): Int8Array | null {
  meter.nodes++;
  const settled = probe(p, grid, meter, Infinity);
  if (settled.status === 'solved') return settled.grid;
  if (settled.status !== 'stuck') return null;
  const cell = branchCell(p, settled.grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const next = settled.grid.slice();
    next[cell] = v;
    const found = search(p, next, meter, depth + 1);
    if (found !== null) return found;
    if (meter.used >= meter.limit) return null;
  }
  return null;
}

/** Recompute a grid's clues and check them against the puzzle. */
function gridSatisfies(p: Puzzle, grid: Int8Array): boolean {
  const clueOf = (cells: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    const line: number[] = [];
    for (let x = 0; x < p.width; x++) line.push(grid[y * p.width + x]!);
    if (!same(clueOf(line), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.width; x++) {
    const line: number[] = [];
    for (let y = 0; y < p.height; y++) line.push(grid[y * p.width + x]!);
    if (!same(clueOf(line), p.cols[x]!)) return false;
  }
  return true;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let line = '';
    for (let x = 0; x < p.width; x++) line += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
if (process.env.NONO_SELFTEST === '2') {
  // Per-line solveLine output on the initial all-unknown grid (i005).
  const p = readPuzzle(readFileSync(join(INPUT, 'i005', 'puzzle.txt'), 'utf8'));
  const buf = new Int8Array(Math.max(p.width, p.height));
  const out = new Int8Array(Math.max(p.width, p.height));
  for (let y = 0; y < p.height; y++) {
    buf.fill(UNKNOWN);
    out.fill(UNKNOWN);
    const ok = solveLine(buf.subarray(0, p.width), p.rows[y]!, out.subarray(0, p.width));
    const changed: string[] = [];
    for (let i = 0; i < p.width; i++) if (out[i] !== UNKNOWN) changed.push(`${i}:${out[i] === FILLED ? '#' : '.'}`);
    if (changed.length > 0) console.error(`row ${y} ok=${ok} ${changed.join(' ')}`);
  }
  for (let x = 0; x < p.width; x++) {
    buf.fill(UNKNOWN);
    out.fill(UNKNOWN);
    const ok = solveLine(buf.subarray(0, p.height), p.cols[x]!, out.subarray(0, p.height));
    const changed: string[] = [];
    for (let i = 0; i < p.height; i++) if (out[i] !== UNKNOWN) changed.push(`${i}:${out[i] === FILLED ? '#' : '.'}`);
    if (changed.length > 0) console.error(`col ${x} ok=${ok} ${changed.join(' ')}`);
  }
  process.exit(0);
}
if (process.env.NONO_SELFTEST === '1') {
  // One trial on the initial grid, for comparison with the kit reference.
  const p = readPuzzle(readFileSync(join(INPUT, 'i005', 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(p.width * p.height);
  const m: Meter = { used: 0, limit: 1000000, nodes: 0 };
  const s0 = propagate(p, grid, m);
  let unk0 = 0;
  for (const v of grid) if (v === UNKNOWN) unk0++;
  console.error(`initial propagate: status=${s0} work=${m.used} unknown=${unk0}`);
  const t = trial(p, grid, 0, FILLED, m);
  let unk = 0;
  for (const v of t.grid) if (v === UNKNOWN) unk++;
  console.error(`trial cell0=FILLED: status=${t.status} work=${m.used} unknown=${unk}`);
  process.exit(0);
}
// One work budget per instance, so a single hard puzzle can never starve
// the rest of the set; the whole set stays well inside the 60 s wall.
for (const id of readdirSync(INPUT).sort()) {
  const meter: Meter = { used: 0, limit: 250000, nodes: 0 };
  const puzzle = readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const solved = search(puzzle, grid, meter, 0);
  const answer = solved !== null && gridSatisfies(puzzle, solved) ? solved : grid;
  if (DEBUG) console.error(`${id}: ${solved !== null ? 'SOLVED' : 'unsolved'} nodes=${meter.nodes} work=${meter.used}`);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, answer));
}
