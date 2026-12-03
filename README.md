# Nonogram Solver

A from-scratch nonogram solver for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202).

## How it works

- **Exact line solver** — a forward/backward DP over block placements
  (prefix-sum reachability, reusable scratch tables) finds every cell all
  consistent placements agree on.
- **Propagation** — rows and columns are re-solved from a worklist until a
  fixpoint; fully settled lines get a cheap clue-verification scan so a
  contradictory trial is never mistaken for a solution.
- **Probing** — at each search node every unknown cell is tried filled and
  empty; a contradicting trial rules its value out and the whole other
  trial's grid is adopted, and cells both trials agree on are kept.
- **Search** — depth-first branching on a single cell of the most
  constrained line, FILLED then EMPTY, with a fixed per-instance work
  budget (250,000 line solves). Budgets are counted in work, never in
  wall-clock time, so two runs are byte-identical.

## Results (kit practice set)

| | mine | baseline line-guess 1.0.0 |
|---|---|---|
| practice | 600,000 | 200,000 |
| fresh set A | 700,000 | 400,000 |
| fresh set B | 600,000 | 300,000 |
| fresh set C | 500,000 | 400,000 |

Whole set runs in ~30–36 s (limit 60 s), deterministic.

Run: `node main.ts` with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
(defaults `/input` and `/output`). Node 22, no dependencies, no network.
