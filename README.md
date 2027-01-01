# CoLayout: Coordinating Layout Design Agents Through a Shared Design State

Research artifacts for a manuscript submitted to CSCWD 2027.

Yukai Zhou<br>
Department of Industrial Design, Faculty of Design, University of Macau, Macao SAR, China

The repository includes the [36 design briefs](data/briefs.json), [implementation](src/), [analysis plan](runs_v2/ANALYSIS_PLAN.md), and [experiment logs](runs_v2/). The [results summary](runs_v2/results_summary.md) covers eight methods, three seeds, and 864 completed runs on `gpt-4o-mini-2024-07-18`.

## Offline reproduction

The manuscript is maintained separately. You can verify the results from the saved logs without the manuscript, a model API key, or new model calls.

Use Python 3.10 or later and Arial (`arial.ttf`) for the raster text-fit checks. If Arial is installed outside the font search path, run `scripts/analyze_runs_v2.py` with `--font-path` pointing to the font, then run `scripts/reproduce_paper.py --skip-analysis`.

```bash
python -m pip install -e ".[test,paper]"
python scripts/reproduce_paper.py
```

The reproduction script runs the unit tests and replays 432 blackboard traces. It recomputes the summary metrics and brief-clustered bootstrap intervals (20,000 resamples, seed 42) from the saved logs. It then exports the following files to `paper/`:

- Tables I–III in [tables/](paper/tables/)
- [Numerical values for the manuscript](paper/generated_numbers.tex)
- Figures 2 and 3 in [figures/](paper/figures/) as PDF and PNG

To direct the exports to a separate directory, use the command below. The analysis still updates the summary files in `runs_v2/`.

```bash
python scripts/reproduce_paper.py --paper-dir exported_paper
```

---

## Repository Structure

- `data/briefs.json`: 36 structured layout design briefs (`3` domains × `3` difficulties × `4` briefs).
- `src/`:
  - `schema.py`, `detector.py`, `renderer.py`: Shared versioned `LayoutState`, deterministic overlap/overflow/WCAG contrast evaluator, and HTML/PNG renderer.
  - `methods/rules.py`: Shared verbatim `GEOMETRY_RULES`, `STYLE_RULES`, `REVISION_RULES`, and concrete-placeholder output format templates.
  - `methods/`: All 8 evaluated methods—`single_agent.py`, `self_refine.py`, `naive_multi_agent.py`, `single_agent_detector.py`, `single_agent_bb_detector.py`, `sa_twostage_bb_det.py`, `ours_no_detector.py`, `ours_full.py`, plus `blackboard.py` and `arbiter.py`.
  - `run_experiments.py` & `llm_client.py`: Multi-seed runner recording pinned model snapshot, `system_fingerprint`, UTC timestamps, and derived retry seeds.
- `runs_v2/`: Complete 8-method × 36-brief × 3-seed (`864` completed runs + `28` retried failure logs, `0` residual failures; `8,478,768` total tokens) batch executed on `gpt-4o-mini-2024-07-18`, together with the analysis plan (`ANALYSIS_PLAN.md`) and summary outputs (`results_summary.{json,md}`).
- `scripts/`:
  - `reproduce_paper.py`: One-command offline verification and paper artifact generator.
  - `analyze_runs_v2.py`: Full statistical and diagnostic analysis over `runs_v2/`.
  - `export_paper_v2.py`: Generates all LaTeX tables, number macros, Fig. 2, and Fig. 3.
  - `run_batch_v2.py`: Multi-seed batch runner used to produce `runs_v2/`.
- `paper/`: Tables, numerical values, and figures. The architecture diagram and the PGFPlots source for Figure 2 are also included.
- `tests/`: Automated unit test suite (`93` tests).
- `results/`: Preserved read-only historical archive from earlier single-seed runs (not mixed with `runs_v2/`).

---

## Re-Running Live LLM Experiments (Optional)

Set `OPENAI_API_KEY` in your environment (or a local `.env.local` file, excluded by `.gitignore`) and run:

```bash
python scripts/run_batch_v2.py --out-root runs_rerun --model gpt-4o-mini-2024-07-18 --seeds 1,2,3 --workers 6
```

## Metric Conventions

| Metric | Definition |
| --- | --- |
| `OR` | Sum of pairwise foreground intersection areas divided by total foreground area (`z_index >= 1`, excluding cards). |
| `BOR` | Fraction of all elements extending outside `[0, W] × [0, H]`. |
| `CPR` | Fraction of text elements meeting WCAG 2.1 contrast (`>= 4.5`, or `>= 3.0` for `font_size >= 24`). |
| `Pre-CSR` | Binary pass indicator (`OR = 0`, `BOR = 0`, `CPR = 1`) scored *before* Priority Arbiter fallback. |
| `Pre&Fit` | Layout-level joint pass rate requiring both `Pre-CSR = 1` and 100% pre-arbitration raster text-fit. |
| `Hard Fit` | Terminal `arial.ttf` (`1.2×` line height) raster text-fit rate on the 12 hard briefs. |

## License

MIT License.
