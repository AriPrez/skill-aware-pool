# report

The final report (IEEE conference format, LaTeX). `main.pdf` is the compiled version.

```bash
cd report
latexmk -pdf main.tex
```

- `main.tex`: the report
- `refs.bib`: references
- `proposal.pdf`: our initial project proposal (November 18), for reference
- Figures come from `../figures/` (made by `scripts/13_figures.py`). The report uses `example_table`,
  `advice_compact`, `learning_curve`, `skill_matrix` and `training_loss_curves`; the architecture diagram is drawn
  in TikZ inside `main.tex`.

Every number in the text comes from `results/` and can be checked with `notebooks/3_reproduce_poster.ipynb`.
To upload to Overleaf, zip `report/` together with the five figure PDFs and fix the `\graphicspath` line.
