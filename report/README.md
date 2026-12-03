# Term-project report (LaTeX, IEEE two-column)

`report.pdf` is the compiled report. Every number in it is generated from the result files:

```bash
# from the repository root
python report/make_numbers.py                                   # numbers.tex, tab_main.tex, tab_robust.tex
PYTHONPATH=. UGV_TEACHER=tuned UGV_AUG=1 python report/make_figures.py      # fig_paths.pdf, fig_behaviour.pdf, fig_numbers.tex
PYTHONPATH=. UGV_TEACHER=tuned UGV_AUG=1 python report/mpc_on_validation.py # results/final/mpc_validation.csv
cd report && pdflatex report && pdflatex report
```

`IEEEtran.cls` (v1.8b, M. Shell) is included so the report compiles without a full TeX Live.
`report_latex.zip` holds everything needed to compile on Overleaf.
