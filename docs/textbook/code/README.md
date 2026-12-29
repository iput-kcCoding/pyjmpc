# Scripts of the book

Each script reproduces the figures, tables and numbers of one chapter.

```bash
pip install -e path/to/pyjmpc
export PYTHONPATH=$PWD/code         # from the folder of the book
python code/ch03_prediction.py
python code/ch09_closed_loop.py     # with an argument, such as "poles", only one part runs
```

Some snippets are `# snippet:` blocks that the LaTeX source prints.
`data/` holds the closed loops of the charging study. `studies/fast_charging` in
pyjmpc creates them and needs acados and PyBaMM.

Requirements: Python 3.10 or later, NumPy, SciPy, Matplotlib. A C compiler for
`ch10_embed.py`. The book itself: `latexmk -pdf main.tex`.
