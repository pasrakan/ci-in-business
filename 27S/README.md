# Summer 2027: weekly notebooks

One folder per week from Week 3 on, posted before the session. Each week has:

- `weekNN.Rmd`: the notebook, with explanations and R code. Read this one for what the code does.
- `weekNN.html`: the rendered notebook, with all output of part (a) and part (b) as the template you fill in.
- `weekNN.py`: the same steps in Python, code only.

Every notebook has two parts:

- **(a)** code that reproduces the lecture's examples, on the data the slides use;
- **(b)** the exercise for the last 45 minutes, on the course's simulated company dataset. Its code has blanks (`___`) for you to fill, including the variable names: choosing them is part of the exercise. Near the end, each notebook states the true effect, so you can see how close your estimate came.

The company dataset is handed out whole at the first exercise and lives in `../data/kettlecrane/`, with a codebook.

## Before Week 3: set up R or Python

You need only one of the two. Keep the folder structure of the repository, because the notebooks read their data from `../../data/`.

### R

Install R and RStudio, then run this once. It covers all twelve weeks.

```r
install.packages(c(
  "tidyverse", "rmarkdown", "knitr", "sandwich", "lmtest", "scales", "arrow",  # every week, final project
  "MatchIt", "optmatch", "cobalt", "WeightIt",                                 # weeks 4-6
  "sensemakr", "EValue", "rbounds", "sensitivitymv", "DOS2", "mediation",      # week 6
  "fixest", "plm", "lme4", "did", "bacondecomp",                               # weeks 7-8
  "Synth", "tidysynth",                                                        # week 9
  "ivreg", "ivmodel", "ivDiag",                                                # weeks 10-11
  "rdrobust", "rddensity",                                                     # week 12
  "dagitty", "grf", "policytree",                                              # weeks 13-14
  "BiocManager"
))
BiocManager::install(c("graph", "RBGL"))  # needed by pcalg
install.packages("pcalg")                 # week 14
```

Open `weekNN.Rmd` in RStudio and run it chunk by chunk.

### Python

Install [uv](https://docs.astral.sh/uv/) and git, then run this once in the top folder of the repository. It installs the right Python version and every package in `pyproject.toml`.

```sh
uv sync
```

Run a script from its own folder:

```sh
cd 27S/week03
uv run python week03.py
```

The scripts are divided into cells (`# %%`), so in VS Code you can also run them cell by cell. A script run from the top stops with an error at the first blank (`___`) you have not filled in yet.
