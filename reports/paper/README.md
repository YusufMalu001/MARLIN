# MARLIN research paper (LaTeX)

`main.tex` is a formal research-paper rewrite of [`reports/MARLIN_report.md`](../MARLIN_report.md):
same scope, same real numbers, restructured and expanded into standard academic-paper form
(Abstract, Related Work, Method, Experimental Setup, Results, Hypotheses and Verdicts,
Limitations, Ethical Considerations, Future Work, Conclusion, References, Reproducibility
appendix). Every number in it traces to the same `outputs/`/`configs/` files the underlying
report cites — nothing here is new data, only a new presentation of real, already-reproduced
results. `main.pdf` is the compiled, two-column, 11-page output, committed so it can be read
without a LaTeX toolchain.

## Provenance

The LaTeX scaffold (`cvpr.sty`, `preamble.tex`, `ieeenat_fullname.bst`) is the CVPR 2025
conference template from
[google-research/paper-orchestra](https://github.com/google-research/paper-orchestra)
(`templates/cvpr2025/`), copied here unmodified (Apache-2.0 licensed repository), used in its
default **final** (non-anonymous, non-watermarked) mode — this is not an actual CVPR
submission, only a reuse of its two-column layout. PaperOrchestra itself is a multi-agent LLM
pipeline (outline, literature-review, section-writing, and plotting agents) for drafting papers
from raw research logs; it requires its own Gemini/OpenAI API keys and a separate Conda
environment to run, so it was not invoked as a live agent pipeline here. Its one directly
reusable asset without those credentials — the submission-format LaTeX template — is what's
used. Every section's content was written directly from this project's own real report, figures,
and `outputs/` files, respecting this project's own scientific-honesty rules (`CLAUDE.md`): no
number here was generated or refined by an external literature or section-writing agent.

Figures under `figures/` are copies of the real, already-generated plots/screenshots in
[`docs/assets/`](../../docs/assets/) (not regenerated, not re-rendered).

## Build

Requires a LaTeX toolchain (`pdflatex`, `bibtex`). This machine did not have one, so
[TinyTeX](https://yihui.org/tinytex/) (a user-local, no-sudo-required TeX Live distribution) was
installed to `~/.TinyTeX` to compile `main.pdf`. To rebuild from source on a machine with a
toolchain:

```bash
cd reports/paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

(Three `pdflatex` passes plus one `bibtex` pass are required to resolve citations, the
bibliography, and cross-references.) `main.pdf` was built this way and visually checked
page-by-page: 11 pages, two-column, zero LaTeX errors, zero undefined references/citations, and
only one minor (~8pt, about 1/9 inch) overfull-hbox warning inside a table rule that is not
visible in the rendered page.
