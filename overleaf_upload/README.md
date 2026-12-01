# Separate Overleaf projects

- `thesis/`: thesis source, bibliography, figures, tables, PDF, and losslessly compressed score supplements. Set `thesis.tex` as the main file; use pdfLaTeX and BibTeX.
- `presentation/`: presentation source, figures, plotting data, and PDF. Set `presentation.tex` as the main file; use pdfLaTeX.

Upload the folders as separate projects. Each folder, each ZIP, and the combined
sync directory are checked against a 50,000,000-byte limit. The root size report
is `package_sizes.json`. No thesis prose or result-table contents changed for this split.
