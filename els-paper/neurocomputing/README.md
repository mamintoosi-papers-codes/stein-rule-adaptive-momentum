# Neurocomputing submission

Manuscript *Stein-Rule Shrinkage for Adaptive Momentum in Stochastic Gradient Optimization*
by Mohammad Arashi and Mahmood Amintoosi, prepared for submission to
[Neurocomputing](https://www.sciencedirect.com/journal/neurocomputing) (Elsevier, `elsarticle`).

## Manuscript

| File | Content |
| --- | --- |
| `manuscript.tex` | Full source (`elsarticle`, 3p, Times, numeric author-year references) |
| `manuscript.pdf` | Compiled manuscript, 40 pages |
| `graphical-abstract.png` | Graphical abstract, printed as page 1 |
| `sample.bib`, `elsarticle-num-names.bst` | Bibliography (61 entries) and style |
| `tab_*.tex`, `*.pdf` | Table sources and the eight figure files used by the manuscript |

The graphical abstract and the highlights are typeset as pages 1 and 2 by
`\elsarticleprelims`; page numbering restarts at 1 on the title page.

## Submission-system items

`Cover-Letter.tex` / `Cover-Letter.pdf`, `Abstract.docx` / `Abstract.txt` / `abstract.md`,
`Title-Page.docx`, `highlights.docx`, `declarationStatement.docx`.

## Build

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript.tex
latexmk -pdf Cover-Letter.tex
```
