"""Shared row style for the thesis results tables.

Every table body gets the root-count grid's look: a thin gray rule between
consecutive data rows, and -- in rows whose cells are multi-line
``\\shortstack`` blocks -- the leading label cells pinned to the top line, so
a label reads against the first metric line instead of floating among the
others. Model blocks keep their own ``\\midrule``. Idempotent: a row already
followed by a rule, or a label already stacked, is left alone.
"""

import re

HAIRLINE = (r"\arrayrulecolor{gray!28}\specialrule{0.25pt}{2.5pt}{2.5pt}"
            r"\arrayrulecolor{black}")
_SKIP = (r"\multicolumn", r"\toprule", r"\midrule", r"\bottomrule", r"\caption",
         r"\end", r"\begin", r"\arrayrule", r"\addlinespace", r"\label", "%")


def _is_row(line: str) -> bool:
    s = line.strip()
    return s.endswith("\\\\") and not s.startswith(_SKIP)


#: One result line's height and depth ("0.0123 / 0.0456": the slash sets both).
_LINE = r"\vphantom{0/}"


def _stack_labels(line: str) -> str:
    if r"\shortstack{" not in line and r"\shortstack[" not in line:
        return line
    body = line.rstrip()[:-2].rstrip()           # drop the row end
    cells = body.split(" & ")
    n_lines = next((c.count("\\\\") + 1 for c in cells if r"\shortstack" in c), 2)
    for i, cell in enumerate(cells):
        if r"\shortstack" in cell:
            break                                # labels end at the first stack
        if cell.strip():
            if n_lines <= 2:
                cells[i] = rf"\shortstack[l]{{{cell.strip()}\\\strut}}"
            else:
                # \shortstack sits on its last line and spaces lines by their
                # own height, so pad with lines the size of a result line.
                cells[i] = (r"\shortstack[l]{" + cell.strip() + _LINE
                            + (r"\\" + _LINE) * (n_lines - 1) + "}")
    return " & ".join(cells) + r" \\"


def style_rows(tex: str) -> str:
    lines = tex.split("\n")
    out, in_body, is_long, seen_top = [], False, False, False
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith(r"\begin{longtable}"):
            in_body, is_long, seen_top = False, True, False
        elif s.startswith(r"\begin{tabular}"):
            in_body, is_long, seen_top = False, False, False
        elif s.startswith(r"\endlastfoot") and is_long:
            in_body = True
        elif s.startswith(r"\toprule"):
            seen_top = True
        elif s.startswith(r"\midrule") and seen_top and not is_long:
            in_body = True                       # plain tabular: after header
        elif s.startswith((r"\end{longtable}", r"\end{tabular}")):
            in_body = False
        if in_body and _is_row(line):
            line = _stack_labels(line)
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            out.append(line)
            if _is_row(nxt):
                out.append(HAIRLINE)
            continue
        out.append(line)
    return "\n".join(out)
