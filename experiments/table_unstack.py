#!/usr/bin/env python
"""Turn stacked-metric thesis tables into cohort blocks: one column per metric.

The thesis tables used to put each cohort in a column and stack the metrics
inside every cell (``\\shortstack{BC\\\\richness\\\\F\\\\MMD}``). This rewrites a
finished longtable so that

  * each metric gets its own column, each cell keeping its ``prior / posterior``
    text (bold and interval notation untouched);
  * each former cohort column becomes a block of rows under a shaded cohort
    heading, in the original column order.

It works on the rendered LaTeX, so every renderer can call ``unstack`` just
before writing, and existing table files can be converted in place:

    python experiments/table_unstack.py FILE.tex [FILE.tex ...]

A table without stacked cells is returned unchanged.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

#: Metric order inside a stacked cell, by how many lines the cells have.
METRICS = ('Bray--Curtis', 'Richness RMSE', 'CLR $E_{\rm cov}$', 'MMD$^2$')
LABELS_BY_COUNT = {
    1: ('Value',),
    2: ('Bray--Curtis', 'Richness RMSE'),
    4: METRICS,
    5: ('Bray--Curtis', 'Richness MSE', 'Richness RMSE', 'CLR $E_{\rm cov}$', 'MMD$^2$'),
}

#: Leading labels of covariance reference rows, and the column their value goes in.
FLOOR_LABEL = r'^\$?(?:[DFE]_\{.*(?:ref|cov|train).*|\\textit\{floor\})'

#: Caption wording that described the stacked layout -> the column layout.
CAPTION_FIXES = [
    ('Cells stack BC, richness RMSE, normalized $F$ and CLR-MMD$^2$',
     'Columns give BC, richness RMSE, normalized $F$ and CLR-MMD$^2$'),
    ('Four lines give BC, richness RMSE, normalized $F$ and CLR-MMD$^2$, each prior / posterior',
     'Columns give BC, richness RMSE, normalized $F$ and CLR-MMD$^2$; each cell is prior / posterior'),
    ('(one per line; section~\\ref{sec:evaluation})', '(one column each; section~\\ref{sec:evaluation})'),
    ('one per line; each line is prior generation / posterior reconstruction.',
     'one column each; each cell is prior generation / posterior reconstruction.'),
    ('one per line', 'one column each'),
]


def _group(s: str, i: int) -> int:
    """Index just past the brace group opening at s[i] == '{'."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == '{' and (j == 0 or s[j - 1] != '\\'):
            depth += 1
        elif s[j] == '}' and s[j - 1] != '\\':
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError('unbalanced braces: ' + s[i:i + 60])


def split_top(s: str, sep: str) -> list[str]:
    """Split on ``sep`` outside braces (``&`` cells, or ``\\\\`` lines)."""
    out, depth, start, i = [], 0, 0, 0
    while i < len(s):
        c = s[i]
        if c == '\\' and s.startswith('\\\\', i) and sep == '\\\\' and depth == 0:
            out.append(s[start:i]); i += 2; start = i; continue
        if c == '\\':
            i += 2; continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
        elif c == sep and depth == 0:
            out.append(s[start:i]); start = i + 1
        i += 1
    out.append(s[start:])
    return out


def stack_lines(cell: str) -> list[str] | None:
    """Lines of a ``\\shortstack{...}`` / ``\\shortstack[l]{...}`` cell, else None."""
    cell = cell.strip()
    m = re.match(r'\\shortstack(\[[a-z]\])?\{', cell)
    if not m:
        return None
    end = _group(cell, m.end() - 1)
    body = cell[m.end():end - 1]
    return [x.strip() for x in split_top(body, '\\\\')]


def label_text(cell: str) -> str:
    """A leading label cell as one line (a stacked label keeps its first line)."""
    lines = stack_lines(cell)
    text = lines[0] if lines else cell.strip()
    for junk in (r'\vphantom{0/}', r'\strut'):
        text = text.replace(junk, '')
    return text.strip()


def flat(label: str) -> str:
    """A header label without line breaks (``\\shortstack{Pooled\\\\FiLM}`` -> ``Pooled FiLM``)."""
    lines = stack_lines(label)
    return ' '.join(lines) if lines else label.strip()


def columns(spec: str) -> list[dict]:
    """Column list of a tabular spec: kind ('l'/'c'/...) and the >{\\columncolor{X}} tint."""
    cols, i, tint = [], 0, None
    while i < len(spec):
        c = spec[i]
        if c in '>!@<':
            end = _group(spec, i + 1)
            m = re.search(r'\\columncolor\{([^}]*)\}', spec[i + 1:end]) if c == '>' else None
            if m:
                tint = m.group(1)
            i = end; continue
        if c in 'lcr':
            cols.append(dict(kind=c, tint=tint)); tint = None
        elif c in 'pmb':
            end = _group(spec, i + 1)
            cols.append(dict(kind='l', tint=tint)); tint = None; i = end; continue
        i += 1
    return cols


def _row_cells(line: str) -> list[str] | None:
    """Cells of a table row ending in ``\\\\``, else None."""
    s = line.rstrip()
    if not re.search(r'\\\\(\[[^\]]*\])?\s*$', s) or '&' not in s:
        return None
    s = re.sub(r'\\\\(\[[^\]]*\])?\s*$', '', s)
    return split_top(s, '&')


def unstack(tex: str, metrics=None) -> str:
    """Cohort-block version of ``tex``; unchanged (with a warning) if it cannot be parsed."""
    try:
        return _unstack(tex, metrics)
    except Exception as e:                      # keep renderers and publish jobs running
        print(f'table_unstack: left a table stacked ({type(e).__name__}: {e})', file=sys.stderr)
        return tex


def _unstack(tex: str, metrics=None) -> str:
    begin = re.search(r'\\begin\{longtable\}\{', tex)
    if not begin or r'\shortstack{' not in tex:
        return tex
    spec_end = _group(tex, begin.end() - 1)
    spec = tex[begin.end():spec_end - 1]
    cols = columns(spec)
    lead_n = next(i for i, c in enumerate(cols) if c['kind'] == 'c')
    data_cols = cols[lead_n:]
    lines = tex[spec_end:].split('\n')
    head = next(i for i, l in enumerate(lines) if l.strip() == r'\toprule')
    names = _row_cells(lines[head + 1])
    assert names and len(names) == len(cols), names
    lead_names, groups = names[:lead_n], [flat(n) for n in names[lead_n:]]
    try:
        body0 = next(i for i, l in enumerate(lines) if l.strip() == r'\endlastfoot') + 1
    except StopIteration:
        return tex
    body1 = next(i for i, l in enumerate(lines) if l.strip().startswith(r'\end{longtable}'))
    counts = [len(stack_lines(c)) for l in lines[body0:body1] for c in (_row_cells(l) or [])[lead_n:]
              if stack_lines(c) is not None]
    if not counts:
        return tex
    k = max(counts)
    if metrics is None or len(metrics) != k:
        metrics = LABELS_BY_COUNT.get(k) or tuple(f'Metric {i + 1}' for i in range(k))
    cov_index = next((i for i, m in enumerate(metrics) if 'cov' in m.lower()), k - 1)
    rows = []                                   # ('sep', line) | ('row', lead, [cells per group])
    for line in lines[body0:body1]:
        cells = _row_cells(line)
        if cells is None:
            # Only a full \\midrule (between model families) survives as a light
            # rule; the thin gray rules between stacked rows are dropped.
            if line.strip() == r'\midrule':
                rows.append(('sep', line.strip()))
            continue
        assert len(cells) == len(cols), (len(cells), line[:120])
        lead = [label_text(c) for c in cells[:lead_n]]
        data = []
        floor = bool(re.search(FLOOR_LABEL, lead[0]))
        for c in cells[lead_n:]:
            v = stack_lines(c)
            if floor and v is None:
                # a reference (floor) row holds one covariance value per cohort
                v = [''] * k
                v[cov_index] = c.strip()
                data.append(v); continue
            if v is None:
                v = [c.strip()] + [''] * (k - 1) if c.strip() == '---' else [c.strip()]
            v = (v + ['---'] * k)[:k] if len(v) < k and v != [''] else v
            assert len(v) == k, (v, line[:120])
            data.append(v)
        rows.append(('row', lead, data))
    total = lead_n + k
    tint = next((c['tint'] for c in data_cols if c['tint']), None)
    new_spec = '@{}' + 'l' * lead_n + ' ' + ' '.join(['c'] * k) + '@{}'
    header = [' & '.join(lead_names + list(metrics)) + r' \\']
    out = [r'\toprule', *header, r'\midrule', r'\endfirsthead',
           rf'\multicolumn{{{total}}}{{c}}{{\tablename\ \thetable\ continued}} \\',
           r'\toprule', *header, r'\midrule', r'\endhead',
           rf'\midrule \multicolumn{{{total}}}{{r}}{{\footnotesize continued}} \\',
           r'\endfoot', r'\bottomrule', r'\endlastfoot']
    light = r'\arrayrulecolor{gray!28}\specialrule{0.25pt}{2.5pt}{2.5pt}\arrayrulecolor{black}'
    for g, (label, col) in enumerate(zip(groups, data_cols)):
        if g:
            out.append(r'\midrule')
        if len(groups) > 1:
            shade = rf'\rowcolor{{{col["tint"]}}}' if col['tint'] else ''
            out.append(shade + rf'\multicolumn{{{total}}}{{@{{}}l}}{{\textit{{{label}}}}} \\')
        previous = None
        for r in rows:
            if r[0] == 'sep':
                previous = 'sep'; continue
            if previous == 'sep':
                out.append(light)
            previous = 'row'
            out.append(' & '.join(r[1] + r[2][g]) + r' \\')
    new_lines = lines[:head] + out + lines[body1:]
    result = tex[:begin.end()] + new_spec + '}' + '\n'.join(new_lines)
    # Paired 'prior / posterior' cells with intervals overrun the text width at
    # \scriptsize once four metrics sit side by side: drop such tables to \tiny.
    visible = lambda t: re.sub(r'\\[a-zA-Z]+\{|[{}$]', '', t)
    width = max((sum(len(visible(c)) for c in r[1] + r[2][g]) for r in rows if r[0] == 'row'
                 for g in range(len(groups))), default=0)
    if width > 95:
        head_text = result[:begin.start()]
        cut = head_text.rfind('{\\scriptsize')
        if cut >= 0:
            result = head_text[:cut] + '{\\tiny' + head_text[cut + len('{\\scriptsize'):] + result[begin.start():]
    result = result.replace('% Generated in the original cohort-column / stacked-metric table style.',
                            '% Cohort blocks, one column per metric (table_unstack.py).')
    for old, new in CAPTION_FIXES:
        result = result.replace(old, new)
    if tint is None:
        result = result.replace(r'\rowcolor{None}', '')
    return result


def main(paths):
    for p in map(Path, paths):
        old = p.read_text()
        new = unstack(old)
        if new != old:
            p.write_text(new)
            print('unstacked', p)
        else:
            print('unchanged', p)


if __name__ == '__main__':
    main(sys.argv[1:])
