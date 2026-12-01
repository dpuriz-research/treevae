#!/usr/bin/env python
"""Author-approved row selection for thesis tables, keyed by LaTeX label.

Each table keeps only rows that support a point the prose can discuss. Rules
drop rows by their leading label cells (None matches anything) and drop whole
cohort blocks by their heading. ``prune`` is called by table_captions.apply, so
every renderer hook and ``python experiments/table_captions.py`` apply it.
It also puts two-line ``prior \\\\ / posterior`` cells back on one line.
"""
from __future__ import annotations

import re

from table_unstack import split_top, stack_lines

#: label -> dict(rows=[lead-cell tuples to drop], blocks=[block headings to drop])
RULES = {
    'tab:dataset-comparison': dict(rows=[(r'\quad source',), ('Metadata columns',)]),
    'tab:sec331-conditioner-grid': dict(rows=[(None, 'MLP')], font=r'\fontsize{7.5}{9}\selectfont'),
    'tab:sec331-covariance-grid': dict(rows=[(None, r'GL $\lambda=10$')]),
    'tab:sec331-loss': dict(rows=[('DM', None), (None, r'$\lambda_z=1$'),
                                  (None, r'$\beta$ constant'), (None, r'$\beta$ sigmoid')],
                            font=r'\fontsize{7}{8.4}\selectfont'),
    'tab:sec331-tailtemp': dict(rows=[(None, r'$0.3/10^{-3}$'), (None, r'$0.5/10^{-2}$')],
                                blocks=['cMD--10', 'Disease']),
    'tab:new-threshold': dict(rows=[('DM', None, None), (None, '1k', r'$10^{-4}$'), (None, '1k', r'$10^{-3}$'),
                                    (None, '1M', r'$10^{-4}$'), (None, '1M', r'$10^{-3}$')]),
    # the single-study comparison uses LifeLinesDeep_2016 only
    'tab:gibbs-vae-three': dict(rows=[('Bayesian DM',)], blocks=[r'AsnicarF\_2021']),
    'tab:single-study-decoders': dict(blocks=[r'AsnicarF\_2021']),
    'tab:gibbs-runtime': dict(rows=[(None, 'DM'), (r'AsnicarF\_2021', None)]),
    # one-line prior / posterior cells need 5 pt type to fit the text width
    'tab:sec331-hetero-grid': dict(font=r'\fontsize{5.5}{6.6}\selectfont'),
    'tab:sec331-prior': dict(font=r'\fontsize{6.5}{7.8}\selectfont'),
    'tab:sec331-amort': dict(font=r'\fontsize{6.5}{7.8}\selectfont'),
}

_HAIR = r'\arrayrulecolor{gray!28}'
_BLOCK = re.compile(r'\\multicolumn\{\d+\}\{(?:@\{\})?l\}\{\\textit\{([^}]*)\}')


def _cells(line):
    s = line.rstrip()
    if '&' not in s or not re.search(r'\\\\(\[[^\]]*\])?\s*$', s):
        return None
    return [c.strip() for c in split_top(re.sub(r'\\\\(\[[^\]]*\])?\s*$', '', s), '&')]


def _matches(cells, rule):
    return len(cells) >= len(rule) and all(r is None or cells[i] == r for i, r in enumerate(rule))


def _one_line(line):
    """'\\shortstack{a\\\\ / b}' cells -> 'a / b'."""
    cells = _cells(line)
    if not cells or r'\shortstack' not in line:
        return line
    out = []
    for c in cells:
        parts = stack_lines(c)
        if parts and len(parts) == 2 and parts[1].startswith('/'):
            out.append(' '.join(parts))                     # prior \\ / posterior -> one line
        elif parts and len(parts) == 2 and parts[1].strip() in ('', r'\strut'):
            out.append(parts[0])                            # label padded to two lines
        else:
            out.append(c)
    return ' & '.join(out) + r' \\'


def _prune_table(tex, rule):
    if rule.get('font'):
        # replace the table's own font command (\tiny or \fontsize{..}{..}\selectfont) and
        # tighten column spacing so one-line prior / posterior cells fit the text width
        begin = tex.find(r'\begin{longtable}')
        if begin >= 0:
            head = tex[:begin]
            head = re.sub(r'\{\\(tiny|scriptsize|footnotesize|small)\b|\{\\fontsize\{[0-9.]+\}\{[0-9.]+\}\\selectfont',
                          lambda m: '{' + rule['font'], head, count=1)
            head = re.sub(r'\\setlength\{\\tabcolsep\}\{[^}]*\}', r'\\setlength{\\tabcolsep}{1.5pt}', head, count=1)
            tex = head + tex[begin:]
    lines = tex.split('\n'); keep = []; skipping = False
    for line in lines:
        s = line.strip()
        m = _BLOCK.search(s)
        if m:
            skipping = m.group(1) in rule.get('blocks', [])
        if s.startswith(r'\end{longtable}') or s.startswith(r'\end{tabular}'):
            skipping = False
        if skipping:
            continue
        cells = _cells(line)
        if cells and any(_matches(cells, r) for r in rule.get('rows', [])):
            continue
        keep.append(line)
    # tidy separators: a gray rule needs data rows on both sides; no doubled \midrule
    out = []
    for i, line in enumerate(keep):
        s = line.strip()
        if s.startswith(_HAIR):
            prev = out[-1] if out else ''
            nxt = next((l for l in keep[i + 1:] if l.strip()), '')
            if not (_cells(prev) and _cells(nxt) and not _BLOCK.search(nxt)):
                continue
        if s == r'\midrule' and out and out[-1].strip() in (r'\midrule', r'\bottomrule'):
            continue
        if s.startswith(r'\bottomrule') and out and out[-1].strip() == r'\midrule':
            out.pop()
        out.append(line)
    return '\n'.join(out)


def prune(tex: str) -> str:
    labels = re.findall(r'\\label\{(tab:[^}]*)\}', tex)
    tex = '\n'.join(_one_line(l) for l in tex.split('\n'))
    for lab in labels:
        if lab in RULES:
            tex = _prune_table(tex, RULES[lab])
    return tex
