#!/usr/bin/env python
"""Insert DTM reference rows into retained tables without rewriting any results.

Copy all four metric rows from the decoder-comparison table, retaining its
cohort, seed, metric normalization and interval convention. The normalized
RCC renderer independently emits these references when refits finish.
"""
from pathlib import Path
import re
from research_document_policy import caption_spans

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT/'overleaf_upload/thesis/thesis_assets/holdout'


def main():
    reference = [line.split(' & ')[1:] for line in (ASSETS/'sec331_likelihood.tex').read_text().splitlines()
                 if line.startswith('DTM & ')]
    assert len(reference) == 4 and all(len(row) == 5 for row in reference)
    for name, columns, lead in [
        ('sec331_covariance_grid.tex', [0,1,2,3,4], 'DTM & reference & '),
        ('sec331_hetero_status.tex', [0,3,4], 'DTM & beta-binomial & neural reference & '),
    ]:
        path = ASSETS/name; original = path.read_text()
        if 'DTM & ' in original: continue
        rows = []
        for metric in reference:
            values = [re.sub(r'\s*\\\\\s*$', '', metric[j]) for j in columns]
            # Remove source-table bolding: this reference is not one of the
            # covariance arms over which that table's minima are computed.
            values = [re.sub(r'\\best\{([^{}]+)\}', r'\1', value) for value in values]
            if name == 'sec331_covariance_grid.tex':
                # This retained portrait snapshot prints means only.
                values = [re.sub(r'(?<=\d)\([\d.]+\)', '', value) for value in values]
            rows.append(lead+' & '.join(values)+r' \\')
        index = 0; lines = []
        for line in original.splitlines():
            lines.append(line)
            if r'\textit{' in line and line.startswith(r'\multicolumn'):
                lines += [rows[index], r'\midrule']; index += 1
        assert index == 4
        updated = '\n'.join(lines)+'\n'
        a,b,short,body = list(caption_spans(updated))[0]
        caption = body + r' Neural DTM reference rows use the same cohort, split seeds, depth and metric convention as the decoder comparison; DTM has beta-binomial output noise.'
        updated = updated[:a]+r'\caption['+(short or body)+']{'+caption+'}'+updated[b:]
        path.write_text(updated)
        print('Added four metric rows to', name)


if __name__ == '__main__': main()
