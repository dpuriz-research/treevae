#!/usr/bin/env python
"""Validate figures, insert them, compile the thesis, and package its source."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs/thesis_latent_20261110'
PROJECT = ROOT / 'overleaf_upload/thesis'
ASSETS = PROJECT / 'thesis_assets'


def main():
    plan = json.loads((OUT / 'figure_plan.json').read_text())
    assert len(plan) == 7
    for case in plan:
        p = ASSETS / case['stem']
        rows = list(csv.DictReader(p.with_suffix('.csv').open()))
        assert len(rows) == 4
        assert {(r['family'], r['space']) for r in rows} == {
            ('DTM', 'u'), ('DTM', 'z'), ('LTN', 'u'), ('LTN', 'z')}
        for row in rows:
            assert all(math.isfinite(float(row[k])) for k in [
                'study_readout_x_chance', 'prior_off_support', 'pc1_var', 'pc2_var'])
            assert 0 <= float(row['prior_off_support']) <= 1
        provenance = json.loads(p.with_suffix('.json').read_text())
        assert provenance['same_counts_studies_and_test_split']
        assert provenance['n_studies'] == 36
        for family, model in zip(['dtm', 'ltn'], provenance['models']):
            checkpoint = ROOT / case[family] / 'best_model.pt'
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == model['checkpoint_sha256']
    subprocess.run([sys.executable, str(ROOT / 'experiments/insert_thesis_latent_figures.py')], check=True)
    source_hash = hashlib.sha256((PROJECT / 'thesis.tex').read_bytes()).hexdigest()
    build = OUT / '_build'
    build.mkdir(exist_ok=True)
    tex = Path('/software/texlive-2023/bin/x86_64-linux')
    env = dict(os.environ, BIBINPUTS=str(PROJECT) + ':', BSTINPUTS=str(PROJECT) + ':')
    for i in range(7):
        with (build / f'pass{i}.stdout').open('w') as f:
            subprocess.run([str(tex / 'pdflatex'), '-interaction=nonstopmode', '-halt-on-error',
                            '-output-directory=' + str(build), 'thesis.tex'],
                           cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT, check=True)
        if i == 0:
            with (build / 'bibtex.stdout').open('w') as f:
                subprocess.run([str(tex / 'bibtex'), 'thesis'], cwd=build, env=env,
                               stdout=f, stderr=subprocess.STDOUT, check=True)
        log = (build / 'thesis.log').read_text()
        if i >= 2 and not any(t in log for t in ['Label(s) may have changed', 'Please rerun', 'Rerun to get']):
            break
    for token in ['undefined references', 'undefined citations', 'LaTeX Error', 'Float too large', 'Overfull \\vbox']:
        assert token not in log, token
    assert hashlib.sha256((PROJECT / 'thesis.tex').read_bytes()).hexdigest() == source_hash, 'Source changed during build; rebuild latest version'
    aux = (build / 'thesis.aux').read_text()
    sections = {key: re.search(r'\\newlabel\{' + re.escape(key) + r'\}\{\{([^}]+)', aux).group(1)
                for key in ['sec:loss', 'sec:prior', 'sec:higher-beta']}
    assert sections == {'sec:loss': '3.3.2', 'sec:prior': '3.3.3', 'sec:higher-beta': '3.3.5'}, sections
    figures = re.findall(r'\\newlabel\{(fig:latent-uz-(?:lambda\d+|prior-[^}@]+|beta-[^}@]+))\}\{\{([^}]+)\}\{([^}]+)', aux)
    assert len(figures) == 7, figures
    destination = PROJECT / 'thesis.pdf'
    temp = destination.with_suffix('.pdf.tmp')
    shutil.copy2(build / 'thesis.pdf', temp)
    temp.replace(destination)
    archive = ROOT / 'overleaf_upload/thesis_with_latent_plots.zip'
    zipped_temp = archive.with_suffix('.zip.tmp')
    files = [p for p in PROJECT.rglob('*') if p.is_file()]
    assert sum(p.stat().st_size for p in files) < 50_000_000
    with zipfile.ZipFile(zipped_temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(PROJECT))
    with zipfile.ZipFile(zipped_temp) as z:
        assert z.testzip() is None
    zipped_temp.replace(archive)
    result = dict(figures_added=7, figures=[dict(label=x[0], number=x[1], page=x[2]) for x in figures],
                  sections=sections, figure_metrics_and_checkpoint_hashes_verified=True,
                  source_sha256=source_hash, pdf_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                  archive=str(archive.relative_to(ROOT)), archive_bytes=archive.stat().st_size,
                  latex_passes=i + 1, no_missing_references_or_citations=True,
                  no_oversized_figures=True)
    (OUT / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
