#!/usr/bin/env python
"""Apply the author's publication policy without adding discussion text."""
from pathlib import Path
import shutil
from research_document_policy import normalize
ROOT=Path(__file__).resolve().parent.parent
ASSETS=ROOT/'overleaf_upload/thesis/thesis_assets'
EXEMPT={'table_3_1.tex','appendix_dataset_comparison.tex','appendix_cohorts.tex'}
for p in ASSETS.rglob('*.tex'):
    if p.name in EXEMPT:continue
    s=p.read_text();updated=normalize(s,p.name)
    if updated!=s:p.write_text(updated)
key=ASSETS/'key_results';key.mkdir(exist_ok=True)
for name in ['decoder_pairs','healthy_unconditional','no_neural_decoder']:
    shutil.copy2(ROOT/'presentation_assets/figures'/(name+'.pdf'),key/(name+'.pdf'))
