#!/usr/bin/env python
"""Re-pin new_threshold.tex after the fixed 1k/100k-read rows were added (2026-11-09).

The editorial audit (ai_prose_removal_audit.json) pins the body of every new
numerical table by SHA-256. Adding the depth_lo rows changes that body by
design, so this script checks that the change is ONLY an addition -- every row
of the previous table is still present, unchanged and in the same order -- and
that every other pinned table is unchanged, then records the new hash together
with the old one and the reason.

    python experiments/repin_threshold_table.py --previous <old new_threshold.tex>
"""
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'overleaf_upload/thesis/thesis_assets'
AUDIT = ROOT / 'outputs/thesis_supplements/data/ai_prose_removal_audit.json'


def body(text):
    return text.split(r'\endlastfoot', 1)[1]


def rows(text):
    return [line for line in body(text).splitlines() if line.endswith(r' \\')]


ap = argparse.ArgumentParser(); ap.add_argument('--previous', type=Path, required=True)
a = ap.parse_args()
audit = json.loads(AUDIT.read_text())
old_text, new_text = a.previous.read_text(), (ASSETS / 'new_threshold.tex').read_text()
old_sha = hashlib.sha256(body(old_text).encode()).hexdigest()
assert old_sha == audit['numeric_table_sha256']['new_threshold.tex'], 'previous table is not the pinned one'
old_rows, new_rows = rows(old_text), rows(new_text)
it = iter(new_rows)
assert all(any(o == n for n in it) for o in old_rows), 'a previous row changed or moved'
assert len(new_rows) == 6 * 6 * 6 and len(old_rows) == 4 * 6 * 6, (len(old_rows), len(new_rows))
for name, digest in audit['numeric_table_sha256'].items():
    if name != 'new_threshold.tex':
        assert hashlib.sha256(body((ASSETS / name).read_text()).encode()).hexdigest() == digest, name
new_sha = hashlib.sha256(body(new_text).encode()).hexdigest()
audit['numeric_table_sha256']['new_threshold.tex'] = new_sha
audit.setdefault('numeric_table_updates', []).append(dict(
    file='new_threshold.tex', date_utc=datetime.now(timezone.utc).isoformat(),
    reason='added fixed 1k and 100k read depths (experiments/gen_depth_lo.py, six decoders x four cMD '
           'cohorts x five seeds, scored at no cutoff and the five probability cutoffs)',
    previous_sha256=old_sha, sha256=new_sha, rows_before=len(old_rows), rows_after=len(new_rows),
    previous_rows_preserved_in_order=True))
AUDIT.write_text(json.dumps(audit, indent=2) + '\n')
print(f'repinned new_threshold.tex: {len(old_rows)} -> {len(new_rows)} rows, previous rows preserved; '
      f'{len(audit["numeric_table_sha256"]) - 1} other pinned tables unchanged')
