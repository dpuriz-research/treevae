"""Author's reduced experimental scope; existing artifacts are never removed."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
POLICY=ROOT/'outputs/thesis_completion_20261110/scope_policy.json'


def exclusion(cfg,tags=''):
    prior=str(cfg.get('u_prior','standard')).lower()
    if 'vamp' in prior:return 'No additional Vamp fits or covariance sweeps; retain existing results'
    if cfg.get('model') in ('pln_tree','plntree'):
        name=Path(cfg['out_dir']).name
        # Main comparison and the lambda_z loss results explicitly named in
        # the author's paragraph are retained. Other completed results stay.
        if 'main' in tags.split(','):return None
        if 'loss' in tags.split(',') and (name.endswith('_base') or '_mrvi' in name):return None
        return 'PLN-Tree retained only for main comparison, runtime and explicit lambda_z results'
    return None


def should_skip_run(run):
    if not POLICY.exists():return None
    data=json.loads(POLICY.read_text())
    return data.get('excluded_runs',{}).get(str(run))


def covariance_excluded(run):
    """Compatible scores already on disk remain usable; this controls new work."""
    return should_skip_run(run)
