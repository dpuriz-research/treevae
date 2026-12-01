#!/usr/bin/env python
"""Render the author's compact hyperparameter-name / value table."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent


def main():
    rows=[
        ('Optimizer','Adam'),('Learning-rate schedule','Cosine'),
        ('Initial / minimum learning rate',r'$0.002\;/\;0.0002$'),
        (r'Adam $\beta_1$ / $\beta_2$ / $\epsilon$',r'$0.9\;/\;0.999\;/\;10^{-8}$'),
        (r'Weight decay $\lambda_{\rm wd}$','0'),(r'Gradient clipping ($L^2$ norm)','5'),
        ('Minibatch size (cMD--4/10; other cMD; HMC)','192; 256; 1,024'),
        ('Epoch cap (cMD; HMC; KL sweeps)','600; 150; 3,000'),
        ('Early-stopping patience (epochs)','60'),('Minimum validation-loss improvement',r'$10^{-4}$'),
        ('Test fraction',r'$0.30$'),('Validation fraction of non-test rows',r'$0.15$'),
        ('Split / training seeds','0--4'),('Cohort / deduplication seeds','42 / 0'),
        ('Hidden width (cMD--4/10; other cMD; HMC)','96; 128; 256'),
        ('Hidden layers (cMD; HMC)','2; 4'),
        ('Gaussian latent dimension (cMD--4/10; other)','12; 16'),
        ('Dirichlet latent dimension (original / beta sweep)','10 / 16'),
        ('Nonneural healthy latent dimension','136'),('Output-covariance low rank','8'),
        ('PLN--Tree transition / recurrent hidden width','64 / 64'),
        (r'Baseline KL weight $\beta$ / warmup epochs','1 / 20'),('Free bits','0'),
        (r'Study-residual weight $\lambda_z$',r'$0,\;0.1,\;1,\;10$'),
        (r'Precision penalty $\lambda_\Omega$',r'$0,\;1,\;10,\;100$'),
        ('MoG components / Vamp pseudo-inputs','10 / 100'),
        (r'High-KL controls $\beta$',r'$1,\;10,\;100,\;1000$'),
        (r'Descending $\beta$: initial weight',r'$100,\;300,\;1000,\;10000$'),
        (r'Descending $\beta$: terminal weight',r'$1,\;2,\;3,\;5,\;10,\;20,\;50,\;100$'),
        ('Initial hold (epochs)','0, 300, 600, 1,000, 1,500'),
        ('Decay (epochs per decade)','50, 100, 200, 400, 600, 800'),
        ('CLR clipping threshold',r'$10^{-6}$'),('Prior draw floor (updated; legacy)','500; 200'),
        ('Posterior draws per row (updated; legacy)','10; 30'),
        ('Posterior row cap per study (updated; legacy)','300; 500'),
    ]
    shared=[('Optimizer','Adam'),('Learning-rate schedule','Cosine'),
        ('Initial learning rate','0.002'),('Minimum learning rate','0.0002'),
        (r'Adam $\beta_1$','0.9'),(r'Adam $\beta_2$','0.999'),(r'Adam $\epsilon$',r'$10^{-8}$'),
        (r'Weight decay $\lambda_{\rm wd}$','0'),(r'Gradient clipping ($L^2$ norm)','5'),
        ('Early-stopping patience (epochs)','60'),('Minimum validation-loss improvement',r'$10^{-4}$'),
        ('Test fraction','0.30'),('Validation fraction of non-test rows','0.15'),
        ('Split / training seeds','0--4'),('Free bits','0')]
    exclude={key for key,_ in shared}|{'Initial / minimum learning rate',r'Adam $\beta_1$ / $\beta_2$ / $\epsilon$'}
    appendix=[row for row in rows if row[0] not in exclude]
    appendix += [('Minimum held-out / validation rows per study','15 / 4'),
        ('Logistic-probe row cap / CV folds / iteration cap','20,000 / 5 / 2,000'),
        ('DM / DTM chains','2'),('DM / DTM iterations / burn-in / thinning','6,000 / 2,000 / 4'),
        ('DM proposal scale / acceptance target','0.5 / 0.4'),
        ('DTM proposal scale / acceptance target','0.3 / 0.3'),
        ('Proposal-adaptation interval (burn-in iterations)','50'),
        ('Legacy LTN iterations / burn-in / thinning','5,000 / 2,000 / 5'),
        ('Corrected LTN iterations / burn-in / thinning','10,000 / 4,000 / 10'),
        (r'LTN chains / fixed precision penalty $\lambda_\Omega$','2 / 10'),
        (r'LTN mean-prior variance','5'),
        (r'Robust PG series terms / tilt threshold','200 / 20')]
    assert len(shared)<=15
    for name,caption,label,display in [
        ('implementation_hyperparameters.tex','Shared VAE training hyperparameters.','tab:implementation-hyperparameters',shared),
        ('appendix_hyperparameters.tex','Additional model, sweep, evaluation and sampler hyperparameters.','tab:additional-hyperparameters',appendix)]:
        lines=[r'\begin{table}[!ht]',r'\centering',r'\footnotesize',r'\setlength{\tabcolsep}{5pt}',
            r'\renewcommand{\arraystretch}{1.05}',r'\caption{'+caption+'}',r'\label{'+label+'}',
            r'\begin{tabular}{@{}lr@{}}',r'\toprule',r'Hyperparameter & Value \\',r'\midrule']
        lines+=[' & '.join(row)+r' \\' for row in display]
        lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
        (ROOT/'overleaf_upload/thesis/thesis_assets'/name).write_text('\n'.join(lines)+'\n')
    print('Wrote',len(shared),'shared and',len(appendix),'appendix name/value rows')


if __name__=='__main__':main()
