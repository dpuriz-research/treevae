"""Build arxiv/thesis.tex (paper layout) from arxiv/_baseline/thesis.tex.

Existing text is copied verbatim by line range from the baseline; only the
edits listed in `fix()` calls change it. New prose (front matter,
introduction, section transitions, conclusion) is written below.
Rerunning is idempotent: the baseline is never modified.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "_baseline" / "thesis.tex").read_text().split("\n")


def L(a, b=None):
    """Baseline lines a..b inclusive (1-indexed) as one string."""
    b = a if b is None else b
    return "\n".join(SRC[a - 1:b])


def fix(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"expected {count}x {old[:60]!r}, found {n}"
    return text.replace(old, new)


out = []
w = out.append

# --------------------------------------------------------------------------
# Preamble
# --------------------------------------------------------------------------
w(r"""\pdfoutput=1
\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\setlength{\emergencystretch}{2em}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{bm}
\usepackage{amsmath,amssymb}
\usepackage{natbib}
\usepackage[table]{xcolor}
\usepackage{hyperref}
\usepackage{placeins}
\usepackage{cleveref}

\newcommand{\code}[1]{\texttt{#1}}
\newcommand{\best}[1]{\textbf{#1}}
\newcommand{\pcov}[1]{#1}
\definecolor{cmdtint}{HTML}{FDF0E3}
\definecolor{hmctint}{HTML}{E8EFFA}
\newcommand{\resultsdir}{thesis_assets/holdout}

\input{thesis_assets/thesis_formatting.tex}

\title{Generative Models of Heterogeneity in Compositional Microbiome Data
and the Batch-Corrected Latent Space}
\author{Daniel Purizhansky\thanks{This article is the author's Master's thesis
in Statistics at the University of Chicago, advised by Li Ma.}\\[2pt]
\normalsize Department of Statistics, University of Chicago}
\date{November 2026}

\begin{document}
\maketitle
""")

# --------------------------------------------------------------------------
# Abstract + keywords (new)
# --------------------------------------------------------------------------
w(r"""\begin{abstract}
Pooling microbiome studies increases sample size but introduces study-level
technical variation that is often confounded with biology. We adapt the
hierarchical latent structure of multi-resolution variational inference (MrVI)
to compositional count data: a shared latent representation $u$ is mapped to a
study-specific representation $z$ by a learned study residual, and $z$
parameterizes a count likelihood. Within this framework we compare six
likelihoods (Dirichlet-multinomial, Dirichlet-tree multinomial (DTM),
logistic-normal, logistic-tree normal (LTN), Poisson log-normal and PLN-Tree)
together with study maps, output covariances, latent priors, latent-deviation
penalties, random-effect amortization and KL schedules, on four
curatedMetagenomicData cohorts and the Human Microbiome Compendium, scoring every
model on held-out samples from each study. Tree-structured likelihoods improve
study-conditioned generation over their flat counterparts, lowering a
Bray--Curtis energy statistic by 43\%, 35\% and 87\% on a pooled cohort of
healthy non-newborn donors, and cross-attention study maps perform best on the larger
cohorts. The simplest tree model, DTM, generates held-out samples about 3.8 times
more faithfully than LTN despite its restricted conditional covariance, whereas
LTN reconstructs held-out samples far more accurately (82\% lower Bray--Curtis).
Neither richer or sample-dependent covariances, alternative priors, nor stronger
KL regularization closes LTN's generation gap, suggesting that how variation is
allocated between the latent space and the likelihood matters more than
covariance flexibility.
\end{abstract}

\noindent\textbf{Keywords:} microbiome; compositional data; generative models; batch effects;
variational autoencoders; Dirichlet-tree multinomial; logistic-tree normal.
""")

# --------------------------------------------------------------------------
# 1 Introduction (new; draws on the thesis motivation and contributions)
# --------------------------------------------------------------------------
w(r"""
\section{Introduction}
\label{ch:intro}

Microbiome compositions are sparse, high-dimensional and overdispersed, with
dependence among taxa that follows the phylogeny, and a single study rarely
contains more than a few hundred samples. Pooling studies is the natural remedy.
curatedMetagenomicData (cMD) \citep{pasolli2017cmd} and the Human Microbiome
Compendium (HMC) \citep{abdill2025hmc} each aggregate dozens to hundreds of
studies, the former profiled by species-level shotgun metagenomics and the
latter by less expensive genus-level 16S rRNA sequencing
\citep{hillmann2018shallow}. Pooling, however, introduces study-level technical
variation (differences in sequencing platform, extraction protocol and
processing pipeline) that a model fit to the combined data will confuse with
biology. Fitting one model per study avoids the problem but gives up the shared
structure that motivated pooling.

Study and biology are not separable in general. A study that is the only source
of a rare disease carries that disease's signal and its own technical signature
in the same samples, and removing all study-associated variation would remove
the disease as well. We do not resolve this identification problem. Instead, we
select cohorts that limit biological heterogeneity across studies, such as
healthy non-newborn donors, and compare them with cohorts that retain it.

Our approach adapts the hierarchical latent structure of multi-resolution
variational inference (MrVI) \citep{boyeau2024mrvi}. Each sample has a shared
latent representation $u$, intended to carry biological variation common to all
studies, and a study-specific representation $z=u+g(u,s)$ obtained by adding a
learned study residual. The decoder maps $z$ to the parameters of a count
likelihood. Because the residual is explicit, a sample can be encoded in $u$ and
decoded under any study, giving a counterfactual representation of how it would
appear in another study, and samples from different studies can be compared or
clustered in a common space.

The framework leaves open which likelihood to use, and the microbiome literature
offers several with very different dependence structures, from the single
dispersion parameter of the Dirichlet-multinomial to the full covariance over
tree splits of the logistic-tree normal. We ask two questions: which modeling
choices best reconstruct held-out samples passed through the encoder, and which
best generate new samples for a given study from the prior. The answers differ.

Our contributions are:
\begin{itemize}
  \item A hierarchical study-residual variational autoencoder for pooled
  compositional count data that accommodates six likelihoods (Dirichlet-multinomial
  (DM), Dirichlet-tree multinomial (DTM), logistic-normal (LN), logistic-tree
  normal (LTN), Poisson log-normal (PLN) and PLN-Tree) behind a common encoder and
  study map.
  \item A controlled comparison on four cMD cohorts and HMC that varies one
  component at a time (likelihood, study map, output covariance, sequencing
  depth, latent prior, latent-deviation penalty, random-effect amortization and
  KL schedule) and scores each model on held-out samples from every study,
  averaged over seeds.
  \item An evaluation that separates within-study generation from the prior from
  sample-conditioned reconstruction, using a Bray--Curtis energy statistic,
  richness error and off-diagonal covariance distance, together with latent-space
  diagnostics of prior--posterior mismatch.
  \item Evidence that the two goals favor different models: tree-structured
  likelihoods improve on flat ones; the simple DTM generates held-out studies far
  more faithfully than LTN despite its restricted conditional covariance, with much
  smaller richness error than PLN-Tree; and LTN and PLN-Tree are the strongest
  reconstructors (\Cref{sec:results-likelihood}).
\end{itemize}

\Cref{ch:background} reviews related work, \Cref{sec:model-framework} describes
the model and evaluation, \Cref{sec:data} the data, and \Cref{sec:experiments} the
experiments. \Cref{sec:discussion,sec:conclusion} discuss the results and
conclude.
""")

# --------------------------------------------------------------------------
# 2 Background (reordered: compositions, batch correction, MrVI, regularization)
# --------------------------------------------------------------------------
w(r"""
\section{Background and Related Work}
\label{ch:background}
\label{ch:related-work}

\subsection{Modeling Microbiome Compositions}""")
w(L(186, 345))
w(r"""
\subsection{Correcting for Batch Effects}""")
w(L(375, 457))
w(r"""
\subsection{Multi-Resolution Variational Inference}
\label{sec:inference}""")
w(L(131, 184))
w(r"""
\subsection{Regularization of High-Dimensional Dependence}""")
w(L(459, 477))

# --------------------------------------------------------------------------
# 3 Model and evaluation
# --------------------------------------------------------------------------
w(r"""
\section{Model and Evaluation}
\label{sec:model-framework}

\subsection{Hierarchical Generative Model}""")
w(fix(L(485, 506), r"varied in section~\ref{sec:prior}", r"varied in \Cref{sec:prior}"))
w(r"""
\subsection{Inference}""")
w(fix(L(507, 529),
      r"replaced by the variational bound described in \Cref{sec:implementation-details}.",
      r"replaced by the variational bound below."))
w(r"""\label{sec:implementation-details}""")
w(L(945, 955))

w(r"""
\subsection{Evaluation}
\label{sec:evaluation}""")
ev = L(533, 626)
ev = fix(ev, L(623, 624), "In order to retain some interpretability from this error statistic, we divide it by the off-diagonal norm of the real covariance matrices,")
ev = fix(ev,
         r"Thus, a generative model that matches the covariance matrix of the original data will have $F_p = 0$ and a zero-off-diagonal generated covariance provides the reference value $F_p = 1$.",
         r"Thus, a generative model that matches the covariance matrix of the original data will have $F_p = 0$ and a zero-off-diagonal generated covariance provides the reference value $F_p = 1$. Several appendix tables report the unscaled distance $D_p$ together with $D_{\mathrm{ref}}$, the value of $D_p$ for a perfect generator at the same sample sizes, which is positive because both covariance matrices are estimated from finite samples.")
ev = fix(ev, "\\begin{enumerate}\n", "")
ev = fix(ev, "    \\item \\textbf{Sample-Conditioned Reconstruction}:  ", "\\paragraph{Sample-Conditioned Reconstruction}\n")
ev = fix(ev, "    \\item \\textbf{Within-Study Generation:} ", "\n\\paragraph{Within-Study Generation}\n")
ev = fix(ev, "    \\item \\textbf{Covariance Fidelity: } ", "\n\\paragraph{Covariance Fidelity}\n")
w(ev)

# --------------------------------------------------------------------------
# 4 Data and experimental setup
# --------------------------------------------------------------------------
w(r"""
\section{Data}
\label{sec:data}

\subsection{Datasets}""")
w(L(347, 372))
w(r"""
\subsection{Cohorts}""")
w(L(646, 671))
w(r"""
\subsection{Training}""")
w(fix(L(956, 957), r"with additional settings in \Cref{app:hyperparameters}.",
      r"with additional settings in \Cref{app:hyperparameters}. All models are trained on the 70\% training split of every study, with a further 15\% of the training rows held out for early stopping."))
w(r"""\FloatBarrier""")

# --------------------------------------------------------------------------
# 5 Experiments and results
# --------------------------------------------------------------------------
w(r"""
\section{Experiments and Results}
\label{sec:experiments}

Each subsection below varies one component of the model and reports its effect
on held-out samples. Unless stated otherwise, models use the multi-head
cross-attention study map (\code{mhattn}), a standard normal prior on $\bm u$,
$\beta=1$ and the plain ELBO.

\subsection{Likelihoods}
\label{sec:architecture}
\label{sec:results-likelihood}""")
w(L(679, 683))
lik1 = fix(L(786), r"\textbf{Results}: We observe", "We observe")
lik1 = fix(lik1, "measured by our Bray-Curtis statistic", "measured by our Bray--Curtis statistic")
w("\n" + lik1 + "\n")
w(L(789) + "\n")
w(L(794, 799))
w(r"""\FloatBarrier

\subsection{Study-Residual Map}
\label{sec:batch-map}""")
w(L(686, 711))
w(r"""
Cross-attention study maps are generally optimal on the larger cohorts for blending batch signal into the $u$ latent space (\Cref{tab:sec331-conditioner-selected}).

\subsection{Output Covariance}""")
w(L(715, 718) + "\n")
w(L(722, 753))
w(r"""
Extensive regularization or rank restrictions are not required on the covariance matrices for the Gaussian models (\Cref{tab:sec331-covariance-grid}), and using a heteroscedastic $z$-dependent covariance matrix worsens prior generation (\Cref{tab:sec331-hetero-grid}).

\subsection{Sequencing Depth and Sparsity}
\label{sec:depth}""")
w(L(755, 767))
w(r"""
For the curatedMetagenomicData cohorts, observed read counts are on the order of millions. Following the fixed-depth approach of \citet{chaussard2025plntree}, we use a default read count depth of $100{,}000$ in all other experiments.
""")
w(L(773, 783))
w("\n" + L(769) + "\n")
w(fix(L(791), r"\textbf{Note: }  A potential clue", "A potential clue"))
w(r"""\FloatBarrier

\subsection{Loss Function}
\label{sec:loss}""")
loss = fix(L(804, 827), r"defined in section~\ref{sec:architecture}", r"defined in \Cref{sec:batch-map}")
loss = fix(loss, r"is defined in \Cref{sec:implementation-details}.", r"is defined in \Cref{sec:implementation-details}.")
w(loss)
w(L(831, 836))
w("\n" + fix(L(839), r"\textbf{Results}: We find", "We find") + "\n")
w(L(841) + "\n")
w(L(843))
w(r"""\FloatBarrier

\subsection{Choice of Prior}
\label{sec:prior}""")
pr = fix(L(848, 870), r"""throughout
section~\ref{sec:architecture}.""", r"""in all other experiments
except \Cref{sec:higher-beta}.""")
pr = fix(pr, r"""We compare the standard normal with three fitted priors. The \textbf{first} is a
diagonal Gaussian with learned mean and variance. The \textbf{second} is a diagonal
mixture with $K=10$ components. The \textbf{third} is a VampPrior""",
         r"""We compare the standard normal with two fitted priors. The \textbf{first} is a diagonal
mixture with $K=10$ components. The \textbf{second} is a VampPrior""")
w(pr)
w(r"""
In addition to these Gaussian priors, we replace the Gaussian latent with a Dirichlet latent of dimension $L=10$, testing a Dirichlet prior with learned concentration and a Dirichlet VampPrior. \Cref{fig:latent-uz-prior-dirichlet} shows the fixed Dirichlet prior with 16 coordinates used in the KL-schedule sweep (\Cref{sec:higher-beta}).
""")
w(fix(L(876), r"\textbf{Results}:  We find", "We find"))
w(L(878))
w(r"""\FloatBarrier

\subsection{Random Effect Amortization}
\label{sec:amort}
Here the deterministic study residual is replaced by a random effect $\bm r_n$ whose mean and variance are amortized over $(\bm u_n,s_n)$:""")
w(fix(L(884, 930), r"in the same way discussed in \Cref{sec:architecture}", r"in the same way discussed in \Cref{sec:batch-map}"))
w("\n" + fix(L(931), r"\textbf{Results: } We find", "We find"))
w(r"""
\subsection{Scaling the KL Penalty}
\label{sec:higher-beta}""")
w(L(936) + "\n")
w(fix(L(938), r"\textbf{Results: }We find", "We find"))
w(L(940))
w(r"""\FloatBarrier

\subsection{Removing the Neural Decoder}""")
w(L(968))
w(L(969, 974))
w(r"""
\subsection{Comparison with Single-Study MCMC}""")
w(L(975))
w(L(979, 982))
w(r"""
\subsection{Computational Cost}
\Cref{tab:training-inference-timing} reports training and generation times on the healthy cohort. DM and DTM train in under a minute, LN, LTN and PLN in about four to five minutes, and PLN-Tree in about 37 minutes.""")
w(L(959))
w(r"""\FloatBarrier""")

# --------------------------------------------------------------------------
# 6 Discussion, 7 Conclusion (new), acknowledgments, availability
# --------------------------------------------------------------------------
w(r"""
\section{Discussion}
\label{sec:discussion}
""")
w(L(964) + "\n")
w(L(966))
w(r"""
\section{Conclusion}
\label{sec:conclusion}

We adapted the hierarchical latent structure of MrVI to pooled compositional
microbiome data and compared six count likelihoods, together with study maps,
priors, penalties and KL schedules, on held-out samples from every study. Three
findings stand out. First, tree structure helps: each tree-structured likelihood
generates held-out studies more faithfully than its flat counterpart. Second, the
best model depends on the task. Under the standard ELBO, DTM generates held-out
studies far more faithfully than LTN in Bray--Curtis dissimilarity, covariance
fidelity and richness, and its richness error is several times smaller than
PLN-Tree's, whereas LTN and PLN-Tree reconstruct held-out samples far more
accurately. Third, LTN's generation gap is not closed by richer or
sample-dependent covariances, alternative priors, latent-deviation penalties or
stronger KL regularization, which points to how variation is divided between the
latent space and the likelihood rather than to covariance flexibility.

In practice, DTM is a sound default when the goal is to generate data for a given
study: it trains in under a minute, has among the smallest richness errors,
keeps its posterior close to the prior and retains visible within-study variation
in the $z$-space. PLN-Tree attains lower Bray--Curtis on three of the five cohorts,
but at a far larger richness error and computational cost. When the goal is to represent
existing samples or decode them under another study, LTN or PLN-Tree is the better
choice, with PLN-Tree at a substantially higher computational cost.

These conclusions have limitations. Study membership is correlated with biology,
so the $u$-space cannot be guaranteed free of study signal, and we cannot yet
attribute each source of variation to a technical or biological cause. Cohorts
with comparable biological variation across studies are difficult to construct.
The latent-space figures show single seeds, the comparison with MCMC samplers
uses one study, and covariance fidelity is measured on relative abundances, which
gives little weight to rare taxa.

Several directions follow. Estimating taxon covariances in centered log-ratio
space would weight low-probability taxa, where the LTN-VAE struggles, more
heavily, and Spearman rank correlation matrices would show how well dependence is
modeled independently of abundance magnitude. Associations between $u$-space
representations and biological metadata shared across studies would test what the
shared space captures. Finally, understanding why LTN models sparsity well under
single-study blocked Gibbs sampling but not within the VAE may point to better
latent parameterizations.

\section*{Acknowledgments}""")
w(L(993))
w(r"""
\section*{Data and Code Availability}
curatedMetagenomicData is available through Bioconductor \citep{pasolli2017cmd},
and the Human Microbiome Compendium is publicly available \citep{abdill2025hmc}.
Code is available from the author on request.

\bibliographystyle{plainnat}
\bibliography{references}

\clearpage
\appendix""")
w(L(997, 1025))
w(r"""\input{thesis_assets/latent_prior_figures_appendix.tex}""")
w(L(1026, 1037))
w(r"""\end{document}""")

text = "\n".join(out) + "\n"


def normalize_paragraphs(text):
    """After a display equation or a list: a capitalized sentence starts a new
    (indented) paragraph; a lowercase continuation ("where", "with") does not."""
    lines = text.split("\n")
    res, in_disp, after = [], False, False   # after: last significant line closed a display/list
    tok = __import__("re").compile(r"\$\$|\\\[|\\\]")
    for line in lines:
        st = line.strip()
        skip = (st == "" or st.startswith(("\\input", "\\label", "\\FloatBarrier", "%")))
        if (not in_disp) and (st.startswith("\\[") or st.startswith("$$")):
            k = len(res)
            while k > 0 and res[k - 1].strip() == "":
                k -= 1
            prev = res[k - 1].strip() if k else ""
            if k < len(res) and prev and not prev.startswith(("\\section", "\\subsection", "\\paragraph", "\\end{figure}", "\\FloatBarrier")):
                del res[k:]          # no blank line directly before a display
        if after and not skip and not in_disp:
            starts_new = bool(__import__("re").match(r"[A-Z]|\\(Cref|citet|textbf)\b", st))
            k = len(res)
            while k > 0 and res[k - 1].strip() == "":
                k -= 1
            has_blank = k < len(res)
            if starts_new and not has_blank and not st.startswith("\\"+"paragraph"):
                res.append("")
            elif not starts_new and has_blank and st[:1].islower():
                del res[k:]
        res.append(line)
        if skip:
            continue
        for m in tok.finditer(line):
            t = m.group(0)
            in_disp = (not in_disp) if t == "$$" else (t == "\\[")
        closes = (not in_disp) and (st.endswith("$$") or st.endswith("\\]"))
        after = closes or st.startswith(("\\end{itemize}", "\\end{enumerate}"))
    return "\n".join(res)


text = normalize_paragraphs(text)
# Typography: hyphenated Bray-Curtis in prose -> en dash.
text = text.replace("Bray-Curtis", "Bray--Curtis")
(ROOT / "thesis.tex").write_text(text)
print("wrote", ROOT / "thesis.tex", len(text.splitlines()), "lines")
