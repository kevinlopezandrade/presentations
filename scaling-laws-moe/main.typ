#import "@preview/touying:0.6.2": *
#import themes.simple: *

#show: simple-theme.with(aspect-ratio: "16-9")
#set text(size: 20pt)

#title-slide[
  == Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models
  #v(2em)

  Changxin Tian et al. #footnote[Ling Team, Ant Group, ICLR 2026] #h(1em)

  #text(size: 0.7em)[
    Tufa Labs, Lab Meeting

    March 9
  ]
]

== Beyond Dense Scaling Laws
=== Dense
- Given a fixed FLOPS budget $C$ how to pick $M:="FLOPS/Token"$ and $D:="Tokens"$.
- Predict $cal(L)(C)$.

=== MoE
- We have more knobs. *Activation Ratio,  Granularity, Sharing Ratio*
- $A:= (E_(a) + E_(s)) / (E + E_s)$, $G:= 2 d_("model") / d_("expert")$, $S:= E_s / (E_a + E_s)$

=== Goal
Given a fixed FLOPS budget $C$ how to pick a MoE configuration that achieves the highest *Efficient Leverage*.

=== Focus Today
How they did it and the model they produced *Ling-mini-beta*.

== Efficient Leverage
#slide[
"How much dense compute is required to match the same $cal(L)$ in the MoE"#footnote[They assume there exits $L(C)$.]
  #columns(2)[
    #image("figures/el.png", width: 85%)
    #colbreak()
    Given $C_("MoE")$ we can we can solve for $C_("Dense")$ by matching minimal achievable loss:
    $ cal(L)_(cal(X)_("Dense"))(C_("Dense")) = cal(L)_(cal(X)_("MoE"))(C_("MoE")) $ 
    hence:

    $ E L(cal(X)_("MoE") | cal(X)_("Dense"); C_("MoE")) =  (cal(L)_(cal(X)_("Dense"))^(-1)(cal(L)_(cal(X)_("MoE"))(C_("MoE")))) / C_("MoE") $


  ]
]

= Takeway from the Definition of EL
We can compute $E L$ from fitted laws at target budget $C$.

In the paper they assume $cal(L)(C) = alpha C^(-beta)$.

= Methodology
Ensure fair architectural comparisons #footnote[For both MoE and Dense Families].

1. Scaling Laws for the optimal hyperparams given budget $C$.
2. Scaling Laws for compute-optimal training given budget $C$.


== Training Runs
Grid over $(eta, B, M_j)$ where each M_j differs by $(d_("model"), d_("ffn"), d_("expert"), n_("layer"))$. For a fixed MoE Config $(E=64, A=7.8, G=2)$.

Use Chinchilla Approach 1.
#image("figures/chinchilla.png", width: 100%)

== Hyperparam Scaling Law #footnote[Using Chinchilla Approach 1. 64 Experts. $A=7.8$, $G=2$]
#align(center)[
#image("figures/hyperparam-law.png", width: 81%)
]
===  Validation
#image("figures/hyperparam-val.png", width: 100%)

== Scaling laws for MoE Optimal Model-Data Allocation
#image("figures/m-d-laws.png", width: 100%)



= Efficiency Leverage

== Overview
For computing EL given $C_("MoE")$, and fitted law for $cal(L)(C_("Dense"))$.
#pause
=== 1. Optimal Hyperparams
Obtain $eta^(*)(C_("MoE"))$ and $B^(*)(C_("MoE"))$ from the fitted law.
#pause
=== 2. Optimal Model-Data Allocation
Obtain $M^(*)(C_("MoE"))$ and $D^(*)(C_("MoE"))$ from the fitted law.
#pause
=== 3. IsoFLOPS for the Knobs
Grid training runs over $C_("MoE")$, and parameter of interest $P$, holding $M^(*)$, $eta^(*)$, $B^(*)$ and ${A, G, S} without {P}$ fixed.
#pause
=== 4. Fit Power Laws
$cal(L)(C; P) = alpha * C^(-beta)$.
And for each $cal(L)(C_("MoE"); P)$ solve for $C_("Dense")$ and compute $E L$.

== Optimal Expert Activation Ratio
$A^("opt") = op("argmax", limits: #true)_(A) cal(L)(A; C, M, G, S)$. Fix $M$, $G$, $S$, $E_a = 2$ and $arrow.t E$ from 2 to 256.
#align(center)[#image("figures/activation-law.png", width: 87%)]

== Optimal Granularity of Experts 
$G^("opt") = op("argmax", limits: #true)_(G) cal(L)(G; C, M, A, S)$. Fix $M$, $A$, $S$, and create spectrum of coarse-grained (fewer, larger experts) to fine-grained (more, smaller experts).
#align(center)[#image("figures/g-laws.png", width: 75%)]

== Optimal Shared Expert Ratio
$S^("opt") = op("argmax", limits: #true)_(S) cal(L)(S; C, M, G, A)$. Fix $M$, $A$, $G$, $(E_a + E_s)$ and vary $S$ by substituting routed
experts $E_a$ with shared experts $E_s$.
#align(center)[#image("figures/s-laws.png", width: 78%)]

= Recap
*Goal: Predict EL given A, G, C, S*

== Separable Scaling Laws for Efficiency Leverage 
#align(center)[#image("figures/fixed-el-laws.png", width: 90%)]


== Joint Scaling Law for Efficiency Leverage
$ E L (A, G, C) = hat(A)^(alpha + gamma  log(G)^(2) + beta  log(G))$ where $alpha = a + d log(C)$.
#align(center)[#image("figures/joint-law.png", width: 80%)]

== Training Dynamics
Predict EL over a grid, and train a model. 7x Efficient Leverage at *17.5B* active only *0.8B*.
#columns(2)[
  #image("figures/grid-el.png", width: 100%)
  #colbreak()
  #image("figures/dynamics.png", width: 100%)
]
== Evaluation Benchmarks 
#align(center)[#image("figures/benchmarks.png", width: 72%)]


== Conclusions and Observations

Taditional laws predict "what" the loss will be, their formulation
explains "how much better" an MoE architecture is. 


=== Can we aim for similar studies at Tufa ? 

- 300 models up to 28B parameters
- 680,000 H800 GPU-hours $approx$ 134,504 GB200 hours.
- 41.2 days for the preliminary experiments.
- 22.9 days for the main scaling experiments
- 13.7 days for the final validation runs.

*Approx 10-11 weeks in 2 NVL72 GB200 !*






// *Goal*: $(A^("opt"), G^("opt"), S^("opt")) = op("argmax", limits: #true)_((A, G, S) in cal(X)_("MoE")) E L(cal(X)_("MoE") | cal(X)_("Dense"); C)$
