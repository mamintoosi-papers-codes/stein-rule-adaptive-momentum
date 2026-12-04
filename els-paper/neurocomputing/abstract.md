**Stein-Rule Shrinkage for Adaptive Momentum in Stochastic Gradient Optimization**

Abstract

Adaptive stochastic-gradient optimizers combine the current mini-batch gradient with an exponential moving average of past gradients. This direction is a shrinkage estimator of the population gradient with a deterministic weight; we determine the weight minimizing conditional quadratic risk. The solution is a positive-part Stein rule, with a constant determined by block dimension and a statistic that standardizes the current gradient by coordinatewise noise variance. A dominance theorem covers heteroscedastic noise, estimated scale matrices, and diagonal loss weights, identifying when nominal or effective dimension governs the admissible constant. We derive an exactly unbiased correction for the finite-iteration bias of the variance estimate constructed from optimizer moments, and clip it at zero. Under elliptically contoured noise, the dominance window contracts by an explicit factor; for multivariate Student-t noise, this factor is one minus twice the reciprocal degrees of freedom. We analyze SR-Adam as a biased stochastic approximation and establish a non-convex convergence bound with a residual determined by the time-averaged squared bias. On shrinkage-active steps, this residual is bounded in terms of the largest coordinatewise noise variance, with inverse-batch-size scaling under the true scale; a lower bound of the same order holds for the clipped plug-in scale. Monte Carlo studies confirm the analytical constants. Across tuned comparisons, SR-Adam wins 49 of 78 paired settings (62.8%), with no ties. This advantage is descriptive rather than uniform, and depends on the regime and step-size protocol.

Keywords: Stein-rule estimation; Shrinkage; Stochastic optimization; Momentum methods; Gradient noise; Neural networks

Authors: Mohammad Arashi, Mahmood Amintoosi  
Corresponding author: Mohammad Arashi, arashi@um.ac.ir
