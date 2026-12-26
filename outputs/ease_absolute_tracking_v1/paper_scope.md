# Paper scope · Tracking under unexpected kinematic changes

## Proposed title

How History Length and Regularization Change the Ranking of Learned and Analytical Robot Motion Estimators

## Draft abstract

We study whether a frozen neural estimator improves tracking when the response of an unfamiliar manipulator changes during motion. A common controller converts online estimates of joint-to-tool motion into commands. In a prospective evaluation on 40 simulated six-joint arms from 20 held-out axis layouts, we vary the changed joint across 480 paired trials. The learned estimator reduces mean post-change tracking error from 10.24 to 8.30 mm compared with an online ridge fit to joint and tool positions. It also improves on an analytical solve using the same displacement statistics by 0.53 mm. Selecting the analytical estimator on a separate development cohort reverses the ordering. A regularized fit to the last 12 measured displacements achieves 7.02 mm, improving on the learned estimator by 1.28 mm (95% family-bootstrap interval 1.01 to 1.54). In a secondary factorial comparison, shortening the history increases error under weak regularization and reduces it under stronger regularization. The selected analytical estimator also has lower error in undisturbed trials. These results show that comparator design can reverse conclusions about learned motion estimation, and that absolute tracking accuracy and resistance to disturbance warrant separate evaluation.

## Recommended stopping point

The simulation comparison supports a focused empirical paper now. For a stronger cross-embodiment claim, freeze both estimators and repeat the absolute-error comparison once on an independent suite with a different joint count or independently sourced robot models. For a claim about adaptation to changes specifically, prespecify error added by the disturbance and include paired unchanged trials. Use the same development budget for both estimator families if claiming that one class is superior. The study here compares an existing frozen ensemble with an analytical method selected on development data.

## Research question

When a manipulator’s response changes during motion, how much of the apparent advantage of a learned local motion estimator survives a matched analytical comparison? The controller receives measured joint and gripper positions, with no description of the changed hinge. All estimators feed the same damped least-squares servo.

## What each experiment establishes

| Study | Question | Role in the paper |
|---|---|---|
| [E225](../ease_online_recovery_v1/report.md) | Does E120 settle faster after a joint change? | The speed interval included zero. This motivated a separate uninterrupted-tracking test. |
| [E226](../ease_tracking_resistance_v1/report.md) | Does the learned estimator stay within its relative band at joint 3? | A fresh cohort confirmed a 15.6-point advantage over the original position ridge. |
| [E227](../ease_joint_location_transfer_v1/report.md) | Does the advantage extend to five other joint locations? | A separately sampled cohort gave a 9.2-point pooled advantage. The effect varied by site. |
| [E228](../ease_matched_update_v1/report.md) | Do post-change updates contribute when the preceding state and history match? | The live-minus-fixed interaction was +8.1 points with separate unchanged references and +2.7 points with a shared reference. The shared-reference interval included zero. |
| [E229](report.md) | What happens with absolute error and development-selected analytical settings? | Primary evidence for the comparative claim. The same-statistics solve and crossed settings help interpret it. |

The tracking experiments use three frozen reference networks to estimate tool translation. The older [manipulation draft](../../papers/arxiv-ease-v1/main.tex) also describes a separate bounded correction ensemble and privileged geometry protections. Its reaching and pick-and-place outcomes address different tasks. Report their results separately if they are included.

## Relationship to prior work

Online Jacobian estimation has a long history in uncalibrated tracking. Piepmeier and colleagues combined an estimated local Jacobian with a dynamic quasi-Newton update. The distinction here is the controlled comparison across held-out arm layouts, with matched calibration and a repeatable unannounced intervention. [Uncalibrated Dynamic Visual Servoing](https://repository.gatech.edu/server/api/core/bitstreams/fee617b1-a562-4f8d-9b8c-5fe082ef154b/content)

Przystupa and colleagues evaluated learned Jacobians for Cartesian control in simulation and on a Kinova arm. Neural Jacobian Fields inferred spatial motion sensitivities from video for diverse robots. Our experiment asks which estimator works best given measured joint and tool motion, and how the conclusion changes when an analytical fit receives a comparable development sweep. [Analyzing Neural Jacobian Methods](https://arxiv.org/abs/2106.06083) · [Controlling Diverse Robots by Inferring Jacobian Fields](https://pmc.ncbi.nlm.nih.gov/articles/PMC12221969/)

## Limits on interpretation

The independent units are sampled layout families. Each family contains repeated bodies, poses and intervention sites. The authors should report those counts alongside family-level intervals. E229 tests six-joint ZX-prefix arms in gravity-compensated, contact-free simulation. Its prescribed moving target is reachable under the original model. Reachability after the change can differ by arm. The disturbance rotates a local axis by 60° while preserving link poses, a synthetic stress test whose physical analogue requires separate validation.

The frozen learned model came from an earlier manipulation program. New claims about learning as a class would require comparably tuned learning methods and independent replications. The current comparison evaluates specific frozen estimators under a common control law.
