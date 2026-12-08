#set document(title: "Cross-Embodiment Transfer from Measured Motion History")
#set page(paper: "us-letter", margin: (x: 0.93in, top: 0.77in, bottom: 0.74in), numbering: "1")
#set text(font: "Libertinus Serif", size: 11.7pt, lang: "en")
#set par(justify: true, leading: 0.57em, spacing: 0.75em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => block(above: 0.95em, below: 0.4em, text(size: 15pt, it))
#let tbl = table.with(stroke: none, inset: (x: 6pt, y: 4pt), align: (left, ..(right,)*5))
#let caption(body) = block(above: 4pt, below: 8pt, text(size: 9.5pt, body))

#align(center)[
  #text(size: 23pt, weight: "bold")[Cross-Embodiment Transfer\ from Measured Motion History]
  #v(4pt)
  #text(size: 12pt)[From reaching on unfamiliar kinematic chains to contact during pick-and-place]
  #v(4pt)
  #text(size: 9.5pt)[Workshop manuscript draft · November 2026]
]

#block(inset: (x: 12pt, y: 3pt))[
  *Abstract.* A controller transferred to an unfamiliar arm needs to turn a desired gripper displacement into commands for that arm’s joints. We study a controller that infers this local motion map from observed joint and gripper displacements while its learned weights stay fixed. Across 64 simulated six- and seven-joint arms with 16 previously unused joint-axis arrangements, three frozen reaching checkpoints completed 985, 1,000 and 995 of the same 1,024 tasks. An analytical estimator completed 1,003. We then evaluated a contact-aware variant on 12 fresh six-joint arms in four familiar axis families. The learned controller completed 34 of 48 pick-and-place tasks, compared with 35 for online analytical estimation and 32 when the learned motion estimate was frozen after calibration. Matched replays show how history can change an individual grasp: a finger that brushed the cube for 2 ms under one calibration start pressed it for 710 ms under another. These results support transfer through measured motion history and identify contact as a source of reversals. The learned estimator’s average advantage over analytical identification remains uncertain.
]

= One controller across different arms

The same joint command can move two grippers in different directions when their joint axes differ. Our controller measures the motion that actually follows each command. A joint-token estimator maps that history to one response column per active joint. A common inverse-kinematics step then converts the Cartesian goal error into a joint command. The controller knows the joint count and order. Its response estimate changes as the arm moves, without target-arm demonstrations or test-time gradient updates.

Hardware-conditioned policies use a description of the robot to transfer manipulation skills #link(<hcp>)[[1]]. Online system identification infers physical parameters from recent actions and states #link(<osi>)[[2]], while rapid motor adaptation uses recent experience to adapt locomotion #link(<rma>)[[3]]. Here the estimated quantity is the local joint-to-gripper motion map. Its physical interpretation lets us compare a frozen learned map predictor with a regularized analytical fit inside the same controller.

*Reaching across joint counts and axis arrangements.* We crossed 16 new axis arrangements (eight per joint count) with four geometry and dynamics variants, two starting postures and eight Cartesian goals. Each frozen checkpoint controlled every body, starting from empty history. Success required five consecutive steps within 3 cm of the goal and no contact within a 150-step budget. Across training seeds the learned controller completed 477–489 of 512 six-joint reaches and 508–511 of 512 seven-joint reaches. The fixed-probe analytical baseline completed 491 and 512, respectively. These are repeated tasks on 64 bodies in a development suite. The following prospective study tests a related pose estimator and a grasp controller on new six-joint bodies.

#pagebreak()
= Transferring the pick-and-place controller

*Measured response.* At each 40 ms command, we observe a joint displacement $Delta q$ and a task displacement $Delta x$ consisting of gripper translation and a scaled change in its approach-axis direction. The local model predicts $Delta x approx J Delta q$. The controller accumulates regularized joint-motion statistics $G$ from outer products of $Delta q$ and cross-statistics $C$ from $Delta q$ and $Delta x$. The online analytical estimator solves $G J^top = C$. It discounts older observations with a factor of 0.98 and rebuilds the estimate from a recent 32-transition window at the local probe.

*Learned estimator.* The E120 estimator uses frozen neural networks to infer columns of the local motion map from the measured statistics. Reference and correction ensembles each average three estimates. Both produce damped least-squares joint commands on the current history. The controller adds one quarter of the correction-minus-reference action difference to the reference action, capped at 0.001 rad per joint per command. The reference was fitted on motion histories including shifted placements and descent and lowering phases. The correction also trained on histories reached by the reference, with preservation targets on previous successes. The networks keep fixed weights throughout evaluation. Online adaptation changes their inputs.

*Shared controller.* All conditions begin with 32 physical calibration commands and keep the resulting joint-command bias fixed. Each receives the same task phases, a 32-command pre-close probe, release logic and conditional recovery budget. The calibration-only control continues to observe the arm and execute the probe while evaluating both learned maps from their initial statistics. The controller uses simulator geometry to enforce link and gripper clearance and uses object state and contact for grasp readiness and bounded recovery. Realized trajectories and episode lengths can therefore differ between estimators. We evaluate this complete, state-based system in MuJoCo #link(<mujoco>)[[4]].

*Prospective cohort.* We generated three new bodies in each of four previously used joint-axis families. Link lengths, masses, strength and damping varied by up to 10% around the parent bodies. All 12 passed the shared collision-free initial-posture screen. We kept four placements per body, giving 48 matched tasks per estimator. Each task requires the arm to grasp the cube with two pads, lift it, release it near the destination and leave it settled without a prohibited collision. We group placements by body when estimating uncertainty.

#align(center)[#tbl(columns: (2.15in, 0.85in, 1.05in, 1.15in),
  table.hline(), [*Estimator*], [*Placed*], [*Collisions*], [*Commands*], table.hline(),
  [Online learned (E120)], [34 / 48], [6], [316],
  [Online analytical], [35 / 48], [5], [305.5],
  [Calibration-only learned], [32 / 48], [7], [323], table.hline())]
#caption[*Table 1.* Complete episodes on fresh six-joint bodies. Collisions count episodes with a prohibited contact. Commands are the median per episode, including calibration. All three estimators received the same limits and privileged protections.]

The online learned estimator gained three placements and lost one against calibration-only inference (+4.2 percentage points, body-bootstrap 95% interval −4.2 to +12.5). Against the analytical estimator it gained one and lost two (−2.1 points, interval −8.3 to +4.2). We resampled all four placements of a body together over 20,000 draws. The near tie in total completions coexists with disagreements about which particular placements succeed.

#pagebreak()
= Why the motion estimate can change a grasp

We investigated one fitting placement on which the winner depended on calibration. Two calibration seeds placed the same six-joint arm over the same cube. From each physical start we retained its measured history and either kept its own estimator components, swapped the initial motion matrices, swapped the frozen joint bias, or swapped both. For each condition we executed paired continuations: E120 throughout, or E120 followed by a permanent analytical switch after three descent commands. We logged cube motion and finger contact at the simulator’s 2 ms step. All 16 replayed trajectories matched the archived states and commands.

#align(center)[#image("placement208.svg", width: 99%)]
#caption[*Figure 1.* Horizontal cube displacement before closing on fitting placement 208. Both panels use the same initial motion matrices and joint bias, taken from calibration 208. The panels differ in physical calibration start and resident history. Within a panel both branches share their trajectory up to the switch. Each line ends when that branch enters closing.]

Both pairs in Figure 1 reached the switch on task command 83. At that instant the gripper was 13.8 mm short of the cube along the world $y$ direction in the left panel and 30.0 mm short in the right. In the left panel, the analytical branch barely touched the cube during descent. Its pad loaded for 2 ms and cube displacement peaked at 0.06 mm. E120 pushed the cube 23.5 mm and failed. In the right panel, the analytical pad loaded intermittently for 710 ms and the cube was 22.4 mm from its initial location at close entry. The frozen 8 mm readiness check kept the gripper open. E120 made briefer contact (84 ms), reached close entry with 1.44 mm of displacement, and completed the placement.

The component interventions help explain the reversal on the second start. Swapping the motion estimate alone rescued E120, and the analytical branch also succeeded. Adding the donor bias changed the first approach command by 0.00209 rad in joint-vector norm. The tool paths were over 1 mm apart after five commands. The analytical pad first touched the cube only 12 ms later than in the motion-only condition, but pre-close loading increased from 102 to 710 ms. On the first physical start, the analytical branch won under all four component assignments.

The useful distinction in this example is between brief and sustained loading. Simply predicting that a finger will touch the cube would flag successful grasps as well. The example was chosen because it exhibited a reversal; its role is to explain a failure that the paired score exposed. Its frequency requires a broader evaluation.

#pagebreak()
= Can gripper history identify when to switch?

We scored 657 archived fitting placements with a stationary cube and a contact-free prefix at the decision. The broad set contained 374 placements on 16 arms. A later set contained 283 placements concentrated around difficult decisions on three of those arms. For each arm we fitted a regularized logistic classifier on the other broad-set arms and used the same fit for that arm’s later placements. The warning target required E120 to complete pick-and-place while the switched arm failed to lift the cube with both pads above 0.275 m. Fifty placements met this definition. On nine more, switching lost a task after the cube had already been lifted.

#align(center)[#tbl(columns: (2.55in, 1.0in, 1.0in),
  table.hline(), [*Pre-switch inputs*], [*Broad*], [*Later*], table.hline(),
  [Gripper pose and motion], [0.696], [0.662],
  [Candidate actions], [0.407], [0.571],
  [Gripper and candidate actions], [0.566], [0.631], table.hline())]
#caption[*Table 2.* Held-arm AUROC for loss of a grasp E120 would complete. Positive counts were 11/374 and 39/283. Gripper features cover the preceding 120 ms. Action features include both protected joint commands and eight summaries of their differences and predicted effects.]

At a warning threshold set to the training-score 75th percentile, a rule that retained E120 on a warning and switched otherwise caught 4 of 11 losses in the broad set and 21 of 39 in the later set. It forwent 2 and 15 analytical rescues, respectively. It completed 235 broad-set tasks against 239 for E120 alone, and 166 later tasks against 159. Only five broad-set arms contributed a positive example. The 95% arm-bootstrap interval for the combined-minus-gripper AUROC difference was −0.222 to +0.091. Both event scarcity and the concentration of the later placements matter when interpreting these rankings.

= Discussion

*Waiting changes the available intervention.* All 657 placements reached the six-command checkpoint. After the 120 ms delay, only 5/11 broad-set and 21/42 later-set rescues persisted. Newly rescuable cases brought the totals to 10 and 34. A gripper warning prevented 9/13 and 19/38 grasp losses, but blocked 1/10 and 17/34 rescues. It completed 239 and 152 tasks, versus 239 and 159 for continuous E120.

We tested two locked timing rules on 72 new placements near known rescues on three six-joint fitting arms. Of 71 eligible placements, eight required the early switch for rescue and one required the late switch. E120 completed 36/71. Fixed early and late switches completed 34 and 24, respectively. Choosing the time from gripper motion completed 33, and choosing from horizontal gripper-to-goal distance completed 31.

The evidence for cross-embodiment transfer is strongest in reaching, where each frozen checkpoint controlled both joint counts on new axis arrangements. For manipulation, the prospective evidence covers fresh six-joint bodies within previously used families under privileged contact protections. Additional online history changed four placements relative to calibration alone. Its value depended on which contact trajectory followed, and waiting for more evidence could itself close the window for a successful intervention. Extending the same prospective manipulation comparison to held-out axis families and seven-joint bodies would test the next transfer claim directly.

#heading(numbering: none)[References]
#set par(spacing: 0.33em, leading: 0.43em)
#set text(size: 9pt)
\[1\] T. Chen, A. Murali, and A. Gupta. #link("https://proceedings.neurips.cc/paper_files/paper/2018/hash/b8cfbf77a3d250a4523ba67a65a7d031-Abstract.html")[Hardware Conditioned Policies for Multi-Robot Transfer Learning]. NeurIPS, 2018. <hcp>

\[2\] W. Yu, J. Tan, C. K. Liu, and G. Turk. #link("https://roboticsproceedings.org/rss13/p48.pdf")[Preparing for the Unknown: Learning a Universal Policy with Online System Identification]. RSS, 2017. <osi>

\[3\] A. Kumar, Z. Fu, D. Pathak, and J. Malik. #link("https://roboticsproceedings.org/rss17/p011.html")[RMA: Rapid Motor Adaptation for Legged Robots]. RSS, 2021. <rma>

\[4\] E. Todorov, T. Erez, and Y. Tassa. #link("https://doi.org/10.1109/IROS.2012.6386109")[MuJoCo: A physics engine for model-based control]. IROS, 2012. <mujoco>
