# Privileged diagnostic of grasp-pose feasibility

Among 29 native failure placements, numerical inverse kinematics found 29 collision-free open-gripper poses satisfying the original geometric tolerances. For 20 placements, joint interpolation from E120’s recorded descent-entry posture to a witness also passed the sampled collision test. Among 13 distinct grasp controls the corresponding counts were 13 and 12.

The check uses the exact simulator model and has access to the task coordinates. The cube is at its recorded initial position, fingers fully open and joints within their original limits. The target is the nominal XY, 240 mm height and a vertical tool axis, with the frozen 8 mm horizontal, 12 mm vertical and 0.08 axis tolerances. Only cube/table contact is allowed. Analytic site Jacobians and bounded least squares are used. Initializations include native hover and close postures, one successful counterpart or paired counterpart, home and twelve random joint configurations; nominal and ±6 mm height objectives are attempted as needed. Geometry and route witnesses are saved for inspection.

This is a static existence test. A missing witness is inconclusive. The route check samples joint interpolation at up to two-degree spacing with open fingers and the cube fixed. It does not establish continuous clearance, dynamic trackability, a successful close, or deployable E120 performance.

[Joint configurations and residuals](paired.json) · [Matched rollout report](../report.md)
