# Workshop paper draft

Read [the manuscript](manuscript.pdf) or edit [the Typst source](manuscript.typ). The main claim is cross-embodiment transfer through measured motion history. The reaching controller shares checkpoints across both joint counts. The contact-aware manipulation controller has a separate prospective evaluation on fresh six-joint bodies. The latest included experiment is E195. The working draft uses a venue-neutral format pending a venue and author list. See the [target venues and submission deadlines](venues.md).

The first submission target is the UK Robot Manipulation Workshop. The [extended abstract](uk_manipulation_extended.pdf) accompanies the [programme summary](uk_manipulation_poster_abstract.md). RoMoCo is the main target for the full paper.

## Evidence for the manuscript

| Manuscript content | Experiment record |
|---|---|
| Six- and seven-joint reaching across 16 new joint-axis arrangements | [E33 development suite and split results](../../outputs/ease_broad_development_v2/report.md), [summary](../../outputs/ease_broad_development_v2/summary.json) |
| Learned reference, corrective estimator and bounded action | [Reference training](../../outputs/ease_broad_history_v1/report.md), [corrective training](../../outputs/ease_candidate_history_v1/report.md), [bounded residual](../../outputs/ease_bounded_history_v1/report.md) |
| Table 1, comparator definitions, fresh-body construction and body bootstrap | [Prospective protocol](../../outputs/ease_fresh_recovery_v1/protocol.json), [paired episode records](../../outputs/ease_fresh_recovery_v1/paired.json), [summary](../../outputs/ease_fresh_recovery_v1/summary.json) |
| Figure 1 and calibration-component case study | [Placement 208 report](../../outputs/ease_placement208_divergence_v1/report.md), [contact measurements](../../outputs/ease_placement208_divergence_v1/results.json), [paired videos](../../outputs/ease_placement208_divergence_v1/videos/index.html) |
| Table 2 and switch outcomes | [Grasp-loss protocol](../../outputs/ease_grasp_loss_prediction_v1/protocol.json), [held-arm metrics](../../outputs/ease_grasp_loss_prediction_v1/summary.json), [arm bootstrap](../../outputs/ease_grasp_loss_prediction_v1/arm_bootstrap.json), [paired videos](../../outputs/ease_grasp_loss_prediction_v1/videos/index.html) |
| Effect of delaying the switch, including lost and newly available rescues | [E194 matched timing study](../../outputs/ease_delayed_grasp_switch_v1/report.md), [three-way videos](../../outputs/ease_delayed_grasp_switch_v1/videos/index.html) |
| Locked choice of switch time on new placements from three fitting arms | [E195 report and sampling design](../../outputs/ease_rescue_timing_v1/report.md), [matched eligible episodes and predictions](../../outputs/ease_rescue_timing_v1/fresh/analysis_rows.json) |

## Rebuilding

The editable source and vector figure are self-contained in this directory. Run `typst compile manuscript.typ` here to rebuild the PDF. To regenerate the figure from the archived 2 ms physics traces, first run `python build_figure.py`. The figure builder checks the four peak displacements against the archived measurements.

## The next revision

Check the [experiment ledger](../../outputs/ease_iteration_review_v1/studies.json) for completed work after E195. For any material new result, verify the protocol, denominators, model identity, comparison and arm split against the saved data. Update the relevant claim and evidence-map row, compile the PDF and check the page breaks. Keep separate the broad reaching development suite, prospective manipulation evaluation and exploratory fitting diagnostics. The next result that would most change the headline is prospective manipulation transfer to held-out axis families or a different joint count using shared frozen checkpoints.
