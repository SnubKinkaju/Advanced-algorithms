# Report figure review

I checked all 13 figures at their printed size in the A4 report built from `a125946`. Page numbers below refer to the printed pages. I also reviewed the separate Q2 and Q3 plots, which are still missing from the report.

The shared fonts, light grid and consistent method colours work well. Keep the points where they show actual measurements. The main issue is overlap. In several plots, a reader cannot tell whether two methods agree or one is missing.

## Fix first

| Figure | What a reader sees | Suggested change |
|---|---|---|
| [13](../../results/figures/cameras/camera_fov_medium-best.pdf), p. 25 | The caption says 14 cameras, but there are only 13 distinct blue squares. C43 and C153 share the mount at (17, 13) m and face different directions. | Mark that mount with **×2**, enlarge the blue squares and fade the unused sites. Add “The 14 cameras occupy 13 positions. Two share the mount at (17, 13) m.” |
| [6](../../results/figures/exact-methods/v1-v2-paired.pdf), p. 16 | All 180 Q1-B points sit in the bottom left. Both methods take about 1–17 ms, yet the axes extend to 60 s. | Give the right panel its own limits, about 1–20 ms on both axes. Keep the left scale and clarify that both failed and skipped runs are plotted at 30 s. |
| [1](../../results/figures/exact-methods/success-rate.pdf), p. 12 | At 100% success, the red points and intervals hide the others. The purple bottom-up DP series appears to be missing. | Slightly offset each method’s points and intervals around the measured size. Explain the offset in the caption. Keep the Wilson intervals. |
| [12](../../results/figures/cameras/time-to-reference.pdf), p. 24 | The three greedy curves coincide at zero. RWLS and simulated annealing are hard to distinguish in grayscale. | Use one labelled zero line for all three greedy variants. Give the two searches different line patterns and use “Small”, “Medium” and “Large” as panel titles. |

## Smaller changes

- **Figures 2–3, pp. 13–14.** Add a small line key for measured times and the two fitted models in Figure 2. In Figure 3, label the right panel as a comparison of both B&B versions and use a dashed line for one of them.
- **Figure 5, p. 15.** Tighten the horizontal axis to about 1–15 ms. Keep both axes in the same units and retain the equality and factor-of-ten guides.
- **Figures 9–10, pp. 19–20.** In Figure 9, draw the median behind the five circles so the constant predictor remains countable. In Figure 10, label the dense red column “154 runs without proof” and use smaller, translucent points.
- **Figures 4, 7, 8 and 11.** Keep as drawn. The comparisons are clear and the captions fit.

## Before adding Q2 and Q3

- **Q2.** In [the reference plot](../../results/figures/heuristics/reach-reference.pdf), the 60 s panel looks empty. Label the result directly. RWLS reaches the reference in 2 of 70 runs, every other method in 0 of 70. In [the box plots](../../results/figures/heuristics/gap-boxplots.pdf), flag the different vertical scales across families.
- **Q3.** In [the ratio plot](../../results/figures/instance-types/q3a-ratio.pdf), all five methods solve 60 of 60 instances at each ratio. Put this in the caption and keep the timing panel. For Q3-C, explain that the dots show medians and the bars span the middle 50% of values.
