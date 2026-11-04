# landing-pad-pose-estimation

Camera pose from a coloured landing-pad pattern, with classical computer vision only:
HSV segmentation, two RANSAC line fits, a geometric labelling step and Perspective-n-Point.
It is meant for a drone approaching a pad: for each frame it reports where the camera is in
the pad's frame, in metres.

![annotated approach](docs/demo.gif)

The circles are detected markers, the numbers are the labels matched to the pad model, and the
axes are the recovered pad frame (x red, y green, z blue).

## The pad

Eleven markers on a flat 0.88 m square. Nine sit on the two diagonals and two more sit on the
+y half-axis, which breaks the 90° symmetry and fixes the orientation.

```
 3 (-.44,.44)      2 (0,.44)      1 (.44,.44)

           6 (-.1,.1)  5 (0,.1)  4 (.1,.1)
                       0 (0,0)
           8 (-.1,-.1)           7 (.1,-.1)

10 (-.44,-.44)                    9 (.44,-.44)
```

## Pipeline

| Step | Module | What it does |
|---|---|---|
| Segmentation | `segmentation.py` | HSV thresholds for the red and green markers, morphological clean-up, one centroid per contour. |
| Diagonals | `geometry.py` | RANSAC finds the dominant line, then a second RANSAC on the remaining points finds the other diagonal. Each fit is tried as y(x) and as x(y), so vertical diagonals work too. |
| Centre | `ordering.py` | The marker nearest to where the two diagonals cross. |
| Orientation | `ordering.py` | Of the leftover markers, the pair that lies on one ray from the centre. That ray is the pad's +y axis. |
| Labelling | `ordering.py` | Each diagonal end gets its quadrant: ahead of or behind the centre along +y, and left or right from the sign of a 2D cross product. Its neighbour on the diagonal is the inner marker of the same quadrant. |
| Pose | `pose.py` | `cv2.solvePnP` with the 11 correspondences, then the camera centre in the pad frame (−Rᵀt). |
| Gate | `pipeline.py` | A pose with RMS reprojection error above 5 px is rejected. |

## Results on the approach clip

`samples/approach.mp4` is the course's test sequence (463 frames, 1920×1080, 15 fps), starting
where the pad enters the view. The table compares the original 2022 script with this repository.
Both were run on the raw video, and the original ran under the library versions it was written for.

| | Original script (2022) | This repository |
|---|---|---|
| Frames with an 11-marker pose | 179 / 463 | **305 / 463** |
| Correct pose (camera above the pad, reprojection ≤ 5 px) | 75 | **305** |
| Mirrored pose (camera under the pad) | 92 | 0 |
| Poor fit (reprojection > 5 px) | 12 | 0, rejected by the gate |
| Median / p90 reprojection error | 0.89 / 2.35 px | **0.74 / 1.40 px** |
| Runs to the end of the clip | no, crashes at frame 479 | yes |

On the bundled H.264 clip the count is 301 / 463, because compression blurs a few of the small
markers.

![camera trajectory](docs/trajectory.png)

### How it was validated

I first rebuilt the 2022 environment (Python 3.10, OpenCV 4.6, scikit-learn 1.1, Shapely 1.8)
and ran the original script unmodified, logging every `solvePnP` input. That reproduces the
original annotated video frame for frame. The refactor was then checked against the log:

- **Before the labelling rewrite**, the refactor matched the original's image points on 178
  of 179 frames. The one difference (frame 410) was a wrong pick by the original.
- **The labelling rewrite** changed the results on purpose. The original assigned corners from
  a hand-built lookup table keyed on image direction. Because the pad is mirror-symmetric
  about its y axis, half the time that table produced the mirror-image labelling. That gives
  an equally good fit with the camera *under* the pad. The cross-product rule cannot do that.
- **Tests** (`tests/`) render the pad synthetically at known poses, including a 45° roll and
  a far, oblique view, and check that the labels and camera position come back exactly.

## What did not work

- **The original's six-marker fallback.** When only part of the pad was visible, the 2022 script
  tried a reduced six-point model. It produced only 4 poses in the whole clip and its matching
  logic was the most fragile part of the script, so it was dropped. Partial views are now simply skipped.
- **Accepting every PnP solution.** Without the reprojection gate, a frame where one marker is
  hidden and a stray blob takes its place still matches 11 points and gives a pose tens of
  pixels off. The 5 px gate
  removes those; true matches stay under 3 px on this clip.
- **Planar pose ambiguity at range.** Beyond about 4 m the pad covers few pixels and two poses fit
  almost equally well. That causes the occasional jump of about 1 m between consecutive frames
  visible in the trajectory plot. A temporal filter (a Kalman filter on the camera position) is
  the natural next step.

## Usage

```bash
pip install -e ".[dev]"
make demo        # out/approach_annotated.mp4 and out/poses.csv
make test        # 20 tests: geometry, labelling, end to end on synthetic frames
```

```bash
landing-pad-pose --video flight.mp4 --calib configs/camera.yaml --out annotated.mp4 --csv poses.csv
```

`configs/camera.yaml` holds the intrinsics of the camera used for the clip. Replace it with your
own calibration for other footage. The HSV ranges in `segmentation.py` assume red and green markers.

## Layout

```
src/landing_pad_pose/
  segmentation.py   HSV mask and marker centroids
  geometry.py       RANSAC line fit, segment helpers
  ordering.py       pad model and 2D-3D correspondence
  pose.py           camera intrinsics, PnP, reprojection error
  pipeline.py       per-frame processing and drawing
  cli.py            video in, annotated video and CSV out
```

## Context

This started as my project for the TAVRU course at ISEP in 2022.
That version was a single 1,100-line script. This repository is the same method, split into
modules, tested and with the corner labelling rewritten.

## License

MIT, see [LICENSE](LICENSE).
