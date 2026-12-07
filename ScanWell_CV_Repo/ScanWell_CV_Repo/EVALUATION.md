# CV evaluation checklist — fill in with measured results
Use a fixed, upright camera, sufficient lighting, and consented recordings. **Do not deliberately fall or perform unsafe movements.** Use already available consented simulated-fall video clips for fall testing; safely lying down on a bed/mat may be used to test horizontal posture and potential false positives, not as evidence of real fall detection.

| Test | Expected behavior | Observed behavior / pass or fail |
|---|---|---|
| Stand normally | Skeleton, STANDING or UPRIGHT | |
| Sit in a chair | BENT KNEES / SEATED when visible | |
| Walk within frame | MOVING | |
| Stand still | STILL | |
| Begin already lying down | HORIZONTAL, no new fall alert | |
| Move outside camera view | UNKNOWN | |
| Consented prerecorded simulated fall | Possible fall after confirmation (if geometry matches) | |
| Remain horizontal after alert | One event; no repeated alerts | |
| Recovery to upright | Alert clears after recovery | |

For each clip, note number of frames, usable pose percentage, mean processing-loop FPS from terminal, observed fall events, and actual event labels. Save screenshots of normal posture and the alert state (consenting participants only). Keep CSV logs for evaluation. If enough labeled clips are available, count true positives, false positives and false negatives at event level; calculate precision = TP/(TP+FP), recall = TP/(TP+FN). Report undefined denominators as N/A. Distinguish simulation from actual clinical evaluation.

## Suggested short report outline
1. Problem and objectives: local vision-based posture, mobility and possible-fall monitoring.
2. Method: OpenCV capture and color conversion; pretrained MediaPipe Pose Landmarker; landmark geometry; temporal rules; logging.
3. Implementation: explain thresholds and module structure from README.
4. Evaluation: include measured results and screenshots, not invented results.
5. Limitations and future work: occlusion, viewpoint, deliberate lying down, no clinical validation, and future integration with ScanWell caregiver application.
6. References: MediaPipe official Pose Landmarker docs and OpenCV docs; credit the pretrained model and reused prototype. Disclose AI-assisted code development if required by course policy.
