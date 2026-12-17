# Reading the numerical records

All data are synthetic. All table summaries are computed from the full precision files. Row order in the two printed tables follows the manuscript. A blank packet count for VLI indicates continuous information.

## Protocol

- The integration step for the reported trajectories is 1 ms. The controller checks the trigger every 40 ms with a timeout of 920 ms. The default learning interval is 20 ms. Case C has a separate motor delay of 10 ms.
- Profiles 0, 1, 2 denote A (nominal inertia and constant disturbance), B (varying inertia coefficients and disturbance), C (B with nonideal actuators). Profiles 3, 4 and 5 are the local initial condition, exact reference and constant-load equilibrium tests.
- In `results/`, baseline, local, resolution and sensitivity contain the common settings, local tests, time-step checks and parameter sweeps. The grid, design, missions and paired files here are exploratory only (32 draws, seed 311216, calibration ceiling 240). Keep them separate from the reported panel.
- In `validation/`, the grid covers 432 combinations on Case C with 2 ms steps. For each method minimize final angle RMS among candidates with at most 230 packets, angle RMS at most 8.65 degrees and no physical clipping. The six selected designs are fixed for all 64 paired tests at 1 ms (NumPy PCG64 seed 311217). Each mission shares its phase, disturbance bias, inertia offsets and initial error across methods. The verify and refine files test resolution. The 230-packet calibration constraint does not apply to new draws.
- In `delivery/`, join rows by **method** and **mission** (zero-based, corresponding to **label** in validation/paired.csv). The audit file summarizes per-method means, extremes and paired comparisons against ET-SLC. The numerical packet stress test in `proof/certificate.json` uses seed 311218.

## Method names

| File key | Manuscript |
|---|---|
| Hold | ET-ZOH, held correction |
| Join | Joined correction, no self-learning |
| Safe | Largest safe constant intensity at the same packet limit |
| Fixed | Constant maximum intensity |
| Clock | Time-SLC |
| Fade | Transition with a decreasing ramp |
| PI / PIjoin | ET-PI / ET-PI-J |
| VLI | Continuous-state comparison, packet counters unused |
| Learn | ET-SLC, proposed |

## Units

In the tables, N is the packet count including initialization. A and Af are angle RMS over [0,100) and [80,100) s in degrees. The variable tc counts seconds with any requested component over the torque limit. Ju and Ja integrate the squared norms of issued and delivered torque, in N² m² s. TV sums absolute component changes of issued torque after startup, in N m.

In solver output, packets, angle_rms, tail_rms, over_s, energy and tv correspond to N, A, Af, tc, Ju and TV. command_clips counts limited packets before transmission. impulse integrates the sum of absolute torque components. grid_rate is step dependent. Rates are in rad/s. Integrals use left endpoints.

Each compressed NumPy file holds a single array named `trace` with 100000 rows and 22 columns. Use `numpy.load(path, allow_pickle=False)["trace"]`. Indices below start at zero and include both ends.

| Columns | Meaning |
|---|---|
| 0 | Time in seconds |
| 1 | Angle error in degrees |
| 2–4 | Angular velocity error, rad/s |
| 5–7 | Issued torque after clipping, N m |
| 8–10 | Requested torque, N m |
| 11–13 | Delivered torque, N m |
| 14–16 | Learning intensity where applicable |
| 17–19 | Joined or held feedback correction, N m |
| 20 | Transmission flag, including startup |
| 21 | Norm of the tracking signal, rad/s |
