# Self-learning between event-triggered spacecraft commands

**Variable-Intensity Self-Learning Control Between Event-Triggered Commands for Spacecraft Attitude Tracking**

Chengxi Zhang, Quan Li, Mingzhe Dai, Jin Wu, and Dezhi Xu

Submitted to *Aerospace Science and Technology* on 17 December 2026. The manuscript uses [version 1.0.0](https://github.com/dongfangxy/et-slc-spacecraft/tree/v1.0.0) of the simulation code and synthetic data. This repository contains no telemetry or flight software.

The controller transmits bounded feedback corrections at events. Between events, the actuator follows a stored nominal torque and uses a past correction to update its request. A direct map reduces the learning intensity for large corrections. The torque reserve applies to bounded commands. The local tracking bound assumes ideal actuation.

## Start here

See [Table 1](data/table1.csv) for common gains and [Table 2](data/table2.csv) for the separately tuned methods. [Case definitions, units and trace columns](data/README.md) explain the files. The full study uses synthetic 100 s runs.

From the repository root, use Python 3.13 (tested with 3.13.7) and a fresh virtual environment. On Windows, the activation command is `.venv\Scripts\Activate.ps1`. On Linux or macOS, use `source .venv/bin/activate`.

```sh
python -m venv .venv
# Activate the environment as described above.
python -m pip install -r requirements.txt
python check.py
```

The quick check verifies file hashes, both tables and the paired comparisons. It does not run the integrator. For a complete rerun with independent replay, use a new directory and keep Python assertions enabled.

```sh
python reproduce.py ../spacecraft-run --workers 4
python check.py ../spacecraft-run
```

The second check compares the new results against the release. Use fewer workers if memory is limited. First-time JIT compilation takes extra time. Numerical precision and event times can depend on the platform. Figures use Arial if available, with DejaVu Sans as a fallback. To draw only Figs. 2–6 from the archived records:

```sh
python src/plot.py data ../spacecraft-figures
python src/event_detail.py data ../spacecraft-events
```

## What each comparison tests

| Question | Code | Record |
| --- | --- | --- |
| How much torque must be reserved? | [Analytic bounds](src/certificate.py) | [Numerical certificate](data/proof/certificate.json) |
| What happens under the same gains? | [Rigid body and actuator](src/engine.py), [experiments](src/study.py) | [Full precision](data/results/baseline.csv) |
| How are the settings chosen? | [Grid search and paired tests](src/panel.py) | [Selected gains](data/validation/design.json), [64 draws](data/validation/missions.json) |
| Does the modeled motor deliver the same torque as a separate convolution? | [Delivery audit](src/audit_delivery.py) | [384 paired records](data/delivery/paired.csv) |
| How do the requests change at events? | [Event detail](src/event_detail.py) | [ET-PI jumps](data/detail/pi_jumps.csv) |
| What wheel capacities would the nominal maneuver require? | [Ideal wheel replay](src/wheel_replay.py) | [Three step sizes](data/delivery/wheel_replay.json) |
| Do independent kinematics and inertia calculations agree? | [Numerical replay](src/verify.py) | [Residuals](data/proof/independent.json) |

Relative to ET-ZOH, ET-SLC reduced the final 20 s angle RMS and the integral of squared delivered torque in all 64 paired simulations. Their means fell by 81.1% and 1.48%. The full-record angle RMS and total variation of issued torque rose by 0.55% and 43.9%. The tuned PI variants had lower final angle errors. The torque integral measures control effort, not electrical consumption. The wheel calculation is a finite-horizon capacity estimate.

## Citation and license

Cite the submitted manuscript for the control method. If you reuse the code or data, also cite the software release. [CITATION.bib](CITATION.bib) contains separate entries for both. [CITATION.cff](CITATION.cff) identifies the software and its associated manuscript. The code and data are available under the [MIT License](LICENSE).
