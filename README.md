# Understanding Human Aim Through Mouse Movement Data

*A Gaming-Motivated Exploration of Noise, Filtering, and Motion Modeling*

## Motivation

I initially had an idea about what something equivalent to rapid-trigger would look like for mouse movement. Since the input we want is related to the direction of force we apply, I wondered if a change in mouse velocity could be used as an input instead of only displacement.

While thinking about aim, I noticed an irony: if I want to get to a position as fast as possible, I can overaim because I cannot slow down; but if I want to aim exactly at it, I need to slow down my mouse well before the point, which is a waste of time. Mouse paths also move on curves instead of perfect straight lines. If the elbow or wrist is a pivot, even a simple arm movement can make the cursor position move like a circle.

I used this project to record that movement as time-series data, try different filters and models, and find out what they preserve or lose from real aim.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/raw/circle_raw_dark.png">
  <img src="plots/raw/circle_raw_light.png" width="560"
       alt="Raw pointer path recorded during a circle gesture: 1266 samples over 1.39 seconds at about 909 Hz, unfiltered.">
</picture>

*A circle gesture exactly as recorded — no filtering, no smoothing. The path is
the arm pivoting, and the small wobbles along it are the noise every later
filter and model has to deal with.*

## Development Journey

This project developed through short weekly experiments. The linked reports keep my original observations and questions, including the parts I was not sure about at the time.

### Week 0: Starting from gaming and aim

I started with the rapid-trigger idea and then thought about other sources of error in aim. I wrote that arm movement seems to have multiple pivots, and that even moving only the forearm or wrist can make the mouse position move like a circle. Read the original [Week 0 initial thoughts](docs/week0/initial_thoughts.md).

### Week 1: Building the first logger

The logger and grapher were primitive, but the data itself was cleaner than I expected and did not have many stutters. The timestamps suggested that `on_move` happened about every 0.001 seconds. The circle test looked much more shaky than flicks, though. I wondered whether slower movement requires more filtering, or whether the many direction changes in a circle caused it. Read [Week 1 observations](docs/week1/observations.md).

### Week 2: Deciding to rebuild the logger

After the first tests, I decided to make a dedicated logger. That decision led to the filter, Kalman, and machine-learning experiments in the following week. Read [Week 2 dedicated logger notes](docs/week2/dedicated_logger.md).

### Week 3: Testing filters, Kalman models, and regression

I added filters, two Kalman variants, and linear regression and random forest experiments. I found that the original Kalman filter undershot sharp turns, so I retuned it. The ML models could reconstruct a recorded path in some settings, but that was not actually predicting mouse movement. Read the full [Week 3 report](docs/week3/2026-08-09.md).

### Week 4: Learning AI and temporal models

I learned the difference between AI, machine learning, and deep learning, set up PyTorch, and ran the MNIST and polynomial regression tutorials. After this, I built the honest version of the experiment, which splits the data by recording, predicts the displacement 20 ms ahead from the last 80 ms of movement, and compares the result against simple baselines. A small GRU beat constant velocity on every split I tried, by about 24% on mean error. However, most of the work was not the model itself. Instead, most of it was fixing the data, such as mixed polling rates, gaps from pauses, and thousands of recordings where the cursor was just sitting still. Since the dataset was almost all free movement, I also tried recording more line, circle, and zigzag takes. However, the idle split cut each line stroke into its own tiny file, and most of my older guided takes turned out to be too short to use. Since guided recording is slow, I decided to record free movement while playing instead, and label it automatically by the shape of the path. Read the [Week 4 report](docs/week4/2026-10-18new.md).

## Project Guide

- [Study notes and technical write-ups](docs/README.md) — the weekly reports, filtering investigation, Kalman retuning, and ML analysis.  
- [Experiment results](results/README.md) — comparison summary and raw CSV tables.  
- `data/raw/` — recorded mouse trajectories.  
- `src/` — logger, filters, Kalman models, ML models, and analysis tools.

## Installation

Pick one environment — Nix or conda (both pull the same deps: pandas, matplotlib, scikit-learn, pynput).

**Nix:**

```
nix develop
```

**conda:**

```
conda env create -f environment.yml
conda activate mouse
```

## Usage

```
cd src
python testmain1.py
```

Then follow the prompts: **log** to record a session (saved to `data/raw/free/`), or **graph** to pick a log and view it with any filter/model. macOS needs Accessibility permission for the terminal so pynput can read the pointer.
