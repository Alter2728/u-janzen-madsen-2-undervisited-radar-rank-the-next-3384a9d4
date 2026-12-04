# Undervisited Radar: Rank the Next Roblox Breakout

An offline forecaster for the make.fun bounty of the same name. It reads one
snapshot of game records from `/input/<id>.in` and writes a ranked shortlist
of at most 10 game ids to `/output/<id>.out`, naming only games with fewer
than 25,000 total visits. The shortlist holds the games the program expects
to reach 100,000 visits within the 30 days after the snapshot, likeliest
first. An empty list is a valid answer for a week where nothing breaks out.

## How it works

A regularized logistic regression estimates each eligible game's breakout
probability. It was fitted on the 12 public practice snapshots shipped with
the bounty kit, whose outcomes are known. The features cover:

- the current visit level against the visits still needed to reach 100,000;
- sustained log-growth from least-squares and Theil-Sen slopes over several
  windows, including a slope that removes the single biggest day so that
  one spike cannot carry a game;
- 30-day projections whose growth saturates at several time scales;
- staying power from the favorites share and average session length, with
  extreme values winsorized;
- spike shape (drop from the peak day, age of the peak) and launch-age
  terms for very young games, whose short histories make slopes unreliable;
- the week's platform drift, the median growth slope of established games,
  which separates viral weeks from quiet and empty ones.

The shortlist length is chosen by expected points, not a fixed cutoff. For
each candidate length the program enumerates the shortlist's possible hit
patterns, combines them with a Poisson estimate of breakouts among the
games not picked, and keeps the length with the best expected number of
passed bars (0.2, 0.4, and 0.6). Empty-looking weeks return an empty list,
viral weeks return ten picks, and quiet weeks return only confident picks.

## Validation

Leave-one-snapshot-out validation on the 12 practice snapshots passes 9 of
12 at the 0.4 bar and all 12 at the 0.2 bar, including all three weeks
where nothing broke out. The program is deterministic, uses only the Python
standard library, and runs in well under the 2-second per-case limit.

## Running

The grader runs `main.py` with Python 3.13 once per case. For a manual run,
`python3 main.py <input.in> <output.out>` processes a single snapshot.
