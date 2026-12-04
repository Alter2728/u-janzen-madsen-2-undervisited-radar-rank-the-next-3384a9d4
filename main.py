#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot of game records from /input/<id>.in and writes a ranked
shortlist of at most 10 game ids to /output/<id>.out. Only games with fewer
than 25,000 total visits may be named.

Method
------
A regularized logistic regression estimates each eligible game's probability
of reaching 100,000 visits within the 30 days after the snapshot. The model
was fitted on the 12 public practice snapshots shipped with the bounty kit.
Its features describe:

* the current visit level (last 3 and last 7 days) against the visits still
  needed to reach 100,000;
* sustained log-growth: least-squares and Theil-Sen slopes over the full
  window, the last 7 and last 4 days, and the slope after removing the
  single biggest day, so one spike cannot carry a game;
* 30-day projections that let growth saturate at several time scales,
  compared with the visits still needed;
* staying power, proxied by the favorites share and the average session
  length (both winsorized, since extreme values are mostly noise);
* spike shape: the drop from the peak day and how long ago the peak was;
* launch age, with separate terms for games at most 5 and at most 2 days
  old, whose short histories make slopes unreliable;
* the platform drift of the week, the median growth slope of established
  games (25,000+ visits). In the practice snapshots this separates viral
  weeks (drift near +0.026) from normal, quiet, and empty weeks (near
  0, -0.01, and -0.023).

The shortlist length is chosen by expected points rather than a fixed
cutoff. For each candidate length, the program enumerates the possible
hit patterns of the shortlist, combines them with a Poisson estimate of
breakouts among the games not picked, and keeps the length with the best
expected number of passed bars (0.2, 0.4, 0.6). A week whose drift and
candidate probabilities both look empty therefore returns an empty list,
a viral week returns ten picks, and a quiet week returns only the picks
that earn their place.

The program is deterministic and uses only the Python standard library.
"""

import json
import math
import os
import statistics
import sys

# Logistic-regression parameters fitted on the 12 public practice snapshots.
# Feature order is the order produced by features() below.
MU = (
    4.750243, 4.767969, 4.535925, 0.012709, 0.012171, 0.009846, 0.010584,
    -0.010409, 0.006252, 0.000382, 0.007109, 0.00165, -0.009283, 0.04633,
    0.016292, -3.301164, -3.268698, -3.190598, -3.199027, -3.246798,
    -3.069953, 2.446541, 0.137406, 0.004035, 0.334268, 5.462796, 0.67794,
    3.572775, 0.143656, 0.056344, 0.840115, 0.014335, 0.019733, -0.000346,
    0.003022, -0.000107, -0.000109, 0.009288, -0.001127, 0.000185,
    -0.005492, 0.246005, -3.325665, 0.447677, 0.295145, 11.931613,
)
SD = (
    1.56017, 1.549517, 5.845154, 0.064081, 0.111771, 0.176875, 0.060803,
    0.080048, 0.05651, 0.101593, 0.022557, 0.009466, 0.077702, 0.602358,
    0.085972, 1.761034, 1.875947, 2.093258, 1.797759, 1.73602, 0.553056,
    0.59935, 0.791142, 0.03714, 0.223249, 4.712191, 0.802604, 1.581743,
    0.35074, 0.230585, 2.087804, 0.302068, 0.063742, 0.006859, 0.016344,
    0.066622, 0.0042, 0.202147, 0.018509, 0.000931, 0.092413, 0.255202,
    1.634334, 0.224214, 0.22693, 4.02776,
)
WEIGHTS = (
    0.217007, 0.201666, 0.074034, 0.049553, -0.330261, -0.024581, 0.07331,
    0.07516, 0.544002, 0.064972, 0.152431, -0.100488, 0.047143, -0.120128,
    0.302261, 0.199828, 0.193951, 0.181836, 0.202003, 0.329788, 0.388663,
    0.216759, 0.135706, 0.017235, -0.214544, 0.085488, -0.401433, 0.035349,
    0.04931, -0.117521, 0.069597, 0.136303, 0.078929, 0.110339, -0.119508,
    -0.04942, 0.220842, 0.026919, 0.127149, -0.00822, 0.313809, 0.057915,
    0.201277, -0.05363, -0.494317, 0.269072,
)
INTERCEPT = -5.597302

ELIGIBLE_LIMIT = 25000
TARGET_VISITS = 100000
MAX_PICKS = 10
BARS = (0.2, 0.4, 0.6)


def slope(values):
    """Least-squares slope of values against 0, 1, 2, ..."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    denom = sum((i - mean_x) ** 2 for i in range(n))
    if denom == 0:
        return 0.0
    return sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values)) / denom


def theil_sen_slope(values):
    """Median pairwise slope, robust to a single outlying day."""
    n = len(values)
    if n < 2:
        return 0.0
    pairs = [
        (values[j] - values[i]) / (j - i)
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return statistics.median(pairs)


def effective_series(game):
    """Daily visits with the pre-release zero days trimmed off."""
    daily = [float(v) for v in game.get("daily_visits") or []]
    if not daily:
        return [0.0]
    start = 0
    while start < len(daily) and daily[start] == 0:
        start += 1
    if start >= len(daily):
        return daily[-1:]
    return daily[start:]


def projection(last3, growth, tau):
    """Visits over the next 30 days if growth saturates with time scale tau."""
    total = 0.0
    for t in range(1, 31):
        if tau == math.inf:
            total += last3 * math.exp(growth * t)
        else:
            total += last3 * math.exp(growth * tau * (1.0 - math.exp(-t / tau)))
    return total


def clip(value, low, high):
    return min(max(value, low), high)


def features(game, drift):
    """The 46 model features for one game, in the fitted order."""
    daily = effective_series(game)
    n = len(daily)
    logs = [math.log1p(v) for v in daily]
    shrink = (min(n, 14) - 1) / (min(n, 14) + 2.0) if n > 1 else 0.0

    s_all = slope(logs) * shrink
    s7 = slope(logs[-7:]) * shrink
    s4 = slope(logs[-4:]) * shrink
    peak = max(daily)
    peak_index = daily.index(peak)
    if n >= 4:
        without_peak = [v for j, v in enumerate(logs) if j != peak_index]
        s_no_spike = slope(without_peak) * shrink
    else:
        s_no_spike = slope(logs) * shrink
    ts_all = theil_sen_slope(logs) * shrink
    ts7 = theil_sen_slope(logs[-7:]) * shrink
    s_sustained = min(s7, s_no_spike)

    last3 = sum(daily[-3:]) / min(3, n)
    last7 = sum(daily[-7:]) / min(7, n)
    median_daily = statistics.median(daily)
    if n >= 6:
        prev3 = sum(daily[-6:-3]) / 3.0
    elif n > 3:
        prev3 = sum(daily[:-3]) / max(1, n - 3)
    else:
        prev3 = last3
    first3 = sum(daily[:3]) / min(3, n)

    visits = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    fav_share = min(favorites / visits if visits else 0.0, 0.11)
    session = min(float(game.get("avg_session_min") or 0.0), 26.0)
    age = max(1.0, float(game.get("days_since_release") or n))
    need = TARGET_VISITS - visits

    diffs = [logs[i + 1] - logs[i] for i in range(n - 1)]
    volatility = statistics.pstdev(diffs) if len(diffs) > 1 else 0.0
    recent = diffs[-6:]
    up_share = sum(1 for v in recent if v > 0) / max(1, len(recent))

    stay = ((fav_share - 0.045) / 0.03 + (session - 13.0) / 8.0) / 2.0
    young = 1.0 if age <= 5 else 0.0
    very_young = 1.0 if age <= 2 else 0.0
    drop = 1.0 - last3 / peak if peak else 0.0
    growth = clip(s_sustained, -0.05, 0.30)
    log_last3 = math.log1p(last3)
    ramp = math.log((daily[-1] + 1) / (daily[0] + 1)) / max(1, n - 1) if n > 1 else 0.0

    def log_projection(g, tau):
        return math.log(max(projection(last3, g, tau), 1e-9) / need)

    return [
        log_last3,
        math.log1p(last7),
        (log_last3 - 6.2) ** 2,
        s_all,
        s7,
        s4,
        s_no_spike,
        s_sustained,
        ts_all,
        ts7,
        max(s_sustained - 0.06, 0.0),
        max(s_sustained - 0.12, 0.0),
        s_sustained - drift,
        math.log((last3 + 1) / (prev3 + 1)),
        math.log((last3 + 1) / (first3 + 1)) / max(1, n - 3),
        log_projection(growth, 10),
        log_projection(growth, 25),
        log_projection(growth, math.inf),
        log_projection(clip(s_all, -0.05, 0.30), 10),
        log_projection(clip(ts_all, -0.05, 0.30), 10),
        math.log(fav_share + 0.002),
        math.log(max(session, 0.05)),
        stay,
        stay * max(s_sustained, 0.0),
        drop,
        float(n - 1 - peak_index),
        math.log(peak / max(1.0, median_daily)),
        math.log(age),
        young,
        very_young,
        young * log_last3,
        young * stay,
        young * drop,
        young * drift,
        young * max(s_sustained, 0.0),
        young * ramp,
        very_young * drift,
        very_young * stay,
        drift,
        drift * max(s_sustained, 0.0),
        drift * log_last3,
        visits / ELIGIBLE_LIMIT,
        math.log(max(last3, 0.01) / (need / 30.0)),
        up_share,
        volatility,
        float(n),
    ]


def breakout_probability(game, drift):
    values = features(game, drift)
    z = INTERCEPT
    for value, mu, sd, weight in zip(values, MU, SD, WEIGHTS):
        z += weight * (value - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def platform_drift(games):
    """Median growth slope of established games; 0 when too few to read."""
    slopes = []
    for game in games:
        if float(game.get("visits") or 0) >= ELIGIBLE_LIMIT:
            daily = effective_series(game)
            slopes.append(slope([math.log1p(v) for v in daily]))
    if len(slopes) < 20:
        return 0.0
    return statistics.median(slopes)


def choose_length(probabilities, drift):
    """Shortlist length with the best expected number of passed bars."""
    total = sum(probabilities)
    if drift < -0.017 and total < 4.0:
        return 0
    weights = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    ideal_prefix = [0.0]
    for w in weights:
        ideal_prefix.append(ideal_prefix[-1] + w)
    best_value = -1.0
    best_length = 0
    for length in range(MAX_PICKS + 1):
        other_mean = max(0.0, total - sum(probabilities[:length]))
        if other_mean > 0:
            pmf = [math.exp(-other_mean)]
            for k in range(1, 26):
                pmf.append(pmf[-1] * other_mean / k)
        else:
            pmf = [1.0] + [0.0] * 25
        if length == 0:
            value = len(BARS) * pmf[0]
        else:
            value = 0.0
            picks = probabilities[:length]
            for mask in range(1 << length):
                pattern_prob = 1.0
                gain = 0.0
                hits = 0
                for i in range(length):
                    if mask >> i & 1:
                        pattern_prob *= picks[i]
                        gain += weights[i]
                        hits += 1
                    else:
                        pattern_prob *= 1.0 - picks[i]
                if pattern_prob < 1e-12:
                    continue
                for other_hits, other_prob in enumerate(pmf):
                    if other_prob < 1e-9:
                        continue
                    total_breakouts = hits + other_hits
                    if total_breakouts == 0:
                        score = 0.0
                    else:
                        denom = ideal_prefix[max(length, min(total_breakouts, MAX_PICKS))]
                        score = gain / denom
                    passed = sum(1 for bar in BARS if score >= bar - 1e-9)
                    value += pattern_prob * other_prob * passed
        if value > best_value + 1e-9:
            best_value = value
            best_length = length
    return best_length


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    for game in games:
        visits = float(game.get("visits") or 0)
        if visits < ELIGIBLE_LIMIT:
            scored.append((breakout_probability(game, drift), str(game.get("id"))))
    scored.sort(key=lambda item: (-item[0], item[1]))
    probabilities = [p for p, _ in scored]
    if len(games) < 20:
        # A tiny snapshot carries no week-kind signal; name only the games
        # the model itself rates as likely breakouts.
        return [gid for p, gid in scored if p >= 0.25][:MAX_PICKS]
    length = choose_length(probabilities, drift)
    return [gid for _, gid in scored[:length]]


def process_file(input_path, output_path):
    with open(input_path, "rb") as handle:
        snapshot = json.loads(handle.read().decode("utf-8-sig"))
    answer = {"ranked": rank_snapshot(snapshot)}
    text = json.dumps(answer, separators=(",", ":")) + "\n"
    if output_path is None:
        sys.stdout.write(text)
    else:
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write(text)


def main():
    # In the grader's container these are /input and /output; the local
    # process driver names the same directories through the environment.
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(input_dir):
        names = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
        if names:
            os.makedirs(output_dir, exist_ok=True)
            for name in names:
                process_file(
                    os.path.join(input_dir, name),
                    os.path.join(output_dir, name[:-3] + ".out"),
                )
            return
    if len(sys.argv) >= 3:
        process_file(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 2:
        process_file(sys.argv[1], None)
    else:
        data = sys.stdin.read()
        if data.strip():
            snapshot = json.loads(data)
            answer = {"ranked": rank_snapshot(snapshot)}
            sys.stdout.write(json.dumps(answer, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
