"""Undervisited Radar: rank the next Roblox breakout.

Reads each snapshot in /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out: the eligible games (under 25,000 visits) likeliest to pass
100,000 visits within 30 days, likeliest first, at most 10, possibly empty.

Model (fitted on the kit's 12 public practice snapshots, whose outcomes the
kit publishes; leave-one-snapshot-out validation chose every part below):

  * Per game, 38 features from its 14 daily counts, favorites, session
    length, age and total visits: winsorized log-growth slopes (whole window,
    last 7, last 4, spike-day removed), a 30-day projection of visits under
    that growth with the growth's persistence scaled by a staying-power
    proxy (favorite share and session length), the projection against the
    visits still needed to reach 100,000, spike/decline shape measures, and
    launch-age interactions. The platform drift of the week (median log
    week-over-week change of established games) enters both the projection
    and the features: viral weeks drift up, empty weeks drift down.
  * Two linear models over those features: a logistic regression on the
    breakout label and a ridge regression on log(next-30-days visits /
    visits needed). Their standardized scores combine 0.7 / 1.0 and a Platt
    calibration fitted on out-of-fold scores turns the sum into a breakout
    probability per game. Games are ranked by that probability.
  * List length is chosen to maximize expected points under the contest's
    scoring (discounted gain over the larger of list length and breakout
    count, bars 0.2 / 0.4 / 0.6, empty weeks passed only by an empty list):
    the breakout-count distribution is a Poisson-binomial over the ranked
    probabilities mixed with an empty-week probability from the platform
    drift, and every length 0..10 is scored exactly by enumerating the
    top-10 hit subsets. A week that looks empty therefore yields an empty
    list, a viral week ten picks, a quiet week only its surest few.

Standard library only, no network, no randomness, no wall clock: two runs on
the same case write identical bytes. Any case the model cannot read falls
back to ranking by the quality-adjusted projection alone.
"""

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

INPUT_DIR = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))

# Fitted on the 12 practice snapshots (2,325 eligible games, 68 breakouts).
# Feature order is the order features() returns below.
LOGIT_W = [-4.793574, 0.280121, 0.375057, -0.043633, 0.412367, 0.152304, -0.354034, -0.442554, -0.335785, 0.317255, 0.466126, 0.549912, -0.033421, 0.357821, 0.516905, -0.082010, 0.172428, -0.083805, -0.123087, -0.003948, 0.086913, 0.451691, -0.171253, -0.179903, 0.808872, 0.062878, 0.244479, -0.078938, -0.188166, -0.333737, 0.617890, 0.203412, 0.223417, -0.686034, -0.311743, 0.038727, 0.076544, 0.310873, 0.040643]
RIDGE_W = [-2.973404, -0.168042, 0.729535, -0.298522, -0.441985, -0.312865, -0.102067, 0.182694, -0.088096, -0.206694, -0.033842, 0.075017, -0.087086, 0.038605, 0.052085, 0.034314, 0.045382, 0.152767, -0.044869, 0.029323, 0.057028, 0.041056, -0.020658, -0.084689, 0.053770, -0.004820, 0.031979, -0.130596, -0.438753, 0.009385, 0.997193, 0.328369, 0.032827, -0.094523, -0.358175, 0.053481, 0.417464, -0.099924, 0.090055]
FEAT_MU = [-2.497100, -2.740106, -2.676615, -3.001135, 0.009639, 0.009435, 0.004825, 0.007496, 0.022836, -0.262863, 0.505492, 0.205437, 0.813410, -0.094216, 0.083622, -0.010593, 0.127312, 0.001282, -0.010226, 0.002753, 4.675894, 0.157200, 3.281466, -0.006057, 0.002838, -0.009321, 0.740831, -0.000492, -0.017090, -3.001602, 0.008796, 0.254870, 0.031848, 0.112229, 0.014617, 0.020650, 1.961624, 0.014501]
FEAT_SD = [1.767629, 1.388426, 1.517283, 1.006352, 0.086017, 0.105646, 0.136358, 0.096344, 0.324120, 0.224396, 0.382092, 0.182625, 0.119449, 0.542339, 0.814623, 1.238374, 0.333322, 0.060231, 0.175245, 0.286714, 1.481323, 0.071477, 1.235046, 0.132525, 0.215930, 0.326321, 1.973978, 0.189616, 0.061769, 1.006603, 0.084921, 0.779004, 0.133127, 1.886997, 0.264380, 1.936442, 0.953979, 0.069714]
ZL_MEAN, ZL_SD = -4.793574, 2.667000
TR_MEAN, TR_SD = -2.973404, 1.054331
PLATT_A, PLATT_B = -6.399343, 1.530014

DISC = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = [sum(DISC[:n]) for n in range(11)]


def clip(x, a, b):
    return a if x < a else b if x > b else x


def median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def slope_log(days):
    n = len(days)
    if n < 2:
        return 0.0
    if n == 2:
        return math.log((days[1] + 8) / (days[0] + 8))
    mx = (n - 1) / 2.0
    ys = [math.log(d + 8) for d in days]
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def winsor(days):
    if not days:
        return days
    med = median(days)
    cap = max(2.5 * med, med + 200)
    return [min(d, cap) for d in days]


def drift_of(games):
    ratios = []
    for g in games:
        if g["visits"] < 25000:
            continue
        d = g["daily_visits"]
        h = len(d) // 2
        if h < 2:
            continue
        w1 = sum(d[-2 * h:-h])
        w2 = sum(d[-h:])
        if w1 >= 350:
            ratios.append(math.log((w2 + 7) / (w1 + 7)))
    return median(ratios) if ratios else 0.0


def features(g, drift):
    d = [float(x) for x in g["daily_visits"]]
    age = int(g["days_since_release"])
    eff = d[-age:] if 0 < age < len(d) else d[:]
    if not eff:
        eff = [0.0]
    w = winsor(eff)
    last3 = w[-3:]
    level3 = sum(last3) / len(last3)
    last7 = w[-7:]
    level7 = sum(last7) / len(last7)
    sl = clip(slope_log(w), -0.35, 0.5)
    slr = clip(slope_log(w[-7:]), -0.35, 0.5)
    sl4 = clip(slope_log(w[-4:]), -0.4, 0.5)
    half = len(w) // 2
    sle = clip(slope_log(w[:half]), -0.35, 0.5) if half >= 2 else sl
    accel = clip(slr - sle, -0.4, 0.4)
    prev3 = w[-6:-3] if len(w) >= 6 else w[:-3]
    prev_mean = sum(prev3) / len(prev3) if prev3 else level3
    lvp = clip(math.log((level3 + 5) / (prev_mean + 5)), -2, 2)
    peakdecline = clip(math.log((level3 + 5) / (max(last7) + 5)), -2, 0) if last7 else 0.0
    maxpos = (eff.index(max(eff)) / max(len(eff) - 1, 1)) if len(eff) > 1 else 1.0
    drift_day = drift / 7.0
    favq = clip(math.log(((g["favorites"] + 6) / (g["visits"] + 120)) / 0.05), -1.6, 1.6)
    sessq = clip((float(g["avg_session_min"]) - 13) / 9, -1.6, 2.0)
    qual = favq + sessq
    need = 100000.0 - g["visits"]

    def proj(gc, tau):
        gc = clip(gc, -0.05, 0.32)
        return level3 * sum(math.exp(gc * min(t, tau)) for t in range(1, 31))

    tau = clip(12 + 6 * qual, 4, 30)
    lproj = clip(math.log((proj(sl + drift_day, 30) + 1) / need), -4, 3)
    lprojq = clip(math.log((proj(sl + drift_day, tau) + 1) / need), -4, 3)
    lprojr = clip(math.log((proj(slr + drift_day, tau) + 1) / need), -4, 3)
    lflat = clip(math.log((30 * level3 + 1) / need), -4, 3)
    spike = max(eff) / (sum(eff) + 1.0)
    consist = clip(min(last3) / (level3 + 1.0), 0, 1.5)
    young = 1.0 if age <= 4 else 0.0
    yslope = clip(slope_log(eff), -0.5, 0.5) if len(eff) >= 2 else 0.0
    llevel = math.log(level3 + 1)
    # Endpoint level of the log-growth fit, slope with the peak day removed,
    # revival against the pre-window lifetime average, days at breakout pace.
    n = len(w)
    if n >= 3:
        xs = list(range(n))
        ys = [math.log(x + 8) for x in w]
        mx = sum(xs) / n
        my = sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
        lend = math.exp(my - b * mx + b * (n - 1)) - 8
    else:
        lend = w[-1] if w else 0.0
    lendr = clip(math.log((max(lend, 0) + 1) / (need / 30)), -4, 3)
    if len(eff) >= 5:
        i = eff.index(max(eff))
        slns = clip(slope_log(winsor(eff[:i] + eff[i + 1:])), -0.35, 0.5)
    else:
        slns = sl
    if age > 14:
        life = (g["visits"] - sum(d)) / max(age - 14, 1)
        revival = clip(math.log((level7 + 5) / (life + 5)), -3, 3)
    else:
        revival = 0.0
    thr = need / 60.0
    tail = eff[-7:]
    daysabove = sum(1 for x in tail if x >= thr) / max(len(tail), 1)
    return [
        lproj, lprojq, lprojr, lflat, sl, slr, sl4, accel, lvp,
        peakdecline, maxpos, spike, consist, favq, sessq, qual,
        young, young * yslope, young * favq, young * sessq,
        llevel, math.log(need / 80000.0), clip(math.log(age), 0, 4.5),
        drift, favq * drift * 3, sessq * drift * 3, young * llevel,
        clip(math.log((level7 + 1) / (level3 + 1)), -2, 2),
        young * peakdecline, lendr, slns, revival, daysabove,
        lprojq * qual * 0.5, slr * qual * 2, lflat * qual * 0.5,
        clip(lprojq ** 2, 0, 9) * 0.3, slr * drift * 5,
    ]


def breakout_prob(feat):
    zl = LOGIT_W[0]
    tr = RIDGE_W[0]
    for i, x in enumerate(feat):
        z = (x - FEAT_MU[i]) / FEAT_SD[i]
        zl += LOGIT_W[i + 1] * z
        tr += RIDGE_W[i + 1] * z
    s = 0.7 * (zl - ZL_MEAN) / ZL_SD + 1.0 * (tr - TR_MEAN) / TR_SD
    return 1.0 / (1.0 + math.exp(-clip(PLATT_A + PLATT_B * s, -30, 30)))


def best_length(probs_desc, drift):
    """Length 0..10 maximizing expected contest points (see module doc)."""
    q = 1.0 / (1.0 + math.exp((drift + 0.115) / 0.012))
    ps = [min(p / max(1.0 - q, 1e-6), 0.999) for p in probs_desc]
    top = ps[:10]
    rest = ps[10:]
    cap = 30
    dist = [1.0] + [0.0] * cap
    for pp in rest:
        nd = [0.0] * (cap + 1)
        for k in range(cap + 1):
            if dist[k] == 0:
                continue
            nd[k] += dist[k] * (1 - pp)
            nd[min(k + 1, cap)] += dist[k] * pp
        dist = nd
    subs = []
    for mask in range(1 << len(top)):
        pr = 1.0
        hits = 0
        gains = [0.0] * 11
        g = 0.0
        for i in range(len(top)):
            if mask >> i & 1:
                pr *= top[i]
                hits += 1
                g += DISC[i]
            else:
                pr *= 1 - top[i]
            gains[i + 1] = g
        subs.append((pr, hits, gains))
    best_l, best_u = 0, -1.0
    for length in range(11):
        u = q * 5.0 if length == 0 else 0.0
        acc = 0.0
        for pr, hits, gains in subs:
            for rh in range(cap + 1):
                if dist[rh] == 0:
                    continue
                t = hits + rh
                if t == 0:
                    sc = 1.0 if length == 0 else 0.0
                    acc += pr * dist[rh] * (5.0 / 6.0 if sc >= 1 else 0.0)
                elif length == 0:
                    pass
                else:
                    sc = gains[length] / IDEAL[max(length, min(t, 10))]
                    acc += pr * dist[rh] * (
                        (1 if sc >= 0.2 else 0) + (1 if sc >= 0.4 else 0)
                        + (1 if sc >= 0.6 else 0)) / 3.0
        u += (1 - q) * 6.0 * acc
        if u > best_u:
            best_u, best_l = u, length
    return best_l


def rank_case(case):
    games = case["games"]
    drift = drift_of(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        feat = features(g, drift)
        scored.append((g["id"], breakout_prob(feat)))
    scored.sort(key=lambda z: (-z[1], z[0]))
    if not scored:
        return []
    length = best_length([p for _, p in scored], drift)
    return [gid for gid, _ in scored[:length]]


def fallback_case(case):
    games = case["games"]
    drift = drift_of(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        scored.append((g["id"], features(g, drift)[1]))
    scored.sort(key=lambda z: (-z[1], z[0]))
    return [gid for gid, v in scored[:3] if v > 0]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(INPUT_DIR.glob("*.in")):
        case = json.loads(path.read_text(encoding="utf-8"))
        try:
            picks = rank_case(case)
        except Exception:
            picks = fallback_case(case)
        (OUTPUT_DIR / (path.stem + ".out")).write_text(
            json.dumps({"ranked": picks}, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
