"""Reproduces the paper's power table (IV.D) and pilot effect size (IV.E)."""
import numpy as np
from scipy.stats import binom, nct, t
from scipy.optimize import brentq

def power(n, disc, diff, alpha=.01):
    p = (disc + diff) / (2 * disc)  # share of discordant pairs favouring the new condition
    total = 0.0
    for m in range(n + 1):
        w = binom.pmf(m, n, disc)
        if w < 1e-12 or m == 0:
            continue
        k = int(binom.ppf(alpha / 2, m, .5))
        while k >= 0 and binom.cdf(k, m, .5) > alpha / 2:
            k -= 1
        if k >= 0:
            total += w * (binom.cdf(k, m, p) + binom.sf(m - k - 1, m, p))
    return total

for n in (150, 300, 500):
    row = []
    for disc in (.1, .2, .3):
        row.append(next(d / 1000 for d in range(5, int(disc * 1000) + 1, 5) if power(n, disc, d / 1000) >= .8) * 100)
    print(n, "questions, MDE (points) at 10/20/30% discordant:", row)
crit = t.ppf(.975, 18)
d = brentq(lambda d: nct.sf(crit, 18, d * 5 ** .5) + nct.cdf(-crit, 18, d * 5 ** .5) - .8, .5, 3)
print("two groups of 10, detectable d =", round(d, 3))
