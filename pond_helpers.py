"""Helper code for the pond puzzle.

Method: k means on the reads (every letter mismatch counts the same), tried
for k = 6..15. Skip any k with a group under 5 reads. For each k, find the
loosest group: the one whose reads differ most, on average, from its typical
read (mean_worst). Pick the k with the lowest mean_worst; on a tie, the
smallest k. Each species' share is its group's reads / all reads.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans

from pond import Pond

BLUE, INK, MUTED, GRID = '#257de0', '#191919', '#666666', '#e5e5e5'


# ---- the method ----

def encode(reads: pd.DataFrame) -> np.ndarray:
    """Each position becomes 4 columns (is it A? C? G? T?), so two reads
    that differ at m positions are the same distance apart no matter which
    letters differ (squared distance = 2 * m)."""
    letters = reads.to_numpy()
    return np.concatenate([(letters == b) for b in 'ACGT'], axis=1).astype(float)


def to_codes(reads: pd.DataFrame) -> np.ndarray:
    """Letters A, C, G, T -> 0, 1, 2, 3."""
    return np.searchsorted(np.array(list('ACGT')), reads.to_numpy())


def typical_read(codes: np.ndarray) -> np.ndarray:
    """Most common letter at each position across a group's reads."""
    counts = np.stack([(codes == b).sum(axis=0) for b in range(4)])
    return counts.argmax(axis=0)


def cluster(reads, k, seed=0, n_init=30) -> np.ndarray:
    """Standard k means with k groups, best of n_init random restarts."""
    return KMeans(n_clusters=k, n_init=n_init,
                  random_state=seed).fit_predict(encode(reads))


def group_stats(reads, k, seed=0) -> dict:
    """Group the reads into k groups and describe them. A read's 'diff' is
    how many letters it differs from its group's typical read."""
    codes = to_codes(reads)
    label = cluster(reads, k, seed)
    sizes, means = [], []
    for g in np.unique(label):
        m = label == g
        sizes.append(m.sum())
        means.append((codes[m] != typical_read(codes[m])).sum(axis=1).mean())
    return {'k': k, 'size_min': min(sizes), 'mean_diff_avg': np.mean(means),
            'mean_diff_worst': max(means), 'label': label}


def pick_k(reads, ks=range(6, 16), min_reads=5, decimals=2, seed=0):
    """Pick k: among k with no group under min_reads, lowest mean_diff_worst
    (rounded to `decimals`); on a tie, the smallest k.
    Returns (k, label, table of stats per k)."""
    stats = [group_stats(reads, k, seed) for k in ks]
    ok = [s for s in stats if s['size_min'] >= min_reads]
    low = round(min(s['mean_diff_worst'] for s in ok), decimals)
    pick = min((s for s in ok if round(s['mean_diff_worst'], decimals) == low),
               key=lambda s: s['k'])
    table = pd.DataFrame([{c: v for c, v in s.items() if c != 'label'}
                          for s in stats]).round(2)
    return pick['k'], pick['label'], table


def shares(label) -> pd.Series:
    """Fraction of all reads in each group, largest first."""
    s = pd.Series(label).value_counts(normalize=True).rename('share of reads')
    s.index = [f'species {i + 1}' for i in range(len(s))]
    return s


# ---- testing on fresh ponds (never used for tuning: seeds 100-129 were) ----

def _test_one(seed):
    pond = Pond(seed=seed)
    k, label, _ = pick_k(pond.reads)
    score = pond.evaluate(label)
    return {'seed': seed, 'true': score['n_species'], 'picked': int(k),
            'found': score['n_found'], 'extra': score['n_extra'],
            'species_reads': score['species_reads'].tolist(),
            'species_found': score['species_found'].tolist()}


def test_fresh_ponds(seeds, cache='fresh_pond_results.json') -> pd.DataFrame:
    """Run pick_k on each fresh pond and score it with evaluate().
    Slow (minutes), so results are saved to `cache` and reloaded after."""
    seeds = list(seeds)
    if os.path.exists(cache):
        rows = json.load(open(cache))
        if [r['seed'] for r in rows] == seeds:
            return pd.DataFrame(rows)
    rows = Parallel(n_jobs=-1)(delayed(_test_one)(s) for s in seeds)
    json.dump(rows, open(cache, 'w'))
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> dict:
    """Headline numbers from test_fresh_ponds."""
    miss = res.picked - res.true
    n_sp = sum(len(r) for r in res.species_found)
    n_found = sum(sum(r) for r in res.species_found)
    return {'ponds': len(res), 'count exactly right': int((miss == 0).sum()),
            'count too high': int((miss > 0).sum()),
            'count too low': int((miss < 0).sum()),
            'avg count error': round(float(miss.abs().mean()), 2),
            'species found': f'{n_found} of {n_sp} ({n_found / n_sp:.0%})'}


def detection_by_size(res: pd.DataFrame) -> pd.DataFrame:
    """Share of species found, grouped by how many reads they had."""
    sp = pd.DataFrame([(n, f) for _, r in res.iterrows()
                       for n, f in zip(r.species_reads, r.species_found)],
                      columns=['reads', 'found'])
    bins = [0, 10, 20, 30, 50, 100, 2001]
    names = ['under 10', '10-19', '20-29', '30-49', '50-99', '100+']
    sp['size'] = pd.cut(sp.reads, bins, right=False, labels=names)
    return sp.groupby('size', observed=False).found.agg(
        species='count', found_rate='mean').round(2)


# ---- figures ----

def _style(ax):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def plot_count_error(res: pd.DataFrame):
    """Bar chart: how far off the species count was, across fresh ponds."""
    miss = (res.picked - res.true).value_counts().sort_index()
    x = np.arange(miss.index.min(), miss.index.max() + 1)
    y = miss.reindex(x, fill_value=0)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.bar(x, y, width=.7, color=BLUE)
    for xi, yi in zip(x, y):
        if yi:
            ax.text(xi, yi + .8, str(yi), ha='center', color=INK, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f'+{v}' if v > 0 else str(v) for v in x])
    ax.set_xlabel('guessed count minus true count (0 = exactly right)',
                  color=MUTED)
    ax.set_ylabel('ponds', color=MUTED)
    ax.set_title(f'Species count error on {len(res)} fresh ponds',
                 loc='left', color=INK)
    _style(ax)
    plt.show()


def plot_detection(res: pd.DataFrame):
    """Bar chart: share of species found, by how many reads they had."""
    d = detection_by_size(res)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.bar(range(len(d)), d.found_rate * 100, width=.7, color=BLUE)
    for i, (rate, n) in enumerate(zip(d.found_rate, d.species)):
        ax.text(i, rate * 100 + 2, f'{rate:.0%}\n(n={n})', ha='center',
                color=INK, fontsize=8)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d.index)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel('reads from the species (out of 2000)', color=MUTED)
    ax.set_ylabel('% of species found', color=MUTED)
    ax.set_title('Share of species found, by reads per species', loc='left', color=INK)
    _style(ax)
    plt.show()
