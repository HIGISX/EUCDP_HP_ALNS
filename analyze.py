"""Analyze the 27-instance benchmark and plot mean incumbent costs."""
from run import B, MAIN, verify, load_instance
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def test(v):
    v = np.array(v)
    v = v[abs(v) > 1e-06]
    r = (rankdata(abs(v)) * 2).round().astype(int)
    w = min(r[v > 0].sum(), r[v < 0].sum())
    c = np.array([1], dtype=np.int64)
    for j in r:
        c = np.pad(c, (0, j)) + np.pad(c, (j, 0))
    return (w / 2, min(1.0, 2 * c[:w + 1].sum() / 2 ** len(r)))


def compare(g, ref='Full'):
    stats = []
    for j in g:
        if j == ref:
            continue
        v = g[j] - g[ref]
        stats.append([j, g[j].mean(), sum(v > 1e-06), sum(abs(v) <= 1e-06), sum(v < -1e-06), 100 * (v / g[j]).mean(), *test(v)])
    a = pd.DataFrame(stats, columns=['method', 'mean', 'win', 'tie', 'loss', 'red_pct', 'W', 'p'])
    order = a.p.argsort().to_numpy()
    a.loc[order, 'Holm'] = np.minimum(1, np.maximum.accumulate(a.p.to_numpy()[order] * np.arange(len(a), 0, -1)))
    return a


def plot(series, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1))
    curve = []
    for ax, (n, limit) in zip(axs, B.items()):
        inset = ax.inset_axes([0.41, 0.46, 0.54, 0.5])
        start = max((t[0, 0] for m in MAIN[:4] for t in series[n, m]))
        for m, name, color, style in zip(MAIN, ['MS-ALNS', 'DA-ALNS', 'Adapted SISSRs', 'HP-ALNS'], ['#715597', '#00816A', '#CE7A19', '#174988'], ['--', ':', '-.', '-']):
            runs = series[n, m]
            assert len(runs) == 45
            grid = np.unique([start, limit / 2, limit] + [t for r in runs for t, c in r if t >= start])
            grid = grid[grid >= start]
            mean = np.mean([r[np.searchsorted(r[:, 0], grid, side='right') - 1, 1] for r in runs], axis=0)
            curve.extend(zip([n] * len(grid), [m] * len(grid), grid, mean))
            for target in (ax, inset):
                target.step(grid, mean, where='post', color=color, ls=style, label=name, lw=1.5)
        inset.set_xlim(limit / 2, limit)
        v = [v for n0, m, t, v in curve if n0 == n and t >= limit / 2]
        pad = max(1, (max(v) - min(v)) * 0.1)
        inset.set_ylim(min(v) - pad, max(v) + pad)
        inset.tick_params(labelsize=7)
        ax.set_xscale('log')
        ax.set_title(f'{n} customers')
        ax.set_xlabel('Process CPU time (s)')
        ax.grid(axis='y', alpha=0.2)
    axs[0].set_ylabel('Mean best-so-far cost (CU)')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / 'convergence.pdf')
    pd.DataFrame(curve, columns=['n', 'method', 'cpu_s', 'mean_cost']).to_csv(out / 'curves.csv', index=False)


def main(folder):
    paths = Path('data')
    cases = {p.stem: load_instance(p) for p in paths.glob('*.json')}
    stats = []
    series = {}
    for file in sorted(folder.glob('*.json')):
        z = json.loads(file.read_text())
        x = cases[z['instance']]
        m = z['method']
        assert z['budget'] == B[x.n] and z['n'] == x.n
        v = verify(x, z['events'])
        series.setdefault((x.n, m), []).append(np.array([e[:2] for e in z['events']]))
        stats.append([x.instance_id, x.n, z['seed'], m, z['events'][-1][1], v['num_ev_routes'], v['num_uav_customers'], v['ev_distance'] * x.params['rho'], v['uav_distance']])
    df = pd.DataFrame(stats, columns=['id', 'n', 'seed', 'method', 'cost', 'routes', 'sorties', 'ground', 'air'])
    a = df.pivot(index=['id', 'n', 'seed'], columns='method', values='cost')
    needed = MAIN
    assert set(needed) <= set(a.columns) and set(a.index.get_level_values('id')) == set(cases)
    assert not a.isna().any().any() and a.groupby('id').size().eq(5).all()
    assert set(df.seed) == set(range(2026, 2031))
    means = a.groupby(['id', 'n']).mean()
    out = Path('output') / ('summary_' + folder.stem)
    out.mkdir(exist_ok=True, parents=True)
    df.to_csv(out / 'runs.csv', index=False)
    means.to_csv(out / 'by_instance.csv')
    print(len(df), 'validated trajectories')
    print(means.mean())
    names = ['Full', 'Dual', 'Extended', 'MS']
    for k, labels in [('table2', names), ('table4', ['Full', *MAIN[4:]])]:
        result = compare(means[labels])
        print(result)
        result.to_csv(out / (k + '.csv'), index=False)
    main = means[MAIN[:4]]
    main.groupby(level='n').mean().to_csv(out / 'table3_size.csv')
    main.groupby(main.index.get_level_values('id').str.split('-').str[0]).mean().to_csv(out / 'table3_layout.csv')
    plot(series, out)


if __name__ == '__main__':
    if len(list(Path('output/study').glob('*.json'))) != 1080:
        raise SystemExit('Complete python run.py study before running this script.')
    main(Path('output/study'))
