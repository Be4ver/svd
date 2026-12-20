#!/usr/bin/env python3
"""Check the archived 8000-by-8000 sweep counts. Pass --plot to redraw the report figure."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / 'evidence/aspect/history8000'


def read_sweeps(folder):
    def rows(name):
        with (folder / name).open(encoding='utf-8-sig', newline='') as fp:
            return list(csv.DictReader(fp))

    cases = rows('cases.csv')
    sweeps = rows('sweeps.csv')
    result = {}
    for c in cases:
        key = int(c['kappa_target'])
        series = [r for r in sweeps if r['case_id'] == c['case_id']]
        if key in result or [int(r['sweep']) for r in series] != list(range(1, int(c['fp32_sweeps'])+1)):
            raise ValueError('duplicated or missing sweep')
        for r in series:
            a = {k: int(v) for k, v in r.items()}
            if not (a['kappa_target'] == key and min(a.values()) >= 0 and
                    a['gram_calls'] + a['cached_pairs'] == a['candidate_pairs'] == 250*249//2 and
                    a['gram_calls'] == a['gram_no_update'] + a['block_updates'] and
                    a['block_updates'] == a['withU_q_updates'] and a['noU_q_updates'] == 0):
                raise ValueError('inconsistent pair counts')
        if (int(series[-1]['block_updates']) or any(int(r['block_updates']) == 0 for r in series[:-1])
                or int(c['first_sweep_block_updates']) != int(series[0]['block_updates'])):
            raise ValueError('inconsistent convergence')
        for k in ('candidate_pairs', 'gram_calls', 'cached_pairs', 'block_updates', 'withU_q_updates'):
            column = 'fp32_'+k if k in ('candidate_pairs', 'gram_calls') else k
            if sum(int(r[k]) for r in series) != int(c[column]):
                raise ValueError('inconsistent total for '+column)
        for mode in ('withU', 'noU'):
            residual = float(c[mode+'_total_ms'])-float(c[mode+'_fp32_ms'])-float(c[mode+'_other_ms'])
            if abs(residual) > 1e-4:
                raise ValueError('inconsistent times for '+mode)
        result[key] = [int(r['block_updates']) for r in series]
    if sorted(result) != [100, 10000, 1000000, 100000000] or sum(map(len, result.values())) != len(sweeps):
        raise ValueError('incomplete or extraneous cases')
    return result


def draw(series, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    families = {f.name for f in font_manager.fontManager.ttflist}
    options = ['Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'SimHei']
    font = next((name for name in options if name in families), None)
    if not font:
        raise RuntimeError('Plotting requires one Chinese font from '+', '.join(options))
    plt.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'font.size': 11, 'text.color': '#172536',
                         'axes.labelcolor': '#35465b', 'xtick.color': '#35465b', 'ytick.color': '#35465b'})
    fig, ax = plt.subplots(figsize=(10.2, 4.65), dpi=175)
    fig.subplots_adjust(left=.10, right=.965, top=.77, bottom=.16)
    fig.text(.05, .91, '8000 × 8000  每轮执行 FP32 旋转的块对数', fontsize=16, weight='bold')
    fig.text(.05, .825, 'Ascend 910B3  ·  CUBE 负载均衡版  ·  每轮共 31,125 个候选块对',
             color='#475a70', fontsize=10.5)
    palette = ['#17528e', '#a05210', '#087868', '#803b92']
    marks = ['o', 's', '^', 'D']
    for i, (key, values) in enumerate(sorted(series.items())):
        legend = r'$\kappa=10^{'+str(len(str(key))-1)+'}$'
        ax.plot(range(1, len(values)+1), values, color=palette[i], linewidth=2,
                marker=marks[i], ms=5.1, label=legend, clip_on=False, zorder=4-i*.1)
    ax.set_xlim(.8, 15.25)
    ax.set_xticks(range(1, 16))
    ticks = [0, 5000, 10000, 15000, 20000]
    ax.set_yticks(ticks, [f'{v:,}' for v in ticks])
    ax.set_ylim(0, 20750)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#d7dfe8', linewidth=.9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_xlabel('FP32 扫描轮次', labelpad=7)
    ax.legend(loc='upper right', ncol=1, frameon=False, borderpad=0, handlelength=2.5)
    fig.savefig(output, metadata={'Software': 'plot_sweeps.py'})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=HISTORY)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'docs'/'fp32-sweeps.png')
    args = parser.parse_args()
    data = read_sweeps(args.history)
    print('verified sweeps', sum(map(len, data.values())))
    if args.plot:
        draw(data, args.output)
