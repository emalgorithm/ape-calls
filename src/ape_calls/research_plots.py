"""Shared publication-quality renderers; identical figures for paper and web."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from .research import (SPECIES_ORDER, SPECIES_COLORS, SEMANTIC_KEYS, ACOUSTIC_KEYS, CONTEXT_COLOR, ACOUSTIC_COLOR, TRUE_FRIEND_COLOR,
                       SCORE_COLORS, MODALITY_COLORS, ASSOCIATION_STOPS, overview_summary)


def use_paper_fonts():
    """Every figure uses the paper's LaTeX font (TeX Gyre Pagella, the Palatino of the text), with true italics."""
    import shutil
    import subprocess
    import matplotlib.font_manager as font_manager
    for face in ('regular', 'italic', 'bold', 'bolditalic') if shutil.which('kpsewhich') else ():  # needs a TeX installation
        found = subprocess.run(['kpsewhich', f'texgyrepagella-{face}.otf'], capture_output=True, text=True).stdout.strip()
        if found:
            font_manager.fontManager.addfont(found)
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Pagella', 'Palatino', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix', 'pdf.fonttype': 3})


use_paper_fonts()


def save(fig, directory, stem, formats=('svg', 'pdf', 'png')):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Type 3 embeds the OpenType (CFF) paper font cleanly in PDF; SVG keeps text as text for the website
    with plt.rc_context({'svg.fonttype': 'none', 'pdf.fonttype': 3}):
        for suffix in formats:
            fig.savefig(directory/f'{stem}.{suffix}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def clean(ax):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#c6d4d6')
    ax.tick_params(length=0, colors='#53676c', labelsize=9)
    ax.set_axisbelow(True)


def _repertoire_panel(ax, kind, summary):
 colors = [SPECIES_COLORS[sp] for sp in SPECIES_ORDER]
 ax.spines[['top','right','left']].set_visible(False)
 ax.spines['bottom'].set_color('#cbd5d5');ax.tick_params(length=0,pad=5)
 ax.set_axisbelow(True);ax.grid(axis='y',color='#e6ebeb',linewidth=.5)
 if kind=='repertoire':
  vals=[summary['species_counts'][sp] for sp in SPECIES_ORDER]
  ax.bar(np.arange(4),vals,width=.42,color=colors)
  ax.set_xticks(np.arange(4),SPECIES_ORDER);ax.set_ylim(0,32);ax.set_yticks([0,15,30]);ax.set_ylabel('Call types')
  for i,v in enumerate(vals):ax.text(i,v+.7,str(v),ha='center',fontsize=9)
 else:
  keys=SEMANTIC_KEYS if kind=='semantic' else ACOUSTIC_KEYS
  x=np.arange(len(keys))
  for i,sp in enumerate(SPECIES_ORDER):
   bars=ax.bar(x+(i-1.5)*.18,np.array(summary['keyword_proportions'][kind][sp])*100,width=.16,color=colors[i])
   for key,bar in zip(keys,bars):bar.set_gid(f'keyword-{kind}-{sp}-{key}')
  ax.set_xticks(x,keys);ax.set_ylim(0,100);ax.set_yticks([0,50,100]);ax.set_ylabel('Call types (%)')


def repertoire_plots(df, directory, legend_panel='repertoire', formats=('svg', 'pdf', 'png'), web_titles=False):
    summary = overview_summary(df)
    with plt.rc_context({'font.size': 8, 'text.color': '#25383d',
                         'axes.labelcolor': '#53676c', 'xtick.color': '#53676c',
                         'ytick.color': '#53676c'}):
        for kind, stem in [('repertoire', 'repertoire_call_counts_by_species'),
                           ('semantic', 'repertoire_semantic_keyword_composition'),
                           ('acoustic', 'repertoire_acoustic_keyword_composition')]:
            fig, ax = plt.subplots(figsize=(7.1, 1.8 if kind == legend_panel else 1.55), layout='constrained')
            _repertoire_panel(ax, kind, summary)
            if web_titles and kind != 'repertoire':
                ax.set_title('Context of use' if kind == 'semantic' else 'Acoustic form',
                             loc='center', fontsize=10, fontweight='medium', pad=10)
            if kind == legend_panel:
                fig.legend(handles=[Patch(color=SPECIES_COLORS[sp], label=sp) for sp in SPECIES_ORDER],
                           loc='outside upper center', ncol=4, frameon=False, fontsize=8)
            save(fig, directory, stem, formats)


def matrix_plot(matrix, labels, modality, directory, stem):
    fig, ax = plt.subplots(figsize=(6.2, 5.8), layout='constrained')
    cmap = LinearSegmentedColormap.from_list(modality, SCORE_COLORS[modality])
    image = ax.imshow(matrix, cmap=cmap, vmin=1, vmax=5, interpolation='nearest')
    counts = [sum(label.split(':', 1)[0] == sp for label in labels) for sp in SPECIES_ORDER]
    ends = np.cumsum(counts)
    starts = np.r_[0, ends[:-1]]
    centers = (starts + ends - 1)/2
    # Species guides sit entirely outside the score image, with a visible gap.
    for start, count, sp in zip(starts, counts, SPECIES_ORDER):
        lo, size = start / len(labels), count / len(labels)
        ax.add_patch(Rectangle((lo, -0.018), size, 0.009, transform=ax.transAxes,
                               color=SPECIES_COLORS[sp], linewidth=0, clip_on=False))
        ax.add_patch(Rectangle((-0.018, 1-lo-size), 0.009, size, transform=ax.transAxes,
                               color=SPECIES_COLORS[sp], linewidth=0, clip_on=False))
    ax.set_xticks(centers, SPECIES_ORDER, fontsize=10)
    ax.set_yticks(centers, SPECIES_ORDER, fontsize=10, rotation=90, va='center')
    for boundary in ends[:-1]-.5:
        ax.axhline(boundary, color='white', linewidth=1)
        ax.axvline(boundary, color='white', linewidth=1)
    for ticks in (ax.get_xticklabels(), ax.get_yticklabels()):
        for tick, sp in zip(ticks, SPECIES_ORDER):
            tick.set_color(SPECIES_COLORS[sp])
    ax.tick_params(length=0, pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, orientation='horizontal', location='bottom', shrink=.5, aspect=25, pad=.04, ticks=range(1, 6))
    bar.set_label('Mean agent score', fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, length=0)
    save(fig, directory, stem)


PAIR_COLORS = ['#332288', '#88CCEE', '#117733', '#DDCC77', '#CC6677', '#AA4499']  # Tol muted: distinct under colour blindness


def enrichment_plot(enrichment, directory, stem, formats=('svg', 'pdf', 'png')):
    """Pairs similar in both dimensions relative to chance, within and across species."""
    from matplotlib.lines import Line2D
    t = np.array(enrichment['thresholds'])
    groups = enrichment['groups']
    pairs = [f'{SPECIES_ORDER[a]}-{SPECIES_ORDER[b]}' for a in range(4) for b in range(a+1, 4)]
    panels = [('Within species', 'within', [(sp, sp, SPECIES_COLORS[sp]) for sp in SPECIES_ORDER]),
              ('Across species', 'across', [(g, g.replace('-', '–'), c) for g, c in zip(pairs, PAIR_COLORS)])]
    with plt.rc_context({'font.size': 8, 'axes.labelcolor': '#25383d'}):
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True, layout='constrained')
        for ax, (title, pooled, subs) in zip(axes, panels):
            for key, label, color in subs:
                g = groups[key]
                e = np.array(g['expected']); ok = e >= 1
                ax.plot(t[ok], np.array(g['observed'])[ok]/e[ok], '-', color=color, lw=1.1, alpha=.8, label=label)
            g = groups[pooled]
            e = np.array(g['expected']); ok = e >= 1
            ax.fill_between(t[ok], np.array(g['low'])[ok]/e[ok], np.array(g['high'])[ok]/e[ok], color='grey', alpha=.18, lw=0)
            ax.plot(t[ok], np.array(g['observed'])[ok]/e[ok], 'o-', color='k', ms=3, lw=1.6, label='All pairs')
            ax.axhline(1, color='k', lw=.7, ls='--')
            ax.set_title(title, fontsize=9)
            ax.set_xlabel('Threshold t (both similarity scores > t)')
            ax.spines[['top', 'right']].set_visible(False)
            handles, labels = ax.get_legend_handles_labels()
            handles.append((Patch(color='grey', alpha=.18, lw=0), Line2D([], [], color='k', lw=.7, ls='--')))
            labels.append('Chance (95% interval)')
            ax.legend(handles, labels, frameon=False, fontsize=6, loc='upper left')
        axes[0].set_ylabel('Enrichment over chance (×)')
        for ax, letter in zip(axes, 'ab'):
            ax.text(-.12, 1.06, letter, transform=ax.transAxes, fontweight='bold')
        save(fig, directory, stem, formats)


def audio_check_plot(audio, directory, stem, formats=('svg', 'pdf', 'png'), web=False):
    """Audio similarity of cross-species pairs (percentile, averaged over the four-model references) by the agents'
    acoustic score: boxes, interquartile range; line, median (whiskers would span nearly 0-100 at every score).
    web: the Method page version, sized and titled like one panel of the expert-validation figure beside it."""
    from matplotlib.colors import to_rgba
    bins = audio['bins']
    with plt.rc_context({'font.size': 8, 'axes.labelcolor': '#25383d'}):
        if web:
            plt.rcParams.update({'axes.labelcolor': 'black'})
        fig, ax = plt.subplots(figsize=(2.4, 2.26) if web else (2.7, 2.5), layout=None if web else 'constrained')
        ax.boxplot([b['values'] for b in bins], positions=range(len(bins)), widths=.5, whis=0, showfliers=False,
                   showcaps=False, patch_artist=True, whiskerprops=dict(lw=0),
                   boxprops=dict(facecolor=to_rgba(ACOUSTIC_COLOR, .15), edgecolor=ACOUSTIC_COLOR, lw=1.1),
                   medianprops=dict(color=ACOUSTIC_COLOR, lw=2), zorder=3)
        ax.axhline(50, color='grey', lw=.8, ls='--', zorder=1)
        ax.set_xticks(range(len(bins)), [('≥4' if b['score'] == 4 else str(b['score'])) + ('' if web else f"\n(n = {b['n']})") for b in bins])
        ax.set(xlim=(-.5, len(bins) - .5), ylim=(0, 100), yticks=[0, 25, 50, 75, 100],
               xlabel='Agent acoustic score', ylabel='Audio similarity (percentile)')
        ax.spines[['top', 'right']].set_visible(False)
        if web:
            ax.set_title(' ', fontsize=8)  # blank, so the plot lines up with the titled expert panels
            ax.set(xlabel='Description-based score', ylabel='Recording-based score (percentile)')
            fig.tight_layout()
        save(fig, directory, stem, formats)


def validation_plot(items, scores, directory, stem, formats=('pdf',), letters=True):
    """Mean agent score against the expert's blind rating of the same pairs, per dimension (boxes: quartiles; dots: pairs).
    letters=False drops the panel letters (the website titles the panels itself)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from .agents import expert_stats
    with plt.rc_context():
        plt.rcdefaults()  # independent of the settings left by the other figures
        use_paper_fonts()
        plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
        colors = {'semantic': CONTEXT_COLOR, 'acoustic': ACOUSTIC_COLOR}
        titles = {'semantic': 'Context of use', 'acoustic': 'Acoustic form'}
        fig = Figure(figsize=(4.8, 2.4))
        FigureCanvasAgg(fig)  # the layout is measured with this renderer, whatever the interactive backend
        ax = fig.subplots(1, 2)
        jit = np.random.default_rng(1)
        for k, d in enumerate(('semantic', 'acoustic')):
            st, e, mean = expert_stats([v for v in items if v['dimension'] == d], scores)
            lv = [v for v in range(1, 6) if (e == v).any()]
            ax[k].boxplot([mean[e == v] for v in lv], positions=lv, widths=.5, whis=1.5, showfliers=False, patch_artist=True,
                          boxprops=dict(facecolor='none', edgecolor='0.35', lw=.8), whiskerprops=dict(color='0.35', lw=.8),
                          capprops=dict(color='0.35', lw=.8), medianprops=dict(color='k', lw=1.5))
            ax[k].scatter(e+jit.uniform(-.08, .08, len(e)), mean, s=9, color=colors[d], alpha=.6, lw=0, zorder=3)
            ax[k].plot([1, 5], [1, 5], ls='--', color='grey', lw=.8)
            ax[k].set(xticks=range(1, 6), yticks=range(1, 6), xlim=(.5, 5.5), ylim=(.8, 5.2), xlabel='Expert score', title=f'{titles[d]} ($\\rho$ = {st["spearmanVsMean"]:.2f})')
            ax[k].title.set_fontsize(8)
        ax[0].set_ylabel('Mean agent score')
        marks = [ax[k].text(-.14, 1.08, t, transform=ax[k].transAxes, fontweight='bold', fontsize=9) for k, t in enumerate('ab')]
        fig.tight_layout()
        if not letters:  # same layout with and without the letters
            for mark in marks:
                mark.remove()
        Path(directory).mkdir(parents=True, exist_ok=True)
        for suffix in formats:
            fig.savefig(Path(directory)/f'{stem}.{suffix}', bbox_inches='tight')


def keyword_lor_plot(ordinal, directory, stem, limit=2.0):
    """Log odds that calls used in a context have each acoustic feature, against all other calls (paper Figure 4;
    the website draws the same values interactively from research.json keywords.ordinal)."""
    lor, qv = (np.asarray(ordinal[k], float) for k in ('lor', 'q_values'))
    contexts, poles = ordinal['semantic_keys'], [p['pole'] for p in ordinal['poles']]
    cmap = LinearSegmentedColormap.from_list('association', ASSOCIATION_STOPS)
    fig, ax = plt.subplots(figsize=(4.8, 4.2), layout='constrained')
    image = ax.imshow(np.clip(lor, -limit, limit), cmap=cmap, vmin=-limit, vmax=limit, aspect='auto')
    for (i, j), q in np.ndenumerate(qv):  # * significant after false-discovery-rate correction
        if q < .05:
            ax.text(j, i, '*', ha='center', va='center', fontsize=14, color='white' if abs(lor[i, j]) > limit*.55 else '#18323a')
    ax.set_xticks(range(len(poles)), poles, fontsize=9, rotation=30, ha='right', rotation_mode='anchor')
    ax.set_yticks(range(len(contexts)), contexts, fontsize=9)
    ax.set_xticks(np.arange(-.5, len(poles)), minor=True); ax.set_yticks(np.arange(-.5, len(contexts)), minor=True)
    ax.grid(which='minor', color='white', lw=1.5); ax.tick_params(which='both', length=0)
    for label in ax.get_xticklabels():
        label.set_color(ACOUSTIC_COLOR)
    for label in ax.get_yticklabels():
        label.set_color(CONTEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, orientation='horizontal', fraction=.06, pad=.04, shrink=.9, ticks=[-2, -1, 0, 1, 2])
    bar.set_ticklabels(['−2\nless often', '−1', '0', '+1', '+2\nmore often'])
    bar.set_label('Log odds ratio', fontsize=8.5)
    bar.outline.set_visible(False); bar.ax.tick_params(length=0, labelsize=8)
    save(fig, directory, stem)


def sound_context_plot(df, matrices, coverage, enrichment, false_friends, semantic_friends, directory, stem, formats=('svg', 'pdf', 'png')):
    """Figure 3 as three panel files ({stem}_a/b/c) with identical height and plot area, so LaTeX subfigures align.
    (a) Share of calls with a counterpart in other species, context beside acoustics.
    (b) Every cross-species pair by context and acoustic similarity, with true friends and acoustic and semantic false friends.
    (c) Pairs above t on both dimensions relative to chance, within and across species."""
    from matplotlib.lines import Line2D
    n = len(df)
    height, bottom, top = 2.25, .48, .12          # inches: shared by every panel
    left = .58

    def panel(width, square=False):
        fig = plt.figure(figsize=(width, height))
        h = height - bottom - top
        w = h if square else width - left - .1
        ax = fig.add_axes([left / width, bottom / height, w / width, h / height])
        ax.spines[['top', 'right']].set_visible(False)
        return fig, ax

    anchors = {}

    def locate(fig, ax, x, y):
        fx, fy = fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
        return round(float(fx), 4), round(float(fy), 4)

    def out(fig, suffix):
        directory_ = Path(directory); directory_.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({'svg.fonttype': 'none', 'pdf.fonttype': 3}):
            for fmt in formats:
                fig.savefig(directory_ / f'{stem}_{suffix}.{fmt}', dpi=300, facecolor='white')
        plt.close(fig)

    with plt.rc_context({'font.size': 8, 'axes.labelcolor': '#25383d'}):
        # (a) coverage: grouped bars; the full bar counts counterparts scoring > 3, its dark part those scoring > 4
        fig, ax = panel(2.4)
        x = np.arange(3)
        for k, modality in enumerate(('semantic', 'acoustic')):
            strict = np.array(coverage[modality]['4']) / n
            broad = np.array(coverage[modality]['3']) / n
            pos = x + (k - .5) * .38
            ax.bar(pos, strict, width=.36, color=MODALITY_COLORS[modality], zorder=3)
            ax.bar(pos, broad - strict, bottom=strict, width=.36, color=MODALITY_COLORS[modality + '_light'], zorder=3)
            for p, b in zip(pos, broad):
                ax.text(p, b + .02, f'{b:.0%}', ha='center', fontsize=6.5, color='#18323a')
        ax.set_xticks(x, ['≥2', '≥3', '4'])
        ax.set_yticks(np.arange(0, 1.01, .2), ['0%', '20%', '40%', '60%', '80%', '100%'])
        ax.set_ylim(0, 1.42)
        ax.spines['left'].set_bounds(0, 1)
        ax.set_xlabel('Species represented')
        ax.set_ylabel('Proportion of calls')
        ax.grid(axis='y', color='#e5ecec', linewidth=.6)
        ax.legend(handles=[Patch(color=CONTEXT_COLOR, label='Context, score > 4'),
                           Patch(color=MODALITY_COLORS['semantic_light'], label='Context, score > 3'),
                           Patch(color=ACOUSTIC_COLOR, label='Acoustic, score > 4'),
                           Patch(color=MODALITY_COLORS['acoustic_light'], label='Acoustic, score > 3')],
                  frameon=False, fontsize=6, loc='upper right', bbox_to_anchor=(1.04, 1.02), ncol=2, columnspacing=.6,
                  handlelength=1.1, handletextpad=.4, borderaxespad=0)
        out(fig, 'a')

        # (b) every cross-species pair; each corner compared with its own chance expectation
        fig, ax = panel(.58 + (2.25 - .48 - .12) + .14, square=True)
        species = df.species.to_numpy()
        iu = np.triu_indices(n, 1)
        across = species[iu[0]] != species[iu[1]]
        sem, aco = matrices['semantic'][iu][across], matrices['acoustic'][iu][across]
        jitter = np.random.default_rng(0).uniform(-.08, .08, (2, len(sem)))
        ax.scatter(sem + jitter[0], aco + jitter[1], s=3, color='#7d8d90', alpha=.25, lw=0, zorder=2)
        t = list(enrichment['thresholds'])
        g = enrichment['groups']['across']
        o4, e4 = g['observed'][t.index(4)], g['expected'][t.index(4)]
        backing = dict(fc='white', ec='none', alpha=.8, pad=.6)
        ax.add_patch(Rectangle((4, 4), 1.2, 1.2, fill=False, ec=TRUE_FRIEND_COLOR, lw=1.4, zorder=3))
        ax.set_xlim(.8, 5.2); ax.set_ylim(.8, 5.2)
        anchors['b'] = locate(fig, ax, 5.2, 4.6)
        ax.text(4.6, 3.92, f'True friends\n{o4 / e4:.1f}× chance', fontsize=6.3, color=TRUE_FRIEND_COLOR, ha='center', va='top',
                linespacing=1.15, zorder=4, bbox=backing)
        lo, hi = false_friends['semantic_below'], false_friends['acoustic_above']
        ax.add_patch(Rectangle((.8, hi), lo - .8, 5.2 - hi, fill=False, ec=ACOUSTIC_COLOR, lw=1.4, zorder=3))
        ax.text((.8 + lo) / 2, hi - .08, f'Acoustic\nfalse friends\n{false_friends["ratio"]:.2f}× chance', fontsize=6.3, color=ACOUSTIC_COLOR,
                ha='center', va='top', linespacing=1.15, zorder=4, bbox=backing)
        hi, lo = semantic_friends['semantic_above'], semantic_friends['acoustic_below']
        ax.add_patch(Rectangle((hi, .8), 5.2 - hi, lo - .8, fill=False, ec=CONTEXT_COLOR, lw=1.4, zorder=3))
        ax.text((hi + 5.2) / 2, lo + .08, f'Semantic\nfalse friends\n{semantic_friends["ratio"]:.2f}× chance', fontsize=6.3, color=CONTEXT_COLOR,
                ha='center', va='bottom', linespacing=1.15, zorder=4, bbox=backing)
        ax.set_xlim(.8, 5.2); ax.set_ylim(.8, 5.2)
        ax.set_xticks(range(1, 6)); ax.set_yticks(range(1, 6))
        ax.set_xlabel('Context similarity'); ax.set_ylabel('Acoustic similarity')
        ax.grid(color='#e5ecec', linewidth=.6)
        out(fig, 'b')

        # (c) enrichment, within and across species on the same axes
        fig, ax = panel(2.15)
        tt = np.array(t)
        for key, label, color in [('across', 'Across species', TRUE_FRIEND_COLOR), ('within', 'Within species', '#7d8d90')]:
            g = enrichment['groups'][key]
            e = np.array(g['expected']); ok = e >= 1
            ax.fill_between(tt[ok], np.array(g['low'])[ok] / e[ok], np.array(g['high'])[ok] / e[ok], color=color, alpha=.12, lw=0)
            ax.plot(tt[ok], np.array(g['observed'])[ok] / e[ok], 'o-', color=color, ms=3, lw=1.4, label=label)
        g = enrichment['groups']['across']
        ax.set_xlim(tt.min() - .12, tt.max() + .12)
        ax.set_ylim(top=max(np.array(g['observed'])[np.array(g['expected']) >= 1] / np.array(g['expected'])[np.array(g['expected']) >= 1]) * 1.08)
        anchors['c'] = locate(fig, ax, 4, g['observed'][t.index(4)] / g['expected'][t.index(4)])
        ax.axhline(1, color='k', lw=.7, ls='--')
        handles, labels = ax.get_legend_handles_labels()
        handles.append((Patch(color='grey', alpha=.18, lw=0), Line2D([], [], color='k', lw=.7, ls='--')))
        labels.append('Chance (95%)')
        ax.legend(handles, labels, frameon=False, fontsize=6, loc='upper left')
        ax.set_xlabel('Threshold t (both sim. scores > t)')
        ax.set_ylabel('Enrichment over chance (×)')
        out(fig, 'c')
        # Where the close-match corner of (b) and its t = 4 point in (c) sit, as fractions of each panel image
        (Path(directory) / f'{stem}_anchors.tex').write_text(
            '% Generated by sound_context_plot: positions as fractions of panel width and height\n'
            + ''.join(f'\\def\\sc{key.upper()}{axis}{{{value}}}\n' for key, xy in anchors.items() for axis, value in zip('xy', xy)))
