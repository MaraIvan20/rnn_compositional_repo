"""Shared plotting configuration and schematic drawing utilities."""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager


INK = '#20252B'
GRAY = '#6F7780'
LIGHT_GRAY = '#D9DEE3'
GRID = '#E8ECEF'


A_COLOR = '#C78FBE'
B_COLOR = '#F0B14A'
C_COLOR = '#73C0D4'


D_COLOR = '#A4689A'
E_COLOR = '#C77E3C'
F_COLOR = '#3F90A7'


PRETRAINED_COLOR = '#2B7A78'
PRETRAINED_FROZEN_COLOR = '#4B81BC'
SCRATCH_COLOR = '#D17C6B'
SCRATCH_FROZEN_COLOR = '#AD5E91'
PLASTIC_LINESTYLE = '-'
FROZEN_LINESTYLE = (0, (7, 3.4))


TRANSFER_FIGSIZE = (10.0, 6.3)
TRANSFER_BASE_FONT = 16.0
TRANSFER_TITLE_FONT = 18.0
TRANSFER_LABEL_FONT = 17.0
TRANSFER_TICK_FONT = 15.0
TRANSFER_LEGEND_FONT = 14.2
TRANSFER_LINEWIDTH = 3.6
TRANSFER_FROZEN_LINEWIDTH = 3.6
TRANSFER_FROZEN_HALO = 1.3


PHASE_BG_A = '#F4EAF2'
PHASE_BG_B = '#FCF3DF'
PHASE_BG_C = '#EAF5F8'
PHASE_BACKGROUNDS = (PHASE_BG_A, PHASE_BG_B, PHASE_BG_C)


HIGHLIGHTS = (
    '#6C4A8E', '#2D6D8C', '#2B7A78', '#C77E3C', '#B2557B', '#5D9E6E'
)


USE_TEX = False

FONT_FAMILY = 'serif'
FONT_SERIF_STACK = [
    'cmr10',
    'CMU Serif',
    'Computer Modern Roman',
    'Latin Modern Roman',
    'STIX Two Text',
    'STIXGeneral',
    'DejaVu Serif',
]
MATH_FONTSET = 'cm'

BASE_FONT = 11.5
TITLE_FONT = 13.0
LABEL_FONT = 12.0
TICK_FONT = 10.7
LEGEND_FONT = 10.4
PANEL_LABEL_FONT = 13.0


SCHEMATIC_FIGSIZE = (19.2, 7.9)
SCHEMATIC_HEADING_FONT = 28.0
SCHEMATIC_ROLE_FONT = 26.0
SCHEMATIC_COUNT_FONT = 26.0
SCHEMATIC_BODY_FONT = 24.0
SCHEMATIC_CORE_TITLE_FONT = 27.0
SCHEMATIC_PHASE_FONT = 25.0
SCHEMATIC_TOKEN_FONT = 27.0
SCHEMATIC_ARROW_LW = 2.6
SCHEMATIC_SYMBOL_SIZE = (0.64, 0.56)
SCHEMATIC_TOKEN_SIZE = (0.59, 0.68)


SCHEMATIC_DEF_HIGHLIGHT_BG = '#F9F1F7'
SCHEMATIC_DEF_HIGHLIGHT_EDGE = '#DEC8DC'

AXES_LINEWIDTH = 0.85
TICK_LENGTH = 3.4
TICK_WIDTH = 0.80
DEFAULT_LINEWIDTH = 2.2
THIN_LINEWIDTH = 1.4
MARKER_SIZE = 4.2

SAVE_DPI = 400


def register_font(font_path: str | None = None) -> str | None:
    """Optionally register a specific font file and return its family name."""
    if font_path is None:
        return None
    p = Path(font_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(p)
    font_manager.fontManager.addfont(str(p))
    return font_manager.FontProperties(fname=str(p)).get_name()


def apply_style(font_path: str | None = None, use_tex: bool | None = None) -> None:
    """Configure plotting parameters."""
    custom_font = register_font(font_path)
    if use_tex is None:
        use_tex = USE_TEX

    serif_stack = [custom_font] if custom_font else []
    serif_stack += FONT_SERIF_STACK

    mpl.rcParams.update({
        'text.usetex': use_tex,
        'font.family': FONT_FAMILY,
        'font.serif': serif_stack,
        'mathtext.fontset': MATH_FONTSET,
        'font.size': BASE_FONT,
        'axes.titlesize': TITLE_FONT,
        'axes.labelsize': LABEL_FONT,
        'xtick.labelsize': TICK_FONT,
        'ytick.labelsize': TICK_FONT,
        'legend.fontsize': LEGEND_FONT,
        'axes.linewidth': AXES_LINEWIDTH,
        'axes.edgecolor': INK,
        'axes.labelcolor': INK,
        'text.color': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'xtick.major.size': TICK_LENGTH,
        'ytick.major.size': TICK_LENGTH,
        'xtick.major.width': TICK_WIDTH,
        'ytick.major.width': TICK_WIDTH,
        'lines.linewidth': DEFAULT_LINEWIDTH,
        'lines.markersize': MARKER_SIZE,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.dpi': SAVE_DPI,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


def apply_transfer_style(font_path: str | None = None) -> None:
    """Configure transfer plots."""
    apply_style(font_path=font_path)
    mpl.rcParams.update({
        'font.size': TRANSFER_BASE_FONT,
        'axes.titlesize': TRANSFER_TITLE_FONT,
        'axes.labelsize': TRANSFER_LABEL_FONT,
        'xtick.labelsize': TRANSFER_TICK_FONT,
        'ytick.labelsize': TRANSFER_TICK_FONT,
        'legend.fontsize': TRANSFER_LEGEND_FONT,
        'lines.linewidth': TRANSFER_LINEWIDTH,
    })


def draw_pretty_recurrent_core(ax, cx: float, cy: float, radius: float = 1.58):
    """Draw an illustrative network. Node positions and connections are schematic, not learned weights."""
    import numpy as np
    from matplotlib.patches import Circle, FancyArrowPatch

    ax.add_patch(Circle((cx, cy), radius,
                        facecolor='#F0F3F6', edgecolor='#C5CFD9',
                        linewidth=1.7, zorder=1))
    points=np.array([
        [-.54, .93], [.24, 1.00], [1.03, .30], [.82, -.71],
        [-.10, -1.05], [-.94, -.57], [-1.05, .36], [0.00, .03],
    ]) * (radius / 1.58)
    points+=np.array([cx, cy])
    arcs=[(0,1,.02),(1,2,-.09),(2,3,.06),(3,4,.03),
          (4,5,.04),(5,6,.08),(6,0,.04),(6,7,-.10),
          (7,2,.10),(5,7,.09),(7,1,-.05)]
    for i,j,rad in arcs:
        a,b=points[i],points[j]
        dv=(b-a)/np.linalg.norm(b-a)
        patch=FancyArrowPatch(tuple(a+.19*dv),tuple(b-.22*dv),
            arrowstyle='-|>', mutation_scale=15.0,
            connectionstyle=f'arc3,rad={rad}',
            linewidth=1.27,color='#97A8B9',zorder=2,
            shrinkA=0,shrinkB=0)
        ax.add_patch(patch)
    for x,y in points:
        ax.add_patch(Circle((x,y), radius=.165*radius/1.58,
                            facecolor='#52759C',edgecolor='#315C85',
                            linewidth=1.1,zorder=4))


PERFORMANCE_COLORS = {
    'train': '#343B43',
    'count_interpolation': '#A76BA4',
    'extrapolation': '#D58F37',
    'compositional': '#328EA8',
    'count_plus_compositional': '#377F7A',
    'extrapolation_plus_compositional': '#D17C6B',
}
PERFORMANCE_LINESTYLES = {
    'train': '-',
    'count_interpolation': '-',
    'extrapolation': (0, (6, 3)),
    'compositional': '-',
    'count_plus_compositional': '-',
    'extrapolation_plus_compositional': (0, (6, 3)),
}


PERFORMANCE_GROUP_COLORS = {
    'counts': '#A76BA4',
    'symbols': '#328EA8',
    'counts_plus_symbols': '#D17C6B',
}
PERFORMANCE_GROUP_LINESTYLES = {
    'counts': '-',
    'symbols': (0, (7, 3.5)),
    'counts_plus_symbols': (0, (2.1, 2.0)),
}

PERFORMANCE_FIGSIZE = (11.4, 8.2)
PERFORMANCE_ALL_FIGSIZE = (17.3, 9.0)
PERFORMANCE_BASE_FONT = 26.0
PERFORMANCE_TITLE_FONT = 35.0
PERFORMANCE_LABEL_FONT = 32.0
PERFORMANCE_TICK_FONT = 29.0
PERFORMANCE_LEGEND_FONT = 27.0
PERFORMANCE_NOTE_FONT = 22.0
PERFORMANCE_LINEWIDTH = 4.6
PERFORMANCE_SEED_LINEWIDTH = 1.5
PERFORMANCE_SEED_ALPHA = 0.22
PERFORMANCE_SD_ALPHA = 0.09
PERFORMANCE_SPINE_WIDTH = 1.5
PERFORMANCE_GRID_WIDTH = 0.7
PERFORMANCE_FONT_SERIF = ['cmr10', 'CMU Serif', 'Latin Modern Roman', 'STIXGeneral', 'DejaVu Serif']


def apply_performance_style(font_path: str | None = None) -> None:
    """Configure accuracy plots."""
    apply_style(font_path=font_path)
    family = [register_font(font_path)] if font_path else []
    family += PERFORMANCE_FONT_SERIF
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': family,
        'mathtext.fontset': 'cm',
        'font.size': PERFORMANCE_BASE_FONT,
        'axes.titlesize': PERFORMANCE_TITLE_FONT,
        'axes.labelsize': PERFORMANCE_LABEL_FONT,
        'xtick.labelsize': PERFORMANCE_TICK_FONT,
        'ytick.labelsize': PERFORMANCE_TICK_FONT,
        'legend.fontsize': PERFORMANCE_LEGEND_FONT,
        'axes.linewidth': PERFORMANCE_SPINE_WIDTH,
        'xtick.major.width': PERFORMANCE_SPINE_WIDTH,
        'ytick.major.width': PERFORMANCE_SPINE_WIDTH,
        'xtick.major.size': 7.5,
        'ytick.major.size': 7.5,
        'axes.unicode_minus': False,
        'axes.formatter.use_mathtext': True,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


def tidy_axes(ax, add_grid: bool = False, grid_axis: str = 'y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(direction='out', length=TICK_LENGTH, width=TICK_WIDTH)
    if add_grid:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.85)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    return ax


def add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.06):
    ax.text(x, y, label, transform=ax.transAxes, ha='left', va='top',
            fontsize=PANEL_LABEL_FONT, fontweight='bold', color=INK,
            clip_on=False)


def save_figure(fig, out_base: str | Path) -> None:
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(out_base.with_suffix(f'.{ext}'), bbox_inches='tight', pad_inches=0.04)


def phase_spans(n: int, m: int, k: int):
    return (
        (0, n, PHASE_BG_A),
        (n, n + m, PHASE_BG_B),
        (n + m, n + m + k, PHASE_BG_C),
    )


def colours_for_transfer(model_key: str):
    """Return (label, colour, linestyle) for ABC->DEF transfer figures."""
    mapping = {
        'pretrained_finetune': ('ABC-pretrained | recurrent plastic', PRETRAINED_COLOR, PLASTIC_LINESTYLE),
        'pretrained_frozen': ('ABC-pretrained | recurrent frozen', PRETRAINED_FROZEN_COLOR, FROZEN_LINESTYLE),
        'scratch': ('Scratch | recurrent plastic', SCRATCH_COLOR, PLASTIC_LINESTYLE),
        'random_frozen': ('Scratch | recurrent frozen', SCRATCH_FROZEN_COLOR, FROZEN_LINESTYLE),
    }
    if model_key not in mapping:
        raise KeyError(f'Unknown model key: {model_key}')
    return mapping[model_key]


def abc_palette():
    return {'A': A_COLOR, 'B': B_COLOR, 'C': C_COLOR}


def infer_font_name(font_path: str | None = None) -> str:
    if font_path is not None:
        return register_font(font_path) or FONT_SERIF_STACK[0]
    return FONT_SERIF_STACK[0]


__all__ = [
    'INK', 'GRAY', 'LIGHT_GRAY', 'GRID',
    'A_COLOR', 'B_COLOR', 'C_COLOR', 'D_COLOR', 'E_COLOR', 'F_COLOR',
    'PRETRAINED_COLOR', 'PRETRAINED_FROZEN_COLOR', 'SCRATCH_COLOR', 'SCRATCH_FROZEN_COLOR',
    'PLASTIC_LINESTYLE', 'FROZEN_LINESTYLE', 'TRANSFER_FIGSIZE', 'TRANSFER_LINEWIDTH',
    'TRANSFER_FROZEN_LINEWIDTH', 'TRANSFER_FROZEN_HALO', 'apply_transfer_style',
    'PHASE_BG_A', 'PHASE_BG_B', 'PHASE_BG_C', 'PHASE_BACKGROUNDS', 'HIGHLIGHTS',
    'BASE_FONT', 'TITLE_FONT', 'LABEL_FONT', 'TICK_FONT', 'LEGEND_FONT',
    'SCHEMATIC_FIGSIZE', 'SCHEMATIC_HEADING_FONT', 'SCHEMATIC_ROLE_FONT',
    'SCHEMATIC_COUNT_FONT', 'SCHEMATIC_BODY_FONT', 'SCHEMATIC_CORE_TITLE_FONT',
    'SCHEMATIC_PHASE_FONT', 'SCHEMATIC_TOKEN_FONT', 'SCHEMATIC_ARROW_LW',
    'SCHEMATIC_SYMBOL_SIZE', 'SCHEMATIC_TOKEN_SIZE',
    'DEFAULT_LINEWIDTH', 'THIN_LINEWIDTH', 'apply_style', 'draw_pretty_recurrent_core', 'tidy_axes',
    'add_panel_label', 'save_figure', 'phase_spans', 'colours_for_transfer',
    'abc_palette', 'infer_font_name',
    'PERFORMANCE_COLORS', 'PERFORMANCE_LINESTYLES', 'PERFORMANCE_FIGSIZE',
    'PERFORMANCE_ALL_FIGSIZE', 'PERFORMANCE_BASE_FONT', 'PERFORMANCE_TITLE_FONT',
    'PERFORMANCE_LABEL_FONT', 'PERFORMANCE_TICK_FONT', 'PERFORMANCE_LEGEND_FONT',
    'PERFORMANCE_NOTE_FONT', 'PERFORMANCE_LINEWIDTH', 'PERFORMANCE_SD_ALPHA',
    'apply_performance_style', 'PERFORMANCE_GROUP_COLORS',
    'PERFORMANCE_GROUP_LINESTYLES'
]


SMALLPANEL_FIGSIZE = (8.4, 5.65)
SMALLPANEL_WIDE_FIGSIZE = (12.5, 6.8)
SMALLPANEL_FONT = 22.0
SMALLPANEL_TITLE_FONT = 26.0
SMALLPANEL_LABEL_FONT = 26.0
SMALLPANEL_TICK_FONT = 23.0
SMALLPANEL_LEGEND_FONT = 21.0
SMALLPANEL_PANEL_LETTER_FONT = 30.0
SMALLPANEL_LINEWIDTH = 4.25
SMALLPANEL_AXES_WIDTH = 1.65
SMALLPANEL_TICK_WIDTH = 1.5
SMALLPANEL_GRID_WIDTH = .55
SMALLPANEL_SD_ALPHA = .075


GENERALISATION_MAIN_COLORS = {
    'counts': '#3B4A5D',
    'symbols': '#287D70',
    'counts_plus_symbols': '#B85E68',
}
GENERALISATION_MAIN_LINESTYLES = {
    'counts': '-',
    'symbols': (0, (7.0, 3.0)),
    'counts_plus_symbols': (0, (1.9, 2.1)),
}


def apply_paper_style_smallpanel(font_path: str | None = None):
    """Configure individual panels."""
    apply_style(font_path=font_path)
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ([register_font(font_path)] if font_path else []) + FONT_SERIF_STACK,
        'mathtext.fontset': 'cm',
        'axes.formatter.use_mathtext': True,
        'font.size': SMALLPANEL_FONT,
        'axes.titlesize': SMALLPANEL_TITLE_FONT,
        'axes.labelsize': SMALLPANEL_LABEL_FONT,
        'xtick.labelsize': SMALLPANEL_TICK_FONT,
        'ytick.labelsize': SMALLPANEL_TICK_FONT,
        'legend.fontsize': SMALLPANEL_LEGEND_FONT,
        'axes.linewidth': SMALLPANEL_AXES_WIDTH,
        'xtick.major.width': SMALLPANEL_TICK_WIDTH,
        'ytick.major.width': SMALLPANEL_TICK_WIDTH,
        'xtick.major.size': 7.5,
        'ytick.major.size': 7.5,
        'lines.linewidth': SMALLPANEL_LINEWIDTH,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': False,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


ACCURACY_COMPACT_FIGSIZE = (7.0, 3.6)
ACCURACY_COMPACT_WIDE_FIGSIZE = (9.5, 4.5)
ACCURACY_COMPACT_FONT = 18.0
ACCURACY_COMPACT_TITLE_FONT = 22.0
ACCURACY_COMPACT_LABEL_FONT = 21.0
ACCURACY_COMPACT_TICK_FONT = 18.0
ACCURACY_COMPACT_LEGEND_FONT = 15.5
ACCURACY_COMPACT_LINEWIDTH = 2.45
ACCURACY_COMPACT_AXES_WIDTH = 1.0
ACCURACY_COMPACT_TICK_LENGTH = 3.5
ACCURACY_COMPACT_SD_ALPHA = 0.19
ACCURACY_COMPACT_GRID = False
ACCURACY_COMPACT_SHOW_TITLE = False


ACCURACY_COMPACT_TEXT_COLOR = '#596672'
ACCURACY_COMPACT_TICK_COLOR = '#68747E'
ACCURACY_COMPACT_SPINE_COLOR = '#89939D'


ACCURACY_PALETTE = 'pastel_paper'
ACCURACY_PALETTES = {
    'pastel_paper': {
        'counts': '#8293B2',
        'symbols': '#6AA99D',
        'counts_plus_symbols': '#D18C8C',
    },
    'soft_botanical': {
        'counts': '#8B9BAF',
        'symbols': '#79A895',
        'counts_plus_symbols': '#CB9890',
    },
    'muted_jewel': {
        'counts': '#8A88AE',
        'symbols': '#60A6A0',
        'counts_plus_symbols': '#D19A78',
    },
    'blue_rose': {
        'counts': '#7F9DB4',
        'symbols': '#7CAB92',
        'counts_plus_symbols': '#CB8BA3',
    },
}
ACCURACY_GROUP_COLORS = ACCURACY_PALETTES[ACCURACY_PALETTE].copy()
ACCURACY_GROUP_LINESTYLES = {
    'counts': '-',
    'symbols': (0, (6.0, 2.5)),
    'counts_plus_symbols': (0, (2.0, 2.1)),
}

ACCURACY_SPLIT_COLORS = {
    'train': '#77838E',
    'count_interpolation': '#9BA5C4',
    'extrapolation': '#7186AD',
    'compositional': '#6AA99D',
    'count_plus_compositional': '#DA9C94',
    'extrapolation_plus_compositional': '#BE7C90',
}
ACCURACY_SPLIT_LINESTYLES = {
    'train': '-',
    'count_interpolation': '-',
    'extrapolation': (0, (6, 2.5)),
    'compositional': '-',
    'count_plus_compositional': '-',
    'extrapolation_plus_compositional': (0, (6, 2.5)),
}


def apply_accuracy_compact_style(font_path: str | None = None) -> None:
    """Configure compact accuracy plots."""
    apply_style(font_path=font_path)
    custom = [register_font(font_path)] if font_path else []

    mpl.rcParams.update({
        'text.usetex': False,
        'font.family': 'serif',
        'font.serif': custom + ['cmr10', 'CMU Serif', 'Latin Modern Roman',
                                'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'cm',
        'axes.formatter.use_mathtext': True,
        'font.size': ACCURACY_COMPACT_FONT,
        'axes.titlesize': ACCURACY_COMPACT_TITLE_FONT,
        'axes.labelsize': ACCURACY_COMPACT_LABEL_FONT,
        'xtick.labelsize': ACCURACY_COMPACT_TICK_FONT,
        'ytick.labelsize': ACCURACY_COMPACT_TICK_FONT,
        'legend.fontsize': ACCURACY_COMPACT_LEGEND_FONT,
        'axes.linewidth': ACCURACY_COMPACT_AXES_WIDTH,
        'axes.edgecolor': ACCURACY_COMPACT_SPINE_COLOR,
        'axes.labelcolor': ACCURACY_COMPACT_TEXT_COLOR,
        'text.color': ACCURACY_COMPACT_TEXT_COLOR,
        'xtick.color': ACCURACY_COMPACT_TICK_COLOR,
        'ytick.color': ACCURACY_COMPACT_TICK_COLOR,
        'legend.labelcolor': ACCURACY_COMPACT_TEXT_COLOR,
        'lines.linewidth': ACCURACY_COMPACT_LINEWIDTH,
        'xtick.major.width': ACCURACY_COMPACT_AXES_WIDTH,
        'ytick.major.width': ACCURACY_COMPACT_AXES_WIDTH,
        'xtick.major.size': ACCURACY_COMPACT_TICK_LENGTH,
        'ytick.major.size': ACCURACY_COMPACT_TICK_LENGTH,
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.unicode_minus': False,
    })


ALIGNED_TEXT = "#4E5B67"
ALIGNED_SECONDARY_TEXT = "#748593"
ALIGNED_PLACEHOLDER_EDGE = "#C5D0D8"

ALIGNED_HEADING_FONT = 23.0
ALIGNED_LABEL_FONT = 19.5
ALIGNED_TOKEN_FONT = 21.5
ALIGNED_NOTE_FONT = 17.0
ALIGNED_SCORE_FONT = 21.0

ALIGNED_TILE_LINEWIDTH = 1.15
ALIGNED_GROUP_LINEWIDTH = 2.1


ORDINAL_BASE_FONT = 42.0
ORDINAL_TITLE_FONT = 48.0
ORDINAL_LABEL_FONT = 46.0
ORDINAL_TICK_FONT = 37.0
ORDINAL_LEGEND_TITLE_FONT = 38.0
ORDINAL_LEGEND_FONT = 35.0
ORDINAL_COLORBAR_FONT = ORDINAL_LEGEND_TITLE_FONT
ORDINAL_LINEWIDTH = 4.8
ORDINAL_MARKER_SIZE = 10.0
ORDINAL_SAVE_DPI = 250
ORDINAL_FIGSIZE_MAIN = (26.0, 27.0)
ORDINAL_FIGSIZE_SUPP = (29.0, 27.0)
ORDINAL_SPINE_WIDTH = 1.8
ORDINAL_GRID_COLOR = '#EDF0F2'
ORDINAL_ZERO_COLOR = '#8D959D'


ORDINAL_PALETTES = {
    'hokusai1': (
        '#B4574A', '#C76E56', '#D78861', '#D89B57', '#DEC06F',
        '#CBBE7F', '#B8BB8D', '#A4B394', '#90AA9A', '#7EA0A1',
    ),
    'hiroshige': (
        '#B95C54', '#5387A5', '#D6AA56', '#7E9E82', '#C17B9C',
        '#7A72A6', '#CF8B65', '#58A6AD', '#A7A064', '#A86B83',
    ),
    'cassatt': (
        '#B1615C', '#8282AA', '#D88782', '#5A5A83', '#C49DAD',
        '#9D9DC7', '#CDA68C', '#947B91', '#7C88B1', '#B47480',
    ),
    'coastal': (
        '#427D9C', '#E3A867', '#6EA8A8', '#B878A0', '#CFBF73',
        '#6E8A6C', '#DC817A', '#746F9D', '#B79F83', '#4F98B6',
    ),
    'botanical': (
        '#5D8C70', '#BF805B', '#7F89B1', '#B85F72', '#A79A5B',
        '#5998A4', '#997D9C', '#7E9875', '#D3A45D', '#786D86',
    ),
    'archambault': (
        '#88A0DC', '#7C4B73', '#ED968C', '#381A61', '#AB3329',
        '#E78429', '#F9D14A', '#4896A0', '#A6AA78', '#B58AA8',
    ),
    'morandi': (
        '#AF7F7E', '#7B9A9B', '#B5A073', '#9690AA', '#9EAF92',
        '#C19B8B', '#738DA7', '#AC8EAB', '#A6A38F', '#7F8795',
    ),
    'nordic': (
        '#638FA3', '#D09580', '#8CAFA4', '#A58EBD', '#C4B276',
        '#7396BD', '#D17C93', '#899C76', '#A77B6A', '#6FA9B2',
    ),
}

DEFAULT_ORDINAL_PALETTE = 'hokusai1'

ORDINAL_PALETTES['paper'] = ORDINAL_PALETTES[DEFAULT_ORDINAL_PALETTE]
ORDINAL_LENGTH_COLORS = ORDINAL_PALETTES[DEFAULT_ORDINAL_PALETTE]
ORDINAL_PHASE_COLORS = {'A': A_COLOR, 'B': B_COLOR, 'C': C_COLOR}
ORDINAL_PHASE_BACKGROUNDS = {'A': PHASE_BG_A, 'B': PHASE_BG_B, 'C': PHASE_BG_C}


def ordinal_palette_colors(name: str) -> tuple[str, ...]:
    """Return the chosen set of explicit categorical HEX colours."""
    if name not in ORDINAL_PALETTES:
        raise ValueError(f'Unknown ordinal palette {name!r}; options: {list(ORDINAL_PALETTES)}')
    return ORDINAL_PALETTES[name]


def apply_ordinal_style(font_size: float | None = None) -> None:
    """Configure ordinal-position plots."""
    apply_style()
    base = ORDINAL_BASE_FONT if font_size is None else font_size

    multiplier = base / ORDINAL_BASE_FONT
    mpl.rcParams.update({
        'font.size': base,
        'axes.titlesize': ORDINAL_TITLE_FONT * multiplier,
        'axes.labelsize': ORDINAL_LABEL_FONT * multiplier,
        'xtick.labelsize': ORDINAL_TICK_FONT * multiplier,
        'ytick.labelsize': ORDINAL_TICK_FONT * multiplier,
        'legend.fontsize': ORDINAL_LEGEND_FONT * multiplier,
        'axes.linewidth': ORDINAL_SPINE_WIDTH,
        'axes.edgecolor': GRAY,
        'axes.labelcolor': GRAY,
        'xtick.color': GRAY,
        'ytick.color': GRAY,
        'text.color': INK,
        'axes.grid': False,
        'axes.unicode_minus': False,
        'axes.formatter.use_mathtext': True,
        'xtick.major.width': ORDINAL_SPINE_WIDTH,
        'ytick.major.width': ORDINAL_SPINE_WIDTH,
        'xtick.major.size': 6.8,
        'ytick.major.size': 6.8,
    })
