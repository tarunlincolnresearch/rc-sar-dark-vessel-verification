"""Shared figure style for the Sensors paper: every figure script imports this module."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# MDPI widths (inches): single column ~8.5 cm, full width ~17 cm
SINGLE, DOUBLE = 3.35, 6.7

# Okabe-Ito colour-blind-safe palette with fixed meanings throughout the paper
OI = dict(black='#000000', orange='#E69F00', skyblue='#56B4E9', green='#009E73',
          yellow='#F0E442', blue='#0072B2', vermillion='#D55E00', purple='#CC79A7', grey='#7F7F7F')
DET = {'rfdetr': OI['blue'], 'yolo11m': OI['green'], 'yolo11s': OI['orange'], 'cfar': OI['grey']}
DET_LABEL = {'rfdetr': 'RF-DETR', 'yolo11m': 'YOLO11m', 'yolo11s': 'YOLO11s', 'cfar': 'CFAR'}
SCHEME = {'single': OI['skyblue'], 'dual': OI['vermillion'], 'strict': OI['grey']}
MODE = {'offline': OI['blue'], 'online': OI['vermillion']}
VESSEL = {'ais': OI['blue'], 'dark': OI['vermillion'], 'fa': OI['grey']}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'lines.linewidth': 1.4, 'lines.markersize': 4,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#DDDDDD', 'grid.linewidth': 0.4,
    'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42, 'ps.fonttype': 42})

def panel(ax, letter, x=-0.14, y=1.04):
    """Panel letter (a), (b), ... in the top-left corner, outside the axes."""
    ax.text(x, y, f'({letter})', transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')

def save(fig, name, outdir='paper_figs/out'):
    fig.savefig(f'{outdir}/{name}.pdf'); fig.savefig(f'{outdir}/{name}.png', dpi=600)
    plt.close(fig); print(f'-> {outdir}/{name}.pdf / .png')
