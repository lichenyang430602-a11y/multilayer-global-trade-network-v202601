"""Only appearance lives here. Changing this file does not invalidate computation."""
# Both comnet documents have a 145 mm text block. PDF points are 1/72 inch.
TEXT_WIDTH_MM = 145.0
WIDTH = TEXT_WIDTH_MM / 25.4
FONT_TEX_PT = 7.0
FONT = FONT_TEX_PT * 72 / 72.27


def typography():
    return {**{k:FONT for k in ('font.size','axes.labelsize','axes.titlesize',
                  'xtick.labelsize','ytick.labelsize','legend.fontsize',
                  'legend.title_fontsize','figure.titlesize','figure.labelsize')},
            'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,
            'savefig.bbox':None}


def check_type(fig):
    from matplotlib.text import Text
    if abs(fig.get_figwidth()-WIDTH)>1e-6:
        raise ValueError('Unexpected paper figure width')
    fig.canvas.draw()
    wrong=[(t.get_text(),t.get_fontsize()) for t in fig.findobj(Text)
           if t.get_visible() and t.get_text().strip() and abs(t.get_fontsize()-FONT)>1e-6]
    if wrong: raise ValueError(f'Unexpected type sizes {wrong[:4]}')

EXPORT = '#D95F0E'          # temporal: export orange
IMPORT = '#3182BD'          # temporal: import blue
INFLUENCE_EXPORT = '#1B7837'
INFLUENCE_IMPORT = '#E08214'
BASELINE = '#1B7837'
SHOCK = '#3182BD'
FITNESS = '#E08214'
SCATTER_ALL = '#9ECAE1'
FOCUS_COLOR = '#D99A24'
TOP_EXPORT = '#3182BD'
TOP_IMPORT = '#E6A31B'
LINEWIDTH = 1.0
PNG_DPI = 220
SI4_REFERENCE = 'final'      # Supplementary Fig. 4 compares with 2024
RANK_INSET_MAX = 20
RANK_MAIN_MAX = None        # None: cover all focus trajectories, shared across panels
INSET_ECONOMIES = ['USA', 'GBR', 'DEU', 'FRA']
COMMUNITY_CMAP = 'tab20'
FOCUS = [('CHN',156),('USA',842),('GBR',826),('JPN',392),('DEU',276),
         ('FRA',251),('ITA',380),('ESP',724),('NLD',528)]
# Optional fine tuning after the real rerun: code -> (dx,dy) in screen points.
SCATTER_LABEL_OFFSETS = {}

# Product identity in Figures 1 and 2 only. Figure 5 colours encode trade direction.
PRODUCT_COLORS = ('#3182BD', '#D95F0E')  # Other lactams, Pasta
