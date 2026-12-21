"""Supplementary plot layout for the paired benchmarks."""
import plotting_backend as base

METHODS=('GPD','SRDD','OGM','Derand','SG','LCS','AP')
# Match SM Figure 1 for SRDD; preserve all other random-ensemble colors.
COLORS={'GPD':'#3F6F98','SRDD':base.COLORS['SRDD'],'OGM':'#777472',
        'Derand':'#A48974','SG':'#4D4D4D','LCS':'#89796C','AP':'#B89A7E'}
MARKERS={'GPD':'*','SRDD':'D','OGM':'v','Derand':'^','SG':'s','LCS':'o','AP':'P'}
LINES={'GPD':'-','SRDD':'-','OGM':':','Derand':'-.','SG':'--','LCS':'--','AP':'--'}
ALPHA={m:1.0 if m in ('GPD','SRDD') else .82 for m in METHODS}
H4_TS=[500,965,1864,3598,6947,13413,25897,50000]
RANDOM_TS=[12,45,160,572,2038,7259,25848]


def panel(ax,benchmark,label,rows):
    methods=METHODS[:5] if benchmark=='H4' else METHODS
    for method in methods:
        selected=sorted((r for r in rows if r['benchmark']==benchmark and r['method']==method),
                        key=lambda r:int(r['measurements']))
        ax.plot([int(r['measurements']) for r in selected],[float(r['error']) for r in selected],
                color=COLORS[method],marker=MARKERS[method],linestyle=LINES[method],
                linewidth=1.5 if method in ('GPD','SRDD') else 1.05,
                markersize=4.6 if method=='GPD' else 3.5,markeredgewidth=.6,
                alpha=ALPHA[method],
                label=method,zorder=5 if method in ('GPD','SRDD') else 2)
    ax.set_xscale('log');ax.set_yscale('log')
    if benchmark=='H4':
        ax.set_xticks(H4_TS)
        ax.set_xticklabels([f'{t:,}' for t in H4_TS],rotation=45,ha='right')
        ax.set_xlim(500/1.2,50000*1.2)
        ax.set_title(r'H$_4$, $R=1.20\,\AA$')
    else:
        ax.set_title(benchmark.capitalize())
        ax.set_xlim(10,31000)
    ax.set_xlabel('The number of measurements')
    ax.xaxis.set_label_coords(.5,-.31)
    ax.set_ylabel('Error')
    ax.tick_params(which='both',direction='in',top=True,right=True)
    for spine in ax.spines.values():spine.set_visible(True)
    ax.grid(True,which='major',linestyle='--',linewidth=.45,alpha=.35)
    base.panel_label(ax,label)


def render(output, rows):
    plt = base.plt
    output.mkdir(parents=True, exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(7.25,2.9))
    for ax,benchmark,label in zip(axes,('H4','sparse','dense'),('(a)','(b)','(c)')):
        panel(ax,benchmark,label,rows)
    handles,labels=axes[1].get_legend_handles_labels()
    if labels != list(METHODS):
        raise ValueError("Unexpected legend order")
    fig.legend(handles,labels,ncol=7,loc='upper center',bbox_to_anchor=(.52,1.005),
               frameon=False,columnspacing=.85,handletextpad=.35,fontsize=9)
    fig.subplots_adjust(left=.073,right=.993,bottom=.27,top=.80,wspace=.50)
    base.save(fig,output,'si_h4_sparse_dense_errors');plt.close(fig)
    for benchmark,label in zip(('H4','sparse','dense'),('(a)','(b)','(c)')):
        fig,ax=plt.subplots(figsize=(3.8,3.15))
        panel(ax,benchmark,label,rows)
        handles,labels=ax.get_legend_handles_labels()
        fig.legend(handles,labels,ncol=3 if benchmark=='H4' else 4,loc='upper center',
                   bbox_to_anchor=(.55,1.01),frameon=False,columnspacing=.7,handletextpad=.3,fontsize=8.5)
        fig.subplots_adjust(left=.17,right=.99,bottom=.24,top=.74)
        base.save(fig, output, f"si_error_{benchmark.lower()}")
        plt.close(fig)
