"""Three manuscript figures. Use the observed budget on every x-axis."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.ticker import NullLocator
from matplotlib import patheffects as pe
from design import *
from risk import load_xy

ink='#172940'
muted='#425469'
blue='#003D88'
green='#007559'
cloud_blue='#002D72'  # Johns Hopkins Heritage Blue for both estimators.
grid='#D3DEE9'
red='#AF263D'
gray='#495D70'
wide='#EDF3F9'
narrow='#D0E1F1'
names={'RAVR':'RAVR (SF)','SA':'Average SA'}
style={'RAVR':dict(color=blue,linestyle='-'),'SA':dict(color=green,linestyle=(0,(5,2,1.3,2)))}
ref=dict(color=gray,linestyle=(0,(1.25,1.8)),linewidth=1.6)
mpl.rcParams.update({'font.family':'STIXGeneral','font.size':13.2,'mathtext.fontset':'stix',
    'axes.labelsize':13.6,'axes.titlesize':14.5,'axes.titlecolor':ink,'axes.titlepad':8,
    'axes.labelcolor':ink,'text.color':ink, 'xtick.color':muted,'ytick.color':muted,
    'xtick.labelsize':12.6,'ytick.labelsize':12.6,'axes.edgecolor':'#899EAF','axes.linewidth':.76,
    'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,
    'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'lines.solid_capstyle':'round'})
def finish(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=185,facecolor='white')
    fig.savefig(FIG/(name+'.pdf'),dpi=450,facecolor='white',metadata={'CreationDate':None})
    plt.close(fig)

def xaxis(ax,powers):
    ax.set_xscale('log',base=2)
    ax.set_xticks([2.**j for j in powers],labels=[f'$2^{{{j}}}$' for j in powers])
    ax.set_xlim(2.**(powers[0]-.13),2.**(powers[-1]+.13))
    ax.tick_params(length=3,pad=4)
    ax.grid(axis='y',color=grid,linewidth=.7)
    ax.set_xlabel(r'Fresh samples $n$',labelpad=1.5)
    ax.yaxis.set_minor_locator(NullLocator())
def bands(ax):
    ax.axhspan(.75,1.25,color=wide,linewidth=0,zorder=-2)
    ax.axhspan(.90,1.10,color=narrow,linewidth=0,zorder=-1)
def mark(ax,x,y,c,p,size=6.6):
    ax.plot(x,y,marker='D' if p==25 else 'o',ms=size-1 if p==25 else size,ls='none',
            mew=1.6 if p==25 else .8,mfc='white' if p==25 else c,mec=c if p==25 else 'white',
            clip_on=False,zorder=5)
def efficiency():
    rr=read('risk.csv')
    n=np.array([int(r['n']) for r in rr])
    ent=read('entry.csv')
    hits={(r['method'],int(r['pct'])):int(r['n']) for r in ent}
    fig=plt.figure(figsize=(9.50,6.14))
    a=fig.add_axes([.071,.57,.398,.295])
    b=fig.add_axes([.582,.57,.398,.295])
    z=fig.add_axes([.071,.105,.398,.247])
    t=fig.add_axes([.555,.105,.425,.247])
    a.set_title('(a)  Normalized mean squared error',loc='left')
    b.set_title('(b)  Mean squared error',loc='left')
    z.set_title('(c)  Near the benchmark',loc='left')
    t.set_title('(d)  First sustained entry',loc='left')
    a.set_yscale('log')
    a.set_ylim(.63,535)
    a.set_yticks([1,3,10,30,100,300],labels=['1','3','10','30','100','300'])
    a.set_ylabel('$Q_n$',labelpad=0)
    b.set_yscale('log')
    b.set_ylim(4.2e-8,1.9)
    b.set_yticks([10.**j for j in (0,-2,-4,-6)])
    b.set_ylabel(r'$\mathbb{E}\Vert\widehat{x}_n-x^\star\Vert^2$',labelpad=2)
    z.set_ylim(.73,1.315)
    z.set_yticks([.75,.9,1.,1.1,1.25],labels=['0.75','0.90','1','1.10','1.25'])
    z.set_ylabel('$Q_n$',labelpad=1)
    for ax in (a,b): xaxis(ax,range(8,27,3))
    xaxis(z,[17,19,21,23,25,26])
    for ax in (a,z):
        bands(ax)
        ax.axhline(1,**ref)
    for m in names:
        q=np.array([float(r['Q_'+m]) for r in rr])
        mse=np.array([float(r['MSE_'+m]) for r in rr])
        a.plot(n,q,**style[m],lw=1.95)
        z.plot(n,q,**style[m],lw=2.)
        b.plot(n,mse,**style[m],lw=1.95)
        for p in (25,10):
            k=np.searchsorted(n,hits[m,p])
            mark(z,n[k],q[k],style[m]['color'],p,7.5)
    # Draw the benchmark even where the MSE curves nearly coincide.
    b.plot(n,Vstar/n,**dict(ref,linewidth=1.12),zorder=3)
    t.set_xlim(0,1)
    t.set_ylim(0,1)
    t.axis('off')
    for y,col,w in ((.98,muted,.9),(.7,'#8A9AA9',.8),(.40,grid,.7),(.095,muted,.9)):
        t.axhline(y,color=col,linewidth=w)
    t.text(.018,.842,'Method',va='center',size=13.4)
    for xx,p,sh in ((.555,25,wide),(.861,10,narrow)):
        t.axvspan(xx-.12,xx+.12,ymin=.73,ymax=.948,color=sh,lw=0)
        mark(t,xx-.074,.84,ink,p,7.2)
        t.text(xx+.023,.84,fr'$\pm {p}\%$',ha='center',va='center',size=13.5)
    for m,y in zip(names,(.551,.248)):
        col=style[m]['color']
        t.text(.018,y,names[m],color=col,ha='left',va='center',size=13.4)
        for x,p in ((.672,25),(.979,10)):
            t.text(x,y,format(hits[m,p],','),ha='right',va='center',size=13.6,color=col)
    handles=[Line2D([],[],label=names[m],**style[m],lw=2.1) for m in names]
    handles.append(Line2D([],[],label='Asymptotic benchmark',**ref))
    fig.legend(handles=handles,loc='upper center',ncol=3,bbox_to_anchor=(.513,1.01),
               handlelength=2.4,handletextpad=.55,columnspacing=2.1,fontsize=13.3)
    finish(fig,'sample_efficiency')

def distributions(intro=False):
    results={(int(r['n']),r['method']):float(r['coverage']) for r in read('coverage.csv')}
    levels=[(.50,'-',1.05),(.90,(0,(4,1.6)),1.25),(.99,(0,(1,1.6)),1.13)]
    eig,vec=np.linalg.eigh(V)
    angle=np.degrees(np.arctan2(*vec[:,1][::-1]))
    W,H=10.3,5.83
    fig=plt.figure(figsize=(W,H))
    for j,r in enumerate(cloud_rows):
        n=r['n']
        R,S,A=load_xy(r)
        examples=[('SA',S),('SA0',A)] if intro else [('RAVR',R),('SA',S)]
        lim=([40,14,8,6] if intro else [75,14,8,6])[j]
        tick=([30,10,6,4] if intro else [50,10,6,4])[j]
        for i,(method,xy) in enumerate(examples):
            assert np.abs(xy).max()<lim
            left=1.08+j*2.37
            bottom=H-2.855-i*2.44
            side=1.995
            ax=fig.add_axes([left/W,bottom/H,side/W,side/H])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color('#93A6B8')
            ax.axhline(0,color=grid,lw=.65)
            ax.axvline(0,color=grid,lw=.65)
            ax.scatter(*xy.T,linewidths=0,s=3.,c=cloud_blue,alpha=.44,rasterized=True,zorder=2)
            for prob,ls,lw in levels:
                diam=2*np.sqrt(-2*np.log1p(-prob)*eig[::-1])
                e=Ellipse((0,0),*diam,angle=angle,edgecolor=red,facecolor='none',lw=lw,ls=ls,zorder=5)
                e.set_path_effects([pe.withStroke(linewidth=lw+.72,foreground='white')])
                ax.add_patch(e)
            ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal',xticks=[-tick,0,tick],yticks=[-tick,0,tick])
            ax.tick_params(length=2,pad=2,labelsize=11.35,labelbottom=False)
            if i==0:
                ax.set_title(f'$n$ = {n:,}',fontsize=13.8,pad=7)
            else:
                ax.tick_params(labelbottom=True)
            if j==0:
                label=(r'$\zeta=8$',r'$\zeta=0$')[i] if intro else names[method].replace(' ','\n')
                fig.text(.0355,(bottom+side/2)/H,label,
                         color='black',ha='center',va='center',size=14.0 if intro else 12.25)
            fig.text((left+side/2)/W,(bottom-(.198 if i==0 else .388))/H,
                     f'{results[n,method]:.1%}',ha='center',va='center',size=13.5)
    fig.text(.017,.965,names['SA']+r'   $\sqrt{n}\,(\bar{x}_n-x^\star)$' if intro else r'Scaled errors  $\sqrt{n}\,(\widehat{x}_n-x^\star)$',fontsize=14.2,va='center')
    fig.text(.706,.965,'Gaussian contours',va='center',ha='right',fontsize=13.3)
    fig.legend(handles=[Line2D([],[],ls=ls,lw=lw+.15,c=red,label=f'{p:.0%}') for p,ls,lw in levels],
               loc='center right',bbox_to_anchor=(1.001,.965),ncol=3,fontsize=12.8,
               handlelength=1.95,handletextpad=.33,columnspacing=.95)
    finish(fig,'introduction' if intro else 'distributions')

def run():
    efficiency()
    distributions()
    distributions(intro=True)
if __name__=='__main__':
    run()
