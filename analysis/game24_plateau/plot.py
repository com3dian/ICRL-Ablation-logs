import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def draw(plots,names,folder):
    colors = ['#006c79','#b54a23']
    for phase in ('exploit','explore'):
        fig,axes = plt.subplots(2,2,figsize=(12,7.8))
        fig.subplots_adjust(left=.075,right=.975,bottom=.115,top=.81,hspace=.5,wspace=.18)
        title = 'Exploitation' if phase=='exploit' else 'Exploration'
        fig.text(.075,.935,f'Game24   /   {title} solve rates',fontsize=20,weight='bold',color='#182d41')
        fig.legend([Line2D([],[],color=c,lw=3) for c in colors]+
                   [Line2D([],[],marker=m,ls='',color='#425366',mfc=f,ms=8)
                    for m,f in [('o','#425366'),('D','white')]],
                   ['With reward','Without reward','Flat after break','Flatness uncertain or slope too steep'],
                   loc='upper left',bbox_to_anchor=(.066,.914),ncol=4,frameon=False)
        for ax, (env,label) in zip(axes.flat,names.items()):
            r,curves,lines,breaks,flags = plots[env,phase]
            first = max(k[0] for k in breaks)+1
            gap = (curves[0,first:]-curves[1,first:]).mean()
            ax.axvspan(r[first]-1,r[-1]+1,color='#e7edf3',zorder=-2)
            ax.set_title(label,loc='left',weight='bold',fontsize=12,color='#182d41',pad=10)
            ax.set_title(f'{gap:+.2f} pp',loc='right',color='#314f69',fontsize=12,pad=10)
            for y,line,k,flat,c in zip(curves,lines,breaks,flags,colors):
                ax.plot(r,y,'.-',color=c,alpha=.48,lw=1,ms=5)
                ax.plot(r,line,color=c,lw=2.2)
                ax.plot(r[k[0]],line[k[0]],'o' if flat else 'D',mec=c,
                        mfc=c if flat else 'white',ms=7,mew=1.6)
            ax.set_xlim(0,r[-1]+1)
            ax.set_ylim(0,min(104,max(16,curves.max()*1.14)))
            ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
            ax.yaxis.set_major_formatter('{x:g}%')
            ax.grid(axis='y',color='#ccd5dd',lw=.6)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,colors='#40566b')
            ax.set_xlabel('Round',color='#40566b')
        fig.text(.075,.027,'Shading marks the rounds used for the mean gap (with minus without reward). Thin lines show observations. Thick lines show fits.',fontsize=10,color='#40566b')
        fig.savefig(folder/f'{phase}.png',dpi=155)
        plt.close(fig)
