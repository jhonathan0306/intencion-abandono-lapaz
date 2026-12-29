"""Paneles del documento final; solo lee tablas y figuras derivadas."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent;t=p/'results/tables';f=p/'results/figures'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
best={'personal':'Arbol','socioeconomica':'Logistica','academica':'Logistica'};names={'personal':'Personal','socioeconomica':'Socioeconómica','academica':'Académica'}
ci=pd.read_csv(t/'intervalos_prueba.csv');plt.figure(figsize=(7,4))
for j,dim in enumerate(best):
 for k,model in enumerate([best[dim],'Ingenuo']):
  a=ci[(ci.dimension==dim)&(ci.modelo==model)].iloc[0];y=j+(.12 if k else -.12);plt.errorbar(a.f1_macro,y,xerr=[[a.f1_macro-a.ic95_inf],[a.ic95_sup-a.f1_macro]],fmt='o' if not k else 's',color='#18445b' if not k else '#7c8a93',capsize=4,label=('Seleccionado' if not k else 'Línea base') if j==0 else None)
plt.yticks(range(3),list(names.values()));plt.xlim(0,.4);plt.xlabel('F1 macro en prueba interna, IC del 95 %');plt.legend();plt.tight_layout();plt.savefig(f/'intervalos_prueba.png',dpi=220);plt.close()
a=pd.read_csv(t/'ablacion.csv');fig,axes=plt.subplots(1,3,figsize=(11,4),sharex=True,sharey=True)
for ax,(dim,n) in zip(axes,names.items()):
 g=a[a.dimension==dim];ax.errorbar(g.f1_media,range(4),xerr=[g.f1_media-g.ic95_inf,g.ic95_sup-g.f1_media],fmt='o',capsize=4,color='#18445b');ax.set_title(n);ax.set_xlim(0,.4);ax.set_xlabel('F1 macro, IC aproximado')
axes[0].set_yticks(range(4),['Completo','Sin ingeniería','Sin selección','Sin optimización']);fig.tight_layout();fig.savefig(f/'ablacion_final.png',dpi=220);plt.close()
labels={'satisfaccion_programa':'Satisfacción programa','satisfaccion_docencia':'Satisfacción docencia','dedicacion_estudio':'Dedicación al estudio','oportunidades_laborales':'Oportunidades laborales','primera_generacion_si':'Primera generación','vivienda_arrendada':'Vivienda arrendada','ayuda_financiera_si':'Ayuda financiera'}
b=pd.read_csv(t/'bootstrap_ordinal.csv');g=b[(b.dimension=='academica')&(b.modelo=='M2')].copy();plt.figure(figsize=(7,4.3));plt.errorbar(g.OR,range(7),xerr=[g.OR-g.ic95_OR_inf,g.ic95_OR_sup-g.OR],fmt='o',capsize=4,color='#18445b');plt.axvline(1,color='gray',ls='--',lw=1);plt.yticks(range(7),[labels[c] for c in g.variable]);plt.xscale('log');plt.xlabel('Razón de momios, IC bootstrap del 95 %');plt.tight_layout();plt.savefig(f/'bootstrap_ordinal_forest.png',dpi=220);plt.close()
df=pd.read_csv(t/'shap_casos.csv');g=df[df.dimension=='academica'];fig,axs=plt.subplots(1,3,figsize=(11,4),sharey=True)
for ax,(name,d) in zip(axs,g.groupby('caso')):
 ax.barh([labels[c] for c in d.variable],d.SHAP,color=['#b86249' if v>0 else '#225e7a' for v in d.SHAP]);ax.axvline(0,color='gray',lw=.6);ax.set_title(name+'\n'+f'Base {d.base.iloc[0]:.3f}, P {d.probabilidad.iloc[0]:.3f}');ax.set_xlabel('Contribución SHAP')
fig.tight_layout();fig.savefig(f/'shap_casos_academica_panel.png',dpi=220);plt.close()
print('Figuras finales listas')
# Common color key for ordinal and binary predictors in SHAP summaries.
labels_long=['Satisfacción con programa','Satisfacción con docencia','Dedicación al estudio','Oportunidades laborales','Primera generación','Vivienda arrendada','Ayuda financiera']
for dim in names:
 z=np.load(p/'private'/f'{dim}_shap.npz');sv=z['values'];x=z['data'];order=np.argsort(np.abs(sv).mean(0));fig,ax=plt.subplots(figsize=(8,4.5));rng=np.random.default_rng(20261024)
 for k,j in enumerate(order):
  normalized=x[:,j] if j>3 else (x[:,j]-1)/4
  sc=ax.scatter(sv[:,j],k+rng.uniform(-.18,.18,len(x)),c=normalized,cmap='coolwarm',s=19,vmin=0,vmax=1)
 ax.set_yticks(range(7),np.array(labels_long)[order]);ax.axvline(0,color='gray',lw=.6);ax.set_xlabel('Valor SHAP para P(nivel 4 o 5)');cb=fig.colorbar(sc,ax=ax,pad=.025);cb.set_ticks([0,1],labels=['Bajo','Alto']);cb.set_label('Valor relativo de la entrada');fig.tight_layout();fig.savefig(f/f'shap_resumen_{dim}.png',dpi=220);plt.close()
