"""Completa tablas derivadas y bootstrap no estratificado, sin cambiar modelos."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import ejecutar_aca3 as a
import numpy as np,pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import train_test_split

def main():
 rows=[];X,Y=a.data()
 for ti,target in enumerate(a.targets):
  z=np.load(a.P/(target+'_predicciones.npz'));y=z['y'];p=z['pred'];q=z['baseline'];rng=np.random.default_rng(a.SEED+ti);aa=[];bb=[]
  for i in range(a.BTEST):
   ix=rng.integers(0,len(y),len(y));aa.append(a.fastf(y[ix],p[ix]));bb.append(a.fastf(y[ix],q[ix]))
  aa=np.array(aa);bb=np.array(bb)
  for model,v,point in [(('Arbol' if target=='personal' else 'Logistica'),aa,a.fastf(y,p)),('Ingenuo',bb,a.fastf(y,q)),('Diferencia',aa-bb,a.fastf(y,p)-a.fastf(y,q))]:rows.append(dict(dimension=target,modelo=model,f1_macro=point,ic95_inf=np.quantile(v,.025),ic95_sup=np.quantile(v,.975),B=a.BTEST,metodo='percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas'))
 a.save(rows,'intervalos_prueba')
 # Paired ablation effect with corrected uncertainty, not overlap of separate intervals.
 d=pd.read_csv(a.T/'ablacion_por_particion.csv');rs=[]
 for target,g in d.groupby('dimension'):
  tab=g.pivot(index='particion',columns='variante',values='f1_macro')
  for c in tab.columns.drop('Completo'):
   delta=tab['Completo']-tab[c];se=np.sqrt((.1+.25)*delta.var(ddof=1));m=stats.t.ppf(.975,9)*se
   rs.append(dict(dimension=target,variante=c,diferencia_completo_menos_variante=delta.mean(),ic95_inf=delta.mean()-m,ic95_sup=delta.mean()+m))
 a.save(rs,'ablacion_diferencias')
 po=pd.read_csv(a.ROOT/'results_aca2/tables/odds_proporcionales.csv');po=po[po.variable=='GLOBAL'].copy();po['p_holm_seis']=multipletests(po.p,method='holm')[1];a.save(po,'odds_proporcionales_multiplicidad')
 # Aggregate dependence, no public rows with complete seven-input profile.
 dep=[]
 for target in a.targets:
  z=np.load(a.P/(target+'_shap.npz'));vals=z['values'];x=z['data'];imp=np.abs(vals).mean(0);order=np.argsort(imp)[-3:][::-1]
  for j in order:
   for level in np.unique(x[:,j]):
    v=vals[x[:,j]==level,j];dep.append(dict(dimension=target,variable=a.cols[j],valor=level,n=len(v),shap_media=v.mean(),q1=np.quantile(v,.25),q3=np.quantile(v,.75)))
   g=pd.DataFrame(dep);g=g[(g.dimension==target)&(g.variable==a.cols[j])];a.plt.figure(figsize=(5,3.5));a.plt.plot(g.valor,g.shap_media,'o-',color='#18445b');a.plt.fill_between(g.valor,g.q1,g.q3,alpha=.16,color='#18445b');a.plt.xlabel(a.labels[j]);a.plt.ylabel('SHAP medio y rango intercuartílico');a.fig('shap_dependencia_'+target+'_'+a.cols[j])
 a.save(dep,'shap_dependencia_agregada')
 # Compact pre-specified practical matrix.
 matrix=[
 {'hallazgo':'Satisfacción con el programa e intención académica','orientacion':'Explorar claridad curricular, expectativas y experiencias del programa mediante diálogo voluntario.','evidencia':'Asociaciones ordinales y SHAP; tablas bootstrap_ordinal y shap_importancia.','limite':'La asociación no prueba que aumentar satisfacción reduzca abandono.','evaluacion_futura':'Seguimiento de satisfacción y matrícula con consentimiento y acuerdo institucional.'},
 {'hallazgo':'Errores en los niveles altos de intención','orientacion':'Mantener canales universales de orientación y consulta voluntaria.','evidencia':'lectura_matrices.csv; baja sensibilidad al agrupar niveles 4 y 5.','limite':'No priorizar ni excluir estudiantes a partir de la clasificación individual.','evaluacion_futura':'Validación prospectiva de sensibilidad, carga de atención y posibles daños.'},
 {'hallazgo':'Condiciones económicas y apoyos reportados','orientacion':'Indagar necesidades y barreras de acceso a servicios sin estigmatizar por vivienda o primera generación.','evidencia':'Descriptivos, coeficientes y sus intervalos; sin atribución causal.','limite':'Recibir ayuda no mide su suficiencia y las variables binarias simplifican el contexto.','evaluacion_futura':'Medir necesidad, suficiencia, elegibilidad y uso efectivo de apoyos.'},
 {'hallazgo':'Ablación sin beneficio uniforme de ingeniería y selección','orientacion':'Preferir procedimientos simples y trazables mientras se valida información adicional.','evidencia':'ablacion.csv y ablacion_diferencias.csv.','limite':'La falta de una diferencia concluyente no demuestra equivalencia.','evaluacion_futura':'Nuevo protocolo y nueva cohorte antes de adoptar variantes.'}]
 a.save(matrix,'orientaciones_acompanamiento')
 print('Complementos terminados',flush=True)
if __name__=='__main__':main()
