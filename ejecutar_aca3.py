"""ACA3 reproducible. Fuente local verificada. No publica microdatos ni modelos serializados.
Semilla y particiones del ACA2. Comparaciones entre pliegues son exploratorias.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,hashlib,time,warnings,platform,importlib.metadata,itertools,math
from io import BytesIO
from zipfile import ZipFile
import numpy as np,pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest,mutual_info_classif
from sklearn.model_selection import train_test_split,RepeatedStratifiedKFold,StratifiedKFold,GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score,confusion_matrix
import shap
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent;T=ROOT/'results/tables';F=ROOT/'results/figures';P=ROOT/'private'
for p in [T,F,P,ROOT/'models']:p.mkdir(exist_ok=True,parents=True)
SEED=20261024;BORD=int(os.environ.get('ACA3_BORD','1000'));BTEST=10000
academic=['satisfaccion_programa','satisfaccion_docencia','dedicacion_estudio','oportunidades_laborales']
cols=academic+['primera_generacion_si','vivienda_arrendada','ayuda_financiera_si'];targets=['personal','socioeconomica','academica']
labels=['Satisfacción con programa','Satisfacción con docencia','Dedicación al estudio','Oportunidades laborales','Primera generación','Vivienda arrendada','Ayuda financiera']
exp=[]
def save(x,name):pd.DataFrame(x).to_csv(T/(name+'.csv'),index=False,encoding='utf-8-sig')
def fig(name):plt.tight_layout();plt.savefig(F/(name+'.png'),dpi=200,bbox_inches='tight');plt.close()
def log(model,stage,target,start,**kw):
 exp.append(dict(fecha=pd.Timestamp.now(tz='UTC').isoformat(),modelo=model,etapa=stage,dimension=target,semilla=SEED,segundos=time.perf_counter()-start,**kw));pd.DataFrame(exp).to_csv(ROOT/'results/experiments_aca3.csv',index=False)
def data():
 z=ROOT/'data/raw/student_retention_dataset_lapaz_2025.zip';manifest=json.loads((ROOT/'source_manifest.json').read_text());assert hashlib.sha256(z.read_bytes()).hexdigest()==manifest['sha256_zip']
 with ZipFile(z) as a:raw=pd.read_excel(BytesIO(a.read(next(n for n in a.namelist() if n.endswith('.xlsx')))),sheet_name='Data')
 assert raw.shape==(333,34)
 X=pd.DataFrame({c:pd.to_numeric(raw.iloc[:,i]) for c,i in zip(academic,[24,26,27,28])})
 yes=lambda v:str(v).strip().lower() in ['sí','si','yes']
 X[cols[4]]=raw.iloc[:,6].map(yes).astype(int);X[cols[5]]=raw.iloc[:,16].astype(str).str.lower().str.contains('arrend').astype(int);X[cols[6]]=raw.iloc[:,17].map(yes).astype(int)
 Y=pd.DataFrame({c:6-pd.to_numeric(raw.iloc[:,i]) for c,i in zip(targets,[11,18,29])}).astype(int)
 return X,Y
class Engineering(BaseEstimator,TransformerMixin):
 def __init__(self,enabled=True):self.enabled=enabled
 def fit(self,X,y=None):return self
 def transform(self,X):
  a=np.asarray(X,dtype=float);return np.column_stack([a,a[:,0]-a[:,3],a[:,4]*a[:,5]]) if self.enabled else a

def mi(x,y):return mutual_info_classif(x,y,discrete_features=True,random_state=SEED)
def pipeline(name,eng=True,sel=True):
 clf=DecisionTreeClassifier(min_samples_leaf=5,random_state=SEED) if name=='Arbol' else DummyClassifier(strategy='prior') if name=='Ingenuo' else LogisticRegression(max_iter=1500,random_state=SEED)
 return Pipeline([('ingenieria',Engineering(eng)),('seleccion',SelectKBest(mi,k=7) if sel else 'passthrough'),('escala',StandardScaler()),('clf',clf)])
def fit_model(name,x,y,eng=True,sel=True,opt=True):
 p=pipeline(name,eng,sel)
 if opt and name!='Ingenuo':
  grid={'clf__max_depth':[2,3,5,8]} if name=='Arbol' else {'clf__C':[.03,.3,3,30]}
  return GridSearchCV(p,grid,cv=StratifiedKFold(3,shuffle=True,random_state=SEED),scoring='f1_macro',n_jobs=1,error_score='raise').fit(x,y)
 return p.fit(x,y)
def estimator(p):return p.best_estimator_ if hasattr(p,'best_estimator_') else p
def fastf(y,p):
 m=np.bincount(y*5+p,minlength=25).reshape(5,5);den=m.sum(0)+m.sum(1);return float(np.divide(2*np.diag(m),den,out=np.zeros(5),where=den!=0).mean())
def bootstrap_test(y,p,q,seed):
 rng=np.random.default_rng(seed);a=[];b=[]
 for i in range(BTEST):
  ix=rng.integers(0,len(y),len(y));a.append(fastf(y[ix],p[ix]));b.append(fastf(y[ix],q[ix]))
 a=np.array(a);b=np.array(b);return a,b

def ordinal_job(arg):
 target,spec=arg;X,Y=data();xx=X[academic if spec=='M1' else cols];y=Y[target];base=OrderedModel(y,xx,distr='logit').fit(method='bfgs',maxiter=1000,gtol=1e-6,disp=False)
 rng=np.random.default_rng(SEED+targets.index(target)*100+(spec=='M2'));rows=[];fails=[];t=time.perf_counter();k=len(xx.columns)
 for b in range(BORD):
  ix=rng.integers(0,len(y),len(y));bx=xx.iloc[ix].reset_index(drop=True);by=y.iloc[ix].reset_index(drop=True)
  try:
   if by.nunique()!=5:raise ValueError('Falta categoría')
   with warnings.catch_warnings(record=True) as ws:
    fit=OrderedModel(by,bx,distr='logit').fit(start_params=base.params.values,method='bfgs',maxiter=500,gtol=1e-5,disp=False)
   if not fit.mle_retvals['converged'] or not np.isfinite(fit.params).all():raise ValueError('Sin convergencia')
   for c in xx.columns:rows.append(dict(dimension=target,modelo=spec,replica=b+1,variable=c,beta=float(fit.params[c])))
  except Exception as e:fails.append(dict(dimension=target,modelo=spec,replica=b+1,motivo=str(e)[:120]))
  if (b+1)%100==0:print('Bootstrap',target,spec,b+1,flush=True)
 return rows,fails,dict(dimension=target,modelo=spec,intentos=BORD,validas=len(rows)//k,fallos=len(fails),segundos=time.perf_counter()-t,log_verosimilitud=float(base.llf),AIC=float(base.aic))

def main():
 X,Y=data();xa=X.values;old=ROOT/'results_aca2/tables';fold=pd.read_csv(old/'metricas_por_particion.csv');assert len(fold)==270 and not fold.duplicated(['dimension','modelo','particion']).any() and fold.notna().all().all()
 comparisons=[];globaltests=[]
 for target in targets:
  a=fold[fold.dimension==target].pivot(index='particion',columns='modelo',values='f1_macro');ft=stats.friedmanchisquare(*[a[c] for c in a]);globaltests.append(dict(dimension=target,prueba='Friedman exploratorio',estadistico=ft.statistic,p=ft.pvalue,n_bloques=10,gl=8))
  rr=[]
  for c,d in itertools.combinations(a.columns,2):
   delta=a[c].values-a[d].values;w=stats.wilcoxon(delta,method='exact') if np.any(delta) else type('R',(),{'statistic':0,'pvalue':1})()
   se=np.sqrt((1/len(delta)+.25)*np.var(delta,ddof=1));t=delta.mean()/se if se else 0;pv=2*stats.t.sf(abs(t),len(delta)-1) if se else 1
   rr.append(dict(dimension=target,modelo_a=c,modelo_b=d,diferencia_media=delta.mean(),W=w.statistic,p_wilcoxon=w.pvalue,t_corregida=t,p_corregida=pv,ic95_dif_inf=delta.mean()-stats.t.ppf(.975,9)*se,ic95_dif_sup=delta.mean()+stats.t.ppf(.975,9)*se))
  for name,pcol in [('wilcoxon','p_wilcoxon'),('corregida','p_corregida')]:
   adj=multipletests([x[pcol] for x in rr],method='holm')[1]
   for row,p in zip(rr,adj):row['p_holm_'+name]=p
  comparisons+=rr
 save(globaltests,'pruebas_globales');save(comparisons,'comparaciones_pareadas');cis=[];abl=[];ablfold=[];verify=[];screen=[];mirows=[];shapglobal=[];cases=[];times=[];best={'personal':'Arbol','socioeconomica':'Logistica','academica':'Logistica'}
 for ti,target in enumerate(targets):
  y=Y[target].values-1;train,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED);cv=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=SEED).split(xa[train],y[train]));name=best[target];t=time.perf_counter();full=fit_model(name,xa[train],y[train]);baseline=fit_model('Ingenuo',xa[train],y[train]);prob=full.predict_proba(xa[test]);pred=prob.argmax(1);bp=baseline.predict(xa[test]);est=estimator(full);elapsed=time.perf_counter()-t
  ref=pd.read_csv(old/('matriz_confusion_'+target+'.csv'))[[f'pred_{i}' for i in range(1,6)]].values;cm=confusion_matrix(y[test],pred,labels=range(5));assert np.array_equal(cm,ref),'Reproducción distinta: no continuar sin investigar'
  np.savez_compressed(P/(target+'_predicciones.npz'),train=train,test=test,y=y[test],pred=pred,prob=prob,baseline=bp)
  verify.append(dict(dimension=target,matriz_identica=True,f1_recreado=fastf(y[test],pred),parametros=json.dumps(full.best_params_),n_prueba=len(test)));log(name,'reajuste_final',target,t,**full.best_params_);times.append(dict(dimension=target,modelo=name,segundos=elapsed))
  a,b=bootstrap_test(y[test],pred,bp,SEED+ti)
  for model,v,point in [(name,a,fastf(y[test],pred)),('Ingenuo',b,fastf(y[test],bp)),('Diferencia',a-b,fastf(y[test],pred)-fastf(y[test],bp))]:cis.append(dict(dimension=target,modelo=model,f1_macro=point,ic95_inf=np.quantile(v,.025),ic95_sup=np.quantile(v,.975),B=BTEST,metodo='percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas'))
  for k in [3,4]:
   yy=y[test]>=k;pp=pred>=k;tp=int((yy&pp).sum());fn=int((yy&~pp).sum());fp=int((~yy&pp).sum());tn=int((~yy&~pp).sum());lo,hi=sm.stats.proportion_confint(tp,tp+fn,alpha=.05,method='wilson')
   screen.append(dict(dimension=target,nivel_minimo=k+1,TP=tp,FN=fn,FP=fp,TN=tn,sensibilidad=tp/(tp+fn),ic95_inf=lo,ic95_sup=hi,precision=tp/(tp+fp) if tp+fp else np.nan))
  # One decision removed per variant. k=7 remains fixed when engineering is disabled.
  for variant,eng,sel,opt in [('Completo',True,True,True),('Sin ingeniería',False,True,True),('Sin selección',True,False,True),('Sin optimización',True,True,False)]:
   vs=[]
   for fi,(tr,va) in enumerate(cv):
    start=time.perf_counter();fit=fit_model(name,xa[train[tr]],y[train[tr]],eng,sel,opt);v=fastf(y[train[va]],fit.predict(xa[train[va]]));vs.append(v);ablfold.append(dict(dimension=target,modelo=name,variante=variant,particion=fi+1,f1_macro=v));log(name,'ablacion_'+variant,target,start,particion=fi+1,f1_macro=v)
   # corrected resampled t interval reflects training overlap, bounded to metric support.
   se=np.sqrt((.1+.25)*np.var(vs,ddof=1));margin=stats.t.ppf(.975,9)*se;abl.append(dict(dimension=target,modelo=name,variante=variant,f1_media=np.mean(vs),ic95_inf=max(0,np.mean(vs)-margin),ic95_sup=min(1,np.mean(vs)+margin),metodo='t corregida por solapamiento; aproximada',n_particiones=10))
   if variant=='Completo':assert np.allclose(vs,fold[(fold.dimension==target)&(fold.modelo==name)].sort_values('particion').f1_macro,atol=1e-12)
  print('Ablación terminada',target,flush=True)
  # MI compared to standardized multinomial coefficients using all nine candidates on development only.
  engx=Engineering().transform(xa[train]);fn=cols+['brecha_programa_laboral','primera_generacion_por_arriendo'];mis=mi(engx,y[train]);alllr=Pipeline([('scale',StandardScaler()),('clf',LogisticRegression(max_iter=1500,random_state=SEED,C=1))]).fit(engx,y[train]);coef=alllr.named_steps['clf'].coef_;keep=est.named_steps['seleccion'].get_support();cor=pd.DataFrame(engx,columns=fn).corr(method='spearman');save(cor.reset_index().rename(columns={'index':'variable'}),'correlaciones_desarrollo_'+target)
  for j,c in enumerate(fn):
   cr=cor[c].drop(c);mx=cr.abs().idxmax();mirows.append(dict(dimension=target,variable=c,informacion_mutua=mis[j],seleccionada=bool(keep[j]),beta_multinomial_max_abs=np.abs(coef[:,j]).max(),beta_nivel5_vs_media=coef[4,j],mayor_correlacion_con=mx,rho=cr[mx],nota='Coeficientes estandarizados multinomiales con nueve candidatos; C=1; no equivalen al beta ordinal'))
  # SHAP exact over the original seven inputs, pipeline recomputes both engineered terms.
  background=xa[train[np.random.default_rng(SEED).choice(len(train),40,replace=False)]]
  fun=lambda x:full.predict_proba(x)[:,3:].sum(1)
  t=time.perf_counter();ex=shap.ExactExplainer(fun,background,feature_names=labels);sv=ex(xa[test],max_evals=128,silent=True);values=sv.values;assert np.max(np.abs(sv.base_values+values.sum(1)-fun(xa[test])))<1e-8
  np.savez_compressed(P/(target+'_shap.npz'),values=values,data=xa[test],base=sv.base_values)
  imp=np.abs(values).mean(0);order=np.argsort(imp)
  for j,c in enumerate(cols):shapglobal.append(dict(dimension=target,variable=c,media_abs_SHAP=imp[j],salida='P(nivel 4 o 5)',background_n=40))
  plt.figure(figsize=(8,4));plt.barh(np.array(labels)[order],imp[order],color='#18445b');plt.xlabel('Contribución absoluta media a P(nivel 4 o 5)');fig('shap_importancia_'+target)
  plt.figure(figsize=(8,4.5));rng=np.random.default_rng(SEED)
  for k,j in enumerate(order):plt.scatter(values[:,j],k+rng.uniform(-.18,.18,len(test)),c=xa[test,j],cmap='coolwarm',s=19,vmin=0 if j>3 else 1,vmax=1 if j>3 else 5)
  plt.yticks(range(7),np.array(labels)[order]);plt.axvline(0,color='gray',lw=.6);plt.xlabel('Valor SHAP para P(nivel 4 o 5)');fig('shap_resumen_'+target)
  for j in order[-3:][::-1]:
   plt.figure(figsize=(5,3.5));plt.scatter(xa[test,j],values[:,j],alpha=.65,color='#18445b');plt.xlabel(labels[j]);plt.ylabel('Valor SHAP');fig('shap_dependencia_'+target+'_'+cols[j])
  ids=list(dict.fromkeys([int(np.argmin(fun(xa[test]))),int(np.argmax(fun(xa[test]))),int(np.argmax(np.abs(y[test]-pred)))]))
  for cn,i in enumerate(ids,1):
   # Publish contributions without row IDs, observed inputs or observed labels.
   for j,c in enumerate(cols):cases.append(dict(dimension=target,caso=f'Caso {cn}',variable=c,SHAP=values[i,j],base=sv.base_values[i],probabilidad=fun(xa[test[i:i+1]])[0]))
   plt.figure(figsize=(8,4));plt.barh(labels,values[i],color=['#be5b40' if v>0 else '#246b91' for v in values[i]]);plt.axvline(0,color='gray',lw=.7);plt.xlabel('Contribución a la probabilidad');plt.title(f'Caso {cn}: base {sv.base_values[i]:.3f}, estimación {fun(xa[test[i:i+1]])[0]:.3f}');fig(f'shap_caso_{target}_{cn}')
  log(name,'SHAP_exacto',target,t,max_error_aditividad=float(np.max(np.abs(sv.base_values+values.sum(1)-fun(xa[test])))))
  for content,n in [(cis,'intervalos_prueba'),(abl,'ablacion'),(ablfold,'ablacion_por_particion'),(verify,'reproduccion_aca2'),(screen,'lectura_matrices'),(mirows,'informacion_mutua_coeficientes'),(shapglobal,'shap_importancia'),(cases,'shap_casos'),(times,'tiempos_reajuste')]:save(content,n)
 # Resampling participant rows, keeping all predictors and outcome together.
 jobs=[(ta,sp) for ta in targets for sp in ['M1','M2']];rr=[];ff=[];diag=[]
 with ProcessPoolExecutor(max_workers=3) as pool:
  for rows,fails,di in pool.map(ordinal_job,jobs):
   rr+=rows;ff+=fails;diag.append(di);save(diag,'bootstrap_ordinal_ejecucion');save(ff,'bootstrap_ordinal_fallos');pd.DataFrame(rr).to_csv(P/'bootstrap_ordinal_replicas.csv',index=False)
 boot=pd.DataFrame(rr);base=pd.read_csv(old/'coeficientes_ordinales.csv');summary=[]
 for (ta,sp,c),g in boot.groupby(['dimension','modelo','variable']):
  beta=g.beta.values;row=base[(base.dimension==ta)&(base.modelo==sp)&(base.variable==c)].iloc[0];point=float(row['beta']);lo,hi=np.quantile(beta,[.025,.975]);summary.append(dict(dimension=ta,modelo=sp,variable=c,beta=point,OR=np.exp(point),ic95_OR_inf=np.exp(lo),ic95_OR_sup=np.exp(hi),proporcion_mismo_signo=np.mean(np.sign(beta)==np.sign(point)),n_validas=len(beta),B_intentadas=BORD))
 save(summary,'bootstrap_ordinal');save(X.corr(method='spearman').reset_index().rename(columns={'index':'variable'}),'correlaciones_predictores')
 packages=['numpy','pandas','scipy','matplotlib','openpyxl','statsmodels','scikit-learn','shap','xgboost'];env={'python':platform.python_version(),'plataforma':platform.platform(),'maquina':'CPU del entorno de ejecución; sin GPU','semilla':SEED,'paquetes':{p:importlib.metadata.version(p) for p in packages},'B_ordinal':BORD,'B_prueba':BTEST,'nota':'El resultado actual se ejecutó fuera de Colab. Al ejecutar el cuaderno, el entorno se vuelve a registrar.'};(ROOT/'results/environment_aca3.json').write_text(json.dumps(env,ensure_ascii=False,indent=2));(ROOT/'requirements.txt').write_text('\n'.join(p+'=='+importlib.metadata.version(p) for p in packages)+'\n');print('ACA3 TERMINADO',flush=True)
if __name__=='__main__':main()
