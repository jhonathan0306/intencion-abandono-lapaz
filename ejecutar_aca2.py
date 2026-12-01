"""ACA2. Asociaciones ordinales y comparación exploratoria de intención (no abandono).
Ejecutar desde la raíz. La fuente se verifica antes de analizar. Microdatos locales.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from datetime import datetime, timezone
import hashlib,json,time,warnings,platform,importlib.metadata,os
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.multitest import multipletests
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,label_binarize
from sklearn.feature_selection import SelectKBest,mutual_info_classif
from sklearn.model_selection import train_test_split,RepeatedStratifiedKFold,StratifiedKFold,GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score,matthews_corrcoef,confusion_matrix,roc_curve
from xgboost import XGBClassifier
SEED=20261024
np.random.seed(SEED)
ROOT=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
T=ROOT/'results/tables';F=ROOT/'results/figures';T.mkdir(parents=True,exist_ok=True);F.mkdir(parents=True,exist_ok=True)
EXPS=[];WARN=[]
def save(df,name):df.to_csv(T/f'{name}.csv',index=False,encoding='utf-8-sig')
def log(model,stage,target,params,**metrics):
 EXPS.append(dict(fecha=datetime.now(timezone.utc).isoformat(),modelo=model,etapa=stage,dimension=target,parametros=json.dumps(params,ensure_ascii=False,default=str),semilla=SEED,**metrics))
 pd.DataFrame(EXPS).to_csv(ROOT/'results/experiments.csv',index=False)
def figure(name):
 plt.tight_layout();plt.savefig(F/f'{name}.png',dpi=220,bbox_inches='tight');plt.close()
# SHA esperado del archivo exacto recibido, no una nueva descarga supuestamente equivalente.
MANIFEST=json.loads((ROOT/'source_manifest.json').read_text())
zpath=ROOT/'data/raw/student_retention_dataset_lapaz_2025.zip'
if not zpath.exists():
 raise FileNotFoundError('Descargue el ZIP indicado en source_manifest.json y guárdelo en data/raw/. En Colab use la celda de carga. No se incluyen microdatos en el paquete público.')
sha=hashlib.sha256(zpath.read_bytes()).hexdigest()
if sha!=MANIFEST['sha256_zip']:raise ValueError('SHA-256 distinto: detenga la ejecución y revise la versión de la fuente.')
with ZipFile(zpath) as z:
 xname=[n for n in z.namelist() if n.endswith('.xlsx')][0]
 raw=pd.read_excel(BytesIO(z.read(xname)),sheet_name='Data')
assert raw.shape==(333,34)
# Selección de siete predictores por posición documentada en la fuente del ACA1.
academic=['satisfaccion_programa','satisfaccion_docencia','dedicacion_estudio','oportunidades_laborales']
cats=['primera_generacion','vivienda','ayuda_financiera']
targets=['personal','socioeconomica','academica']
d=pd.DataFrame({academic[0]:raw.iloc[:,24],academic[1]:raw.iloc[:,26],academic[2]:raw.iloc[:,27],academic[3]:raw.iloc[:,28],cats[0]:raw.iloc[:,6],cats[1]:raw.iloc[:,16],cats[2]:raw.iloc[:,17]})
# Reglas fijas, independientes de los resultados y de los pliegues.
def yes(v):return str(v).strip().lower() in ['si','sí','yes']
# Vivienda se coteja con el diccionario del ACA1. No se infieren categorías nuevas.
print('Categorías fuente:',{c:sorted(map(str,d[c].unique())) for c in cats},flush=True)
X=d[academic].astype(float).copy()
X['primera_generacion_si']=d[cats[0]].map(yes).astype(int)
X['vivienda_arrendada']=d[cats[1]].astype(str).str.lower().str.contains('arrend').astype(int)
X['ayuda_financiera_si']=d[cats[2]].map(yes).astype(int)
Y=pd.DataFrame({targets[0]:6-pd.to_numeric(raw.iloc[:,11]),targets[1]:6-pd.to_numeric(raw.iloc[:,18]),targets[2]:6-pd.to_numeric(raw.iloc[:,29])}).astype(int)
assert X.notna().all().all() and Y.isin(range(1,6)).all().all()
assert X.iloc[:,4:].sum().tolist()==[147,132,183], 'Cambió una categoría: verificar codificación'
save(pd.DataFrame([{'variable':c,'formula':f'1 si {src} = {cond}; 0 en otro caso','referencia':ref,'justificacion':why} for c,src,cond,ref,why in [('primera_generacion_si',cats[0],'Sí','No','Primera generación familiar universitaria'),('vivienda_arrendada',cats[1],'arrendada','Familiar o propia','Condición residencial'),('ayuda_financiera_si',cats[2],'Sí','No','Recepción de apoyo económico')]]),'referencias_indicadoras')
save(pd.DataFrame([dict(variable=c,mediana=X[c].median(),q1=X[c].quantile(.25),q3=X[c].quantile(.75),ric=X[c].quantile(.75)-X[c].quantile(.25)) for c in academic]+[dict(variable='intencion_'+c,mediana=Y[c].median(),q1=Y[c].quantile(.25),q3=Y[c].quantile(.75),ric=Y[c].quantile(.75)-Y[c].quantile(.25)) for c in targets]),'medianas_ric')
cont=[];cuts=[]
for target in targets:
 for c in X.columns[4:]:
  tab=pd.crosstab(X[c],Y[target]).reindex(index=[0,1],columns=range(1,6),fill_value=0)
  for g in [0,1]:
   for level in range(1,6):cont.append(dict(dimension=target,predictor=c,indicador=g,nivel=level,n=int(tab.loc[g,level])))
  for k in range(1,5):
   for g in [0,1]:
    ix=X[c]==g;cuts.append(dict(dimension=target,predictor=c,umbral=k,indicador=g,n_menor_igual=int((Y.loc[ix,target]<=k).sum()),n_mayor=int((Y.loc[ix,target]>k).sum())))
save(pd.DataFrame(cont),'contingencias_cinco_niveles');save(pd.DataFrame(cuts),'soporte_puntos_corte')
# Diagnósticos y modelos ordinales sobre todos los registros: inferencia exploratoria.
ordrows=[];coeff=[];vifs=[];podiag=[];cutcoeff=[]
for spec,cols in [('M1',academic),('M2',list(X))]:
 xx=sm.add_constant(X[cols],has_constant='add')
 for j,c in enumerate(cols,1):vifs.append(dict(modelo=spec,variable=c,vif=variance_inflation_factor(xx.values,j)))
save(pd.DataFrame(vifs),'vif_matrices_completas')
for target in targets:
 y=Y[target];counts=y.value_counts().reindex(range(1,6));ll=float(np.sum(counts*np.log(counts/len(y))))
 ordrows.append(dict(dimension=target,modelo='M0',n=len(y),p=4,log_verosimilitud=ll,AIC=8-2*ll,convergencia=True,gradiente_max=0))
 log('M0','ordinal',target,{},n=len(y),log_verosimilitud=ll,AIC=8-2*ll,convergencia=True)
 for spec,cols in [('M1',academic),('M2',list(X))]:
  t=time.perf_counter();mod=OrderedModel(y,X[cols],distr='logit')
  with warnings.catch_warnings(record=True) as w:
   fit=mod.fit(method='bfgs',maxiter=1000,gtol=1e-6,disp=False)
  elapsed=time.perf_counter()-t;conv=bool(fit.mle_retvals['converged']);grad=float(np.max(np.abs(mod.score(fit.params))))
  ordrows.append(dict(dimension=target,modelo=spec,n=len(y),p=len(fit.params),log_verosimilitud=fit.llf,AIC=fit.aic,convergencia=conv,gradiente_max=grad,segundos=elapsed))
  log(spec,'ordinal',target,{'predictores':cols},n=len(y),log_verosimilitud=fit.llf,AIC=fit.aic,convergencia=conv,segundos=elapsed)
  for c in cols:
   ci=fit.conf_int().loc[c];coeff.append(dict(dimension=target,modelo=spec,variable=c,beta=fit.params[c],error_estandar=fit.bse[c],OR=np.exp(fit.params[c]),IC95_inferior=np.exp(ci.iloc[0]),IC95_superior=np.exp(ci.iloc[1]),p=fit.pvalues[c]))
  # Cuatro logits acumulativos Y>k. Bloques independientes de parámetros;
  # sandwich por participante conserva dependencia entre sus cuatro respuestas.
  xx=sm.add_constant(X[cols]).values;p=xx.shape[1];n=len(y)
  design=np.zeros((4*n,4*p));response=[]
  for k in range(4):
   design[k*n:(k+1)*n,k*p:(k+1)*p]=xx;response.extend((y.values>k+1).astype(int))
  with warnings.catch_warnings(record=True) as w:
   stacked=sm.GLM(np.array(response),design,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':np.tile(np.arange(n),4)},maxiter=150)
  tests=[]
  for j,c in enumerate(cols,1):
   R=np.zeros((3,4*p))
   for k in range(1,4):R[k-1,k*p+j]=1;R[k-1,j]=-1
   test=stacked.wald_test(R,scalar=True);tests.append(R)
   podiag.append(dict(dimension=target,modelo=spec,variable=c,chi2=float(test.statistic),gl=3,p=float(test.pvalue),convergencia=stacked.converged))
   for k in range(4):cutcoeff.append(dict(dimension=target,modelo=spec,variable=c,umbral=k+1,beta=stacked.params[k*p+j],error_estandar=stacked.bse[k*p+j]))
  test=stacked.wald_test(np.vstack(tests),scalar=True)
  podiag.append(dict(dimension=target,modelo=spec,variable='GLOBAL',chi2=float(test.statistic),gl=3*len(cols),p=float(test.pvalue),convergencia=stacked.converged))
  log(spec,'diagnostico_odds_proporcionales',target,{'metodo':'Wald sandwich por participante; cuatro logits Y>k'},p_global=float(test.pvalue),convergencia=stacked.converged)
  print(target,spec,'ordinal terminado',flush=True)
cr=pd.DataFrame(coeff);cr['p_holm']=np.nan
for _,idx in cr.groupby(['dimension','modelo']).groups.items():cr.loc[idx,'p_holm']=multipletests(cr.loc[idx,'p'],method='holm')[1]
save(cr,'coeficientes_ordinales');save(pd.DataFrame(ordrows),'ajuste_ordinal');save(pd.DataFrame(podiag),'odds_proporcionales');save(pd.DataFrame(cutcoeff),'coeficientes_por_umbral')
# Comparación predictiva auxiliar. Test por dimensión, separado antes de cualquier
# transformación aprendida. El ACA1 exploró todos los registros: test interno, no externo.
class Engineering(BaseEstimator,TransformerMixin):
 def __init__(self,enabled=True):self.enabled=enabled
 def fit(self,X,y=None):return self
 def transform(self,X):
  a=np.asarray(X,dtype=float)
  if not self.enabled:return a
  # Diferencia de percepciones e interacción de condiciones; no índice validado.
  return np.column_stack([a,a[:,0]-a[:,3],a[:,4]*a[:,5]])
def mi(x,y):return mutual_info_classif(x,y,discrete_features=True,random_state=SEED)
def models():
 return {
 'Ingenuo':(DummyClassifier(strategy='prior'),{}),
 'Logistica':(LogisticRegression(max_iter=1500,random_state=SEED),{'clf__C':[.03,.3,3,30]}),
 'L1':(LogisticRegression(penalty='l1',solver='saga',max_iter=2000,random_state=SEED),{'clf__C':[.03,.3,3,30]}),
 'KNN':(KNeighborsClassifier(),{'clf__n_neighbors':[5,11,21,35]}),
 'SVM':(SVC(probability=True,random_state=SEED),{'clf__C':[.1,1,10,100]}),
 'Arbol':(DecisionTreeClassifier(min_samples_leaf=5,random_state=SEED),{'clf__max_depth':[2,3,5,8]}),
 'RandomForest':(RandomForestClassifier(n_estimators=100,min_samples_leaf=3,n_jobs=1,random_state=SEED),{'clf__max_depth':[2,4,6,None]}),
 'XGBoost':(XGBClassifier(n_estimators=60,max_depth=2,learning_rate=.05,n_jobs=1,random_state=SEED,eval_metric='mlogloss'),{'clf__reg_lambda':[.1,1,10,100]}),
 'MLP':(MLPClassifier(hidden_layer_sizes=(16,),max_iter=400,random_state=SEED),{'clf__alpha':[.001,.01,.1,1]})}
def pipe(clf,eng=True,selection=True):
 return Pipeline([('ingenieria',Engineering(eng)),('seleccion',SelectKBest(mi,k=7) if selection else 'passthrough'),('escala',StandardScaler()),('clf',clf)])
def search_fit(name,a,b,eng=True,selection=True):
 clf,grid=models()[name];cv=StratifiedKFold(3,shuffle=True,random_state=SEED)
 gs=GridSearchCV(pipe(clf,eng,selection),grid,cv=cv,scoring='f1_macro',refit=True,n_jobs=1,error_score='raise')
 with warnings.catch_warnings(record=True) as ws:
  warnings.simplefilter('always');gs.fit(a,b)
 WARN.extend([dict(modelo=name,tipo=type(w.message).__name__,mensaje=str(w.message)[:300]) for w in ws])
 return gs

def metrics(y,prob):
 pred=prob.argmax(1);binary=label_binarize(y,classes=range(5))
 return dict(f1_macro=f1_score(y,pred,labels=range(5),average='macro',zero_division=0),auc_roc_macro=roc_auc_score(y,prob,labels=range(5),multi_class='ovr',average='macro'),auc_pr_macro=average_precision_score(binary,prob,average='macro'),MCC=matthews_corrcoef(y,pred))
foldrows=[];testrows=[];bestrows=[];selected=[];ablation=[];bestnames={};spaces=[];splitcounts=[]
for name,(clf,grid) in models().items():spaces.append(dict(modelo=name,espacio=json.dumps(grid),configuraciones=4 if grid else 1,pliegues_internos=3,resto_parametros=str(clf.get_params())))
save(pd.DataFrame(spaces),'espacios_busqueda')
for target in targets:
 y=Y[target].values-1
 train,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED)
 for label,ix in [('desarrollo',train),('prueba',test)]:
  for k in range(5):splitcounts.append(dict(dimension=target,conjunto=label,nivel=k+1,n=int((y[ix]==k).sum())))
 xx=X.values;cv=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=SEED).split(xx[train],y[train]));scores={};finals={}
 for name in models():
  vals=[]
  for f,(a,b) in enumerate(cv):
   t=time.perf_counter();gs=search_fit(name,xx[train[a]],y[train[a]]);elapsed=time.perf_counter()-t
   met=metrics(y[train[b]],gs.predict_proba(xx[train[b]]));vals.append(met['f1_macro'])
   foldrows.append(dict(dimension=target,modelo=name,particion=f+1,repeticion=f//5+1,pliegue=f%5+1,n_entrenamiento=len(a),n_validacion=len(b),segundos=elapsed,**met))
   log(name,'validacion_externa_anidada',target,gs.best_params_,particion=f+1,segundos=elapsed,log_verosimilitud=np.nan,AIC=np.nan,**met)
  scores[name]=float(np.mean(vals))
  t=time.perf_counter();gs=search_fit(name,xx[train],y[train]);elapsed=time.perf_counter()-t;finals[name]=gs
  bestrows.append(dict(dimension=target,modelo=name,mejores_parametros=json.dumps(gs.best_params_),f1_interno=gs.best_score_))
  support=gs.best_estimator_.named_steps['seleccion']
  feature_names=list(X)+['brecha_programa_laboral','primera_generacion_por_arriendo']
  if hasattr(support,'get_support'):
   for c,keep in zip(feature_names,support.get_support()):selected.append(dict(dimension=target,modelo=name,variable=c,seleccionada=bool(keep)))
  prob=gs.predict_proba(xx[test]);met=metrics(y[test],prob)
  testrows.append(dict(dimension=target,modelo=name,n_prueba=len(test),segundos_ajuste_final=elapsed,**met))
  log(name,'prueba_interna',target,gs.best_params_,n=len(test),segundos=elapsed,log_verosimilitud=np.nan,AIC=np.nan,**met)
  print(target,name,'CV F1=',round(scores[name],3),flush=True)
 # Elegir por CV externa, no por prueba. Empates: orden predefinido.
 best=max(scores,key=scores.get);bestnames[target]=best;gs=finals[best];prob=gs.predict_proba(xx[test]);pred=prob.argmax(1)
 cm=confusion_matrix(y[test],pred,labels=range(5));save(pd.DataFrame(cm,columns=[f'pred_{i}' for i in range(1,6)]).assign(real=range(1,6)),f'matriz_confusion_{target}')
 plt.figure(figsize=(6,4));plt.imshow(cm,cmap='Blues');plt.xticks(range(5),range(1,6));plt.yticks(range(5),range(1,6));plt.xlabel('Categoría estimada');plt.ylabel('Categoría observada');plt.title(f'{target} — {best} — prueba interna')
 for i in range(5):
  for j in range(5):plt.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
 figure('confusion_'+target)
 plt.figure(figsize=(6,4));yb=label_binarize(y[test],classes=range(5))
 for k in range(5):
  fpr,tpr,_=roc_curve(yb[:,k],prob[:,k]);plt.plot(fpr,tpr,label=f'Nivel {k+1}')
 plt.plot([0,1],[0,1],'--',color='gray');plt.xlabel('Tasa de falsos positivos');plt.ylabel('Sensibilidad');plt.title(f'ROC uno contra resto — {target}');plt.legend();figure('roc_'+target)
 # Ablación pareada, mismos pliegues y presupuesto, sin ingeniería ni selección.
 for f,(a,b) in enumerate(cv):
  t=time.perf_counter();ab=search_fit(best,xx[train[a]],y[train[a]],eng=False,selection=False);met=metrics(y[train[b]],ab.predict_proba(xx[train[b]]))
  full=next(r for r in foldrows if r['dimension']==target and r['modelo']==best and r['particion']==f+1)
  ablation.append(dict(dimension=target,modelo=best,particion=f+1,f1_con_ingenieria=full['f1_macro'],f1_sin_ingenieria=met['f1_macro'],diferencia=full['f1_macro']-met['f1_macro']))
  log(best,'ablacion_sin_ingenieria',target,ab.best_params_,particion=f+1,segundos=time.perf_counter()-t,**met)
 save(pd.DataFrame(foldrows),'metricas_por_particion');save(pd.DataFrame(testrows),'metricas_prueba');save(pd.DataFrame(bestrows),'mejores_parametros');save(pd.DataFrame(selected),'seleccion_variables');save(pd.DataFrame(ablation),'ablacion');save(pd.DataFrame(splitcounts),'distribucion_particiones')
fold=pd.DataFrame(foldrows);summary=fold.groupby(['dimension','modelo']).agg(f1_media=('f1_macro','mean'),f1_de=('f1_macro','std'),roc_media=('auc_roc_macro','mean'),roc_de=('auc_roc_macro','std'),pr_media=('auc_pr_macro','mean'),pr_de=('auc_pr_macro','std'),mcc_media=('MCC','mean'),mcc_de=('MCC','std'),segundos_media=('segundos','mean')).reset_index();save(summary,'comparacion_modelos')
for target in targets:
 s=summary[summary.dimension==target];plt.figure(figsize=(8,4));plt.errorbar(s.modelo,s.f1_media,yerr=s.f1_de,fmt='o',capsize=4,color='#173c52');plt.xticks(rotation=35,ha='right');plt.ylabel('F1 macro media y desviación');plt.title('Validación anidada 5 × 2 — '+target);figure('comparacion_'+target)
save(pd.DataFrame(WARN).drop_duplicates(),'advertencias_ajuste')
(ROOT/'results/resumen_aca2.json').write_text(json.dumps({'seed':SEED,'n':len(X),'best_by_cv':bestnames,'source_sha256':sha,'notas':['Prueba interna posterior a exploración ACA1; no validación externa','AIC y loglik no aplican a clasificadores sin verosimilitud paramétrica comparable','Sin fechas longitudinales; no rezagos, LSTM ni GRU','Sin SMOTE ni balanceo; estrategia uniforme, F1 macro como métrica principal','4 configuraciones por modelo entrenable; línea base fija exenta','No serialización pública de modelos entrenados ni microdatos']},indent=2,ensure_ascii=False))
pkgs=['numpy','pandas','scipy','matplotlib','openpyxl','statsmodels','scikit-learn','xgboost']
(ROOT/'requirements.txt').write_text('\n'.join(p+'=='+importlib.metadata.version(p) for p in pkgs)+'\n')
(ROOT/'results/environment_aca2.json').write_text(json.dumps({'python':platform.python_version(),'platform':platform.platform(),'semilla':SEED,'packages':{p:importlib.metadata.version(p) for p in pkgs}},indent=2))
print('ACA2 terminado',bestnames,flush=True)
