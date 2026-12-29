"""Cierre del protocolo descriptivo ACA1, exploratorio por exposición previa al archivo."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import ejecutar_aca3 as a
import numpy as np,pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from zipfile import ZipFile
from io import BytesIO

def statistics_table(tab):
 n=tab.sum();rs=tab.sum(1);cs=tab.sum(0);expected=np.outer(rs,cs)/n;chi=np.divide((tab-expected)**2,expected,out=np.zeros_like(expected),where=expected>0).sum();v=np.sqrt(chi/(n*min(tab.shape[0]-1,tab.shape[1]-1)));k=tab.shape[0]
 freq=cs;rank=np.cumsum(freq)-freq/2+.5;ss=tab@rank;h=12/(n*(n+1))*np.divide(ss*ss,rs,out=np.zeros_like(ss),where=rs>0).sum()-3*(n+1);tie=1-(np.sum(freq**3-freq)/(n**3-n));h=h/tie if tie else 0;eps=max(0,(h-k+1)/(n-k))
 if k==2:
  above=np.tril(np.ones((5,5)),-1);below=above.T;rbc=(np.outer(tab[1],tab[0])*(above-below)).sum()/(rs[0]*rs[1]);effect=rbc
 else:effect=eps
 return chi,v,h,effect

def main():
 X,Y=a.data();rng=np.random.default_rng(a.SEED);B=2000;N=9999;n=len(X);ix=rng.integers(0,n,(B,n));corr=[]
 for target in a.targets:
  yr=stats.rankdata(Y[target]);yp=rng.permuted(np.tile(yr,(N,1)),axis=1);yp-=yr.mean();ym=stats.rankdata(Y[target].values[ix],axis=1);ym-=ym.mean(1,keepdims=True)
  for c in a.cols:
   xr=stats.rankdata(X[c]);xr-=xr.mean();rho=float(np.dot(xr,yr-yr.mean())/np.sqrt(np.sum(xr*xr)*np.sum((yr-yr.mean())**2)));rp=yp@xr/np.sqrt(np.sum(xr*xr)*np.sum((yr-yr.mean())**2));pv=(1+np.sum(np.abs(rp)>=abs(rho)-1e-12))/(N+1)
   xm=stats.rankdata(X[c].values[ix],axis=1);xm-=xm.mean(1,keepdims=True);boot=(xm*ym).sum(1)/np.sqrt((xm*xm).sum(1)*(ym*ym).sum(1));lo,hi=np.quantile(boot,[.025,.975]);corr.append(dict(dimension=target,variable=c,rho=rho,p_permutacion=pv,ic95_inf=lo,ic95_sup=hi,B=B,N_permutaciones=N))
  g=[z for z in corr if z['dimension']==target];padj=multipletests([z['p_permutacion'] for z in g],method='holm')[1]
  for row,pv in zip(g,padj):row['p_holm']=pv
 a.save(corr,'asociaciones_spearman_protocolo')
 with ZipFile(a.ROOT/'data/raw/student_retention_dataset_lapaz_2025.zip') as z:raw=pd.read_excel(BytesIO(z.read(next(k for k in z.namelist() if k.endswith('.xlsx')))),sheet_name='Data')
 program=raw.iloc[:,5].astype(str).str.strip().str.lower();groups={'programa':pd.factorize(program,sort=True)[0],'primera_generacion':X.primera_generacion_si.values,'ayuda_financiera':X.ayuda_financiera_si.values};res=[];proportions=[]
 for target in a.targets:
  y=Y[target].values-1;perm=rng.permuted(np.tile(y,(N,1)),axis=1)
  for label,g in groups.items():
   k=len(np.unique(g));tab=np.bincount(g*5+y,minlength=k*5).reshape(k,5).astype(float);chi,v,h,ef=statistics_table(tab);chi_perm=[];h_perm=[];hi_perm=[]
   expected=np.outer(tab.sum(1),tab.sum(0))/n;eh=np.outer(tab.sum(1),[np.sum(y<3),np.sum(y>=3)])/n;high=np.stack([tab[:,:3].sum(1),tab[:,3:].sum(1)],axis=1);chih=np.sum((high-eh)**2/eh)
   for b in range(N):
    tt=np.bincount(g*5+perm[b],minlength=k*5).reshape(k,5).astype(float);chi_perm.append(np.sum((tt-expected)**2/expected));h_perm.append(statistics_table(tt)[2]);hh=np.stack([tt[:,:3].sum(1),tt[:,3:].sum(1)],axis=1);hi_perm.append(np.sum((hh-eh)**2/eh))
   vb=[];eb=[];diff={j:[] for j in range(k)}
   for b in range(B):
    xx=ix[b];tt=np.bincount(g[xx]*5+y[xx],minlength=k*5).reshape(k,5).astype(float);_,vv,_,ee=statistics_table(tt);vb.append(vv);eb.append(ee);overall=np.mean(y[xx]>=3)
    for j in range(k):diff[j].append(tt[j,3:].sum()/tt[j].sum()-overall)
   mw=stats.mannwhitneyu(y[g==1],y[g==0],alternative='two-sided',method='asymptotic') if k==2 else None
   res.append(dict(dimension=target,grupo=label,n=n,categorias_grupo=k,chi2_cinco_niveles=chi,p_chi_perm=(1+np.sum(np.array(chi_perm)>=chi-1e-10))/(N+1),V_cramer=v,ic95_V_inf=np.quantile(vb,.025),ic95_V_sup=np.quantile(vb,.975),prueba_ordinal='Mann-Whitney (p por permutación de H equivalente)' if k==2 else 'Kruskal-Wallis por permutación',estadistico_ordinal=float(mw.statistic) if k==2 else h,p_ordinal_perm=(1+np.sum(np.array(h_perm)>=h-1e-10))/(N+1),efecto_ordinal=ef,tipo_efecto='Biserial por rangos, grupo1 frente a grupo0' if k==2 else 'Epsilon cuadrado truncado en 0',ic95_efecto_inf=np.quantile(eb,.025),ic95_efecto_sup=np.quantile(eb,.975),p_altos_perm=(1+np.sum(np.array(hi_perm)>=chih-1e-10))/(N+1),B=B,N_permutaciones=N))
   for j in range(k):proportions.append(dict(dimension=target,grupo=label,categoria=j,n=int(tab[j].sum()),porcentaje_altos=100*tab[j,3:].sum()/tab[j].sum(),diferencia_global_pp=100*(tab[j,3:].sum()/tab[j].sum()-np.mean(y>=3)),ic95_diferencia_inf=100*np.quantile(diff[j],.025),ic95_diferencia_sup=100*np.quantile(diff[j],.975),nota='Categoria de programa codificada; no perfil individual. Primera generación y ayuda: 1=Sí, 0=No.'))
  g=[z for z in res if z['dimension']==target]
  for col in ['p_chi_perm','p_ordinal_perm','p_altos_perm']:
   adj=multipletests([z[col] for z in g],method='holm')[1]
   for row,pv in zip(g,adj):row[col+'_holm']=pv
 a.save(res,'contrastes_grupos_protocolo');a.save(proportions,'proporciones_altas_grupos');a.save([dict(categoria=i,programa=v) for i,v in enumerate(sorted(program.unique()))],'codigos_programa')
 print('Protocolo descriptivo terminado',flush=True)
if __name__=='__main__':main()
