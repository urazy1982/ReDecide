"""Process-level conditional inference on the fixed panel; no pair-item independence."""
import math
import numpy as np
import mpmath as mp
def tcrit(df):
 if not math.isfinite(df):return 1.959963984540054
 assert df>0
 lo,hi=0.,1000.
 for _ in range(70):
  mid=(lo+hi)/2
  tail=float(mp.betainc(df/2,.5,0,df/(df+mid*mid),regularized=True))/2
  if tail>.025:lo=mid
  else:hi=mid
 return (lo+hi)/2
def mean_summary(v):
 v=np.array(v,dtype=float)
 if not len(v):return {'n_processes':0,'estimate':None,'ci95':None,'process_values':[]}
 mu=float(v.mean());se=float(v.std(ddof=1)/math.sqrt(len(v))) if len(v)>1 else None
 half=tcrit(len(v)-1)*se if se is not None else None
 return {'n_processes':len(v),'estimate':mu,'se':se,'df':len(v)-1 if se is not None else None,'ci95':[mu-half,mu+half] if half is not None else None,'process_values':v.tolist()}
def jackknife(countmat,nitems):
 n=len(countmat)
 if n<2:return {'n_processes':n,'estimate':None,'ci95':None,'process_values':[],'numerator':0,'denominator':0}
 total=int(countmat.sum()//2);den=n*(n-1)//2*nitems;theta=total/den
 if n<3:return {'n_processes':n,'estimate':theta,'ci95':None,'process_values':[],'numerator':total,'denominator':den}
 pv=[n*theta-(n-1)*(total-int(countmat[i].sum()))/((n-1)*(n-2)//2*nitems) for i in range(n)]
 out=mean_summary(pv);assert abs(out['estimate']-theta)<1e-12
 out.update(estimate=theta,numerator=total,denominator=den,method='delete-one-process jackknife pseudovalues')
 return out
def welch(x,y):
 x=np.array(x,dtype=float);y=np.array(y,dtype=float)
 assert len(x)>1 and len(y)>1
 est=float(x.mean()-y.mean());v1=float(x.var(ddof=1)/len(x));v2=float(y.var(ddof=1)/len(y));se=math.sqrt(v1+v2)
 if se==0:return {'estimate':est,'se':0.,'df':None,'ci95':[est,est]}
 df=(v1+v2)**2/(v1*v1/(len(x)-1)+v2*v2/(len(y)-1));h=tcrit(df)*se
 return {'estimate':est,'se':se,'df':df,'ci95':[est-h,est+h]}
