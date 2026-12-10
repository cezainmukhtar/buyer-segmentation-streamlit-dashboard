import pandas as pd, numpy as np, json, warnings
from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
import gower
warnings.filterwarnings('ignore')
U='data/'  # put raw clients.csv and properties.csv here (do NOT commit them)
c=pd.read_csv(U+'clients.csv'); p=pd.read_csv(U+'properties.csv')
# ---- cleaning
for col in ['client_type','country','region','acquisition_purpose','loan_applied','referral_channel','gender']:
    c[col]=c[col].str.strip().str.title() if col not in('country',) else c[col].str.strip()
c=c.drop_duplicates('client_id')
c['dob']=pd.to_datetime(c.date_of_birth,format='mixed')
c['age']=((pd.Timestamp('2025-12-31')-c.dob).dt.days/365.25).round(1)
p['price']=p.sale_price.str.replace(r'[\$,]','',regex=True).astype(float)
p['ppsf']=p.price/p.floor_area_sqft
s=p[p.listing_status=='Sold']
g=s.groupby('client_ref').agg(n_units=('price','size'),total_spend=('price','sum'),avg_price=('price','mean'),
     avg_ppsf=('ppsf','mean'),office_share=('unit_category',lambda x:(x=='Office').mean()))
d=c.merge(g,left_on='client_id',right_index=True,how='left')
# ---- features (purpose & satisfaction EXCLUDED)
num=['age','total_spend','n_units','avg_ppsf','office_share']
cat=['client_type','loan_applied','referral_channel','country']
X=d[num+cat].copy(); X['total_spend']=np.log(X.total_spend)
Xs=X.copy(); Xs[num]=StandardScaler().fit_transform(X[num])
catidx=list(range(len(num),len(num)+len(cat)))
A=Xs.astype({c_:object for c_ in cat}).values
D=gower.gower_matrix(X.astype({c_:object for c_ in cat}))
res=[]
rng=np.random.RandomState(42)
def fit(data,k,seed=42):
    km=KPrototypes(n_clusters=k,init='Cao',random_state=seed,n_init=3,gamma=0.5)
    km.fit(data,categorical=catidx); return km
for k in range(2,8):
    km=fit(A,k); lab=km.labels_
    sil=silhouette_score(D,lab,metric='precomputed')
    aris=[]
    for b in range(10):
        idx=rng.choice(len(A),len(A),replace=True)
        kb=fit(A[idx],k,seed=b)
        aris.append(adjusted_rand_score(lab,kb.predict(A,categorical=catidx)))
    res.append(dict(k=k,cost=float(km.cost_),silhouette=float(sil),stability_ARI=float(np.mean(aris)),min_size_pct=float(pd.Series(lab).value_counts(normalize=True).min()*100)))
    print(res[-1])
json.dump(res,open('k_selection.json','w'),indent=1)
pd.DataFrame(res).to_csv('k_selection.csv',index=False)

K=3
km=fit(A,K); d['cluster']=km.labels_
d.to_pickle('d.pkl')
pd.set_option('display.width',200)
print(d.groupby('cluster').size())
print(d.groupby('cluster')[['age','n_units','total_spend','avg_ppsf','office_share','satisfaction_score']].mean().round(2))
for col in ['client_type','loan_applied','referral_channel','acquisition_purpose']:
    print(pd.crosstab(d.cluster,d[col],normalize='index').round(2))
print((d.assign(us=d.country=='USA').groupby('cluster').us.mean()).round(2))
print('NMI cluster~purpose',normalize:=normalized_mutual_info_score(d.cluster,d.acquisition_purpose))
base=d.client_type+'|'+d.loan_applied
print('NMI baseline(type|loan)~purpose',normalized_mutual_info_score(base,d.acquisition_purpose))
print('NMI cluster~satisfaction',normalized_mutual_info_score(d.cluster,d.satisfaction_score))
