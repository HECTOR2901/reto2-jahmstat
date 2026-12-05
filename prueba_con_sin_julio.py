# Prueba: modelo HGB entrenado con y sin el corte de julio, prediciendo cada mes normal fuera de muestra.
# Uso (desde la raíz del repo): python notebooks/prueba_con_sin_julio.py
import pandas as pd,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
tr=pd.read_csv('data/entrenamiento.csv');tr=tr[tr.AVANCE_CUO_TOT.notna()].reset_index(drop=True)
tr['p']=np.digitize(tr.AVANCE_CUO_TOT,[25,45,65])*5+np.digitize(tr.SOW_ENT,[25,50,75,100])+1
f=[c for c in tr.columns if c not in['ID_REGISTRO','FECHA','ID_PERFIL','p','TARGET']]
X=tr[f].copy()
for c in f:
  if not pd.api.types.is_numeric_dtype(X[c]):X[c]=X[c].astype('category')
for test in ['2025-05-31','2025-06-30','2025-08-31']:
  te=tr.FECHA==test;real=tr[te].groupby('p').TARGET.mean();rs=real/real.mean()
  for wj in [True,False]:
    m=(~te)&(wj|(tr.FECHA!='2025-07-31'))
    mod=HGB(learning_rate=0.05,max_iter=200,max_leaf_nodes=15,min_samples_leaf=200,l2_regularization=10,categorical_features='from_dtype',random_state=0).fit(X[m],tr.TARGET[m])
    pr=pd.Series(mod.predict_proba(X[te])[:,1],index=tr.index[te])
    fm=pr.groupby(tr.p[te]).mean()
    print(test,'con julio' if wj else 'sin julio','MAE forma',round(np.abs(fm/fm.mean()-rs).mean(),4),'nivel pred',round(fm.mean(),3),'real',round(real.mean(),3))
