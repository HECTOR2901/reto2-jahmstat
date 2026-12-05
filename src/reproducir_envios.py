# =====================================================================
# DATA LEAGUE 2026 - RETO 2 - Equipo JAHMStat
# Reproduce los 3 envíos seleccionados desde los datos crudos:
#   1) sub_mezcla_212.csv      (envío que cuenta; MAE privado 0.004528)
#   2) sub_mezcla_218.csv
#   3) sub_mezcla_w75_216.csv
#
# Uso:  python reproducir_envios.py [carpeta_datos]
#   La carpeta debe tener entrenamiento.csv, prueba.csv y
#   plantilla_envio_reto2.csv. Los CSV se escriben en esa misma carpeta.
#
# Probado con Python 3.12, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3.
#
# Este script junta en un solo archivo la cadena original, sin cambiar
# la lógica:
#   - mezcla_python.py        -> forma histórica + forma del modelo (HGB) 50/50
#   - reto2_data_league.R (1) -> forma histórica sola (sub_190 ... sub_250)
#   - r2.R                    -> 218 y w75_216, calculados A PARTIR de los
#                                CSV ya redondeados a 5 decimales (por eso
#                                aquí se repite ese redondeo intermedio)
# =====================================================================
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB

carpeta = sys.argv[1] if len(sys.argv) > 1 else "."
ruta = lambda f: os.path.join(carpeta, f)

tr = pd.read_csv(ruta("entrenamiento.csv"))
te = pd.read_csv(ruta("prueba.csv"))
pl = pd.read_csv(ruta("plantilla_envio_reto2.csv"))[["ID_PERFIL"]]
IDS = ["P%02d" % i for i in range(1, 21)]


# ---- Perfil = tramo de avance (cortes 25/45/65) x tramo de SOW (25/50/75/100)
def perfil(d):
    a = np.digitize(d.AVANCE_CUO_TOT, [25, 45, 65])
    s = np.digitize(d.SOW_ENT, [25, 50, 75, 100])
    return a * 5 + s + 1


# En entrenamiento hay 1 fila sin AVANCE_CUO_TOT: se descarta.
tr = tr[tr.AVANCE_CUO_TOT.notna()].reset_index(drop=True)
tr["p"] = perfil(tr)
# En prueba hay 1 cliente sin AVANCE_CUO_TOT (SOW_ENT = 100). El script
# original NO lo descarta: np.digitize manda el NaN al último tramo, así que
# cae en P20 y entra al promedio del modelo de P20. Se deja igual porque así
# se generó el envío.
te["p"] = perfil(te)

# ---- 1. Forma histórica: tasa perfil-mes / promedio del mes, media de 4 meses
R = tr.pivot_table(index="p", columns="FECHA", values="TARGET", aggfunc="mean")
forma_h = np.mean([R[c] / R[c].mean() for c in R.columns], axis=0)

# ---- 2. Forma del modelo: HistGradientBoosting sin julio (mes atípico)
feats = [c for c in te.columns if c not in ["ID_REGISTRO", "FECHA", "ID_PERFIL", "p"]]
cat = [c for c in feats if not pd.api.types.is_numeric_dtype(tr[c])]
todo = pd.concat([tr[feats], te[feats]], ignore_index=True)
for c in cat:
    todo[c] = todo[c].astype("category")
Xtr, Xte = todo.iloc[:len(tr)], todo.iloc[len(tr):]

# FECHA viene como texto "AAAA-MM-DD"; "2025-07-31" es julio (tasa media 0.284
# frente a ~0.18-0.19 en mayo, junio y agosto).
sin_julio = (tr.FECHA != "2025-07-31").values
mod = HGB(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=200,
          l2_regularization=10, categorical_features="from_dtype", random_state=0)
mod.fit(Xtr[sin_julio], tr.TARGET[sin_julio])
te["pr"] = mod.predict_proba(Xte)[:, 1]
forma_m = te.groupby("p").pr.mean().values

# ---- 3. Mezcla 50/50
forma = 0.5 * forma_m / forma_m.mean() + 0.5 * forma_h / forma_h.mean()


def escribir(tasas, nombre):
    sub = pl.merge(pd.DataFrame({"ID_PERFIL": IDS, "TASA_ESTIMADA": tasas}), on="ID_PERFIL")
    sub.to_csv(ruta(nombre), index=False)
    return sub


# Envíos intermedios redondeados a 5 decimales (como los CSV que leía r2.R)
mezcla = {n: (forma * n / 1000).round(5) for n in [210, 212, 216, 220, 222]}
hist = {n: (forma_h * n / 1000).round(5) for n in [190, 205, 212, 216, 220, 235, 250]}

# ---- ENVÍO 1: sub_mezcla_212
e212 = escribir(mezcla[212], "sub_mezcla_212.csv")

# ---- ENVÍO 2: sub_mezcla_218 = forma promedio de los 5 CSV de mezcla x 0.218
fx = np.mean([mezcla[n] / (n / 1000) for n in mezcla], axis=0)
e218 = escribir((fx * 0.218).round(5), "sub_mezcla_218.csv")

# ---- ENVÍO 3: sub_mezcla_w75_216 = peso 0.75 al modelo, nivel 0.216
fh = np.mean([hist[n] / (n / 1000) for n in hist], axis=0)
w = 0.75
fw = fh + 2 * w * (fx - fh)   # con w = 0.5 da la mezcla original
ew75 = escribir((fw * 0.216).round(5), "sub_mezcla_w75_216.csv")

# ---- VERIFICACIÓN contra lo que se envió a Kaggle
ENVIADO = {
    "sub_mezcla_212.csv": (e212, [0.24801, 0.22816, 0.22898, 0.22782, 0.09452, 0.25282, 0.24091,
                                  0.23119, 0.21029, 0.09293, 0.26697, 0.25467, 0.22685, 0.19977,
                                  0.09919, 0.28788, 0.26099, 0.24883, 0.2132, 0.12601]),
    "sub_mezcla_218.csv": (e218, [0.25503, 0.23462, 0.23546, 0.23427, 0.0972, 0.25997, 0.24772,
                                  0.23773, 0.21624, 0.09556, 0.27453, 0.26188, 0.23327, 0.20543,
                                  0.102, 0.29603, 0.26838, 0.25587, 0.21923, 0.12957]),
    "sub_mezcla_w75_216.csv": (ew75, [0.25122, 0.23363, 0.23449, 0.23059, 0.09605, 0.25762, 0.24565,
                                      0.23539, 0.21197, 0.09609, 0.26978, 0.25721, 0.23216, 0.20329,
                                      0.1025, 0.29301, 0.26824, 0.2538, 0.21686, 0.13045]),
}
todo_ok = True
for nombre, (sub, ref) in ENVIADO.items():
    ref = pd.Series(ref, index=IDS)
    dif = np.abs(sub.set_index("ID_PERFIL").TASA_ESTIMADA - ref.reindex(sub.ID_PERFIL)).max()
    ok = dif < 5e-6
    todo_ok &= ok
    print(f"{nombre:<24} max |dif| = {dif:.1e}  {'COINCIDE' if ok else 'NO COINCIDE'}")
print("Los 3 envíos se reproducen exactamente." if todo_ok else "ATENCIÓN: hay diferencias.")
sys.exit(0 if todo_ok else 1)
