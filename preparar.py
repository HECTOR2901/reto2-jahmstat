# =====================================================================
# DATA LEAGUE 2026 - RETO 2 - Equipo JAHMStat
# preparar.py: entrena el modelo y precalcula todo lo que usa app.py.
#
# Uso:  python preparar.py [carpeta_datos] [carpeta_salida]
#   carpeta_datos  : con entrenamiento.csv y prueba.csv (por defecto "..")
#   carpeta_salida : donde se guardan los artefactos (por defecto "artefactos")
#
# Actualización mensual: agregar el nuevo mes con TARGET a entrenamiento.csv,
# poner el nuevo corte como prueba.csv y volver a correr este script (~1-2 min).
# =====================================================================
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

import motor as M

t0 = time.time()
datos = sys.argv[1] if len(sys.argv) > 1 else ".."
salida = sys.argv[2] if len(sys.argv) > 2 else "artefactos"
os.makedirs(salida, exist_ok=True)
out = lambda f: os.path.join(salida, f)

tr = pd.read_csv(os.path.join(datos, "entrenamiento.csv"))
te = pd.read_csv(os.path.join(datos, "prueba.csv"))
tr = tr[tr.AVANCE_CUO_TOT.notna()].reset_index(drop=True)
tr["p"] = M.perfil(tr)
feats = M.features(te)
cat = [c for c in feats if not pd.api.types.is_numeric_dtype(tr[c])]
categorias = {c: sorted(pd.concat([tr[c], te[c]]).dropna().unique().tolist()) for c in cat}
meses = sorted(tr.FECHA.unique())
print(f"Datos: {len(tr):,} filas de entrenamiento ({len(meses)} meses), {len(te):,} en el corte.")

# ---------------------------------------------------------------------
# 1. Modelo final (idéntico al envío sub_mezcla_212)
# ---------------------------------------------------------------------
forma_h = M.forma_historica(tr)
sin_atipico = (tr.FECHA != M.MES_ATIPICO).values
modelo = M.nuevo_modelo()
modelo.fit(M.preparar_X(tr, feats, categorias)[sin_atipico], tr.TARGET[sin_atipico])
perf, cli = M.puntuar_corte(te, modelo, feats, categorias, forma_h, M.NIVEL_OCTUBRE)

joblib.dump({"modelo": modelo, "feats": feats, "categorias": categorias, "forma_h": forma_h,
             "nivel": M.NIVEL_OCTUBRE, "meses_entrenamiento": meses,
             "fecha_corte": str(te.FECHA.iloc[0])}, out("modelo.joblib"))
perf.to_csv(out("perfiles_corte.csv"), index=False)
cols_cli = ["ID_REGISTRO", "ID_PERFIL", "PROB_MODELO", "PROB_AJUSTADA", "EDAD", "INGRESO",
            "AVANCE_CUO_TOT", "SOW_ENT", "SALDO_VIGENTE", "NRO_CREDITOS_ACTUAL_ENT",
            "PEOR_CALIFICACION_RCC_ULT12M"]
cli[cols_cli].to_csv(out("clientes_corte.csv.gz"), index=False)

ENVIO_212 = [0.24801, 0.22816, 0.22898, 0.22782, 0.09452, 0.25282, 0.24091, 0.23119, 0.21029,
             0.09293, 0.26697, 0.25467, 0.22685, 0.19977, 0.09919, 0.28788, 0.26099, 0.24883,
             0.2132, 0.12601]
dif = np.abs(perf.TASA_ESTIMADA.round(5).values - ENVIO_212).max()
print(f"Verificación vs sub_mezcla_212: max |dif| = {dif:.1e}",
      "OK" if dif < 5e-6 else "(distinto: revisar datos)")

# ---------------------------------------------------------------------
# 2. Validación histórica: dejar un mes fuera y predecirlo con el resto
# ---------------------------------------------------------------------
val_perf, val_res, captura, sesgos = [], [], [], []
imp = None
X_all = M.preparar_X(tr, feats, categorias)
for mes in meses:
    otros = tr.FECHA != mes
    entreno = (otros & (tr.FECHA != M.MES_ATIPICO)).values
    fh = M.forma_historica(tr[otros])
    mod = M.nuevo_modelo().fit(X_all[entreno], tr.TARGET[entreno])
    prueba = tr[~otros].copy()
    prueba["pr"] = mod.predict_proba(X_all[(~otros).values])[:, 1]
    g = prueba.groupby("p").agg(real=("TARGET", "mean"), fm=("pr", "mean"), n=("pr", "size"))
    g = g.reindex(range(1, 21))
    forma = M.mezclar(g.fm.values, fh)
    # "Nivel" = promedio simple de las 20 tasas por perfil (la métrica del reto
    # es el MAE sobre los 20 perfiles, y forma x nivel tiene ese promedio).
    nivel_real = g.real.mean()
    R_otros = tr[otros & (tr.FECHA != M.MES_ATIPICO)].pivot_table(
        index="p", columns="FECHA", values="TARGET", aggfunc="mean")
    nivel_est = R_otros.mean().mean()
    for tipo_nivel, nivel in [("real", nivel_real), ("estimado", nivel_est)]:
        preds = {"Línea base (misma tasa para todos)": np.full(20, nivel),
                 "Solo histórico por perfil": fh / fh.mean() * nivel,
                 "Modelo JAHMStat (mezcla)": forma * nivel}
        for nombre, pr in preds.items():
            val_res.append({"MES": mes, "NIVEL": tipo_nivel, "METODO": nombre,
                            "MAE": np.mean(np.abs(pr - g.real.values))})
            if tipo_nivel == "real":
                val_perf.append(pd.DataFrame({"MES": mes, "ID_PERFIL": M.IDS, "METODO": nombre,
                                              "TASA_REAL": g.real.values, "TASA_PRED": pr,
                                              "N": g.n.values}))
    # Captura: % de desembolsos que se alcanzan llamando al top-k% de clientes
    orden = prueba.sort_values("pr", ascending=False).TARGET.values
    acum = np.cumsum(orden) / orden.sum()
    for k in range(5, 101, 5):
        captura.append({"MES": mes, "PCT_CLIENTES": k,
                        "PCT_DESEMBOLSOS": acum[int(len(orden) * k / 100) - 1]})
    # Sesgos: tasa real vs predicha (calibrada al mes) por grupo
    prueba["pr_cal"] = prueba.pr * prueba.TARGET.mean() / prueba.pr.mean()
    prueba["GRUPO_EDAD"] = pd.cut(prueba.EDAD, [0, 30, 45, 60, 200],
                                  labels=["<30", "30-44", "45-59", "60+"], right=False)
    for var in ["GENERO", "GRUPO_EDAD"]:
        s = prueba.groupby(var, observed=True).agg(N=("TARGET", "size"), TASA_REAL=("TARGET", "mean"),
                                                   TASA_PRED=("pr_cal", "mean")).reset_index()
        s.insert(0, "VARIABLE", var)
        s.insert(0, "MES", mes)
        sesgos.append(s.rename(columns={var: "GRUPO"}).astype({"GRUPO": str}))
    val_res.append({"MES": mes, "NIVEL": "real", "METODO": "AUC cliente (HGB)",
                    "MAE": roc_auc_score(prueba.TARGET, prueba.pr)})
    print(f"  validación {mes}: listo ({time.time() - t0:.0f}s)")
    if mes == meses[-1]:   # importancia de variables en el último mes fuera de muestra
        idx = np.random.RandomState(0).choice(len(prueba), min(15000, len(prueba)), replace=False)
        r = permutation_importance(mod, X_all[(~otros).values].iloc[idx], prueba.TARGET.iloc[idx],
                                   scoring="roc_auc", n_repeats=3, random_state=0)
        imp = pd.DataFrame({"VARIABLE": feats, "IMPORTANCIA": r.importances_mean}) \
            .sort_values("IMPORTANCIA", ascending=False)

pd.concat(val_perf).to_csv(out("validacion_perfiles.csv"), index=False)
pd.DataFrame(val_res).to_csv(out("validacion_resumen.csv"), index=False)
pd.DataFrame(captura).to_csv(out("captura.csv"), index=False)
pd.concat(sesgos).to_csv(out("sesgos.csv"), index=False)
imp.to_csv(out("importancia.csv"), index=False)
niv = tr.groupby("FECHA").TARGET.agg(N="size", TASA_CLIENTES="mean")
niv["NIVEL_PERFILES"] = tr.pivot_table(index="p", columns="FECHA", values="TARGET", aggfunc="mean").mean()
niv.reset_index().to_csv(out("niveles_mes.csv"), index=False)

# ---------------------------------------------------------------------
# 3. Rasgos de cada perfil (para las explicaciones automáticas)
# ---------------------------------------------------------------------
top = [v for v in imp.VARIABLE if pd.api.types.is_numeric_dtype(te[v])][:8]
te["ID_PERFIL"] = M.perfil(te)
te["ID_PERFIL"] = te.ID_PERFIL.map(lambda i: M.IDS[i - 1])
med = te.groupby("ID_PERFIL")[top].median()
glob = te[top].median()
rasgos = (med / glob.replace(0, np.nan)).reset_index().melt("ID_PERFIL", var_name="VARIABLE",
                                                             value_name="RATIO_VS_TOTAL")
rasgos["MEDIANA_PERFIL"] = med.reset_index().melt("ID_PERFIL").value.values
rasgos["MEDIANA_TOTAL"] = rasgos.VARIABLE.map(glob)
rasgos.to_csv(out("rasgos_perfiles.csv"), index=False)

print(f"Artefactos guardados en '{salida}' en {time.time() - t0:.0f}s.")
