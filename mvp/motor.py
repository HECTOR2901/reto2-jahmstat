# =====================================================================
# DATA LEAGUE 2026 - RETO 2 - Equipo JAHMStat
# motor.py: lógica del modelo, compartida por preparar.py y app.py.
# Es la MISMA lógica de reproducir/reproducir_envios.py (sub_mezcla_212):
#   forma histórica (tasa perfil-mes / promedio del mes, media de meses)
#   + forma del modelo HGB (entrenado sin julio), mezcla 50/50,
#   tasa del perfil = forma x nivel del mes (0.212 para octubre).
# =====================================================================
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB

IDS = ["P%02d" % i for i in range(1, 21)]
CORTES_AVANCE = [25, 45, 65]
CORTES_SOW = [25, 50, 75, 100]
NO_FEATS = ["ID_REGISTRO", "FECHA", "TARGET", "ID_PERFIL", "p"]
MES_ATIPICO = "2025-07-31"
NIVEL_OCTUBRE = 0.212
PESO_MODELO = 0.5

TRAMOS_AVANCE = ["Avance <25%", "Avance 25-45%", "Avance 45-65%", "Avance >=65%"]
TRAMOS_SOW = ["SOW <25", "SOW 25-50", "SOW 50-75", "SOW 75-100", "SOW =100"]


def perfil(d):
    """Perfil 1..20 = tramo de avance (25/45/65) x tramo de SOW (25/50/75/100)."""
    a = np.digitize(d.AVANCE_CUO_TOT, CORTES_AVANCE)
    s = np.digitize(d.SOW_ENT, CORTES_SOW)
    return a * 5 + s + 1


def descripcion_perfiles():
    filas = []
    for i, pid in enumerate(IDS):
        a, s = divmod(i, 5)
        filas.append({"ID_PERFIL": pid, "p": i + 1, "TRAMO_AVANCE": TRAMOS_AVANCE[a],
                      "TRAMO_SOW": TRAMOS_SOW[s]})
    return pd.DataFrame(filas)


def features(df):
    return [c for c in df.columns if c not in NO_FEATS]


def preparar_X(df, feats, categorias):
    """Aplica a cualquier corte las mismas categorías con las que se entrenó."""
    X = df[feats].copy()
    for c, cats in categorias.items():
        X[c] = pd.Categorical(X[c], categories=cats)
    return X


def forma_historica(tr):
    """Tasa perfil-mes / promedio del mes, promediada sobre los meses."""
    R = tr.pivot_table(index="p", columns="FECHA", values="TARGET", aggfunc="mean")
    R = R.reindex(range(1, 21))
    return np.nanmean([R[c] / R[c].mean() for c in R.columns], axis=0)


def nuevo_modelo():
    return HGB(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=200,
               l2_regularization=10, categorical_features="from_dtype", random_state=0)


def mezclar(forma_m, forma_h, peso_modelo=PESO_MODELO):
    return peso_modelo * forma_m / np.mean(forma_m) + (1 - peso_modelo) * forma_h / np.mean(forma_h)


def puntuar_corte(corte, modelo, feats, categorias, forma_h, nivel=NIVEL_OCTUBRE,
                  peso_modelo=PESO_MODELO):
    """Devuelve (tabla por perfil, tabla por cliente) para un corte mensual."""
    corte = corte.copy()
    corte["p"] = perfil(corte)
    corte["PROB_MODELO"] = modelo.predict_proba(preparar_X(corte, feats, categorias))[:, 1]
    g = corte.groupby("p").agg(N_CLIENTES=("PROB_MODELO", "size"), PROB_MEDIA=("PROB_MODELO", "mean"))
    g = g.reindex(range(1, 21))
    forma_m = g.PROB_MEDIA.values
    forma = mezclar(forma_m, forma_h, peso_modelo)
    perf = descripcion_perfiles()
    perf["N_CLIENTES"] = g.N_CLIENTES.fillna(0).astype(int).values
    perf["FORMA_HIST"] = forma_h / np.mean(forma_h)
    perf["FORMA_MODELO"] = forma_m / np.nanmean(forma_m)
    perf["FORMA"] = forma
    perf["TASA_ESTIMADA"] = forma * nivel
    perf["CREDITOS_ESPERADOS"] = perf.TASA_ESTIMADA * perf.N_CLIENTES
    # Probabilidad individual calibrada al nivel del perfil: conserva el orden
    # del modelo dentro del perfil y suma exactamente los créditos esperados.
    factor = dict(zip(perf.p, perf.TASA_ESTIMADA / g.PROB_MEDIA.values))
    corte["PROB_AJUSTADA"] = (corte.PROB_MODELO * corte.p.map(factor)).clip(0, 1)
    corte["ID_PERFIL"] = corte.p.map(lambda i: IDS[i - 1])
    return perf, corte
