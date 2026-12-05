# Data League 2026 · Reto 2 · Equipo JAHMStat

**Objetivo:** predecir la tasa de desembolso de crédito de consumo del mes siguiente (octubre 2025) para cada uno de los 20 perfiles de clientes (P01–P20).

**Envío elegido:** `sub_mezcla_212.csv` · **Métrica: MAE privado = 0.004528**.
El código de este repositorio reproduce ese envío exactamente (diferencia máxima < 5e-6 frente a lo subido a Kaggle).

**Método:** tasa del perfil = forma × nivel.
- Forma = 50 % forma histórica (tasa del perfil en cada mes / promedio del mes, media de may–ago 2025) + 50 % forma de un `HistGradientBoostingClassifier` entrenado por cliente con 47 variables, sin el corte atípico de julio.
- Nivel = 0.212 (promedio de las 20 tasas).

## Estructura

| Carpeta / archivo | Contenido |
|---|---|
| `data/` | **Vacía.** Aquí van `entrenamiento.csv`, `prueba.csv` y `plantilla_envio_reto2.csv` (no se publican: las bases lo prohíben). |
| `notebooks/` | Análisis y pruebas: `prueba_con_sin_julio.py` (por qué el modelo se entrena sin julio). |
| `src/` | `reproducir_envios.py`: preparación, modelo y predicción. Genera los 3 envíos seleccionados y verifica que coinciden con Kaggle. |
| `models/` | Modelos entrenados (opcional, no se versionan). |
| `mvp/` | Tablero Streamlit "Radar de desembolsos": `motor.py` (lógica del modelo), `preparar.py` (entrena, valida y guarda `mvp/artefactos/`), `app.py` (tablero). |
| `requirements.txt` | Librerías y versiones exactas. |

## Cómo correrlo paso a paso (Python 3.12)

```bash
# 1. Instalar librerías (mismas versiones con que se validó)
pip install -r requirements.txt

# 2. Copiar los datos del reto en data/
#    data/entrenamiento.csv  data/prueba.csv  data/plantilla_envio_reto2.csv

# 3. Reproducir el envío de Kaggle (escribe los CSV en data/)
python src/reproducir_envios.py data
#   sub_mezcla_212.csv       max |dif| = 0.0e+00  COINCIDE
#   sub_mezcla_218.csv       ...                  COINCIDE
#   sub_mezcla_w75_216.csv   ...                  COINCIDE

# 4. MVP: preparar artefactos (1 a 2 min) y abrir el tablero
cd mvp
python preparar.py ../data
streamlit run app.py        # http://localhost:8501
```

Versiones: scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, streamlit ≥ 1.40, plotly ≥ 5.20.

## MVP (secciones)

Resumen (matriz 4×5 de tasas por perfil), ¿A quién llamar?, Escenarios del nivel del mes, Validación contra línea base (dejar un mes fuera: −83 % de error, mejor que la línea base en 4 de 4 meses; incluye la prueba con y sin julio), Explicaciones automáticas, Actualizar datos (nuevo corte mensual, sesgos, privacidad).

## Notas

- `mvp/artefactos/` contiene IDs de clientes: está en `.gitignore` y no se publica.
- Un cliente de prueba sin `AVANCE_CUO_TOT` cae en P20, igual que en el envío original.
- Uso de IA declarado: el código del tablero y este repositorio se armaron con apoyo de un asistente de IA (Claude) y fueron revisados por el equipo.
