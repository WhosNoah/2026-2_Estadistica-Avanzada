# 🎬 The Advanced Statistical Showdown — Hollywood Studios

Proyecto integrador para la asignatura de **Estadística Avanzada (2026-2)** de la Facultad de Ciencias Químicas e Ingeniería (UABC). El objetivo es auditar un registro histórico de 1,000 producciones cinematográficas (`peliculas_licitacion.csv`) mediante inferencia estadística, regresión lineal simple y múltiple, análisis de varianza (ANOVA) y un simulador interactivo de predicción de éxito en taquilla/audiencia.

---

## 📁 Estructura del Proyecto

```text
2026-2_Estadistica-Avanzada/
├── archives/
│   └── peliculas_licitacion.csv   # Dataset histórico de 1,000 películas
├── src/
│   └── main.py                    # Pipeline de limpieza, modelado, validación y simulador
├── venv/                          # Entorno virtual de Python (ignorado en Git)
└── README.md                      # Documentación del proyecto
```

---

## 🛠️ Requisitos e Instalación

El proyecto está desarrollado en **Python 3.10+** y utiliza las siguientes bibliotecas científicas: `pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib` y `seaborn`.

### 🪟 En Windows (PowerShell)

1. Crear y activar el entorno virtual desde la raíz del proyecto:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
2. Instalar las dependencias:
   ```powershell
   python -m pip install --upgrade pip
   pip install pandas numpy scipy statsmodels matplotlib seaborn
   ```

### 🐧 En Debian / Linux (Bash)

1. Instalar paquetes base del sistema y crear el entorno virtual:
   ```bash
   sudo apt update && sudo apt install -y python3-pip python3-venv
   python3 -m venv venv
   source venv/bin/activate
   ```
2. Instalar las dependencias dentro del entorno:
   ```bash
   pip install --upgrade pip
   pip install pandas numpy scipy statsmodels matplotlib seaborn
   ```

---

## 🚀 Ejecución del Software y Simulador en Vivo

Con el entorno virtual `(venv)` activo y ubicado en la raíz del proyecto, ejecuta:

```bash
python src/main.py
```

El script realiza automáticamente:
1. **Data Cleaning:** Imputación de valores nulos y filtrado de anomalías.
2. **Análisis Exploratorio:** Estadísticos descriptivos e histograma de distribución.
3. **Modelado Predictivo:** Regresión Lineal Múltiple, matriz de correlación (Heatmap) y diagnóstico de multicolinealidad (VIF).
4. **Control de Calidad Estadístico:** Validación de supuestos de los residuos (Shapiro-Wilk, Breusch-Pagan y Durbin-Watson) y gráficos diagnósticos.
5. **Inferencia Multigrupo:** ANOVA de un factor y prueba Post-Hoc Tukey HSD por género cinematográfico.
6. **Simulador Interactivo:** Función `simulador_hollywood()` que recibe parámetros de una producción tentativa (`Género`, `Presupuesto_MDD`, `Marketing_MDD`, `Duracion_Min`) y devuelve la calificación esperada junto con su **intervalo de predicción al 95%**.

---

## 📊 Resumen Ejecutivo de Hallazgos

### Fase 1: Auditoría Matemática Manual ($n = 12$)
* **Inferencia sobre $\mu = 70$:** Con $\bar{Y} = 72.8167$ y $s = 10.6835$, la prueba $t$ de Student ($t_{\text{calc}} = 0.9133$, $p = 0.3807 > 0.05$) y el intervalo de confianza al 95% ($[66.0287, \; 79.6047]$) indican que **no existe evidencia para afirmar que el sindicato miente**.
* **Regresión Lineal Simple:** $\hat{Y} = 50.7884 + 0.3843X$ ($r = 0.9275$, $R^2 = 86.03\%$). Aunque el ajuste muestral es alto, el tamaño reducido ($n=12$) y la omisión de variables operativas hacen insuficiente depender solo del presupuesto.

### Fase 2: Auditoría Global del Estudio ($N = 995$ registros limpios)
1. **Limpieza de Datos:**
   * Se imputaron **30 valores faltantes** en `Duracion_Min` mediante la **mediana ($109.0\text{ min}$)** para evitar sesgos por valores extremos.
   * Se filtraron **5 registros atípicos** en `Presupuesto_MDD` que excedían $\bar{X} + 3s$ ($205.38\text{ MDD}$) por errores de captura humana.
2. **¿La duración de la película importa?**
   * **No ($p = 0.177$).** Extender la duración del metraje incrementa los costos de producción sin aportar mejoras significativas a la calificación de la audiencia.
3. **¿Existe redundancia entre Presupuesto y Marketing?**
   * **Sí ($r = 0.8856$, $\text{VIF} = 4.64$).** Existe una fuerte multicolinealidad debido a que el presupuesto de marketing se asigna proporcionalmente al costo de producción. Se recomienda desacoplar ambas partidas presupuestarias.
4. **¿Cuál es el género cinematográfico rey?**
   * **Drama** ($73.84$ pts promedio) supera con significancia estadística absoluta ($p < 0.0001$ en ANOVA y Tukey HSD) tanto a **Acción** ($66.50$ pts) como a **Comedia** ($66.31$ pts), representando la mejor oportunidad de retorno en satisfacción de audiencia.

---

## 🎓 Créditos
* **Materia:** Estadística Avanzada — Ingeniería en Software y Tecnologías Emergentes (UABC).
* **Docente:** M.I. Leticia Espinoza Barraza.
* **Estudiante:** Gonzalez Rangel Carlos Alejandro
