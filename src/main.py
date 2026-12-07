import pandas as pd
import numpy as np
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración visual general
sns.set_theme(style="whitegrid")

# ==============================================================================
# 1. CARGA Y LIMPIEZA DE DATOS (DATA CLEANING)
# ==============================================================================
df = pd.read_csv('archives/peliculas_licitacion.csv')

# 1.1 Imputación de valores vacíos en Duracion_Min
# Justificación: Se emplea la mediana porque es robusta frente a valores atípicos
# y preserva el centro de la distribución sin distorsionar la varianza.
mediana_duracion = df['Duracion_Min'].median()
df['Duracion_Min'] = df['Duracion_Min'].fillna(mediana_duracion)

# 1.2 Eliminación de outliers en Presupuesto_MDD (Regla de las 3 desviaciones estándar)
# Justificación: Valores superiores a Media + 3*DE representan errores humanos de captura
# que sesgarían los coeficientes de mínimos cuadrados ordinarios (OLS).
media_pres = df['Presupuesto_MDD'].mean()
std_pres = df['Presupuesto_MDD'].std()
limite_superior = media_pres + 3 * std_pres
limite_inferior = media_pres - 3 * std_pres

df_clean = df[(df['Presupuesto_MDD'] >= limite_inferior) &
              (df['Presupuesto_MDD'] <= limite_superior)].copy()

print(f"Registros originales: {len(df)} | Registros limpios: {len(df_clean)}")

# ==============================================================================
# 2. RADIOGRAFÍA DESCRIPTIVA DEL ESTUDIO
# ==============================================================================
print("\n--- ESTADÍSTICOS DESCRIPTIVOS ---")
print(df_clean[['Presupuesto_MDD', 'Marketing_MDD', 'Duracion_Min', 'Calificacion_Audiencia']].describe().round(4))

plt.figure(figsize=(8, 5))
sns.histplot(df_clean['Calificacion_Audiencia'], kde=True, bins=25, color='#2b5c8f')
plt.axvline(df_clean['Calificacion_Audiencia'].mean(), color='red', linestyle='--', label=f"Media: {df_clean['Calificacion_Audiencia'].mean():.2f}")
plt.title('Distribución de Calificaciones de la Audiencia (N = 995)')
plt.xlabel('Calificación de Audiencia')
plt.ylabel('Frecuencia')
plt.legend()
plt.tight_layout()
plt.show()

# ==============================================================================
# 3. REGRESIÓN LINEAL MÚLTIPLE Y ALERTA DE REDUNDANCIA (MULTICOLINEALIDAD)
# ==============================================================================
vars_numericas = ['Presupuesto_MDD', 'Marketing_MDD', 'Duracion_Min', 'Calificacion_Audiencia']

# Matriz de Correlación Visual (Heatmap)
plt.figure(figsize=(7, 5))
sns.heatmap(df_clean[vars_numericas].corr(), annot=True, fmt=".4f", cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Matriz de Correlación - Variables Explicativas y Respuesta')
plt.tight_layout()
plt.show()

# Ajuste del modelo OLS con las 3 variables cuantitativas
X = sm.add_constant(df_clean[['Presupuesto_MDD', 'Marketing_MDD', 'Duracion_Min']])
y = df_clean['Calificacion_Audiencia']
modelo_rlm = sm.OLS(y, X).fit()
print(modelo_rlm.summary())

# Cálculo del Factor de Inflación de la Varianza (VIF) para diagnosticar redundancia
vif_df = pd.DataFrame({
    'Variable': X.columns,
    'VIF': [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
})
print("\n--- DIAGNÓSTICO DE MULTICOLINEALIDAD (VIF) ---")
print(vif_df.round(4))

# ==============================================================================
# 4. VALIDACIÓN DE SUPUESTOS DE LOS RESIDUOS
# ==============================================================================
residuos = modelo_rlm.resid
valores_ajustados = modelo_rlm.fittedvalues

# Pruebas formales: Normalidad (Shapiro-Wilk), Homocedasticidad (Breusch-Pagan), Independencia (Durbin-Watson)
w_stat, p_shapiro = stats.shapiro(residuos)
bp_lm, p_bp, _, _ = het_breuschpagan(residuos, X)
dw = durbin_watson(residuos)

print("\n--- VALIDACIÓN MATEMÁTICA DE SUPUESTOS ---")
print(f"Normalidad (Shapiro-Wilk): W = {w_stat:.4f}, p-valor = {p_shapiro:.4f}")
print(f"Homocedasticidad (Breusch-Pagan): LM = {bp_lm:.4f}, p-valor = {p_bp:.4f}")
print(f"Independencia (Durbin-Watson): DW = {dw:.4f}")

# Gráficos de diagnóstico: Q-Q Plot (Normalidad) y Residuos vs Ajustados (Homocedasticidad/Linealidad)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sm.qqplot(residuos, line='45', fit=True, ax=axes[0])
axes[0].set_title('Gráfico Q-Q de Residuos (Normalidad)')

axes[1].scatter(valores_ajustados, residuos, alpha=0.5, color='#2b5c8f')
axes[1].axhline(0, color='red', linestyle='--')
axes[1].set_title('Residuos vs. Valores Ajustados (Homocedasticidad)')
axes[1].set_xlabel('Valores Ajustados')
axes[1].set_ylabel('Residuos')
plt.tight_layout()
plt.show()

# ==============================================================================
# 5. EL GÉNERO REY: ANOVA DE UN FACTOR Y PRUEBA POST-HOC TUKEY HSD
# ==============================================================================
# Justificación: Se utiliza ANOVA paramétrico para comparar simultáneamente las medias de 3 grupos
# independientes (Acción, Comedia, Drama) controlando el error Tipo I global.
modelo_anova = ols('Calificacion_Audiencia ~ C(Género)', data=df_clean).fit()
tabla_anova = sm.stats.anova_lm(modelo_anova, typ=2)
print("\n--- TABLA ANOVA POR GÉNERO ---")
print(tabla_anova)

# Dado que p < 0.05, aplicamos Tukey HSD para identificar qué pares de géneros difieren
tukey = pairwise_tukeyhsd(endog=df_clean['Calificacion_Audiencia'], groups=df_clean['Género'], alpha=0.05)
print("\n--- COMPARACIONES MÚLTIPLES TUKEY HSD ---")
print(tukey)

# ==============================================================================
# 6. MODELO INTEGRAL Y SIMULADOR INTERACTIVO EN VIVO (PARA EL PITCH)
# ==============================================================================
# Integramos el Género (variable categórica) + variables financieras/técnicas para maximizar precisión
modelo_final_pitch = ols('Calificacion_Audiencia ~ C(Género) + Presupuesto_MDD + Marketing_MDD + Duracion_Min', data=df_clean).fit()

def simulador_hollywood(genero: str, presupuesto: float, marketing: float, duracion: float):
    """
    Calcula la calificación esperada y el intervalo de predicción al 95%
    para una película tentativa ingresada por la junta directiva.
    """
    nuevo_registro = pd.DataFrame({
        'Género': [genero.capitalize()],
        'Presupuesto_MDD': [presupuesto],
        'Marketing_MDD': [marketing],
        'Duracion_Min': [duracion]
    })
    prediccion = modelo_final_pitch.get_prediction(nuevo_registro)
    resumen_pred = prediccion.summary_frame(alpha=0.05)

    calif_esperada = resumen_pred['mean'].values[0]
    ic_pred_inf = resumen_pred['obs_ci_lower'].values[0]
    ic_pred_sup = resumen_pred['obs_ci_upper'].values[0]

    print("\n" + "="*55)
    print(f"PROYECCIÓN DE ÉXITO - HOLLYWOOD STUDIOS")
    print(f"Parámetros: {genero.capitalize()} | Presupuesto: ${presupuesto}M | Mkt: ${marketing}M | {duracion} min")
    print(f"-> Calificación Esperada de la Audiencia: {calif_esperada:.2f} / 100 pts")
    print(f"-> Intervalo de Predicción (95% confianza): [{ic_pred_inf:.2f}, {ic_pred_sup:.2f}] pts")
    print("="*55)

# Ejemplo de ejecución en vivo (descomentar input() durante la presentación):
# g = input("Ingrese Género (Acción, Comedia, Drama): ")
# p = float(input("Ingrese Presupuesto_MDD: "))
# m = float(input("Ingrese Marketing_MDD: "))
# d = float(input("Ingrese Duracion_Min: "))
# simulador_hollywood(g, p, m, d)

simulador_hollywood("Drama", 65.0, 38.0, 110.0)
