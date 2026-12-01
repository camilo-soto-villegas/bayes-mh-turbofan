# ¿A qué temperatura parte un motor de avión? Inferencia bayesiana con Metropolis-Hastings

![Trazas de las 5 cadenas](img/trazas.png)

*Las 5 cadenas de Markov, cada una en su propio proceso, llegan a la misma zona en menos de 500 iteraciones (la línea punteada marca el fin del burn-in).*

## Qué hace, en una frase

Estima la **temperatura típica de salida del compresor (sensor T24)** de una flota de 100 motores turbofán simulados por NASA, y **cuánto varía entre motores**, con un algoritmo de Metropolis-Hastings programado desde cero en Python.

## Resultado

| Qué se estima | Valor | Intervalo creíble 95 % |
|---|---|---|
| Temperatura media de la flota al inicio | **642,40 °R** | 642,33 – 642,47 °R |
| Dispersión de T24 entre motores (una lectura por motor) | **0,35 °R** | 0,31 – 0,40 °R |
| Dónde partiría un motor nuevo | — | 641,70 – 643,09 °R |

El resultado coincide con la solución exacta (el modelo es conjugado) dentro de dos errores de Monte Carlo: el algoritmo está validado.

```mermaid
flowchart LR
    A[100 motores<br/>primer ciclo de T24] --> B[Modelo normal<br/>+ previa]
    B --> C[5 cadenas MH<br/>en paralelo]
    C --> D[Diagnóstico<br/>R-hat, ESS, aceptación]
    D --> E[Temperatura media<br/>y variabilidad]
```

| Los datos | La posterior |
|---|---|
| ![Datos](img/datos.png) | ![Posterior](img/posterior.png) |

## Cómo correrlo

1. Descarga `train_FD001.txt` del [repositorio de datos de NASA (C-MAPSS)](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) y ponlo en `data/`.
2. Instala lo necesario:
   ```bash
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```
3. Abre `metropolis_hastings_T24.ipynb` y elige *Kernel → Restart & Run All*.

## Glosario corto

- **Inferencia bayesiana:** combinar lo que se sabía antes (la *previa*) con los datos para obtener la *posterior*, una distribución de lo que probablemente vale el parámetro.
- **Metropolis-Hastings (MH):** algoritmo que "camina" al azar por los valores posibles y acepta o rechaza cada paso, de modo que pasa más tiempo donde la posterior es más alta.
- **Burn-in:** primeras iteraciones que se descartan mientras la cadena llega a la zona correcta.
- **R-hat y ESS:** chequeos de que las cadenas coinciden (R-hat ≈ 1) y de cuántas muestras independientes equivalen (ESS).
- **°R (Rankine):** escala de temperatura absoluta usada en el set de NASA.

## Detalle técnico

- Modelo: \(x_i \mid \mu, v \sim N(\mu, v)\), con previa \(v \sim \text{InvGamma}(3; 0{,}1)\) y \(\mu \mid v \sim N(0, v/0{,}01)\), sobre T24 − 642 °R.
- MH en logaritmos con paseo aleatorio gaussiano (\(s_\mu = 0{,}05\), \(s_v = 0{,}025\)), 5 cadenas × 100.000 iteraciones en `ProcessPoolExecutor`, burn-in de 10.000, semillas registradas.
- Diagnóstico: \(\hat R \le 1{,}0001\) (clásico y por rangos), aceptación ≈ 41 %, ESS > 53.000.
- Extras: validación contra la posterior exacta, predictiva posterior y un ANOVA de efectos aleatorios con los primeros 30 ciclos, que separa la variación de ciclo a ciclo (≈ 63 %: ruido de medición y de operación) de las diferencias reales entre motores (≈ 37 %).
- Código del muestreador: [`mh_cadena.py`](mh_cadena.py).

Tarea 1 del Electivo *Informática Bayesiana para Ingeniería*, Ingeniería Civil en Mecatrónica, USACH (2026).
