"""Metropolis-Hastings desde cero para (mu, v) del modelo normal con previa NIG."""
import os
import time
import numpy as np

# Hiperparámetros de la previa (fijados por el enunciado)
M0, KAPPA0, ALFA0, BETA0 = 0.0, 0.01, 3.0, 0.1


def log_posterior(mu, v, datos):
    """log p(mu, v | datos) salvo una constante que no depende de (mu, v)."""
    if v <= 0:
        return -np.inf
    n = datos.size
    sc = np.sum((datos - mu) ** 2)
    log_veros = -0.5 * n * np.log(v) - sc / (2.0 * v)
    log_p_mu_v = -0.5 * np.log(v) - KAPPA0 * (mu - M0) ** 2 / (2.0 * v)
    log_p_v = -(ALFA0 + 1.0) * np.log(v) - BETA0 / v
    return log_veros + log_p_mu_v + log_p_v


def metropolis_hastings(datos, inicio, s_mu, s_v, T, rng):
    """Corre T iteraciones (sin contar el estado inicial).

    Devuelve cadena (T+1, 2) con el estado de cada iteración, incluidos los
    repetidos por rechazo, y un vector booleano (T,) de aceptaciones.
    """
    cadena = np.empty((T + 1, 2))
    acepta = np.zeros(T, dtype=bool)
    mu, v = float(inicio[0]), float(inicio[1])
    lp = log_posterior(mu, v, datos)
    cadena[0] = mu, v
    eps = rng.standard_normal((T, 2))      # pasos de la propuesta
    log_u = np.log(rng.random(T))          # uniformes para aceptar/rechazar
    for t in range(T):
        mu_p = mu + s_mu * eps[t, 0]
        v_p = v + s_v * eps[t, 1]
        lp_p = log_posterior(mu_p, v_p, datos)
        if log_u[t] < lp_p - lp:           # regla de aceptación en logaritmos
            mu, v, lp = mu_p, v_p, lp_p
            acepta[t] = True
        cadena[t + 1] = mu, v
    return cadena, acepta


def ejecutar_cadena(tarea):
    """Punto de entrada de cada proceso: una cadena con su propio generador."""
    t_ini = time.time()
    rng = np.random.default_rng(tarea["semilla"])        # SeedSequence propia
    estado_rng = rng.bit_generator.state["state"]["state"]  # estado inicial PCG64
    cadena, acepta = metropolis_hastings(
        tarea["datos"], tarea["inicio"], tarea["s_mu"], tarea["s_v"], tarea["T"], rng)
    t_fin = time.time()
    return {
        "cadena_id": tarea["cadena_id"], "pid": os.getpid(),
        "inicio_unix": t_ini, "termino_unix": t_fin, "duracion_s": t_fin - t_ini,
        "estado_inicial_rng": str(estado_rng),
        "muestras": cadena, "acepta": acepta,
    }
