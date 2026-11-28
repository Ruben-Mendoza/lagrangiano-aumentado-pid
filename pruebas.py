"""
pruebas.py
==========
Pruebas de las funciones de alm_control.py en casos con solución conocida.
Correr con:   python pruebas.py
"""

import numpy as np
import alm_control as ac


def prueba_bfgs_rosenbrock():
    """BFGS + Armijo en la función de Rosenbrock: mínimo en (1, 1)."""
    def fun(x):
        f = 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
        grad = np.array([-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]), 200 * (x[1] - x[0] ** 2)])
        return f, grad
    x, info = ac.bfgs(fun, [-1.2, 1.0], tol=1e-8)
    print(f"1) BFGS en Rosenbrock:        x = {np.round(x, 6)}  (esperado [1, 1]),  {info['iteraciones']} iteraciones")
    assert np.allclose(x, [1, 1], atol=1e-5)


def prueba_ejemplo_cuaderno():
    """Ejemplo del cuaderno (13/10): min 1/2 (x1^2 + x2^2)  s.a.  x1 - 1 = 0.
    Solución: x = (1, 0), multiplicador mu = -1."""
    costo = lambda x: (0.5 * x @ x, x)
    restricciones = lambda x: np.array([x[0] - 1.0])
    jacobiana = lambda x: np.array([[1.0, 0.0]])
    x, mu, info = ac.lagrangiano_aumentado(costo, restricciones, ac.jacobiana_t(jacobiana), [True],
                                           x0=[3.0, -2.0], r0=10.0, tol=1e-8, tol_grad=1e-9, verbose=False)
    print(f"2) Ejemplo del cuaderno:      x = {np.round(x, 6)}, mu = {mu[0]:.6f}  (esperado [1, 0] y -1),"
          f"  {len(info['historia'])} iteraciones externas")
    assert np.allclose(x, [1, 0], atol=1e-6) and abs(mu[0] + 1) < 1e-6
    # el error del multiplicador se achica en un factor 1/(1+r) por iteración (r = 10 fijo)
    errores = [abs(fila["mu"][0] + 1) for fila in info["historia"]]
    print(f"   cociente de errores de mu: {errores[1] / errores[0]:.4f}  (teórico 1/(1+r) = {1/11:.4f})")


def prueba_desigualdad():
    """min (x1-2)^2 + (x2-1)^2  s.a.  x1 + x2 <= 2.   Solución: x = (1.5, 0.5), mu = 1."""
    costo = lambda x: ((x[0] - 2) ** 2 + (x[1] - 1) ** 2, np.array([2 * (x[0] - 2), 2 * (x[1] - 1)]))
    restricciones = lambda x: np.array([x[0] + x[1] - 2.0])
    jacobiana = lambda x: np.array([[1.0, 1.0]])
    x, mu, info = ac.lagrangiano_aumentado(costo, restricciones, ac.jacobiana_t(jacobiana), [False],
                                           x0=[0.0, 0.0], tol=1e-8, tol_grad=1e-9, verbose=False)
    print(f"3) Caso con desigualdad:      x = {np.round(x, 6)}, mu = {mu[0]:.6f}  (esperado [1.5, 0.5] y 1)")
    assert np.allclose(x, [1.5, 0.5], atol=1e-6) and abs(mu[0] - 1) < 1e-6


def prueba_simulacion():
    """Planta de primer orden G(s) = a/(s+a) con control proporcional Kp:
    y(t) = Kp/(1+Kp) (1 - exp(-a (1+Kp) t))."""
    a, Kp = 2.0, 3.0
    planta = ac.planta_desde_ft([a], [1.0, a])
    t = np.linspace(0, 3, 601)
    _, y, _ = ac.simular(planta, ac.controlador_pi(), np.array([Kp, 0.0]), t, np.ones(len(t)))
    y_exacta = Kp / (1 + Kp) * (1 - np.exp(-a * (1 + Kp) * t))
    print(f"4) Simulación vs. analítica:  error máximo = {np.max(np.abs(y - y_exacta)):.2e}")
    assert np.max(np.abs(y - y_exacta)) < 1e-4


def prueba_diapositiva():
    """Ejemplo 1 de la diapositiva de Sistemas de Control: G(s) = 10/s^2 con el compensador
    de adelanto 0.81 (s+1)/(s+3.6).  La diapositiva informa P.O. = 46 % y Ts = 3.8 s."""
    planta = ac.planta_desde_ft([10.0], [1.0, 0.0, 0.0])
    t = np.linspace(0, 10, 2001)
    _, y, u = ac.simular(planta, ac.controlador_adelanto_atraso(), np.array([0.81, 1.0, 3.6]), t, np.ones(len(t)))
    m = ac.medir_respuesta(t, y, u)
    print(f"5) Ejemplo de la diapositiva: sobrepaso = {100*m['sobrepaso']:.1f} %, Ts = {m['t_establecimiento']:.2f} s"
          f"  (diapositiva: 46 % y 3.8 s)")
    assert abs(100 * m["sobrepaso"] - 46) < 1.5 and abs(m["t_establecimiento"] - 3.8) < 0.2


def prueba_gradiente():
    """El gradiente del Lagrangiano aumentado (formulación completa) contra diferencias finitas."""
    planta = ac.planta_rlc(0.039, 0.1, 10.0)
    specs = {"sobrepaso": 0.05, "t_establecimiento": 5.0, "u_max": 8.0, "Kv_min": 0.5, "theta_min": [0, 0, 0]}
    modelo = ac.armar_modelo(planta, ac.controlador_pid(0.1), 3, T=12.0, M=60, specs=specs,
                             escala=[1.0, 10.0, 3.0, 0.5])
    costo, restricciones, restricciones_t, es_igualdad = ac.problema_completo(modelo)
    azar = np.random.default_rng(1)
    n = 3 + modelo["M"] * modelo["N"]
    x = azar.standard_normal(n)
    mu = np.abs(azar.standard_normal(len(es_igualdad)))
    r = 7.0

    def L_aug(x_):
        f, grad_f = costo(x_)
        P = np.where(es_igualdad, mu + r * restricciones(x_), np.maximum(mu + r * restricciones(x_), 0))
        return f + (P @ P - mu @ mu) / (2 * r), grad_f + restricciones_t(x_, P)

    d = azar.standard_normal(n)
    eps = 1e-6
    derivada_df = (L_aug(x + eps * d)[0] - L_aug(x - eps * d)[0]) / (2 * eps)
    derivada = L_aug(x)[1] @ d
    print(f"6) Gradiente (completa):      analítico = {derivada:.6f},  diferencias finitas = {derivada_df:.6f}")
    assert abs(derivada - derivada_df) < 1e-6 * abs(derivada)

    # lo mismo para la formulación reducida
    costo, restricciones, restricciones_t, es_igualdad = ac.problema_reducido(modelo)
    theta = np.array([0.3, 0.8, 0.7])
    mu = np.abs(azar.standard_normal(len(es_igualdad)))

    def L_red(th):
        f, grad_f = costo(th)
        P = np.maximum(mu + r * restricciones(th), 0)
        return f + (P @ P - mu @ mu) / (2 * r), grad_f + restricciones_t(th, P)

    d = azar.standard_normal(3)
    derivada_df = (L_red(theta + eps * d)[0] - L_red(theta - eps * d)[0]) / (2 * eps)
    derivada = L_red(theta)[1] @ d
    print(f"7) Gradiente (reducida):      analítico = {derivada:.6f},  diferencias finitas = {derivada_df:.6f}")
    assert abs(derivada - derivada_df) < 1e-6 * abs(derivada)


if __name__ == "__main__":
    prueba_bfgs_rosenbrock()
    prueba_ejemplo_cuaderno()
    prueba_desigualdad()
    prueba_simulacion()
    prueba_diapositiva()
    prueba_gradiente()
    print("Todas las pruebas pasaron.")
