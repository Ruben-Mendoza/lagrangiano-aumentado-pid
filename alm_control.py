"""
alm_control.py
==============
Sintonía de controladores con especificaciones mediante el método del
Lagrangiano aumentado (Ito-Kunisch, cap. 3; cuaderno de clase 13/10 y 15/10).

El archivo tiene tres partes:

  PARTE 1  Optimización genérica (no sabe nada de control):
           armijo, bfgs, lagrangiano_aumentado.
  PARTE 2  Modelo de control: planta, controlador, lazo cerrado, simulación,
           especificaciones, y las dos formulaciones del problema
           (completa: incógnitas (theta, z);  reducida: incógnita theta).
  PARTE 3  Uso: la función principal `sintonizar`, medición de la respuesta,
           verificación con tolerancias y gráficos.

Notación (la del informe):
  theta        parámetros del controlador (por ejemplo Kp, Ki, Kd)
  z(t)         estado del lazo cerrado = (estado de la planta, estado del controlador)
  z' = A_th z + b_th y_ref ,  y = c.z ,  u = k_th.z + d_th y_ref
  g(x)         vector con TODAS las restricciones: igualdades (= 0) y desigualdades (<= 0)
  mu, r        multiplicadores y parámetro de penalización
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import minimize


# =====================================================================
# PARTE 1.  OPTIMIZACIÓN GENÉRICA
# =====================================================================

def armijo(fun, x, f_x, grad_x, d, s=1.0, sigma=1e-4, beta=0.5, max_reducciones=45):
    """Regla de Armijo con back-tracking (cuaderno, clase 03/09).

    Busca alpha = s, beta*s, beta^2*s, ... hasta que
        f(x + alpha d) <= f(x) + alpha * sigma * <grad f(x), d>.

    `fun(x)` devuelve (valor, gradiente).
    Devuelve (alpha, f_nuevo, grad_nuevo); alpha = None si no encontró paso.
    """
    pendiente = grad_x @ d                    # phi'(0) = <grad f(x), d>, negativa si d es de descenso
    alpha = s
    for _ in range(max_reducciones):
        f_nuevo, grad_nuevo = fun(x + alpha * d)
        if np.isfinite(f_nuevo) and f_nuevo <= f_x + alpha * sigma * pendiente:
            return alpha, f_nuevo, grad_nuevo
        alpha = beta * alpha
    return None, f_x, grad_x


def bfgs(fun, x0, tol=1e-6, max_iter=5000, W0=None):
    """Método cuasi-Newton BFGS con búsqueda de Armijo (cuaderno, clase 03/09).

    Minimiza una función sin restricciones.  `fun(x)` devuelve (valor, gradiente).
    W aproxima la inversa del Hessiano y se actualiza con la fórmula del cuaderno
    (familia de Broyden con xi = 1):

        W+ = W + p p^T/<p,q> - W q q^T W/<Wq,q> + tau v v^T,
        p = x_nuevo - x,  q = grad_nuevo - grad,  tau = <Wq,q>,  v = p/<p,q> - Wq/tau.

    W0 (opcional) es una aproximación inicial de la inversa del Hessiano; sirve para
    aprovechar la W de una minimización anterior parecida.

    Devuelve (x, info) con info = {"iteraciones", "norma_gradiente", "f", "motivo", "W"}.
    """
    x = np.array(x0, dtype=float)
    n = len(x)
    f, grad = fun(x)
    W = np.eye(n) if W0 is None else W0
    primera_actualizacion = W0 is None
    motivo = "se alcanzó max_iter"
    k = 0
    for k in range(max_iter):
        if np.linalg.norm(grad) <= tol:
            motivo = "gradiente <= tol"
            break

        d = -W @ grad                         # dirección cuasi-Newton
        if grad @ d >= 0:                     # W perdió la definición positiva (redondeo): reiniciar
            W = np.eye(n)
            d = -grad
        alpha, f_nuevo, grad_nuevo = armijo(fun, x, f, grad, d)
        if alpha is None:                     # último recurso: máximo descenso
            W = np.eye(n)
            d = -grad
            alpha, f_nuevo, grad_nuevo = armijo(fun, x, f, grad, d)
            if alpha is None:
                motivo = "Armijo no encontró paso (precisión de máquina)"
                break

        p = alpha * d
        q = grad_nuevo - grad
        pq = p @ q
        if pq > 1e-10 * np.linalg.norm(p) * np.linalg.norm(q):   # W+ es def. positiva sii <p,q> > 0
            if primera_actualizacion:         # escalado inicial habitual: W0 = <p,q>/<q,q> I
                W = (pq / (q @ q)) * np.eye(n)
                primera_actualizacion = False
            Wq = W @ q
            tau = q @ Wq
            v = p / pq - Wq / tau
            W = W + np.outer(p, p) / pq - np.outer(Wq, Wq) / tau + tau * np.outer(v, v)

        x, f, grad = x + p, f_nuevo, grad_nuevo
        if np.linalg.norm(p) <= 1e-13 * (1.0 + np.linalg.norm(x)):
            motivo = "paso despreciable (precisión de máquina)"
            break

    info = {"iteraciones": k, "norma_gradiente": np.linalg.norm(grad), "f": f, "motivo": motivo, "W": W}
    return x, info


def lagrangiano_aumentado(costo, restricciones, restricciones_t, es_igualdad, x0, mu0=None,
                          r0=10.0, tau=0.5, gamma=4.0, r_max=1e5,
                          tol=1e-6, tol_grad=1e-5, max_iter=40, tol_interna0=1e-2,
                          max_iter_interno=5000, minimizador="bfgs", heredar_W=True, verbose=True):
    """Método del Lagrangiano aumentado inexacto (cuaderno, clase 15/10).

    Resuelve    min f(x)   s.a.   g_i(x) = 0 (i igualdad),   g_i(x) <= 0 (i desigualdad).

    Entradas (todas funciones de x, un vector de numpy):
      costo(x)                -> (f(x), gradiente de f)
      restricciones(x)        -> g(x), vector de largo m
      restricciones_t(x, w)   -> g'(x)^T w   (jacobiana traspuesta por un vector w de largo m)
      es_igualdad             -> vector booleano de largo m
      x0, mu0                 -> punto y multiplicadores iniciales
    Parámetros del algoritmo:
      r0, gamma, r_max        -> penalización inicial, factor de aumento y tope
      tau                     -> la infactibilidad debe bajar al menos este factor; si no, r aumenta
      tol, tol_grad           -> tolerancias finales de infactibilidad (eta) y de gradiente
      minimizador             -> "bfgs" (el nuestro) o "scipy" (L-BFGS-B de scipy, para comparar)
      heredar_W               -> BFGS arranca cada minimización con la W final de la anterior

    Fórmulas, con Q = {nu : nu_i libre si igualdad, nu_i >= 0 si desigualdad}:
      L(x; mu, r) = f(x) + ( ||P_Q(mu + r g(x))||^2 - ||mu||^2 ) / (2 r)
      grad L      = grad f(x) + g'(x)^T P_Q(mu + r g(x))
      mu+         = P_Q(mu + r g(x))
      eta         = || mu/r - P_Q(mu/r + g(x)) ||        (infactibilidad + complementariedad)

    Devuelve (x, mu, info).  info["historia"] guarda una fila por iteración externa.
    """
    es_igualdad = np.asarray(es_igualdad, dtype=bool)

    def proyectar_Q(nu):
        return np.where(es_igualdad, nu, np.maximum(nu, 0.0))

    x = np.array(x0, dtype=float)
    mu = np.zeros(len(es_igualdad)) if mu0 is None else np.array(mu0, dtype=float)
    r = float(r0)
    eta_anterior = np.inf
    historia = []
    evaluaciones = [0]
    t_inicio = time.time()
    convergio = False
    W = None                                   # inversa del Hessiano que BFGS va heredando

    for k in range(max_iter):
        # --- Paso 1: minimizar (aprox.) el Lagrangiano aumentado en x, con mu y r fijos
        def L_aug(x_):
            evaluaciones[0] += 1
            f, grad_f = costo(x_)
            P = proyectar_Q(mu + r * restricciones(x_))
            valor = f + (P @ P - mu @ mu) / (2.0 * r)
            return valor, grad_f + restricciones_t(x_, P)

        tol_interna = max(tol_grad, tol_interna0 * 0.3 ** k)   # epsilon_k -> 0
        if minimizador == "bfgs":
            x, info_int = bfgs(L_aug, x, tol=tol_interna, max_iter=max_iter_interno,
                               W0=W if heredar_W else None)
            iter_int, norma_grad, W = info_int["iteraciones"], info_int["norma_gradiente"], info_int["W"]
        elif minimizador == "scipy":
            # L-BFGS-B mide el gradiente en norma infinito: tol/raiz(n) garantiza la norma 2
            sol = minimize(L_aug, x, jac=True, method="L-BFGS-B",
                           options={"gtol": tol_interna / np.sqrt(len(x)), "ftol": 1e-16,
                                    "maxiter": max_iter_interno, "maxfun": 4 * max_iter_interno, "maxcor": 30})
            x, iter_int, norma_grad = sol.x, sol.nit, np.linalg.norm(sol.jac)
        else:
            raise ValueError("minimizador debe ser 'bfgs' o 'scipy'")

        # --- Paso 2: medir infactibilidad y actualizar multiplicadores
        g = restricciones(x)
        eta = np.linalg.norm(mu / r - proyectar_Q(mu / r + g))
        mu = proyectar_Q(mu + r * g)
        f = costo(x)[0]

        historia.append({"k": k, "r": r, "x": x.copy(), "mu": mu.copy(), "f": f, "eta": eta,
                         "norma_grad": norma_grad, "iter_internas": iter_int,
                         "evaluaciones": evaluaciones[0], "tiempo": time.time() - t_inicio})
        if verbose:
            print(f"  k={k:2d}  r={r:9.1f}  iter.int={iter_int:5d}  f={f:.6f}  "
                  f"eta={eta:.2e}  |grad L|={norma_grad:.2e}")

        # --- Paso 3: criterio de parada y actualización de r
        if eta <= tol and norma_grad <= tol_grad:
            convergio = True
            break
        if eta > tau * eta_anterior:           # la infactibilidad no bajó lo suficiente
            r = min(gamma * r, r_max)
        eta_anterior = eta

    info = {"historia": historia, "convergio": convergio, "r_final": r,
            "evaluaciones": evaluaciones[0], "tiempo": time.time() - t_inicio,
            "iter_internas_totales": sum(h["iter_internas"] for h in historia)}
    return x, mu, info


def jacobiana_t(jacobiana):
    """Ayuda para problemas chicos: arma restricciones_t a partir de una función jacobiana(x)."""
    return lambda x, w: jacobiana(x).T @ w


# =====================================================================
# PARTE 2.  MODELO DE CONTROL
# =====================================================================

# ---------- Plantas:  x' = A_p x + B_p u ,  y = C_p x ----------------

def planta_rlc(R, L, C):
    """Circuito RLC serie, entrada = tensión de la fuente, salida = tensión del capacitor.

    Estado x = (v_C, i).  Usar unidades coherentes, por ejemplo
    (kOhm, H, uF) -> (V, mA, ms)   o   (Ohm, H, F) -> (V, A, s).
    """
    A_p = np.array([[0.0, 1.0 / C], [-1.0 / L, -R / L]])
    B_p = np.array([0.0, 1.0 / L])
    C_p = np.array([1.0, 0.0])
    return A_p, B_p, C_p


def planta_desde_ft(num, den):
    """Planta dada por su función de transferencia G(s) = num(s)/den(s) (coeficientes en
    potencias decrecientes de s).  Debe ser estrictamente propia (grado num < grado den)."""
    A_p, B_p, C_p, D_p = signal.tf2ss(num, den)
    if abs(D_p[0, 0]) > 1e-12:
        raise ValueError("La planta debe ser estrictamente propia.")
    return A_p, B_p.ravel(), C_p.ravel()


# ---------- Controladores:  theta -> (A_c, B_c, C_c, D_c) -------------
# x_c' = A_c x_c + B_c err ,  u = C_c x_c + D_c err ,  err = y_ref - y

def controlador_pid(tau_f=0.1):
    """PID con derivada filtrada.  theta = (Kp, Ki, Kd).
    C(s) = Kp + Ki/s + Kd s/(tau_f s + 1).  Estado x_c = (integral del error, error filtrado)."""
    def controlador(theta):
        Kp, Ki, Kd = theta
        A_c = np.array([[0.0, 0.0], [0.0, -1.0 / tau_f]])
        B_c = np.array([1.0, 1.0 / tau_f])
        C_c = np.array([Ki, -Kd / tau_f])
        D_c = Kp + Kd / tau_f
        return A_c, B_c, C_c, D_c
    return controlador


def controlador_pi():
    """PI.  theta = (Kp, Ki).  C(s) = Kp + Ki/s."""
    def controlador(theta):
        Kp, Ki = theta
        return np.array([[0.0]]), np.array([1.0]), np.array([Ki]), Kp
    return controlador


def controlador_adelanto_atraso():
    """Compensador de adelanto o atraso.  theta = (K, z, p).  C(s) = K (s + z)/(s + p)."""
    def controlador(theta):
        K, z, p = theta
        return np.array([[-p]]), np.array([1.0]), np.array([K * (z - p)]), K
    return controlador


# ---------- Lazo cerrado y simulación ---------------------------------

def lazo_cerrado(planta, controlador, theta):
    """Arma  z' = A_th z + b_th y_ref,  y = c.z,  u = k_th.z + d_th y_ref,  con z = (x, x_c)."""
    A_p, B_p, C_p = planta
    A_c, B_c, C_c, D_c = controlador(theta)
    A_th = np.block([[A_p - D_c * np.outer(B_p, C_p), np.outer(B_p, C_c)],
                     [-np.outer(B_c, C_p), A_c]])
    b_th = np.concatenate([D_c * B_p, B_c])
    c = np.concatenate([C_p, np.zeros(len(B_c))])
    k_th = np.concatenate([-D_c * C_p, C_c])
    d_th = D_c
    return A_th, b_th, c, k_th, d_th


def integrar(A_th, b_th, t, y_ref):
    """Resuelve z' = A_th z + b_th y_ref, z(0) = 0, en la malla t con la regla del punto medio:
        (I - h/2 A_th) z_j = (I + h/2 A_th) z_{j-1} + h b_th ybar_j.
    Devuelve Z de tamaño (M+1) x N."""
    h = t[1] - t[0]
    I = np.eye(len(b_th))
    avance = np.linalg.solve(I - h / 2 * A_th, I + h / 2 * A_th)
    entrada = np.linalg.solve(I - h / 2 * A_th, h * b_th)
    y_medio = 0.5 * (y_ref[1:] + y_ref[:-1])
    Z = np.zeros((len(t), len(b_th)))
    for j in range(1, len(t)):
        Z[j] = avance @ Z[j - 1] + entrada * y_medio[j - 1]
    return Z


def simular(planta, controlador, theta, t, y_ref):
    """Simula el lazo cerrado.  Devuelve (Z, y, u): estados, salida y señal de control."""
    A_th, b_th, c, k_th, d_th = lazo_cerrado(planta, controlador, theta)
    Z = integrar(A_th, b_th, t, y_ref)
    return Z, Z @ c, Z @ k_th + d_th * y_ref


def constantes_de_error(planta, controlador, theta):
    """Error estacionario al escalón unitario y constante de velocidad Kv:
        e_escalon = 1 + c.A^{-1} b ,     1/Kv = c.A^{-2} b   (válida si e_escalon = 0)."""
    A_th, b_th, c, _, _ = lazo_cerrado(planta, controlador, theta)
    Ainv_b = np.linalg.solve(A_th, b_th)
    e_escalon = 1.0 + c @ Ainv_b
    Kv = 1.0 / (c @ np.linalg.solve(A_th, Ainv_b))
    return e_escalon, Kv


# ---------- Modelo: junta planta, controlador, malla y especificaciones ----

def armar_modelo(planta, controlador, n_parametros, T, M, y_ref=1.0, specs=None, escala=None):
    """Junta todo lo que define el problema en un diccionario `modelo`.

    y_ref  : número (escalón de esa altura) o función y_ref(t).
    escala : un número positivo por estado; el problema se resuelve en z_i/escala_i para que
             todos los estados tengan el mismo orden de magnitud (por defecto, sin escalar).
    specs  : diccionario con las especificaciones (todas opcionales):
        "sobrepaso"          sobrepaso máximo, como fracción (0.05 = 5 %)
        "t_establecimiento"  tiempo de establecimiento máximo
        "banda"              banda del establecimiento (por defecto 0.02 = 2 %)
        "u_max"              cota de la señal de control, |u(t)| <= u_max
        "Kv_min"             constante de velocidad mínima
        "error_escalon_max"  error estacionario máximo al escalón (fracción)
        "theta_min", "theta_max"   cotas de los parámetros (listas)
        "y_max", "y_min"     envolventes generales: funciones de t (np.inf / -np.inf = sin cota)
        "extra_theta"        lista de (nombre, fun) con fun(theta) <= 0, restricciones propias
    """
    specs = {} if specs is None else dict(specs)
    t = np.linspace(0.0, T, M + 1)
    y_ref_nodos = y_ref(t) * np.ones(M + 1) if callable(y_ref) else float(y_ref) * np.ones(M + 1)
    N = len(lazo_cerrado(planta, controlador, np.ones(n_parametros))[1])
    modelo = {"planta": planta, "controlador": controlador, "p": n_parametros, "N": N,
              "T": T, "M": M, "h": T / M, "t": t, "y_ref": y_ref_nodos,
              "y_medio": 0.5 * (y_ref_nodos[1:] + y_ref_nodos[:-1]), "specs": specs,
              "escala": np.ones(N) if escala is None else np.asarray(escala, dtype=float)}

    # Cada especificación se traduce a un "bloque" de desigualdades g <= 0.
    bloques = []
    todos = np.arange(M + 1)
    if "sobrepaso" in specs:                       # y(t_j) <= (1 + Mp) y_ref
        nodos = todos[1:]
        bloques.append({"nombre": "sobrepaso", "tipo": "salida", "signo": +1.0, "nodos": nodos,
                        "cota": (1 + specs["sobrepaso"]) * y_ref_nodos[nodos]})
    if "t_establecimiento" in specs:               # |y(t_j) - y_ref| <= banda y_ref  para t_j >= ts
        banda = specs.get("banda", 0.02)
        nodos = todos[t >= specs["t_establecimiento"] - 1e-12]
        bloques.append({"nombre": "establecimiento (borde superior)", "tipo": "salida", "signo": +1.0,
                        "nodos": nodos, "cota": (1 + banda) * y_ref_nodos[nodos]})
        bloques.append({"nombre": "establecimiento (borde inferior)", "tipo": "salida", "signo": -1.0,
                        "nodos": nodos, "cota": -(1 - banda) * y_ref_nodos[nodos]})
    if "y_max" in specs:                           # envolvente superior general
        cota = specs["y_max"](t) * np.ones(M + 1)
        nodos = todos[np.isfinite(cota) & (todos > 0)]
        bloques.append({"nombre": "y_max", "tipo": "salida", "signo": +1.0, "nodos": nodos, "cota": cota[nodos]})
    if "y_min" in specs:                           # envolvente inferior general
        cota = specs["y_min"](t) * np.ones(M + 1)
        nodos = todos[np.isfinite(cota) & (todos > 0)]
        bloques.append({"nombre": "y_min", "tipo": "salida", "signo": -1.0, "nodos": nodos, "cota": -cota[nodos]})
    if "u_max" in specs:                           # -u_max <= u(t_j) <= u_max
        bloques.append({"nombre": "control (cota superior)", "tipo": "control", "signo": +1.0,
                        "nodos": todos, "cota": specs["u_max"] * np.ones(M + 1)})
        bloques.append({"nombre": "control (cota inferior)", "tipo": "control", "signo": -1.0,
                        "nodos": todos, "cota": specs["u_max"] * np.ones(M + 1)})
    if "Kv_min" in specs:
        bloques.append({"nombre": "Kv", "tipo": "theta",
                        "fun": lambda th: np.array([specs["Kv_min"] - constantes_de_error(planta, controlador, th)[1]])})
    if "error_escalon_max" in specs:
        def error_escalon(th):
            e = constantes_de_error(planta, controlador, th)[0]
            return np.array([e - specs["error_escalon_max"], -e - specs["error_escalon_max"]])
        bloques.append({"nombre": "error al escalón", "tipo": "theta", "fun": error_escalon})
    if "theta_min" in specs:
        bloques.append({"nombre": "theta_min", "tipo": "theta",
                        "fun": lambda th: np.asarray(specs["theta_min"], dtype=float) - th})
    if "theta_max" in specs:
        bloques.append({"nombre": "theta_max", "tipo": "theta",
                        "fun": lambda th: th - np.asarray(specs["theta_max"], dtype=float)})
    for nombre, fun in specs.get("extra_theta", []):
        bloques.append({"nombre": nombre, "tipo": "theta", "fun": lambda th, fun=fun: np.atleast_1d(fun(th))})

    # posición de cada bloque dentro del vector de especificaciones
    inicio = 0
    theta_prueba = np.ones(n_parametros)
    for b in bloques:
        largo = len(b["nodos"]) if b["tipo"] != "theta" else len(b["fun"](theta_prueba))
        b["rango"] = slice(inicio, inicio + largo)
        inicio += largo
    modelo["bloques"] = bloques
    modelo["m_specs"] = inicio
    return modelo


def lazo(modelo, theta):
    """Lazo cerrado del modelo en los estados escalados  z_i / escala_i."""
    A_th, b_th, c, k_th, d_th = lazo_cerrado(modelo["planta"], modelo["controlador"], theta)
    D = modelo["escala"]
    return A_th * D[None, :] / D[:, None], b_th / D, c * D, k_th * D, d_th


def derivadas_lazo(modelo, theta, paso=1e-6):
    """Derivadas de (A_th, b_th, k_th, d_th) respecto de cada theta_i, por diferencias
    centradas (exactas cuando la dependencia es afín, como en el PID).
    Devuelve una lista con un elemento (dA, db, dk, dd) por parámetro."""
    derivadas = []
    for i in range(modelo["p"]):
        e_i = np.zeros(modelo["p"])
        e_i[i] = paso
        A1, b1, _, k1, d1 = lazo(modelo, theta + e_i)
        A0, b0, _, k0, d0 = lazo(modelo, theta - e_i)
        derivadas.append(((A1 - A0) / (2 * paso), (b1 - b0) / (2 * paso),
                          (k1 - k0) / (2 * paso), (d1 - d0) / (2 * paso)))
    return derivadas


def evaluar_especificaciones(modelo, theta, Z):
    """Vector g_specs(theta, z) <= 0.  Z contiene los nodos 0..M (tamaño (M+1) x N), escalados."""
    _, _, c, k_th, d_th = lazo(modelo, theta)
    y = Z @ c
    u = Z @ k_th + d_th * modelo["y_ref"]
    g = np.zeros(modelo["m_specs"])
    for b in modelo["bloques"]:
        if b["tipo"] == "salida":
            g[b["rango"]] = b["signo"] * y[b["nodos"]] - b["cota"]
        elif b["tipo"] == "control":
            g[b["rango"]] = b["signo"] * u[b["nodos"]] - b["cota"]
        else:
            g[b["rango"]] = b["fun"](theta)
    return g


def especificaciones_t(modelo, theta, Z, w, paso=1e-6):
    """Jacobiana traspuesta de las especificaciones por un vector w.
    Devuelve (grad_theta, GZ): derivadas de  w . g_specs  respecto de theta y de los nodos Z."""
    _, _, c, k_th, _ = lazo(modelo, theta)
    derivadas = derivadas_lazo(modelo, theta)
    grad_theta = np.zeros(modelo["p"])
    GZ = np.zeros_like(Z)
    for b in modelo["bloques"]:
        w_b = w[b["rango"]]
        if b["tipo"] == "salida":              # g_j = signo * c.z_j - cota
            GZ[b["nodos"]] += b["signo"] * np.outer(w_b, c)
        elif b["tipo"] == "control":           # g_j = signo * (k_th.z_j + d_th y_ref_j) - cota
            GZ[b["nodos"]] += b["signo"] * np.outer(w_b, k_th)
            for i, (_, _, dk, dd) in enumerate(derivadas):
                grad_theta[i] += b["signo"] * (w_b @ (Z[b["nodos"]] @ dk + dd * modelo["y_ref"][b["nodos"]]))
        else:                                  # función sólo de theta: diferencias centradas
            for i in range(modelo["p"]):
                e_i = np.zeros(modelo["p"])
                e_i[i] = paso
                grad_theta[i] += w_b @ (b["fun"](theta + e_i) - b["fun"](theta - e_i)) / (2 * paso)
    return grad_theta, GZ


# ---------- Formulación completa: incógnitas (theta, z) ----------------
#
# Discretización: la incógnita es la pendiente v_j de z en cada intervalo.
#   z_j  = h * (v_1 + ... + v_j)          (nodos)
#   zm_j = z_j - h/2 v_j                  (puntos medios)
#   e_j  = v_j - A_th zm_j - b_th ym_j    (residuo de la ecuación diferencial)
# El vector de incógnitas es x = (theta, raiz(h) * v).  El factor raiz(h) hace que el
# producto escalar usual de R^n coincida con el de L^2(0,T); por lo mismo, el residuo
# que ve el optimizador es raiz(h) * e.

def empaquetar(modelo, theta, V):
    return np.concatenate([theta, np.sqrt(modelo["h"]) * V.ravel()])


def desempaquetar(modelo, x):
    theta = x[:modelo["p"]]
    V = x[modelo["p"]:].reshape(modelo["M"], modelo["N"]) / np.sqrt(modelo["h"])
    return theta, V


def trayectoria(modelo, V):
    """De las pendientes V a los nodos Z (incluye z_0 = 0) y a los puntos medios Zm."""
    h = modelo["h"]
    Z = np.vstack([np.zeros(modelo["N"]), h * np.cumsum(V, axis=0)])
    Zm = Z[1:] - h / 2 * V
    return Z, Zm


def trayectoria_t(modelo, GZ, GZm):
    """Operación traspuesta de `trayectoria`: dadas las derivadas respecto de los nodos (GZ,
    tamaño (M+1) x N) y de los puntos medios (GZm), devuelve la derivada respecto de V."""
    h = modelo["h"]
    suma = GZ[1:] + GZm
    return h * np.cumsum(suma[::-1], axis=0)[::-1] - h / 2 * GZm


def problema_completo(modelo):
    """Devuelve (costo, restricciones, restricciones_t, es_igualdad) para `lagrangiano_aumentado`
    en la formulación completa: x = (theta, z), la ecuación diferencial es una igualdad."""
    h, M, N, p = modelo["h"], modelo["M"], modelo["N"], modelo["p"]
    raiz_h = np.sqrt(h)
    y_medio = modelo["y_medio"]

    def costo(x):                              # f = 1/2 ||y_ref - y||^2 en L^2(0,T)
        theta, V = desempaquetar(modelo, x)
        c = lazo(modelo, theta)[2]
        Z, Zm = trayectoria(modelo, V)
        error = y_medio - Zm @ c
        f = 0.5 * h * np.sum(error ** 2)
        GZm = -h * np.outer(error, c)
        GV = trayectoria_t(modelo, np.zeros_like(Z), GZm)
        return f, np.concatenate([np.zeros(p), GV.ravel() / raiz_h])

    def restricciones(x):                      # g = (raiz(h) e ,  especificaciones)
        theta, V = desempaquetar(modelo, x)
        A_th, b_th, _, _, _ = lazo(modelo, theta)
        Z, Zm = trayectoria(modelo, V)
        E = V - Zm @ A_th.T - np.outer(y_medio, b_th)
        return np.concatenate([raiz_h * E.ravel(), evaluar_especificaciones(modelo, theta, Z)])

    def restricciones_t(x, w):                 # g'(x)^T w
        theta, V = desempaquetar(modelo, x)
        A_th = lazo(modelo, theta)[0]
        Z, Zm = trayectoria(modelo, V)
        P = raiz_h * w[:M * N].reshape(M, N)   # peso de cada residuo e_j
        grad_theta, GZ = especificaciones_t(modelo, theta, Z, w[M * N:])
        for i, (dA, db, _, _) in enumerate(derivadas_lazo(modelo, theta)):
            grad_theta[i] -= np.sum(P * (Zm @ dA.T + np.outer(y_medio, db)))
        GV = P + trayectoria_t(modelo, GZ, -P @ A_th)
        return np.concatenate([grad_theta, GV.ravel() / raiz_h])

    es_igualdad = np.concatenate([np.ones(M * N, dtype=bool), np.zeros(modelo["m_specs"], dtype=bool)])
    return costo, restricciones, restricciones_t, es_igualdad


# ---------- Formulación reducida: incógnita theta ----------------------

def simular_con_sensibilidades(modelo, theta):
    """Simula el modelo (estados escalados) y calcula las sensibilidades S_i = dZ/dtheta_i,
    derivando la recursión de `integrar` respecto de theta_i:
        (I - h/2 A) S_j = (I + h/2 A) S_{j-1} + h/2 dA (z_j + z_{j-1}) + h db ybar_j ,  S_0 = 0.
    Devuelve (Z, [S_1, ..., S_p]), cada S_i del mismo tamaño que Z."""
    A_th, b_th, _, _, _ = lazo(modelo, theta)
    h, t, y_medio = modelo["h"], modelo["t"], modelo["y_medio"]
    Z = integrar(A_th, b_th, t, modelo["y_ref"])
    I = np.eye(modelo["N"])
    izquierda = np.linalg.inv(I - h / 2 * A_th)
    avance = izquierda @ (I + h / 2 * A_th)
    sensibilidades = []
    for dA, db, _, _ in derivadas_lazo(modelo, theta):
        fuente = (h / 2 * (Z[1:] + Z[:-1]) @ dA.T + h * np.outer(y_medio, db)) @ izquierda.T
        S = np.zeros_like(Z)
        for j in range(1, len(t)):
            S[j] = avance @ S[j - 1] + fuente[j - 1]
        sensibilidades.append(S)
    return Z, sensibilidades


def problema_reducido(modelo):
    """Devuelve (costo, restricciones, restricciones_t, es_igualdad) en la formulación reducida:
    x = theta y z = z(theta) se obtiene simulando.  Las derivadas respecto de theta salen de
    las sensibilidades S_i = dz/dtheta_i (regla de la cadena)."""
    h = modelo["h"]

    def costo(theta):                          # F(theta) = f(z(theta))
        Z, sensibilidades = simular_con_sensibilidades(modelo, theta)
        c = lazo(modelo, theta)[2]
        error = modelo["y_medio"] - 0.5 * (Z[1:] + Z[:-1]) @ c
        F = 0.5 * h * np.sum(error ** 2)
        grad = np.array([-h * np.sum(error * (0.5 * (S[1:] + S[:-1]) @ c)) for S in sensibilidades])
        return F, grad

    def restricciones(theta):                  # G(theta) = g(theta, z(theta))
        A_th, b_th, _, _, _ = lazo(modelo, theta)
        Z = integrar(A_th, b_th, modelo["t"], modelo["y_ref"])
        return evaluar_especificaciones(modelo, theta, Z)

    def restricciones_t(theta, w):             # G'(theta)^T w
        Z, sensibilidades = simular_con_sensibilidades(modelo, theta)
        grad_theta, GZ = especificaciones_t(modelo, theta, Z, w)
        return grad_theta + np.array([np.sum(GZ * S) for S in sensibilidades])

    es_igualdad = np.zeros(modelo["m_specs"], dtype=bool)
    return costo, restricciones, restricciones_t, es_igualdad


# =====================================================================
# PARTE 3.  USO: sintonizar, medir, verificar y graficar
# =====================================================================

def medir_respuesta(t, y, u, y_final=1.0, banda=0.02, margen=1e-6):
    """Mide sobre una respuesta al escalón: sobrepaso (fracción), tiempo de establecimiento
    (primer instante a partir del cual queda dentro de la banda; np.inf si termina afuera)
    y pico de |u|.  `margen` evita contar como salida de la banda un error de redondeo."""
    sobrepaso = max(0.0, (np.max(y) - y_final) / y_final)
    afuera = np.abs(y - y_final) > banda * abs(y_final) + margen
    if afuera[-1]:
        t_est = np.inf
    elif not afuera.any():
        t_est = t[0]
    else:
        t_est = t[np.where(afuera)[0][-1] + 1]
    return {"sobrepaso": sobrepaso, "t_establecimiento": t_est, "u_pico": np.max(np.abs(u))}


def sintonizar(planta, controlador, theta0, T, M, y_ref=1.0, specs=None,
               formulacion="completa", escalar=True, verbose=True, **opciones):
    """Función principal: busca los parámetros theta del controlador que minimizan
    1/2 ||y_ref - y||^2 en L^2(0,T) cumpliendo las especificaciones.

    planta       (A_p, B_p, C_p)                       -> planta_rlc(...), planta_desde_ft(...)
    controlador  función theta -> (A_c, B_c, C_c, D_c)  -> controlador_pid(...), etc.
    theta0       parámetros iniciales (conviene un controlador estable y conservador)
    T, M         horizonte de tiempo y cantidad de pasos de la malla
    y_ref        altura del escalón, o función y_ref(t)
    specs        diccionario de especificaciones (ver `armar_modelo`)
    formulacion  "completa" (theta, z)  o  "reducida" (theta)
    escalar      si es True, cada estado se divide por su valor pico en la simulación inicial
    opciones     se pasan a `lagrangiano_aumentado` (r0, tol, minimizador, ...)

    Devuelve un diccionario `res` con theta, la respuesta, los multiplicadores y la historia.
    """
    theta0 = np.array(theta0, dtype=float)
    modelo = armar_modelo(planta, controlador, len(theta0), T, M, y_ref, specs)
    h, M, N = modelo["h"], modelo["M"], modelo["N"]

    Z0, _, _ = simular(planta, controlador, theta0, modelo["t"], modelo["y_ref"])
    if escalar:
        pico = np.max(np.abs(Z0), axis=0)
        modelo["escala"] = np.where(pico > 1e-12, pico, 1.0)

    if formulacion == "completa":
        problema = problema_completo(modelo)
        x0 = empaquetar(modelo, theta0, np.diff(Z0 / modelo["escala"], axis=0) / h)   # trayectoria inicial = simulación
        opciones.setdefault("r0", 100.0)
        opciones.setdefault("tol_grad", 1e-4)
    elif formulacion == "reducida":
        problema = problema_reducido(modelo)
        x0 = theta0
        opciones.setdefault("r0", 10.0)
    else:
        raise ValueError("formulacion debe ser 'completa' o 'reducida'")

    if verbose:
        print(f"Formulación {formulacion}: {len(x0)} incógnitas, {len(problema[3])} restricciones")
    x, mu, info = lagrangiano_aumentado(*problema, x0, verbose=verbose, **opciones)

    # --- ordenar la salida (todo en las unidades originales)
    if formulacion == "completa":
        theta, V = desempaquetar(modelo, x)
        Z_opt = trayectoria(modelo, V)[0] * modelo["escala"]              # trayectoria del optimizador
        lam = mu[:M * N].reshape(M, N) / np.sqrt(h) / modelo["escala"]    # multiplicador lambda(t)
        mu_specs = mu[M * N:]
        thetas = [desempaquetar(modelo, fila["x"])[0] for fila in info["historia"]]
    else:
        theta, Z_opt, lam, mu_specs = x, None, None, mu
        thetas = [fila["x"] for fila in info["historia"]]

    Z, y, u = simular(planta, controlador, theta, modelo["t"], modelo["y_ref"])   # verificación
    g = evaluar_especificaciones(modelo, theta, Z / modelo["escala"])
    res = {"formulacion": formulacion, "modelo": modelo, "theta": theta, "theta0": theta0,
           "t": modelo["t"], "Z": Z, "y": y, "u": u, "Z_opt": Z_opt,
           "costo": 0.5 * h * np.sum((modelo["y_medio"] - 0.5 * (y[1:] + y[:-1])) ** 2),
           "lam": lam, "mu": mu_specs, "info": info, "thetas": np.array(thetas),
           "violacion_max": max(0.0, np.max(g)) if len(g) else 0.0,
           "medidas": medir_respuesta(modelo["t"], y, u, modelo["y_ref"][-1], modelo["specs"].get("banda", 0.02)),
           "precios": {b["nombre"]: float(np.sum(mu_specs[b["rango"]])) for b in modelo["bloques"]}}
    if Z_opt is not None:
        res["distancia_a_simulacion"] = np.max(np.abs(Z_opt - Z))
    return res


def evaluar_controlador(planta, controlador, theta, T, M, y_ref=1.0, specs=None):
    """Simula un controlador dado (sin optimizar) y lo mide contra las especificaciones.
    Sirve para evaluar el controlador inicial o un diseño hecho a mano.  Devuelve un
    diccionario con las mismas claves de respuesta que `sintonizar`."""
    theta = np.array(theta, dtype=float)
    modelo = armar_modelo(planta, controlador, len(theta), T, M, y_ref, specs)
    Z, y, u = simular(planta, controlador, theta, modelo["t"], modelo["y_ref"])
    g = evaluar_especificaciones(modelo, theta, Z)
    return {"formulacion": "sin optimizar", "modelo": modelo, "theta": theta, "t": modelo["t"],
            "Z": Z, "y": y, "u": u,
            "costo": 0.5 * modelo["h"] * np.sum((modelo["y_medio"] - 0.5 * (y[1:] + y[:-1])) ** 2),
            "violacion_max": max(0.0, np.max(g)) if len(g) else 0.0,
            "medidas": medir_respuesta(modelo["t"], y, u, modelo["y_ref"][-1], modelo["specs"].get("banda", 0.02))}


def resumen(res, nombres_theta=None):
    """Imprime los resultados principales de `sintonizar` o de `evaluar_controlador`."""
    nombres = nombres_theta or [f"theta_{i+1}" for i in range(len(res["theta"]))]
    m = res["medidas"]
    print(f"--- Resultado ({res['formulacion']}) ---")
    print("  parámetros : " + ",  ".join(f"{n} = {v:.4f}" for n, v in zip(nombres, res["theta"])))
    print(f"  costo      : {res['costo']:.5f}")
    print(f"  respuesta  : sobrepaso = {100*m['sobrepaso']:.2f} %,  t_establecimiento = {m['t_establecimiento']:.3f},"
          f"  pico de |u| = {m['u_pico']:.3f}")
    print(f"  violación máxima de las especificaciones: {res['violacion_max']:.1e}")
    if "info" in res:                          # sólo si viene de `sintonizar`
        info = res["info"]
        print("  precios (suma de multiplicadores por especificación):")
        for nombre, precio in res["precios"].items():
            print(f"      {nombre:36s} {precio:.4f}" + ("   <- activa" if precio > 1e-6 else ""))
        print(f"  iteraciones externas = {len(info['historia'])},  internas = {info['iter_internas_totales']},"
              f"  evaluaciones = {info['evaluaciones']},  tiempo = {info['tiempo']:.1f} s,"
              f"  convergió = {info['convergio']}")


def verificar_tolerancias(construir_planta, valores, tolerancias, controlador, theta, tol_theta,
                          T, M, specs, y_ref=1.0, n_casos=500, semilla=0):
    """Verificación posterior: perturba al azar los componentes de la planta y los parámetros
    del controlador dentro de sus tolerancias, vuelve a simular y mide cada caso.

    construir_planta   función que recibe los valores de los componentes y devuelve la planta
    valores, tolerancias   valores nominales y tolerancias relativas (0.05 = 5 %)
    tol_theta          tolerancia relativa de los parámetros del controlador
    Devuelve un diccionario con las medidas de cada caso y la fracción que cumple todo."""
    azar = np.random.default_rng(semilla)
    t = np.linspace(0.0, T, M + 1)
    ref = y_ref * np.ones(M + 1)
    banda = specs.get("banda", 0.02)
    casos = []
    for _ in range(n_casos):
        v = [valor * (1 + tol * azar.uniform(-1, 1)) for valor, tol in zip(valores, tolerancias)]
        th = np.asarray(theta) * (1 + tol_theta * azar.uniform(-1, 1, len(theta)))
        _, y, u = simular(construir_planta(*v), controlador, th, t, ref)
        casos.append(medir_respuesta(t, y, u, y_ref, banda))
    sobrepaso = np.array([c["sobrepaso"] for c in casos])
    t_est = np.array([c["t_establecimiento"] for c in casos])
    u_pico = np.array([c["u_pico"] for c in casos])
    cumple = np.ones(n_casos, dtype=bool)
    if "sobrepaso" in specs:
        cumple &= sobrepaso <= specs["sobrepaso"] + 1e-6
    if "t_establecimiento" in specs:
        cumple &= t_est <= specs["t_establecimiento"] + 1e-9
    if "u_max" in specs:
        cumple &= u_pico <= specs["u_max"] + 1e-6
    return {"sobrepaso": sobrepaso, "t_establecimiento": t_est, "u_pico": u_pico,
            "cumple": cumple, "fraccion_cumple": cumple.mean()}


# ---------- Gráficos ---------------------------------------------------

AZUL, NARANJA, VERDE_AGUA, AMARILLO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRIS, GRIS_CLARO, TINTA = "#52514e", "#d9d8d4", "#0b0b0b"
RAMPA_AZUL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _estilo():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
        "axes.edgecolor": GRIS, "axes.labelcolor": TINTA, "text.color": TINTA,
        "xtick.color": GRIS, "ytick.color": GRIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#ecebe8", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "legend.frameon": False})


def graficar_respuesta(resultados, titulo="Respuesta al escalón", t_max=None, unidad_t=""):
    """Salida y(t) y control u(t), con las zonas prohibidas por las especificaciones sombreadas.
    `resultados` es un diccionario {etiqueta: res}; las especificaciones se toman del primero."""
    _estilo()
    colores = [GRIS, AZUL, NARANJA, VERDE_AGUA]
    primero = next(iter(resultados.values()))
    modelo = primero["modelo"]
    specs, t, ref = modelo["specs"], modelo["t"], modelo["y_ref"][-1]
    t_max = t[-1] if t_max is None else t_max
    fig, (ax_y, ax_u) = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 2]})
    y_techo = max(max(np.max(r["y"]) for r in resultados.values()), ref * (1 + specs.get("sobrepaso", 0))) * 1.12
    ax_y.axhline(ref, color=GRIS, lw=1, ls=":")
    if "sobrepaso" in specs:
        limite = (1 + specs["sobrepaso"]) * ref
        ax_y.fill_between([0, t_max], limite, y_techo, color=GRIS_CLARO, alpha=0.6, lw=0)
        ax_y.text(0.99 * t_max, limite, f"sobrepaso máx. {100*specs['sobrepaso']:.0f} %", ha="right", va="bottom",
                  fontsize=8.5, color=GRIS)
    if "t_establecimiento" in specs:
        ts, banda = specs["t_establecimiento"], specs.get("banda", 0.02)
        ax_y.fill_between([ts, t_max], (1 + banda) * ref, y_techo, color=GRIS_CLARO, alpha=0.6, lw=0)
        ax_y.fill_between([ts, t_max], 0, (1 - banda) * ref, color=GRIS_CLARO, alpha=0.6, lw=0)
        ax_y.text(ts, 0.04 * ref, f" banda ±{100*banda:.0f} % desde t = {ts:g}", ha="left", va="bottom",
                  fontsize=8.5, color=GRIS)
    for (etiqueta, r), color in zip(resultados.items(), colores):
        ax_y.plot(r["t"], r["y"], color=color, label=etiqueta)
        ax_u.plot(r["t"], r["u"], color=color, label=etiqueta)
    ax_y.set_ylim(0, y_techo)
    ax_y.set_ylabel("salida  y(t)")
    ax_y.set_title(titulo, loc="left")
    ax_y.legend(loc="lower right")
    if "u_max" in specs:
        u_techo = 1.25 * specs["u_max"]
        ax_u.fill_between([0, t_max], specs["u_max"], u_techo, color=GRIS_CLARO, alpha=0.6, lw=0)
        ax_u.fill_between([0, t_max], -u_techo, -specs["u_max"], color=GRIS_CLARO, alpha=0.6, lw=0)
        ax_u.set_ylim(-u_techo, u_techo)
        ax_u.text(0.99 * t_max, specs["u_max"], "|u| máx.", ha="right", va="bottom", fontsize=8.5, color=GRIS)
    ax_u.set_ylabel("control  u(t)")
    ax_u.set_xlabel("tiempo" + (f"  ({unidad_t})" if unidad_t else ""))
    ax_u.set_xlim(0, t_max)
    fig.tight_layout()
    return fig


def graficar_convergencia(res, nombres_theta=None, titulo="Convergencia del Lagrangiano aumentado"):
    """Una marca por iteración externa: infactibilidad eta_k, penalización r_k, parámetros
    theta_k e iteraciones internas."""
    _estilo()
    historia = res["info"]["historia"]
    k = [fila["k"] for fila in historia]
    nombres = nombres_theta or [f"theta_{i+1}" for i in range(len(res["theta"]))]
    fig, ejes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    ejes[0, 0].semilogy(k, [max(fila["eta"], 1e-16) for fila in historia], "o-", color=AZUL, ms=4)
    ejes[0, 0].set_title("Infactibilidad  $\\eta_k$", loc="left")
    ejes[0, 1].semilogy(k, [fila["r"] for fila in historia], "o-", color=AZUL, ms=4)
    ejes[0, 1].set_title("Penalización  $r_k$", loc="left")
    for i, (nombre, color) in enumerate(zip(nombres, [AZUL, NARANJA, VERDE_AGUA, AMARILLO])):
        ejes[1, 0].plot(k, res["thetas"][:, i], "o-", color=color, ms=4, label=nombre)
    ejes[1, 0].set_title("Parámetros  $\\theta^k$", loc="left")
    ejes[1, 0].legend(ncol=len(nombres), loc="best")
    ejes[1, 1].bar(k, [fila["iter_internas"] for fila in historia], color=AZUL, width=0.6)
    ejes[1, 1].set_title("Iteraciones internas", loc="left")
    for eje in ejes[1]:
        eje.set_xlabel("iteración externa  k")
    fig.suptitle(titulo, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def graficar_evolucion(res, titulo="Respuesta con el controlador de cada iteración externa", unidad_t=""):
    """Respuesta simulada con el theta de cada iteración externa (claro = primeras, oscuro = últimas)."""
    _estilo()
    modelo = res["modelo"]
    thetas = np.vstack([res["theta0"], res["thetas"]])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axhline(modelo["y_ref"][-1], color=GRIS, lw=1, ls=":")
    for i, th in enumerate(thetas):
        _, y, _ = simular(modelo["planta"], modelo["controlador"], th, modelo["t"], modelo["y_ref"])
        color = RAMPA_AZUL[min(len(RAMPA_AZUL) - 1, int(i * len(RAMPA_AZUL) / len(thetas)))]
        ax.plot(modelo["t"], y, color=color, lw=1.4)
    ax.plot([], [], color=RAMPA_AZUL[1], label="inicial")
    ax.plot([], [], color=RAMPA_AZUL[-1], label="final")
    ax.legend(loc="lower right")
    ax.set_xlabel("tiempo" + (f"  ({unidad_t})" if unidad_t else ""))
    ax.set_ylabel("salida  y(t)")
    ax.set_title(titulo, loc="left")
    fig.tight_layout()
    return fig


def graficar_multiplicadores(res, nombres_estado=None, titulo="Multiplicadores", unidad_t=""):
    """Arriba: lambda(t), el multiplicador de la ecuación diferencial (sólo formulación completa).
    Abajo: mu_j de cada especificación activa, ubicado en su instante t_j."""
    _estilo()
    modelo = res["modelo"]
    t = modelo["t"]
    colores = [AZUL, NARANJA, VERDE_AGUA, AMARILLO]
    hay_lam = res["lam"] is not None
    fig, ejes = plt.subplots(2 if hay_lam else 1, 1, figsize=(7.5, 6 if hay_lam else 3.2), sharex=True)
    ejes = np.atleast_1d(ejes)
    if hay_lam:
        t_medio = 0.5 * (t[1:] + t[:-1])
        nombres = nombres_estado or [f"$\\lambda_{i+1}$" for i in range(modelo["N"])]
        for i in range(modelo["N"]):
            ejes[0].plot(t_medio, res["lam"][:, i], color=colores[i % 4], label=nombres[i])
        ejes[0].set_title("$\\lambda(t)$: precio de violar la ecuación del lazo en cada instante", loc="left")
        ejes[0].legend(ncol=modelo["N"], loc="best")
    ax = ejes[-1]
    activos = [b for b in modelo["bloques"] if b["tipo"] != "theta" and np.sum(res["mu"][b["rango"]]) > 1e-8]
    for b, color in zip(activos, colores):
        mu_b = res["mu"][b["rango"]]
        marcados = mu_b > 1e-8
        t_b = t[b["nodos"]][marcados]
        ax.vlines(t_b, 0, mu_b[marcados], color=color, lw=2)
        ax.plot(t_b, mu_b[marcados], "o", color=color, ms=5)
        # etiqueta directa junto al multiplicador más grande del bloque
        j = np.argmax(mu_b[marcados])
        a_la_derecha = t_b[j] < 0.6 * t[-1]
        ax.annotate(f"{b['nombre']}  (precio {np.sum(mu_b):.3f})", (t_b[j], mu_b[marcados][j]),
                    xytext=(8 if a_la_derecha else -8, 0), textcoords="offset points",
                    ha="left" if a_la_derecha else "right", va="center", fontsize=9, color=TINTA)
    ax.set_title("$\\mu_j$: multiplicadores de las especificaciones activas", loc="left")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("tiempo" + (f"  ({unidad_t})" if unidad_t else ""))
    ax.set_xlim(-0.02 * t[-1], t[-1])
    fig.suptitle(titulo, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def graficar_tolerancias(verif, specs, titulo="Verificación con tolerancias de componentes"):
    """Histogramas del sobrepaso, tiempo de establecimiento y pico de control en los casos perturbados."""
    _estilo()
    datos = [("sobrepaso (%)", 100 * verif["sobrepaso"], 100 * specs["sobrepaso"] if "sobrepaso" in specs else None),
             ("tiempo de establecimiento", verif["t_establecimiento"], specs.get("t_establecimiento")),
             ("pico de |u|", verif["u_pico"], specs.get("u_max"))]
    fig, ejes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (nombre, valores, limite) in zip(ejes, datos):
        finitos = valores[np.isfinite(valores)]
        ax.hist(finitos, bins=25, color=AZUL, edgecolor="white", linewidth=0.6)
        if limite is not None:
            ax.axvline(limite, color=TINTA, lw=1.2, ls="--")
            ax.text(limite, ax.get_ylim()[1] * 0.97, " límite", ha="left", va="top", fontsize=8.5, color=GRIS)
        ax.set_xlabel(nombre)
    ejes[0].set_ylabel("cantidad de casos")
    fig.suptitle(f"{titulo}:  {100*verif['fraccion_cumple']:.0f} % de los casos cumple todo",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig
