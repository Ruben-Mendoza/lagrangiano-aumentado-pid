"""
ejemplo_rlc.py
==============
Sintonía de un PID para un circuito RLC serie con especificaciones.
Correr con:   python ejemplo_rlc.py     (guarda las figuras en la carpeta figuras/)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import alm_control as ac

os.makedirs("figuras", exist_ok=True)


def guardar(figura, nombre):
    """Guarda la figura en PNG (para verla) y en PDF (para el informe)."""
    figura.savefig(f"figuras/{nombre}.png")
    figura.savefig(f"figuras/{nombre}.pdf")


# ---------------------------------------------------------------------
# 1) Datos del problema
# ---------------------------------------------------------------------
# Planta: R = 39 ohm, L = 100 mH, C = 10 uF.
# En unidades (kOhm, H, uF) las tensiones quedan en V, las corrientes en mA y el tiempo en ms.
R, L, C = 0.039, 0.1, 10.0
planta = ac.planta_rlc(R, L, C)

# Controlador: PID con derivada filtrada, theta = (Kp, Ki, Kd)
controlador = ac.controlador_pid(tau_f=0.1)
nombres = ["Kp", "Ki", "Kd"]
theta0 = [0.2, 0.7, 0.7]            # controlador inicial: estable y conservador

# Especificaciones para un escalón de 1 V
specs = {"sobrepaso": 0.05,          # sobrepaso máximo 5 %
         "t_establecimiento": 5.0,   # dentro de la banda a partir de t = 5 ms
         "banda": 0.02,              # banda del 2 %
         "u_max": 8.0}               # |u(t)| <= 8 V

T, M = 12.0, 240                     # horizonte (ms) y cantidad de pasos de la malla

# ---------------------------------------------------------------------
# 2) Punto de partida: planta sola y controlador inicial
# ---------------------------------------------------------------------
t = np.linspace(0, T, M + 1)
A_p, B_p, C_p = planta
y_planta = ac.integrar(A_p, B_p, t, np.ones(M + 1)) @ C_p      # respuesta de la planta sin controlador
inicial = ac.evaluar_controlador(planta, controlador, theta0, T, M, specs=specs)
ac.resumen(inicial, nombres)

ac._estilo()
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.axhline(1.0, color=ac.GRIS, lw=1, ls=":")
ax.plot(t, y_planta, color=ac.GRIS, label="planta sola (sin controlador)")
ax.plot(t, inicial["y"], color=ac.AZUL, label="lazo cerrado con el PID inicial")
ax.set_xlabel("tiempo  (ms)")
ax.set_ylabel("salida  $v_C$  (V)")
ax.set_title("Punto de partida", loc="left")
ax.legend(loc="lower right")
fig.tight_layout()
guardar(fig, "rlc_1_punto_de_partida")

# ---------------------------------------------------------------------
# 3) Formulación reducida (incógnita: theta)
# ---------------------------------------------------------------------
reducida = ac.sintonizar(planta, controlador, theta0, T, M, specs=specs, formulacion="reducida")
ac.resumen(reducida, nombres)
guardar(ac.graficar_convergencia(reducida, nombres, "Convergencia, formulación reducida"), "rlc_2_convergencia_reducida")

# ---------------------------------------------------------------------
# 4) Formulación completa (incógnitas: theta y la trayectoria z)
# ---------------------------------------------------------------------
completa = ac.sintonizar(planta, controlador, theta0, T, M, specs=specs, formulacion="completa")
ac.resumen(completa, nombres)
print(f"  distancia entre la trayectoria optimizada y la simulada: {completa['distancia_a_simulacion']:.1e}")
guardar(ac.graficar_convergencia(completa, nombres, "Convergencia, formulación completa"), "rlc_3_convergencia_completa")
guardar(ac.graficar_evolucion(completa, unidad_t="ms"), "rlc_4_evolucion")
guardar(ac.graficar_multiplicadores(completa, ["$\\lambda_{v_C}$", "$\\lambda_i$", "$\\lambda_q$", "$\\lambda_w$"],
                            unidad_t="ms"), "rlc_5_multiplicadores")

# ---------------------------------------------------------------------
# 5) Resultado: antes y después
# ---------------------------------------------------------------------
guardar(ac.graficar_respuesta({"PID inicial": inicial, "PID optimizado": completa},
                      "Circuito RLC con PID: respuesta al escalón", unidad_t="ms"), "rlc_6_respuesta")

print("\nComparación de las dos formulaciones")
print(f"  {'':10s} {'Kp':>8s} {'Ki':>8s} {'Kd':>8s} {'costo':>9s} {'iter.int':>9s} {'tiempo':>8s}")
for res in (reducida, completa):
    print(f"  {res['formulacion']:10s} " + " ".join(f"{v:8.4f}" for v in res["theta"])
          + f" {res['costo']:9.5f} {res['info']['iter_internas_totales']:9d} {res['info']['tiempo']:7.1f}s")

# ---------------------------------------------------------------------
# 6) Verificación con tolerancias de componentes (5 % en R, L, C y en las ganancias)
# ---------------------------------------------------------------------
verif = ac.verificar_tolerancias(ac.planta_rlc, [R, L, C], [0.05, 0.05, 0.05], controlador,
                                 completa["theta"], 0.05, T, M, specs, n_casos=500)
print(f"\nCon tolerancias del 5 %: {100*verif['fraccion_cumple']:.0f} % de los casos cumple todas las especificaciones")
guardar(ac.graficar_tolerancias(verif, specs), "rlc_7_tolerancias")

print("\nFiguras guardadas en la carpeta figuras/")
