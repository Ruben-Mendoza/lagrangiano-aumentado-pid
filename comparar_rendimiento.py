"""
comparar_rendimiento.py
=======================
Compara, sobre el ejemplo RLC:
  - formulación completa contra reducida,
  - BFGS propio contra L-BFGS-B de scipy,
  - BFGS heredando o no la matriz W entre iteraciones externas.
Correr con:   python comparar_rendimiento.py
"""

import json
import numpy as np
import alm_control as ac

R, L, C = 0.039, 0.1, 10.0
planta = ac.planta_rlc(R, L, C)
controlador = ac.controlador_pid(tau_f=0.1)
theta0 = [0.2, 0.7, 0.7]
specs = {"sobrepaso": 0.05, "t_establecimiento": 5.0, "banda": 0.02, "u_max": 8.0}
T, M = 12.0, 240

casos = [("reducida", "bfgs", True), ("reducida", "bfgs", False), ("reducida", "scipy", True),
         ("completa", "bfgs", True), ("completa", "bfgs", False), ("completa", "scipy", True)]

filas = []
print(f"{'formulación':11s} {'minimizador':11s} {'hereda W':8s} {'ext':>4s} {'int':>6s} {'eval':>6s} "
      f"{'tiempo':>8s} {'conv':>5s}   theta")
for formulacion, minimizador, heredar in casos:
    res = ac.sintonizar(planta, controlador, theta0, T, M, specs=specs, formulacion=formulacion,
                        minimizador=minimizador, heredar_W=heredar, verbose=False)
    info = res["info"]
    fila = {"formulacion": formulacion, "minimizador": minimizador, "heredar_W": heredar,
            "externas": len(info["historia"]), "internas": int(info["iter_internas_totales"]),
            "evaluaciones": int(info["evaluaciones"]), "tiempo": float(info["tiempo"]),
            "convergio": bool(info["convergio"]), "theta": [float(v) for v in res["theta"]],
            "costo": float(res["costo"]), "violacion": float(res["violacion_max"]),
            "eta_final": float(info["historia"][-1]["eta"]), "grad_final": float(info["historia"][-1]["norma_grad"]),
            "precios": res["precios"]}
    filas.append(fila)
    hereda = ("sí" if heredar else "no") if minimizador == "bfgs" else "-"
    print(f"{formulacion:11s} {minimizador:11s} {hereda:8s} {fila['externas']:4d} {fila['internas']:6d} "
          f"{fila['evaluaciones']:6d} {fila['tiempo']:7.1f}s {str(fila['convergio']):>5s}   "
          + np.array2string(res["theta"], precision=4), flush=True)

with open("rendimiento.json", "w") as archivo:
    json.dump(filas, archivo, indent=1)
print("Resultados guardados en rendimiento.json")
