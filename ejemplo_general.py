"""
ejemplo_general.py
==================
Caso general: otra planta, otro controlador y otras especificaciones.
Es el Ejemplo 1 de la diapositiva de Sistemas de Control: G(s) = 10/s^2 con un
compensador de adelanto K (s+z)/(s+p).  Se pide sobrepaso <= 35 % y Ts <= 4 s.
El diseño por lugar de raíces (K = 0.81, z = 1, p = 3.6) da 46 % de sobrepaso.
Correr con:   python ejemplo_general.py
"""

import os
import alm_control as ac

os.makedirs("figuras", exist_ok=True)

# 1) Planta por función de transferencia:  G(s) = 10 / s^2
planta = ac.planta_desde_ft([10.0], [1.0, 0.0, 0.0])

# 2) Controlador: compensador de adelanto, theta = (K, z, p)
controlador = ac.controlador_adelanto_atraso()
nombres = ["K", "z", "p"]
theta0 = [0.81, 1.0, 3.6]            # punto de partida: el diseño de la diapositiva

# 3) Especificaciones (tiempo en segundos)
specs = {"sobrepaso": 0.35, "t_establecimiento": 4.0, "banda": 0.02,
         "u_max": 2.0,               # sin una cota del control el problema no tiene solución (K -> infinito)
         "theta_min": [0.0, 0.5, 0.0]}   # z >= 0.5: el cero no debe cancelar un integrador de la planta
T, M = 10.0, 200

# 4) Diseño a mano contra las especificaciones
a_mano = ac.evaluar_controlador(planta, controlador, theta0, T, M, specs=specs)
ac.resumen(a_mano, nombres)

# 5) Optimización (las dos formulaciones)
reducida = ac.sintonizar(planta, controlador, theta0, T, M, specs=specs, formulacion="reducida")
ac.resumen(reducida, nombres)
completa = ac.sintonizar(planta, controlador, theta0, T, M, specs=specs, formulacion="completa")
ac.resumen(completa, nombres)

# 6) Gráficos
ac.graficar_respuesta({"diseño por lugar de raíces": a_mano, "optimizado": completa},
                      "G(s) = 10/s² con compensador de adelanto", unidad_t="s").savefig("figuras/general_1_respuesta.png")
ac.graficar_convergencia(completa, nombres).savefig("figuras/general_2_convergencia.png")
ac.graficar_multiplicadores(completa, unidad_t="s").savefig("figuras/general_3_multiplicadores.png")
print("\nFiguras guardadas en la carpeta figuras/")
