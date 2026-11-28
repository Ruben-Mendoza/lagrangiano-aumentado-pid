# Lagrangiano aumentado en espacios de Hilbert para el diseño de controladores PID

**Proyecto de Optimización · Noviembre 2026**<br>
Facultad de Matemática, Astronomía, Física y Computación (FaMAF) · Universidad Nacional de Córdoba<br>
Autor: Rubén Alfredo Mendoza

📄 [Informe completo (PDF)](informe/Informe_Mendoza_Ruben.pdf) · 📊 [Presentación (PDF)](informe/Presentacion_Mendoza_Ruben.pdf)

---

## Resumen

El diseño clásico de un controlador traduce las especificaciones (sobrepaso, tiempo de establecimiento) a una ubicación deseada de los polos, suponiendo que el lazo cerrado se comporta como un sistema de segundo orden, y después ajusta las ganancias a prueba y error. En este trabajo, en cambio, el diseño de un **controlador PID** se plantea como un **problema de optimización con restricciones** en el que las especificaciones se piden directamente sobre la respuesta.

Las incógnitas son las ganancias $\theta = (K_p, K_i, K_d)$ **y la trayectoria completa del sistema** $z(t)$. La ecuación diferencial del lazo cerrado pasa a ser una restricción de igualdad en $L^2(0,T)$, y las especificaciones son un número finito de desigualdades. El problema queda planteado en un espacio de Hilbert y se resuelve con el **método del Lagrangiano aumentado de primer orden** (Ito y Kunisch, cap. 3), implementado desde cero en Python.

## Formulación

```math
\begin{aligned}
\min_{(\theta,\, z)} \quad & f(z) = \frac{1}{2}\int_0^T \big(y_{\mathrm{ref}} - c^\top z(t)\big)^2\, dt \\
\text{s.a.} \quad & e(\theta, z) = \dot z - A_\theta z - b_\theta\, y_{\mathrm{ref}} = 0 \quad \text{en } L^2(0,T;\mathbb{R}^N) \\
& g(\theta, z) \le 0 \quad \text{en } \mathbb{R}^m
\end{aligned}
```

- $f$ mide el error de seguimiento de la referencia (un escalón).
- $e = 0$ es la ecuación del lazo cerrado (planta + PID con derivada filtrada). Su multiplicador $\lambda(t)$ es una **función del tiempo**.
- $g \le 0$ son las especificaciones (sobrepaso, banda de establecimiento del 2 % y cota del control $|u(t)| \le u_{\max}$), pedidas en los nodos $t_j$ de una malla, cada una con su multiplicador $\mu_j \ge 0$.

En cada iteración externa se minimiza el Lagrangiano aumentado

```math
L_r(x;\lambda,\mu) = f(x) + \langle \lambda, e(x) \rangle + \frac{r}{2}\,\|e(x)\|^2 + \frac{1}{2r}\sum_{i=1}^{m}\Big(\max\{0,\ \mu_i + r\,g_i(x)\}^2 - \mu_i^2\Big)
```

con BFGS, y después se actualizan los multiplicadores:

```math
\lambda \leftarrow \lambda + r\, e(x), \qquad \mu \leftarrow \max\{0,\ \mu + r\, g(x)\}.
```

Si la infactibilidad no baja al menos a la mitad, se multiplica la penalización por 4. A diferencia del método de penalización, no hace falta llevar $r \to \infty$.

## Implementación

- **Discretización:** malla uniforme de 240 pasos; las incógnitas son $\theta$ y las pendientes de $z$ en cada intervalo (963 incógnitas, 960 igualdades y 1004 desigualdades).
- **Algoritmos propios:** BFGS con búsqueda de Armijo para los subproblemas y el Lagrangiano aumentado inexacto para el método externo.
- **Dos decisiones que importaron:**
  - **Escalar los estados:** sin escalar, la formulación completa no convergía (mal condicionamiento).
  - **Heredar la matriz de BFGS** entre iteraciones externas: reduce unas 5 veces el trabajo.
- **Pruebas en casos con solución conocida** (`pruebas.py`): función de Rosenbrock, ejemplo de la materia con igualdad, un problema con desigualdad y la simulación de una planta de primer orden contra su solución analítica.

## Resultados

**Planta:** circuito RLC serie ($R = 39\ \Omega$, $L = 100$ mH, $C = 10\ \mu$F). **Especificaciones:** sobrepaso ≤ 5 %, tiempo de establecimiento ≤ 5 ms (banda del 2 %), $|u| \le 8$ V.

| | $K_p$ | $K_i$ (ms⁻¹) | $K_d$ (ms) | Costo | Sobrepaso | $t_s$ (ms) | máx $\lvert u \rvert$ (V) |
|---|---|---|---|---|---|---|---|
| PID inicial | 0,2000 | 0,7000 | 0,7000 | 0,380 | 0,09 % ✓ | 5,15 ✗ | 7,20 ✓ |
| **PID optimizado** | 0,2510 | 0,8563 | 0,7749 | **0,325** | 0,84 % ✓ | **3,60 ✓** | 8,00 ✓ |

- El controlador optimizado **cumple todas las especificaciones** y baja el costo un **14 %**, en 12 iteraciones externas (la infactibilidad baja de $10^{-2}$ a $10^{-6}$).
- **Los multiplicadores son precios:** sólo hay dos restricciones activas, la banda de establecimiento en $t = 5{,}8$ ms ($\mu = 0{,}730$) y la cota de control en $t = 0$ ($\mu = 0{,}038$). El sobrepaso tiene precio cero.
- **El multiplicador $\lambda(t)$ de la ecuación diferencial** cumple la ecuación adjunta y **salta justo en el instante donde la especificación está activa**: el salto medido (0,727) coincide con el multiplicador de esa especificación (0,730), como predice la teoría.
- **Rendimiento** (mismo problema):

  | Minimizador | Hereda la matriz | Iteraciones internas | Tiempo |
  |---|---|---|---|
  | BFGS propio | sí | 2 986 | 30 s |
  | BFGS propio | no | 15 415 | 155 s |
  | L-BFGS-B (SciPy) | – | 25 796 | 38 s |

- **Diagnóstico:** si las especificaciones son imposibles o el punto de partida es malo, los multiplicadores crecen sin cota.
- **Robustez:** con tolerancias de ±5 % en $R$, $L$, $C$ y las ganancias (500 casos), sólo el 10 % cumple todo. Fallan justamente las dos especificaciones con multiplicador no nulo, porque el óptimo queda apoyado sobre ellas.

## Contenido del repositorio

```
├── alm_control.py             # Módulo principal: BFGS con Armijo, Lagrangiano aumentado,
│                              # modelo del lazo cerrado, especificaciones y gráficos
├── pruebas.py                 # Pruebas en casos con solución conocida
├── ejemplo_rlc.py             # Ejemplo del circuito RLC: resultados, figuras y tolerancias
├── comparar_rendimiento.py    # Comparación de minimizadores (tabla de rendimiento)
├── ejemplo_general.py         # Otra planta y otro controlador: G(s) = 10/s² con │                              # un compensador de adelanto
├── requirements.txt
├── informe/
│   ├── Informe_Mendoza_Ruben.pdf
│   └── Presentacion_Mendoza_Ruben.pdf
└── README.md
```

## Cómo reproducir

Requiere Python 3.

```bash
pip install -r requirements.txt
python pruebas.py          # verifica los algoritmos en casos con solución conocida
python ejemplo_rlc.py      # resuelve el ejemplo del RLC; las figuras se guardan en figuras/
```

## Referencias

1. K. Ito y K. Kunisch. *Lagrange Multiplier Approach to Variational Problems and Applications*. SIAM, Philadelphia, 2008.
2. R. C. Dorf y R. H. Bishop. *Modern Control Systems*, 14.ª edición. Pearson Education, 2022.
3. D. P. Bertsekas. *Nonlinear Programming*, 2.ª edición. Athena Scientific, 1999.
4. Optimización. Notas de clase, FaMAF, Universidad Nacional de Córdoba, 2026.
