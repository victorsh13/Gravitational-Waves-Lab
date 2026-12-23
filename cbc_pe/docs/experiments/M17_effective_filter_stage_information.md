# M17 — Filtro efectivo e información por etapa de 5a en las señales largas (pre-registro)

**Estado: PRE-REGISTRO, versión para commit (16-12-2026).** Aceptado por el usuario el 16-12; G-CFG superada el mismo día (§6). No se ha generado ni calculado nada. Se commitea antes de cualquier cálculo. Los puntos ambiguos que aparezcan al implementar se fijan como enmiendas numeradas (§14) antes de ver resultados. Ruta prevista: `docs/experiments/M17_effective_filter_stage_information.md`.

Depende de M16 (`docs/experiments/M16_long_signal_information.md`) y de M16b (`docs/experiments/M16b_long_signal_pe_reference.md`), de los que reutiliza filas, señales, convenciones y resultados.

---

## 0. Resumen

**De dónde partimos (M16b, verificado).** En las señales largas (D9–D10), 5a extrae una mediana de e_PE = 0,284 de la información de la PE en 𝓜 y 0,481 en χ_eff. El procesado de X no pierde información (E0b ≈ 1), y la red no memoriza (E3). Ninguna de las fuentes probadas con intervenciones (banda alta, inspiral temprano, coherencia entre tramos) quedó certificada como «no aprovechada». Las intervenciones no pudieron separar «la red integra mal» (H1) de «la red es frágil fuera de distribución» (H2).

**Qué pregunta M17, sin entrenar nada.** Dos preguntas complementarias, para 𝓜 y para χ_eff:

- **B1, qué hace mal la red.** Con una identidad exacta para ruido gaussiano (lema de Stein), la eficiencia de la red se descompone en dos factores:
  - la calidad de su **filtro efectivo** (el gradiente medio de la salida respecto a la entrada);
  - el **ruido no lineal** que añade.

  Además, el filtro efectivo se compara tramo a tramo con el óptimo. Así se ve si el inspiral temprano se ignora, se escucha sin coherencia o se aprovecha. Todo sobre señales sin intervenir, dentro de la distribución de entrenamiento.
- **B2, dónde lo hace mal.** Cotas inferiores de la información que queda en 8 etapas de la red (de block3 a la capa de embedding), medidas con lectores lineales validados en datos independientes, en la misma moneda que la red. Certifica en una dirección: «hasta la etapa k\* queda más información de la que usa la salida». La pérdida ocurre después de k\*.

**Para qué sirve.** Combina tres respuestas: tipo de pérdida (filtro / ruido no lineal), dónde en la señal y dónde en la red. Con ellas se justifica **una** variante de arquitectura para un pre-registro de etapa 2 propio. M17 no lanza ningún entrenamiento.

**Coste.** ~1,6 h de CPU local (ruido) y ~1 h de una GPU de la VM. Unos 2,7 GB en la VM, que se borran al terminar.

---

## 1. Antecedentes

### 1.1. Resultado de M16b (verificado; 15-12-2026)

| | 𝓜 | χ_eff |
|---|---|---|
| e_PE (5a, completa, 2σ), mediana [q25; q75] | 0,284 [0,097; 0,544] | 0,481 [0,219; 0,775] |
| E0b (I_marg(F_X)/I_marg(F_PE)) | 1,002 | 1,000 |
| G-LIN (g(4σ)/g(2σ)) | 0,980 | 0,980 |
| E3 (G = MSE_train/MSE_val, largo) | 1,11 [0,92; 1,35]: no memoriza | 0,99 [0,93; 1,05]: no memoriza |
| φ_datos TEMP0,25 (todas / V) | 0,159 / 0,375 | 0,011 / 0,011 |
| φ_datos COH0,25 (fases marginalizadas) | 0,018 | 0,002 |

Descriptivo: e cae unos dos órdenes de magnitud con τ30, y en D10 es menos de la mitad que en D9.

### 1.2. Arquitectura de 5a para los ganchos (CC, lectura de `src/models/network.py`, 16-12)

| etapa | atributo | salida para (B, 3, 16384) | D por muestra |
|---|---|---|---|
| — | `block1`, `block2` | (B,16,8193), (B,32,4097) | — (no se miden) |
| **E1** | `block3` | (B,64,2049) | 131 136 |
| **E2** | `residual_blocks[2]` | (B,64,2049) | 131 136 |
| **E3** | `projection` (Conv1×1, GroupNorm, LeakyReLU) | (B,128,2049) | 262 272 |
| **E4** | `pool` (AvgPool1d(8); se descarta la última columna) | (B,128,256) | 32 768 |
| **E5** | `aggregator.layers[0]` | (257,B,128); la secuencia va primero, sin `batch_first` | 32 896 |
| **E6** | `aggregator.layers[1]` | (257,B,128) | 32 896 |
| **E7** | `aggregator` (CLS = `x[0]` tras las capas) | (B,128) | 128 |
| **E8** | `embedding_layer` | (B,64) (`embedding_dim` = 64, verificado en la config) | 64 |
| salida | `head`: `out[:, 0:3]` = μ estandarizada [𝓜, M_tot, χ_eff] | (B,9) | — |

- No hay operaciones in situ, `detach`, `no_grad` ni `torch.jit` en el forward. En modo eval ninguna operación mezcla muestras del lote: GroupNorm es por muestra, la atención es entre tokens de la misma muestra y Dropout está desactivado.
- `Runner.forward` de `m16_infer_composed.py` convierte a NumPy y no sirve para autograd. M17 llama a `model(x)` directamente.
- El z-score de `augment_on_gpu` se reimplementa de forma diferenciable con la misma fórmula, (x − media)/(desviación típica poblacional + 10⁻⁶) por detector, y se comprueba que coincide (G-IMPL).

### 1.3. Por qué no se mide «la información de cada capa» directamente

Para la etapa k, la información lineal sobre un parámetro es $F_k = g_k^{\mathsf T}\Sigma_k^{-1}g_k$, donde g_k es la respuesta media de la etapa al parámetro y Σ_k la covarianza de su ruido. Con N realizaciones de ruido, la Σ_k estimada tiene rango ≤ N − 1. Con N = 1024 y D entre 32 768 y 262 272 (E1–E6), no es invertible. Incluso con D < N, el estimador directo está sesgado hacia arriba en un factor del orden de N/(N − D).

**Consecuencia:** en E1–E6 solo son defendibles **cotas inferiores**: un lector elegido con unas realizaciones y evaluado con otras independientes. Certifican que «queda al menos tanto», pero no que «se perdió aquí». En E7–E8 (D ≤ 128 ≪ N) la medida es fiable en las dos direcciones.

---

## 2. Preguntas y objetivos decisionales

### 2.1. Lo que no es certificable

- En qué etapa exacta se pierde la información (haría falta una cota superior por etapa).
- Qué cambio de arquitectura cerraría el margen, ni si el entrenamiento lo aprendería.

### 2.2. Objetivos (certificables)

- **O5 (B1).** ¿Qué parte de la ineficiencia de 5a se debe a un filtro efectivo subóptimo y qué parte a ruido no lineal? Es exacto si el ruido es gaussiano, cosa que comprueba G-STEIN.
- **O6 (B1).** ¿Ignora 5a el inspiral temprano, lo escucha sin coherencia o lo aprovecha?
- **O7 (B2).** ¿Cuál es la etapa más profunda k\* que conserva, con potencia demostrada, bastante más información de la que usa la salida?
- **O8 (B2, dos direcciones).** ¿Se pierde información entre la CLS / el embedding y la salida (la cabeza)?

---

## 3. Material

### 3.1. Filas y red

- Las 56 filas de M16 (`rows_long.txt`, sha256 `4c03b7e1…2f829`). Se analizan las 55 válidas de M16; la 415347 queda fuera por Lindblom.
- Red: 5a, `M14_5a_4a_G3T_fullcov_s123`, el mismo checkpoint que M16 (sha256 `b10d83454df0…`). μ se pasa a unidades físicas con `y_mean` e `y_std` del checkpoint.
- Etiquetas: **𝓜 y χ_eff, las dos primarias.**

### 3.2. Coordenadas y puntos

Se usan las coordenadas θ' = (𝓜, χ_eff, q, Δχ, t_c, φ_c, ln d), con Δχ = χ1z − χ2z.

- Con q, χ_eff y Δχ dados, los espines son χ1z = χ_eff + qΔχ/(1 + q) y χ2z = χ_eff − Δχ/(1 + q).
- El punto χ_eff ± δ de M16 (los dos espines desplazados por igual) es exactamente χ_eff ± δ con q y Δχ fijos.

**Los 15 puntos por fila, todos con la cadena S15 de la red:**

| punto | origen | paso |
|---|---|---|
| central | `net_signals[0, full]` de M16 | — |
| 𝓜 ± | `net_signals[mc±2, full]` de M16 | ±2σ_post(𝓜), q fijo |
| χ_eff ± | `net_signals[chi±2, full]` de M16 | ±2σ_post(χ_eff), q y Δχ fijos |
| **q ±** (nuevo) | `intrinsic_eval` de `m16_make_signals` (S15) | ±2σ_post(q), con 𝓜, χ_eff y Δχ fijos |
| **Δχ ±** (nuevo) | ídem | ±2σ_post(Δχ), con 𝓜, q y χ_eff fijos; σ_post(Δχ) a partir de las muestras `posterior_spin1z − posterior_spin2z` de `--pe-dir` |
| **t_c ±** (nuevo) | s ± δ·∂_{t_c}s, con ∂_{t_c}s = −ds/dt (derivada espectral de la señal central, igual en los 3 detectores) | δ = 2σ_F(t_c) |
| **φ_c ±** (nuevo) | s ± δ·∂_{φ_c}s, con ∂_{φ_c}s = −2·H[s] (`net_hilbert_imag[central]`; enmienda 2 de M16) | δ = 2σ_F(φ_c) |
| **ln d ±** (nuevo) | s·(1 ∓ δ) | δ = 2σ_F(ln d) |

- σ_F(a) es la desviación típica marginal de F_PE (con su prior) de la fila, de `m16_fisher`.
- Los puntos extrínsecos son lineales en la señal: el paso solo importa por la no linealidad de la red.
- Si un punto sale del soporte (q > 1, |χ| > 1, componente < 5 M☉), se usa la diferencia lateral y se marca. Si faltan los dos lados de un parámetro molesto en una fila, esa fila se marginaliza sin él y se informa.
- Los puntos intrínsecos nuevos se alinean al redondeo ε del central (como en M16 §5.2).

### 3.3. Ruido

- **K = 1024 realizaciones nuevas por clave** de PSD (25 claves), con `m16_make_noise.py noise --k 1024 --salt 170301` (sal nueva, distinta de 136101 y de las de M16). Formato: L(n) en float16, sin z-score (~100,7 MB por clave; ~2,5 GB en total).
- Particiones por realización j (las mismas en todas las filas y puntos; ruido emparejado entre puntos):
  - **B1:** tres bloques por j mod 3 (A, C, B; ~341 cada uno), que rotan en el ajuste cruzado.
  - **B2:** A = {j < 512} para ajustar (partición interna 384 / 128 para elegir la regularización) y B = {j ≥ 512} para evaluar.
- **Modelo de Σ para las referencias:** ruido estacionario en la ventana de 4 s, con espectro P_k por clave y detector estimado con las realizaciones del bloque A de B2 (media de periodogramas). Sus raíces se usan para blanquear: $W = \Sigma^{-1/2}$, aplicado como división por √P_k en frecuencia. Lo comprueba G-SIGMA.

### 3.4. Priors de los parámetros molestos

Los mismos de M16 §5.1 donde existen:

| parámetro | varianza P_a |
|---|---|
| q | la del prior de G3T en el rango de 𝓜 del régimen largo (M16) |
| (χ_eff, Δχ) | bloque 2×2 exacto a partir de χ1z, χ2z ~ U[−1, 1] independientes: Var(χ_eff) = (1 + q²)/(3(1 + q)²), Var(Δχ) = 2/3, Cov = (1 − q)/(3(1 + q)) |
| t_c | 0,1²/3 |
| φ_c | π²/3 |
| ln d | Var(ln SNR) con SNR ~ U[10, 25), el prior de generación |
| 𝓜 (como molesto, para χ_eff) | varianza de 𝓜 de train en D9–D10 (G3T) |

La etiqueta objetivo no se regulariza.

---

## 4. B1: filtro efectivo y descomposición exacta

### 4.1. Definiciones

Para una fila y una etiqueta e ∈ {𝓜, χ_eff}, sea f(y) = μ̂_e(z-score(y)) en unidades físicas, con y = s + n en el espacio de L (antes del z-score).

- **Filtro efectivo:** $w = \mathbb E_n[\nabla_y f(s+n)]$ en el punto central, calculado con autograd y promediado sobre realizaciones.
- **Pendientes por Stein:** $g_a^{St} = w^{\mathsf T}\Delta_a s$, con $\Delta_a s$ la diferencia finita de la señal (sin ruido) entre los puntos ± del parámetro a, dividida entre el paso. Es la misma definición que g de M16, aplicada a la señal.
- **Lema de Stein:** para n gaussiano con covarianza Σ, Cov(f, n) = Σw. De ahí que la mejor aproximación lineal de f en función del ruido sea wᵀn, con varianza $v_{lin} = w^{\mathsf T}\Sigma w \le v = \operatorname{Var}(f)$.
- **Información de la red en moneda marginal** (la misma que usa B2):

  $$L_{red} = \frac{g_e^2}{v + \sum_{a \ne e} P_a\,g_a^2},$$

  con g por diferencias finitas de la red (1024 realizaciones, emparejadas). El término $P_a g_a^2$ es la varianza que añade a la salida la variación a priori del parámetro molesto a. Se informa también F_red = g_e²/v (convención de M16) y e_PE = F_red·Var_post.
- **Referencia (información marginal reducida en la entrada):** con $G_N$ las derivadas de la señal respecto a los parámetros molestos y $P_N$ su prior,

  $$I^{red}_X = \partial_e s^{\mathsf T}\,(\Sigma + G_N P_N G_N^{\mathsf T})^{-1}\,\partial_e s .$$

  Se calcula en el espacio blanqueado, con las mismas Δs de los 15 puntos.

**Descomposición exacta** (con g_a por Stein y $\Sigma_{eff} = \Sigma + G_N P_N G_N^{\mathsf T}$):

$$L_{red} = I^{red}_X \cdot \rho^2 \cdot \kappa', \qquad
\rho^2 = \frac{(w^{\mathsf T}\partial_e s)^2}{w^{\mathsf T}\Sigma_{eff}\,w\;\cdot\;I^{red}_X}, \qquad
\kappa' = \frac{w^{\mathsf T}\Sigma_{eff}\,w}{v + \sum_a P_a g_a^2}.$$

- **ρ² ∈ [0, 1]** (desigualdad de Cauchy–Schwarz en la métrica de Σ_eff) es la **calidad del filtro efectivo**. Vale 1 si w es proporcional al filtro óptimo marginal $\Sigma_{eff}^{-1}\partial_e s$. Penaliza tanto tener la forma equivocada como responder a los parámetros molestos.
- **κ' ∈ [0, 1]** es la **fracción lineal del ruido de salida**. Vale 1 si toda la varianza de la salida es lineal en el ruido de entrada; κ' < 1 es ruido añadido por la no linealidad.
- También se informa κ = v_lin/v (sin los términos de los parámetros molestos; κ ≤ κ').

### 4.2. Estimación

- **w:** gradiente de la suma de f sobre el lote, válido porque las muestras no se mezclan. Se calcula en los 3 bloques de B1 por separado: ŵ_A, ŵ_C, ŵ_B.
- **Términos cuadráticos en w, sin sesgo, por ajuste cruzado:** $\widehat{w^{\mathsf T}\Sigma w} = \operatorname{Cov}_{j\in B}(\hat w_A^{\mathsf T}n_j,\ \hat w_C^{\mathsf T}n_j)$, con las tres rotaciones promediadas. Los términos $g_a^{St}$ se calculan con el promedio de los dos bloques que no evalúan. No se usa ningún modelo de Σ para v_lin.
- **v y g de la red:** con las 1024 realizaciones y los 15 puntos (ruido emparejado).
- **I^red_X:** con el modelo de Σ (§3.3) y las Δs de la señal.
- **Errores:** bootstrap sobre realizaciones dentro de cada fila (2000 réplicas, conservando las particiones), y en dos niveles para las medianas sobre filas.

### 4.3. El filtro por tramos (interpretabilidad sobre la señal)

**Vectores blanqueados:** $u = W\,\partial s_\perp$ y $\tilde w = \Sigma^{1/2}w$, donde

$$\partial s_\perp = \partial_e s - G_N\,(G_N^{\mathsf T}\Sigma^{-1}G_N + P_N^{-1})^{-1}G_N^{\mathsf T}\Sigma^{-1}\partial_e s$$

es la parte «útil» de la derivada: lo que queda tras restar lo que pueden imitar los parámetros molestos. Se cumplen $I^{red}_X = |u|^2$, $w^{\mathsf T}\partial s_\perp = \tilde w^{\mathsf T}u$ y $v_{lin} = |\tilde w|^2$.

**Tramos T,** por detector, respecto a la llegada `t_arrival_idx`:
- T0: desde t_p − 0,25 s hasta el final;
- T1: [t_p − 0,5; t_p − 0,25);
- T2: [t_p − 1; t_p − 0,5);
- T3: [t_p − 2; t_p − 1);
- T4: antes de t_p − 2 s.

**Temprano** (E) = T1 ∪ T2 ∪ T3 ∪ T4, coherente con TEMP0,25 de M16.

**Por tramo:**
- **b_T = |u_T|²/|u|²**: fracción de la información útil que contienen los datos en el tramo.
- **n_T = |w̃_T|²/|w̃|²**: fracción del ruido lineal de la red que entra por el tramo («cuánto escucha»).
- **c_T = w̃_Tᵀu_T / (|w̃_T| |u_T|)**: coherencia del filtro con lo útil en el tramo. $c_T^2 = 1$ significa que la red usa todo lo útil del tramo.
- **a_T = w̃_Tᵀu_T / w̃ᵀu**: fracción de la pendiente útil de la red que viene del tramo. Las a_T suman 1.

Los cuadrados |w̃_T|² se estiman por ajuste cruzado (producto de ŵ_A y ŵ_C).

**Descriptivo para χ_eff** (pedido explícito: evolución de la fase). Además del perfil marginal, se informa el perfil **condicional**: el mismo cálculo con ∂_{χ_eff}s sin proyectar (𝓜 y q fijos). Muestra en qué tramos está la información de fase sobre χ_eff cuando el resto de parámetros se conoce, y si el filtro de la red la sigue. Sin veredicto: la referencia condicional no es alcanzable por un estimador que desconoce 𝓜 y q.

---

## 5. B2: información por etapa

### 5.1. Lectores

Para cada fila, etapa k ∈ {E1, …, E8} y etiqueta e:

1. **Respuestas medias de la etapa** a los 7 parámetros, con el bloque A: $\hat g_{k,a} = \operatorname{media}_{j\in A}[h_k(\theta_a^+, n_j) - h_k(\theta_a^-, n_j)]/(\delta_a^+ - \delta_a^-)$. Si falta un lado, diferencia lateral.
2. **Covarianza de la etapa** en el central con el bloque A, en forma dual (matriz de Gram 384 × 384 o 512 × 512); nunca se forma una matriz D × D.
3. **Lector marginal regularizado:**

   $$w_k \propto (\hat\Sigma_{k} + \lambda\,\tfrac{\operatorname{tr}\hat\Sigma_k}{D}I + \hat G_{k,N}P_N\hat G_{k,N}^{\mathsf T})^{-1}\hat g_{k,e},$$

   resuelto con la identidad de Woodbury. λ se elige en la rejilla {10⁻³, 10⁻², 10⁻¹, 1, 10, 100} maximizando $L_k$ en la partición interna de validación (128 realizaciones de A), y después se reajusta con todo A.
4. **Evaluación con el bloque B** (independiente):

   $$L_k = \frac{(w_k^{\mathsf T}\hat g_{k,e}^{B})^2}{\operatorname{Var}_{j\in B}(w_k^{\mathsf T}h_k) + \sum_{a\ne e}P_a\,(w_k^{\mathsf T}\hat g^{B}_{k,a})^2}.$$

   Al estar w_k fijado antes de mirar B, L_k es (salvo el error de estimación con B) una **cota inferior** de la información marginal lineal de la etapa.
5. **Entrada (E0):** el mismo procedimiento sobre y da L_0.
6. **Cocientes:** r_k = L_k / L_0 y r_red = L_red / L_0.

### 5.2. E7 y E8: estimación en las dos direcciones

Con D ≤ 128 y 1024 realizaciones, además del lector se calcula la **información marginal lineal completa** con el estimador corregido por sesgo de la información de Fisher lineal (Kanitscheider et al., 2015), adaptado a diferencias emparejadas. Antes de la ejecución, la fórmula exacta se fija como enmienda y se valida con una simulación gaussiana de dimensión 64–128 y respuesta conocida: es una prueba de implementación, no un piloto.

### 5.3. Interpretabilidad por etapa

Para cada lector w_k (bloque B, 256 realizaciones), su **filtro efectivo en la entrada** es $w^{(k)} = \mathbb E_n[\nabla_y(w_k^{\mathsf T}h_k)]$. Se le aplica la tabla de tramos de §4.3 (n_T, c_T y a_T). Resultado: una tabla etapa × tramo que muestra en qué etapa desaparece la coherencia con lo útil del inspiral temprano. Es descriptiva en E1–E6 (los lectores son cotas); en E7–E8 forma parte de O8.

---

## 6. Puertas (en este orden)

| puerta | condición | si falla |
|---|---|---|
| **G-CFG** | La config de 5a tiene `template_bank` nulo, y `embedding_dim` es el que figura en §1.2. **PASA (16-12):** `configs/experiments/m14/train_m14_5a_4aG3T_fullcov_s123.json` no tiene ninguna clave de banco de plantillas (se usa el valor por defecto) y tiene `embedding_dim` = 64, `heteroscedastic` = true y `covariance` = full | se corrigen §1.2 y los ganchos antes del commit (no hay ejecución) |
| **G-IMPL** | El modelo cargado no tiene banco de plantillas (comprobación en el código al cargar). El z-score diferenciable coincide con `augment_on_gpu` (máx. \|Δ\| ≤ 10⁻⁵), y μ con `model(x)` reproduce la μ de E2 de M16 en el central con el mismo ruido (máx. \|Δ\|/σ_net ≤ 10⁻³) | **parar** (error de implementación) |
| **G-REP** | F_red con las 1024 realizaciones nuevas frente a la de M16 (256): mediana del cociente en [0,85; 1,18] por etiqueta | **parar** |
| **G-STEIN** | g_e^{St}/g_e (diferencias finitas de la red): mediana en [0,9; 1,1] por etiqueta; y ≥ 80 % de las filas en [0,8; 1,25] | **parar**: la identidad no se cumple (ruido no gaussiano o error) |
| **G-SIGMA** | Con el modelo de Σ, la varianza predicha de uᵀWn frente a la empírica en el bloque B: mediana del cociente en [0,9; 1,1] | sin veredictos de ρ² ni de tramos (O6); κ' y κ siguen siendo válidos, porque no usan el modelo de Σ |
| G-PREC-B | Error relativo (bootstrap) ≤ 35 % en ≥ 80 % de las filas, por cantidad primaria (κ', ρ², L_k) | sin veredicto en esa cantidad |
| **G-POT** | B2 en la entrada: mediana de L_0 / I^red_X ≥ 0,8 por etiqueta | B2 «no concluyente (potencia)» en esa etiqueta; B1 se informa |
| **G-CTRL** | Control positivo: el mismo lector sobre y' = M y, con M una mezcla aleatoria invertible por bloques de 64 muestras (bloques Q·diag(d)·Qᵀ, d log-uniforme en [0,3; 3], semilla 170302). Debe recuperar ≥ 0,8 de I^red_X (mediana). La información se conserva exactamente | ídem |

---

## 7. Veredictos

Familia primaria de B1: {κ', ρ², temprano} × {𝓜, χ_eff} = 6 celdas, con IC al 99,17 % (Bonferroni sobre 6). Medianas sobre las 55 filas, con bootstrap en dos niveles (filas y realizaciones), 2000 réplicas.

### 7.1. O5: tipo de pérdida

| cantidad | veredicto | criterio |
|---|---|---|
| κ' | **ruido no lineal relevante** | mediana ≤ 0,6 y cota superior < 0,75 |
| κ' | ruido esencialmente lineal | mediana ≥ 0,85 y cota inferior > 0,75 |
| ρ² | **filtro efectivo subóptimo** | mediana ≤ 0,64 y cota superior < 0,8 |
| ρ² | filtro casi óptimo | mediana ≥ 0,8 y cota inferior > 0,64 |
| — | no concluyente | resto |

**Reparto descriptivo:** log L_red/I^red_X = log ρ² + log κ' (fracción de la pérdida logarítmica atribuible a cada factor).

### 7.2. O6: inspiral temprano

Solo en las filas con b_E ≥ 0,2 (se informa cuántas). Si son menos de 15, el veredicto es «no aplica (poca información temprana)».

| veredicto | criterio |
|---|---|
| **ignorado** | mediana de n_E/b_E ≤ 0,33 y cota superior < 0,5 |
| **escuchado sin coherencia** | mediana de n_E/b_E ≥ 0,67 (cota inferior > 0,5) y mediana de c_E² ≤ 0,33 (cota superior < 0,5) |
| **aprovechado** | mediana de c_E² ≥ 0,67 y cota inferior > 0,5 |
| no concluyente | resto |

Expectativa previa (hipótesis, de M16b): en χ_eff, b_E será pequeño en la mayoría de filas (φ_datos TEMP0,25 = 0,011), así que probablemente «no aplica». Por eso existe el perfil condicional descriptivo de §4.3.

### 7.3. O7: etapa k\* (B2)

IC al 99,69 % (Bonferroni sobre 8 etapas × 2 etiquetas).

- **k\*** es la etapa más profunda de E1–E8 en la que la mediana de r_k/r_red es ≥ 2 con cota inferior > 1,5.
- **Conclusión:** «hasta k\* queda al menos r_k de la información de la entrada; la salida usa r_red; la pérdida ocurre después de k\*».
- Si ninguna etapa cumple, «no concluyente (B2)».
- Por la desigualdad de procesamiento lineal, el paso E3 → E4 (AvgPool, lineal) no puede aumentar la información lineal. Un r_E3 alto con r_E4 bajo es un indicio fuerte (descriptivo) de cuello de botella en el AvgPool. No se certifica, porque r_E4 es una cota.

### 7.4. O8: la cabeza (dos direcciones)

Con la estimación completa de §5.2 en E8 (embedding) frente a L_red:

- **pérdida en la cabeza:** mediana de L_E8/L_red ≥ 2 con cota inferior > 1,5;
- **sin pérdida en la cabeza:** mediana ≤ 1,25 con cota superior < 1,5;
- no concluyente en otro caso.

Lo mismo para E7 frente a E8 (la capa de embedding).

---

## 8. Lectura combinada (hacia un pre-registro de etapa 2)

M17 no elige ninguna variante por sí solo. Su resultado se resume en tres ejes, y el pre-registro de etapa 2 que se escriba después debe justificar su única variante con ellos:

| eje | valores posibles |
|---|---|
| tipo (O5) | filtro / ruido no lineal / mixto / no concluyente |
| dónde en la señal (O6) | temprano ignorado / temprano sin coherencia / temprano aprovechado / no aplica |
| dónde en la red (O7, O8) | después de k\* / en la cabeza / sin localizar |

Ejemplos de lectura. Son **hipótesis**, para orientar; no son reglas de M17:

- filtro + temprano sin coherencia + k\* = E3 → la fase se pierde en el AvgPool o después: tokens más finos o un submuestreo que conserve la fase;
- filtro + temprano ignorado → contexto o campo receptivo;
- ruido no lineal → activaciones o normalización del frente;
- pérdida en la cabeza → cabeza o capa de embedding.

**Requisito para cualquier etapa 2:** su comprobación de mecanismo será repetir la medida de M17 que motivó la variante, y que mejore.

---

## 9. Descriptivos (sin veredicto)

- Tabla etapa × tramo de coherencia (§5.3).
- Perfil condicional de χ_eff por tramo (§4.3).
- κ (sin los parámetros molestos) y F_red, e_PE con 1024 realizaciones.
- Sensibilidad de la red a los parámetros molestos: g_a·√P_a / (g_e·√Var_post) por parámetro.
- Fracción de la potencia por encima de 32 Hz en E3 con la señal central limpia (lo que elimina el AvgPool), por canal.
- Respuesta en frecuencia de los filtros de `block1`.
- D9 frente a D10, y todo frente a τ30 y SNR.

Fuera: mapas de atención y saliencia por muestra individual.

---

## 10. Reglas de parada

1. Una sola ejecución con todo lo de este documento. Etapas, lectores, tramos o umbrales nuevos requieren un pre-registro nuevo.
2. Si G-IMPL, G-REP o G-STEIN fallan: se informa y se para; no se interpreta nada de B1 ni de B2.
3. Si G-POT o G-CTRL fallan: B2 queda «no concluyente (potencia)» en esa etiqueta, sin probar lectores alternativos. B1 se informa.
4. M17 no lanza ningún entrenamiento.

---

## 11. Qué puede y qué no puede concluir

**Puede:**
- Repartir la ineficiencia de 5a entre filtro efectivo y ruido no lineal, exactamente bajo ruido gaussiano (comprobado por G-STEIN).
- Decir si el inspiral temprano se ignora, se escucha sin coherencia o se aprovecha, sin intervenciones (resuelve H1 frente a H2 de M16b).
- Acotar por debajo dónde sigue presente la información dentro de la red, y decidir en las dos direcciones si se pierde en la cabeza.

**No puede:**
- Certificar en qué etapa exacta de E1–E6 se pierde la información (solo cotas inferiores).
- Decir qué arquitectura o entrenamiento cerraría el margen.
- Nada fuera del θ verdadero de cada fila (las medidas son locales), fuera del régimen largo, para otras redes o con datos reales.
- Las cantidades que usan el modelo de Σ (ρ², tramos) suponen ruido estacionario en la ventana, cosa que acota G-SIGMA. La información marginal es la del conjunto reducido de 7 parámetros (sin cielo, ψ ni ι). Sus priors son los de §3.4.

---

## 12. Coste y recursos

| parte | dónde | coste |
|---|---|---|
| Puntos nuevos: 4 formas de onda S15 por fila (q ±, Δχ ±) + 6 extrínsecos lineales | CPU local | minutos |
| σ_post(Δχ) desde `--pe-dir`; σ_F de t_c, φ_c y ln d desde `m16_fisher` | CPU local | segundos |
| Ruido: 25 claves × 1024 (sal 170301) | CPU local | ~1,6 h con un proceso; ~2,5 GB |
| Pasadas: 56 filas × 15 puntos × 1024 ruidos (~860 000 forward) + 512 × 15 en la evaluación de B2 (~430 000) + gradientes (~115 000 de B1 y ~115 000 de los filtros por etapa) | VM, **1 GPU** | ~30–60 min |
| Lectores (Gram ≤ 512 × 512 por fila, etapa y etiqueta) | VM, la misma GPU | minutos |
| Memoria GPU por fila: activaciones del central del bloque A para las 8 etapas en float16 | VM | ≈ 0,65 GB |
| Disco | local y VM | ruido ~2,5 GB + señales ~0,2 GB; se borra de la VM al terminar |

Sin entrenamientos. Se deja libre al menos una GPU.

---

## 13. Implementación prevista

**Comprobaciones previas** (el usuario, sin cómputo): G-CFG con la config de 5a (`template_bank`, `embedding_dim`). Hecha el 16-12: pasa.

**Scripts** (prompts cerrados a CC; ninguno modifica M16 ni M16b):

1. `scripts/m16/m16_make_signals.py`: extraer de `main()` la construcción de `Row` a una función. Es un movimiento puro de código, con el diff revisado.
2. `scripts/m17/m17_make_points.py` (local): los 6 puntos intrínsecos y los 6 extrínsecos por fila, más los σ y los priors de §3.4. Salida: `results/M17/points/row_<i>.npz` y su manifest.
3. Ruido: `m16_make_noise.py noise --k 1024 --salt 170301 --out-dir results/M17/noise_val_k1024`.
4. `scripts/m17/m17_probe.py` (VM, PyTorch 1.9.1): z-score diferenciable, ganchos en E1–E8, gradientes de B1, lectores de B2, filtros por etapa y G-IMPL. Salida por fila con las cantidades de §4 y §5, sin activaciones.
5. `scripts/m17/m17_reference.py` (local): modelo de Σ, I^red_X, u, ∂s_⊥ y G-SIGMA.
6. `notebooks/m17/M17_analysis.ipynb`: puertas, veredictos y descriptivos. La celda de rutas resuelve DATA_ROOT con respaldo al config de M11.

**Orden:**
1. Commit de este documento.
2. Implementación.
3. Prueba de implementación del estimador de §5.2 (simulación gaussiana) y fijación de su fórmula por enmienda.
4. Ejecución con autorización.
5. Notebook.

---

## 14. Enmiendas

**Enmienda 1 (16-12-2026, durante la implementación, antes de cualquier resultado): dos precisiones de §3.4 y §4.3.**

1. **Prior de los parámetros molestos cuando la etiqueta objetivo forma parte del bloque (χ_eff, Δχ).** La etiqueta objetivo no se regulariza, y los parámetros molestos varían según su prior **condicionado** al valor de la objetivo. Con el prior gaussiano de §3.4, para e = χ_eff la varianza de Δχ es Var(Δχ | χ_eff) = Var(Δχ) − Cov²/Var(χ_eff). Para e = 𝓜, (χ_eff, Δχ) usan el bloque 2×2 completo. El resto de parámetros son independientes y no cambian.
2. **Normalización de los tramos.** Con priors finitos, la identidad exacta es $I^{red}_X = |u|^2 + \beta^{\mathsf T}P_N^{-1}\beta$, con $\beta = (G_N^{\mathsf T}\Sigma^{-1}G_N + P_N^{-1})^{-1}G_N^{\mathsf T}\Sigma^{-1}\partial_e s$. La igualdad $I^{red}_X = |u|^2$ de §4.3 solo es exacta con restricciones duras. Las cantidades por tramo (b_T, n_T, c_T, a_T) se definen y normalizan con |u|², y ρ² se sigue calculando con Σ_eff (§4.1). Se informa el cociente |u|²/I^red_X por fila.

**Enmienda 2 (16-12-2026, prueba de implementación con la fila 400026, antes de cualquier resultado de la red o de la referencia): pasos de los parámetros molestos.**

La prueba de `m17_make_points.py` con una fila mostró que los pasos de §3.2 no sirven para los parámetros molestos mal medidos:
- σ_F(φ_c) = 1,04 rad, así que el punto lineal s ± 2σ_F·(−2H[s]) tiene una amplitud ≈ 4,3 veces la de la señal: no es una señal física;
- σ_F(ln d) = 0,45, así que s(1 ∓ 0,9) cambia el SNR en un factor de 0,1 a 1,9;
- 2σ_post(Δχ) = 1,52 saca los dos lados del soporte.

Para un parámetro casi sin medir, σ_post es del orden de la anchura de su prior, y un paso de 2σ deja de ser local. Cambios:

1. **Extrínsecos: transformaciones exactas con paso pequeño.**
   - t_c: desplazamiento exacto s(t − δ) por FFT;
   - φ_c: rotación exacta Re[(s + iH[s])·e^{2iδ}] = s·cos 2δ − H[s]·sin 2δ (derivada −2H[s] en δ = 0, la convención de la enmienda 2 de M16);
   - ln d: s·e^{−δ};

   con **δ = 0,1·σ_F(a)**, simétrico. Comprobación por fila: la diferencia finita de la señal coincide con la derivada analítica (−ds/dt, −2H[s], −s) con coseno ≥ 0,999 y cociente de normas en [0,99; 1,01].
2. **q y Δχ: paso acotado por el soporte.** En cada lado, δ = mín(2σ_post(a); 0,9 × distancia al borde del soporte en esa dirección), con 𝓜, χ_eff y el otro parámetro fijos. Si la distancia es < 0,05·σ_post, ese lado no está disponible (`at_boundary`) y se usa la diferencia lateral. La diferencia centrada usa (s₊ − s₋)/(δ₊ − δ₋), válida con pasos asimétricos.
3. **𝓜 y χ_eff** no cambian (±2σ_post de M16, validados por G-LIN).

**Qué no afecta:** las referencias (I^red_X, u, b_T) usan las derivadas de la señal, y con pasos pequeños son más exactas. En la red y en las etapas, un paso pequeño en un parámetro al que la red debería ser casi invariante da una g_a pequeña y ruidosa. Eso solo entra en el término de penalización P_a g_a², que se informa por separado (§9).

**Observación registrada (no cambia M17):** en la misma prueba, la señal central S15 (`net_signals`) y la central ROM de Fisher de M16 (`fisher_central_X`) tienen un coseno de 0,19 sin realinear (igual para t_c, φ_c y ln d). Las matrices de Fisher de M16 son invariantes a un desfase común de tiempo y fase de todas las derivadas, y M17 solo usa derivadas S15. **Diagnóstico (16-12, fila 400026):** el solape complejo (con la parte en cuadratura) es máximo en el desfase temporal 0, con |solape| = 0,999991 y fase 1,381 rad (cos 1,381 = 0,189). Es un **desfase de fase pura**, sin desplazamiento en tiempo. No afecta a la colocación de las ventanas de TEMP y COH de M16, ni a sus matrices de Fisher. El solape confirma además la equivalencia ROM–S15 de esa fila (1 − solape ≈ 9·10⁻⁶).

**Enmienda 3 (16-12-2026, misma prueba con la fila 400026, antes de cualquier resultado de la red): derivadas locales para todos los parámetros.**

La prueba mostró que, en las señales largas, incluso los pasos de ±2σ_post de 𝓜 y χ_eff (los puntos de M16) cambian la señal de forma no local. La distancia relativa |s_± − s_0|/|s_0| vale 1,0–1,3 para 𝓜±, 1,5 para χ_eff± y 1,9 para Δχ±, es decir, solapes de ~0,5 a negativos con la señal central. El motivo: σ_post es marginal (incluye la degeneración con q, t_c y φ_c) y es mucho mayor que la escala condicional. Mover 𝓜 en 2σ_post con el resto fijo desfasa cientos de ciclos.

Consecuencias:
- (s₊ − s₋)/(2δ) **no es la derivada local** de la señal: subestima ∂s, y con ella I^red_X, u y b_T.
- La identidad de Stein (§4.1) necesita que el filtro efectivo w sea el mismo a lo largo del recorrido entre θ₋ y θ₊. Con señales que se descorrelacionan no lo es, porque w sigue a la señal. G-STEIN fallaría aunque todo fuera correcto.

G-LIN de M16 (respuesta media de la red lineal entre 2σ y 4σ) sigue siendo cierta, pero no basta para esto.

Cambios:
1. **Todos los parámetros con paso local:** δ_a = 0,1·σ_post(a) para 𝓜, χ_eff, q y Δχ. En q y Δχ, cada lado se acota además por 0,9 × la distancia al borde del soporte, como en la enmienda 2. Los extrínsecos siguen con 0,1·σ_F(a) (enmienda 2). Estos 14 puntos (7 parámetros × ±) se usan en **todo** M17: derivadas de la señal, de la red y de las etapas.
2. **Nueva comprobación G-FD17 (por fila, solo señal):** para 𝓜, χ_eff, q y Δχ, la derivada con δ y con δ/2 debe coincidir: coseno ≥ 0,999 y cociente de normas en [0,99; 1,01]. Si falla, el parámetro se trata como no disponible en esa fila y se informa. Puerta: ≥ 90 % de las filas pasan en 𝓜 y en χ_eff. Si no, parar.
3. **Los puntos de M16 (±2σ_post de 𝓜 y χ_eff) se conservan solo para G-REP** (reproducir F_red de M16 con las mismas escalas). En total, 19 puntos por fila.
4. **F_red, L_red, κ' y ρ²** se calculan con los pasos locales. Con ruido emparejado y una red diferenciable, el error relativo de g no depende de δ a primer orden, y lo controla G-PREC-B.

**Enmienda 4 (22-12-2026, prueba con la fila 400026, antes de cualquier resultado): escala de los pasos = desviación típica condicional.**

Con δ = 0,1·σ_post (enmienda 3), G-FD17 falla en los cuatro parámetros intrínsecos. Los cosenos son ≥ 0,999, pero los cocientes de normas |d_δ|/|d_δ/2| valen 0,963 (𝓜), 0,976 (χ_eff), 0,963 (q) y 0,990 (Δχ). Para una señal oscilante, la diferencia centrada de cos Φ(θ) se reduce en sin x/x, con x el cambio de fase. Un cociente de 0,963 corresponde a x ≈ 0,5 rad. La causa es la misma que en la enmienda 3: σ_post es marginal y en las señales largas es varias veces mayor que la escala condicional (en esta fila, I_cond/I_red ≈ 34 para 𝓜).

**Regla nueva, para los 7 parámetros:** δ_a = 0,1·σ_cond(a), con σ_cond(a) = 1/√I′_aa. I′ = JᵀI_PE J es la Fisher F_PE de M16 (sin prior), llevada a las coordenadas θ′ con el jacobiano de §3.2. Así el paso es, por construcción, una décima de la escala a la que la señal cambia de forma apreciable con el resto fijo (|Δs| ≈ 0,1 en unidades de ruido), en cualquier fila. En q y Δχ, cada lado se acota además por el soporte, como en la enmienda 2. Los extrínsecos siguen siendo transformaciones exactas, ahora con δ = 0,1·σ_cond. G-FD17 y la comprobación analítica de los extrínsecos se mantienen con los mismos umbrales.

**Enmienda 5 (22-12-2026, misma prueba, antes de cualquier resultado): modelo de Σ restringido a la banda.**

G-SIGMA dio cocientes de 318 y 381 con el modelo circular sobre todas las frecuencias (§3.3). El diagnóstico con la fila de prueba muestra:
1. **El ruido procesado es estacionario en el tiempo:** la varianza sin blanquear por dieciseisavos de la ventana está en [0,995; 1,012].
2. **El fallo viene de la fuga espectral del borde de la ventana:** P_k abarca casi seis órdenes de magnitud (de 554 a 3·10⁸), y en las frecuencias fuera de banda el escalón del borde domina. Al blanquear se amplifica, se concentra en los extremos de la ventana (varianza blanqueada 1,58 / 0,49 / 0,49 / 1,56 por cuartos) y correlaciona las frecuencias. Por eso Var(⟨s, n⟩)/⟨s, s⟩ = 46.
3. Comparación sobre tres vectores (s, Δ𝓜 s y Δχ_eff s):

| modelo | cociente s / Δ𝓜 / Δχ_eff | ⟨s, s⟩ |
|---|---|---|
| todas las frecuencias, sin ventana (actual) | 46 / 51 / 76 | 513,7 |
| **solo 30–1024 Hz, sin ventana** | **1,001 / 0,987 / 0,975** | **510,2** |
| todas, con ventana Tukey 0,1 | 1,13 / 1,11 / 1,13 | 544,7 |
| 30–1024 Hz con ventana Tukey 0,1 | 1,06 / 1,06 / 1,04 | 543,5 |

**Regla nueva:** el producto interno, el blanqueado W, I^red_X, u, b_T y G-SIGMA usan solo las frecuencias 30 ≤ f ≤ 1024 Hz (la banda de la PE y del procesado), sin ventana, con P_k del bloque A.

Justificación física: fuera de esa banda no hay información de la señal (el procesado la elimina), y P_k allí está dominado por la fuga. La restricción conserva más del 99 % de ⟨a, a⟩ en los tres vectores. Se elige la variante sin ventana porque no modifica la señal y es la única con los tres cocientes en [0,97; 1,00]. G-SIGMA se mantiene como puerta en la ejecución completa, con el mismo umbral; si falla, se aplica §6 sin más variantes.

**Consecuencia para M16b, que se comprueba aquí:** E0b de M16 (≈ 1,00) se calculó con el modelo circular sobre todas las frecuencias. El fallo de G-SIGMA no implica que E0b esté mal: en esta fila, ⟨s, s⟩ apenas cambia entre los dos modelos (513,7 frente a 510,2), porque la forma cuadrática de la información pesa poco las frecuencias fuera de banda. Pero hay que confirmarlo. `m17_reference.py` recalcula por fila E0b con el modelo de banda (I_marg(F_X, banda)/I_marg(F_PE), con las derivadas, el conjunto de parámetros y el prior de M16) y se informa junto al resultado de M17. **Si la mediana se aleja de 1 en más de un 5 %, la conclusión de M16b de que el procesado no pierde información se revisa.**

**Enmienda 6 (23-12-2026, prueba con la fila 400026, antes de cualquier resultado): derivadas intrínsecas desde el ROM de M16, alineado con la señal S15.**

Con δ = 0,1·σ_cond (enmienda 4), las diferencias finitas de formas de onda S15 regeneradas no tienen sentido: G-FD17 da cosenos de 0,81, −0,13, −0,28 y 0,98, y cocientes de normas de 0,25 a 1,27. En esta fila σ_cond es muy pequeña (σ_post/σ_cond = 102 para 𝓜, 84 para χ_eff, 22 para q y 47 para Δχ), y con pasos tan pequeños domina el **ruido numérico del generador S15**. Ya se vio en M16 (Anexo A, «sin meseta»), y fue el motivo de adoptar rom_fd.
- Con pasos grandes (0,1σ_post ≈ 10σ_cond en 𝓜), la diferencia S15 es no lineal (enmienda 4).
- Con pasos pequeños, es ruido numérico.
- No hay un intervalo de pasos que sirva para todas las filas.

Los extrínsecos, que son transformaciones exactas de la señal, sí pasan con pasos pequeños (cosenos 1, normas 0,99999), lo que confirma que el problema es del generador.

**Regla nueva:**
1. **Derivadas intrínsecas** (ln 𝓜, q, s1, s2): se toman de M16, `fisher_dX` (SEOBNRv4_ROM derivado en frecuencia, rom_fd, validado por G-FD de M16 en el 100 % de las filas). Se pasan a θ′ con el jacobiano de la enmienda 4.
2. **Alineado con la señal que ve la red:** por fila, el solape complejo (con la parte en cuadratura) entre la central S15 (`net_signals[0, full]`) y la central ROM (`fisher_central_X`) da un desfase temporal y una fase θ. Se exige desfase 0 y |solape| ≥ 0,9999. Las derivadas ROM se giran la misma fase, Re[(d + iH[d])·e^{iθ}] por detector, la misma rotación común que alinea los centrales. Si la fila no cumple el criterio, sus derivadas intrínsecas no están disponibles y se informa.
3. **Comprobación por parámetro** (sustituye a G-FD17 de la enmienda 3): `fisher_dX` frente a `fisher_dX_half` de M16, con coseno ≥ 0,999 y cociente de normas en [0,99; 1,01]. Si falla, el parámetro no está disponible en esa fila. Puerta: ≥ 90 % de las filas pasan en 𝓜 y en χ_eff.
4. **Puntos de entrada a la red** para los intrínsecos: lineales, s_S15 ± δ_a·∂_a s, con δ_a = 0,1·σ_cond(a). El error frente a la forma de onda exacta en θ ± δ es O(δ²), con un cambio de fase ~10⁻² rad. No se aplica el acotado por el soporte: son perturbaciones locales de la señal, no formas de onda del prior. Los extrínsecos siguen siendo transformaciones exactas con 0,1·σ_cond. mc2± y chi2± (M16) se mantienen para G-REP.

**Consecuencias:** la señal de los puntos y la derivada de la referencia son la misma, ∂_a s. Así G-STEIN contrasta solo la gaussianidad y la implementación, y no mezcla errores del generador. El supuesto de equivalencia ROM–S15 ya estaba en M16 (§4.3, Lindblom ‖Δ‖ < 1), y el solape ≥ 0,9999 lo comprueba por fila. **Se exige además que el cociente de normas entre la central ROM girada y la S15 esté en [0,99; 1,01]** (amplitud; en la fila de prueba, 1,00012).

**Enmienda 7 (23-12-2026, prueba con la fila 400026, antes de cualquier resultado de la red): corrección empírica de la referencia por G-SIGMA.**

Con las derivadas buenas (enmienda 6), G-SIGMA da 1,001 para la señal s, pero 1,116 (𝓜) y 1,113 (χ_eff) para los vectores útiles u. Al intercambiar los bloques (P_k del bloque B, prueba con el A) da 1,111 y 1,082: el exceso es estable, no una fluctuación de esta fila. Subir el borde inferior de la banda lo reduce, pero no lo elimina, y cuesta mucha información:

| banda | cociente 𝓜 (A→B / B→A) | \|u\|² 𝓜 | cociente χ_eff | \|u\|² χ_eff |
|---|---|---|---|---|
| 30–1024 Hz | 1,116 / 1,111 | 53,2 | 1,113 / 1,082 | 120,2 |
| 35–1024 Hz | 1,044 / 1,079 | 38,1 (−28 %) | 1,066 / 1,037 | 113,5 |
| 40–1024 Hz | 1,033 / 1,064 | 36,1 | 1,067 / 1,029 | 113,1 |

Lectura (hipótesis): u concentra la información útil de 𝓜 en el inspiral temprano, a baja frecuencia cerca de 30 Hz. Allí P_k cae varios órdenes de magnitud en pocos hercios, y la fuga desde debajo de la banda correlaciona ligeramente los primeros bins, cosa que el modelo diagonal no recoge. Recortar la banda tiraría el 28 % de la información útil de 𝓜, que es justo la parte que importa en señales largas, y la PE usa 30 Hz. Se mantiene la banda de 30–1024 Hz.

**Regla nueva.** El cociente G-SIGMA de cada fila y etiqueta, γ = Var(uᵀWn)/|u|², mide exactamente cuánto se equivoca el modelo **en la dirección relevante**. El filtro óptimo del modelo, t = Σ_eff⁻¹∂_e s, medido con el ruido real (bloque B), aporta una información

$$I^{red}_{eff} = \frac{(I^{red}_X)^2}{I^{red}_X + (\gamma_e - 1)\,|u|^2}.$$

Derivación: por la identidad de Woodbury, t = Σ⁻¹∂s_⊥. Entonces tᵀ∂_e s = I^red_X, la varianza de ruido del modelo es tᵀΣt = |u|², y el término de los parámetros molestos es Σ_a P_a (tᵀ∂_a s)² = βᵀP_N⁻¹β = I^red_X − |u|². Con la varianza real γ|u|² en lugar de |u|², sale la fórmula; solo la parte de los datos se corrige. Es la información que alcanza un filtro concreto con el ruido verdadero, y por tanto una **cota inferior** de la información marginal real; coincide con I^red_X si el modelo es exacto.
- ρ² se calcula respecto a I^red_eff: ρ² = L_lin/I^red_eff. Si sale > 1, el filtro de la red supera al óptimo del modelo, y se informa como tal.
- **G-SIGMA pasa a ser:** mediana de γ por etiqueta en [0,8; 1,25] y γ de la señal s en [0,9; 1,1]. El primer intervalo garantiza que la corrección es de primer orden; el segundo, que el modelo de banda es correcto donde no hay borde. Si falla, se aplica lo previsto en §6: sin veredictos de ρ² ni de O6.
- Los tramos (b_T, n_T, c_T, a_T) usan el blanqueado del modelo y no se corrigen: son cocientes dentro de u, y sus umbrales (0,33 / 0,67) son mucho más anchos que un error del 10 %. Se informan γ por fila y una lectura de sensibilidad (veredictos de O6 con las filas de γ ≤ 1,15).

**Por qué la corrección basta (aclaración del 23-12, antes de cualquier resultado de la red).** Sea Σ_verdadera = Σ_modelo + ΔΣ. A primer orden, I_verd ≈ I^red_X − tᵀΔΣt, y G-SIGMA mide exactamente tᵀΔΣt = (γ − 1)|u|². Desarrollando la fórmula, I^red_eff ≈ I^red_X − (γ − 1)|u|² + O((γ − 1)²). Así que I^red_eff coincide con la información verdadera a primer orden, y siempre I^red_eff ≤ I_verd (la alcanza un filtro concreto). El error residual es de segundo orden: ≈ 0,6 % en la fila de prueba y de unos pocos % como mucho con γ ≤ 1,25. Un modelo completo de la covarianza (Toeplitz, o covarianza empírica en el borde de baja frecuencia) cambiaría la referencia en ese orden, con decisiones de método nuevas. No se adopta.

**Enmienda 8 (23-12-2026, con el notebook escrito y antes de ninguna salida de la red): estimador de E7/E8, su validación y detalles del análisis.**

1. **Estimador de §5.2 (fórmula fijada).**
   - Fisher lineal de los 7 parámetros en la etapa: Σ̂ con las realizaciones centrales j < 512 y pendientes ĝ con j ≥ 512 (independientes).
   - F_ab = c·ĝ_aᵀΣ̂⁻¹ĝ_b − c·tr(Σ̂⁻¹Ĉ_ab)/n_B, con c = (n_A − D − 2)/(n_A − 1) y Ĉ_ab la covarianza de las diferencias emparejadas de a y b.
   - Las direcciones sin varianza se eliminan (D = rango). Si F tiene autovalores negativos, se proyecta a semidefinida positiva y se marca la fila.
   - La información marginal de e se calcula con el prior P_N (enmienda 1).
2. **Validación por simulación** (gaussiana, información marginal conocida, 200 repeticiones, n_A = n_B = 512):
   - La corrección deja F sin sesgo en todos los casos (sesgo de F_ee entre −1,8 % y +0,4 %).
   - La información **marginal** tiene un sesgo negativo, que crece con f (el ruido relativo de las pendientes estimadas):

     | D | f = 0 | 0,03 | 0,1 | 0,3 |
     |---|---|---|---|---|
     | 128 (E7) | −0,97 ± 0,49 % | −2,6 % | −1,9 % | −7,1 % |
     | 64 (E8) | −1,84 ± 0,44 % | −1,9 % | −3,8 % | −9,4 % |

   - **Criterio:** |sesgo| < 3 % con f = 0, que pasa. f_max (el mayor f de la rejilla con |sesgo| < 3 % en él y en todos los menores) vale **0,1 para E7 y 0,03 para E8**.
3. **Regla vinculante:** cada comparación de O8 exige que la f real (mediana sobre filas, contando como f infinita las filas con F_ee ≤ 0) de las etapas que usa no supere su f_max. E8 frente a L_red exige solo la de E8; E7 frente a E8 exige las dos. Si no, esa comparación es «no concluyente (estimador)». El sesgo residual es negativo, así que favorece «sin pérdida en la cabeza»; por eso el límite es estricto.
4. **IC de O8 al 99,17 %** (§7.4 no lo fijaba).
5. **G-POT y G-CTRL** comprueban la potencia de los lectores: bloquean O7, pero no O8, que tiene su propia validación (puntos 2–3).
6. **Puerta G-ROM** (nombre de la regla de la enmienda 6 en el análisis): ≥ 90 % de las filas válidas con mc± y chi± disponibles. Si no se cumple: parar. Cumplida con los puntos (51/55).
7. **Rejilla de λ de los lectores de B2 (añadido el 23-12, tras la prueba del script de la VM con la fila 400026, mirando solo el λ elegido en el ajuste y no ninguna L_k):** en esa fila, el λ elegido por validación cae en el **extremo superior de la rejilla (100)** en 11 de las 20 combinaciones de etapa y etiqueta, y en el **inferior (10⁻³)** en 1. El óptimo puede estar más allá, y el lector sería entonces más débil de lo necesario (la cota seguiría siendo válida, pero más floja). La rejilla pasa a {10⁻⁵, 10⁻⁴, …, 10³, 10⁴} (10 valores, en potencias de 10). La elección sigue siendo por validación en A2 y la evaluación en B, así que la cota sigue siendo honesta. Se informa por etapa la fracción de filas con λ en un extremo de la rejilla.
8. **Tramos:** la identidad exacta es w̃ᵀu = wᵀΠ∂s_⊥, con Π el proyector sobre la banda (la parte de w fuera de banda no recoge señal). Con w̃ = irfft(√(P_k/N)·rfft(w)) en la banda, el notebook verifica las identidades con una Σ densa pequeña (errores ≤ 2·10⁻¹⁴) y en cada fila.

**Enmienda 9 (23-12-2026, segunda prueba del script de la VM con la fila 400026, mirando solo la entrada E0, el control CTRL, G-STEIN y la curva de validación del ajuste; ninguna L_k de E1–E8): familia de lectores y puertas de potencia.**

- *Hechos:* G-STEIN = 1,004 (𝓜) y 1,010 (χ_eff); E0: L/I_red_eff = 0,91 y 0,92; **CTRL: 0,61 y 0,77, por debajo de 0,8**. Con la rejilla ampliada, 6 de 20 combinaciones eligen λ = 10⁴, y la puntuación de validación sigue subiendo con fuerza de 10³ a 10⁴ (×1,3 a ×5,6). El lector «quiere» λ → ∞, es decir, w ∝ ĝ, sin estructura de covarianza: con 384 realizaciones, estimar la covarianza en 10⁴–10⁵ dimensiones introduce más error del que corrige.
- *Familia de lectores ampliada:* además del ridge hacia la identidad, se incluye el **encogimiento hacia la diagonal**, Σ_α = (1 − α)·Σ̂ + α·diag(Σ̂), con α ∈ {0,5; 0,8; 0,9; 0,95; 0,99; 1}. Siempre se suma el término de los parámetros molestos G_N P_N G_Nᵀ, así que el caso α = 1 (varianza por coordenada más parámetros molestos) sigue protegiendo frente a ellos, al contrario que el límite λ → ∞. diag(Σ̂) se estima con el mismo bloque de ajuste. La elección entre **todas** las candidatas (las 10 de λ y las 6 de α) se hace por validación en A2, y la evaluación en B. La cota sigue siendo honesta, porque cualquier lector fijado antes de mirar B da una cota inferior.
- *Puertas de potencia y resultados positivos:* G-POT y G-CTRL miden la potencia del lector, y la potencia solo importa para interpretar una **ausencia**. Que L_k/L_red ≥ 2 con cota inferior > 1,5 es una cota inferior verdadera tenga o no potencia el lector. Por tanto, si G-POT o G-CTRL fallan, **un k\* encontrado se mantiene**, y solo la ausencia de k\* se declara «no concluyente (potencia)». Se informa también la potencia medida (las medianas de E0 y CTRL), para dar una idea de lo floja que puede ser la cota.
- *Cierre de la familia (tercera prueba, misma fila, mirando lo mismo):* con las 16 candidatas, la diagonal solo se elige en E0, CTRL, E5 (χ_eff) y E7 (χ_eff). E2–E5 siguen en el extremo λ = 10⁴ (6 de 20), y CTRL apenas cambia (0,64 y 0,77). Para que el extremo deje de ser un límite artificial, se añaden λ = 10⁵, 10⁶ y el **límite λ → ∞**, que es w = ĝ_e (pendiente de la etapa, sin covarianza ni protección frente a molestos; esa falta de protección la penaliza la propia puntuación). Con el límite incluido, la familia es cerrada: un λ en el extremo es el óptimo de la familia, no un corte de la rejilla. **Regla de parada:** no hay más cambios del lector; CTRL se evalúa tal cual con la regla de arriba.
- *Precisión numérica:* la prueba sintética de la resolución dual da errores relativos ≤ 10⁻⁴ salvo con λ = 10⁻⁵ y D = 2000 (2,9 %). Un w aproximado sigue dando una cota válida (se evalúa en B), así que solo afecta a lo óptimo del lector, y ese λ no se ha elegido en ninguna prueba.