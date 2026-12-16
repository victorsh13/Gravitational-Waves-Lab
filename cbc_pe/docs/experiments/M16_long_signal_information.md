# M16 — Información en las señales largas: qué extrae la red y qué deja sin usar (pre-registro, etapa 1)

**Estado: PRE-REGISTRO, versión para commit (14-12-2026).** Redactado del 3 al 14-12-2026; criterios de §6 y §7 aceptados el 4-12; método de Fisher (§5.1) fijado el 11-12 con una fila ajena al conjunto de análisis; puerta D1 superada el 11-12 (§1.1). **No se ha calculado nada con las 56 filas de §4.1 ni con la red.** Este documento se commitea antes de cualquier cálculo de la etapa 1. Los puntos ambiguos que aparezcan al ejecutar se fijan como enmiendas numeradas (§14) antes de ver resultados.

Experimento M16. Ruta: `docs/experiments/M16_long_signal_information.md`.

---

## 0. Resumen

**De dónde partimos.**

- El análisis final de M13.11 (11-12) compara la red con la referencia bayesiana (PE). En señales largas (régimen D9–D10 de τ30) encuentra un margen relevante en la red primaria 4a-G3T, y los mismos veredictos en 5a y 5b:
  - χ_eff: R = 3,03 [2,32; 3,96], H = 0,43;
  - 𝓜: R = 10,7 [6,0; 26,9], H = 0,70.
- La PE ve la misma información en banda que la red (E0, cerrado; §1.2).
- Por tanto, hay información en X que la red no extrae.

**Qué pregunta este estudio, sin entrenar nada.** Si esa información no extraída se concentra en alguna de estas tres fuentes:

- el contenido por encima de 256 Hz (H-RES);
- la parte del inspiral anterior a los últimos 0,25 s (H-CTX);
- la coherencia de fase entre tramos de 0,25 s (H-COH);

o bien se reparte sin concentrarse, y en ese caso si la red memoriza las fuentes de entrenamiento (H-DATOS) o no (H-CAP).

**Cómo se mide.**

- Se compara la **información de Fisher de los datos** con la **información equivalente de la red congelada**, F_red = g²/v (pendiente al cuadrado entre varianza por ruido).
- Ambas se calculan en las mismas filas, con la señal completa y con la señal intervenida (sin una de las fuentes). El ruido se deja intacto.

**Para qué sirve.** El resultado elige **una sola** intervención de entrenamiento (etapa 2, con pre-registro propio) o cierra la línea.

**Coste.** Del orden de 1–2 h de CPU local y ~30 min de una GPU de la VM. No hay entrenamientos.

---

## 1. Antecedentes (verificados)

### 1.1. M13.11, análisis final (11-12; 56 / 57 / 56 filas; 419747 excluida)

- **Gate de cobertura:** PASA.
- **Red primaria 4a-G3T, régimen largo:**

  | etiqueta | R | H | veredicto |
  |---|---|---|---|
  | 𝓜 | 10,7 [6,0; 26,9] | 0,70 [0,59; 0,81] | MARGEN RELEVANTE |
  | χ_eff | 3,03 [2,32; 3,96] | 0,43 [0,34; 0,50] | MARGEN RELEVANTE |

- **R emparejado (largo):** 𝓜 2,71 [1,52; 7,03]; χ_eff 3,36 [1,92; 5,72]. Los dos excluyen 1.
- **Σ_ii / Var_post** (𝓜, largo): ≈ 4,3–4,9.
- **Régimen corto:** sin margen en 𝓜 (R 0,635 [0,49; 0,85]); a masa alta la red está en el límite (A2 final: con M_tot ≥ 150, 5a = media posterior fila a fila).
- **Régimen medio:** no concluyente.
- **M14.5a (5a, red primaria de M16) y M14.5b:** los mismos veredictos que 4a-G3T en el régimen largo (MARGEN RELEVANTE en 𝓜 y en χ_eff); solo difieren en χ_eff corto (no concluyente). R emparejado de 𝓜 largo: 5a 1,43 [0,75; 3,79] (incluye 1), 5b 1,81 [1,25; 4,01]. Σ_ii/Var_post de 𝓜 largo: 4,9 (5a), 4,3 (5b).
- **Puerta D1: PASA** (11-12): el régimen largo mantiene «MARGEN RELEVANTE» en 𝓜 y en χ_eff para 4a-G3T y para 5a (texto «Lectura» del análisis final, §B). Matiz: para 5a, el R emparejado de 𝓜 largo no excluye 1; el margen de 5a en 𝓜 lo vuelve a medir G-MARGEN (e de §5.2).
- (Intermedio del 3-12, 39 / 40 / 39 filas: 𝓜 largo R 11,3, χ_eff largo R 3,04; mismos veredictos.)

### 1.2. Paridad de información entre la PE y X (E0, cerrado el 3-12; lectura de código por CC)

- **Qué datos usa la PE.** 8 s de strain coloreado, centrados en la ventana de 4 s de la red (la ventana más 2 s por cada lado), con una ventana Tukey de rampas de 0,5 s. Banda dura de 30 a 1024 Hz y la misma PSD (`psd_proc`) que X. Fuentes: `m13_11_build_rom_rows.py` (`rom_row`), `m13_11_run_pe.py:421-452`.
- **Por qué los 2 s extra no añaden información en banda:**
  - Fuera de la ventana solo hay inspiral de 15–30 Hz, y la PE lo excluye con su f_low de 30 Hz.
  - La señal de ≥ 30 Hz anterior a la ventana solo aparece en filas truncadas (0,95 % de D10), que están excluidas del primario (`M13_11:62`, `:65`).
  - X conserva ≈ 99,8 % del SNR² dentro de la ventana.
- **Qué hace la PE con los parámetros extrínsecos:**
  - marginaliza la fase, la distancia (prior p(d) ∝ 1/d²), t_c (U[±0,1 s]), el cielo y la polarización;
  - muestrea 𝓜, q, χ1z, χ2z e inclinación.
- **Diferencias de procesado que no quitan información** (argumento estándar; lo cuantifica E0b, §5.1):
  - El FIR paso banda de X actúa igual sobre la señal y el ruido, así que no cambia el SNR por frecuencia.
  - El z-score elimina solo el nivel absoluto.
  - El truncado del espectro inverso a 16 s cambia algo el blanqueado.
- **Conclusión:** en las filas del primario, la PE no tiene más información en banda que X. El margen es información presente en X que la red no extrae.

### 1.3. Arquitectura de 5a (verificada por CC contra `network.py`)

| etapa | salida | stride acumulado | periodo | Nyquist por canal | campo receptivo | valores/s |
|---|---|---|---|---|---|---|
| entrada | 3 × 16384 | 1 | 0,244 ms | 2048 Hz | — | 12 288 |
| block1–block3 (conv k16 s2, GroupNorm, LeakyReLU 0,01) | 64 × 2049 | 8 | 1,95 ms | **256 Hz** | 106 muestras | 32 768 |
| 3 bloques residuales k7, d = 1, 2, 4 | 64 × 2049 | 8 | 1,95 ms | 256 Hz | **778 muestras = 0,190 s** | 32 768 |
| proyección 1×1 | 128 × 2049 | 8 | 1,95 ms | 256 Hz | 0,190 s | 65 536 |
| AvgPool(8) | **256 tokens** | 64 | **15,6 ms** | 32 Hz | 834 muestras = 0,204 s | **8 192** |
| transformer (2 capas, 4 cabezas, d = 128, CLS, posición sinusoidal) | 128 | — | — | — | toda la ventana | — |

- Hasta la proyección no hay cuello de botella dimensional: un mapa lineal podría conservar toda la fase.
- El AvgPool(8) sí lo es: 8 192 valores/s frente a los 12 288 de la entrada.
- 5a tiene 501 913 parámetros.

### 1.4. Lo ya probado

| prueba | resultado | lectura |
|---|---|---|
| M13.4a (transformer sobre tokens) | HIP-CONTEXTO apoyada para χ_eff en τ largo: −2,1 % [−3,2; −0,9] con aumentación | El contexto largo ayuda algo |
| M13.8 (descomposición entre semillas) | χ_eff D10: ensemble ∞ −6,0 % [5,5; 6,5]; 88 % del MSE común a las semillas | La varianza entre semillas no explica un H de 0,43 |
| M14.0 (4b, resolución completa al principio, frente a 4a) | χ_eff D8–D10 −3,42 % [−4,59; −2,16], D10 −4,57 %; umbral de relevancia 9,47 % | Mejora resuelta pero no relevante. El MSE de 4b en D10 iguala al ensemble ∞ de 4a: compatible con reducir varianza (hipótesis) |
| M13.4c con stride 1 | OOM con lote 256 | Sin dato |
| M14.2 (banco aprendible K = 32) y 5b | sin mejora resuelta | — |
| M14.6 (sondas con hasta 512 plantillas aleatorias del prior) | ΔR² ≈ 0 en D8–D10 | Cota inferior. Las plantillas vecinas difieren en 𝓜 del orden de un porcentaje (decenas de radianes de fase con 20–300 ciclos), así que no resuelven la fase fina (hipótesis con cálculo) |
| M13.10 (curva de aprendizaje) | sin ejecutar | Sin dato sobre los datos: por eso existe E3 |

### 1.5. Régimen largo (verificado: `selection.json` y cálculo independiente coinciden)

- **Largo = D9–D10 = τ30 ≥ 0,4535 s**, con τ30 newtoniano desde 30 Hz y la 𝓜 verdadera. En masa: **𝓜 ≤ 21,34 M☉** (sistema del detector).
- D10 empieza en τ30 ≥ 0,7069 s, es decir 𝓜 ≤ 16,35 M☉.
- Train: 79 372 fuentes en D9–D10 (19,84 %) y 40 160 en D10 (10,04 %).
- Ciclos en banda (orden de magnitud): unas 20 cerca del borde de D9 y más de 100 a 𝓜 ≈ 8.

---

## 2. La pregunta y por qué tiene esta forma

### 2.1. Lo que **no** es certificable

La pregunta «¿qué factor de la arquitectura (resolución, contexto o capacidad) causa la pérdida?» no se puede certificar reentrenando una variante por factor:

1. **Ruido de semilla.** Con una semilla por modelo, el ruido es de 3,55 / 4,73 % (𝓜 / χ_eff) en D8–D10, y el umbral de relevancia de M14.0 es 7,10 / 9,47 %. No se distinguen mejoras menores de ~10 %.
2. **R no tiene resolución para esto.** Con las filas de M13.11, R en 𝓜 larga tiene un IC que abarca un factor 8. Una mejora del 15 % de RMSE queda dentro del IC.
3. **Los factores están confundidos.** Quitar un stride cambia a la vez la resolución, el campo receptivo en muestras, la memoria y el tamaño de lote.
4. **Asimetría.** Una variante que no mejora no refuta su hipótesis: puede haber fallado la optimización.
5. **No se puede localizar «la capa» donde se pierde la información** a un coste razonable. Haría falta estimar información en espacios de 10⁴–10⁵ dimensiones.

### 2.2. Objetivos decisionales (sí certificables)

- **O1 (hecho).** La PE y X contienen la misma información en banda (§1.2).
- **O2.** ¿Qué fracción e de la información disponible en X extrae la red congelada en las señales largas? ¿Es lo bastante baja para justificar invertir?
- **O3.** ¿Usa la red cada fuente S (alta frecuencia, inspiral temprano, coherencia) en la misma proporción en que la contienen los datos?
- **O4.** ¿Memoriza la red las fuentes de train del régimen largo?

---

## 3. Hipótesis y predicciones

| id | mecanismo (hipótesis) | predicción medible |
|---|---|---|
| H-RES | Los filtros aprendidos con stride, seguidos de GroupNorm y LeakyReLU, destruyen la fase por encima de ~256 Hz (Nyquist por canal tras block3) | u_AF256 ≈ 0 con φ_datos(AF256) ≥ 0,2 |
| H-CTX | La red no usa el inspiral anterior a ~0,25 s de la fusión (≈ campo receptivo de un token) | u_TEMP0,25 ≈ 0 con φ_datos ≥ 0,2 |
| H-COH | La red usa todo el inspiral, pero de forma incoherente: rasgos de energía o de traza tiempo-frecuencia, sin fase relativa entre tramos de más de ~0,25 s | u_COH0,25 ≈ 0 con φ_datos ≥ 0,2 |
| H-DATOS | 79 372 fuentes no bastan: la red memoriza las señales de train | G_fuente ≤ 0,85 (E3) |
| H-CAP | Capacidad u optimización insuficientes | Todas las u_S ≈ 1, e baja y G_fuente ≥ 0,95 |

Las hipótesis no son excluyentes. Las magnitudes u_S, φ_datos, e y G_fuente se definen en §5 y §8.

---

## 4. Material

### 4.1. Filas

- **56 filas: el régimen largo del banco final de M13.11**, exactamente las que usa su análisis final. Se generan con `scripts/m16/m16_export_rows.py`, que reproduce la lógica del notebook de M13.11 (`bank_rows` de la enmienda 9, sin las filas del test de la enmienda 5, sin `sampler_missed_mode` no resuelto, sin `is_truncated`, solo primarias con `relbin_ok`).
  - Fichero: `<data_root>/results/M16/rows_long.txt`; sha256 `4c03b7e13d96cf22a7b341b3ba276a6f8423d4ca32106003ed26e99a21f2d829`.
  - τ30 de 0,4566 a 3,091 s; 26 filas en D9 y 30 en D10; 25 claves de PSD distintas; ninguna fila excluida ni con la PE repetida.
- **La fila 414223, usada para desarrollar y fijar el método (§5.1), no pertenece a estas 56** (es del test de la enmienda 5 de M13.11). Ningún umbral ni elección de método se ha tomado mirando las filas de análisis.
- Una fila cuya señal central o alguna derivada de Fisher no se pueda generar se excluye y se informa del motivo. Un punto perturbado que no se pueda generar se trata como fuera del soporte (diferencia lateral).
- Subconjuntos descriptivos: D9 (0,4535 ≤ τ30 < 0,7069 s) y D10 (τ30 ≥ 0,7069 s).
- Los parámetros θ de cada fila son los verdaderos, leídos de los metadatos de las filas de M13.11 (`rows.jsonl`, `param_*`), incluido el tiempo geocéntrico de coalescencia.

### 4.2. Redes

- **Primaria:** 5a, `M14_5a_4a_G3T_fullcov_s123`.
- **Secundarias (descriptivas):**
  - 4a-G3T, `M13_13_4aG3T_s123`;
  - 5b, `M14_5b_4a_G3T_tbank_fullcov_s123`.
- Se usa solo μ, convertido a unidades físicas con `y_mean` e `y_std` del checkpoint. Σ se guarda para usos descriptivos.

### 4.3. Señal

- Cadena S15 de G3T (`m13_13_build_g3t.s15_strains`, `edge_taper`) y procesado lineal sin z-score (`process_clean`), con el bloque de PSD de la fila. Se denota L(s): señal procesada, 3 × 16384, en float32.
- **Supuesto:** la PE usó señales ROM; la red ve S15 (estas señales) y Fisher se calcula con el ROM (§5.1). En el régimen largo, G-NET mostró diferencias de < 0,7 % en el RMSE de la red. Se supone que la información de Fisher es la misma con las dos (desajuste ~10⁻³; en la fila 414223, solapamiento 0,999993). Por fila se comprueba que el ROM central y el S15 central son equivalentes por el criterio de Lindblom (‖Δ‖ < 1 tras ajustar tiempo y fase); la fila que no lo cumpla se excluye y se informa. G-FISHER (§6) lo comprueba indirectamente.

### 4.4. Ruido

- **Realizaciones nuevas** de ruido procesado L(n) para el bloque de PSD de cada fila. Se generan con la cadena de `generate_m13_6_clean.py`, modo `noise_bank` (pasos documentados en `:300-347`), con una **sal nueva**, sin tocar el banco existente.
- **K = 256 realizaciones por clave** de PSD de las 56 filas (25 claves). Se guardan en float16, como en el entrenamiento.
- **Semillas:**
  - ruido de val: `SeedSequence([hash(clave), 160301, k])`;
  - ruido de train de E3: `SeedSequence([hash(clave), 160302, k])`;
  - fases de COH: `SeedSequence([índice de fila, 160303, j])`.
- **Coste:** los logs del banco dan 13,6–14,2 s por clave con 64 realizaciones (suponiendo el `--bank-k` por defecto, 64), es decir ≈ 0,22 s por realización.

### 4.5. Composición de la entrada de la red

X = z-score(T_S L(s) + L(n)), por fila y detector, sobre los 16384 puntos:

- (x − media)/(desviación típica poblacional + 10⁻⁶);
- en float32 y en la GPU, con la misma aritmética que `augment_on_gpu` (`train_m13_3.py:259-268`);
- sin `sign_flip` ni `time_reverse`, porque el ruido ya es nuevo.

Esta composición es exacta: X de val = z-score(L(s) + L(n)) con error ≤ 1,2·10⁻⁷ (M13.6).

---

## 5. Definiciones

### 5.1. Información de Fisher de los datos

**Parámetros (11):**

θ = (ln 𝓜, q, χ1z, χ2z, cos ι, ψ, α, sen δ_c, t_c, φ_c, ln d)

- 𝓜 y q = m2/m1 ≤ 1 definen las masas (q y no η, cambiado el 4-12: con η, la relación m1/M = (1 + √(1 − 4η))/2 no es derivable en masas iguales, así que la derivada de la forma de onda y el jacobiano de χ_eff divergen como 1/√(1 − 4η), ya ~9 veces a q = 0,8. Con q todo es regular, y además q es el parámetro que muestrea la PE); χ1z y χ2z son los espines alineados; ι es la inclinación; ψ la polarización.
- α y δ_c son la ascensión recta y la declinación; t_c y φ_c el tiempo y la fase de coalescencia; d la distancia.

**Derivadas:**

- **Forma de onda de Fisher: SEOBNRv4_ROM derivado en el dominio de la frecuencia («rom_fd»; fijado el 11-12, antes de calcular nada con la red).** La red sigue viendo S15 (§4.3); Fisher se calcula con el ROM, que es la forma de onda de la PE.
  - **Por qué no S15 en el tiempo** (diagnóstico de la fila 414223, 4-12): S15 fija la fase en 15 Hz y hay ~490 ciclos hasta la fusión, así que cualquier paso de c σ_post gira la fase ≈ 5 100 × (paso relativo) rad y la diferencia finita es muy no lineal. Con S15 la información marginal variaba hasta 17 veces con el paso, sin meseta, con realineado propio, con alineado central y con ajuste por máximo solapamiento.
  - **Equivalencia ROM–S15 en esa fila:** solapamiento 0,999993; cociente de SNR 1,0002; diferencia tras ajustar tiempo y fase ‖Δ‖ = 0,58 < 1 en unidades de ruido (criterio de Lindblom).
  - **Convergencia con rom_fd en esa fila:** información marginal de F_X con c = 10⁻⁴ / 3·10⁻⁴ / 10⁻³ → 𝓜 7 521,4 / 7 521,7 / 7 525,6 y χ_eff 181,06 / 181,06 / 181,05 (meseta según la regla de 3 pasos dentro de ±5 %; dentro del 0,06 %); F_PE igual. La no linealidad empieza en c ≈ 10⁻².
- **Intrínsecas** (ln 𝓜, q, χ1z, χ2z): diferencias centradas de (h̃₊, h̃×) del ROM en frecuencia, regenerando la forma de onda.
  - **Paso h = 3·10⁻⁴ × σ_post** del parámetro (centro de la meseta); comprobación G-FD con h/2.
  - Si θ ± h sale del soporte (|χ| > 1, q > 1, componente < 5 M☉), se usa el esquema lateral de segundo orden (−3f₀ + 4f₁ − f₂)/(2h), con los puntos θ, θ ± h y θ ± 2h.
  - **Para F_X:** cada derivada se lleva al tiempo (IFFT en una malla larga, potencia de 2 ≥ duración desde 15 Hz + 8 s) y se coloca con el mismo desplazamiento fijo de tiempo y fase que la cadena de M13.11 aplica al ROM central (sin ajustar nada por punto); después, la misma cadena lineal que las señales: recorte al segmento de procesado, `edge_taper`, proyección y `process_clean`.
  - **Para F_PE:** las derivadas se calculan directamente en la malla de frecuencias de la PE (Δf = 1/8 Hz), sin pasar por el tiempo.
  - (Redondeo del inyector: comprobado el 4-12 que ε = 0, porque la proyección de LAL interpola la fracción de muestra.)
- **Extrínsecas:** sobre la señal central del ROM, sin generar formas de onda nuevas. En F_X:
  - α, δ_c y ψ: reproyectando (h₊, h×) con `DETECTOR_PROJECTOR.project` (pycbc `project_wave`, método `lal`, que interpola en el instante retardado; precisión inferior a una muestra).
  - t_c: desplazando h₊ y h× ± 10⁻⁴ s por FFT, sin mover la época, y reproyectando (desplazar el tiempo geocéntrico se perdería en el redondeo del inyector).
  - φ_c: rotando (h₊, h×) un ángulo 2Δφ (modo 22, espines alineados). (incorrecto: ver enmienda 2)
  - ι: reescalando h₊ por (1 + cos²ι) y h× por cos ι. Si |cos ι| < 0,05, se regenera.
  - ln d: la derivada es −s.
  - En F_PE, analíticas en frecuencia: t_c → −2πif h̃_d; φ_c → rotación de (h̃₊, h̃×); ln d → −h̃_d; ψ, α, sen δ_c y cos ι por diferencias centradas (paso 10⁻⁴) de los patrones de antena, el retardo y los factores (2,2) de la inclinación. (incorrecto: ver enmienda 2)

**Dos versiones de la matriz:**

- **F_PE**, la que ve la PE: plantilla en frecuencia (como la verosimilitud de la PE), banda dura de 30 a 1024 Hz y PSD `psd_proc` a Δf = 1/8 Hz.

  I_ab = 4 Δf Σ_{30 ≤ f ≤ 1024} Re[∂_a s̃(f) ∂_b s̃(f)*] / S(f), sumada sobre los 3 detectores.

- **F_X**, la que ve la red: L(s) en la ventana de 4 s, con transformada discreta ŝ_k.

  I_ab = Σ_det Σ_{0 < k < N/2} 2 Re[∂_a ŝ_k ∂_b ŝ_k*] / P_k

  P_k = E|n̂_k|² se estima con las 256 realizaciones de L(n) de la clave de la fila (media de periodogramas en la misma ventana de 4 s).

  **Por qué la fórmula:** para ruido gaussiano estacionario, la parte real y la imaginaria de cada bin tienen varianza P_k/2, así que la información del bin es 2|∂ŝ_k|²/P_k.

**Regularización por el prior.** A la matriz se le suma la Fisher de un prior gaussiano con la varianza del prior real en los parámetros acotados:

| parámetro | prior | varianza |
|---|---|---|
| χ1z, χ2z | U[−1, 1] | 1/3 |
| cos ι | U[−1, 1] | 1/3 |
| sen δ_c | U[−1, 1] | 1/3 |
| α | uniforme en [0, 2π) | π²/3 |
| φ_c | uniforme en [0, 2π) | π²/3 |
| ψ | uniforme en [0, π) | π²/12 |
| t_c | U[±0,1 s] | 0,1²/3 |
| q | la del prior de G3T restringido al rango de 𝓜 del régimen largo (calculada con muestras del prior) | — |

Sin esto, los parámetros mal medidos (la diferencia de espines χ_a, q cerca de 1) tendrían anchuras gaussianas mayores que su soporte, y la información marginal saldría infraestimada.

**Información marginal de una etiqueta e ∈ {𝓜, χ_eff}:**

I_marg,e = 1 / (J_e Σ_F J_eᵀ), con Σ_F = (I + I_prior)⁻¹

- Para 𝓜: J = 𝓜 en la componente de ln 𝓜.
- Para χ_eff = (χ1z + q χ2z)/(1 + q): J = (∂/∂q, ∂/∂χ1z, ∂/∂χ2z) = ((χ2z − χ1z)/(1 + q)², 1/(1 + q), q/(1 + q)).
- Así χ_eff queda marginalizada sobre la diferencia de espines y sobre q.

**Condicionamiento.** Las entradas de la matriz tienen escalas muy distintas: la de t_c, en s⁻², es de orden (2π f × SNR)² ~ 10⁸ o más, y la de cos ι es de orden SNR². Por eso el número de condición se calcula, y el sistema se resuelve, sobre la matriz reescalada A = D^{−1/2} M D^{−1/2}, con D = diag(M) y M = I + I_prior. Las varianzas marginales no cambian con el reescalado. Si cond(A) > 10¹² o A no es definida positiva, se usa en toda la fila el conjunto reducido sin α, δ_c y ψ, y se informa.

**E0b (descriptivo).** Cociente I_marg(F_X) / I_marg(F_PE) por fila y etiqueta. Se espera ≈ 1. Si la mediana es < 0,8, se informa que parte del margen frente a la PE se debe al procesado de X y no a la red. La eficiencia de la red (§5.2) se mide siempre frente a F_X.

### 5.2. Información equivalente de la red

**Definiciones.** Para la etiqueta e, sea T(x) la μ̂_e de la red. Para una fila y unos parámetros θ:

- m(θ) = E_n[T] es la media sobre realizaciones de ruido;
- v(θ) = Var_n[T] es la varianza por ruido;
- g = ∂m/∂θ_e es la pendiente local, con el resto de parámetros fijos (para 𝓜, con q fijo; para χ_eff, con las masas fijas).

**Estimación con ruido emparejado.**

- Para cada fila hay 256 realizaciones n_j, y en cada una se evalúa la red en θ, θ + δ y θ − δ **con el mismo ruido**.
- g = media_j [T(θ + δ, n_j) − T(θ − δ, n_j)] / (2δ)
- v = varianza muestral (ddof = 1) de T(θ, n_j)
- **Perturbaciones:**
  - 𝓜 ± δ con q, espines y extrínsecos fijos.
  - χ_eff ± δ desplazando χ1z y χ2z en δ los dos (así χ_eff cambia exactamente en δ y χ_a no cambia).
  - Si un punto sale del soporte, se usa una diferencia lateral.
  - Todos los puntos perturbados se alinean al redondeo ε del punto central (el mismo desplazamiento sub-muestra que en Fisher, §5.1). Así θ + δ y θ − δ difieren solo en el parámetro intrínseco y no en un desplazamiento temporal espurio de hasta media muestra. El desplazamiento resultante (≤ Δt/2) está dentro de la variabilidad de ε que ya tienen los datos de entrenamiento.
- **Dos escalas:** δ = 2σ_post (principal) y δ = 4σ_post (comprobación de linealidad, G-LIN). Se calculan las dos desde el principio en todas las condiciones.

**Información equivalente:** F_red = g²/v.

**Por qué es la cantidad adecuada.**

1. **No se ve afectada por la contracción hacia la media.** Tomemos un estimador bayesiano lineal-gaussiano con información J y varianza a priori P. Su pendiente es g = JP/(1 + JP) y su varianza v = g²/J, así que g²/v = J. La regresión a la media baja g y v a la vez, pero F_red sigue dando la información.
2. **Coincide con la PE en el caso ideal.** Para una media posterior con mucha información, g ≈ 1 y v ≈ Var_post, de modo que F_red ≈ I_marg.
3. **Tiene una cota.** Por la desigualdad de Cramér–Rao, cualquier estimador cumple g²/v ≤ I_ee (la información con los demás parámetros conocidos). Con la información marginal la cota es aproximada: supone que la red es casi invariante a los parámetros molestos. Por eso existe la puerta G-CRB (§6).

**Eficiencia de la red:** e = F_red / I_marg(F_X). Va de 0 a ~1 y es la fracción de la información de X que extrae la red. **La mejora máxima de RMSE** que cabría con la misma información es 1 − √e.

**Error de F_red por fila:** bootstrap sobre las realizaciones j (remuestreando las ternas emparejadas), 2000 réplicas.

### 5.3. Intervenciones T_S

**Reglas comunes:**

- Se aplican a L(s), por detector, antes de sumar el ruido.
- Son las mismas para todos los puntos de θ y para las derivadas de F_X (son operadores lineales, así que ∂(T_S s) = T_S ∂s).
- **Fusión por detector:** t_p,d es el tiempo de llegada de la coalescencia al detector d, t_c + Δt_d(α, δ_c), con el retardo geométrico de pycbc, convertido a índice de la ventana. (Cambiado el 4-12: el máximo de la envolvente del blanqueado se desplaza con la PSD. En la fila de prueba 414223, V1 quedaba 35 ms antes que H1, más que el retardo físico máximo de ~27 ms, y eso habría desalineado entre detectores los tramos de COH y TEMP.)

| S | definición | papel |
|---|---|---|
| completa | T = identidad | referencia |
| AF256 | rFFT de la ventana de 4 s × W(f): 1 hasta 240 Hz, cos² hasta 0 en 272 Hz, 0 por encima; transformada inversa (fase cero) | **primaria** |
| AF128 | ídem, con la transición en 120–136 Hz | secundaria |
| TEMP0,25 | multiplicar por w(t): 0 antes de t_p,d − 0,30 s, rampa coseno de 50 ms, 1 desde t_p,d − 0,25 s | **primaria**; todas las filas largas cumplen τ30 ≥ 0,4535 s |
| TEMP0,5 | ídem con 0,5 s | secundaria; solo filas con τ30 > 0,6 s |
| TEMP1 | ídem con 1 s | secundaria; solo filas con τ30 > 1,1 s |
| COH0,25 | tramos k = 0, 1, 2… delimitados por t_p,d − kL (L = 0,25 s); el tramo 0 incluye la fusión y lo posterior. Fase φ(t) = α_k en el tramo k, con α_0 = 0 y α_k ~ U[0, 2π) para k ≥ 1; transiciones lineales de 20 ms entre tramos (por el camino más corto en el círculo); la misma α_k en los 3 detectores. Señal: Re[A(t) e^{iφ(t)}], con A la señal analítica de L(s) | **primaria**; todas las filas largas tienen ≥ 2 tramos con señal |
| COH0,5 | ídem con L = 0,5 s | secundaria |

**Fases de COH en la red:** una realización de las α_k por cada realización de ruido j, la misma en θ y θ ± δ.

**Fases de COH en Fisher:** las α_k con k ≥ 1 se añaden como parámetros molestos (sin regularizar). Su derivada en α = 0 es Re[i A(t) w_k(t)], donde w_k es el peso del tramo k con sus transiciones. La información marginal resultante es la que tendría un estimador que no conoce la fase relativa entre tramos.

### 5.4. Uso relativo de cada fuente

- φ_datos(S) = 1 − I_marg(F_X; T_S) / I_marg(F_X; completa): fracción de información que pierden los datos al quitar S.
- φ_red(S) = 1 − F_red(T_S) / F_red(completa): fracción que pierde la red.
- **Agregado:** u_S = mediana_i φ_red,i / mediana_i φ_datos,i, sobre las filas en las que se aplica S. Se usa el cociente de medianas porque el cociente fila a fila es inestable cuando φ_datos es pequeño.
- **Interpretación:**
  - u_S ≈ 1: la red depende de S en la misma proporción que los datos.
  - u_S ≈ 0: la red no usa S.
- **Intervalos:** bootstrap en dos niveles (filas y, dentro de cada fila, realizaciones de ruido), 2000 réplicas.

---

## 6. Puertas de validez (fijadas antes de calcular)

Se evalúan en este orden. Si una puerta de parada falla, se informa y no se emiten veredictos.

| puerta | condición | si falla |
|---|---|---|
| **G-FD** | La Fisher marginal con h y con h/2 difiere < 2 % en al menos el 90 % de las filas | Se usa h/2 y se repite la comprobación con h/4 una vez. Si vuelve a fallar: **parar** |
| **G-FISHER** | Con F_PE, la mediana de √(1/I_marg) / σ_post está en [0,75; 1,33] para 𝓜 y para χ_eff, y al menos el 80 % de las filas está en [0,5; 2]. σ_post es la desviación típica de `posterior_chirp_mass` y `posterior_chi_eff` de cada `row_<index>.npz` | Fisher solo se usa de forma cualitativa; no hay veredictos de O3 (solo se describe φ_red); **parar** |
| E0b | Mediana de I_marg(F_X)/I_marg(F_PE) ≥ 0,8 por etiqueta | Solo se informa (§5.1) |
| **G-CRB** | Mediana de e (5a, señal completa, δ = 2σ_post) ≤ 1,2 por etiqueta | Falla el supuesto de invariancia a los parámetros molestos: **parar** |
| G-PREC | Error relativo de F_red (5a, completa, δ = 2σ_post) ≤ 35 % en al menos el 80 % de las filas | No se emiten veredictos de esa etiqueta |
| G-LIN | Mediana del cociente g(4σ)/g(2σ) en [0,8; 1,25] (5a, completa) | Un veredicto solo vale si coincide con δ = 2σ_post y con δ = 4σ_post |
| G-COH | Con la señal desordenada, el SNR por detector cambia < 1 %, y la diferencia relativa (L2) de la magnitud de la STFT (ventana de 62,5 ms) es ≤ 5 % fuera de ±20 ms de cada transición (mediana sobre filas) | No hay veredicto de COH |
| **G-MARGEN** | Mediana de e (5a, completa) ≤ 0,64 en 𝓜 o en χ_eff (mejora posible de RMSE ≥ 20 %) | No se invierte en arquitectura; se informa y se **cierra la línea** |

---

## 7. Veredictos de O3

**Celdas primarias:** {AF256, TEMP0,25, COH0,25} × {𝓜, χ_eff}, para 5a = **6 celdas**.

**Nivel de los intervalos:** 99,17 % (Bonferroni sobre 6).

**Requisito previo de cada celda:** φ_datos(S) ≥ 0,2. Si no se cumple, el veredicto es «S irrelevante para el margen».

| veredicto | criterio |
|---|---|
| **S no aprovechada** | u_S ≤ 0,33 y cota superior < 0,5 |
| **S aprovechada** | u_S ≥ 0,67 y cota inferior > 0,5 |
| no concluyente | resto |

**Asimetría de interpretación.** Las señales intervenidas están algo fuera de la distribución de entrenamiento. Eso tiende a degradar la salida de la red y a inflar φ_red. Por tanto «no aprovechada» es robusta (el sesgo va en contra de ella) y «aprovechada» es más débil.

**Secundarias (descriptivas, sin veredicto):**

- AF128, TEMP0,5, TEMP1 y COH0,5;
- las redes 4a-G3T y 5b;
- los subconjuntos D9 y D10;
- e por fila frente a τ30, SNR y q;
- e frente a 1/R por fila (consistencia con M13.11).

---

## 8. E3: ¿memoriza la red las fuentes del régimen largo? (O4)

**Muestras:**

- **Train:** 10 000 filas de D9–D10 de train, escogidas al azar con la semilla 160304. Cada una es `X_clean_train` más una realización nueva de ruido de su clave (16 por clave de train, sal 160302, asignadas al azar), compuesta como en §4.5.
- **Val:** todas las filas de D9–D10 de `X_val` (≈ 8 000), tal cual.
- **Control:** lo mismo para D5–D6 (régimen medio, donde la red está cerca de la PE).

**Métrica:** G_fuente = MSE_train / MSE_val, por etiqueta, en unidades físicas, con la red 5a. Intervalos por bootstrap sobre filas (2000 réplicas, 95 %).

**Validez:** el cociente de control (D5–D6) debe estar en [0,9; 1,1]. Si no, no hay veredicto.

| veredicto | criterio |
|---|---|
| limitada por datos | G_fuente ≤ 0,85 y cota superior < 0,9 |
| no memoriza | G_fuente ≥ 0,95 y cota inferior > 0,9 |
| no concluyente | resto |

**Qué puede y qué no puede concluir.** Puede concluir si más fuentes del mismo tipo tienen recorrido. No puede concluir cuántas harían falta: eso lo daría la curva de aprendizaje (M13.10).

---

## 9. Decisión hacia la etapa 2 (con pre-registro propio)

Se toma una sola intervención, frente a 5a-c32, con la regla siguiente:

| resultado de la etapa 1 | palanca | variante única |
|---|---|---|
| Falla G-FISHER, G-CRB o G-MARGEN | — | ninguna; se cierra la línea de arquitectura |
| AF256 no aprovechada | resolución | 5a con el submuestreo retrasado (stride 1 en block1–block3, AvgPool ajustado para mantener 256 tokens), con checkpointing de gradiente |
| TEMP0,25 no aprovechada | contexto | 5a con campo receptivo largo a resolución fina (dilataciones hasta un campo receptivo de ~0,5–1 s) |
| COH0,25 no aprovechada (y TEMP0,25 no es «no aprovechada») | coherencia | 5a con tokens más finos (AvgPool de 8 a 2) o un agregador que conserve la fase; se elige una de las dos en el pre-registro de la etapa 2 |
| todo aprovechado o no concluyente, e baja, limitada por datos | datos | más fuentes del régimen largo con **pesos de importancia que dejan el prior efectivo igual** (lección de M15) |
| todo aprovechado, e baja, no memoriza | capacidad | 5a con el doble de canales |
| varias fuentes no aprovechadas | — | la de menor u_S y mayor φ_datos; una sola |

**Regla de aplicación, sin ambigüedad (en este orden):**

1. Si falla G-FD (tras su reintento), G-FISHER o G-CRB: ninguna variante; se cierra la línea de arquitectura. Si falla G-MARGEN: ninguna variante; no se invierte en arquitectura.
2. Una fuente S ∈ {AF256, TEMP0,25, COH0,25} cuenta como «no aprovechada» si lo es en al menos una etiqueta (𝓜 o χ_eff), tras aplicar las consecuencias de las puertas (§6, §7).
3. Si hay exactamente una fuente no aprovechada, su palanca. Excepción: COH0,25 solo lleva a «coherencia» si TEMP0,25 no es también «no aprovechada»; si lo son las dos, se aplica el punto 4.
4. Si hay varias, se elige la de menor u_S (el menor valor entre las etiquetas en que es «no aprovechada»); empate: mayor φ_datos.
5. Si no hay ninguna fuente no aprovechada, decide E3: «limitada por datos» → datos; «no memoriza» → capacidad, solo si las 6 celdas primarias son «aprovechada» o «irrelevante» (ninguna «no concluyente»). En cualquier otro caso: sin palanca determinada; se informa y no hay etapa 2 sin un pre-registro nuevo.

**Criterios de la etapa 2** (los fija su propio pre-registro):

- **Éxito:** reducción de RMSE en D9–D10 de val (emparejada) ≥ máx(10 %; 2 × ruido de semilla) en 𝓜 o en χ_eff, con cota superior del IC < −5 %.
- **No inferioridad:** ≤ +2 % en el resto de regímenes.
- **Comprobación del mecanismo:** repetir E2 sobre la variante y que la u_S objetivo suba a ≥ 0,67. Sin esa subida, una mejora no se atribuye a la palanca.

---

## 10. Reglas de parada

1. La etapa 1 se ejecuta **una vez**, con todas las condiciones de este documento. Cualquier condición nueva requiere un pre-registro nuevo.
2. Si falla G-FD (tras el único reintento), G-FISHER, G-CRB o G-MARGEN, se informa y se para.
3. La etapa 2 tiene una sola variante. Si falla el criterio de éxito o el de mecanismo, la palanca queda «no demostrada» y no se prueba otra variante de la misma palanca sin evidencia nueva.

---

## 11. Qué puede y qué no puede concluir

**Puede concluir:**

- Qué fracción de la información de X extrae 5a en las señales largas (O2).
- Si 5a deja sin usar alguna de las tres fuentes definidas (O3).
- Si 5a memoriza las fuentes del régimen largo (O4).
- Una elección de palanca justificada por un mecanismo medido.

**No puede concluir:**

- Que una arquitectura que use la fuente S sea entrenable con estos datos (que algo sea representable no implica que se pueda aprender).
- Que una fuente «aprovechada» se use con eficiencia.
- En qué capa se pierde la información: la relación entre S y la arquitectura (§3) es un argumento, no una medida.
- Nada fuera del régimen largo, ni para redes que no sean 4a-G3T, 5a y 5b.
- Nada sobre los datos reales.
- Más allá de la aproximación gaussiana local de Fisher, que acotan G-FD y G-FISHER.

---

## 12. Coste y recursos

| parte | dónde | coste estimado |
|---|---|---|
| Formas de onda: por fila, 1 central + 8 para la red (𝓜 y χ_eff a ±2σ y ±4σ) + 16 para Fisher (4 parámetros × ±h y ±h/2); unas 1 400 en total, más el procesado | CPU local | ~15–30 min (referencia: 0,69 s por fila completa de G3; las de masa baja tardan más) |
| Ruido de val: 25 claves × 256 | CPU local | 6 400 × 0,22 s ≈ 23 min (1 proceso) |
| Ruido de train (E3): ~200 claves × 16 | CPU local | ~3 200 × 0,22 s ≈ 12 min |
| F_PE, F_X, E0b y G-COH | CPU local | minutos |
| Inferencia E2: 56 filas × 9 puntos de θ × 8 condiciones × 256 ruidos ≈ 1,03·10⁶ entradas por red, × 3 redes | VM, **1 GPU** | ~9 min por red, ~30 min en total (estimación: unas 2 000 entradas/s) |
| Inferencia E3: ~26 000 entradas | VM, 1 GPU | < 1 min |
| Disco | local y VM | señales ~0,8 GB (float32) + ruido ~1,0 GB (float16) ≈ 1,8 GB; se borran de la VM al terminar |
| Memoria local | — | ~1 GB por proceso |

**Sin entrenamientos.** La VM es compartida: se usa una sola GPU y se avisa a quien la esté usando.

---

## 13. Implementación prevista y calendario

**Scripts** (en `scripts/m16/`, commiteados con este documento; ninguno modifica experimentos cerrados):

1. `m16_common.py`: intervenciones, fases de COH y z-score (compatible con la VM: Python 3.9, numpy 1.23).
2. `m16_export_rows.py`: lista de las 56 filas (§4.1).
3. `m16_make_signals.py` (local): por fila, L(s) S15 en θ y en los 9 puntos, con las condiciones de §5.3; derivadas de Fisher por rom_fd (§5.1); G-COH.
4. `m16_rom_fd.py` (local): piezas del método rom_fd.
5. `m16_make_noise.py` (local): selección de E3 (`select-e3`) y ruido nuevo por clave con K y sal como argumentos.
6. `m16_fisher.py` (local): F_PE, F_X, I_marg, E0b, G-FD, G-FISHER y la comprobación de Lindblom por fila.
7. `m16_pack_net_inputs.py` (local): empaqueta lo que necesita la red.
8. `m16_infer_composed.py` (VM, PyTorch 1.9.1): compone X en la GPU (§4.5) y guarda μ (modos e2 y e3).
9. `m16_fd_diagnostic.py`: diagnóstico de las derivadas con la fila 414223 (registro del método; no forma parte de la ejecución).
10. `notebooks/m16/M16_analysis.ipynb`: puertas, veredictos, decisión (§9) y descriptivos.
11. `scripts/m14/predict_events_npz.py`: solo se extraen `load_model` y `load_label_scaler` de `main()`, sin cambiar su comportamiento.

**Salidas:** `<data_root>/results/M16/`, con hashes de las entradas en cada manifest.

**Calendario:**

1. Puerta D1: **PASA** (11-12; §1.1).
2. Commit de este documento, los scripts y el notebook (14-12).
3. Ejecución, con autorización: generación local (señales, ruido de val y de train, Fisher), empaquetado, inferencia en la VM con una GPU, análisis con el notebook.

---

## 14. Enmiendas

**Enmienda 1 (14-12-2026, antes de cualquier resultado): combinación de E3 entre etiquetas en §9, punto 5.** E3 da un veredicto por etiqueta (𝓜, χ_eff). Se elige «datos» si al menos una etiqueta es «limitada por datos» y ninguna es «no memoriza»; «capacidad» si las dos son «no memoriza» y las 6 celdas primarias son «aprovechada» o «irrelevante»; en cualquier otro caso, sin palanca determinada. Motivo: coherencia con el punto 2 (una fuente cuenta si lo es en al menos una etiqueta) y con que «datos» actúa sobre las dos etiquetas a la vez; «capacidad», más cara y especulativa, exige evidencia en las dos. «e baja» en la tabla equivale a haber pasado G-MARGEN (punto 1).

**Enmienda 2 (14-12-2026, antes de cualquier resultado): derivada respecto a φ_c.** Al ejecutar la generación de señales, 28 de las 56 filas se excluyeron en la calibración del signo de la rotación. La causa es un error en §5.1: «rotar (h₊, h×) un ángulo 2Δφ» mezcla las dos polarizaciones y equivale a rotar la base de polarización (como ψ), no a cambiar φ_c; solo coincide si |cos ι| = 1. Para el modo (2,2) con espines alineados, un cambio de φ_c multiplica las frecuencias positivas de h₊ y de h× por separado por el mismo factor e^{iα}: la derivada es −2H[h] por polarización en el tiempo (H, transformada de Hilbert) y 2i·h̃ en frecuencia (el signo no afecta a las marginales). Se corrige, se elimina la calibración del signo, se añade la comprobación de ortogonalidad entre ∂s/∂φ_c y s, y se regeneran las 56 filas. No cambia ningún criterio. La elección del paso intrínseco (meseta con la fila 414223) no depende de esta derivada; los cocientes σ_Fisher/σ_post de esa fila (0,80 / 1,70) se calcularon con la derivada errónea y no se usan.

---

## Anexo A (informativo, no forma parte del pre-registro): historia de la implementación, 4–14-12-2026

- Scripts escritos y probados con la fila 414223 (τ30 = 3,27 s): `m16_common.py`, `m16_make_signals.py` (ancla = llegada física por detector; ε de redondeo = 0, porque LAL interpola), `m16_make_noise.py` (selección E3: 10 000 / 10 000 / 8 000 / 8 000 filas, 200 claves de train; ruido de val de la clave M116_RB_00256 sin componente común) y `m16_fisher.py` (paridad SNR PE 18,96 / X 18,87; E0b ≈ 1).
- **Problema abierto: las derivadas intrínsecas de Fisher no convergen** con S15 en el tiempo (G-FD 94 %). Diagnóstico (`m16_fd_diagnostic.py`): sin meseta con realineado propio, con alineado central ni con ajuste por máximo solapamiento (que no converge: valle tiempo–fase casi plano). Causa probable: con la fase fija en 15 Hz y ~490 ciclos, un paso de c σ_post gira la fase ≈ 5100 × (paso relativo) rad; la diferencia finita es muy no lineal.
- **Método en prueba: «rom_fd»**, derivadas de SEOBNRv4_ROM en el dominio de la frecuencia con pasos de 10⁻³–10⁻¹ σ_post, sin alineados. En esta fila, ROM y S15 tienen solapamiento 0,999993 y cociente de SNR 1,0002. Primera ejecución: el central de rom_fd difiere del de rom_match solo en una fase de 0,258 rad (misma norma); se corrige construyendo todas las derivadas sobre el central de rom_fd.
- **Resultado de rom_fd (4-12, fila 414223):** el central coincide con el de rom_match según el criterio de Lindblom (‖Δ‖ = 0,58 < 1 en unidades de ruido; norma igual a 5·10⁻⁶). Información marginal de F_X: c = 10⁻³ / 3·10⁻³ / 10⁻² → 𝓜 7 526 / 7 560 / 7 998; χ_eff 181,05 / 180,99 / 180,81; las normas ortogonales coinciden a 4 cifras en los dos pasos menores. F_PE da lo mismo (E0b ≈ 1,00–1,01; SNR del ROM en frecuencia frente a S15 en el tiempo: 1,0005). El criterio de meseta prefijado (3 pasos dentro de ±5 %) falla por poco en 𝓜 (+5,8 % en 10⁻², inicio de la no linealidad, como se esperaba). Siguiente paso: ampliar la malla hacia abajo (10⁻⁴, 3·10⁻⁴) para completar la meseta según la regla. σ_Fisher/σ_post en esta fila: 𝓜 0,80; χ_eff 1,70 (una fila, sin evaluar ninguna puerta; la fila está en el borde m2 = 5 M☉ del prior).
- **Meseta completada (11-12):** c = 10⁻⁴ / 3·10⁻⁴ / 10⁻³ dentro del 0,06 % en 𝓜 y χ_eff, en F_X y en F_PE. Paso adoptado: 3·10⁻⁴ σ_post (§5.1 actualizado).
- **rom_fd incorporado a producción (11-12; `m16_rom_fd.py`, `m16_make_signals.py`, `m16_fisher.py`).** Prueba con la fila 414223: G-FD ≈ 0 en 𝓜 y χ_eff (h frente a h/2), E0b 1,003 / 1,010, ‖Δ‖ ROM–S15 = 0,054 (≪ 1), SNR PE 18,96 / X 18,86, σ_Fisher/σ_post 0,80 / 1,70 (una fila: no evalúa puertas).
- **11-12, cierre de la implementación:** `rows_long.txt` (56 filas: τ30 0,4566–3,091 s; D9 26, D10 30; 25 claves de PSD; ninguna excluida). La fila de prueba 414223 **no** está en el conjunto (es del test de la enmienda 5 de M13.11): todo el ajuste del método de Fisher se hizo con una fila ajena a las 56. Scripts nuevos: `m16_export_rows.py`, `m16_pack_net_inputs.py`, `m16_infer_composed.py` (VM: Python 3.9, numpy 1.23, torch 1.9.1; lote por defecto 64) y `notebooks/m16/M16_analysis.ipynb` (sin ejecutar; falta rellenar `DECISION_TABLE_9` con §9). `predict_events_npz.py`: solo se extraen `load_model` y `load_label_scaler` de `main()` (diff revisado: movimiento puro de código).
- **GPU de la VM (11-12):** las dos P100 visibles están ocupadas (~15 GB) por un `llama-server` ajeno, al 0 % de uso; correo enviado para pedir una ventana. No se toca el proceso. Alternativa: la GPU 1 tiene ~1,7 GB libres, suficientes para 5a con lote 32–64.
- **Pendiente:** rellenar §9 en el notebook → enmiendas finales del pre-registro (filas, rom_fd, D1, nota de la 414223) → commit del pre-registro y de `scripts/m16/` + notebook → ejecución completa (con autorización).
- Pendiente (antes): incorporar rom_fd a `m16_make_signals.py`/`m16_fisher.py` → prueba de Fisher con una fila → prompt 4 (inferencia en la VM) → notebook.

---

## 15. Resultado de la ejecución (14–15-12-2026)

Ejecutado con el commit 1a3b058 (scripts y pre-registro) y la corrección de la comprobación de `row_ids` en `m16_infer_composed.py` (E3 en la VM sin el memmap de G3; comprobación por el sha256 del manifest de G3T). `e3_selection_u.npz` es solo una conversión de formato de `e3_selection.npz` (arrays de objetos a cadenas de numpy, por la versión de numpy de la VM); el contenido es el mismo. Salidas del análisis: `<data_root>/results/M16/analysis/M16/`; notebook ejecutado: `notebooks/m16/M16_analysis.ipynb`.


**Resultado formal de M16: se detiene en G-FISHER, sin veredictos de O3 ni etapa 2** (§6, §9.1 y §10.2 del pre-registro).

**Comprobaciones de la ejecución (verificado).**

- 56 filas en el mismo orden en todas las entradas; sha256 de los 125 ficheros de entrada registrados.
- Las tres redes (5a, 4a-G3T y 5b) dan salidas de forma (56, 9, 8, 256, 3); cada checkpoint queda identificado por su sha256.
- 55 filas válidas: la 415347 se excluye por el criterio de Lindblom en `m16_fisher` (es la fila «por identificar» del Anexo A del pre-registro).
- Los puntos ±δ que salen del soporte se tratan con diferencias laterales, marcadas (𝓜, 2σ: 50 centradas, 3 laterales, 3 sin derivada).

**Puertas (verificado).**

- G-FD pasa (100 % de las filas en las dos etiquetas).
- **G-FISHER no pasa en 𝓜:** la mediana de σ_Fisher(F_PE)/σ_post es 0,719 < 0,75 (84 % de las filas en [0,5; 2]). En χ_eff pasa (0,893; 96 %).
- E0b: 1,002 (𝓜) y 1,000 (χ_eff). La ventana de 4 s y el procesado de X conservan la información de la PE.
- El resto de puertas (G-CRB, G-PREC, G-LIN, G-COH, G-MARGEN) pasa, pero no cambia la consecuencia: una puerta de parada que falla basta para detener los veredictos.

**Qué significa el fallo de G-FISHER.** En 𝓜, el Fisher predice una incertidumbre un 28 % menor que la de la PE, es decir, alrededor de 1,9 veces más información de la que hay en realidad. Medir la red contra esa referencia infla el margen: con Fisher, la eficiencia mediana de 5a en 𝓜 sale e_F = 0,106; con la PE como referencia (M16b), e_PE = 0,284. Con M16 se habría sobreestimado el margen en 𝓜 unas 2,7 veces.

**Todo lo demás de este notebook es descriptivo**, incluidas las tablas de O3, porque G-FISHER es una puerta de parada. La lectura científica de estas mismas salidas se hace en `M16b_analysis.ipynb` (resultado en `docs/experiments/M16b_long_signal_pe_reference.md`, §7), con un pre-registro propio (`docs/experiments/M16b_long_signal_pe_reference.md`) commiteado el 15-12, antes de abrir las salidas de la red.