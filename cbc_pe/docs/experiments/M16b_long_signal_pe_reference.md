# M16b — Información en las señales largas con la PE como referencia de eficiencia (pre-registro)

**Estado: PRE-REGISTRO (14-12-2026).** Se commitea antes de abrir ninguna salida de la red (inferencias E2 y E3 de M16) y antes de calcular o mirar las fracciones φ_datos de las 56 filas. Ruta: `docs/experiments/M16b_long_signal_pe_reference.md`. Depende de `docs/experiments/M16_long_signal_information.md` (M16), del que hereda todo salvo lo indicado en §3.

---

## 1. Por qué existe M16b

**Resultado de M16 (verificado; 14-12-2026, `results/M16/fisher_final/summary.json`):**

| puerta | 𝓜 | χ_eff | resultado |
|---|---|---|---|
| G-FD (h frente a h/2) | 55/55 filas < 2 % | 55/55 | PASA |
| G-FISHER, mediana σ_Fisher/σ_post en [0,75; 1,33] | **0,719** | 0,893 | **NO PASA (𝓜)** |
| G-FISHER, ≥ 80 % de filas en [0,5; 2] | 83,6 % | 96,4 % | se cumple |
| E0b (informativa) | 1,002 | 1,000 | paridad PE–X |

- Una fila (415347) queda fuera por la comprobación de Lindblom (ROM frente a S15): n = 55.
- **Consecuencia pre-registrada en M16 (§6, §9.1, §10.2):** sin veredictos de O3 y sin etapa 2; Fisher solo cualitativo; φ_red solo descriptivo. M16 se cierra así y se informa así.

**Diagnóstico posterior, descriptivo (14-12; lectura de los ficheros de Fisher, sin la red):** el cociente σ_Fisher/σ_post de 𝓜 crece con el SNR (Spearman 0,64, p ≈ 10⁻⁷). Medianas por SNR: < 14 → 0,51 (n = 8); 14–18 → 0,66 (n = 13); ≥ 18 → 0,76 (n = 35). En χ_eff no hay relación (0,14; p = 0,30). **Hipótesis:** es el límite conocido de la aproximación gaussiana de Fisher a SNR moderado, con la degeneración 𝓜–q–espines; no un error de implementación.

**Qué se ha visto antes de este pre-registro y qué no:**
- Visto: por fila, σ_Fisher/σ_post, E0b, G-FD, ‖Δ‖ de Lindblom, la ortogonalidad de φ_c y los estadísticos técnicos de G-COH; y el diagnóstico por SNR anterior. Todo es una propiedad de la **referencia** (Fisher frente a PE) o técnica.
- **No visto:** ninguna salida de la red sobre estas señales (las inferencias se lanzaron el 14-12 y no se abren hasta el commit de este documento), ni las fracciones φ_datos de las 56 filas.

---

## 2. Idea

M16 usaba Fisher para dos cosas distintas; M16b las separa:

1. **Cuánta información extrae la red (O2):** se mide frente a la **posterior de la PE**, que M13.11 mostró calibrada (media de z² ≈ 1), sin Fisher.
2. **Dónde está la información (O3):** se sigue midiendo con Fisher, pero **solo como cociente entre condiciones** (φ_datos = 1 − I(T_S)/I(completa)). Si el error de Fisher es un factor parecido en la señal completa y en la intervenida, se cancela en el cociente. Es un **supuesto no verificable directamente**; por eso cada veredicto debe sobrevivir a una puerta de robustez (G-ROB).

Todo lo demás es idéntico a M16: filas, señales, ruido, intervenciones, F_red, umbrales de u_S, E3, Bonferroni y tabla de decisión (con la enmienda 1). No hay cómputo nuevo: solo cambia el análisis.

---

## 3. Cambios respecto a M16

### 3.1. Eficiencia con la PE (sustituye a §5.2 «Eficiencia» de M16 en las decisiones)

- **e_PE = F_red × Var_post**, por fila y etiqueta, con Var_post la varianza de `posterior_chirp_mass` o `posterior_chi_eff` de la fila (las mismas muestras que dan σ_post en M16).
- Justificación: para la media posterior con mucha información, F_red ≈ 1/Var_post (M16, §5.2, punto 2), así que e_PE ≈ 1 para un estimador que extrae toda la información de la PE.
- e con Fisher (e_F = F_red / I_marg(F_X)) se informa solo como descriptivo.

### 3.2. Puertas (sustituyen a las de M16 donde se indica)

| puerta | condición | si falla |
|---|---|---|
| G-FD | como M16 (ya PASA) | — |
| **G-CRB_PE** (sustituye a G-CRB) | mediana de e_PE (5a, completa, δ = 2σ_post) ≤ 1,2 por etiqueta | **parar** |
| G-PREC | como M16 | sin veredictos de esa etiqueta |
| G-LIN | como M16 | el veredicto debe coincidir en 2σ y 4σ |
| G-COH | como M16 | sin veredictos de COH |
| **G-MARGEN_PE** (sustituye a G-MARGEN) | mediana de e_PE (5a, completa) ≤ 0,64 en 𝓜 o en χ_eff | no se invierte en arquitectura; se cierra la línea |
| **G-ROB** (nueva; sustituye a G-FISHER para O3) | ver §3.3 | el veredicto pasa a «no concluyente (robustez)» |

G-FISHER de M16 ya no condiciona nada en M16b: su resultado se informa.

### 3.3. G-ROB: robustez de los veredictos de O3 frente a la calibración de Fisher

- Para cada etiqueta, V = filas válidas con σ_Fisher(F_PE)/σ_post de esa etiqueta en [0,75; 1,33] (el mismo rango de G-FISHER, ahora fila a fila).
- Cada celda (fuente S, etiqueta) se evalúa dos veces con las reglas de M16 (§5.4 y §7: u_S, intervalos bootstrap en dos niveles, Bonferroni sobre 6, umbrales 0,33 / 0,67 y φ_datos ≥ 0,2): con todas las filas válidas y solo con V.
- **El veredicto vale solo si coincide en las dos.** Si difieren, «no concluyente (robustez)».
- Si |V| < 15 para una etiqueta, los veredictos de esa etiqueta son «no concluyente (robustez)» (muestra insuficiente para el contraste).
- Orden de aplicación de consecuencias: puertas de parada → G-PREC → G-COH → G-LIN → G-ROB.

### 3.4. Decisión hacia la etapa 2

§9 de M16 con la enmienda 1, sustituyendo en el punto 1 «G-FISHER o G-CRB» por «G-CRB_PE», y G-MARGEN por G-MARGEN_PE. Los puntos 2–5 no cambian.

---

## 4. Qué puede y qué no puede concluir

**Puede:**
- Qué fracción de la información de la PE extrae 5a en las señales largas (O2), sin depender de Fisher.
- Qué fuente (alta frecuencia, inspiral temprano, coherencia) no aprovecha 5a (O3), con un supuesto declarado (cancelación en el cociente) y solo para los veredictos que sobreviven a G-ROB.
- Si 5a memoriza las fuentes del régimen largo (O4; igual que M16).

**No puede:**
- Demostrar que los cocientes de Fisher son exactos a SNR bajo.
- Nada de lo que M16 §11 ya excluía (entrenabilidad, capa responsable, otros regímenes, datos reales).

---

## 5. Implementación y orden

1. `notebooks/m16/M16_analysis.ipynb` (M16, sin cambios) se ejecuta para informar del resultado de M16: se detiene en G-FISHER y da φ_red solo como descriptivo.
2. `notebooks/m16/M16b_analysis.ipynb` (nuevo; copia del de M16 con los cambios de §3) da los veredictos de M16b.
3. Entradas: las mismas de M16 (`results/M16/`), más las varianzas posteriores (de `sigma_post` de las señales).
4. Este documento y el notebook de M16b se commitean antes de abrir las salidas de `results/M16/infer/`.

---

## 6. Enmiendas

(ninguna)

---

## 7. Resultado (15-12-2026)

Notebook ejecutado: `notebooks/m16/M16b_analysis.ipynb`; salidas: `<data_root>/results/M16/analysis/M16b/`. Entradas y comprobaciones de integridad: las de M16 (§15 de su documento).


**Resultado formal de M16b: todas las puertas de parada pasan; ninguna fuente queda certificada como «no aprovechada»; E3 da «no memoriza» en las dos etiquetas. Decisión (§9 de M16, punto 5, con §3.4 de este documento): sin palanca determinada; no hay etapa 2 sin un pre-registro nuevo.**

En esta lectura, «verificado» es lo que sale de los criterios pre-registrados; «descriptivo» es lo que no tiene veredicto; «hipótesis» es interpretación.

### 7.1. Eficiencia con la PE (O2; verificado)

e_PE = F_red × Var_post es la fracción de la información de la PE que extrae la red. Vale ≈ 1 si la red iguala a la media posterior y < 1 si pierde información.

| red | 𝓜, 2σ: mediana [q25; q75] | χ_eff, 2σ: mediana [q25; q75] |
|---|---|---|
| **5a** | **0,284 [0,097; 0,544]** | **0,481 [0,219; 0,775]** |
| 4a-G3T (descriptivo) | 0,214 [0,096; 0,441] | 0,486 [0,230; 0,833] |
| 5b (descriptivo) | 0,286 [0,103; 0,483] | 0,530 [0,234; 0,824] |

- A 4σ, 5a da 0,236 y 0,583: la medida apenas depende de la escala del paso.
- **Lectura:** en las señales largas, 5a es unas 1,9 veces más imprecisa que la PE en desviación típica para 𝓜 (√(1/0,284)) y unas 1,44 veces para χ_eff. Con la misma información, la mejora máxima posible de RMSE por varianza sería 1 − √e ≈ 47 % en 𝓜 y 31 % en χ_eff. Esto no incluye el sesgo, que e_PE no mide.
- Las tres arquitecturas extraen prácticamente lo mismo.
- Coherencia (hipótesis, solo orden de magnitud): la varianza que declara la propia 5a en 𝓜 larga (Σ_ii/Var_post ≈ 4,9, M14.5a) corresponde a 1/4,9 ≈ 0,20, del mismo orden que e_PE.

### 7.2. Puertas (verificado)

| puerta | resultado | lectura |
|---|---|---|
| G-FD | pasa (100 %) | derivadas de Fisher estables |
| G-FISHER (informativa en M16b) | 𝓜 0,719 (no pasa); χ_eff 0,893 | solo define el subconjunto V de G-ROB |
| E0b | 1,002 / 1,000 | **el procesado de X no pierde información: el margen está en la red** |
| G-CRB_PE | 0,284 / 0,481 ≤ 1,2 | nada imposible (la red no supera a la PE) |
| G-PREC | 89 % / 93 % de filas con error ≤ 35 % | F_red fiable |
| G-LIN | g(4σ)/g(2σ) = 0,980 / 0,980 | respuesta lineal hasta ±4σ: veredictos a 2σ válidos |
| G-COH | ΔSNR ≈ 0; ΔSTFT 0,4 % / 0,1 % | COH solo destruye la coherencia de fase |
| G-MARGEN_PE | 0,284 / 0,481 ≤ 0,64 | hay margen en las dos etiquetas |
| G-ROB | \|V\| = 19 (𝓜), 40 (χ_eff) de 55 | ≥ 15: se aplica |

### 7.3. O3: uso de cada fuente (5a, 2σ, IC al 99,17 %)

Recordatorio: u = φ_red/φ_datos. u ≈ 0 es «no aprovechada» (la red no pierde nada al quitar S: ahí estaría el margen); u ≈ 1 es «aprovechada»; φ_datos < 0,2 es «irrelevante» (quitar S apenas cambia la información disponible). u > 1 puede deberse a una dependencia excesiva de S o a que la señal intervenida está fuera de la distribución de entrenamiento (M16 §7). El diseño no separa las dos causas; por eso solo «no aprovechada» es robusta.

| S | etiqueta | φ_datos | φ_red | u [IC] | todas las filas | solo V | **final** |
|---|---|---|---|---|---|---|---|
| AF256 | 𝓜 | 0,213 | 0,213 | 1,00 [0,03; 1,76] | no concl. | no concl. (n_V = 18) | **no concluyente** |
| AF256 | χ_eff | 0,422 | 0,215 | 0,51 [0,00; 1,54] | no concl. | no concl. (n_V = 39) | **no concluyente** |
| TEMP0,25 | 𝓜 | 0,159 | 0,624 | 3,93 [2,31; 10,34] | irrelevante | **aprovechada** (φ_datos 0,375; u 1,87 [1,41; 7,06]) | **no concluyente (robustez)** |
| TEMP0,25 | χ_eff | 0,011 | 0,248 | 23,2 | irrelevante | irrelevante | **irrelevante** |
| COH0,25 | 𝓜 | 0,018 | 0,580 | 32,9 | irrelevante | irrelevante | **irrelevante** |
| COH0,25 | χ_eff | 0,002 | 0,270 | 129 | irrelevante | irrelevante | **irrelevante** |

- **AF256 (información por encima de ~256 Hz):** la estimación puntual en 𝓜 es u = 1,0, pero el IC es compatible a la vez con «no la usa» y con «la usa toda». Sin resolución para decidir.
- **TEMP0,25 (inspiral anterior a los últimos 0,25 s), 𝓜:** con todas las filas, φ_datos < 0,2; en las 18 filas donde el Fisher es fiable (V), el inspiral temprano contiene el 37 % de la información y la red lo usa al menos tanto como los datos. El desacuerdo da «no concluyente (robustez)», como estaba pre-registrado. Lo que sí excluye: en V no hay ningún indicio de que la red ignore el inspiral temprano (u ≈ 0).
- **COH0,25 (fase relativa entre tramos de 0,25 s):** según el Fisher, un estimador que desconoce la fase relativa entre tramos (fases marginalizadas como parámetros molestos, M16 §5.3) pierde solo el 2 % (𝓜) y el 0,2 % (χ_eff). Casi toda la información está dentro de cada tramo. La red, en cambio, pierde el 58 % y el 27 %.

### 7.4. E3: memorización (O4; verificado)

| régimen | etiqueta | G = MSE_train/MSE_val [IC 95 %] | veredicto |
|---|---|---|---|
| largo (D9–D10) | 𝓜 | 1,11 [0,92; 1,35] | **no memoriza** |
| largo | χ_eff | 0,99 [0,93; 1,05] | **no memoriza** |
| control (D5–D6) | 𝓜 | 1,04 [0,97; 1,12] | válido |
| control | χ_eff | 1,00 [0,95; 1,05] | válido |

(10 000 filas de train con ruido nuevo y 8 000 de val por régimen.) La red comete el mismo error en señales largas que ya ha visto que en señales nuevas: el margen existe ya en train.

### 7.5. Decisión (verificado)

Puntos 1–4 de §9: ninguna puerta de parada falla y ninguna fuente es «no aprovechada». Punto 5 (con la enmienda 1): E3 da «no memoriza» en las dos etiquetas, pero «capacidad» exige además que las 6 celdas primarias sean «aprovechada» o «irrelevante», y hay 3 «no concluyente» (AF256 en las dos etiquetas y TEMP0,25-𝓜 por robustez). **Sin palanca determinada.**

### 7.6. Descriptivos (sin veredicto)

- **AF128:** φ_datos 0,63 (𝓜) y 0,83 (χ_eff); u = 1,27 [1,03; 1,61] y 1,10 [0,90; 1,35]. La red usa la banda de 128–256 Hz al menos tanto como los datos.
- **TEMP0,5 y TEMP1:** 36 y 13 filas, φ_datos ≈ 0 e IC de ±100: no informan.
- **COH0,5:** φ_datos < 0,01: irrelevante.
- **4a-G3T y 5b:** el mismo patrón de u que 5a en las tres fuentes primarias.
- **D9 frente a D10 (5a, 2σ, e_F):** en 𝓜, e = 0,161 en D9 y 0,064 en D10. En D10 el inspiral anterior a los últimos 0,25 s contiene el 35 % de la información de 𝓜 (φ_datos TEMP0,25 = 0,354; en D9, 0,007), y la red pierde el 74 % al quitarlo.
- **e frente a τ30:** la eficiencia cae unos dos órdenes de magnitud, de ~0,3–0,5 en τ30 ≈ 0,5 s a ~0,01 en τ30 = 2–3 s. Es el patrón más marcado del estudio.
- **e frente a SNR:** más baja y más dispersa con SNR < 15, donde también el Fisher es menos fiable.
- **e frente a 1/R (M13.11):** correlación positiva (una realización de ruido por fila): e mide algo relacionado con el error real de la red.

### 7.7. Qué se concluye y qué no

**Se concluye (verificado):**

1. En las señales largas, 5a extrae una mediana del 28 % de la información de la PE en 𝓜 y del 48 % en χ_eff.
2. El procesado de X no pierde información (E0b ≈ 1): el margen está dentro de la red.
3. La red no memoriza en el régimen largo: el déficit existe igual en train.
4. La respuesta de la red es lineal y estable hasta ±4σ.
5. Ninguna de las tres fuentes probadas queda certificada como «no aprovechada».

**Hipótesis de trabajo (no certificadas):**

- **H1, «integra mal»:** la red reacciona cuando se le quita el inspiral temprano o la coherencia de fase (u ≫ 1), así que esa parte entra en su cálculo; pero no acumula su información con eficiencia. Encaja con que e caiga con τ30, y con que la banda de 128–256 Hz, concentrada cerca de la fusión, sí se aproveche.
- **H2, fragilidad fuera de distribución:** u ≫ 1 en TEMP y COH puede deberse solo a que esas señales no se parecen a las de entrenamiento. Este diseño no separa H1 de H2.
- **H3, límite de representación u optimización y no de datos:** apoyado por E3; no certificado, porque faltan veredictos en AF256 y TEMP0,25-𝓜.

**No se puede concluir:** en qué etapa de la red se pierde la información (M16 y M16b intervienen sobre la entrada); si es capacidad, sesgo inductivo u optimización; que más datos no ayuden; que una arquitectura concreta vaya a cerrar el margen.

**Siguiente paso:** cualquier etapa 2 requiere un pre-registro nuevo. La pregunta abierta natural es localizar dentro de la red la etapa en la que se pierde la información de 𝓜 en las señales largas.
