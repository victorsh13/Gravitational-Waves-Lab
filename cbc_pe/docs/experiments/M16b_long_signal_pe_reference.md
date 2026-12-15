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
