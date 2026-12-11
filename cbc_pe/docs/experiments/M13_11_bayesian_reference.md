# M13.11 — Referencia bayesiana (PE) por régimen de duración

**Estado:** en pausa (5-11-2026). G-REC PASA; G-MM FALLA por el escalón inicial de las señales (ver M13.12); se replantea sobre datos sin clic (M13.13).

## Pregunta
Para χ_eff y la chirp mass, en señales cortas (τ30 D1–D2), medias (D5–D6) y largas (D9–D10): ¿cuánto margen de mejora del RMSE queda en la red frente al estimador bayesiano óptimo con la misma información (ventana final de 4 s, banda 30–1024 Hz, mismo prior)?

## Datos
60 filas de val por régimen (default_rng(131101)), reconstruidas de forma exacta con las semillas del manifest (placement_seed, gaussian_seed) y la PSD de procesado del bloque.
- Gate G-REC: el procesado de la serie reconstruida reproduce X con max|ΔX| ≤ 1e-5.
- Se usan las predicciones de la red ya existentes (sin nueva inferencia).

## PE
pycbc.inference con el modelo "relative" y dynesty; forma de onda SEOBNRv4_ROM, f_lower = 30 Hz, banda 30–1024 Hz; verosimilitud gaussiana con la PSD con la que se generó el ruido.
- Gate G-MM: mismatch entre SEOBNRv4_opt y SEOBNRv4_ROM ≤ 0,003 (informado por régimen).
- Priors iguales a los de generación: m1, m2 U[5,90] ordenadas, sin redshift; χ1z, χ2z U[−1,1]; cielo e inclinación isótropos; polarización U[0,2π]; fase de coalescencia fijada al valor por defecto de pycbc (como en la generación); t_c U[±0,1 s].
- Distancia: p(d) ∝ 1/d² en un rango amplio. Es una aproximación al prior inducido por el SNR objetivo U[10,25], cuyos límites dependen de θ; afecta sobre todo a la amplitud.
- Valores por defecto de pycbc 2.9.0 (src/waveform.py:33-43 no pasa coa_phase ni f_ref; get_td_waveform y get_fd_waveform los toman de default_args vía props(), pycbc/waveform/waveform.py:64-66 y 424-436): coa_phase = 0 rad (pycbc/waveform/parameters.py:401-403), f_ref = 0 Hz (pycbc/waveform/parameters.py:342-344).

## Cantidades
Por régimen y etiqueta (χ_eff, chirp_mass; total_mass descriptivo):
- R = MSE de la red (todas las filas de val del régimen) / media de la varianza posterior (filas con PE).
- H = 1 − 1/√R (mejora máxima posible del RMSE).
- Secundaria: R emparejado (MSE de la red / MSE de la media posterior en las mismas filas).
- Modelos: 4b-aug s123 y la media de 4a-aug s123/s124.
- IC por bootstrap: filas con PE para el denominador; filas de val para el numerador.

## Criterios
- **Gate de validez de la PE:** cobertura de la verdad en los intervalos creíbles del 50 % y el 90 % de χ_eff y de la chirp mass (180 inyecciones), dentro del intervalo binomial del 95 %. Si falla, la referencia no es válida y se para.
- **Margen relevante:** límite inferior del IC de H ≥ 15 % (R ≳ 1,38).
- **Sin margen:** límite superior del IC de H < 7 % (R ≲ 1,16).
- **No concluyente:** el resto.

## Se puede concluir / no se puede concluir
**Se puede concluir:** en qué regímenes y para qué etiqueta queda margen para M14 (plantillas, especialistas por régimen).

**No se puede concluir:**
- nada sobre ruido real;
- nada sobre la información perdida por la banda de 1024 Hz o por la ventana de 4 s;
- si R está entre 1,16 y 1,38.

## Regla de parada
PE de prueba de tiempo sobre la fila más larga del régimen largo.
- Si tarda más de 1,5 h, se reduce a 40 filas por régimen (informando de la resolución) o se descarta.
- Si falla algún gate, se para.

## Diagnóstico del gate G-MM (4-11-2026)
Script `scripts/m13/m13_11_prepare_rows.py` (opciones --diag-mm, --diag-intrinsic, --diag-click); notebook `notebooks/m13/M13_11_click_visualization.ipynb`; 180 filas en `<data_root>/results/M13_3/M13_11/rows/20261104T172343Z/gates.json`.
- G-REC PASA: reconstrucción exacta de filas de val (max|ΔX| = 0).
- G-MM FALLA: SEOBNRv4_opt frente a SEOBNRv4_ROM, mismatch 1–3 % (máximo en masa alta). No es la banda ni el arranque a 30 Hz (D1: subir f_low del match a 40 Hz apenas cambia nada) ni la conversión de dominio (D3).
- Intrínseco: SEOBNRv4_opt = SEOBNRv4 (mismatch ≤ 4e-5); mismos argumentos en las dos llamadas.
- Causa: la forma de onda generada con f_lower = 30 Hz sin taper arranca con un escalón (|h(t0)|/max|h| hasta 0,73). Con S (f_lower = 20 Hz, taper Kaiser hasta 28 Hz): A frente a S 0,6–3,7 %; S frente a ROM 0,01–0,09 %. El ROM es válido sobre señales sin escalón.
- SNR de red del escalón (fase maximizada, 180 filas): mediana ~3,1 (cortas), 2,6 (medias), 1,8 (largas); máximo ~7.

## Enmienda 2 (6-11-2026, antes de calcular)
Datos: las mismas 180 filas de val (selección original, default_rng(131101)), con su ruido exacto, pero con la señal generada con SEOBNRv4_ROM (dominio del tiempo, f_lower = 15 Hz, alineada en fase y tiempo con la S15 de G3T) en lugar de SEOBNRv4_opt. Motivo: el escalón inicial de G1/G3 (M13.12) se ha eliminado en G3T, pero el ROM difiere de SEOBNRv4 hasta ~4,5e-3 de mismatch en masas bajas (M13.13, G-TAPER), y eso sesgaría la PE en el régimen largo. Inyectar con el mismo modelo que usa la PE hace la referencia exactamente consistente.
Red: 4a-G3T s123 (y 4b-G3T cuando termine), evaluada sobre las mismas filas con señal del ROM. Gate G-NET: para esas filas, |ΔRMSE| entre las predicciones con señal ROM y con señal S15 (X de val G3T) ≤ 2 % por etiqueta y régimen; si no se cumple, la comparación no es válida y se informa.
El resto del diseño (regímenes, cantidades R y H, criterios, gate de cobertura, regla de parada) no cambia.

## Enmienda 3 (6-11-2026, antes de calcular)
Datos de la PE: 8 s centrados en la ventana final de 4 s (2 s de margen a cada lado, solo ruido salvo en filas truncadas), con una ventana Tukey cuyas rampas caen en los márgenes. Así la señal queda entera en la zona plana y se usa el modelo relative estándar, sin aproximación. Los márgenes no aportan información de la señal. Las filas cuya señal no cabe entera en la zona plana (truncadas) se excluyen del primario y se informan aparte. Prior de distancia: p(d) ∝ 1/d² en [5, 50000] Mpc (el inducido por el SNR objetivo uniforme; los límites dependientes de los parámetros se aproximan por un rango amplio). Fase de coalescencia marginalizada (la señal del ROM lleva el desfase de la alineación). Masas muestreadas en (mchirp, q) con prior uniforme en m1, m2 ∈ [5, 90].
Primario: solo filas con is_truncated = False (G3) y gate de zona plana superado; las filas truncadas pasan por la PE pero se informan aparte (fijado el 6-11, antes de calcular).

## Enmienda 4 (7-11-2026, antes de ver resultados del banco)
Gate de zona plana: la fracción de SNR² medida sobre la señal blanqueada sale ~0,998 en filas no truncadas, porque el filtro de blanqueado de 16 s extiende la energía de la señal fuera de la ventana; el umbral de 0,999 clasificaba mal 6/7 filas de prueba. Primario: filas con is_truncated = False en G3 (onda desde 30 Hz contenida en la ventana final de 4 s). La parte de 15–30 Hz de la señal inyectada queda fuera de la banda de la PE (30–1024 Hz). Las fracciones de SNR² se informan como dato.

## Aplicación de la regla de parada (6-11-2026)
PE de prueba (fila 414223, la más larga del régimen largo): 1,0 h de reloj con 3 procesos, 2,8 h de CPU, 2,2·10⁶ evaluaciones; relbin max|Δloglr| = 0,017. Supera las 1,5 h de la regla, así que el banco se reduce a 40 filas por régimen (las 40 primeras de cada régimen en selection.json). Resolución esperada del IC de R: ±0,10–0,15 (frente a ±0,08–0,12 con 60). loglr_truth (109) es menor que en la posterior (~165) porque la evaluación en el valor verdadero no aplicaba el desplazamiento de la alineación ROM–S15 (~1 ms); se añade loglr_truth_aligned como comprobación.

## Plan del banco (6-11-2026, antes de calcular)
Análisis intermedio con 40 filas por régimen (para las Jornadas CPAN, 16–18-11-2026), etiquetado como intermedio. Después, el banco continúa, con independencia del resultado intermedio, hasta 60 filas por régimen (toda la selección); una ampliación posterior con filas nuevas al azar de val (semilla nueva) se fijará en número antes de ver el resultado intermedio. El análisis final usa todas las filas hasta el final fijado; se informan el intermedio y el final. Todas las PE usan la misma configuración (nlive 500, walks 100, epsilon 0,03, dlogz 0,1, priors, banda y ventana) y el mismo entorno (dynesty 2.1.5, pycbc 2.9.0).

## Enmienda 5 (6-11-2026, antes del banco)
La PE de prueba (fila 414223) no encontró el modo: el log-likelihood en la verdad alineada (179,55) supera al máximo encontrado (174,27), con t_c y el cielo en otro modo (multimodalidad extrínseca). Se marginalizan los parámetros extrínsecos dentro del modelo relative (tiempo, cielo, polarización, fase y, si es posible, distancia) y se muestrean solo los intrínsecos; la posterior de chirp_mass, total_mass y chi_eff es la misma en teoría. Prueba antes del banco: 10 filas (3 por régimen de las posiciones 41–60 de la selección, fuera del banco intermedio, y la 414223). Criterio: en todas, el máximo encontrado ≥ loglr en la verdad alineada − 1. Las filas de prueba no se usan para comparar con la red ni para elegir la configuración por su resultado. Indicador sampler_missed_mode en todas las filas del banco.

## Enmienda 6 (12-11-2026, antes de lanzar el banco y de ver resultados)
- Redes comparadas: 4a-G3T s123 (primaria, como en la enmienda 2) y M14.5a (modelo final provisional; descriptiva). Si el 13-11 se elige M14.5b, se añade también como descriptiva.
- Descriptivo nuevo: comparación de la varianza predicha por la red (Σ_ii de M14.5a) con la varianza posterior de la PE, fila a fila.
- La inferencia de las redes sobre las filas con señal ROM (gate G-NET) se hace en la VM después de la CPAN; no condiciona el banco de PE.
- Análisis intermedio con 40 filas por régimen después de la CPAN; el banco continúa hasta 60 por régimen con independencia del resultado intermedio (plan del 6-11).
## Enmienda 7 (19-11-2026, antes de lanzar el banco y de ver resultados)
- Prueba de la enmienda 5 superada: 10/10 filas con sampler_missed_mode = False, relbin max|Δloglr| ≤ 0,03 y todas primarias; 3,1 / 3,7 / 5,5 h por fila en los regímenes corto / medio / largo (media 4,2 h; máximo 8,7 h en la 414223).
- El modelo final de M14 es M14.5b (regla de la enmienda 1 de M14.5, aplicada el 13-11). Se añade M14.5b a las redes comparadas. El resultado para el modelo final se informa con M14.5b; las comparaciones con 4a-G3T y M14.5a se mantienen como estaban pre-registradas.
- Banco con la configuración de la prueba: --marginalize, --vector-samples 5000, nlive 500, --n-per-regime 40, en el PC local con 2 copias de 1 proceso cada una. Las filas del directorio sin marginalizar (pe_8s_nlive500_…, primera PE de tiempo) no entran en el análisis.

## Enmienda 8 (20-11-2026, antes de ver resultados del banco y de G-NET)
Fija los puntos del análisis que el pre-registro dejaba abiertos:
1. G-NET: |RMSE_ROM − RMSE_S15| / RMSE_S15 ≤ 0,02 (relativo), en unidades físicas, por red, régimen y etiqueta, sobre las 180 filas seleccionadas (G-NET no usa PE). Si falla, invalida solo esa red/régimen/etiqueta, que se informa como no válida.
2. Numerador de R (primario): MSE de la red sobre todas las filas de val del régimen con señal S15 (pre-registro original); G-NET justifica la equivalencia con ROM. El R emparejado (secundario) usa las filas con PE y señal ROM.
3. IC del 95 % por percentiles con 2000 réplicas de bootstrap; numerador y denominador remuestreados por separado en R; remuestreo conjunto de filas en el R emparejado.
4. "Global": solo descriptivo, media de los tres regímenes con igual peso; los criterios se aplican por régimen.
5. Gate de cobertura: intervalos creíbles centrales (colas iguales) del 50 % y el 90 % de 𝓜 y χ_eff; filas primarias del banco, agregadas sobre los regímenes (n según el banco); aceptación si el número de aciertos cae en la región de aceptación central de Binomial(n, p) al 98,75 % por prueba (Bonferroni sobre 4 pruebas: probabilidad conjunta de falso fallo 5 %). Bilateral (comprueba calibración de la posterior; nivel fijo, sin ruido de calibración). Por régimen, solo descriptivo.
6. Completitud: intermedio con todas las filas del banco de 40 por régimen terminadas; final con las 60; en ambos casos se excluyen las filas del test de la enmienda 5.
7. sampler_missed_mode = True: la PE de esa fila se repite una vez con nlive 1000 (resto igual); si persiste, la fila se excluye y se informa; con más de 2 filas excluidas en un régimen, ese régimen es no concluyente.
8. El descriptivo Σ_ii frente a la varianza posterior se da para M14.5a y M14.5b.

## Enmienda 9 (2-12-2026, antes de ejecutar el análisis intermedio y de ver resultados del banco)
Aclara la completitud de la enmienda 8.6 (punto detectado al revisar el notebook):

El banco de N por régimen son las N primeras posiciones de cada régimen en selection.json, sin las filas del test de la enmienda 5 (posiciones 41–43 de cada régimen y la fila más larga del régimen largo). Es la lectura literal de 8.6 y del plan del 6-11. La alternativa de completar hasta N filas analizables con posiciones posteriores no es aplicable al análisis final, porque la selección tiene exactamente 60 filas por régimen.
Intermedio (N = 40): 40 filas analizables por régimen, o 39 en el largo si la fila más larga cae entre sus 40 primeras posiciones. Final (N = 60): 57 por régimen, o 56 en el largo.
bank_rows del script y del notebook se cambian a la vez, de modo que el banco no ejecuta filas que el análisis excluye (~45 h de CPU). Los criterios y el análisis no cambian.
La fila 419747 (régimen corto, primaria) tiene sampler_missed_mode (loglr en la verdad alineada 139,79 frente a 135,71 encontrado) y se repite con nlive 1000 según 8.7.

## Resultado intermedio (análisis del 3-12-2026)

Notebook `notebooks/m13/M13_11_analysis.ipynb` ejecutado con `MODE = "real"` y `N_PER_REGIME = 40`. Texto completo en su celda final («Lectura»); aquí, el resumen.

### R.A. Validez del banco y de las puertas (verificado)

- **Banco intermedio completo (enmiendas 8.6 y 9):** 40 / 40 / 39 filas (corto / medio / largo). La fila más larga (414223, test de la enmienda 5) está en la posición 21 del régimen largo y se excluye. Todas primarias; relbin máx |Δloglr| = 0,049.
- **Modo perdido (8.7):** la 419747 (corto) tenía `sampler_missed_mode`; repetida con nlive 1000, persiste (loglr en la verdad 131,68 frente a 128,90 encontrado) y **se excluye**. Filas analizables: **39 / 40 / 39**. Ningún régimen no concluyente por exclusiones.
- **Gate de cobertura: PASA.** χ_eff: 56/118 al 50 % (aceptación 45–73), 103/118 al 90 % (97–114). 𝓜: 50/118 y 100/118, **cerca del borde inferior**. Por régimen (descriptivo), 𝓜 al 90 %: 0,82 / 0,93 / 0,79.
- **G-NET:** no válidas M_tot corta (las tres redes; 2,0–2,8 %) y 𝓜 corta en M14.5b (2,19 %), igual que el 20-11. La reproducción del gnet de la VM se comprueba con su misma aritmética float32 (corrección del 3-12; los veredictos salen de float64 y coinciden en las tres versiones).

### R.B. Veredictos (red primaria 4a-G3T; R = MSE red / varianza posterior media; H = 1 − 1/√R; IC 95 %)

| etiqueta | corto | medio | largo |
|---|---|---|---|
| 𝓜 | R 0,713 [0,524; 1,011]; H −0,18 [−0,38; 0,005] → **SIN MARGEN** | R 1,158 [0,802; 1,744]; H 0,07 [−0,12; 0,24] → no concluyente | R 11,27 [5,59; 45,3]; H 0,70 [0,58; 0,85] → **MARGEN RELEVANTE** |
| χ_eff | R 1,014 [0,846; 1,241]; H 0,01 [−0,09; 0,10] → no concluyente | R 1,056 [0,908; 1,253]; H 0,03 [−0,05; 0,11] → no concluyente | R 3,04 [2,15; 4,48]; H 0,43 [0,32; 0,53] → **MARGEN RELEVANTE** |
| M_tot (descriptivo) | 0,99 (G-NET no válida) | 1,36 [1,03; 1,84] | 3,88 [2,77; 5,87] |

M14.5a y M14.5b dan los mismos veredictos (en M14.5b, 𝓜 corta es «no válida (G-NET)»). Global: solo descriptivo.

### R.C. Secundarias (verificado)

- **R emparejado** (MSE red / MSE de la media posterior, mismas 39–40 filas, señal ROM), 4a-G3T: 𝓜 0,58 / 1,36 / 1,64 [1,02; 5,41]; χ_eff 1,06 / 0,96 / 2,58 [1,36; 4,88]; M_tot 0,66 / 1,30 / 1,53. En 𝓜 largo: M14.5a 0,93 [0,54; 3,07]; M14.5b 1,35 [0,72; 3,83].
- **Σ_ii predicha / varianza posterior** (mediana por fila): ≈ 1,0–1,1 en corto, 1,2–1,3 en medio; en largo, 𝓜 6,0 (5a) y 5,3 (5b), M_tot 2,0–2,4, χ_eff 2,2–2,6.

### R.D. Comprobación descriptiva posterior (3-12): calibración fila a fila de la PE

z = (media posterior − verdad)/σ posterior. Con una posterior calibrada, media de z² ≈ 1.

| régimen | 𝓜 | M_tot | χ_eff |
|---|---|---|---|
| corto | 1,10 | 1,18 | 1,01 |
| medio | 1,13 | 1,06 | 1,08 |
| largo | 1,40 (1,00 sin las 3 mayores) | 0,78 | 1,10 |

Ninguna fila con |z| > 3. En 𝓜 largo, 5 de 39 con |z| > 2 (≈ 2 esperadas): una ligera sobreconfianza, no un fallo sistemático.

**Lectura:** las posteriores están calibradas. La gran diferencia entre R (11) y el R emparejado (1,6) en 𝓜 largo **no** se debe a una posterior demasiado estrecha. Hipótesis: es ruido de muestra pequeña con varianzas por fila muy desiguales (unas pocas filas con posterior ancha, p. ej. la 420172 con σ = 1,06 M☉ frente a 0,04–0,15 típicas, dominan tanto la varianza media como el MSE de la media posterior), más un numerador de red de solo 39 filas en el emparejado. Lo respalda que la propia red, con Σ calibrada (M14.5), estima una varianza ~5–6 veces la posterior en esas filas (mediana). Se mantiene R como medida pre-registrada; el margen en 𝓜 largo es real y grande (H típico ~0,6–0,7).

Nota: en esa comprobación el cruce con la unión del ruido se evaluó en t = 6,0 s de los 8 s, pero la unión está en **t = 4,0 s** (inicio de la ventana final en 2,0 s + 2,0 s). Con los valores impresos, 2 de las 6 peores filas de 𝓜 largo cruzan la unión (414576, z = −2,16; 415347, z = −1,97). Con media de z² ≈ 1, el artefacto no afecta de forma apreciable a la calibración de la PE.

### R.E. Interpretación (hipótesis)

1. **Régimen corto (masa alta):** la red no tiene margen frente a la PE; incluso tiene menos error que la media posterior (R emparejado 0,58 [0,38; 0,79] en 𝓜). Eso indica que la PE no es exactamente el estimador bayesiano del generador: probablemente por el prior de distancia p(d) ∝ 1/d², que aproxima el SNR uniforme e independiente de las masas e introduce una relación falsa entre amplitud y masa. A masa alta, donde manda el prior (M15), ese desajuste pesa.
2. **Régimen largo (masa baja):** la PE extrae mucha más información de fase que la red: ~3 veces menos error cuadrático en χ_eff y ~5–10 en 𝓜. Es coherente con M14.6 (los picos de un banco grueso de plantillas no capturan esa información).
3. **Régimen medio:** no concluyente con 40 filas.

### R.F. Consecuencias y siguiente paso

- El margen de mejora de la red está en **las señales largas**, no en las de masa alta. Líneas candidatas (para decidir tras el análisis final): resolución temporal y arquitectura de la red para la fase fina (ablación 4c con stride 1), contexto temporal.
- **Análisis final:** 57 / 57 / 56 filas, cuando termine el banco de 60. Mismo notebook con `N_PER_REGIME = 60`.
- Comprobaciones A2 (posterior de q a masa alta) ligadas a M15: siguen pendientes, descriptivas.
## Resultado final (análisis del 11-12-2026)

Notebook `notebooks/m13/M13_11_analysis.ipynb` ejecutado con `MODE = "real"` y `N_PER_REGIME = 60`. Texto completo en su celda final («Lectura»); aquí, el resumen.

### F.A. Validez del banco y de las puertas (verificado)

- **Banco final completo (enmiendas 8.6 y 9):** 57 / 57 / 56 filas (corto / medio / largo); las filas del test de la enmienda 5 quedan fuera (3 / 3 / 4 en las 60 primeras posiciones). Todas primarias; relbin máx |Δloglr| = 0,049.
- **Modo perdido (8.7):**
  - 419747 (corto): persiste con nlive 1000 → **excluida**.
  - 435512 (corto): resuelto con nlive 1000 (loglr en la verdad 58,28 frente a 57,65 encontrado) → **se usa la PE repetida**.
  - **Filas analizables: 56 / 57 / 56 (169).** Ningún régimen no concluyente por exclusiones.
- **Gate de cobertura: PASA.**
  - χ_eff: 76/169 al 50 % (aceptación 68–101) y 150/169 al 90 % (142–161).
  - 𝓜: 72/169 y 149/169. Al 50 %, cerca del borde inferior.
  - Por régimen (descriptivo), 𝓜 al 90 %: 0,86 / 0,95 / 0,84.
- **G-NET (180 filas seleccionadas; no cambia respecto al intermedio):** no válidas M_tot corta (las tres redes) y 𝓜 corta (M14.5b).
- **Nota operativa:** tras la enmienda 9, `m13_11_run_pe.py` intercalaba los regímenes con `zip` y omitía la última fila del corto y del medio (439170, 439770). Se completaron con `--row`. No afecta a ningún resultado.

### F.B. Veredictos (red primaria 4a-G3T; R = MSE de la red / varianza posterior media; H = 1 − 1/√R; IC 95 %)

| etiqueta | corto | medio | largo |
|---|---|---|---|
| 𝓜 | R 0,635 [0,493; 0,852]; H −0,26 [−0,42; −0,08] → **SIN MARGEN** | R 1,121 [0,832; 1,555]; H 0,06 [−0,10; 0,20] → no concluyente | R 10,73 [6,00; 26,88]; H 0,70 [0,59; 0,81] → **MARGEN RELEVANTE** |
| χ_eff | R 0,979 [0,836; 1,148]; H −0,01 [−0,09; **0,067**] → **SIN MARGEN** (en el límite) | R 1,028 [0,901; 1,189]; H 0,01 [−0,05; 0,083] → no concluyente | R 3,03 [2,32; 3,96]; H 0,43 [0,34; 0,50] → **MARGEN RELEVANTE** |
| M_tot (descriptivo) | 0,89 (G-NET no válida) | 1,32 [1,08; 1,65] | 3,61 [2,63; 5,18] |

**M14.5a y M14.5b** dan los mismos veredictos, salvo en χ_eff corto, que en las dos es **no concluyente** (extremo superior de H 0,075 y 0,074, frente al umbral de 0,07). En M14.5b, 𝓜 corta es «no válida (G-NET)».

**Cambios respecto al intermedio:**
- χ_eff corto pasa de no concluyente a «sin margen» en 4a-G3T, pero **en el límite**: el extremo superior de H (0,067) queda a 0,003 del umbral, y las otras dos redes no lo cruzan. Se informa como «sin margen, frágil».
- En 𝓜 corta, el IC de R excluye ahora 1 (R < 1 significativo): la red tiene menos error que la PE.
- El resto de veredictos se mantiene. Los IC se estrechan, sobre todo en el largo (𝓜: [5,6; 45] → [6,0; 26,9]).

### F.C. Secundarias (verificado)

- **R emparejado** (mismas filas, señal ROM; MSE de la red / MSE de la media posterior):

  | etiqueta | red | corto | medio | largo |
  |---|---|---|---|---|
  | 𝓜 | 4a-G3T | 0,60 [0,39; 0,90] | 1,39 [1,07; 1,79] | **2,71 [1,52; 7,03]** |
  | 𝓜 | M14.5a | 0,60 | 1,45 [1,14; 1,94] | 1,43 [0,75; 3,79] |
  | 𝓜 | M14.5b | 0,54 | 1,19 | 1,81 [1,25; 4,01] |
  | χ_eff | 4a-G3T | 1,05 | 0,93 | **3,36 [1,92; 5,72]** |
  | M_tot | 4a-G3T | 0,77 | 1,26 | 1,68 [0,96; 3,16] |

  Con más filas, el emparejado de 𝓜 largo (4a-G3T) sube de 1,64 a 2,71 y su IC excluye 1. χ_eff largo coincide en las dos medidas (3,0 y 3,4).

- **Σ_ii predicha / varianza posterior** (mediana por fila): ≈ 1,0 en corto; 1,2–1,3 en medio; en largo, 𝓜 4,9 (5a) y 4,3 (5b), M_tot ≈ 2,0–2,2, χ_eff ≈ 2,0–2,1.

### F.D. Lectura de los resultados

**Verificado (pre-registrado):**
1. **Señales largas (masa baja): margen relevante** en 𝓜 y en χ_eff, en las tres redes. La PE tiene ≈ 3 veces menos error cuadrático en χ_eff y entre ~3 (emparejado) y ~10 (R) en 𝓜.
2. **Señales cortas (masa alta): sin margen en 𝓜**, con la red significativamente mejor que la PE (R < 1). En χ_eff, sin margen o no concluyente según la red, con R ≈ 1.
3. **Señales medias: no concluyente** con 57 filas. R ≈ 1,0–1,1 y extremos superiores de H de 0,08–0,20. No se puede afirmar ni descartar un margen del 7–15 %.

**Hipótesis (no verificadas):**
- **R < 1 en el corto:** la PE no es exactamente el estimador bayesiano del generador; su prior de distancia p(d) ∝ 1/d² introduce una relación falsa entre amplitud y masa que, a masa alta (dominada por el prior), empuja las masas hacia abajo. A2 (3-12) mostró que, con M_tot entre 100 y 150, la media posterior tiene más sesgo que la red.
- **R (≈ 10) frente al emparejado (≈ 2,7) en 𝓜 largo:** con posteriores calibradas (media de z² ≈ 1 en el intermedio), las dos estiman lo mismo. La diferencia se atribuye a varianzas por fila muy desiguales con pocas filas. R es la medida pre-registrada; el emparejado es una cota inferior robusta del margen (existe un estimador, la media posterior, con ese error).
- **Origen del margen en señales largas:** la información de fase fina del inspiral, que la PE explota y la red no. Es la pregunta del borrador de M16.

### F.E. Consecuencias

- **El margen de mejora de la red está en las señales largas.** A masa alta, la red ya está en el límite (o por encima de esta referencia) y su sesgo es el bayesiano (A2).
- **M16** usa las **56 filas del régimen largo** de este banco (puerta D1).
- **Pendiente (descriptivo):** repetir A2 con las 169 filas.
