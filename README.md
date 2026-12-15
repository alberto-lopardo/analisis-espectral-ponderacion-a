# 🎛️ Análisis Espectral de Señal Acústica Sintética

**Ponderación A · Bandas de tercio de octava · Espectrograma · Transformada de Hilbert**

![Python](https://img.shields.io/badge/Python-3.x-blue) ![SciPy](https://img.shields.io/badge/SciPy-✓-informational) ![Librosa](https://img.shields.io/badge/Librosa-✓-informational) ![Matplotlib](https://img.shields.io/badge/Matplotlib-✓-informational) ![Norma](https://img.shields.io/badge/IEC%2061672--1-green)

![Dashboard de análisis espectral](https://github.com/alberto-lopardo/analisis-espectral-ponderacion-a/blob/main/analisis_espectral_fig1.png?raw=true)

> ⚠️ **Aviso:** proyecto de portafolio con señales **100 % sintéticas** generadas matemáticamente. No guarda relación con proyectos reales, clientes, metodologías propietarias ni datos confidenciales de empleadores actuales o anteriores. Las normativas citadas son de conocimiento público y su aplicación es meramente ilustrativa.

## 📋 Descripción

Pipeline de procesamiento digital de señales acústicas aplicado a un escenario urbano sintético. La señal compuesta simula tres fuentes características: ruido de tráfico de banda ancha, componente tonal de motor diésel con armónicos y un evento impulsivo tipo claxon.

El proyecto implementa desde cero el filtro de ponderación A conforme a IEC 61672-1 mediante transformada bilineal y muestra su efecto en el dominio de la frecuencia, comparando espectros FFT y bandas de tercio de octava ponderados y sin ponderar. La envolvente analítica mediante la transformada de Hilbert permite caracterizar el evento impulsivo.

## 🎯 Objetivos técnicos

- Generar señales acústicas sintéticas compuestas (banda ancha + tonal + impulsivo).
- Implementar el filtro de ponderación A (IEC 61672-1) desde la función de transferencia analítica.
- Calcular el espectro FFT con y sin ponderación e identificar componentes tonales.
- Analizar el espectro en bandas de tercio de octava (ISO 266).
- Generar el espectrograma STFT con escala logarítmica de frecuencia (con Librosa).
- Detectar y caracterizar el evento impulsivo mediante la transformada de Hilbert.
- Cuantificar la diferencia de ponderación ΔdBA banda por banda.

## 📊 Visualizaciones generadas

| Figura | Contenido |
|---|---|
| `analisis_espectral_fig1.png` | Dashboard de 6 paneles: dominio temporal, espectrograma, FFT, TOB, filtro A, zoom Hilbert |
| `analisis_espectral_fig2.png` | Comparativa FFT con anotaciones tonales + TOB con ΔdBA en doble eje Y |

## 🔬 Componentes de la señal sintética

```text
Componente 1 — Ruido de tráfico
  Ruido blanco → Butterworth banda 20–2000 Hz (orden 4, SOS)
  Amplitud: 0.30 (normalizada)

Componente 2 — Motor diésel (tonal)
  Fundamental 120 Hz + 2.º armónico 240 Hz + 3.º armónico 360 Hz
  Modulación de amplitud lenta (0.3 Hz) para simular aceleración

Componente 3 — Evento impulsivo (claxon)
  t = 5.0 s, duración 100 ms, portadora 1 kHz
  Ventana de Hanning para una envolvente realista
```

## 🧮 Filtro de ponderación A: implementación

El filtro se implementa desde la función de transferencia analítica normalizada (IEC 61672-1, Anexo E) con las frecuencias características de la norma:

```text
f1 = 20.598997 Hz    f2 = 107.65265 Hz
f3 = 737.86223 Hz    f4 = 12194.217 Hz
```

La conversión al dominio digital se hace con la transformada bilineal (`scipy.signal.bilinear`). La respuesta se valida contra los valores de referencia normativos en 8 frecuencias características (31.5 Hz → 8 kHz).

## ⚙️ Tecnologías

| Librería | Uso |
|---|---|
| NumPy | Generación de señales, FFT, operaciones matriciales |
| SciPy | Diseño de filtros (Butterworth, bilinear), Hilbert, freqz |
| Librosa | STFT, espectrograma, visualización con escala log |
| Matplotlib | Todas las visualizaciones (6 paneles + comparativa) |

## 🚀 Instalación y uso

```bash
# Clonar el repositorio
git clone https://github.com/alberto-lopardo/analisis-espectral-ponderacion-a.git
cd analisis-espectral-ponderacion-a

# Instalar dependencias
pip install numpy scipy librosa matplotlib

# Ejecutar
python analisis_espectral_acustico.py
```

El script imprime el reporte tabular de bandas TOB en consola y guarda las dos figuras junto al script.

## 📐 Normativa de referencia

- **IEC 61672-1:2013**: sonómetros, especificaciones; incluye la definición del filtro de ponderación A.
- **ISO 266:1997**: frecuencias preferidas para mediciones acústicas (bandas de octava y tercio de octava).

## 👤 Autor

**Alberto Lopardo**, Especialista en Acústica y Análisis de Señales · [LinkedIn](https://www.linkedin.com/in/alberto-lopardo-acustica/)

*Proyecto de portafolio con señales 100 % sintéticas, sin relación con mediciones reales.*
