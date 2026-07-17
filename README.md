🎛️ Análisis Espectral de Señal Acústica Sintética
Ponderación A · Bandas de Tercio de Octava · Espectrograma · Transformada de Hilbert
Python
SciPy
Librosa
Matplotlib
Norma

![image alt](https://github.com/alberto-lopardo/analisis-espectral-ponderacion-a/blob/main/analisis_espectral_fig1.png?raw=true)

⚠️ Aviso: Proyecto de portafolio con señales 100% sintéticas generadas
matemáticamente. No guarda relación con proyectos reales, clientes,
metodologías propietarias ni datos confidenciales de empleadores actuales
o anteriores. Las normativas citadas son de conocimiento público y su
aplicación es meramente ilustrativa.

📋 Descripción
Pipeline de procesamiento digital de señales acústicas aplicado a un escenario
urbano sintético. La señal compuesta simula tres fuentes características:
ruido de tráfico de banda ancha, componente tonal de motor diésel con armónicos,
y un evento impulsivo tipo claxon.

El proyecto implementa desde cero el filtro de ponderación A conforme a
IEC 61672-1 mediante transformada bilineal, y demuestra su efecto en el dominio
frecuencial comparando espectros FFT y bandas de tercio de octava ponderados
y sin ponderar. La envolvente analítica via transformada de Hilbert permite
caracterizar con precisión el evento impulsivo.

🎯 Objetivos Técnicos
Generar señales acústicas sintéticas compuestas (banda ancha + tonal + impulsivo)
Implementar el filtro de ponderación A (IEC 61672-1) desde la función de transferencia analítica
Calcular el espectro FFT con y sin ponderación e identificar componentes tonales
Analizar el espectro en bandas de tercio de octava (ISO 266)
Generar el espectrograma STFT con escala log-frecuencial (vía Librosa)
Detectar y caracterizar el evento impulsivo mediante la transformada de Hilbert
Cuantificar la diferencia de ponderación ΔdBA banda por banda
📊 Visualizaciones Generadas
Figura	Contenido
analisis_espectral_fig1.png	Dashboard 6 paneles: dominio temporal, espectrograma, FFT, TOB, filtro A, zoom Hilbert
analisis_espectral_fig2.png	Comparativa FFT con anotaciones tonales + TOB con ΔdBA en doble eje Y
🔬 Componentes de la Señal Sintética
Componente 1 — Ruido de tráfico
  Ruido blanco → Butterworth banda 20–2000 Hz (orden 4, SOS)
  Amplitud: 0.30 (normalizada)

Componente 2 — Motor diésel (tonal)
  Fundamental 120 Hz + 2° armónico 240 Hz + 3° armónico 360 Hz
  Modulación de amplitud lenta (0.3 Hz) para simular aceleración

Componente 3 — Evento impulsivo (claxon)
  t = 5.0 s, duración 100 ms, frecuencia portadora 1 kHz
  Ventana de Hanning para envolvente realista
🧮 Filtro de Ponderación A — Implementación
El filtro se implementa desde la función de transferencia analítica normalizada
(IEC 61672-1, Anexo E) con los cuatro polos de la norma:

f1 = 20.598997 Hz   f2 = 107.65265 Hz
f3 = 737.86223 Hz   f4 = 12194.217 Hz
Conversión al dominio digital mediante transformada bilineal (scipy.signal.bilinear).
La respuesta se valida contra los valores de referencia normativos a 8 frecuencias
características (31.5 Hz → 8 kHz).

⚙️ Tecnologías
Librería	Uso
NumPy	Generación de señales, FFT, operaciones matriciales
SciPy	Diseño de filtros (Butterworth, bilinear), Hilbert, freqz
Librosa	STFT, espectrograma, visualización con escala log
Matplotlib	Todas las visualizaciones (6 paneles + comparativa)
🚀 Instalación y Uso
# Clonar el repositorio
git clone https://github.com/alberto-lopardo/analisis-espectral-acustico.git
cd analisis-espectral-acustico

# Instalar dependencias
pip install numpy scipy librosa matplotlib

# Ejecutar
python analisis_espectral_acustico.py
El script imprime el reporte tabular de bandas TOB en consola y guarda
las dos figuras en el directorio de trabajo.

📐 Normativa de Referencia
IEC 61672-1:2013 — Sonómetros: especificaciones, incluye definición del filtro de ponderación A
ISO 266:1997 — Frecuencias preferidas para mediciones acústicas (bandas de octava y tercio de octava)
ISO 1996-2:2017 — Determinación de niveles de ruido ambiental (criterio de impulsividad)
👤 Autor
Alberto Lopardo — Especialista en Acústica y Análisis de Señales
LinkedIn

Proyecto de portafolio — señales 100% sintéticas — sin relación con mediciones reales.
