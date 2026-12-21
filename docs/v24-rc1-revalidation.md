# Revalidación de V24-RC1 desde 7506537

El punto de partida fue `750653705540fb93dbb8e02da360125c648b3f32`.
El código ejecutado en laboratorio sigue basado en el corte integrado de
`develop`, `e9f1acc76a94f461818a012d579771c7d1f3b82c`. No se modifica la
extensión `18b7c0ee5725b91edd539c287a975f37fb5d1c3a`.

## Regresión y CI

| Comprobación local | Resultado |
| --- | --- |
| FastAPI | 36 / 36 |
| ML | 1.327 pruebas y 14 subpruebas aprobadas |
| LUC 0.8.1 | Smoke de versión y 73 / 73 |
| Contrato FastAPI/web/extensión | 13 / 13, incluida la extensión local |
| Informe web, contrato defensivo y feedback sintético | 21 / 21 |
| Lint y build web | Aprobados |
| Extensión: suite existente | 821 / 821 en 49 archivos; ESLint, TypeScript y builds Chrome MV3 / Firefox MV2 aprobados |

Se verificó en GitHub que `develop` seguía en el corte exacto `e9f1acc`,
con [Project CI 50773402566](https://github.com/Sergiito13/phishguard-ai/actions/runs/50773402566)
en verde (Python, Web y gate). No es una ejecución de GitHub Actions sobre
la rama candidata: esta sigue local mientras haya controles pendientes.

## Navegadores

- **Edge:** aprobado el caso antes pendiente de recuperación real de 503 a
  200 en el popup de barra. Se reabrió en el mismo perfil tras 22,5 s y se
  hizo un nuevo análisis manual. Exactamente dos peticiones al fixture y
  ningún veredicto durante el 503. Esto no equivale a dejar el popup
  continuamente abierto. Véase [evidencia de Edge](v24-rc-edge-recovery.md).
- **Firefox:** versión instalada 162.0.1, compilación MV2 y autoprueba del
  runner aprobadas. El control de pantalla se detuvo porque la herramienta
  no admite aplicar su política de navegación a Firefox en Windows.
  No se confirmó la ejecución del popup; no se cambió la política del
  navegador ni se intentó eludir el bloqueo. Se necesita un operador
  en la sesión asistida.

### Cerrar Firefox sin usar el perfil personal

Desde el checkout aislado de la extensión, ejecutar
`bun scripts/browser-validation/firefox.mjs` en una terminal interactiva.
El comando arranca solo fixtures de loopback y crea un perfil temporal;
si los puertos 8000–8002 están ocupados, no detener otros servicios.
En otra terminal, abrir Firefox con el comando de perfil que imprime.
En `about:debugging` → «Este Firefox» → «Cargar complemento temporal»,
elegir el `manifest.json` del build Firefox MV2 que indica el runner.
Usar el popup real de la barra y los casos guiados, sin iniciar sesión
ni conceder permisos opcionales. Registrar lo observado, sin marcar
`PASS` si no se vio. El runner conserva `browser-results.json` y verifica
los contadores de peticiones. No se cuenta una pestaña abierta directamente
a `popup.html` como prueba de la interfaz de barra.

V22.2 continúa en pausa. Sin despliegue, entrenamiento ni publicación
de artefactos privados.


## Carga de E0 y decisión

FastAPI carga por defecto el archivo versionado `ml/models/hgb_baseline.joblib`.
Se verificó que el archivo local exacto coincide con el blob de la candidata.
Es el HistGradientBoosting `0.1.0-experimental`, con 20 variables, sin
calibración y con un umbral diferente del E0 archivado. No se verificó la
identidad de ningún despliegue. Véase [detalle del cargador](v24-rc1-ordinary-e0-loader.md).

La repetición aislada **cerró la comprobación del cargador normal**.
El archivo E0 sin envolver deserializa a un estimador y no a un `dict`.
El cargador produjo exactamente `ValueError: Invalid model package`.
El error genérico del primer ensayo no fue evidencia de este rechazo:
esta vez se reprodujo deliberadamente y se observó en el cargador.

Se construyeron dos paquetes temporales idénticos a nivel de bytes a partir
del E0 verificado y sus metadatos de entrada y umbral archivados. No se
reajustó el estimador y no se añadió un identificador de despliegue que el
archivo no contiene (el servicio devuelve `unknown`). Los paquetes se
probaron fuera de Git y se retiraron. El cargador y las rutas de la API
se ejecutaron sin sustituciones. Las probabilidades del estimador y los
veredictos coincidieron con E0 directo en 3 casos sintéticos; **61/61**
respuestas HTTP reales sobre loopback coincidieron con la referencia.
Medidas locales: escucha→`/health` **129,1 ms** (no incluye inicio de
Windows ni todo el proceso), primera inferencia **40,2 ms** y p95 caliente
**6,06 ms** (60 peticiones). El pico residente fue **186,5 MiB**.

Se añadieron 4 pruebas públicas con estimadores ficticios: rechazo del
objeto suelto, orden de variables y las dos clasificaciones tras recargar.
La suite local de FastAPI queda en **40/40**. CI no necesita los pesos
privados ni sustituye el ensayo de E0.

**Candidata de laboratorio; revisión en borrador, sin merge ni despliegue.**
Queda pendiente observar el popup real de Firefox en la sesión asistida.
