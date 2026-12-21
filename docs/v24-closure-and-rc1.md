# Cierre de V24 y preparación de V24-RC1

> Esta página conserva el cierre inicial. Para el estado posterior a 7506537,
> consultar la [revalidación de RC1](v24-rc1-revalidation.md).

V24 queda cerrada como línea de desarrollo de producto. El corte integrado es
`e9f1acc76a94f461818a012d579771c7d1f3b82c` en `develop`. No es una autorización de despliegue.

| Fase | Entrega | Merge |
| --- | --- | --- |
| 24.1 | API: errores sin veredicto; validación estricta de la respuesta | #18, `9a316d4` |
| 24.2 | Web: puntuación sin calibrar, resultado neutro y servicio no disponible | #19, `5d0da71` |
| 24.3 | Pruebas del consentimiento, vista previa exacta, retirada y borrado en el prototipo local | #20, `8578386` |
| 24.4 | Contrato sintético de FastAPI, web y cliente de la extensión | #21, `e9f1acc` |
| 24.5 | Regresiones sintéticas incorporadas a Project CI | #17, `0465df3` |

[Project CI del corte](https://github.com/Sergiito13/phishguard-ai/actions/runs/50773402566):
backend 36 pruebas, LUC 73, web 21; contrato API/web 7 y una extensión
omitida de forma intencional en CI (checkout separado). El CI compiló y pasó
lint. Estos resultados no miden la tasa real de falsas alarmas ni la
generalización de E0. V22.2 conserva `28eab91` y sigue en pausa hasta que haya
datos independientes válidos y autorizados.

## Candidata privada V24-RC1

- **Monorepo:** corte exacto anterior. Los commits de la rama de candidata
  añaden documentación y validaciones, sin modificar el código ejecutado.
- **Extensión:** validar el commit local `18b7c0ee5725b91edd539c287a975f37fb5d1c3a`
  aparte, sin integrar ni replicar las pruebas ya hechas de privacidad. Ninguna
  compilación local se distribuye a usuarios ni a tiendas.
- **Reversión conocida del laboratorio:** monorepo `73968033731ee7e82b2ff996bf06f0a98b658615`,
  anterior a los cinco PR. No implica que sea el corte de producción.
- **Identidad:** V24-RC1 identifica los cortes y las evidencias del laboratorio.
  No se cambian números de versión de API o extensión, ni se crea etiqueta pública.
- **Datos:** únicamente casos sintéticos; URL de prueba con dominio reservado.
  No se guarda telemetría real, no se reentrena E0, no se toca su umbral ni TRAIN.
  Los paquetes locales del modelo, los ZIP y los perfiles se mantienen fuera de Git.

## Actualización y recuperación en laboratorio

1. Confirmar el corte anterior y el de la candidata, la compatibilidad del
   entorno y la integridad del paquete del modelo confiable. No cargar artefactos
   de origen no verificado. Mantener el paquete del modelo independiente de
   ambos árboles de código. No confundir el paquete habitual del servicio con el
   estimador archivado de E0 si su identidad no coincide.
2. Crear dos árboles de trabajo limpios. Para cada frontend, instalar desde su
   lockfile y ejecutar `npm run build` con `VITE_ANALYSIS_MODE=api`. Para este
   ensayo, fijar `VITE_API_BASE_URL=http://127.0.0.1:18754`. Conservar el HTML
   **junto con** los assets de cada build, no sobrescribirlos por separado.
   Conservar los paquetes y sus digests de integridad en privado.
3. Ejecutar el script
   `experiments/v24-rc/rehearse_rollback.py --previous <anterior> --candidate <candidata> --trusted-package <paquete-local-verificado>`
   con el intérprete de la API. Arranca un proceso a la vez sobre loopback y
   verifica que el HTML entregue su JS correcto. El ensayo no navega por
   Internet, no escribe el paquete y no usa perfiles ni instalaciones reales.
   En este ensayo Windows: Python 3.12.2, FastAPI 0.165.0, Uvicorn 0.54.0,
   Pydantic 2.14.4, scikit-learn 1.9.1, joblib 1.6.0; Node 22.17.0, Vite 8.3.8.
   El frontend se construyó con dependencias locales del mismo lockfile.
4. Promover **solo** si tanto el frontend como el análisis sintético funcionan.
   `GET /api/v1/health` es un control de que el servicio está vivo, **no**
   confirma que se pueda inferir. Exigir un `POST /api/v1/analyze` exitoso,
   con metadatos completos y sin exponer el caso de prueba. En el ensayo
   provocamos una ausencia real del paquete mediante una ruta inexistente
   en un directorio temporal; **health 200 / analyze 503**, sin veredicto.
5. Ante la regresión, parar el proceso iniciado por el ensayo, volver a
   encender el backend anterior y restaurar el build web completo, sin tocar
   el modelo ni borrar almacenamiento. Repetir ambas comprobaciones y
   verificar el JS anterior exacto. En navegador real usar un perfil temporal;
   no reinstalar sobre el perfil habitual. Para una eventual publicación,
   la recuperación de la extensión dependerá del procedimiento de cada tienda;
   este documento no autoriza ni verifica tal publicación.

**Resultado del ensayo de reversión:** anterior HTTP 200 / candidata 200 /
candidata sin paquete 503 / anterior restaurado 200. Se recuperó el bundle
anterior exacto y el mismo resultado sintético; integridad del paquete
sin cambios. La prueba usó el paquete local habitual, **no** lo identifica
como el E0 experimental archivado.


## Paquetes y decisión

Se guardaron cuatro ZIP privados: `web-rc1.zip`, `web-previous.zip`,
`extension-chrome-mv3-rc1.zip` y `extension-firefox-mv2-rc1.zip`.
Se verificaron los cuatro contra `SHA256SUMS.txt`. Los ZIP de extensión
contienen el manifiesto en la raíz y proceden del mismo commit de extensión,
sin cambios de código ni de permisos. Los builds web son de laboratorio,
configurados para loopback: no son paquetes para publicar.

El [ensayo HTTP de E0](v24-rc-e0-loopback.md) verificó el estimador archivado
con el umbral intacto mediante un adaptador en memoria. En 120 peticiones
secuenciales con caché: p50 **6,632 ms** y p95 **8,241 ms**; pico de memoria
residente del proceso **187,6 MiB**. Con la caché de aplicación vacía (5
peticiones), p95 **748,085 ms**, que en una muestra tan pequeña es el máximo
y no equivale a cinco arranques de proceso independientes.

**Decisión: candidata de laboratorio, no autorizada para producción.** Antes
de una promoción que pretenda usar E0, hay que acreditar y probar un paquete
de servicio que cargue exactamente ese E0 por la ruta normal, sin modificar
ni entrenar el estimador. La prueba de reversión con el paquete habitual y la
prueba HTTP de E0 en memoria se conservan como evidencias distintas. También
queda pendiente la comprobación del popup real en Firefox con un perfil
aislado y carga temporal; tener el build MV2 no equivale a haberlo ejecutado.


## Regresión de la candidata

En el entorno Windows de RC1: **36/36** pruebas locales de backend,
**15/15** de contrato e informe web y lint sin errores. La compilación
del frontend y los builds MV3/MV2 terminaron correctamente.

En Chrome **159.0.8154.108** y Edge **159.0.4402.72** se verificaron
**6/6 casos por navegador** en la interfaz web real con fixture loopback:
dos veredictos 200, errores 422/500/503 sin veredicto y recuperación.
La extensión se cargó sin empaquetar en un perfil temporal de Edge, y
se abrió desde la acción real de la barra. Pasaron los dos veredictos
200 y los estados 422/500/503 sin veredicto, con mensaje específico de
modelo no disponible para 503. Este recorrido no usó E0 ni el perfil
habitual. E0 se comprobó por separado contra la ruta FastAPI real.

La transición del popup de Edge de 503 a 200 queda sin verificar: la prueba
aislada agotó su tiempo de espera al intentar recuperar el análisis.
No se acepta como prueba de una regresión ni de recuperación exitosa.
Para cerrar esa fila, mantener el perfil temporal, restaurar la respuesta
200 del fixture, respetar el tiempo de espera de la extensión y confirmar
en el popup un nuevo resultado y una nueva petición, sin reciclar un veredicto.
