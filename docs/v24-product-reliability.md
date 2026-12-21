# V24: fiabilidad del producto con E0 congelado

No hay reentrenamiento, ajuste de umbral, cambio de etiquetas históricas
ni despliegue. V22.2 conserva `28eab91` y se mantiene pendiente de un
lote independiente autorizado. No repetir búsquedas ni auditorías.

1. **Respuesta fiable** (rama `feature/v24-response-reliability`):
   verificar la salida del modelo en el límite HTTP; resultados ausentes,
   inválidos, no finitos o de otra URL devuelven un error sin veredicto,
   nunca una clasificación por defecto. Conserva el cuerpo de los 200
   existentes y los errores 422/503/500. No deduce la decisión del valor
   redondeado: E0 la toma antes de redondear. No registrar URL o contenido
   de excepciones del modelo en rutas de error.
2. **Incertidumbre visible** (rama `feature/v24-uncertainty-ui`):
   distinguir análisis no disponible, vista previa y análisis válido;
   indicar que «no detectado» no significa que la URL sea segura. No
   mostrar un score no calibrado como porcentaje de probabilidad.
   Mantener la alerta cuando E0 la emite, con recomendaciones para
   verificar sin abrir enlaces. Sin duplicar controles de la extensión.
3. **Impacto de falsas alarmas** (pendiente): reutilizar el prototipo
   privado V22 de reportes. Antes de adopción, validar comprensión del
   aviso, ausencia de datos en reportes sin consentimiento y borrado
   explícito. No permitir que un reporte modifique E0 ni suprima
   alertas. No activar recogida real por defecto. Validar por separado
   la cobertura de V22.2 antes de cualquier afirmación de mejora del
   modelo o decisión de despliegue.
