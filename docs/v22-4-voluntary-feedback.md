# V22.4: reporte voluntario de falsas alarmas

Prototipo aislado bajo `experiments/v22-feedback/`. Abrir `index.html` como archivo
local, seleccionar un motivo, revisar la vista previa y marcar voluntariamente
la casilla antes de guardar. «Borrar» elimina tanto el borrador como el reporte.
No hay formulario de envío ni backend; no abrir páginas sospechosas.

- Datos permitidos: marcador fijo de fixture y un motivo de una lista cerrada.
  No consume la página activa ni recibe URL, dominio, historial, identificadores,
  credenciales, texto libre o archivos. El reporte no modifica ninguna alerta.
- Consentimiento desmarcado por defecto y restablecido al cambiar el motivo.
  El JSON visto antes de confirmar es exactamente el que se guarda.
- Un reporte a la vez, solo en memoria de la pestaña. Caduca a los 60 segundos:
  cada lectura comprueba la caducidad; en la UI un temporizador limpia el estado
  como mejor esfuerzo (el navegador puede suspender la pestaña). Borrado manual
  y al abandonar la página; sin almacenamiento, telemetría ni red.
- Comprobación reproducible: `node --test experiments/v22-feedback/feedback.test.cjs`.
  La prueba de interfaz ejecuta los scripts reales con un DOM simulado; no
  certifica accesibilidad ni comportamiento en todos los navegadores.

Una futura fase de integración requeriría aprobación separada, demostrar la
minimización en el cliente y el servidor, decidir volumen/plazo de retención,
autorizar quién revisa y garantizar borrado verificable sin crear un perfil.
El reporte es señal de revisión, no verdad de etiqueta ni permiso para incluir
registros en corpus. No activar recogida ni alimentar aprendizaje automático.
