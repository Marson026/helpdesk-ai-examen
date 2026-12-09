# 🎫 HelpDesk AI — Enrutador Inteligente de Tickets

### 🔗 Aplicación desplegada: **[https://enrutador-tickets-uth.streamlit.app](https://enrutador-tickets-uth.streamlit.app)**

**Asignatura:** Computación en la Nube — Ing. Asalia Zavala
**Estudiante:** Marlon Jared Saenz Blanco — 202230010131
**Opción:** B — Procesamiento de Lenguaje Natural (NLP)

## Descripción del servicio

Servicio web en la nube donde un agente de soporte pega el correo, la queja o el ticket de un cliente en español. La aplicación:

1. **Enruta** el ticket al departamento responsable (Soporte Técnico, Soporte de TI, Facturación y Pagos, Soporte de Producto, Atención al Cliente, etc.) usando una red neuronal.
2. Asigna una **prioridad** (Alta, Media o Baja) con la segunda salida del modelo, y la eleva automáticamente si el texto contiene palabras críticas (urgente, caído, fraude…).
3. Indica el **tiempo máximo de respuesta** y la **acción recomendada** para el agente.
4. Genera una **respuesta sugerida** lista para enviar al cliente, que se puede editar y descargar.
5. Envía a **revisión manual** los tickets con confianza baja y lleva una **bandeja** de tickets descargable en CSV.

## Flujo en la nube

| Etapa | Herramienta | Resultado |
|---|---|---|
| Datos | Kaggle — [Customer Support Ticket Dataset](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets) | 812 tickets en español etiquetados con departamento y prioridad |
| Modelo | Google Colab (GPU T4) | `notebook_examen.ipynb` ejecutado, `modelo.keras`, `tokenizador.json` |
| Repositorio | GitHub | Este repositorio |
| Servicio web | Streamlit Community Cloud | `app.py` |

## Modelo

- Limpieza del texto (asunto + cuerpo del correo), eliminación de nulos y duplicados, tokenización con `TextVectorization` (`max_length` = 150) y división 80/20 estratificada.
- Red neuronal en TensorFlow/Keras con dos salidas: `Embedding` → `GlobalAveragePooling1D` → `Dense(128)` + `Dropout` → `Dense(softmax)` para **departamento** y `Dense(softmax)` para **prioridad**.
- Optimizador Adam, pérdida `sparse_categorical_crossentropy`, entrenamiento en GPU con parada temprana.
- Evaluación: Accuracy, reporte de clasificación con F1-Score, matrices de confusión y prueba con 3 tickets redactados manualmente.

| Métrica (conjunto de prueba) | Departamento | Prioridad |
|---|---|---|
| Accuracy | 57.7% | 61.4% |

## Estructura del repositorio

```
├── app.py                  # Aplicación web en Streamlit
├── notebook_examen.ipynb   # Notebook ejecutado en Google Colab
├── modelo.keras            # Modelo entrenado
├── tokenizador.json        # Vocabulario, longitud máxima y etiquetas para la inferencia
├── requirements.txt        # Librerías para la nube
└── README.md
```

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```
