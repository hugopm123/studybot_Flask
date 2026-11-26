"""Flask carga una sola vez el SVM ya entrenado."""
import os
from flask import Flask, render_template, request
from prediction import FEATURES, load_model, predict_place

app = Flask(__name__)
model = load_model()

FEATURE_LABELS = {
    'silencio': 'Silencio',
    'sombra': 'Sombra',
    'aire_acondicionado': 'Aire acondicionado',
    'soporte_para_trabajar': 'Soporte para trabajar',
    'asientos': 'Asientos',
    'asientos_comodos': 'Asientos cómodos',
    'enchufes': 'Enchufes',
    'flujo_personas': 'Flujo de personas',
    'banos_cerca': 'Baños cerca',
    'cafeteria_cerca': 'Cafetería cerca',
    'internet_wifi': 'Internet Wi-Fi',
}


@app.route('/', methods=['GET', 'POST'])
def index():
    values = {name: '0' for name in FEATURES}
    result = error = None
    status = 200
    if request.method == 'POST':
        values = {name: request.form.get(name, '') for name in FEATURES}
        try:
            result = predict_place(values, model)
        except ValueError as exc:
            error = str(exc)
            status = 400
    return render_template('index.html', features=FEATURES,
                           labels=FEATURE_LABELS, values=values,
                           result=result, error=error), status


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    host = '0.0.0.0' if 'PORT' in os.environ else '127.0.0.1'
    app.run(host=host, port=port, debug=False)
