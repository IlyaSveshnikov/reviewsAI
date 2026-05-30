import joblib
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

pipeline = joblib.load('model/sentiment_pipeline.pkl')

LABEL_MAP = {
    'positive': 'Позитивный',
    'negative': 'Негативный',
    'neutral': 'Нейтральный',
}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'Текст не передан'}), 400

    try:
        label = pipeline.predict([text])[0]
        confidence = float(pipeline.predict_proba([text])[0].max())
        return jsonify({
            'label': label,
            'label_ru': LABEL_MAP[label],
            'confidence': round(confidence, 4),
            'low_confidence': confidence < 0.5,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=False, port=5001)
