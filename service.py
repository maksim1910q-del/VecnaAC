import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify

# Создаем объект приложения - Gunicorn ищет именно переменную 'app'
app = Flask(__name__)

# Загружаем твою модель vecna_model.pkl
# Убедись, что файл модели лежит в той же папке на GitHub
try:
    model = joblib.load('vecna_model.pkl')
    print("Модель успешно загружена!")
except Exception as e:
    print(f"Ошибка при загрузке модели: {e}")

@app.route('/')
def health_check():
    return "VecnaAC Brain is Online!", 200

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Получаем JSON данные от твоего Java плагина
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({'error': 'No features provided'}), 400

        # Превращаем список цифр в таблицу (DataFrame) для нейросети
        features = pd.DataFrame([data['features']])
        
        # Предсказание: 0 (легит) или 1 (чит)
        prediction = model.predict(features)
        
        return jsonify({'result': int(prediction[0])})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# Этот блок важен для Render, так как он динамически назначает порт
if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
