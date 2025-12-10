from flask import Flask, request, render_template, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Load model và feature columns
try:
    model = pickle.load(open("flight_rf.pkl", "rb"))
    with open('feature_columns.pkl', 'rb') as f:
        feature_columns = pickle.load(f)
    print("Model loaded successfully!")
    print(f"Model expects {len(feature_columns)} features")
    print(f"Features: {feature_columns}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    feature_columns = None

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if model is None:
            return render_template('home.html', 
                                 prediction_text=" Error: Model chưa được train. Vui lòng chạy train_model.py trước!")
        
        # Lấy dữ liệu từ form
        dep_time = request.form["Dep_Time"]
        arrival_time = request.form["Arrival_Time"]
        airline = request.form['airline']
        source = request.form["Source"]
        destination = request.form["Destination"]
        total_stops = int(request.form["stops"])
        
        print(f"\n📝 Nhận dữ liệu từ form:")
        print(f"  Airline: {airline}")
        print(f"  Source: {source}")
        print(f"  Destination: {destination}")
        print(f"  Stops: {total_stops}")
        print(f"  Dep Time: {dep_time}")
        print(f"  Arr Time: {arrival_time}")
        
        # Parse datetime
        dep_datetime = pd.to_datetime(dep_time, format="%Y-%m-%dT%H:%M")
        arr_datetime = pd.to_datetime(arrival_time, format="%Y-%m-%dT%H:%M")
        
        # Extract features từ datetime
        journey_day = dep_datetime.day
        journey_month = dep_datetime.month
        journey_year = dep_datetime.year
        dep_hour = dep_datetime.hour
        dep_min = dep_datetime.minute
        arrival_hour = arr_datetime.hour
        arrival_min = arr_datetime.minute
        
        # Tính duration
        duration = arr_datetime - dep_datetime
        if duration.total_seconds() < 0:
            duration = duration + pd.Timedelta(days=1)
        
        duration_minutes = int(duration.total_seconds() / 60)
        duration_hours = duration_minutes // 60
        duration_mins = duration_minutes % 60
        
        print(f"\n⏱️ Duration: {duration_hours}h {duration_mins}m")
        
        # Tạo dictionary với tất cả features = 0
        features_dict = {}
        
        # Set các features cơ bản
        features_dict['Total_Stops'] = total_stops
        features_dict['Journey_day'] = journey_day
        features_dict['Journey_month'] = journey_month
        features_dict['Journey_year'] = journey_year
        features_dict['Dep_hour'] = dep_hour
        features_dict['Dep_min'] = dep_min
        features_dict['Arrival_hour'] = arrival_hour
        features_dict['Arrival_min'] = arrival_min
        features_dict['Duration_hours'] = duration_hours
        features_dict['Duration_mins'] = duration_mins
        
        # Set tất cả airline features = 0
        for col in feature_columns:
            if col.startswith('Airline_'):
                features_dict[col] = 0
        
        # Set airline được chọn = 1
        airline_col = f'Airline_{airline}'
        if airline_col in feature_columns:
            features_dict[airline_col] = 1
            print(f"✅ Set {airline_col} = 1")
        else:
            print(f"⚠️ Warning: {airline_col} not found in model features")
        
        # Set tất cả source features = 0
        for col in feature_columns:
            if col.startswith('Source_'):
                features_dict[col] = 0
        
        # Set source được chọn = 1
        source_col = f'Source_{source}'
        if source_col in feature_columns:
            features_dict[source_col] = 1
            print(f"✅ Set {source_col} = 1")
        else:
            print(f"⚠️ Warning: {source_col} not found in model features")
        
        # Set tất cả destination features = 0
        for col in feature_columns:
            if col.startswith('Destination_'):
                features_dict[col] = 0
        
        # Set destination được chọn = 1
        dest_col = f'Destination_{destination}'
        if dest_col in feature_columns:
            features_dict[dest_col] = 1
            print(f"✅ Set {dest_col} = 1")
        else:
            print(f"⚠️ Warning: {dest_col} not found in model features")
        
        # Tạo DataFrame với đúng thứ tự columns
        input_data = []
        for col in feature_columns:
            if col in features_dict:
                input_data.append(features_dict[col])
            else:
                input_data.append(0)
                print(f"⚠️ Missing feature {col}, set to 0")
        
        print(f"\n🔢 Input data length: {len(input_data)}")
        print(f"Expected features: {len(feature_columns)}")
        
        # Chuyển thành array 2D
        input_array = np.array(input_data).reshape(1, -1)
        
        # Predict
        prediction = model.predict(input_array)
        output = round(prediction[0], 2)
        
        print(f"\n✅ Prediction: ₹{output:,.2f}")
        
        return render_template('home.html', 
                             prediction_text=f"💰 Giá vé dự đoán: ₹{output:,.2f}")
    
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return render_template('home.html', 
                             prediction_text=f"❌ Lỗi: {str(e)}")

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        # Similar logic as above but return JSON
        return jsonify({"price": 0, "error": "Not implemented yet"})
    except Exception as e:
        return jsonify({"price": None, "error": str(e)})

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)