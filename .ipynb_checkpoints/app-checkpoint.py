import gradio as gr
import numpy as np
import pandas as pd
import joblib

# Load models 
models = {
    'appliance_model': joblib.load('models/model_appliances.pkl'),
    'lights_clf': joblib.load('models/model_lights_clf.pkl'),
    'lights_reg': joblib.load('models/model_lights_reg.pkl'),
    'feature_names': joblib.load('models/feature_names.pkl')
}

# Prediction function
def predict(hour, day_of_week, month,
            t1, t2, t3, t_others,
            t_out, rh_out, windspeed, visibility, press, tdewpoint,
            lag1, lag6, lag144):

    is_weekend = 1 if day_of_week >= 5 else 0
    t_indoor_avg = np.mean([t1, t2, t3] + [t_others]*6)
    rh_indoor_avg = 50.0
    t_diff = t_indoor_avg - t_out

    roll_mean_6 = (lag1 + lag6) / 2
    roll_std_6 = abs(lag1 - lag6) / 2
    roll_mean_36 = lag6

    feature_values = {
        'Appliances': lag1, 'lights': 0,
        'T1': t1, 'RH_1': rh_indoor_avg, 'T2': t2, 'RH_2': rh_indoor_avg,
        'T3': t3, 'RH_3': rh_indoor_avg, 'T4': t_others, 'RH_4': rh_indoor_avg,
        'T5': t_others, 'RH_5': rh_indoor_avg, 'T6': t_others, 'RH_6': rh_indoor_avg,
        'T7': t_others, 'RH_7': rh_indoor_avg, 'T8': t_others, 'RH_8': rh_indoor_avg,
        'T9': t_others, 'RH_9': rh_indoor_avg,
        'T_out': t_out, 'Press_mm_hg': press, 'RH_out': rh_out,
        'Windspeed': windspeed, 'Visibility': visibility, 'Tdewpoint': tdewpoint,
        'hour': hour, 'day_of_week': day_of_week, 'month': month,
        'is_weekend': is_weekend, 'T_indoor_avg': t_indoor_avg,
        'RH_indoor_avg': rh_indoor_avg, 'T_diff': t_diff,
        'Appliances_lag1': lag1, 'Appliances_lag6': lag6, 'Appliances_lag144': lag144,
        'Appliances_roll_mean_6': roll_mean_6,
        'Appliances_roll_std_6': roll_std_6,
        'Appliances_roll_mean_36': roll_mean_36,
    }

    X = pd.DataFrame([{k: feature_values.get(k, 0) for k in models['feature_names']}])

    # Predictions
    app_pred = max(0, np.expm1(models['appliance_model'].predict(X)[0]))

    lights_on = models['lights_clf'].predict(X)[0]
    if lights_on:
        lights_pred = max(0, np.expm1(models['lights_reg'].predict(X)[0]))
    else:
        lights_pred = 0.0

    total = app_pred + lights_pred
    daily_est = total * 144 / 1000

    # Interpretation 
    if app_pred > 150:
        insight = " High usage — HVAC or heavy appliances likely running"
    elif app_pred > 80:
        insight = " Moderate usage — typical household activity"
    else:
        insight = " Low usage — minimal activity"

    lights_status = " ON" if lights_on else " OFF"

    return round(app_pred,1), round(lights_pred,1), round(total,1), round(daily_est,2), insight, lights_status


# UI Layout 
with gr.Blocks(title=" Energy Prediction App") as app:

    gr.Markdown("# Household Energy Consumption Predictor")
    gr.Markdown("Predict appliance and lights energy usage based on current conditions.")

    with gr.Row():

        with gr.Column():
            gr.Markdown("###  Inputs")

            hour = gr.Slider(0, 23, value=19, label="Hour")
            day_of_week = gr.Slider(0, 6, value=2, label="Day of Week")
            month = gr.Slider(1, 5, value=3, label="Month")

            t1 = gr.Slider(15, 30, value=20, label="Kitchen Temp")
            t2 = gr.Slider(15, 30, value=21, label="Living Room Temp")
            t3 = gr.Slider(15, 30, value=20, label="Laundry Temp")
            t_others = gr.Slider(15, 30, value=20, label="Other Rooms Avg")

            t_out = gr.Slider(-5, 35, value=8, label="Outdoor Temp")
            rh_out = gr.Slider(10, 100, value=65, label="Outdoor Humidity")
            windspeed = gr.Slider(0, 15, value=3, label="Windspeed")
            visibility = gr.Slider(1, 70, value=30, label="Visibility")
            press = gr.Slider(729, 772, value=755, label="Pressure")
            tdewpoint = gr.Slider(-10, 20, value=4, label="Dew Point")

            lag1 = gr.Slider(0, 400, value=80, label="Energy 10 min ago")
            lag6 = gr.Slider(0, 400, value=70, label="Energy 1 hour ago")
            lag144 = gr.Slider(0, 400, value=75, label="Energy 24 hrs ago")

            btn = gr.Button(" Predict")

        with gr.Column():
            gr.Markdown("###  Predictions")

            out1 = gr.Number(label="Appliances (Wh)")
            out2 = gr.Number(label="Lights (Wh)")
            out3 = gr.Number(label="Total (Wh)")
            out4 = gr.Number(label="Estimated Daily (kWh)")

            insight = gr.Textbox(label="Model Insight")
            light_status = gr.Textbox(label="Lights Status")

    btn.click(
        predict,
        inputs=[hour, day_of_week, month,
                t1, t2, t3, t_others,
                t_out, rh_out, windspeed, visibility, press, tdewpoint,
                lag1, lag6, lag144],
        outputs=[out1, out2, out3, out4, insight, light_status]
    )

app.launch()