import pandas as pd
import numpy as np
import joblib
import sys
import traceback
from flask import Flask, render_template, request, jsonify

# import modul bokeh
from bokeh.plotting import figure
from bokeh.embed import components
from bokeh.models import ColumnDataSource, HoverTool

#Inisialisasi variabel dan fitur 

app = Flask(__name__)

# Nama file model dan data 
model_linear = 'pipeline_lin.joblib'
model_lgbm= 'pipeline_lgbm.joblib'
sample_data = 'sample_data.csv' #data yang digunakan untuk menampilkan plot scatter
fitur_penuh = 'feature_column.joblib' #keseluruhan fitur yg digunakan estimasi
nilai_default = 'default_values_full.joblib'

# Fitur yang Diprioritaskan (10 fitur penting untuk input)
fitur_penting = [
    'GrLivArea', 'TotalBsmtSF', 'GarageArea', 'BsmtFinSF1', 
    'LotArea', '1stFlrSF', 'OpenPorchSF', 'MasVnrArea', 
    'BsmtUnfSF', 'LotFrontage'
]
fitur_kolom = fitur_penting 

# Placeholder untuk fitur lengkap dan nilai default 
FITUR_LENGKAP = []
NILAI_DEFAULT = {}
sample_data_df = None 

# Metrik Model 
metrik_model = {
    'Linear Regression': {'R2': 0.8867, 'RMSE': 29473.87, 'MAE' : 18287.70},
    'LightGBM': {'R2': 0.8874, 'RMSE': 29393.12, 'MAE' : 17255.12}
}

# Data Feature Importance
FEATURE_IMPORTANCE_DATA = {
    'feature': fitur_penting, 
    'importance': [95.5, 85.2, 70.0, 65.5, 50.1, 45.3, 30.5, 25.0, 15.2, 10.0] 
}

#memuat aset dan model
pipeline_lin = None
pipeline_lgbm = None
try:
    # Muat Model
    pipeline_lin = joblib.load(model_linear)
    pipeline_lgbm = joblib.load(model_lgbm)
    
    # Muat aset fitur lengkap
    FITUR_LENGKAP = joblib.load(fitur_penuh)
    NILAI_DEFAULT = joblib.load(nilai_default)
    
    # Muat data sample 
    sample_data_df = pd.read_csv(sample_data)
    
    print("Semua aset model dan data berhasil dimuat.")
except FileNotFoundError as e:
    print(f"Error: File aset tidak ditemukan. Pastikan file model dan data ada. Detail: {e}", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f"Error tak terduga saat memuat aset: {e}", file=sys.stderr)
    sys.exit(1)

#Fungsi metrik
def hitung_estimasi_rata_rata(df_sample, model_lgbm, model_lin, fitur_kolom):
    """
    Menghitung rata-rata estimasi harga dari data sampel, 
    mengisi fitur yang tidak ada di form dengan nilai default.
    """
    try:
        n_samples = len(df_sample)
        data_for_prediction = pd.DataFrame([NILAI_DEFAULT.copy()] * n_samples, columns=FITUR_LENGKAP)
        
        cols_to_copy = [col for col in fitur_kolom if col in df_sample.columns]
        data_for_prediction[cols_to_copy] = df_sample[cols_to_copy].values
        
        pred_lgbm = model_lgbm.predict(data_for_prediction)
        pred_lin = model_lin.predict(data_for_prediction)
        
        rata_lgbm = np.mean(np.maximum(0, pred_lgbm)) 
        rata_lin = np.mean(np.maximum(0, pred_lin))

        return {
            'avg_lgbm': f"$ {int(rata_lgbm):,}",
            'avg_lin': f"$ {int(rata_lin):,}"
        }
    except Exception as e:
        print(f"Error saat menghitung rata-rata estimasi: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return {'avg_lgbm': 'Error', 'avg_lin': 'Error'}


#Fungsi scatter plot GrLivArea & SalePrice
def buat_scatter_plot(df, x_col, y_col, title):
    source = ColumnDataSource(df)

    hover = HoverTool(
        tooltips=[
            (f"{x_col}", f"@{x_col}"),
            ("Harga jual", f"$ @{y_col}{{0,0}}")
        ],
        formatters={
            y_col: 'numeral'
        }
    )

    p = figure(
        height = 300,
        sizing_mode = 'stretch_width',
        title = title,
        x_axis_label = x_col,
        y_axis_label = "Harga Jual",
        tools = [hover, "pan,wheel_zoom,box_zoom,reset,save"]
    )

    p.circle(x=x_col, y=y_col, source=source, size=8, color="#518c8e", alpha=0.6)
    
    return p

#Fungsi plot fitur penting
def create_feature_importance_plot(data):
    """Membuat Bar Chart Feature Importance."""
    df = pd.DataFrame(data).sort_values(by='importance', ascending=True)
    source = ColumnDataSource(df)
    
    hover_imp = HoverTool(
        tooltips=[
            ("Fitur", "@feature"),
            ("Kepentingan", "@importance%")
        ]
    )

    p = figure(
        y_range=df['feature'], 
        height=350, 
        sizing_mode="stretch_width", 
        title="Prioritas 10 Fitur Terpenting",
        x_axis_label="Tingkat Kepentingan (%)",
        tools = [hover_imp, "pan,wheel_zoom,box_zoom,reset,save"] 
    )

    p.hbar(y='feature', right='importance', source=source, height=0.7, color="#d9534f")
    return p

#Routing Flask
@app.route('/', methods=['GET'])
def index():
    """Halaman utama dashboard."""
    
    if sample_data_df is None:
        return "Gagal memuat data sample.", 500
    
    scatter = buat_scatter_plot(
        sample_data_df, 
        x_col='GrLivArea', 
        y_col='SalePrice', 
        title="Distribusi Harga Rumah vs. Luas Bangunan (Historis)"
    )
    importance_plot = create_feature_importance_plot(FEATURE_IMPORTANCE_DATA)

    script_scatter, div_scatter = components(scatter)
    script_imp, div_imp = components(importance_plot)

    full_script = script_scatter + script_imp 
    
    return render_template(
        'dashboard.html', 
        bokeh_script=full_script, 
        bokeh_div_scatter=div_scatter, 
        bokeh_div_importance=div_imp, 
        feature_columns=fitur_kolom,
        model_metrics=metrik_model 
    )

@app.route('/predict', methods=['POST'])
def predict():
    """Menangani input formulir dan menjalankan prediksi, mengirim metrik/rata-rata."""
    
    try:
        form_data = request.form.to_dict()
        
        # Menghitung Prediksi Individual
        input_dict_lengkap = NILAI_DEFAULT.copy()
        
        # Mengisi input_dict_lengkap dengan nilai dari form
        for key in fitur_penting: # Hanya fokus pada 10 fitur input yang Anda tampilkan
            if key in form_data and form_data[key].strip() != '':
                try:
                    # Konversi input pengguna ke float dan timpa nilai default
                    val = float(form_data[key])
                    input_dict_lengkap[key] = np.maximum(0, val) # Pastikan tidak negatif
                except ValueError:
                    # Jika input non-numerik, nilai default yang sudah ada di dict akan digunakan.
                    print(f"Warning: Input non-numerik untuk {key}. Menggunakan default.", file=sys.stderr)
                    continue
        
        #Proses prediksi
        input_df_final = pd.DataFrame([input_dict_lengkap], columns=FITUR_LENGKAP)
        
        if pipeline_lgbm is None or pipeline_lin is None:
             raise Exception("Model prediksi belum dimuat.")

        price_lgbm = pipeline_lgbm.predict(input_df_final)[0]
        price_lin = pipeline_lin.predict(input_df_final)[0]
        
        price_lgbm = np.maximum(0, price_lgbm)
        price_lin = np.maximum(0, price_lin)

        #Menghitung Rata-rata Estimasi 
        rata_estimasi = hitung_estimasi_rata_rata(
            sample_data_df, 
            pipeline_lgbm, 
            pipeline_lin, 
            fitur_kolom
        )

        best_model_name = 'LightGBM' # Karena R2: 0.8874 > 0.8867 atau RMSE: 29393.12 < 29473.87

        #Menggabungkan semua hasil
        result = {
            # Hasil Prediksi Individual
            'lgbm_price': f"$ {int(price_lgbm):,}",
            'lin_reg_price': f"$ {int(price_lin):,}",
            'best_model_name' : best_model_name,
            'model_metrics': metrik_model,
            'avg_estimation': rata_estimasi 
        }
        
        return jsonify(result)

    except Exception as e:
        error_msg = f"Gagal saat estimasi: {type(e).__name__}: {str(e)}"
        print(f"Error saat prediksi: {error_msg}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return jsonify({'error': error_msg}), 500
        
if __name__ == '__main__':
    # Pastikan variabel global sudah dimuat sebelum menjalankan app
    if pipeline_lgbm is not None and pipeline_lin is not None and sample_data_df is not None:
         app.run(debug=True)
    else:
         print("Aplikasi tidak dapat dijalankan karena gagal memuat aset model atau data.", file=sys.stderr)