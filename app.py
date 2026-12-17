from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / 'reports'
MODELS = ROOT / 'models'
st.set_page_config(page_title='AgriVision AI', page_icon='🌾', layout='wide')
st.markdown('''<style>
.stApp {background:#101b16;color:#e8f5ec;}
[data-testid="stSidebar"] {background:#14251c;}
[data-testid="stMetric"] {background:#1c3025;border:1px solid #385744;border-radius:16px;padding:18px;}
h1,h2,h3 {color:#a7e8bc!important;}
.block-container {padding-top:2rem;max-width:1450px;}
.hero {background:linear-gradient(115deg,#214d35,#14251c);border:1px solid #41694d;border-radius:20px;padding:30px;margin-bottom:24px;}
.hero h1 {margin:0;font-size:2.6rem;}.hero p {color:#c2ddcb;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def csv(name):
    return pd.read_csv(REPORTS/name)
@st.cache_data
def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))
@st.cache_resource
def load_models():
    import joblib
    return joblib.load(MODELS/'tuned_lightgbm_model.joblib'), joblib.load(MODELS/'preprocessor.joblib')

def chart(fig):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#101b16',plot_bgcolor='#18271f',font_color='#e8f5ec',margin=dict(l=15,r=15,t=55,b=15),legend_title_text='',height=380)
    st.plotly_chart(fig,use_container_width=True)

def bars(df,key,cols,title):
    chart(px.bar(df,x=key,y=cols,barmode='group',title=title,color_discrete_sequence=['#4cc38a','#d6b46a'],labels={'value':'q/ha','variable':'Metric'}))

def download(df,name):
    st.download_button('Download CSV',df.to_csv(index=False),name,'text/csv')

try:
    m=read_json(REPORTS/'final_test_metrics.json')
    districts=csv('district_test_performance.csv')
    crops=csv('crop_test_performance.csv')
    models=csv('model_comparison.csv')
except (OSError,ValueError) as e:
    st.error(f'Cannot load project reports: {e}')
    st.stop()

st.sidebar.title('🌾 AgriVision AI')
st.sidebar.caption('AGRICULTURAL INTELLIGENCE')
page=st.sidebar.radio('Workspace',['Overview','District intelligence','Crop intelligence','Model laboratory','Yield prediction','Explainability','About'])
st.sidebar.divider()
st.sidebar.caption('Training 2015–2022 · Validation 2023 · Test 2024')
st.sidebar.markdown('[GitHub · Yash Rakhunde](https://github.com/Yash-0330/AGRI-PREDICTIVE-ANALYTICS)')
st.markdown('<div class="hero"><h1>AgriVision AI</h1><p>District-level crop yield intelligence · Vidarbha, Maharashtra</p></div>',unsafe_allow_html=True)
st.caption('Educational demonstration • Synthetic agricultural data • Not a verified farm forecast')

if page=='Overview':
    st.subheader('2024 held-out test performance')
    a,b,c,d=st.columns(4)
    a.metric('Test records',f"{m['Test_Records']:,}")
    b.metric('R² score',f"{m['R2']:.3f}")
    c.metric('Mean predicted yield',f"{m['Mean_Predicted_Yield']:.2f} q/ha")
    d.metric('MAE',f"{m['MAE_q_per_ha']:.3f} q/ha")
    a,b=st.columns(2)
    with a: bars(crops,'crop',['Mean_Actual_Yield','Mean_Predicted_Yield'],'Crop yield comparison')
    with b: bars(districts,'district',['MAE','RMSE'],'District prediction error')
    st.subheader('Evaluation insights')
    st.write(f"The lowest district MAE is in {districts.loc[districts.MAE.idxmin(),'district']}. The highest mean actual crop yield is {crops.loc[crops.Mean_Actual_Yield.idxmax(),'crop']}. These are descriptive results from synthetic test data.")
elif page in ['District intelligence','Crop intelligence']:
    key='district' if page.startswith('District') else 'crop'
    df=districts if key=='district' else crops
    selected=st.multiselect(f'Filter {key}s',df[key].tolist(),default=df[key].tolist())
    df=df[df[key].isin(selected)]
    if df.empty: st.info('Select at least one category.')
    else:
        a,b,c=st.columns(3)
        a.metric('Test records',f'{int(df.Records.sum()):,}')
        b.metric('Weighted MAE',f'{np.average(df.MAE,weights=df.Records):.3f} q/ha')
        c.metric('Weighted mean yield',f'{np.average(df.Mean_Actual_Yield,weights=df.Records):.2f} q/ha')
        bars(df,key,['Mean_Actual_Yield','Mean_Predicted_Yield'],'Actual vs predicted yield')
        bars(df,key,['MAE','RMSE'],'Prediction error')
        st.dataframe(df,hide_index=True,use_container_width=True)
        download(df,f'{key}_report.csv')
elif page=='Model laboratory':
    st.subheader('2023 validation benchmark')
    st.success(f"Best validation model: {models.loc[models.MAE.idxmin(),'Model']}")
    bars(models,'Model',['MAE','RMSE'],'Regression error comparison')
    chart(px.bar(models,x='Model',y='R2',title='R² comparison',color_discrete_sequence=['#4cc38a']))
    st.dataframe(models,hide_index=True,use_container_width=True)
    if (REPORTS/'chronological_cv_summary.csv').exists():
        st.subheader('Chronological cross-validation')
        st.dataframe(csv('chronological_cv_summary.csv'),hide_index=True,use_container_width=True)
elif page=='Yield prediction':
    st.subheader('Model inference workspace')
    required=[MODELS/'tuned_lightgbm_model.joblib',MODELS/'preprocessor.joblib']
    if not all(p.exists() for p in required):
        st.warning('Live inference is unavailable. Add both original trained model and fitted preprocessor files to models/.')
        st.code('\n'.join(str(p.relative_to(ROOT)) for p in required))
    else:
        try:
            model,pre=load_models()
            names=list(pre.feature_names_in_)
            st.write('Upload a CSV containing the engineered features from your preprocessing pipeline. Only trusted local model artifacts are loaded.')
            st.download_button('Download input template',pd.DataFrame(columns=names).to_csv(index=False),'prediction_template.csv','text/csv')
            uploaded=st.file_uploader('Engineered feature CSV',type='csv')
            if uploaded is not None:
                df=pd.read_csv(uploaded)
                missing=set(names)-set(df.columns)
                if missing: st.error('Missing features: '+', '.join(sorted(missing)))
                elif df.empty: st.warning('CSV has no records.')
                elif st.button('Run model prediction',type='primary'):
                    result=df.copy()
                    result['predicted_yield_q_per_ha']=np.maximum(model.predict(pre.transform(df[names])),0)
                    st.dataframe(result,hide_index=True,use_container_width=True)
                    download(result,'yield_predictions.csv')
        except Exception as e: st.error(f'Inference failed: {e}')
    st.caption('Model predictions are educational estimates, not verified agricultural forecasts.')
elif page=='Explainability':
    st.subheader('Model explainability and diagnostics')
    for folder in ['shap_analysis','final_evaluation_plots']:
        files=sorted((REPORTS/folder).glob('*.png'))
        if files:
            st.markdown('### '+folder.replace('_',' ').title())
            for i in range(0,len(files),2):
                for col,path in zip(st.columns(2),files[i:i+2]):
                    col.image(str(path),caption=path.stem.replace('_',' ').title(),use_container_width=True)
        else: st.info(f'No saved images in {folder}.')
else:
    st.subheader('Project methodology')
    st.markdown('''**Developer:** Yash Rakhunde  
**Study area:** Six Vidarbha districts, five crops  
**Dataset:** Approximately 350,000 synthetic records (2015–2024)  
**Models:** Baseline, Ridge, Random Forest, LightGBM  
**Method:** Chronological validation, feature engineering, SHAP explainability  
**Target:** Crop yield in quintals per hectare''')
    st.warning('Synthetic data does not establish real-world predictive accuracy.')
st.divider()
st.caption('AgriVision AI · Developed by Yash Rakhunde · Portfolio demonstration')