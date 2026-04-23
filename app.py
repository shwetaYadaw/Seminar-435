import io
import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).parent / "Testing.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(' ', '_')
        .str.replace('(', '')
        .str.replace(')', '')
        .str.replace('-', '_')
        .str.replace('__', '_')
    )
    df = df.rename(columns={"spotting__urination": "spotting_urination", "dischromic__patches": "dischromic_patches"})
    return df

@st.cache_data
def prepare_model(df):
    features = df.columns.drop('prognosis')
    X = df[features].astype(int)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['prognosis'].astype(str))

    class_counts = pd.Series(y).value_counts()
    stratify = y if class_counts.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    model = RandomForestClassifier(n_estimators=220, max_depth=20, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    train_accuracy = accuracy_score(y_train, model.predict(X_train))

    if y_test is not None and len(np.unique(y_test)) > 1:
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
    else:
        accuracy = None
        report = {}
        cm = None

    return {
        'model': model,
        'features': features,
        'label_encoder': label_encoder,
        'accuracy': accuracy,
        'train_accuracy': train_accuracy,
        'report': report,
        'confusion_matrix': cm,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'class_counts': class_counts,
    }

@st.cache_data
def create_template_csv(_features):
    template = pd.DataFrame([{symptom: 0 for symptom in _features}])
    csv = template.to_csv(index=False)
    return csv

@st.cache_data
def predict_symptoms(_model_data, selected_symptoms):
    feature_values = [1 if symptom in selected_symptoms else 0 for symptom in _model_data['features']]
    prediction_idx = _model_data['model'].predict([feature_values])[0]
    probabilities = _model_data['model'].predict_proba([feature_values])[0]
    predicted_disease = _model_data['label_encoder'].inverse_transform([prediction_idx])[0]
    top_probs = sorted(
        list(zip(_model_data['label_encoder'].inverse_transform(range(len(probabilities))), probabilities)),
        key=lambda x: x[1],
        reverse=True,
    )[:5]
    return predicted_disease, top_probs


def plot_confusion_matrix(cm, labels):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=labels, yticklabels=labels)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig


def main():
    st.set_page_config(
        page_title='Advanced Disease Predictor',
        page_icon='🩺',
        layout='wide',
        initial_sidebar_state='expanded',
    )

    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(160deg, #0f172a 0%, #1e3a8a 45%, #312e81 100%); }
        .main-header { color: #f8fafc; font-size: 44px; font-weight: 800; letter-spacing: 0.6px; margin-bottom: 0; }
        .subheader { color: #e2e8f0; font-size: 18px; margin-top: 0; margin-bottom: 12px; }
        .metric-card .stMetric { background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.1); border-radius: 16px; padding: 18px; }
        .stButton > button { background-color: #6366f1; color: white; border: none; box-shadow: none; }
        .stButton > button:hover { background-color: #4f46e5; }
        .block-container { padding-top: 20px; padding-left: 30px; padding-right: 30px; padding-bottom: 30px; }
        .sidebar .sidebar-content { background: rgba(15, 23, 42, 0.95); }
        .dataframe tbody tr:hover { background-color: rgba(99, 102, 241, 0.08) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="main-header">Advanced Disease Diagnosis</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader">Interactive symptom-based prediction with model diagnostics and guided inference.</div>', unsafe_allow_html=True)
    st.write('---')

    df = load_data()
    model_data = prepare_model(df)
    disease_count = df['prognosis'].value_counts().sort_values(ascending=False)
    rare_count = (disease_count == 1).sum()
    accuracy_display = f'{model_data["accuracy"]:.2%}' if model_data['accuracy'] is not None else 'N/A'

    with st.sidebar:
        st.markdown('### Model Summary')
        st.markdown(f'- **Dataset rows:** {len(df):,}')
        st.markdown(f'- **Unique diseases:** {len(disease_count):,}')
        st.markdown(f'- **Rare diseases:** {rare_count:,}')
        st.markdown(f'- **Train samples:** {len(model_data["X_train"]):,}')
        st.markdown(f'- **Test samples:** {len(model_data["X_test"]):,}')
        st.markdown('---')
        st.markdown('### Notes')
        st.write('This dataset is highly imbalanced with many diseases having only one sample. Predictions are provided for exploration, but the dataset requires expansion for production use.')
        st.markdown('### Usage')
        st.write('Use the tabs to review model performance, interactively predict disease, or batch-process uploaded symptom CSVs.')

    overview_tab, diagnosis_tab, batch_tab = st.tabs(['Overview', 'Diagnosis', 'Batch Prediction'])

    with overview_tab:
        st.subheader('Performance Metrics')
        metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
        metrics_col1.metric('Train Accuracy', f'{model_data["train_accuracy"]:.2%}')
        metrics_col2.metric('Test Accuracy', accuracy_display)
        metrics_col3.metric('Unique Diseases', len(disease_count))
        metrics_col4.metric('Rare diseases', rare_count)

        if model_data['accuracy'] is None:
            st.warning('Test split is not reliable because many disease classes only appear once. The model is fit primarily for interactive prediction.')

        with st.expander('Dataset snapshot and class frequencies', expanded=True):
            st.dataframe(df.head(12))
            st.markdown('#### Disease frequency (top 20)')
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(x=disease_count.values[:20], y=disease_count.index[:20], palette='viridis', ax=ax)
            ax.set_xlabel('Count')
            ax.set_ylabel('Disease')
            st.pyplot(fig)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('#### Frequent diseases')
            st.table(disease_count.head(10).rename_axis('Disease').reset_index(name='Count'))
        with col2:
            st.markdown('#### Rare diseases')
            st.write(f'{rare_count} diseases have only one sample in the dataset.')
            st.dataframe(disease_count[disease_count == 1].rename_axis('Disease').reset_index(name='Count'))

        if model_data['confusion_matrix'] is not None:
            st.subheader('Confusion Matrix')
            st.pyplot(plot_confusion_matrix(model_data['confusion_matrix'], model_data['label_encoder'].classes_))
            st.subheader('Sample classification metrics')
            report_df = pd.DataFrame(model_data['report']).transpose()
            st.dataframe(report_df.loc[report_df.index != 'accuracy'].sort_values(by='f1-score', ascending=False).head(15))

    with diagnosis_tab:
        st.subheader('Interactive Diagnosis')
        st.write('Select the symptoms that apply to the patient and get the most likely diseases with confidence scores.')
        symptom_input = st.multiselect('Symptoms present', options=list(model_data['features']), default=[], help='Choose symptoms to simulate a patient scenario.')

        if st.button('Predict disease'):
            if not symptom_input:
                st.warning('Select at least one symptom to generate a prediction.')
            else:
                predicted_disease, top_probs = predict_symptoms(model_data, symptom_input)
                top_prob = top_probs[0][1] if top_probs else 0
                st.success(f'### Predicted disease: {predicted_disease}')

                metric_col1, metric_col2 = st.columns(2)
                metric_col1.metric('Top confidence', f'{top_prob:.2%}')
                metric_col2.metric('Symptoms selected', len(symptom_input))

                st.write('#### Top disease candidates')
                prob_df = pd.DataFrame(top_probs, columns=['Disease', 'Probability']).set_index('Disease')
                st.bar_chart(prob_df)
                prob_df_display = prob_df.copy()
                prob_df_display['Probability'] = prob_df_display['Probability'].map('{:.2%}'.format)
                st.dataframe(prob_df_display)

        with st.expander('Symptom importance (top 20)', expanded=True):
            top_importances = pd.Series(model_data['model'].feature_importances_, index=model_data['features']).sort_values(ascending=False).head(20)
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            sns.barplot(x=top_importances.values, y=top_importances.index, palette='mako', ax=ax2)
            ax2.set_title('Top 20 Symptom Importances')
            st.pyplot(fig2)

    with batch_tab:
        st.subheader('Batch Prediction')
        st.write('Download a ready-made template or upload your own symptom CSV matching the dataset columns.')
        template_csv = create_template_csv(model_data['features'])
        st.download_button(
            'Download CSV template',
            template_csv,
            file_name='symptom_template.csv',
            mime='text/csv',
        )

        st.markdown('---')
        uploaded_file = st.file_uploader('Upload symptom dataset', type=['csv'])
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            expected_cols = set(model_data['features'])
            missing_cols = expected_cols - set(batch_df.columns)
            if missing_cols:
                st.error(f'Missing columns: {sorted(missing_cols)[:10]}')
            else:
                batch_X = batch_df[model_data['features']].astype(int)
                batch_df['predicted_prognosis'] = model_data['label_encoder'].inverse_transform(model_data['model'].predict(batch_X))
                st.dataframe(batch_df.head(15))
                st.markdown('#### Batch prediction summary')
                st.bar_chart(batch_df['predicted_prognosis'].value_counts())
        else:
            st.info('Upload a CSV file to see batch prediction results.')

    st.write('---')
    st.markdown('**How to use:** Select a tab, review the dataset metrics, then use the diagnosis and batch prediction tabs for inference.')


if __name__ == '__main__':
    main()
