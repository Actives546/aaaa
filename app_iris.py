import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from config import (
    FEATURE_NAMES, TARGET_NAMES, MODEL_PATH, SCALER_PATH,
    RANDOM_STATE, TEST_SIZE, N_ESTIMATORS
)


st.set_page_config(
    page_title="鸢尾花分类预测系统",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)


plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


@st.cache_resource
def load_model_and_scaler():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except FileNotFoundError:
        return train_and_save_model()


def train_and_save_model():
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    
    return model, scaler


@st.cache_data
def get_confusion_matrix(_model, _scaler):
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    X_test_scaled = _scaler.transform(X_test)
    y_pred = _model.predict(X_test_scaled)
    
    cm = confusion_matrix(y_test, y_pred)
    return cm


@st.cache_data
def get_feature_importance(_model):
    importances = _model.feature_importances_
    indices = np.argsort(importances)[::-1]
    return importances, indices


def predict_species(model, scaler, features):
    features_scaled = scaler.transform([features])
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    return prediction, probabilities


def main():
    st.title("🌸 鸢尾花分类预测系统")
    st.markdown("---")
    
    model, scaler = load_model_and_scaler()
    
    st.sidebar.header("特征输入")
    
    sepal_length = st.sidebar.slider(
        "花萼长度 (cm)",
        min_value=4.0,
        max_value=8.0,
        value=5.8,
        step=0.1
    )
    
    sepal_width = st.sidebar.slider(
        "花萼宽度 (cm)",
        min_value=2.0,
        max_value=4.5,
        value=3.0,
        step=0.1
    )
    
    petal_length = st.sidebar.slider(
        "花瓣长度 (cm)",
        min_value=1.0,
        max_value=7.0,
        value=3.7,
        step=0.1
    )
    
    petal_width = st.sidebar.slider(
        "花瓣宽度 (cm)",
        min_value=0.1,
        max_value=2.5,
        value=1.2,
        step=0.1
    )
    
    features = [sepal_length, sepal_width, petal_length, petal_width]
    
    prediction, probabilities = predict_species(model, scaler, features)
    predicted_species = TARGET_NAMES[prediction]
    confidence = probabilities[prediction] * 100
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("预测结果")
        st.success(f"**预测种类: {predicted_species}**")
        st.info(f"**置信度: {confidence:.2f}%**")
        
        st.markdown("### 输入特征")
        feature_df = pd.DataFrame({
            '特征': FEATURE_NAMES,
            '值': features
        })
        st.table(feature_df)
    
    with col2:
        st.subheader("置信度分布")
        prob_df = pd.DataFrame({
            '种类': TARGET_NAMES,
            '概率': [p * 100 for p in probabilities]
        })
        
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        bars = ax.bar(prob_df['种类'], prob_df['概率'], color=colors)
        
        ax.set_ylabel('概率 (%)')
        ax.set_title('各类别预测概率分布')
        ax.set_ylim([0, 105])
        
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height + 1,
                f'{height:.1f}%',
                ha='center',
                va='bottom'
            )
        
        st.pyplot(fig)
    
    st.markdown("---")
    st.subheader("模型分析")
    
    col3, col4 = st.columns([1, 1])
    
    with col3:
        st.markdown("#### 混淆矩阵")
        cm = get_confusion_matrix(model, scaler)
        
        fig_cm, ax_cm = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=TARGET_NAMES,
            yticklabels=TARGET_NAMES,
            ax=ax_cm
        )
        ax_cm.set_xlabel('预测标签')
        ax_cm.set_ylabel('真实标签')
        ax_cm.set_title('测试集混淆矩阵')
        st.pyplot(fig_cm)
    
    with col4:
        st.markdown("#### 特征重要性")
        importances, indices = get_feature_importance(model)
        
        fig_fi, ax_fi = plt.subplots(figsize=(8, 6))
        colors_fi = plt.cm.RdYlBu(np.linspace(0.2, 0.8, len(FEATURE_NAMES)))
        
        bars_fi = ax_fi.barh(
            range(len(FEATURE_NAMES)),
            importances[indices],
            color=colors_fi
        )
        
        ax_fi.set_yticks(range(len(FEATURE_NAMES)))
        ax_fi.set_yticklabels([FEATURE_NAMES[i] for i in indices])
        ax_fi.invert_yaxis()
        ax_fi.set_xlabel('重要性')
        ax_fi.set_title('随机森林特征重要性')
        
        for bar in bars_fi:
            width = bar.get_width()
            ax_fi.text(
                width + 0.005,
                bar.get_y() + bar.get_height() / 2.,
                f'{width:.4f}',
                ha='left',
                va='center'
            )
        
        st.pyplot(fig_fi)
    
    st.markdown("---")
    st.caption("基于 scikit-learn 随机森林的鸢尾花分类系统 | 使用 Streamlit 构建")


if __name__ == "__main__":
    main()
