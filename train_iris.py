import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from config import (
    FEATURE_NAMES, TARGET_NAMES, MODEL_PATH, SCALER_PATH,
    RANDOM_STATE, TEST_SIZE, N_ESTIMATORS
)


def load_and_preprocess_data():
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=TARGET_NAMES)
    
    return accuracy, cm, report


def save_artifacts(model, scaler):
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"模型已保存到: {MODEL_PATH}")
    print(f"标准化器已保存到: {SCALER_PATH}")


def main():
    print("=" * 50)
    print("开始训练鸢尾花分类模型")
    print("=" * 50)
    
    print("\n1. 加载和预处理数据...")
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data()
    
    print(f"   训练集样本数: {X_train.shape[0]}")
    print(f"   测试集样本数: {X_test.shape[0]}")
    
    print("\n2. 训练随机森林模型...")
    model = train_model(X_train, y_train)
    
    print("\n3. 评估模型...")
    accuracy, cm, report = evaluate_model(model, X_test, y_test)
    
    print(f"   测试集准确率: {accuracy:.4f}")
    print("\n   混淆矩阵:")
    print(cm)
    print("\n   分类报告:")
    print(report)
    
    print("\n4. 保存模型和标准化器...")
    save_artifacts(model, scaler)
    
    print("\n" + "=" * 50)
    print("训练完成!")
    print("=" * 50)


if __name__ == "__main__":
    main()
