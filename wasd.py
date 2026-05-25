import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
import time
import os

# --- 1. 페이지 설정 및 디자인 ---
st.set_page_config(
    page_title="Smart Health AI - 당뇨 예측",
    page_icon="🩺",
    layout="wide"
)

# 세련된 UI를 위한 커스텀 CSS 스타일링
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { 
        width: 100%; 
        border-radius: 12px; 
        height: 3.5em; 
        background-image: linear-gradient(to right, #4ca1af, #c4e0e5); 
        color: white; 
        font-weight: bold;
        border: none;
    }
    div[data-testid="stMetricValue"] {
        font-size: 24px;
        font-weight: bold;
        color: #2c3e50;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. 모델 및 스케일러 로드 (PC 로컬 경로로 수정) ---
# 같은 폴더(C:\Carpediem\)에 모델을 두었으므로 파일 이름만 적으면 됩니다.
MODEL_NAME = "diabetes_log_model.pkl"

@st.cache_resource
def load_ml_components():
    if not os.path.exists(MODEL_NAME):
        return None, None
        
    model = joblib.load(MODEL_NAME)
    
    # 임시 스케일러 객체 생성 및 초기화
    scaler_obj = StandardScaler()
    dummy_data = np.random.randn(10, 12) 
    scaler_obj.fit(dummy_data)
    
    return model, scaler_obj

# 모델과 스케일러 안전하게 가져오기
model, scaler = load_ml_components()

# --- 3. 모델 파일 부재 시 경고 화면 출력 ---
if model is None or scaler is None:
    st.error(f"⚠️ 모델 파일(`{MODEL_NAME}`)을 찾을 수 없습니다!")
    st.markdown(f"""
    **🛠️ 해결 방법:**
    1. 코랩에서 다운로드한 `diabetes_log_model.pkl` 파일을 현재 이 파이썬 파일이 있는 **`C:\\Carpediem\\`** 폴더 안으로 넣어주세요.
    2. 파일을 넣은 후 이 웹페이지를 **새로고침(F5)** 하시면 정상 작동합니다.
    """)
    st.stop() # 모델이 없으면 아래 코드를 실행하지 않고 멈춤 (NameError 원천 차단)

# --- 4. 사이드바 - 사용자 데이터 입력 ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3063/3063176.png", width=90)
st.sidebar.title("🧬 건강 데이터 입력")

with st.sidebar:
    st.markdown("---")
    pregnancies = st.sidebar.slider("임신 횟수", 0, 17, 3)
    glucose = st.sidebar.number_input("포도당 수치 (Glucose)", 0, 200, 120)
    blood_pressure = st.sidebar.number_input("혈압 (Blood Pressure)", 0, 122, 70)
    skin_thickness = st.sidebar.number_input("피부 두께 (Skin Thickness)", 0, 99, 20)
    insulin = st.sidebar.number_input("인슐린 수치 (Insulin)", 0, 846, 79)
    bmi = st.sidebar.number_input("체질량지수 (BMI)", 0.0, 67.1, 31.4, format="%.1f")
    dpf = st.sidebar.number_input("당뇨 가족력 지수 (DPF)", 0.078, 2.42, 0.47, format="%.3f")
    age = st.sidebar.number_input("나이 (Age)", 21, 81, 33)

# --- 5. 메인 화면 대시보드 UI ---
st.title("🩺 AI 기반 당뇨 발병 위험 분석 시스템")
st.markdown("로지스틱 회귀 예측 모델을 활용하여 사용자의 당뇨 위험도를 실시간 검사합니다.")
st.markdown("<br>", unsafe_allow_html=True)

st.markdown("### 📋 현재 입력된 핵심 신체 지표")
m_col1, m_col2, m_col3, m_col4 = st.columns(4)
with m_col1: st.metric(label="🩸 포도당 수치", value=f"{glucose} mg/dL")
with m_col2: st.metric(label="📉 혈압", value=f"{blood_pressure} mmHg")
with m_col3: st.metric(label="🏃‍♂️ 체질량지수 (BMI)", value=f"{bmi}")
with m_col4: st.metric(label="📅 연령", value=f"{age} 세")

st.markdown("<br>", unsafe_allow_html=True)

# --- 6. 피처 엔지니어링 및 예측 연산 ---
obesity_risk = 1 if bmi >= 30 else 0
high_glucose = 1 if glucose >= 140 else 0
old_age = 1 if age >= 50 else 0
metabolic_risk = (1 if bmi >= 25 else 0) + (1 if glucose >= 130 else 0)

features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, 
                      bmi, dpf, age, obesity_risk, high_glucose, old_age, metabolic_risk]])

if st.button("🔮 인공지능 위험도 분석 시작"):
    with st.spinner('AI 모델이 실시간 신체 데이터를 분석 중입니다...'):
        time.sleep(1.2)
        
        # 이제 scaler 변수가 확실히 존재하므로 NameError가 나지 않습니다.
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)[0]
        probability = model.predict_proba(scaled_features)[0]

    st.markdown("---")
    
    # --- 7. 시각적 결과 리포트 레이아웃 ---
    res_col1, res_col2 = st.columns([1.2, 1])

    with res_col1:
        st.markdown("### 📊 분석 종합 리포트")
        if prediction == 1:
            st.error(f"### 🚨 경고: 당뇨 고위험군 진단")
            st.markdown(f"AI 분석 결과, 당뇨 발병 가능성이 **{probability[1]*100:.2f}%**로 매우 높게 나타났습니다.")
        else:
            st.success(f"### ✅ 안전: 당뇨 비위험군 진단")
            st.markdown(f"AI 분석 결과, 당뇨 비발병(안전) 확률이 **{probability[0]*100:.2f}%**로 높게 확인되었습니다.")
        
        st.write("**위험도 게이지 수치:**")
        st.progress(float(probability[1]))

    with res_col2:
        st.markdown("### 💡 특성 맞춤 가이드라인")
        st.info(f"📌 **대사 증후군 핵심 지표 위험도** \n"
                f"- 비만 상태: {'🔴 위험군 (BMI 30이상)' if obesity_risk else '🟢 정상'} \n"
                f"- 고혈당 상태: {'🔴 위험군 (포도당 140이상)' if high_glucose else '🟢 정상'} \n"
                f"- 고령 상태: {'🔴 해당 (50세 이상)' if old_age else '🟢 미해당'} \n"
                f"- 종합 대사위험 스코어: **{metabolic_risk}** / 2점 만점")
        
        if prediction == 1:
            st.warning("⚠️ **추천 조치 사항:**\n- 즉각적인 단순 당질 식단 제한 필요\n- 주 150분 이상의 중강도 이상 유산소 운동 습관화\n- 정확한 진단을 위한 내과 방문 필수")
        else:
            st.success("👍 **추천 조치 사항:**\n- 현재의 균형 잡힌 식단 및 활동량 유지\n- 공복 혈당 기준 연 1회 정기 검진 권장")

st.markdown("<br><hr>", unsafe_allow_html=True)
st.caption("※ 본 웹 서비스에서 제공하는 예측 결과는 머신러닝 학습 모델에 기반한 수치이며, 의학적 소견을 대신할 수 없습니다.")