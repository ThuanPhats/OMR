import streamlit as st
import cv2
import numpy as np
import json
import os
from PIL import Image
from utils import (
    preprocess_image,
    detect_exam_sheet,
    four_point_transform,
    detect_bubbles_grid,
    predict_bubble,
    predict_bubble_threshold,
    grade_answers,
)

# ================================================================
# PAGE CONFIG
# ================================================================
st.set_page_config(
    page_title="OMR Cham Thi Tu Dong",
    layout="wide",
    page_icon="📋",
)

# ================================================================
# CUSTOM CSS - Modern Dashboard Style
# ================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ---- Global Reset ---- */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: linear-gradient(135deg, #f3effe 0%, #e8f0ff 50%, #f0f4ff 100%) !important;
}

/* ---- Main content background ---- */
.block-container {
    background: transparent !important;
    padding-top: 1.5rem !important;
}

/* ---- Header Banner ---- */
.main-header {
    background: linear-gradient(135deg, #8B5CF6 0%, #7C3AED 40%, #6D28D9 70%, #5B21B6 100%);
    padding: 2rem 2.5rem;
    border-radius: 20px;
    margin-bottom: 1.5rem;
    color: white;
    text-align: center;
    box-shadow: 0 12px 40px rgba(109, 40, 217, 0.35);
    position: relative;
    overflow: hidden;
}
.main-header::before {
    content: '';
    position: absolute; top: -50%; left: -30%;
    width: 300px; height: 300px;
    background: rgba(255,255,255,0.08);
    border-radius: 50%;
}
.main-header::after {
    content: '';
    position: absolute; bottom: -60%; right: -10%;
    width: 250px; height: 250px;
    background: rgba(255,255,255,0.06);
    border-radius: 50%;
}
.main-header h1 {
    font-size: 2rem; font-weight: 800;
    margin: 0; letter-spacing: 0.5px;
    text-shadow: 0 2px 8px rgba(0,0,0,0.15);
}
.main-header p {
    font-size: 0.95rem; opacity: 0.85;
    margin: 0.5rem 0 0; font-weight: 400;
    letter-spacing: 1px;
}

/* ---- Step Progress Cards ---- */
.step-card {
    background: white;
    color: #5B21B6;
    border-radius: 12px;
    padding: 0.85rem 1.4rem;
    margin-bottom: 0.6rem;
    font-weight: 600;
    font-size: 0.9rem;
    box-shadow: 0 2px 12px rgba(109,40,217,0.10);
    border-left: 4px solid #8B5CF6;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ---- Score Card (Diem cao) ---- */
.score-card {
    background: linear-gradient(135deg, #11D15B 0%, #2dd4bf 100%);
    color: white;
    border-radius: 20px;
    padding: 2rem 1.5rem;
    text-align: center;
    font-size: 3.8rem;
    font-weight: 800;
    margin: 0.5rem 0;
    box-shadow: 0 10px 35px rgba(17, 209, 91, 0.35);
    letter-spacing: -1px;
}
.score-card small {
    font-size: 1rem;
    font-weight: 500;
    display: block;
    opacity: 0.9;
    letter-spacing: 1px;
    margin-top: 0.3rem;
}

/* ---- Score Card (Diem thap) ---- */
.score-fail {
    background: linear-gradient(135deg, #f97316 0%, #ef4444 100%) !important;
    box-shadow: 0 10px 35px rgba(239, 68, 68, 0.35) !important;
}

/* ---- Stat Mini Cards ---- */
.stat-card-correct {
    background: linear-gradient(135deg, #10b981, #34d399);
    color: white; border-radius: 16px;
    padding: 1.2rem 1rem; text-align: center;
    box-shadow: 0 6px 20px rgba(16,185,129,0.3);
}
.stat-card-wrong {
    background: linear-gradient(135deg, #f97316, #fb923c);
    color: white; border-radius: 16px;
    padding: 1.2rem 1rem; text-align: center;
    box-shadow: 0 6px 20px rgba(249,115,22,0.3);
}
.stat-card-blank {
    background: linear-gradient(135deg, #8b5cf6, #a78bfa);
    color: white; border-radius: 16px;
    padding: 1.2rem 1rem; text-align: center;
    box-shadow: 0 6px 20px rgba(139,92,246,0.3);
}
.stat-card-number {
    font-size: 2.2rem; font-weight: 800; margin: 0;
    letter-spacing: -1px;
}
.stat-card-label {
    font-size: 0.8rem; opacity: 0.9; font-weight: 500;
    margin: 0; letter-spacing: 0.5px; text-transform: uppercase;
}

/* ---- Section Card Container ---- */
.section-card {
    background: white;
    border-radius: 16px;
    padding: 1.5rem;
    box-shadow: 0 4px 20px rgba(109,40,217,0.08);
    margin-bottom: 1.2rem;
}

/* ---- Answer Table ---- */
.ans-table {
    width: 100%; border-collapse: collapse;
    font-size: 0.83rem; border-radius: 12px;
    overflow: hidden;
}
.ans-table th {
    background: linear-gradient(135deg, #8B5CF6, #7C3AED);
    color: white;
    padding: 8px 10px; text-align: center;
    font-weight: 600; font-size: 0.82rem;
    letter-spacing: 0.3px;
}
.ans-table td {
    padding: 5px 10px; text-align: center;
    border-bottom: 1px solid #f3f0ff;
    color: #374151;
    font-weight: 500;
}
.ans-table tr:nth-child(even) td { background: #faf8ff; }
.ans-table tr:hover td { background: #f3effe; transition: 0.15s; }

/* Answer result badges */
.correct {
    background: linear-gradient(135deg, #10b981, #34d399);
    color: white !important;
    padding: 2px 8px; border-radius: 20px;
    font-weight: 700; font-size: 0.78rem;
    display: inline-block;
}
.incorrect {
    background: linear-gradient(135deg, #ef4444, #f97316);
    color: white !important;
    padding: 2px 8px; border-radius: 20px;
    font-weight: 700; font-size: 0.78rem;
    display: inline-block;
}
.no-ans {
    color: #9ca3af;
    font-style: italic;
}

/* ---- Divider ---- */
.custom-divider {
    border: none; height: 2px;
    background: linear-gradient(90deg, #8B5CF6, #06b6d4, #10b981);
    border-radius: 2px; margin: 1.5rem 0;
    opacity: 0.4;
}

/* ---- Sidebar styling ---- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #faf8ff 100%) !important;
    border-right: 2px solid #ede9fe;
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #5B21B6 !important;
}

/* ---- Upload zone ---- */
[data-testid="stFileUploader"] {
    border: 2px dashed #c4b5fd !important;
    border-radius: 16px !important;
    background: #faf8ff !important;
}

/* ---- Primary button ---- */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #8B5CF6, #7C3AED) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    padding: 0.75rem !important;
    color: white !important;
    box-shadow: 0 6px 20px rgba(124,58,237,0.4) !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.5px !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 30px rgba(124,58,237,0.5) !important;
}

/* ---- Info / Error / Warning boxes ---- */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border: none !important;
}

/* ---- Metric ---- */
[data-testid="metric-container"] {
    background: white;
    border-radius: 12px;
    padding: 0.8rem;
    box-shadow: 0 3px 12px rgba(109,40,217,0.1);
}
</style>
""", unsafe_allow_html=True)

# ================================================================
# HEADER
# ================================================================
st.markdown("""
<div class="main-header">
  <h1>📋 HỆ THỐNG CHẤM THI TRẮC NGHIỆM TỰ ĐỘNG</h1>
  <p>OMR &middot; CNN &middot; Perspective Transform &middot; 100 câu &middot; 4 lựa chọn A / B / C / D</p>
</div>
""", unsafe_allow_html=True)


NUM_QUESTIONS = 100
NUM_CHOICES = 4

# ================================================================
# LOAD MODEL (cached)
# ================================================================
@st.cache_resource
def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(current_dir, "models", "omr_weights_pure.json")
    keras_path = os.path.join(current_dir, "models", "omr_cnn_model_v2.keras")
    keras_path2 = os.path.join(current_dir, "models", "omr_cnn_improved.keras")

    if os.path.exists(json_path):
        try:
            from tensorflow.keras import layers, models
            # Build core CNN architecture (excludes Data Augmentation)
            m = models.Sequential([
                layers.Input(shape=(64, 64, 1)),
                layers.Rescaling(1./255),
                layers.Conv2D(32, (3, 3), activation='relu', name='conv2d'),
                layers.MaxPooling2D((2, 2), name='max_pooling2d'),
                layers.Conv2D(64, (3, 3), activation='relu', name='conv2d_1'),
                layers.MaxPooling2D((2, 2), name='max_pooling2d_1'),
                layers.Conv2D(128, (3, 3), activation='relu', name='conv2d_2'),
                layers.MaxPooling2D((2, 2), name='max_pooling2d_2'),
                layers.Flatten(name='flatten'),
                layers.Dense(128, activation='relu', name='dense'),
                layers.Dropout(0.5, name='dropout'),
                layers.Dense(1, activation='sigmoid', name='dense_1')
            ])
            with open(json_path, "r") as f:
                weights_data = json.load(f)
            
            for layer_info in weights_data:
                layer_name = layer_info['layer_name']
                layer_weights = [np.array(w, dtype=np.float32) for w in layer_info['weights']]
                layer = m.get_layer(layer_name)
                layer.set_weights(layer_weights)
            
            return m, "JSON weights"
        except Exception as e:
            st.sidebar.error("Lỗi JSON weights: %s" % str(e))
            print("Error loading JSON weights:", str(e))

    # Fallback to .keras only if JSON is missing or failed
    if os.path.exists(keras_path):
        try:
            import tensorflow as tf
            m = tf.keras.models.load_model(keras_path)
            return m, "keras"
        except Exception as e:
            st.sidebar.error("Lỗi .keras fallback: %s" % str(e))
            print("Error loading .keras fallback:", str(e))

    # Fallback 2: improved keras
    if os.path.exists(keras_path2):
        try:
            import tensorflow as tf
            m = tf.keras.models.load_model(keras_path2)
            return m, "keras_improved"
        except Exception as e:
            st.sidebar.error("Lỗi improved fallback: %s" % str(e))
            print("Error loading improved .keras fallback:", str(e))

    return None, "none"


model, model_source = load_model()
if model is not None:
    st.sidebar.success("Model loaded (%s)" % model_source)
else:
    st.sidebar.warning("Khong load duoc model CNN -> dung nguong pixel")

# ================================================================
# ANSWER KEY
# ================================================================
st.sidebar.header("Cai dat")
answer_key_file = st.sidebar.file_uploader("Upload dap an (JSON)", type=["json"])
if answer_key_file:
    answer_key = json.load(answer_key_file)
    st.sidebar.success("Da load dap an tuy chinh")
else:
    try:
        with open("answer_key.json", "r", encoding="utf-8") as f:
            answer_key = json.load(f)
        st.sidebar.info("Dung answer_key.json mac dinh")
    except Exception:
        answer_key = {str(i + 1): "A" for i in range(NUM_QUESTIONS)}
        st.sidebar.warning("Dung dap an mac dinh (toan A)")

show_debug = st.sidebar.checkbox("Hien thi anh debug", value=True)

# ================================================================
# UPLOAD
# ================================================================
st.markdown("### Upload anh phieu thi")
uploaded_file = st.file_uploader(
    "Keo tha hoac chon anh JPG/PNG", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image_np = np.array(image)
    if len(image_np.shape) == 2:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
    elif image_np.shape[2] == 4:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
    else:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    col_orig, col_info = st.columns([2, 1])
    with col_orig:
        st.image(image, caption="Anh goc", use_container_width=True)
    with col_info:
        h_img, w_img = image_np.shape[:2]
        st.info("**Kich thuoc:** %d x %d px\n\n**File:** %s" % (w_img, h_img, uploaded_file.name))

    # ============================================================
    # PROCESS
    # ============================================================
    if st.button("CHAM DIEM", type="primary", use_container_width=True):
        progress = st.progress(0, text="Dang khoi dong...")

        with st.spinner("Dang xu ly anh..."):

            # ======== BUOC 1: Tien xu ly anh phieu ========
            st.markdown(
                '<div class="step-card">Buoc 1: Tien xu ly anh phieu '
                '(Grayscale, Khu nhieu, Phat hien bien, Perspective Transform)</div>',
                unsafe_allow_html=True
            )

            gray, enhanced, edged, thresh = preprocess_image(image_np)
            progress.progress(10, "Buoc 1a: Tien xu ly xong")

            if show_debug:
                c1, c2 = st.columns(2)
                c1.image(enhanced, caption="CLAHE (tang tuong phan)", clamp=True, use_container_width=True)
                c2.image(edged, caption="Canny edge", clamp=True, use_container_width=True)

            # Phat hien bien giay
            sheet = detect_exam_sheet(edged)
            progress.progress(20, "Buoc 1b: Phat hien vien to thi")

            if sheet is None:
                st.error("Khong phat hien duoc vien to thi! Hay chup lai anh ro hon.")
                st.stop()

            if show_debug:
                debug_sheet = cv2.cvtColor(image_np.copy(), cv2.COLOR_BGR2RGB)
                cv2.polylines(debug_sheet, [sheet.astype(np.int32)], True, (0, 255, 0), 6)
                st.image(debug_sheet, caption="Vien to thi (mau xanh)", use_container_width=True)

            # Hieu chinh phoi canh
            warped = four_point_transform(image_np, sheet)
            warped_enhanced = four_point_transform(enhanced, sheet)
            progress.progress(30, "Buoc 1c: Perspective Transform -> 1000x1400")

            warped_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
            if show_debug:
                st.image(warped_rgb, caption="To thi da can chinh (1000x1400)", use_container_width=True)

            # ======== BUOC 2: Xac dinh vung dap an ========
            st.markdown(
                '<div class="step-card">Buoc 2: Xac dinh vung dap an '
                '(Tach 3 cot, chia 100 cau x 4 lua chon)</div>',
                unsafe_allow_html=True
            )

            all_bubbles, debug_img = detect_bubbles_grid(warped, warped_enhanced)
            progress.progress(45, "Buoc 2: Da xac dinh %d o bubble" % len(all_bubbles))

            if show_debug:
                st.image(
                    cv2.cvtColor(debug_img, cv2.COLOR_BGR2RGB),
                    caption="%d o bubble (grid 3 cot)" % len(all_bubbles),
                    use_container_width=True
                )

            st.info("**Tong so o bubble:** %d (100 cau x 4 lua chon)" % len(all_bubbles))

            # ======== BUOC 3: Nhan dien o to hay khong to (CNN) ========
            st.markdown(
                '<div class="step-card">Buoc 3: Nhan dien o to / khong to (CNN)</div>',
                unsafe_allow_html=True
            )

            student_answers_raw = {}  # {q_idx_0based: [(choice_idx, confidence)]}
            for q in range(NUM_QUESTIONS):
                student_answers_raw[q] = []

            pbar = st.progress(0, "Dang phan tich tung o...")
            total = len(all_bubbles)

            for idx, (q_idx, choice_idx, patch) in enumerate(all_bubbles):
                if model is not None:
                    status, conf = predict_bubble(patch, model)
                else:
                    status, conf = predict_bubble_threshold(patch)

                if status == "marked":
                    student_answers_raw[q_idx].append((choice_idx, conf))

                if (idx + 1) % 20 == 0 or idx == total - 1:
                    pbar.progress(int((idx + 1) / total * 100))

            pbar.empty()
            progress.progress(75, "Buoc 3: Phan tich xong")

            # ======== BUOC 4, 5, 6: Suy ra dap an, So sanh, Xuat diem ========
            st.markdown(
                '<div class="step-card">Buoc 4-5-6: Suy ra dap an, So sanh voi dap an chuan, Xuat diem</div>',
                unsafe_allow_html=True
            )

            results = grade_answers(student_answers_raw, answer_key, NUM_QUESTIONS)
            progress.progress(100, "Hoan tat!")

            # ============================================================
            # RESULTS
            # ============================================================
            st.markdown("---")
            st.markdown("## KET QUA")

            col_score, col_stats = st.columns([1, 2])

            with col_score:
                score = results["score_10"]
                css_class = "" if score >= 5 else " score-fail"
                st.markdown(
                    '<div class="score-card%s">%.1f<small>/ 10 &nbsp;·&nbsp; Thang điểm 10</small></div>' % (css_class, score),
                    unsafe_allow_html=True
                )

            with col_stats:
                c1, c2, c3 = st.columns(3)
                c1.markdown(
                    '<div class="stat-card-correct">'
                    '<p class="stat-card-number">%d</p>'
                    '<p class="stat-card-label">✅ Câu đúng</p>'
                    '</div>' % results["correct"],
                    unsafe_allow_html=True
                )
                c2.markdown(
                    '<div class="stat-card-wrong">'
                    '<p class="stat-card-number">%d</p>'
                    '<p class="stat-card-label">❌ Câu sai</p>'
                    '</div>' % results["wrong_count"],
                    unsafe_allow_html=True
                )
                c3.markdown(
                    '<div class="stat-card-blank">'
                    '<p class="stat-card-number">%d</p>'
                    '<p class="stat-card-label">⭕ Bỏ trống</p>'
                    '</div>' % results["blank_count"],
                    unsafe_allow_html=True
                )

                st.markdown("<br>", unsafe_allow_html=True)
                if results["wrong_list"]:
                    wrong_str = ", ".join(results["wrong_list"][:30])
                    if len(results["wrong_list"]) > 30:
                        wrong_str += "..."
                    st.error("❌ **Câu sai:** %s" % wrong_str)
                if results["blank_list"]:
                    blank_str = ", ".join(results["blank_list"][:30])
                    if len(results["blank_list"]) > 30:
                        blank_str += "..."
                    st.warning("Bo trong: %s" % blank_str)

            st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
            st.markdown("### 📊 Bảng đáp án chi tiết")
            final_answers = results["final_answers"]

            col_a, col_b, col_c = st.columns(3)

            def render_answer_table(col_widget, q_start, q_end, col_label):
                rows = ""
                for q in range(q_start, q_end + 1):
                    q_num = str(q)
                    student = final_answers.get(q_num, "-")
                    key_ans = answer_key.get(q_num, "?")
                    if student == "-":
                        cls = "no-ans"
                        student_display = "—"
                        mark = ""
                    elif student == key_ans:
                        cls = "correct"
                        student_display = student
                        mark = "✓"
                    else:
                        cls = "incorrect"
                        student_display = student
                        mark = "✗"
                    rows += (
                        "<tr>"
                        "<td style='color:#6b7280;font-weight:600'>%s</td>"
                        "<td><span class='%s'>%s</span></td>"
                        "<td style='color:#374151'>%s</td>"
                        "<td>%s</td>"
                        "</tr>" % (q_num, cls, student_display, key_ans, mark)
                    )
                col_widget.markdown(
                    "<table class='ans-table'>"
                    "<tr><th colspan='4' style='font-size:0.9rem;padding:10px'>%s</th></tr>"
                    "<tr><th>Câu</th><th>Thí sinh</th><th>Đáp án</th><th></th></tr>"
                    "%s</table>" % (col_label, rows),
                    unsafe_allow_html=True
                )

            render_answer_table(col_a, 1,  33, "📑 Cột 1 (Câu 1–33)")
            render_answer_table(col_b, 34, 66, "📑 Cột 2 (Câu 34–66)")
            render_answer_table(col_c, 67, 100, "📑 Cột 3 (Câu 67–100)")

            # ======== Export JSON ========
            export_data = {
                "score_10": results["score_10"],
                "correct": results["correct"],
                "wrong": results["wrong_count"],
                "blank": results["blank_count"],
                "wrong_questions": results["wrong_list"],
                "blank_questions": results["blank_list"],
                "student_answers": final_answers,
                "answer_key": answer_key,
            }
            st.download_button(
                "Tai ket qua (JSON)",
                data=json.dumps(export_data, ensure_ascii=False, indent=2),
                file_name="ket_qua_cham.json",
                mime="application/json",
                use_container_width=True,
            )

# ================================================================
# FOOTER
# ================================================================
st.markdown("<hr class='custom-divider'>", unsafe_allow_html=True)
st.markdown(
    "<div style='text-align:center;color:#9ca3af;font-size:0.82rem;padding-bottom:1rem'>'"
    "OMR Chấm Thi Tự Động &nbsp;·&nbsp; CNN + OpenCV + Streamlit &nbsp;·&nbsp; "
    "<span style='color:#8B5CF6;font-weight:600'>Deep Learning OMR Project</span>"
    "</div>",
    unsafe_allow_html=True
)