# utils.py - OMR Processing Pipeline
import cv2
import numpy as np


# ============================================================
# Buoc 1: Tien xu ly anh (Grayscale, Khu nhieu, Phat hien bien)
# ============================================================
def preprocess_image(image):
    """
    Buoc 1: Tien xu ly anh phieu thi
    - Chuyen sang grayscale
    - Khu nhieu (GaussianBlur)
    - Tang tuong phan (CLAHE)
    - Threshold (Otsu)
    - Canny edge detection
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edged = cv2.Canny(enhanced, 20, 120)
    return gray, enhanced, edged, thresh


# ============================================================
# Buoc 1 (tiep): Phat hien bien giay (vien to thi)
# ============================================================
def detect_exam_sheet(edged):
    """
    Phat hien vien to thi (tu giac lon nhat) tu anh Canny.
    Tra ve 4 goc cua to thi.
    """
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for c in contours[:20]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)
    return None


# ============================================================
# Buoc 1 (tiep): Hieu chinh phoi canh (Perspective Transform)
# Cat va chuan hoa to phieu ve 1000x1400
# ============================================================
def four_point_transform(image, pts):
    """
    Hieu chinh phoi canh: bien doi to thi thanh hinh chu nhat chuan 1000x1400.
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]    # top-left
    rect[2] = pts[np.argmax(s)]    # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    dst = np.array([
        [0, 0], [999, 0], [999, 1399], [0, 1399]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (1000, 1400))
    return warped


# ============================================================
# Buoc 2: Xac dinh vung dap an - Grid-based
# Tach khu vuc chua cau hoi, chia thanh cac o tuong ung
# ============================================================

# --- Toa do duoc do chinh xac tu anh warped 1000x1400 ---
# 3 cot cau hoi:
#   Col 1: cau 1-33   | Col 2: cau 34-66  | Col 3: cau 67-100
#
# X center cua 4 lua chon A, B, C, D:
#   Col 1: A=142, B=184, C=233, D=284
#   Col 2: A=459, B=504, C=552, D=603
#   Col 3: A=772, B=825, C=866, D=918
#
# Y center: bat dau Y=40, buoc ~39.6px (33 hang cho col1, 33 cho col2, 34 cho col3)

GRID_CONFIG = {
    "cols": [
        {  # Col 1: cau 1-33
            "x_choices": [142, 184, 233, 284],  # A, B, C, D
            "y_start": 40,
            "y_step": 39.6,
            "num_questions": 33,
            "q_start": 1,  # cau bat dau
        },
        {  # Col 2: cau 34-66
            "x_choices": [459, 504, 552, 603],
            "y_start": 40,
            "y_step": 39.6,
            "num_questions": 33,
            "q_start": 34,
        },
        {  # Col 3: cau 67-100
            "x_choices": [772, 825, 866, 918],
            "y_start": 40,
            "y_step": 39.6,
            "num_questions": 34,
            "q_start": 67,
        },
    ],
    "bubble_radius": 18,  # ban kinh o bubble (px)
}


def detect_bubbles_grid(warped, warped_gray=None):
    """
    Buoc 2: Xac dinh vung dap an bang Grid co dinh.
    Trich xuat 400 o bubble (100 cau x 4 lua chon A/B/C/D).
    
    Tra ve:
        all_bubbles: list of (question_number_0based, choice_index, patch_image)
        debug_img: anh co ve khung debug
    """
    if warped_gray is None:
        warped_gray = warped

    r = GRID_CONFIG["bubble_radius"]
    debug_img = warped.copy()
    all_bubbles = []  # (q_idx_0based, choice_idx, patch)

    for col in GRID_CONFIG["cols"]:
        for row_i in range(col["num_questions"]):
            q_num_1based = col["q_start"] + row_i
            q_idx = q_num_1based - 1  # 0-based
            y_center = int(round(col["y_start"] + row_i * col["y_step"]))

            for choice_i, x_center in enumerate(col["x_choices"]):
                # Cat patch vuong quanh tam bubble tu anh grayscale da tang cuong
                x1 = max(0, x_center - r)
                y1 = max(0, y_center - r)
                x2 = min(warped.shape[1], x_center + r)
                y2 = min(warped.shape[0], y_center + r)
                patch = warped_gray[y1:y2, x1:x2]

                all_bubbles.append((q_idx, choice_i, patch))

                # Ve debug tren anh mau
                color = (0, 200, 0)
                cv2.rectangle(debug_img, (x1, y1), (x2, y2), color, 1)

            # Ghi so cau
            y_label = int(round(col["y_start"] + row_i * col["y_step"]))
            x_label = col["x_choices"][0] - 45
            cv2.putText(
                debug_img, str(q_num_1based),
                (max(5, x_label), y_label + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1
            )

    return all_bubbles, debug_img


# ============================================================
# Buoc 3: Nhan dien o to hay khong to (CNN)
# Dataset: marked / unmarked
# CNN se hoc: Anh o tron -> Marked (0) hoac Unmarked (1)
# ============================================================
def _preprocess_bubble(bubble_img):
    """
    Tien xu ly anh bubble truoc khi dua vao CNN:
    1. Chuyen sang grayscale
    2. Apply circular mask de CNN chi focus vao vung tron bubble
    3. Resize ve 64x64
    """
    if bubble_img is None or bubble_img.size == 0:
        return None

    # Chuyen sang grayscale
    if len(bubble_img.shape) == 3:
        gray = cv2.cvtColor(bubble_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = bubble_img.copy()

    # Khong dung CLAHE cuc bo vi anh da duoc CLAHE toan cuc tu truoc (tranh khuyech dai nhieu)

    # Resize ve 64x64 (model input size)
    resized = cv2.resize(gray, (64, 64))

    # Apply circular mask: chi giu vung tron giua, bo goc vuong
    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(mask, (32, 32), 28, 255, -1)  # ban kinh 28px / 64px
    # Vung ngoai mask -> set thanh 255 (trang = unmarked background)
    resized = np.where(mask == 255, resized, 255).astype(np.uint8)

    return resized


def predict_bubble(bubble_img, model):
    """
    Buoc 3: Dung CNN model de du doan o da to (marked) hay chua to (unmarked).
    
    Model omr_cnn_model_v2.keras:
      - Input: (64, 64, 1) - raw pixel 0-255 (co Rescaling(1/255) ben trong)
      - Output: sigmoid -> 0 = marked (to), 1 = unmarked (chua to)
    
    Ket hop CNN prediction voi pixel analysis de tang do chinh xac.
    """
    try:
        resized = _preprocess_bubble(bubble_img)
        if resized is None:
            return "unmarked", 0.0

        # ---- CNN Prediction ----
        input_tensor = resized.astype("float32").reshape(1, 64, 64, 1)
        pred = model.predict(input_tensor, verbose=0)[0][0]

        # ---- Pixel Analysis (bo tro cho CNN) ----
        # Tinh mean pixel trong vung tron trung tam
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(mask, (32, 32), 22, 255, -1)  # vung trung tam nho hon
        center_pixels = resized[mask == 255]
        mean_val = center_pixels.mean() if len(center_pixels) > 0 else 255
        dark_ratio = np.sum(center_pixels < 170) / max(len(center_pixels), 1)

        # ---- Ket hop: CNN score + pixel analysis ----
        # CNN output: 0 = marked, 1 = unmarked.
        cnn_says_marked = pred < 0.5
        pixel_says_marked = (mean_val < 205) and (dark_ratio > 0.30)

        if cnn_says_marked and pixel_says_marked:
            # Ca 2 dong y -> rat tu tin la marked
            confidence = max(1.0 - pred, 0.7)
            return "marked", float(confidence)
        elif cnn_says_marked and not pixel_says_marked:
            # CNN noi marked nhung pixel khong dong y (nghi ngo o to rat nhe)
            if pred < 0.15 or mean_val < 210:
                return "marked", float((1.0 - pred) * 0.8)  # giam confidence
            else:
                return "unmarked", float(pred)
        elif not cnn_says_marked and pixel_says_marked:
            # CNN noi unmarked nhung pixel ro rang toi -> tin vao pixel
            # Dieu kien noi long: mean < 200 (ro rang toi) HOAC dark_ratio > 0.38 (nhieu pixel toi)
            if mean_val < 200 or dark_ratio > 0.38:
                return "marked", float(dark_ratio)
            else:
                return "unmarked", float(pred)
        else:
            # Ca 2 dong y la unmarked
            # Rescue pass: neu pixel cung co tin hieu nhe -> giu la unmarked nhung kiem tra them
            # mean < 213 AND dark > 0.15 -> co the to rat nhe, giu nguyen unmarked
            return "unmarked", float(pred)

    except Exception:
        return "unmarked", 0.0


def predict_bubble_debug(bubble_img, model):
    """
    Phien ban debug cua predict_bubble.
    Tra ve them thong tin chi tiet de troubleshoot.
    """
    try:
        resized = _preprocess_bubble(bubble_img)
        if resized is None:
            return "unmarked", 0.0, {}

        input_tensor = resized.astype("float32").reshape(1, 64, 64, 1)
        pred = model.predict(input_tensor, verbose=0)[0][0]

        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(mask, (32, 32), 22, 255, -1)
        center_pixels = resized[mask == 255]
        mean_val = float(center_pixels.mean()) if len(center_pixels) > 0 else 255.0
        dark_ratio = float(np.sum(center_pixels < 170) / max(len(center_pixels), 1))

        status, conf = predict_bubble(bubble_img, model)

        debug_info = {
            "cnn_raw": float(pred),
            "pixel_mean": mean_val,
            "dark_ratio": dark_ratio,
            "final_status": status,
            "final_conf": conf,
        }
        return status, conf, debug_info
    except Exception:
        return "unmarked", 0.0, {}


def predict_bubble_threshold(bubble_img):
    """
    Fallback: Nhan dien bang nguong pixel khi khong co model CNN.
    O da to se co nhieu pixel toi hon (mean thap hon).
    """
    try:
        resized = _preprocess_bubble(bubble_img)
        if resized is None:
            return "unmarked", 0.0

        # Tinh mean pixel trong vung tron trung tam
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(mask, (32, 32), 22, 255, -1)
        center_pixels = resized[mask == 255]
        mean_val = center_pixels.mean() if len(center_pixels) > 0 else 255

        dark_ratio = np.sum(center_pixels < 170) / max(len(center_pixels), 1)

        # Nguong: o da to co mean < 205 VA dark_ratio > 0.30
        if mean_val < 205 and dark_ratio > 0.30:
            confidence = min((220 - mean_val) / 30.0 + dark_ratio, 1.0)
            return "marked", confidence
        elif mean_val < 200 or dark_ratio > 0.38:
            # Pixel ro rang toi (noi long nguong giong predict_bubble)
            confidence = max(0.5, dark_ratio)
            return "marked", confidence
        elif mean_val < 195:
            # Rat toi -> chac chan marked
            return "marked", 0.9
        else:
            return "unmarked", 0.0
    except Exception:
        return "unmarked", 0.0


# ============================================================
# Buoc 4 & 5: Suy ra dap an tung cau & So sanh voi dap an chuan
# ============================================================
def grade_answers(student_answers_raw, answer_key, num_questions=100):
    """
    Buoc 4: Suy ra dap an tung cau
      - Voi moi cau: xem o nao duoc to (marked)
      - Neu nhieu o to -> lay o co confidence cao nhat
      
    Buoc 5: So sanh voi dap an chuan
    
    Buoc 6: Xuat ra diem
    
    Args:
        student_answers_raw: dict {q_idx_0based: [(choice_idx, confidence), ...]}
        answer_key: dict {"1": "A", "2": "C", ...}
        num_questions: so cau hoi (100)
    
    Returns:
        results: dict voi diem, cau dung, cau sai, chi tiet
    """
    final_answers = {}
    correct_count = 0
    wrong_list = []
    blank_list = []

    for q in range(num_questions):
        q_num = str(q + 1)
        marked = student_answers_raw.get(q, [])

        if not marked:
            # Khong to o nao
            final_answers[q_num] = "-"
            blank_list.append(q_num)
        elif len(marked) == 1:
            # Chi to dung 1 o -> dap an ro rang
            choice_i, conf = marked[0]
            letter = chr(65 + choice_i)  # 0->A, 1->B, 2->C, 3->D
            final_answers[q_num] = letter
            if answer_key.get(q_num, "?") == letter:
                correct_count += 1
            else:
                wrong_list.append(q_num)
        else:
            # Nhieu o duoc to -> lay o co confidence cao nhat
            best = max(marked, key=lambda x: x[1])
            letter = chr(65 + best[0])
            final_answers[q_num] = letter
            if answer_key.get(q_num, "?") == letter:
                correct_count += 1
            else:
                wrong_list.append(q_num)

    score_10 = round((correct_count / num_questions) * 10, 2)

    return {
        "score_10": score_10,
        "correct": correct_count,
        "wrong_count": len(wrong_list),
        "wrong_list": wrong_list,
        "blank_count": len(blank_list),
        "blank_list": blank_list,
        "final_answers": final_answers,
    }