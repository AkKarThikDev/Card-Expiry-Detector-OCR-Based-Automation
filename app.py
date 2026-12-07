
import calendar
import os
import re
from datetime import date

import cv2
import numpy as np
import pytesseract
import streamlit as st
from PIL import Image


# -------------------- PAGE CONFIG --------------------

st.set_page_config(
    page_title="CardSense | Expiry Detector",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Tesseract configuration
tesseract_cmd = os.getenv(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
pytesseract.pytesseract.tesseract_cmd = tesseract_cmd


# -------------------- CUSTOM CSS --------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background: linear-gradient(145deg, #080F20 0%, #101B35 55%, #0B1429 100%);
    color: #F1F5F9;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Hide Streamlit decoration */
#MainMenu, footer, header {
    visibility: hidden;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #172B50, #142747, #123B63);
    border: 1px solid rgba(96,165,250,0.22);
    border-radius: 22px;
    padding: 35px 38px;
    margin-bottom: 25px;
    position: relative;
}

.hero-tag {
    display: inline-block;
    color: #67E8F9;
    background: rgba(34,211,238,0.10);
    border: 1px solid rgba(34,211,238,0.25);
    padding: 6px 13px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 2.6rem;
    font-weight: 800;
    margin: 18px 0 8px 0;
}

.hero p {
    color: #B8C8DF;
    font-size: 15px;
    margin-bottom: 0;
    line-height: 1.7;
}

/* Section headings */
.section-title {
    font-size: 1.25rem;
    font-weight: 750;
    color: #F8FAFC;
    margin-top: 15px;
    margin-bottom: 15px;
}

.section-caption {
    color: #94A3B8;
    font-size: 13px;
    margin-top: -10px;
    margin-bottom: 18px;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: rgba(22, 39, 69, 0.75);
    border: 1px dashed #3985C8;
    border-radius: 17px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] label {
    color: #E2E8F0 !important;
}

/* Result cards */
.result-card {
    background: linear-gradient(145deg, #1B3153, #142743);
    border: 1px solid rgba(96,165,250,0.25);
    border-radius: 17px;
    padding: 23px;
    min-height: 125px;
}

.metric-label {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 1.3px;
}

.metric-value {
    color: #67E8F9;
    font-size: 2.15rem;
    font-weight: 800;
    margin-top: 10px;
}

/* Information cards */
.info-card {
    background: rgba(25, 43, 72, 0.85);
    border: 1px solid rgba(148,163,184,0.15);
    border-radius: 16px;
    padding: 20px;
    min-height: 145px;
}

.info-icon {
    font-size: 25px;
    margin-bottom: 10px;
}

.info-card h4 {
    color: #F1F5F9;
    font-size: 15px;
    margin: 5px 0;
}

.info-card p {
    color: #94A3B8;
    font-size: 12px;
    line-height: 1.6;
}

/* Privacy notice */
.privacy {
    background: rgba(14, 116, 144, 0.12);
    border: 1px solid rgba(34,211,238,0.22);
    border-radius: 13px;
    padding: 16px 19px;
    color: #BAE6FD;
    font-size: 13px;
    line-height: 1.7;
    margin-bottom: 25px;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 25px 0 5px 0;
    border-top: 1px solid rgba(148,163,184,0.12);
    margin-top: 35px;
}

/* Streamlit metric */
[data-testid="stMetric"] {
    background: rgba(25,43,72,0.85);
    border: 1px solid rgba(96,165,250,0.18);
    border-radius: 13px;
    padding: 15px;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}

[data-testid="stMetricValue"] {
    color: #E0F2FE !important;
}

/* Buttons */
.stButton button {
    background: linear-gradient(90deg, #0891B2, #2563EB);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 650;
}

.stButton button:hover {
    border: 1px solid #67E8F9;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# -------------------- OCR + EXPIRY DETECTION --------------------

EXPIRY_PATTERN = re.compile(
    r"(?<!\d)(0[1-9]|1[0-2])\s*/\s*(\d{2}|\d{4})(?!\d)"
)


def detect_expiry(uploaded_image):

    pil_image = Image.open(uploaded_image).convert("RGB")

    image = np.array(pil_image)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    height, width = image_bgr.shape[:2]

    if width < 1000:
        scale = 1000 / width

        image_bgr = cv2.resize(
            image_bgr,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_CUBIC
        )

    ocr_data = pytesseract.image_to_data(
        image_bgr,
        output_type=pytesseract.Output.DICT,
        config="--psm 11"
    )

    candidates = []

    for i, word in enumerate(ocr_data["text"]):

        word = word.strip()
        match = EXPIRY_PATTERN.search(word)

        if match:

            month = int(match.group(1))
            year_text = match.group(2)

            year = int(year_text)

            if len(year_text) == 2:
                year += 2000

            candidates.append({
                "text": f"{month:02d}/{year_text}",
                "month": month,
                "year": year,
                "left": ocr_data["left"][i],
                "top": ocr_data["top"][i],
                "width": ocr_data["width"][i],
                "height": ocr_data["height"][i],
                "confidence": float(ocr_data["conf"][i])
            })

    if not candidates:
        return image_bgr, None, None

    selected = max(
        candidates,
        key=lambda item: item["confidence"]
    )

    x = selected["left"]
    y = selected["top"]
    w = selected["width"]
    h = selected["height"]

    annotated = image_bgr.copy()

    cv2.rectangle(
        annotated,
        (x, y),
        (x + w, y + h),
        (40, 220, 150),
        3
    )

    return image_bgr, annotated, selected


# -------------------- EXPIRY CALCULATION --------------------

def get_expiry_details(month, year):

    last_day = calendar.monthrange(year, month)[1]

    expiry_date = date(year, month, last_day)

    today = date.today()

    remaining_days = (expiry_date - today).days

    if remaining_days < 0:
        status = "EXPIRED"

    elif remaining_days == 0:
        status = "EXPIRES TODAY"

    else:
        status = "VALID"

    return expiry_date, remaining_days, status



# -------------------- HERO SECTION --------------------

st.html("""
<div class="hero">
    <span class="hero-tag">
        ✦ SMART OCR TECHNOLOGY
    </span>

    <h1>CardSense 💳</h1>

    <p>
        Intelligent ATM Card Expiry Detection
        <br>
        Extract expiry dates from card images using
        Computer Vision, Tesseract OCR and Python.
    </p>
</div>
""")



# -------------------- PRIVACY NOTICE --------------------

st.markdown("""
<div class="privacy">
    🔒 <b>Privacy First</b><br>
    Use only sample or safely redacted card images.
    Never upload an unredacted payment card.
    OCR processes the uploaded image, but this application
    does not display or save the extracted card number.
</div>
""", unsafe_allow_html=True)


# -------------------- UPLOAD SECTION --------------------

st.markdown(
    '<div class="section-title">01 &nbsp; Upload Card Image</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-caption">Select a clear image to begin expiry detection.</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose your card image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG."
)


# -------------------- INSTRUCTIONS --------------------

if uploaded_file is None:

    st.markdown(
        '<div class="section-title">02 &nbsp; How It Works</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="info-icon">📤</div>
            <h4>Upload Image</h4>
            <p>
                Upload a clear ATM card image
                with the expiry date visible.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="info-icon">🔍</div>
            <h4>OCR Processing</h4>
            <p>
                Tesseract OCR extracts text
                and Regex identifies the expiry date.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="info-icon">📊</div>
            <h4>Expiry Analysis</h4>
            <p>
                Calculate the expiry date,
                remaining days and card status.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        CARDSENSE &nbsp; | &nbsp; POWERED BY PYTHON + OPENCV + TESSERACT OCR
        <br><br>
        Smart Detection. Simple Experience.
    </div>
    """, unsafe_allow_html=True)

    st.stop()


# -------------------- IMAGE PROCESSING --------------------

try:

    with st.spinner("Analyzing card image using OCR..."):

        original, annotated, detected = detect_expiry(uploaded_file)

    st.markdown(
        '<div class="section-title">02 &nbsp; Detection Analysis</div>',
        unsafe_allow_html=True
    )

    left_col, right_col = st.columns(
        [1.05, 1],
        gap="large"
    )

    with left_col:

        st.markdown("#### 📷 Uploaded Image")

        st.image(
            cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
            use_container_width=True
        )

    with right_col:

        st.markdown("#### 🎯 OCR Detection Result")

        if detected is None:

            st.image(
                cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
                caption="No expiry date detected",
                use_container_width=True
            )

            st.error(
                "Expiry date not detected. "
                "Try a clearer image with the expiry date visible."
            )

            st.caption(
                "Expected format: MM/YY or MM/YYYY"
            )

        else:

            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption="Detected expiry date highlighted",
                use_container_width=True
            )

            expiry_date, remaining_days, status = get_expiry_details(
                detected["month"],
                detected["year"]
            )

            # Expiry date card
            st.html(f"""
            <div class="result-card">
                <div class="metric-label">
                    DETECTED EXPIRY DATE
                </div>

                <div class="metric-value">
                    {detected['text']}
                </div>
            </div>
            """)


            st.write("")

            metric1, metric2 = st.columns(2)

            with metric1:
                st.metric(
                    "Expiry Date",
                    expiry_date.strftime("%d %b %Y")
                )

            with metric2:
                st.metric(
                    "Days Remaining",
                    remaining_days
                )

            st.write("")

            if status == "VALID":

                st.success(
                    f"🟢 CARD STATUS: VALID — "
                    f"{remaining_days} days remaining."
                )

            elif status == "EXPIRES TODAY":

                st.warning(
                    "🟡 CARD STATUS: EXPIRES TODAY."
                )

            else:

                st.error(
                    f"🔴 CARD STATUS: EXPIRED — "
                    f"{abs(remaining_days)} days ago."
                )

            st.caption(
                "Expiry is calculated using the last calendar day "
                "of the detected month. This is an OCR-based estimate, "
                "not a bank or payment-network verification."
            )


except pytesseract.pytesseract.TesseractNotFoundError:

    st.error(
        "Tesseract OCR was not found. Check your Tesseract installation "
        "and TESSERACT_CMD configuration."
    )

except Exception as error:

    st.error(f"Could not process this image: {error}")

    st.caption(
        "Try uploading a valid JPG or PNG image."
    )


# -------------------- FOOTER --------------------

st.markdown("""
<div class="footer">
    CARDSENSE &nbsp; | &nbsp; INTELLIGENT CARD EXPIRY DETECTION
    <br><br>
    Built with Python · OpenCV · Tesseract OCR · Streamlit
</div>
""", unsafe_allow_html=True)
