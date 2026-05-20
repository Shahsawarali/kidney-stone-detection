"""
Kidney Stone Detection System — Streamlit Cloud Version
Final Year Project | University of Agriculture, Peshawar | 2022-2026
Shahsawar Ali Shah & Muhammad Sameer Shakeel | Supervisor: Ms. Lala Rukh

This version downloads best.pt from Google Drive automatically on first run.
"""

import streamlit as st
import numpy as np
import os
import tempfile
from PIL import Image, ImageDraw
from datetime import datetime
from fpdf import FPDF

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Kidney Stone Detection System",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
.ks-header {
    background: linear-gradient(135deg,#0d2b5e 0%,#1a56b0 60%,#2a7fd4 100%);
    color:#fff; padding:24px 32px 18px; border-radius:14px;
    text-align:center; margin-bottom:18px;
    box-shadow:0 4px 20px rgba(0,0,0,0.25);
}
.ks-header h1 { margin:0 0 6px; font-size:2rem; font-weight:800; color:#fff; }
.ks-header p  { margin:2px 0; opacity:0.88; color:#fff; }
.ks-header .meta { font-size:0.78em; opacity:0.65; }
.ks-disclaimer {
    background:rgba(251,191,36,0.15); border-left:4px solid #f59e0b;
    border-radius:0 8px 8px 0; padding:10px 16px; margin-bottom:16px;
    font-size:0.88em; line-height:1.55;
}
.ks-stone-card {
    background:rgba(59,130,246,0.08); border:1px solid rgba(59,130,246,0.25);
    border-radius:10px; padding:12px 16px; margin:8px 0;
}
.ks-footer {
    text-align:center; padding:14px; border-radius:10px;
    font-size:0.8em; line-height:1.7; margin-top:20px;
    border:1px solid rgba(0,0,0,0.1);
}
div.stButton > button:first-child {
    background:linear-gradient(135deg,#1a56b0,#2a7fd4);
    color:white; font-weight:700; font-size:1.05em;
    border:none; border-radius:9px; padding:10px 0; width:100%;
    box-shadow:0 3px 14px rgba(26,86,176,0.35);
}
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Download model from Google Drive (runs only once)
# ─────────────────────────────────────────────────────────────
MODEL_LOCAL = "best.pt"

@st.cache_resource(show_spinner=False)
def load_model():
    from ultralytics import YOLO

    # If model already exists locally (uploaded to GitHub or present)
    if os.path.exists(MODEL_LOCAL):
        return YOLO(MODEL_LOCAL)

    # Otherwise download from Google Drive
    # !! REPLACE THIS with your actual Google Drive file ID !!
    GDRIVE_FILE_ID = "YOUR_GOOGLE_DRIVE_FILE_ID"

    if GDRIVE_FILE_ID == "YOUR_GOOGLE_DRIVE_FILE_ID":
        st.error("Model file not found. Please set your Google Drive File ID in app.py")
        st.stop()

    st.info("Downloading model from Google Drive (first time only)...")
    import gdown
    url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
    gdown.download(url, MODEL_LOCAL, quiet=False)

    if not os.path.exists(MODEL_LOCAL):
        st.error("Model download failed. Check your Google Drive File ID.")
        st.stop()

    return YOLO(MODEL_LOCAL)


# ─────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────
def safe(t):
    return str(t).encode("latin-1", errors="ignore").decode("latin-1")

def run_detection(model, image_pil, conf):
    arr = np.array(image_pil.convert("RGB"))
    res = model.predict(source=arr, conf=conf, iou=0.45, verbose=False)
    dets = []
    if res and res[0].boxes is not None:
        for box in res[0].boxes:
            x1,y1,x2,y2 = box.xyxy[0].tolist()
            cls = int(box.cls[0])
            dets.append({
                "x1":int(x1),"y1":int(y1),"x2":int(x2),"y2":int(y2),
                "confidence":float(box.conf[0]),
                "class_name":model.names.get(cls,"kidney_stone"),
                "width_px":int(x2-x1),"height_px":int(y2-y1),
            })
    return dets

def calc(det, ps):
    w,h = det["width_px"]*ps, det["height_px"]*ps
    return {
        "size_mm":round(max(w,h),1), "width_mm":round(w,1),
        "height_mm":round(h,1), "area_mm2":round(w*h,1),
        "circularity":round(min(w,h)/max(w,h),2) if max(w,h)>0 else 0,
        "center_x":(det["x1"]+det["x2"])//2,
        "center_y":(det["y1"]+det["y2"])//2,
    }

def get_notes(s):
    if s < 4:  return "Small Stone (<4mm)","green","High chance of passing naturally (80-90%). Increase fluid intake 2-3L/day. Monitor for fever or pain."
    if s < 7:  return "Medium Stone (4-7mm)","orange","May pass with medical help. Alpha-blockers may assist. Urologist consultation advised."
    if s < 10: return "Large Stone (7-10mm)","red","Unlikely to pass alone. ESWL or ureteroscopy may be needed. See a urologist."
    return "Very Large Stone (>10mm)","red","Surgery usually required. ESWL, ureteroscopy or PCNL recommended. Immediate urologist consultation."

COLORS = [(239,68,68),(249,115,22),(234,179,8),(34,197,94),(59,130,246)]

def draw_boxes(image_pil, dets, meas):
    im = image_pil.convert("RGBA").copy()
    ov = Image.new("RGBA", im.size, (0,0,0,0))
    do = ImageDraw.Draw(ov)
    di = ImageDraw.Draw(im)
    for i,(d,m) in enumerate(zip(dets,meas)):
        c = COLORS[i % len(COLORS)]
        x1,y1,x2,y2 = d["x1"],d["y1"],d["x2"],d["y2"]
        do.rectangle([x1,y1,x2,y2], fill=(*c,45))
        for o in range(3):
            di.rectangle([x1-o,y1-o,x2+o,y2+o], outline=(*c,255))
        L = 14
        for sx,sy,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            di.line([sx,sy,sx+dx*L,sy], fill=(*c,255), width=3)
            di.line([sx,sy,sx,sy+dy*L], fill=(*c,255), width=3)
        lbl = f"Stone {i+1}  {m['size_mm']}mm  ({d['confidence']*100:.0f}%)"
        ly  = max(0, y1-24)
        tb  = di.textbbox((x1,ly), lbl)
        di.rounded_rectangle([tb[0]-4,tb[1]-3,tb[2]+4,tb[3]+3], radius=4, fill=(*c,220))
        di.text((x1,ly), lbl, fill=(255,255,255))
        cx,cy,r = m["center_x"],m["center_y"],11
        di.ellipse([cx-r,cy-r,cx+r,cy+r], fill=(*c,210), outline=(255,255,255,255))
        di.text((cx-4,cy-7), str(i+1), fill=(255,255,255))
    return Image.alpha_composite(im,ov).convert("RGB")

def make_pdf(dets, meas, modality, ps, ann):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_fill_color(13,43,94); pdf.rect(0,0,210,36,"F")
    pdf.set_text_color(255,255,255); pdf.set_font("Helvetica","B",16)
    pdf.set_xy(10,7); pdf.cell(0,8,safe("KIDNEY STONE DETECTION REPORT"),ln=True,align="C")
    pdf.set_font("Helvetica","",9)
    pdf.set_xy(10,18); pdf.cell(0,5,safe("University of Agriculture, Peshawar  |  FYP 2022-2026"),ln=True,align="C")
    pdf.set_xy(10,25); pdf.cell(0,5,safe("Shahsawar Ali Shah & Muhammad Sameer Shakeel  |  Supervisor: Ms. Lala Rukh"),ln=True,align="C")
    pdf.set_text_color(0,0,0); pdf.set_y(42)
    now = datetime.now()
    pdf.set_font("Helvetica","B",11); pdf.cell(0,7,safe("SCAN INFORMATION"),ln=True)
    pdf.set_draw_color(13,43,94); pdf.line(10,pdf.get_y(),200,pdf.get_y()); pdf.ln(2)
    for lbl,val in [("Date",now.strftime("%Y-%m-%d %H:%M:%S")),("Modality",modality),
                    ("Pixel Spacing",f"{ps} mm/pixel"),("Stones Detected",str(len(dets)))]:
        pdf.set_font("Helvetica","B",10); pdf.cell(55,6,safe(lbl+":"))
        pdf.set_font("Helvetica","",10); pdf.cell(0,6,safe(val),ln=True)
    pdf.ln(4)
    if ann:
        try:
            tmp = tempfile.NamedTemporaryFile(suffix=".png",delete=False)
            ann.save(tmp.name); tmp.close()
            iw,ih = ann.size; mw=90; rh=ih*(mw/iw)
            pdf.set_font("Helvetica","B",11); pdf.cell(0,7,safe("DETECTION IMAGE"),ln=True)
            pdf.line(10,pdf.get_y(),200,pdf.get_y()); pdf.ln(2)
            pdf.image(tmp.name,x=10,y=pdf.get_y(),w=mw,h=rh)
            pdf.ln(rh+5); os.unlink(tmp.name)
        except: pass
    if dets:
        pdf.set_font("Helvetica","B",11); pdf.cell(0,7,safe("STONE MEASUREMENTS"),ln=True)
        pdf.line(10,pdf.get_y(),200,pdf.get_y()); pdf.ln(2)
        for i,(d,m) in enumerate(zip(dets,meas)):
            pdf.set_fill_color(230,240,255); pdf.set_font("Helvetica","B",10)
            pdf.cell(0,6,safe(f"  Stone {i+1}"),ln=True,fill=True)
            pdf.set_font("Helvetica","",10)
            for k,v in [("Size",f"{m['size_mm']} mm"),("Width",f"{m['width_mm']} mm"),
                        ("Height",f"{m['height_mm']} mm"),("Area",f"{m['area_mm2']} mm2"),
                        ("Circularity",str(m["circularity"])),
                        ("Confidence",f"{d['confidence']*100:.1f}%")]:
                pdf.cell(10); pdf.set_font("Helvetica","B",10); pdf.cell(35,5,safe(k+":"))
                pdf.set_font("Helvetica","",10); pdf.cell(0,5,safe(v),ln=True)
            pdf.ln(2)
        pdf.set_font("Helvetica","B",11); pdf.cell(0,7,safe("CLINICAL NOTES"),ln=True)
        pdf.line(10,pdf.get_y(),200,pdf.get_y()); pdf.ln(2)
        for i,(d,m) in enumerate(zip(dets,meas)):
            t,_,n = get_notes(m["size_mm"])
            pdf.set_font("Helvetica","B",10); pdf.cell(0,6,safe(f"Stone {i+1}: {t}"),ln=True)
            pdf.set_font("Helvetica","",9); pdf.multi_cell(0,5,safe(n)); pdf.ln(2)
    else:
        pdf.set_font("Helvetica","B",12); pdf.set_text_color(0,150,0)
        pdf.cell(0,10,safe("No kidney stones detected."),ln=True,align="C")
        pdf.set_text_color(0,0,0)
    pdf.ln(5); pdf.set_font("Helvetica","I",8); pdf.set_fill_color(255,243,205)
    pdf.multi_cell(0,5,safe(f"DISCLAIMER: AI research tool only. Not a medical diagnosis. "
        f"Always consult a radiologist. Generated: {now.strftime('%Y-%m-%d %H:%M:%S')}"),fill=True)
    out = tempfile.NamedTemporaryFile(suffix=".pdf",delete=False,prefix="kidney_report_")
    pdf.output(out.name)
    return out.name


# ═════════════════════════════════════════════════════════════
# MAIN UI
# ═════════════════════════════════════════════════════════════

# Header
st.markdown("""
<div class="ks-header">
  <h1>🧬 Kidney Stone Detection System</h1>
  <p>AI-Powered CT Scan Analysis &nbsp;|&nbsp; YOLOv8 Deep Learning &nbsp;|&nbsp; Real-Time Size Estimation</p>
  <p class="meta">Final Year Project &nbsp;•&nbsp; University of Agriculture, Peshawar &nbsp;•&nbsp;
    Shahsawar Ali Shah &amp; Muhammad Sameer Shakeel &nbsp;•&nbsp;
    Supervisor: Ms. Lala Rukh &nbsp;•&nbsp; 2022–2026</p>
</div>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="ks-disclaimer">
  <strong>⚠️ Medical Disclaimer:</strong>
  This tool is for <strong>research and educational purposes only</strong>.
  It does <em>not</em> replace professional medical diagnosis.
  Always consult a qualified radiologist or urologist.
</div>
""", unsafe_allow_html=True)

# Load model
with st.spinner("Loading AI model..."):
    model = load_model()
st.success("✅ Model loaded and ready!")

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Detection Settings")
    st.markdown("---")
    ps   = st.slider("Pixel Spacing (mm/pixel)", 0.10, 1.0, 0.35, 0.05,
                     help="Standard CT: 0.35 | Ultrasound: 0.20–0.50")
    mod  = st.radio("Imaging Modality", ["CT Scan","Ultrasound"])
    conf = st.slider("Confidence Threshold", 0.10, 0.95, 0.50, 0.05,
                     help="Lower = more detections | Higher = more certain")
    st.markdown("---")
    st.markdown("### ℹ️ How to Use")
    st.markdown("""
1. Upload a CT scan image
2. Adjust pixel spacing
3. Choose modality
4. Set confidence threshold
5. Click **Analyze Image**
6. Download the PDF report
    """)
    st.markdown("---")
    st.caption("YOLOv8 • Streamlit • University of Agriculture Peshawar")

# Two-column layout
col1, col2 = st.columns(2, gap="medium")

with col1:
    st.markdown("### 📤 Upload CT Scan Image")
    uploaded = st.file_uploader(
        "Upload image", type=["jpg","jpeg","png","bmp"],
        label_visibility="collapsed"
    )
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded CT Scan", use_container_width=True)
    else:
        st.info("👆 Upload a CT scan image to begin.")

    st.markdown("---")
    analyze = st.button(
        "🔍 Analyze Image",
        disabled=uploaded is None,
        use_container_width=True
    )

with col2:
    st.markdown("### 🔬 Detection Result")
    if not analyze:
        st.info("Detection result will appear here after clicking Analyze.")

# Run analysis
if analyze and uploaded:
    image = Image.open(uploaded).convert("RGB")
    with st.spinner("Analyzing CT scan..."):
        dets = run_detection(model, image, conf)
        meas = [calc(d, ps) for d in dets]
        ann  = draw_boxes(image, dets, meas)

    with col2:
        st.image(ann, caption="Annotated Image", use_container_width=True)

    st.markdown("---")

    if not dets:
        st.success("✅ No kidney stones detected above confidence threshold. "
                   "Try lowering the confidence slider if you suspect a stone.")
    else:
        st.markdown(f"### 🔴 {len(dets)} Stone(s) Detected")
        stone_cols = st.columns(min(len(dets), 3))
        for i,(d,m) in enumerate(zip(dets,meas)):
            with stone_cols[i % len(stone_cols)]:
                t,color,n = get_notes(m["size_mm"])
                bc = {"green":"#166534","orange":"#92400e","red":"#991b1b"}[color]
                bg = {"green":"#dcfce7","orange":"#fef3c7","red":"#fee2e2"}[color]
                st.markdown(f"""
                <div class="ks-stone-card">
                  <b>Stone {i+1}</b><br>
                  <span style="background:{bg};color:{bc};padding:2px 8px;
                    border-radius:999px;font-size:0.78em;font-weight:600;">{t}</span>
                  <br><br>
                  📏 Size: <b>{m['size_mm']} mm</b><br>
                  ↔️ Width: {m['width_mm']} mm<br>
                  ↕️ Height: {m['height_mm']} mm<br>
                  📐 Area: {m['area_mm2']} mm²<br>
                  ⭕ Circularity: {m['circularity']}<br>
                  🎯 Confidence: <b>{d['confidence']*100:.1f}%</b><br>
                  📍 Location: ({m['center_x']}, {m['center_y']}) px
                </div>""", unsafe_allow_html=True)

        st.markdown("### 📋 Clinical Notes")
        for i,(d,m) in enumerate(zip(dets,meas)):
            t,color,n = get_notes(m["size_mm"])
            icon = {"green":"🟢","orange":"🟡","red":"🔴"}[color]
            with st.expander(f"{icon} Stone {i+1}: {t}", expanded=True):
                st.write(n)

    # PDF download
    st.markdown("### 📥 Download PDF Report")
    pdf_path = make_pdf(dets, meas, mod, ps, ann)
    with open(pdf_path,"rb") as f:
        st.download_button(
            label="⬇️ Download PDF Report",
            data=f.read(),
            file_name=f"kidney_stone_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    os.unlink(pdf_path)

# Footer
st.markdown("""
<div class="ks-footer">
  <strong>Kidney Stone Detection Using Deep Learning</strong> &bull;
  Final Year Project &bull; University of Agriculture, Peshawar &bull; 2022–2026<br>
  Shahsawar Ali Shah &amp; Muhammad Sameer Shakeel &bull;
  Supervisor: Ms. Lala Rukh &bull; Model: YOLOv8 &bull; Framework: Streamlit
</div>
""", unsafe_allow_html=True)
