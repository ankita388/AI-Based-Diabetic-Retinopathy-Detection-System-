# ============================================
# IMPORT LIBRARIES
# ============================================

import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="🧠",
    layout="wide"
)

# ============================================
# CUSTOM CSS DESIGN
# ============================================

st.markdown("""
<style>

.main {
    background: linear-gradient(to right, #141e30, #243b55);
    color: white;
}

h1 {
    color: #00ffd5;
    text-align: center;
    font-size: 45px;
    font-weight: bold;
}

h2, h3 {
    color: #00ffd5;
}

.stButton>button {
    background-color: #ff4b4b;
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    border: none;
}

.stButton>button:hover {
    background-color: #ff1e1e;
    color: white;
}

.stTextInput>div>div>input {
    background-color: #f0f2f6;
    color: black;
}

.stNumberInput>div>div>input {
    background-color: #f0f2f6;
    color: black;
}

.stFileUploader {
    background-color: #1c1c1c;
    padding: 10px;
    border-radius: 10px;
}

.css-1d391kg {
    background-color: #1c1c1c;
}

</style>
""", unsafe_allow_html=True)

# ============================================
# MODEL CLASS
# ============================================

class CNN_Retino(nn.Module):

    def __init__(self, params):

        super(CNN_Retino, self).__init__()

        Cin, Hin, Win = params["shape_in"]
        init_f = params["initial_filters"]
        num_fc1 = params["num_fc1"]
        num_classes = params["num_classes"]

        self.dropout_rate = params["dropout_rate"]

        self.conv1 = nn.Conv2d(Cin, init_f, 3, padding=1)
        self.conv2 = nn.Conv2d(init_f, 2 * init_f, 3, padding=1)
        self.conv3 = nn.Conv2d(2 * init_f, 4 * init_f, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear((4 * init_f) * (224 // 8) * (224 // 8), num_fc1)
        self.fc2 = nn.Linear(num_fc1, num_classes)

    def forward(self, X):

        X = self.pool(F.relu(self.conv1(X)))
        X = self.pool(F.relu(self.conv2(X)))
        X = self.pool(F.relu(self.conv3(X)))

        X = X.view(X.size(0), -1)

        X = F.relu(self.fc1(X))
        X = F.dropout(X, self.dropout_rate)

        X = self.fc2(X)

        return F.log_softmax(X, dim=1)

# ============================================
# MODEL PARAMETERS
# ============================================

params_model = {
    "shape_in": (3, 224, 224),
    "initial_filters": 32,
    "num_fc1": 128,
    "dropout_rate": 0.5,
    "num_classes": 2
}

# ============================================
# LOAD MODEL
# ============================================

model = CNN_Retino(params_model)

model.load_state_dict(
    torch.load("best_model.pt", map_location='cpu')
)

model.eval()

# ============================================
# CLASS LABELS
# ============================================

classes = ['DR', 'No_DR']

# ============================================
# IMAGE TRANSFORM
# ============================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ============================================
# SIDEBAR
# ============================================

st.sidebar.title("🩺 About Project")

st.sidebar.info("""
This AI-powered system detects
Diabetic Retinopathy using
Deep Learning and CNN.

📌 Features:
- Retina image analysis
- Disease prediction
- Confidence score
- Fast diagnosis support
""")

st.sidebar.success("Developed using PyTorch + Streamlit")

# ============================================
# MAIN TITLE
# ============================================

st.markdown(
    "<h1>🧠 Diabetic Retinopathy Detection System</h1>",
    unsafe_allow_html=True
)

st.write("")

# ============================================
# USER INFORMATION
# ============================================

col1, col2 = st.columns(2)

with col1:
    name = st.text_input("👤 Enter Patient Name")

with col2:
    age = st.number_input(
        "🎂 Enter Age",
        min_value=1,
        max_value=120
    )

st.write("")

# ============================================
# IMAGE UPLOAD
# ============================================

uploaded_file = st.file_uploader(
    "📤 Upload Retina Image",
    type=["jpg", "jpeg", "png"]
)

# ============================================
# PREDICTION
# ============================================

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")

    st.image(
        img,
        caption="🖼 Uploaded Retina Image",
        use_column_width=True
    )

    # PREPROCESS IMAGE
    img_tensor = transform(img).unsqueeze(0)

    # MODEL PREDICTION
    with torch.no_grad():

        outputs = model(img_tensor)

        probabilities = torch.exp(outputs)

        confidence, pred = torch.max(probabilities, 1)

        result = classes[pred.item()]

    st.write("")

    # ============================================
    # RESULT DISPLAY
    # ============================================

    st.subheader(f"🔍 Prediction Result: {result}")

    st.write(
        f"📊 Confidence Score: {confidence.item()*100:.2f}%"
    )

    # ============================================
    # PROGRESS BAR
    # ============================================

    st.progress(float(confidence.item()))

    # ============================================
    # STATUS MESSAGE
    # ============================================

    if result == "DR":

        st.error(
            "⚠️ Diabetic Retinopathy Detected"
        )

        st.warning("""
        Please consult an eye specialist
        for further diagnosis and treatment.
        """)

    else:

        st.success(
            "✅ No Diabetic Retinopathy Detected"
        )

    # ============================================
    # CONFIDENCE CHART
    # ============================================

    st.subheader("📈 Prediction Probability")

    fig, ax = plt.subplots(figsize=(5,3))

    probs = probabilities.numpy()[0]

    ax.bar(classes, probs)

    ax.set_ylabel("Probability")

    st.pyplot(fig)

# ============================================
# FOOTER
# ============================================

st.write("---")

st.markdown(
    """
    <center>
    <h4>💡 AI-Based Healthcare Assistant</h4>
    <p>Made with ❤️ using Streamlit & PyTorch</p>
    </center>
    """,
    unsafe_allow_html=True
)