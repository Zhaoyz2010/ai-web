import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import json
import requests

# ---------- 加载模型和类别标签（缓存，只加载一次） ----------
@st.cache_resource
def load_model():
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.eval()
    return model, weights.transforms()

@st.cache_data
def load_class_names():
    LABELS_URL = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    try:
        with open("imagenet_classes.json", "r") as f:
            classes = json.load(f)
    except:
        r = requests.get(LABELS_URL)
        classes = r.json()
        with open("imagenet_classes.json", "w") as f:
            json.dump(classes, f)
    return classes

# ---------- 页面标题 ----------
st.title("🖼️ 通用图片识别")
st.write("上传一张图片，模型会告诉你它是什么（基于ImageNet 1000类）")

# 加载模型和类别名
model, preprocess = load_model()
classes = load_class_names()

# ---------- 文件上传 ----------
uploaded_file = st.file_uploader("选择一张图片...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 显示原图
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="你上传的图片", use_container_width=True)

    # 预处理
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)

    # 推理
    with torch.no_grad():
        output = model(input_batch)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top5_prob, top5_indices = torch.topk(probabilities, 5)

    # 显示结果
    st.subheader("预测结果：")
    for i in range(5):
        class_name = classes[top5_indices[i]]
        prob = top5_prob[i].item() * 100
        st.write(f"{i+1}. **{class_name}**: {prob:.2f}%")