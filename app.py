import numpy as np
import streamlit as st
import supervision as sv
import torch
from fastai.vision.all import PILImage, load_learner
from huggingface_hub import hf_hub_download
from PIL import Image
from PytorchWildlife.models import detection as pw_detection

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DET_CONF_THRES = 0.2
BEE_CLASSIFIER_REPO = "windshield-viper/buzzcam-bee-classifier"
BEE_CLASSIFIER_FILE = "bee_classifier_all_states.pkl"

st.set_page_config(page_title="BuzzCam", layout="wide")


@st.cache_resource
def load_wildlife_model():
    return pw_detection.MegaDetectorV6(device=DEVICE, pretrained=True, version="MDV6-yolov9-c")


@st.cache_resource
def load_bee_classifier():
    model_path = hf_hub_download(repo_id=BEE_CLASSIFIER_REPO, filename=BEE_CLASSIFIER_FILE)
    return load_learner(model_path)


def run_wildlife_detection(image: Image.Image):
    model = load_wildlife_model()
    img_array = np.array(image.convert("RGB"))
    results = model.single_image_detection(img_array, det_conf_thres=DET_CONF_THRES)

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    annotated = box_annotator.annotate(scene=img_array.copy(), detections=results["detections"])
    annotated = label_annotator.annotate(
        scene=annotated, detections=results["detections"], labels=results["labels"]
    )
    return Image.fromarray(annotated), results["labels"]


def run_bee_classifier(image: Image.Image):
    learn = load_bee_classifier()
    pred_class, pred_idx, probs = learn.predict(PILImage.create(image.convert("RGB")))
    top5_idx = probs.argsort(descending=True)[:5]
    top5 = [(learn.dls.vocab[i], float(probs[i])) for i in top5_idx]
    return pred_class, top5


st.title("BuzzCam")
st.caption("Upload an image to run it through the PyTorch Wildlife detector and the bee species classifier.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Run models", type="primary"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("PyTorch Wildlife detections")
            with st.spinner("Running MegaDetector..."):
                annotated_image, labels = run_wildlife_detection(image)
            st.image(annotated_image, use_container_width=True)
            if labels:
                for label in labels:
                    st.write(f"- {label}")
            else:
                st.write("No detections above threshold.")

        with col2:
            st.subheader("Bee species classifier")
            with st.spinner("Running bee classifier..."):
                pred_class, top5 = run_bee_classifier(image)
            st.write(f"**Prediction: {pred_class}**")
            for species, prob in top5:
                st.write(f"- {species}: {prob:.1%}")
else:
    st.info("Upload an image to get started.")
