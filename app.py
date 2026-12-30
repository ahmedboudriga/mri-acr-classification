"""Application de démonstration — Classification IRM mammaire ACR2–ACR5.

Charge les 4 CNN scratch (un par pli de validation croisée) et prédit
la classe ACR d'une image uploadée en faisant la moyenne des probabilités.
Affiche également la carte Grad-CAM du modèle pli 0.

Usage :
    python app.py
    # puis ouvrir http://127.0.0.1:7860

Note : application académique, non destinée au diagnostic médical.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path += [str(REPO / "src/data"), str(REPO / "src/models"),
             str(REPO / "src/evaluation")]

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from cnn import SmallCNN
from gradcam import GradCAM, overlay
from preprocessing import CLASSES, build_transform

RUNS = REPO / "runs/cv"
N_FOLDS = 4

ACR_DESCRIPTIONS = {
    "ACR2": "Seins entièrement graisseux — Risque très faible",
    "ACR3": "Seins à densité hétérogène — Risque faible",
    "ACR4": "Seins à densité hétérogène prédominante — Risque intermédiaire",
    "ACR5": "Seins extrêmement denses — Risque élevé",
}

# ---------------------------------------------------------------------------
# Chargement des modèles (fait une seule fois au démarrage)
# ---------------------------------------------------------------------------

def load_models():
    models = []
    for fold in range(N_FOLDS):
        ck = torch.load(RUNS / f"scratch_fold{fold}/best.pt",
                        map_location="cpu", weights_only=False)
        m = SmallCNN()
        m.load_state_dict(ck["model"])
        m.eval()
        prep = ck["config"]["preprocessing"]
        stats = (prep["mean"], prep["std"])
        models.append((m, stats))
    return models


MODELS = load_models()


# ---------------------------------------------------------------------------
# Prédiction + Grad-CAM
# ---------------------------------------------------------------------------

def predict(pil_img: Image.Image):
    if pil_img is None:
        return {}, None, "Aucune image fournie."

    # Ensemble : moyenne des probabilités des 4 CNN
    all_probs = []
    for model, stats in MODELS:
        tfm = build_transform("scratch", train=False, stats=stats)
        x = tfm(pil_img).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
        all_probs.append(logits.softmax(1).squeeze(0).numpy())
    probs = np.mean(all_probs, axis=0)                # (4,)

    pred_idx = int(probs.argmax())
    pred_cls = CLASSES[pred_idx]

    # Probabilités pour le composant Label de Gradio
    prob_dict = {cls: float(probs[i]) for i, cls in enumerate(CLASSES)}

    # Grad-CAM avec le modèle pli 0, sur la classe prédite
    model0, stats0 = MODELS[0]
    tfm0 = build_transform("scratch", train=False, stats=stats0)
    x0 = tfm0(pil_img).unsqueeze(0)
    target_layer = model0.features[3][0]
    gcam = GradCAM(model0, target_layer)
    cam = gcam(x0.clone().requires_grad_(True), class_idx=pred_idx)
    gcam.remove_hooks()

    img_np = x0.squeeze().numpy() * stats0[1] + stats0[0]
    img_np = np.clip(img_np, 0, 1)
    blended = overlay(img_np, cam)                     # (H, W, 3) float [0,1]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img_np, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Image prétraitée", fontsize=10)
    axes[0].axis("off")
    axes[1].imshow(blended)
    axes[1].set_title(f"Grad-CAM — classe prédite : {pred_cls}", fontsize=10)
    axes[1].axis("off")
    fig.tight_layout()
    # Convertir en image PIL pour Gradio
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    plt.close(fig)
    cam_img = Image.fromarray(buf, mode="RGBA").convert("RGB")

    description = ACR_DESCRIPTIONS.get(pred_cls, "")
    confidence = f"{probs[pred_idx]*100:.1f}%"
    info = (
        f"**Classe prédite : {pred_cls}** (confiance ensemble : {confidence})\n\n"
        f"{description}\n\n"
        f"⚠️ Résultat académique — non destiné au diagnostic médical."
    )

    return prob_dict, cam_img, info


# ---------------------------------------------------------------------------
# Interface Gradio
# ---------------------------------------------------------------------------

with gr.Blocks(title="Classification IRM mammaire ACR") as demo:
    gr.Markdown(
        "# Classification IRM mammaire — ACR2 à ACR5\n"
        "**Projet académique** · Non destiné au diagnostic médical.\n\n"
        "Uploadez une image IRM mammaire (JPG/PNG, niveaux de gris). "
        "Le modèle ensemble (4 CNN scratch) prédit la classe ACR et affiche "
        "la région d'intérêt via Grad-CAM."
    )

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="Image IRM")
            btn = gr.Button("Classifier", variant="primary")

        with gr.Column(scale=2):
            label_out = gr.Label(label="Probabilités par classe", num_top_classes=4)
            info_out = gr.Markdown(label="Résultat")

    cam_out = gr.Image(type="pil", label="Grad-CAM (pli 0, classe prédite)")

    btn.click(fn=predict, inputs=img_input,
              outputs=[label_out, cam_out, info_out])

    gr.Examples(
        examples=[],           # pas d'exemples publics (données privées)
        inputs=img_input,
    )

    gr.Markdown(
        "---\n"
        "Modèle : CNN scratch (4 blocs conv, 224×224, niveaux de gris) · "
        "Validation croisée 4 plis · "
        "Macro-F1 validation : 0.249 ± 0.029"
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
