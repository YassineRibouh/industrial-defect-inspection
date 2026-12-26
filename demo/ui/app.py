"""Local-only Gradio client. Send original bytes to the P2 API."""

import base64
import os
from io import BytesIO
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["GRADIO_SHARE"] = "False"

import gradio as gr
import httpx
from PIL import Image, ImageOps

API = os.getenv("VISA_API", "http://127.0.0.1:8000")
EXAMPLES = Path(os.getenv("VISA_EXAMPLES", "artifacts/demo-examples"))
PRODUCTS = "candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum".split()
CASES = {
    "defect": "Defective part",
    "good": "Good part",
    "alarm": "Good part · false alarm",
    "upload": "My photo",
}
EMPTY = (
    "<div class='note'>Choose a sample or upload a photo, then select Inspect.</div>"
)


def views(raw, encoded):
    with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as source:
        w, h = source.size
        size = (w * 256 // min(w, h), h * 256 // min(w, h))
        x, y = (round((s - 224) / 2) for s in size)
        frame = source.convert("RGB")
        crop = frame.resize(size, Image.Resampling.BILINEAR).crop(
            (x, y, x + 224, y + 224)
        )
        frame.thumbnail((640, 640))
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as heat:
        if heat.size != crop.size or heat.mode != "L":
            raise ValueError("Invalid map")
        color = ImageOps.colorize(heat, "#152441", "#fff38a", mid="#ef4522")
        overlay = Image.composite(color, crop, heat.point(lambda v: v * 0.81))
    return frame, crop, overlay


def figure(im, title):
    out = BytesIO()
    im.save(out, format="PNG")
    data = base64.b64encode(out.getvalue()).decode()
    return f'<figure><img alt="{title}" src="data:image/png;base64,{data}"><figcaption>{title}</figcaption></figure>'


def inspect(product, case, upload):
    if product not in PRODUCTS or case not in CASES:
        return EMPTY
    raw = upload
    if case != "upload":
        try:
            raw = (EXAMPLES / f"{product}-{case}.jpg").read_bytes()
        except OSError:
            return "Example unavailable. Prepare the validation examples again."
    if not raw or len(raw) > 16 * 1024**2:
        return "Choose a JPEG or PNG up to 16 MiB."
    try:
        with httpx.Client(base_url=API, timeout=60, trust_env=False) as client:
            response = client.post(
                "/predict",
                data={"category": product},
                files={"image": ("part", raw, "application/octet-stream")},
            )
            if response.status_code in (413, 422):
                return "Invalid photo. Use a single JPEG or PNG up to 16 MiB and 24 megapixels."
            response.raise_for_status()
            d = response.json()
        score, cutoff = float(d["score"]), float(d["threshold"])
        review = score >= cutoff
        if (
            d["category"] != product
            or d["revision"] != "patchcore-local-v1"
            or d["decision"] != ("review" if review else "no_flag")
        ):
            raise ValueError("Unexpected response")
        pictures = "".join(
            figure(im, title)
            for im, title in zip(
                views(raw, d["heatmap_png_base64"]),
                ("Original", "Model crop · 224 × 224", "Anomaly overlay"),
                strict=True,
            )
        )
        label = "Review" if review else "No flag"
        source = (
            "Upload · label unknown"
            if case == "upload"
            else "Validation · " + CASES[case]
        )
        return f"""
        <section class="panel">
          <div class="eyebrow">{product.upper()} &nbsp; / &nbsp; {source}</div>
          <div class="numbers">
            <strong class="{"warn" if review else "calm"}">{label}</strong>
            <span>Score<b>{score:.5f}</b></span><span>Cutoff<b>{cutoff:.5f}</b></span>
            <span>Inference<b>{float(d["inference_ms"]):.1f} ms</b></span>
          </div>
          <div class="photos">{pictures}</div>
          <p><i></i> Red to yellow marks increasing anomaly intensity within this crop. Each map is scaled separately.</p>
          <p>Review starts at the unrounded cutoff. Scores are product-specific distances, not probabilities.</p>
        </section>"""
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
        return "Inspection unavailable. Check the local API and retry."


def build():
    with gr.Blocks(
        title="VisA | Inspection bench",
        analytics_enabled=False,
        delete_cache=(600, 1800),
    ) as demo:
        gr.HTML("""<header class="mast"><div class="eyebrow">VisA &nbsp; / &nbsp; PATCHCORE &nbsp; · &nbsp; CPU</div>
        <h1>Inspection bench</h1><p>Compare a defect with a false alarm using the same product cutoff.</p></header>""")
        with gr.Row():
            with gr.Column(scale=1, min_width=265):
                product = gr.Dropdown(
                    PRODUCTS, value="pcb3", label="Product", filterable=False
                )
                case = gr.Radio(
                    [(v, k) for k, v in CASES.items()],
                    value="defect",
                    label="Image source",
                )
                photo = gr.File(
                    type="binary",
                    file_types=[".jpg", ".jpeg", ".png"],
                    visible=False,
                    label="JPEG or PNG · 16 MiB",
                )
                go = gr.Button("Inspect", variant="primary")
                gr.Markdown(
                    "Match the product manually. Switching models can take about 3 seconds."
                )
            with gr.Column(scale=3, min_width=300):
                result = gr.HTML(EMPTY)
        gr.HTML("""<section class="note"><div class="eyebrow">VALIDATION ONLY &nbsp; / &nbsp; 12 PRODUCTS</div>
        <p><b>600 / 600 defects flagged</b> by setting each cutoff to its lowest validation defect score.
        <b>222 / 480 good parts</b> also went to review. Cutoffs estimated from other folds missed 17 defects.</p>
        <p>Selected examples show extremes. Defects outside the crop can be missed. No flag does not certify a part. The frozen model missed 13 of 600 independent holdout defects and flagged 224 of 482 good parts.</p></section>""")
        case.change(
            lambda c: (gr.File(visible=c == "upload", value=None), EMPTY),
            case,
            [photo, result],
            queue=False,
        )
        for field in [product, photo]:
            field.change(lambda: EMPTY, outputs=result, queue=False)
        for event in [demo.load, go.click]:
            event(
                inspect,
                [product, case, photo],
                result,
                show_progress="full",
                concurrency_id="inspection",
                concurrency_limit=1,
            )
    return demo


if __name__ == "__main__":
    build().queue(max_size=4).launch(
        server_name="0.0.0.0" if os.getenv("VISA_CONTAINER") == "1" else "127.0.0.1",
        server_port=int(os.getenv("VISA_UI_PORT", "7860")),
        share=False,
        footer_links=[],
        enable_monitoring=False,
        max_file_size=16 * 1024**2,
        ssr_mode=False,
        run_history=False,
        theme=gr.themes.Base(
            primary_hue="teal", font=["system-ui"], font_mono=["monospace"]
        ),
        css=Path(__file__).with_name("style.css").read_text(encoding="utf-8"),
    )
