from pathlib import Path
import tempfile

import streamlit as st

from cat_meow_recognizer import NEGATIVE_LABELS, PET_MODEL_PATHS, infer_audio_file


st.set_page_config(page_title="宠物翻译", layout="centered")

st.markdown(
    """
    <style>
    .main > div {
        max-width: 760px;
        padding-top: 1.2rem;
    }

    .pet-title {
        text-align: center;
        font-size: 64px;
        font-weight: 900;
        letter-spacing: 6px;
        margin-top: 8px;
        margin-bottom: 6px;
        color: #1f2937;
    }

    .pet-subtitle {
        text-align: center;
        color: #6b7280;
        font-size: 16px;
        margin-bottom: 18px;
    }

    .selector-wrap {
        display: flex;
        justify-content: center;
        margin-bottom: 14px;
    }

    .record-title {
        text-align: center;
        font-size: 18px;
        font-weight: 700;
        margin-bottom: 14px;
    }

    /* 录音控件圆形化 */
    div[data-testid="stAudioInput"] {
        display: flex;
        justify-content: center;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 18px 0 22px 0;
    }

    div[data-testid="stAudioInput"] > div,
    div[data-testid="stAudioInput"] > div > div {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
    }

    div[data-testid="stAudioInput"] button {
        width: 132px !important;
        height: 132px !important;
        min-width: 132px !important;
        border-radius: 9999px !important;
        border: none !important;
        background: radial-gradient(circle at 30% 30%, #60a5fa, #2563eb) !important;
        box-shadow: 0 14px 30px rgba(37, 99, 235, 0.35);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    div[data-testid="stAudioInput"] button:hover {
        transform: translateY(-2px) scale(1.02);
        box-shadow: 0 18px 34px rgba(37, 99, 235, 0.42);
    }

    div[data-testid="stAudioInput"] button:active {
        transform: scale(0.98);
    }

    /* 隐藏录音控件里无用的下载按钮 */
    div[data-testid="stAudioInput"] button[title*="Download"],
    div[data-testid="stAudioInput"] button[aria-label*="Download"],
    div[data-testid="stAudioInput"] button[title*="下载"],
    div[data-testid="stAudioInput"] button[aria-label*="下载"] {
        display: none !important;
    }

    .upload-wrap {
        margin-top: 26px;
        display: flex;
        justify-content: center;
    }

    .upload-card {
        width: 100%;
        max-width: 430px;
        border: 1px dashed #c7d2fe;
        border-radius: 16px;
        padding: 16px;
        background: #f8fafc;
    }

    .upload-title {
        text-align: center;
        font-weight: 600;
        margin-bottom: 6px;
    }

    .upload-tip {
        text-align: center;
        color: #6b7280;
        font-size: 13px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


PET_LABELS = {"cat": "猫咪"}

st.markdown('<div class="pet-title">宠物翻译</div>', unsafe_allow_html=True)
st.markdown('<div class="pet-subtitle">上传或录音后即可识别猫咪叫声</div>', unsafe_allow_html=True)

pet_type = "cat"
candidate_model_paths = [
    Path("models/cat_meow_panns.pt"),
    PET_MODEL_PATHS[pet_type],
]
model_path = next((p for p in candidate_model_paths if p.exists()), candidate_model_paths[0])

if not model_path.exists():
    st.warning(f"未找到{PET_LABELS[pet_type]}模型，请先训练。")
    st.code(
        "python cat_meow_recognizer.py train --data-dir data_train --test-data-dir data_test --panns-weights models\\panns\\Cnn14_DecisionLevelAtt_mAP0.425.pth --augment"
    )
else:
    st.caption(f"当前使用模型：{model_path.as_posix()}")


def run_inference_from_bytes(
    audio_bytes: bytes,
    suffix: str = ".wav",
    reject_threshold: float = 0.65,
    margin_threshold: float = 0.15,
):
    if not model_path.exists():
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(audio_bytes)
        temp_path = Path(f.name)

    try:
        result = infer_audio_file(
            model_path,
            temp_path,
            reject_threshold=reject_threshold,
            margin_threshold=margin_threshold,
            negative_labels=NEGATIVE_LABELS,
        )
    except Exception as e:
        st.error(f"识别失败：{e}")
        return
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass

    if not result.get("cat_detected", True):
        st.warning("未检测到猫叫，请让猫咪靠近一点麦克风再试。")
    elif result.get("rejected", False):
        st.warning(
            "已检测到猫叫，但当前录音噪声较大或叫声不清晰，类别暂时无法稳定判断。"
            f" max_prob={result.get('max_prob', 0.0):.2%}, margin={result.get('margin', 0.0):.2%}"
        )
    else:
        st.success(f"{PET_LABELS[pet_type]}识别结果：{result['pred']}")

    st.caption(
        f"分段投票：总片段 {result.get('segments_total', 0)}，"
        f"参与投票 {result.get('segments_kept', 0)}，"
        f"疑似猫叫片段占比 {result.get('cat_like_ratio', 0.0):.2%}"
    )

    st.markdown("**可能含义 Top-3**")
    for idx, item in enumerate(result["top3"], start=1):
        st.write(f"{idx}. {item['label']}（{item['prob']:.2%}）")


st.markdown("### 识别阈值设置")
reject_threshold = st.slider(
    "最小置信度阈值（max_prob）",
    min_value=0.30,
    max_value=0.95,
    value=0.65,
    step=0.01,
    help="越高越严格，误判更少，但更容易拒识。",
)
margin_threshold = st.slider(
    "最小间隔阈值（top1 - top2）",
    min_value=0.00,
    max_value=0.50,
    value=0.15,
    step=0.01,
    help="越高越严格，类别相近时更容易拒识。",
)

st.markdown('<div class="record-title">长按中间圆形按钮录音</div>', unsafe_allow_html=True)
recorded_audio = st.audio_input("语音按钮")

if recorded_audio is not None:
    st.audio(recorded_audio)
    if st.button("识别这段录音", use_container_width=True):
        run_inference_from_bytes(
            recorded_audio.getvalue(),
            suffix=".wav",
            reject_threshold=reject_threshold,
            margin_threshold=margin_threshold,
        )


st.markdown('<div class="upload-wrap"><div class="upload-card">', unsafe_allow_html=True)
st.markdown('<div class="upload-title">上传音频</div>', unsafe_allow_html=True)
st.markdown('<div class="upload-tip">支持 .wav 文件</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("", type=["wav"], label_visibility="collapsed")
if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/wav")
    if st.button("识别上传音频", use_container_width=True):
        run_inference_from_bytes(
            uploaded_file.getvalue(),
            suffix=".wav",
            reject_threshold=reject_threshold,
            margin_threshold=margin_threshold,
        )

st.markdown('</div></div>', unsafe_allow_html=True)
