# ===========================================================================
# PCB 缺陷智能检测系统
#
# 自定义模块注入：把 my_modules/custom_block.py 里的所有类挂到 ultralytics，
# 让模型能识别 CASABFuse / ChannelMask 等自定义结构。
# 必须放在所有 import 之前执行。
# ===========================================================================
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from my_modules import custom_block
    import ultralytics.nn.modules.block as ul_block

    for _name in dir(custom_block):
        _obj = getattr(custom_block, _name)
        if isinstance(_obj, type):
            setattr(ul_block, _name, _obj)
    print("✅ 成功注入所有自定义模块！")
except Exception as _e:  # noqa: BLE001
    print(f"❌ 注入自定义模块失败: {_e}")


import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from database import init_db, save_record, get_all_records
from utils import draw_boxes, parse_results, crop_pcb_components
import theme

# ---------------------------------------------------------------------------
# 页面配置
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PCB 缺陷智能检测系统",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.inject_css()

WEIGHTS_DIR = "weights"
RESULT_DIR = "result"
INFER_SIZE = 1024

init_db()
os.makedirs(RESULT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def get_next_file_index():
    """扫描 result 文件夹，返回下一个可用的序号"""
    if not os.path.exists(RESULT_DIR):
        os.makedirs(RESULT_DIR)
        return 1
    indices = []
    for f in os.listdir(RESULT_DIR):
        if f.endswith(".xlsx") or f.endswith((".jpg", ".jpeg", ".png", ".bmp")):
            try:
                indices.append(int(f.split("_")[0]))
            except ValueError:
                continue
    return max(indices) + 1 if indices else 1


def save_to_excel(results_data, filename_prefix=""):
    """将检测结果保存为 Excel，返回文件路径（失败返回 None）"""
    if not results_data:
        return None
    current_idx = get_next_file_index()
    time_str = datetime.now().strftime("%m%d_%H%M")
    excel_path = os.path.join(RESULT_DIR, f"{current_idx}_{time_str}.xlsx")
    try:
        pd.DataFrame(results_data).to_excel(excel_path, index=False)
        return excel_path
    except Exception as e:  # noqa: BLE001
        st.error(f"保存 Excel 失败: {e}")
        return None


def get_model_list(folder_path):
    """扫描 weights 目录，按修改时间倒序返回 .pt 文件"""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        return []
    files = [f for f in os.listdir(folder_path) if f.endswith(".pt")]
    files.sort(key=lambda f: os.path.getmtime(os.path.join(folder_path, f)), reverse=True)
    return files


@st.cache_resource
def load_model(model_path):
    """加载 YOLO 模型。

    不同批次权重用了同名的注意力类但实现不同：
      best.pt / 1109.pt -> ChannelAttentionE2
      1023.pt / 1019.pt -> ChannelMask
    反序列化阶段不报错，只有前向时才暴露属性缺失，
    所以必须"加载 + 试跑一次前向"才能确认。
    """
    import torch
    import ultralytics.nn.modules.block as _B

    candidates = []
    if hasattr(_B, "ChannelAttentionE2") and hasattr(_B, "SpatialAttentionE2"):
        candidates.append(("E2", (_B.ChannelAttentionE2, _B.SpatialAttentionE2)))
    if hasattr(_B, "ChannelMask") and hasattr(_B, "SpatialMask"):
        candidates.append(("mask", (_B.ChannelMask, _B.SpatialMask)))
    if hasattr(_B, "_CASABChannelAttention"):
        candidates.append(
            ("paper1", (_B._CASABChannelAttention, _B._CASABSpatialAttention))
        )

    # 先按原样加载，能过就不做全局替换
    try:
        m = YOLO(model_path)
        m.model.eval()
        with torch.no_grad():
            m.model(torch.zeros(1, 3, 256, 256))
        return m
    except Exception:  # noqa: BLE001
        pass

    last_err = None
    for _name, (ca, sa) in candidates:
        _B.ChannelAttention = ca
        _B.SpatialAttention = sa
        try:
            m = YOLO(model_path)
            m.model.eval()
            with torch.no_grad():
                m.model(torch.zeros(1, 3, 256, 256))
            return m
        except Exception as e:  # noqa: BLE001
            last_err = e

    raise RuntimeError(f"无法加载模型 {os.path.basename(model_path)}：{last_err}")


def infer_one(model, bgr_img, conf, iou):
    """单张推理，返回 (标注图BGR, DataFrame, 耗时, 目标数, 裁剪列表)"""
    t0 = time.time()
    results = model(bgr_img, imgsz=INFER_SIZE, conf=conf, iou=iou, verbose=False)
    dt = time.time() - t0

    df = parse_results(results, model.names, dt)

    if len(results) > 0 and len(results[0].boxes) > 0:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        annotated = draw_boxes(bgr_img.copy(), boxes, classes, confs, model.names)
        crops = crop_pcb_components(bgr_img, results, model.names)
        n = len(boxes)
    else:
        annotated = bgr_img.copy()
        crops = []
        n = 0

    return annotated, df, dt, n, crops


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_result_block(annotated_rgb, df, dt, n_det, crops, filename, extra_note=""):
    """统一的结果展示：指标卡 -> 大图 -> 焊锡细节 -> 数据表"""
    avg_conf = 0.0
    if n_det and "置信度" in df.columns:
        avg_conf = pd.to_numeric(df["置信度"], errors="coerce").mean() or 0.0

    theme.metric_row([
        ("检出目标", str(n_det), "个",
         "未发现缺陷" if n_det == 0 else "含缺陷区域",
         "ok" if n_det == 0 else "warn"),
        ("推理耗时", f"{dt*1000:.0f}", "ms", "单张图片", ""),
        ("平均置信度", f"{avg_conf*100:.1f}", "%", "", ""),
        ("图片尺寸", f"{annotated_rgb.shape[1]}×{annotated_rgb.shape[0]}", "px", filename, ""),
    ])

    # 1) 检测结果大图
    with st.container(border=True):
        theme.card_title("检测结果")
        st.image(annotated_rgb, width="stretch")

    # 2) 焊锡细节
    if crops:
        with st.container(border=True):
            theme.card_title(f"焊锡细节 · 共 {len(crops)} 处")
            cols = st.columns(4)
            for idx, item in enumerate(crops[:24]):
                c_img, c_label, c_conf = item
                with cols[idx % 4]:
                    st.image(to_rgb(c_img), width="stretch")
                    st.markdown(
                        f'<div class="thumb-label">{c_label} · {c_conf*100:.1f}%</div>',
                        unsafe_allow_html=True,
                    )
            if len(crops) > 24:
                st.markdown(
                    f'<div class="toolbar-note">仅展示前 24 处，共 {len(crops)} 处</div>',
                    unsafe_allow_html=True,
                )

    # 3) 检测数据
    if extra_note:
        with st.container(border=True):
            theme.card_title("处理信息")
            st.markdown(extra_note, unsafe_allow_html=True)

    with st.container(border=True):
        theme.card_title("检测数据")
        if n_det == 0:
            st.info("未检测到目标", icon="ℹ️")
        else:
            st.dataframe(df, width="stretch", height=300, hide_index=True)
            st.download_button(
                "导出 CSV",
                df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"detect_{datetime.now():%Y%m%d_%H%M%S}.csv",
                mime="text/csv",
                key=f"dl_{filename}_{time.time()}",
            )


# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------
with st.sidebar:
    theme.brand()

    st.markdown(
        '<div class="metric-label" style="margin-bottom:.3rem;">检测模型</div>',
        unsafe_allow_html=True,
    )
    model_files = get_model_list(WEIGHTS_DIR)
    if not model_files:
        st.warning(f"在 `{WEIGHTS_DIR}` 中未找到 .pt 模型文件")
        st.stop()

    selected_model_name = st.selectbox("检测模型", model_files, label_visibility="collapsed")
    model_path = os.path.join(WEIGHTS_DIR, selected_model_name)

    try:
        model = load_model(model_path)
        class_names = model.names
        st.success("模型加载成功", icon="✅")
    except Exception as e:  # noqa: BLE001
        st.error(f"加载失败：{e}", icon="❌")
        st.stop()

    st.markdown("---")
    st.markdown(
        '<div class="metric-label" style="margin-bottom:.3rem;">检测参数</div>',
        unsafe_allow_html=True,
    )
    confidence_threshold = st.slider("置信度阈值", 0.0, 1.0, 0.25, 0.05)
    iou_threshold = st.slider("IoU 阈值", 0.0, 1.0, 0.45, 0.05)

    st.markdown("---")
    with st.expander("模型信息", expanded=False):
        n_cls = len(class_names)
        size_mb = os.path.getsize(model_path) / 1024 / 1024
        st.markdown(
            f"""
<div style="font-size:.78rem;line-height:1.9;color:{theme.TOKENS['text_dim']};">
文件：<span style="color:{theme.TOKENS['text']}">{selected_model_name}</span><br>
体积：<span style="color:{theme.TOKENS['text']}">{size_mb:.1f} MB</span><br>
类别：<span style="color:{theme.TOKENS['text']}">{n_cls} 类</span><br>
推理尺寸：<span style="color:{theme.TOKENS['text']}">{INFER_SIZE}×{INFER_SIZE}</span>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="font-size:.78rem;color:{theme.TOKENS["text_dim"]};'
            'margin-top:.5rem;">类别列表</div>',
            unsafe_allow_html=True,
        )
        chips = "".join(
            f'<span class="pill">{v}</span> ' for v in list(class_names.values())[:20]
        )
        st.markdown(f'<div style="line-height:2;">{chips}</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
<div style="padding-top:1.2rem;font-size:.68rem;color:{theme.TOKENS['text_dim']};line-height:1.7;">
  <span class="brand-dot" style="display:inline-block;vertical-align:middle;
        margin-right:.35rem;width:6px;height:6px;"></span>系统就绪 · 本地推理
</div>
""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 顶部标题区
# ---------------------------------------------------------------------------
theme.hero(
    "PCB 缺陷智能检测系统",
    "基于 YOLO 的工业级缺陷检测 · 图片、视频与摄像头三种方式，结果自动归档",
    pills=[
        f"在线 · {len(class_names)} 类目标",
        f"模型 {selected_model_name}",
        datetime.now().strftime("%Y-%m-%d %H:%M"),
    ],
)

tab1, tab2, tab3 = st.tabs(["📷  图片检测", "🎥  视频/摄像头", "📊  历史记录"])

# ===========================================================================
# 页签 1：图片检测（支持多选批量）
# ===========================================================================
with tab1:
    up_col, act_col = st.columns([3.1, 1], gap="medium")

    with up_col:
        uploaded_files = st.file_uploader(
            "上传 PCB 图片",
            type=["jpg", "jpeg", "png", "bmp"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

    with act_col:
        st.markdown('<div style="height:.35rem;"></div>', unsafe_allow_html=True)
        run_detect = st.button(
            "开始检测", type="primary", width="stretch",
            disabled=not uploaded_files,
        )
        st.markdown(
            '<div class="toolbar-note">可按住 Ctrl 多选，或直接拖入整个文件夹</div>',
            unsafe_allow_html=True,
        )

    if not uploaded_files:
        st.markdown(
            f"""
<div class="card" style="text-align:center;padding:2.6rem 1rem;">
  <div style="font-size:2.2rem;margin-bottom:.5rem;opacity:.5;">🖼️</div>
  <div style="color:{theme.TOKENS['text']};font-size:.95rem;font-weight:600;">
    还没有上传图片
  </div>
  <div style="color:{theme.TOKENS['text_dim']};font-size:.82rem;margin-top:.35rem;">
    把 PCB 图片拖到上方区域，或点击选择文件，然后点「开始检测」
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        if not isinstance(uploaded_files, list):
            uploaded_files = [uploaded_files]

        if run_detect:
            total = len(uploaded_files)
            progress = st.progress(0)
            status = st.empty()
            all_rows = []
            times = []

            for i, uf in enumerate(uploaded_files):
                status.text(f"正在检测 ({i + 1}/{total})：{uf.name}")
                image = Image.open(uf)
                rgb = np.array(image)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                annotated, df, dt, n_det, crops = infer_one(
                    model, bgr, confidence_threshold, iou_threshold
                )
                times.append(dt)

                # 保存标注图到 result/
                ts = datetime.now().strftime("%m%d%H%M%S")
                idx = get_next_file_index()
                save_name = f"{idx}_{ts}_{uf.name}"
                cv2.imwrite(os.path.join(RESULT_DIR, save_name), annotated)

                # 自动生成 Excel
                records = df.to_dict("records")
                if records:
                    for r in records:
                        r["源文件名"] = uf.name
                    save_to_excel(records, uf.name)

                # 写数据库
                try:
                    save_record(
                        filename=uf.name,
                        defect_count=n_det,
                        duration=dt,
                        fps=round(1 / dt, 2) if dt > 0 else 0,
                        details=str(records),
                    )
                except Exception:  # noqa: BLE001
                    pass

                all_rows.append({
                    "filename": uf.name,
                    "annotated_rgb": to_rgb(annotated),
                    "df": df,
                    "dt": dt,
                    "n": n_det,
                    "crops": crops,
                })
                progress.progress((i + 1) / total)

            status.text("✅ 所有图片检测完成")
            progress.empty()

            st.session_state["batch"] = all_rows
            st.session_state["batch_time"] = times

        results = st.session_state.get("batch")
        if results:
            times = st.session_state.get("batch_time", [])
            total_n = sum(r["n"] for r in results)
            avg_ms = (np.mean(times) * 1000) if times else 0

            theme.metric_row([
                ("处理图片", str(len(results)), "张", "本批次", ""),
                ("检出目标", str(total_n), "个", "",
                 "warn" if total_n else "ok"),
                ("平均耗时", f"{avg_ms:.0f}", "ms", "每张", ""),
                ("已归档", str(len(results)), "组", "result 目录", ""),
            ])

            st.markdown("---")

            if len(results) == 1:
                r = results[0]
                show_result_block(
                    r["annotated_rgb"], r["df"], r["dt"], r["n"],
                    r["crops"], r["filename"],
                )
            else:
                # 批量：先总览，再逐张展开
                with st.container(border=True):
                    theme.card_title("批次总览")
                    summary = pd.DataFrame([
                        {
                            "文件名": r["filename"],
                            "检出数": r["n"],
                            "耗时(ms)": f"{r['dt']*1000:.0f}",
                            "尺寸": f"{r['annotated_rgb'].shape[1]}×{r['annotated_rgb'].shape[0]}",
                        }
                        for r in results
                    ])
                    st.dataframe(summary, width="stretch", hide_index=True)

                for i, r in enumerate(results):
                    with st.expander(
                        f"图片 {i + 1}：{r['filename']}（检出 {r['n']} 个）",
                        expanded=(i == 0),
                    ):
                        show_result_block(
                            r["annotated_rgb"], r["df"], r["dt"], r["n"],
                            r["crops"], r["filename"],
                        )

# ===========================================================================
# 页签 2：视频 / 摄像头
# ===========================================================================
with tab2:
    mode = st.radio(
        "检测模式",
        ["📸 摄像头拍照检测", "🎥 视频文件分析"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown(
        '<div class="toolbar-note">远程部署时摄像头可能不可用，建议用视频上传方式</div>',
        unsafe_allow_html=True,
    )

    if mode == "📸 摄像头拍照检测":
        shot = st.camera_input("点击按钮拍照")
        if shot:
            image = Image.open(shot)
            bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            with st.spinner("正在分析…"):
                annotated, df, dt, n_det, crops = infer_one(
                    model, bgr, confidence_threshold, iou_threshold
                )
            show_result_block(
                to_rgb(annotated), df, dt, n_det, crops, "camera_capture",
                extra_note=f"拍照检测 · {datetime.now():%Y-%m-%d %H:%M:%S}",
            )
    else:
        video = st.file_uploader("上传视频", type=["mp4", "avi", "mov"])
        run_video = st.button(
            "开始视频分析", type="primary", disabled=video is None
        )

        if video and run_video:
            tmp_path = "temp_video.mp4"
            with open(tmp_path, "wb") as f:
                f.write(video.read())

            cap = cv2.VideoCapture(tmp_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

            frame_slot = st.empty()
            progress = st.progress(0)
            status = st.empty()

            frame_count = 0
            total_time = 0.0
            last_rgb = None
            total_boxes = 0

            with st.container(border=True):
                theme.card_title("实时分析画面")
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_count += 1

                    _t0 = time.time()
                    results = model(
                        frame, imgsz=INFER_SIZE,
                        conf=confidence_threshold, iou=iou_threshold, verbose=False,
                    )
                    total_time += time.time() - _t0
                    if len(results[0].boxes) > 0:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        confs = results[0].boxes.conf.cpu().numpy()
                        classes = results[0].boxes.cls.cpu().numpy()
                        annotated = draw_boxes(
                            frame, boxes, classes, confs, model.names
                        )
                        total_boxes += len(boxes)
                    else:
                        annotated = frame

                    last_rgb = to_rgb(annotated)
                    frame_slot.image(last_rgb, width="stretch")

                    if total_frames > 0:
                        progress.progress(min(frame_count / total_frames, 1.0))
                    status.text(f"已处理 {frame_count} 帧")

            cap.release()
            progress.empty()
            try:
                os.remove(tmp_path)
            except OSError:
                pass

            if frame_count > 0:
                status.text("⏹️ 视频分析结束")
                theme.metric_row([
                    ("总帧数", str(frame_count), "帧", "", ""),
                    ("累计检出", str(total_boxes), "个", "全部帧合计",
                     "warn" if total_boxes else "ok"),
                    ("平均速度", f"{frame_count / max(total_time, 0.001):.1f}",
                     "FPS", "近似值", ""),
                ])
                if last_rgb is not None:
                    with st.container(border=True):
                        theme.card_title("最后一帧结果")
                        st.image(last_rgb, width="stretch")
            else:
                status.text("视频中未读到有效帧")

# ===========================================================================
# 页签 3：历史记录
# ===========================================================================
with tab3:
    try:
        df_history = get_all_records()
    except Exception as e:  # noqa: BLE001
        df_history = pd.DataFrame()
        st.warning(f"读取历史记录失败：{e}")

    if df_history is None or df_history.empty:
        st.markdown(
            f"""
<div class="card" style="text-align:center;padding:2.6rem 1rem;">
  <div style="font-size:2.2rem;margin-bottom:.5rem;opacity:.5;">📭</div>
  <div style="color:{theme.TOKENS['text']};font-size:.95rem;font-weight:600;">
    暂无检测记录
  </div>
  <div style="color:{theme.TOKENS['text_dim']};font-size:.82rem;margin-top:.35rem;">
    完成一次检测后，记录会自动保存到这里
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        total = len(df_history)
        total_defect = int(
            pd.to_numeric(df_history.get("defect_count"), errors="coerce").fillna(0).sum()
        )
        avg_dur = pd.to_numeric(df_history.get("duration"), errors="coerce").mean()

        theme.metric_row([
            ("累计检测", str(total), "次", "全部历史记录", ""),
            ("检出缺陷", str(total_defect), "个", "",
             "warn" if total_defect else "ok"),
            ("平均耗时", f"{0 if pd.isna(avg_dur) else avg_dur:.2f}", "s", "", ""),
        ])

        display_df = df_history.drop(
            columns=[c for c in ["id", "details"] if c in df_history.columns]
        ).rename(columns={
            "detect_time": "检测时间",
            "filename": "文件名",
            "defect_count": "检出数",
            "duration": "耗时(s)",
            "fps": "FPS",
        })

        with st.container(border=True):
            theme.card_title("历史记录明细")
            st.dataframe(display_df, width="stretch", height=360, hide_index=True)

        col_a, col_b = st.columns([1, 3])
        with col_a:
            csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "导出 CSV",
                csv_bytes,
                file_name=f"history_{datetime.now():%Y%m%d_%H%M%S}.csv",
                mime="text/csv",
                width="stretch",
            )
        with col_b:
            # Excel 导出（原线上功能）
            try:
                import io
                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                    display_df.to_excel(writer, index=False, sheet_name="检测记录")
                st.download_button(
                    "导出 Excel 报告",
                    buf.getvalue(),
                    file_name=f"report_{datetime.now():%Y%m%d_%H%M%S}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            except Exception as e:  # noqa: BLE001
                st.info(f"Excel 导出不可用：{e}")
