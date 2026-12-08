"""深色科技风主题：CSS 注入与可复用 UI 组件。

设计参考：
  - 深色仪表盘（导航栏 / 指标卡 / 图表卡片）
  - 检测工作台（顶部工具栏 + 大画布）
共用一套 token，改色只需要改 TOKENS。
"""

import streamlit as st

# ---------------------------------------------------------------------------
# 色彩 token（深色科技风）
# ---------------------------------------------------------------------------
TOKENS = {
    "bg":        "#0d1117",   # 页面底色
    "surface":   "#161b22",   # 卡片
    "surface_2": "#1c2128",   # 卡片内嵌
    "border":    "#2d333b",   # 描边
    "text":      "#e6edf3",   # 主文字
    "text_dim":  "#8b949e",   # 次要文字
    "accent":    "#2f81f7",   # 主色（蓝）
    "accent_2":  "#3fb950",   # 成功（绿）
    "warn":      "#d29922",   # 警告（黄）
    "danger":    "#f85149",   # 危险（红）
    "cyan":      "#39d353",   # 图表青绿
}


def inject_css():
    """注入全局样式。需在 set_page_config 之后调用一次。"""
    t = TOKENS
    st.markdown(
        f"""
<style>
/* ---------- 整体 ---------- */
.stApp {{
    background: {t['bg']};
}}
section[data-testid="stSidebar"] {{
    background: {t['surface']};
    border-right: 1px solid {t['border']};
}}
section[data-testid="stSidebar"] > div {{ padding-top: 1rem; }}

/* 隐藏 Streamlit 默认页眉页脚 */
#MainMenu, footer, header {{ visibility: hidden; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }}

/* ---------- 文字 ---------- */
html, body, [class*="css"] {{
    font-family: "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
}}
h1, h2, h3, h4 {{ color: {t['text']} !important; font-weight: 600; }}
p, span, label, li {{ color: {t['text']}; }}
.stMarkdown p {{ color: {t['text_dim']}; }}

/* ---------- 品牌区 ---------- */
.brand {{
    display: flex; align-items: center; gap: .6rem;
    padding: .2rem 0 1rem 0; border-bottom: 1px solid {t['border']};
    margin-bottom: 1rem;
}}
.brand-dot {{
    width: 9px; height: 9px; border-radius: 50%;
    background: {t['accent_2']}; box-shadow: 0 0 10px {t['accent_2']};
    flex: 0 0 auto;
}}
.brand-title {{ font-size: 1.02rem; font-weight: 700; color: {t['text']}; letter-spacing: .02em; }}
.brand-sub {{ font-size: .72rem; color: {t['text_dim']}; margin-top: 1px; }}

/* ---------- 顶部 HERO ---------- */
.hero {{
    background: linear-gradient(135deg, #161b22 0%, #1a2332 55%, #162b3d 100%);
    border: 1px solid {t['border']};
    border-radius: 14px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1.1rem;
    position: relative; overflow: hidden;
}}
.hero::after {{
    content: ""; position: absolute; right: -60px; top: -60px;
    width: 240px; height: 240px; border-radius: 50%;
    background: radial-gradient(circle, rgba(47,129,247,.20) 0%, transparent 70%);
}}
.hero h1 {{
    margin: 0 0 .35rem 0; font-size: 1.55rem !important;
    background: linear-gradient(90deg, #e6edf3, #79b8ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}}
.hero p {{ margin: 0; color: {t['text_dim']}; font-size: .86rem; }}
.hero-meta {{
    display: flex; gap: .55rem; margin-top: .85rem; flex-wrap: wrap;
}}
.pill {{
    font-size: .72rem; padding: .2rem .6rem; border-radius: 99px;
    background: rgba(47,129,247,.12); color: {t['accent']};
    border: 1px solid rgba(47,129,247,.35);
}}
.pill.ok {{ background: rgba(63,185,80,.12); color: {t['accent_2']}; border-color: rgba(63,185,80,.35); }}

/* ---------- 指标卡 ---------- */
.metric-row {{ display: flex; gap: .8rem; margin-bottom: .9rem; flex-wrap: wrap; }}
.metric-card {{
    flex: 1 1 0; min-width: 150px;
    background: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: 12px;
    padding: .85rem 1rem;
    position: relative; overflow: hidden;
}}
.metric-card::before {{
    content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
    background: {t['accent']};
}}
.metric-card.ok::before   {{ background: {t['accent_2']}; }}
.metric-card.warn::before {{ background: {t['warn']}; }}
.metric-card.bad::before  {{ background: {t['danger']}; }}
.metric-label {{ font-size: .72rem; color: {t['text_dim']}; letter-spacing: .04em; }}
.metric-value {{
    font-size: 1.7rem; font-weight: 700; color: {t['text']};
    line-height: 1.25; margin-top: .15rem;
    font-variant-numeric: tabular-nums;
}}
.metric-unit {{ font-size: .85rem; font-weight: 500; color: {t['text_dim']}; margin-left: .18rem; }}
.metric-foot {{ font-size: .7rem; color: {t['text_dim']}; margin-top: .2rem; }}

/* ---------- 卡片容器 ---------- */
.card {{
    background: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: .9rem;
}}
.card-title {{
    font-size: .82rem; font-weight: 600; color: {t['text']};
    letter-spacing: .03em; margin-bottom: .75rem;
    display: flex; align-items: center; gap: .4rem;
}}
.card-title::before {{
    content: ""; width: 3px; height: 13px; border-radius: 2px;
    background: {t['accent']}; display: inline-block;
}}

/* ---------- 工具栏 ---------- */
.toolbar-note {{
    font-size: .74rem; color: {t['text_dim']};
    padding: .35rem 0 .1rem 0;
}}

/* ---------- 按钮 ---------- */
/* 主按钮（开始检测）：实心蓝底白字 */
.stButton > button,
[data-testid="stBaseButton-primary"] {{
    background: {t['accent']} !important;
    border: none !important; border-radius: 8px !important;
    font-weight: 600 !important; font-size: .85rem !important;
    padding: .5rem 1.1rem !important;
    box-shadow: none !important;
    transition: all .18s ease;
}}
.stButton > button,
.stButton > button *,
[data-testid="stBaseButton-primary"] * {{
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}}
.stButton > button:hover,
[data-testid="stBaseButton-primary"]:hover {{
    background: #4a92ff !important;
    box-shadow: 0 0 0 3px rgba(47,129,247,.18) !important;
    transform: translateY(-1px);
}}
/* 禁用态：暗底、灰字，明确不可点 */
.stButton > button:disabled,
[data-testid="stBaseButton-primary"]:disabled {{
    background: {t['surface_2']} !important;
    border: 1px solid {t['border']} !important;
}}
.stButton > button:disabled,
.stButton > button:disabled * {{
    color: {t['text_dim']} !important;
    -webkit-text-fill-color: {t['text_dim']} !important;
}}

/* ---------- 表单控件 ---------- */
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {{
    background: {t['surface_2']} !important;
    border-color: {t['border']} !important;
    border-radius: 8px;
    color: {t['text']} !important;
}}

/* ---------- 滑条 ---------- */
/* BaseWeb 滑条真实 DOM（已核对 Streamlit 前端源码）：
     div[data-baseweb="slider"]
       └── div (滑轨容器)
             ├── div (内轨)
             │     ├── StyledInnerTrack  <- 已填充段（0 -> 当前值），first-child
             │     └── TrackBackground   <- 未填充段（当前值 -> 1），last-child
             └── div[role="slider"]      圆形手柄

   之前用 "> div > div" 同时命中两段，整条都是蓝色，看不出分界。
   现在用 first-child / last-child 精确区分。 */

/* 圆形手柄：实心蓝 + 白描边 + 光晕 */
.stSlider [data-baseweb="slider"] div[role="slider"] {{
    background: {t['accent']} !important;
    border: 2px solid #ffffff !important;
    box-shadow: 0 0 0 3px rgba(47,129,247,.30) !important;
    width: 15px !important;
    height: 15px !important;
}}

/* 数值标签（手柄上方显示的当前值）：加粗提亮 */
.stSlider [data-testid="stSliderThumbValue"] {{
    color: {t['text']} !important;
    font-weight: 600 !important;
    font-size: .78rem !important;
}}
.stSlider [data-testid="stSliderThumbValue"] * {{
    color: {t['text']} !important;
    -webkit-text-fill-color: {t['text']} !important;
}}
/* 刻度标签（0.0 / 1.0）稍暗即可 */
.stSlider [data-testid="stSliderTickBar"] {{
    color: {t['text_dim']} !important;
    opacity: .8;
}}

/* 已填充段（0 -> 当前值）：亮蓝，强调"已选中"
   注意：BaseWeb 用 background-image 渐变实现分界，
   必须同时覆盖 background-image 才能真正改色。 */
.stSlider [data-baseweb="slider"] > div > div > div:first-child {{
    background: {t['accent']} !important;
    background-image: none !important;
    background-color: {t['accent']} !important;
}}

/* 未填充段（当前值 -> 1）：淡灰，明确弱化 */
.stSlider [data-baseweb="slider"] > div > div > div:last-child {{
    background: rgba(139, 148, 158, .28) !important;
    background-image: none !important;
    background-color: rgba(139, 148, 158, .28) !important;
}}

/* 上传区 */
[data-testid="stFileUploaderDropzone"] {{
    background: {t['surface_2']} !important;
    border: 1px dashed {t['border']} !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: {t['accent']} !important; }}

/* 上传区所有文字：强制提亮。Streamlit 用 text-fill-color 控制，
   单靠 color 覆盖不掉，必须同时设 -webkit-text-fill-color。 */
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderDropzone"] div[data-testid="stMarkdownContainer"] {{
    color: {t['text']} !important;
    -webkit-text-fill-color: {t['text']} !important;
    opacity: 1 !important;
}}
/* 副标题（Limit 200MB per file…）稍暗但仍可读 */
[data-testid="stFileUploaderDropzone"] small {{
    color: {t['text_dim']} !important;
    -webkit-text-fill-color: {t['text_dim']} !important;
}}
/* 上传图标提亮 */
[data-testid="stFileUploaderDropzone"] svg {{
    fill: {t['text_dim']} !important;
    color: {t['text_dim']} !important;
    opacity: 1 !important;
}}

/* Browse files 按钮：实心蓝底 + 纯白字（彻底修掉白底浅字） */
[data-testid="stFileUploaderDropzone"] button {{
    background: {t['accent']} !important;
    border: 1px solid {t['accent']} !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: .82rem !important;
    padding: .4rem .95rem !important;
    box-shadow: none !important;
}}
[data-testid="stFileUploaderDropzone"] button:hover {{
    background: #4a92ff !important;
    border-color: #4a92ff !important;
}}
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] button *,
[data-testid="stFileUploaderDropzone"] button span,
[data-testid="stFileUploaderDropzone"] button div {{
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
}}
[data-testid="stFileUploaderDropzone"] button svg {{
    fill: #ffffff !important;
    color: #ffffff !important;
}}

/* 上传成功后的文件名标签条 */
[data-testid="stFileUploaderFile"] {{
    background: {t['surface_2']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 8px !important;
}}
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileName"] * {{
    color: {t['text']} !important;
    -webkit-text-fill-color: {t['text']} !important;
}}
/* 文件名旁的删除 × 按钮 */
[data-testid="stFileUploaderFile"] button svg {{
    fill: {t['text_dim']} !important;
    color: {t['text_dim']} !important;
}}

/* ---------- 页签 ---------- */
.stTabs [data-baseweb="tab-list"] {{
    gap: .35rem; background: transparent;
    border-bottom: 1px solid {t['border']};
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent; border-radius: 8px 8px 0 0;
    color: {t['text_dim']}; font-size: .84rem; font-weight: 500;
    padding: .5rem 1rem;
}}
.stTabs [data-baseweb="tab"]:hover {{ color: {t['text']}; }}
.stTabs [aria-selected="true"] {{
    background: rgba(47,129,247,.10) !important;
    color: {t['accent']} !important;
    border-bottom: 2px solid {t['accent']} !important;
}}

/* ---------- 表格 ---------- */
/* config.toml 已开启 base="dark"，表格原生即深色。
   这里只做圆角与描边收口，不再强行改底色（canvas 内部改不动）。 */
[data-testid="stDataFrame"],
[data-testid="stDataFrameResizable"] {{
    border: 1px solid {t['border']} !important;
    border-radius: 10px !important;
    overflow: hidden !important;
    background: {t['surface']} !important;
}}
[data-testid="stDataFrame"] > div {{ border-radius: 10px !important; }}

/* 表格右上角工具按钮（下载/搜索/全屏） */
[data-testid="stElementToolbar"] button,
[data-testid="stDataFrame"] button {{
    background: {t['surface_2']} !important;
    color: {t['text']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 6px !important;
}}
[data-testid="stElementToolbar"] button:hover,
[data-testid="stDataFrame"] button:hover {{
    background: {t['border']} !important;
}}
[data-testid="stElementToolbar"] svg,
[data-testid="stDataFrame"] button svg {{
    fill: {t['text']} !important; color: {t['text']} !important;
}}

/* ---------- 次要按钮（导出 CSV / 导出全部记录）---------- */
/* 默认 secondary 按钮在深色下仍是浅底，统一成描边样式 */
.stDownloadButton > button,
button[kind="secondary"],
[data-testid="stBaseButton-secondary"] {{
    background: {t['surface_2']} !important;
    color: {t['accent']} !important;
    border: 1px solid rgba(47,129,247,.45) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: .82rem !important;
    box-shadow: none !important;
}}
.stDownloadButton > button:hover,
button[kind="secondary"]:hover,
[data-testid="stBaseButton-secondary"]:hover {{
    background: rgba(47,129,247,.14) !important;
    border-color: {t['accent']} !important;
    color: {t['accent']} !important;
}}
.stDownloadButton > button *,
button[kind="secondary"] *,
[data-testid="stBaseButton-secondary"] * {{
    color: {t['accent']} !important;
    -webkit-text-fill-color: {t['accent']} !important;
}}
.stDownloadButton > button svg,
[data-testid="stBaseButton-secondary"] svg {{
    fill: {t['accent']} !important; color: {t['accent']} !important;
}}

/* ---------- 提示框 ---------- */
.stAlert {{ border-radius: 10px; }}
div[data-testid="stNotification"] {{ border-radius: 10px; }}

/* 侧栏成功/错误提示：改为深色底 + 彩色描边，避免刺眼的浅色块 */
section[data-testid="stSidebar"] [data-testid="stAlertContainer"],
section[data-testid="stSidebar"] .stAlert {{
    background: {t['surface_2']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 9px !important;
    padding: .55rem .7rem !important;
}}
section[data-testid="stSidebar"] [data-testid="stAlertContainer"] p,
section[data-testid="stSidebar"] .stAlert p {{
    font-size: .8rem !important;
    color: {t['text']} !important;
}}
/* 成功提示加绿色左边条 */
section[data-testid="stSidebar"] [data-testid="stAlertContainer"] {{
    border-left: 3px solid {t['accent_2']} !important;
}}

/* ---------- 分割线 ---------- */
hr {{ border-color: {t['border']} !important; margin: .85rem 0 !important; }}

/* ---------- 详情缩略图 ---------- */
.thumb-label {{
    font-size: .68rem; color: {t['text_dim']}; text-align: center;
    margin-top: .15rem; font-variant-numeric: tabular-nums;
}}
</style>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 可复用组件
# ---------------------------------------------------------------------------
def brand(title="PCB 视觉检测", subtitle="Defect Inspection Suite"):
    st.markdown(
        f"""
<div class="brand">
  <div class="brand-dot"></div>
  <div>
    <div class="brand-title">{title}</div>
    <div class="brand-sub">{subtitle}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def hero(title, desc, pills=()):
    """顶部渐变标题区。pills 为小标签文字列表。"""
    chips = "".join(
        f'<span class="pill{(" ok" if i == 0 else "")}">{p}</span>'
        for i, p in enumerate(pills)
    )
    st.markdown(
        f"""
<div class="hero">
  <h1>{title}</h1>
  <p>{desc}</p>
  <div class="hero-meta">{chips}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def metric_row(items):
    """指标卡一行。

    items: [(label, value, unit, foot, tone), ...]
    tone: "" | "ok" | "warn" | "bad"
    """
    cards = []
    for label, value, unit, foot, tone in items:
        unit_html = f'<span class="metric-unit">{unit}</span>' if unit else ""
        foot_html = f'<div class="metric-foot">{foot}</div>' if foot else ""
        cards.append(
            f'<div class="metric-card {tone}">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}{unit_html}</div>'
            f"{foot_html}</div>"
        )
    st.markdown(f'<div class="metric-row">{"".join(cards)}</div>', unsafe_allow_html=True)


def card_title(text):
    """卡片小标题（配合 st.container(border=True) 使用）。"""
    st.markdown(f'<div class="card-title">{text}</div>', unsafe_allow_html=True)
