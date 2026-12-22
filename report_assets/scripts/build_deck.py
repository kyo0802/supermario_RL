"""產生成果簡報初稿 report/RL_Mario_final.pptx（python-pptx）。

在 repo 根目錄執行：report_assets/.venv-report/Scripts/python.exe report_assets/scripts/build_deck.py
圖與影片來自 report_assets/figures、report_assets/clips；30 回合輔助數字來自 report_assets/data/aux30_*.csv。
"""
import csv
import glob
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

SIMPLE_MOVEMENT = [['NOOP'], ['right'], ['right', 'A'], ['right', 'B'], ['right', 'A', 'B'], ['A'], ['left']]  # gym_super_mario_bros.actions

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "report_assets" / "figures"
CLIP = ROOT / "report_assets" / "clips"
OUT = ROOT / "report" / "RL_Mario_final.pptx"

FONT = "Microsoft JhengHei"
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x6B, 0x72, 0x80)
DARK = RGBColor(0x0F, 0x3D, 0x3E)      # 深青綠（課程配色）
TINT = RGBColor(0x17, 0x4B, 0x4C)    # 深色 block（卡片底色）
TINT2 = RGBColor(0x12, 0x42, 0x43)   # 表格交錯列
A_BLUE = RGBColor(0x2A, 0x7D, 0xE1)
B_ORANGE = RGBColor(0xE8, 0x6A, 0x1C)
GOOD = RGBColor(0x0B, 0x7A, 0x3E)
BAD = RGBColor(0xC2, 0x3B, 0x3B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TODO_FILL = RGBColor(0xFF, 0xF4, 0xD6)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5


# ---------- 小工具 ----------
def _font(run, size, color=INK, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:latin"):
        el = rpr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}" + tag.split(":")[1])
        if el is None:
            el = rpr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}" + tag.split(":")[1], {})
            rpr.append(el)
        el.set("typeface", FONT)


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         bullet=False, space=6, name=None):
    """paras: 字串，或 list；list 的元素可為字串或 [(文字, {size,color,bold}), ...] 的 runs。"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    if isinstance(paras, str):
        paras = [paras]
    dark = _on_dark(slide, x, y, w, h)
    if dark:
        color = _lighten(color)
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        runs = p if isinstance(p, list) else [(p, {})]
        if bullet:
            runs = [("• ", {"color": MUTED})] + list(runs)
        for t, o in runs:
            r = para.add_run()
            r.text = t
            _font(r, o.get("size", size), _lighten(o["color"]) if dark and "color" in o else o.get("color", color),
                  o.get("bold", bold))
    return box


LABEL_BG = RGBColor(0xE3, 0xEC, 0xEE)
SUB_INK = RGBColor(0x33, 0x41, 0x55)


def _est_w(msg, size):
    return sum((0.0148 if ord(c) > 255 else 0.0078) * size for c in msg) + 0.4


def boxed(slide, x, y, w, h, msg, size=13, color=WHITE, fill=DARK, align=PP_ALIGN.LEFT, bold=False, fit=False):
    """有底色框的說明文字（fit=True 時框寬依文字長度縮短）。"""
    if fit:
        nw = min(w, _est_w(msg, size))
        if align == PP_ALIGN.CENTER:
            x += (w - nw) / 2
        w = nw
    rect(slide, x, y, w, h, fill)
    return text(slide, x + 0.12, y, w - 0.24, h, msg, size=size, color=color, align=align, bold=bold,
                anchor=MSO_ANCHOR.MIDDLE, space=0)


def title(slide, t, sub=None):
    text(slide, 0.6, 0.35, 12.1, 0.8, t, size=30, color=DARK, bold=True, name="Title")
    if sub:
        boxed(slide, 0.6, 1.06, 12.1, 0.42, sub, size=14, fit=True).name = "Subtitle"


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    if name:
        s.name = name
    if _is_dark(fill):
        _DARK_RECTS.setdefault(slide.slide_id, []).append((x, y, w, h))
    return s


def card(slide, x, y, w, h, head, body, head_color=DARK, size=14, fill=TINT):
    rect(slide, x, y, w, h, fill)
    text(slide, x + 0.2, y + 0.15, w - 0.4, 0.45, head, size=17, color=head_color, bold=True)
    text(slide, x + 0.2, y + 0.62, w - 0.4, h - 0.75, body, size=size, bullet=isinstance(body, list), space=4)


def image(slide, path, x, y, w=None, h=None, name=None, frame=False):
    """在 (x,y,w,h) 方框內等比例放圖，置中。"""
    from PIL import Image
    iw, ih = Image.open(path).size
    if w and h:
        scale = min(w / iw, h / ih)
        pw, ph = iw * scale, ih * scale
        x, y = x + (w - pw) / 2, y + (h - ph) / 2
    elif w:
        pw, ph = w, w * ih / iw
    else:
        pw, ph = h * iw / ih, h
    if frame:
        rect(slide, x - 0.12, y - 0.12, pw + 0.24, ph + 0.24, DARK)
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(pw), Inches(ph))
    if name:
        pic.name = name
    return pic


_DARK_RECTS = {}
_LIGHT = None


def _is_dark(c):
    r, g, b = c[0], c[1], c[2]
    return 0.299 * r + 0.587 * g + 0.114 * b < 110


def _on_dark(slide, x, y, w, h):
    cx, cy = x + w / 2, y + min(h, 0.6) / 2
    return any(rx <= cx <= rx + rw and ry <= cy <= ry + rh for rx, ry, rw, rh in _DARK_RECTS.get(slide.slide_id, []))


def _lighten(c):
    m = {INK: WHITE, DARK: WHITE, MUTED: RGBColor(0xC9, 0xD6, 0xD6), A_BLUE: RGBColor(0x8E, 0xC5, 0xFF),
         B_ORANGE: RGBColor(0xFF, 0xB0, 0x7A), GOOD: RGBColor(0x7E, 0xE2, 0xA8), BAD: RGBColor(0xFF, 0x9C, 0x9C)}
    for k, v in m.items():
        if tuple(k) == tuple(c):
            return v
    try:
        if tuple(c) == tuple(SUB_INK):
            return WHITE
    except NameError:
        pass
    return c


def table(slide, x, y, w, rows, col_w, size=12, head_size=13, row_h=0.36, bold_rows=(), color_cells=None, head_h=None):
    n_rows, n_cols = len(rows), len(rows[0])
    shp = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(row_h * n_rows))
    tbl = shp.table
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Emu(int(Inches(w) * cw / tot))
    for i in range(n_rows):
        tbl.rows[i].height = Inches(head_h if (i == 0 and head_h) else row_h)
        for j in range(n_cols):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            para = tf.paragraphs[0]
            r = para.add_run()
            r.text = str(rows[i][j])
            col = WHITE if i == 0 else RGBColor(0xF1, 0xF5, 0xF5)
            if color_cells and (i, j) in color_cells:
                col = _lighten(color_cells[(i, j)])
            _font(r, head_size if i == 0 else size, col, bold=(i == 0 or i in bold_rows))
            c.fill.solid()
            c.fill.fore_color.rgb = RGBColor(0x0A, 0x2A, 0x2B) if i == 0 else (TINT if i % 2 == 0 else TINT2)
    return tbl


def todo(slide, x, y, w, h, msg, size=13):
    rect(slide, x, y, w, h, TODO_FILL, line=RGBColor(0xE0, 0xB0, 0x40), name="TODO")
    text(slide, x + 0.15, y + 0.08, w - 0.3, h - 0.16, msg, size=size, color=RGBColor(0x7A, 0x52, 0x00),
         anchor=MSO_ANCHOR.MIDDLE)


def footer(slide, n):
    text(slide, 0.6, 7.02, 9, 0.3, "Super Mario 1-1 強化學習期末專題（方案一）", size=10, color=MUTED)
    text(slide, 11.9, 7.02, 0.8, 0.3, str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def new(notes, dark=False):
    s = prs.slides.add_slide(BLANK)
    if dark:
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = DARK
    n = len(prs.slides)
    seg = "【1 解說實驗設計】" if n <= 10 else "【2 解說一次協作】" if n <= 14 else "【3 播放測試片段】" if n <= 20 else "【結尾】"
    s.notes_slide.notes_text_frame.text = seg + notes
    if not dark:
        footer(s, len(prs.slides))
    return s


def movie(slide, path, poster, x, y, w, h):
    from PIL import Image
    iw, ih = Image.open(poster).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    return slide.shapes.add_movie(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw),
                                  Inches(ph), poster_frame_image=str(poster), mime_type="video/mp4")


def poster(clip, idx):
    import cv2
    out = FIG / f"poster_{clip.stem}.png"
    cap = cv2.VideoCapture(str(clip))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, n - 1))
    ok, f = cap.read()
    cv2.imwrite(str(out), f)
    return out


# ---------- 資料 ----------
def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


aux = {}
for p in glob.glob(str(ROOT / "report_assets" / "data" / "aux30_*.csv")):
    for r in read(p):
        aux.setdefault(r["run_name"], []).append(r)


def aux_clear(v):
    rows = aux.get(v)
    return f"{sum(int(r['clear']) for r in rows)}/30" if rows and len(rows) == 30 else "—"


official = {}
for v in ["A"] + [f"B{i}" for i in range(1, 16)]:
    folder = ROOT / ("A_version/runs/A" if v == "A" else f"B_version/runs/{v}")
    s = read(folder / "eval_summary.csv")[0]
    official[v] = (int(s["clears"]), float(s["mean_max_x"]))

LADDER = [
    ("A", "起始程式 DQN、單張灰階、只改 reward.py（10 條規則）", "基準"),
    ("B1", "A + 跳幀 4 + 堆疊 4 張畫面", "看得出速度方向，提早閃敵人"),
    ("B2", "B1 + 回放 10 萬、ε 1.0→0.05、暖身、卡住截斷", "經驗多樣、先探索後收斂"),
    ("B3", "B2 + Double、Dueling、3-step、Huber、獎勵 ÷10", "減少高估、死亡懲罰傳得快"),
    ("B4", "B3 + ε 拉長到 50 萬步、後半 LR 衰減", "後段學得更穩"),
    ("B5", "B3 + 訓練中卡住 100 步 = 死亡", "不再原地發呆到超時"),
    ("B6", "B5 + 地面上連續跳時自動放開 A", "選跳就真的會跳，不卡階梯"),
    ("B7", "B5 + 卡住 30 步時 ε ≥ 0.3", "卡住時試出新動作脫困"),
    ("B8", "B6 + 訓練開局隨機不動 0～30 格", "見過不同敵人時間點，不背路線"),
    ("B9", "B6 − 拿掉跑步溢價", "不為加速盲跳"),
    ("B10", "B8 + 卡住探索（同 B7）", "不背路線，卡住時也能脫困"),
    ("B11", "B10 + 30% 從後段存檔開始", "多練後段障礙"),
    ("B12", "B10 + B4 的長跑設定", "後段學得更穩（同 B4）"),
    ("B13", "B12 + EMA 權重", "權重不抖，測試較穩"),
    ("B14", "B10 + 20% 從失敗點存檔重來", "多練容易死的地方"),
    ("B15", "B12 設定 + EMA + 失敗點重來", "長跑 + 權重穩 + 多練死點"),
]


def ladder_rows(vs):
    rows = [["版本", "改動（相對基底）", "預期改善", "正式通關", "mean_max_x", "30 回合"]]
    for v, d, e in LADDER:
        if v in vs:
            c, m = official[v]
            rows.append([v, d, e, f"{c}/10", f"{m:.1f}", aux_clear(v)])
    return rows


# ================= 投影片 =================
# 1 封面
s = new("大家好，我做的是方案一：用強化學習訓練 Mario 通過 1-1。"
        "我先做了只改獎勵的基準版 A，再一步一步做了 15 個改良版本，最後選定 B15。"
        "接下來會依序回答作業要求的四個問題：遊戲任務、A 與 B 的差別、怎麼驗證 Coding Agent 的建議、以及目標完成度。",
        dark=True)
text(s, 0.8, 2.1, 11.5, 1.0, "Super Mario 1-1 強化學習代理人", size=40, color=WHITE, bold=True)
text(s, 0.8, 3.15, 11.5, 0.6, "基準版 A（DQN + 單張灰階）→ 改良版 B15", size=22, color=RGBColor(0xCF, 0xE3, 0xE3))
text(s, 0.8, 4.3, 11.5, 0.5, "電腦視覺深度學習實作與應用　115-1 期末專題（方案一）", size=18, color=WHITE)
text(s, 0.8, 5.3, 5.2, 0.7, __import__("os").environ.get("REPORT_AUTHOR", "姓名 學號"), size=18, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# 2 一頁結論
s = new("總結一下。A 版在正式 10 回合測試中一次都沒有通關，平均最遠位置 271.8，大約卡在第一根水管附近。"
        "B15 通關 9 次，平均最遠 3120.1；終點旗子在 x=3161。"
        "不過我另外用 30 個開局做了輔助測試，B15 是 11/30，所以 9/10 有一部分是這 10 個開局剛好對它有利，這也是下一步要改善的方向。")
title(s, "結論：B15 在相同的 10 回合測試中通關 9/10", "兩版都訓練 100 萬個決策、同一關卡、同一套測試規則")
for i, (lab, a, b, note) in enumerate([("正式通關次數", "0/10", "9/10", "flag_get 曾為真即算通關"),
                                        ("平均最遠位置 mean_max_x", "271.8", "3120.1", "終點旗子 x = 3161"),
                                        ("30 個開局（輔助）", "0/30", aux_clear("B15"), "開局等 0～29 格，前 10 個即正式")]):
    x = 0.6 + i * 4.1
    rect(s, x, 1.8, 3.8, 3.6, TINT)
    text(s, x + 0.25, 1.95, 3.3, 0.45, lab, size=16, color=MUTED, bold=True)
    text(s, x + 0.25, 2.55, 3.3, 0.5, [[("A　", {"size": 16, "color": A_BLUE, "bold": True}), (a, {"size": 30, "color": A_BLUE, "bold": True})]])
    text(s, x + 0.25, 3.35, 3.3, 0.9, [[("B15　", {"size": 16, "color": B_ORANGE, "bold": True}), (b, {"size": 44, "color": B_ORANGE, "bold": True})]])
    text(s, x + 0.25, 4.75, 3.3, 0.5, note, size=13, color=SUB_INK)
text(s, 0.6, 5.75, 12.1, 1.0,
     [[("注意：", {"bold": True, "color": BAD}),
       ("B15 在另外 20 個開局只通關 2 次；單一改動中最穩定有效的是「失敗點重來」（B14：正式 6/10，30 回合 "
        + aux_clear("B14") + "）。", {})]], size=15)

# 3 模型看到什麼
s = new("第一個問題：遊戲任務是什麼。左邊是環境輸出的原始畫面 240×256 彩色。"
        "A 版照起始程式，把當下這一張轉成 84×84 灰階送進 CNN。"
        "B 版每個決策連按同一個動作 4 格畫面，並把最近 4 個決策的畫面疊成 4 個通道，"
        "所以模型看得出 Mario 和 Goomba 往哪裡動、速度多快。這張圖是 B15 正式第 2 回合裡實際送進模型的畫面。")
title(s, "① 模型實際看到的畫面", "A：當下 1 張灰階；B：最近 4 個決策的畫面堆疊（含移動資訊）")
image(s, FIG / "model_input_A_vs_B.png", 0.6, 1.7, 12.1, 3.9, frame=True)
card(s, 0.6, 5.7, 5.9, 1.2, "A 版　1 × 84 × 84", "每格畫面做 1 次決策；看不出速度與方向", head_color=A_BLUE, size=14)
card(s, 6.8, 5.7, 5.9, 1.2, "B 版　4 × 84 × 84", "每 4 格畫面做 1 次決策（最後 2 格取最大值），疊 4 張", head_color=B_ORANGE, size=14)

# 4 動作與指標
s = new("可選動作是 SIMPLE_MOVEMENT 的 7 個按鍵組合，CNN 對每個動作輸出一個 Q 值，測試時選最大的。"
        "成功條件是碰到終點旗子，也就是 info 裡的 flag_get 曾經為真。"
        "評估指標照作業規定：每回合取 x_pos 的最大值，10 回合平均就是 mean_max_x；再加上通關次數。"
        "比較時先看通關次數，再看 mean_max_x。")
title(s, "① 可選動作、成功條件與評估指標", "遊戲目標：Mario 從 1-1 起點一路往右，碰到終點旗子（x = 3161）就算通關")
_SM = SIMPLE_MOVEMENT
table(s, 0.6, 1.45, 5.7, [["索引", "按鍵組合", "意義"]] + [[str(i), " + ".join(b), d] for i, (b, d) in enumerate(zip(_SM,
      ["不動", "向右走", "向右跳", "向右跑", "向右跑＋跳", "原地跳", "向左走"]))], [0.9, 2.6, 2.2], size=15, head_size=15, row_h=0.6)
card(s, 6.6, 1.45, 6.1, 1.55, "成功條件",
     ["回合中 flag_get 曾為真 → 記 1 次通關", "旗子位置 x = 3161"], size=14)
card(s, 6.6, 3.15, 6.1, 1.85, "評估指標（兩版同一套測試規則）",
     ["max_x = 每回合 x_pos 的最大值", "mean_max_x = 10 回合 max_x 的平均", "通關次數 / 10；比較時先看通關、再看 mean_max_x"], size=14)
card(s, 6.6, 5.15, 6.1, 1.65, "10 組固定開局",
     ["第 i 回合：種子 1000+i，先不動 i 格畫面", "固定選最大 Q 值；每回合上限 5,000 格畫面"], size=14)

# 5-6 A 版規則表
RULES = [
    ("1 金幣", "本步金幣數比前一步多", "每枚 +0.25", "順路拿金幣；預期金幣變多、不繞路", "2→3 枚 +0.25；維持 3 枚 0；減少 0"),
    ("2 破紀錄前進", "x_pos 超過動作前的本回合最遠 x_pos_max", "+0.1/px；單步 dx≥3（衝刺）+0.4/px；單步最多 15 px",
     "只獎勵刷新最遠，避免來回刷分；衝刺才跳得過坑", "走 +2px → +0.2；衝 +3px → +1.2；走回未超過最遠 → 0"),
    ("3 通關", "flag_get 由 False 變 True", "+100", "讓通關比任何中途收益都值得", "碰旗 +100；之後一直是 True 不重複給"),
    ("4 死亡", "is_dying 或 is_dead 由 False 變 True", "−25", "撞怪、掉坑、超時都要避免；只扣一次", "撞怪 −25；死亡動畫持續中 0"),
    ("5 停滯", "x_pos 沒有增加（未死亡、未通關）", "每步 −0.1", "不要站著不動或頂著水管", "頂水管不動 −0.1；往右 1px 0"),
    ("6 吃蘑菇／花", "powerup_level 增加", "每級 +2", "變大可多挨一次；鼓勵吃道具", "0→1 +2；1→2 +2"),
    ("7 受傷降級", "powerup_level 減少且未死亡", "−16", "受傷（共 −21）比吃蘑菇（共 +17）痛，學會躲怪", "1→0 −16；小 Mario 死亡只扣死亡"),
    ("8 落後", "x_pos 落後 x_pos_max 超過 48 px", "每步 −0.05", "允許退 3 格助跑，但不能一直往回走", "落後 48px 0；落後 49px −0.05"),
    ("9 障礙里程碑", "最遠位置第一次越過 490、650、780、955、1150、1440、2500", "每個 +15", "水管與坑的對岸給額外獎勵，突破卡關點", "489→491 +15；已越過的點不重給"),
    ("10 掉坑預警", "y_pos 由 ≥60 往下穿越到 <60", "−20", "判死前約 12 格就給負回饋，靠近起跳的決策", "63→57 −20；繼續下墜 0；落地回 79 0"),
]
for part, (lo, hi) in enumerate([(0, 5), (5, 10)]):
    s = new(("第二個問題：A、B 兩版差在哪。先看 A 版。A 版完全使用起始程式的 DQN 和單張灰階，只修改 reward.py。"
             "金幣是必備規則，我另外設計了 9 條，共 10 條，都是加在遊戲原始獎勵之上。"
             "每一條都在 check_reward.py 裡有可手算的測試案例，右邊那一欄就是測試輸入和預期值，33 個案例全部通過。")
            if part == 0 else
            ("規則 6 到 10。規則 7 受傷要比吃蘑菇痛，所以扣 16，加上原始的 −5 共 −21。"
             "規則 9 的里程碑座標是我實測 Mario 會被卡住的水管和坑的對岸。"
             "規則 10 掉坑預警：我原本以為掉坑會立刻判死，實測發現判死要等 Mario 掉出畫面，大約晚 12 格畫面，"
             "所以在 y 穿越 60 時先扣分，讓懲罰更靠近真正的起跳決策。"))
    title(s, f"② A 版獎勵規則（{lo + 1}～{hi}）", "reward.py 的 custom_reward；驗證：python check_reward.py（33 個手算案例全部通過）")
    rows = [["規則", "觸發條件", "獎勵或懲罰值", "設計理由與預期行為", "驗證方式"]] + [list(r) for r in RULES[lo:hi]]
    table(s, 0.6, 1.6, 12.1, rows, [1.45, 2.75, 2.2, 2.85, 2.85], size=13, head_size=14, row_h=0.9, head_h=0.5)

# 7 A vs B15 設定
s = new("這是 A 版和最終 B15 的設定對照，最右邊一欄是每項改動預期改善的遊戲行為。橘色是 B15 的改動，大致分成四類："
        "輸入（跳幀加 4 張堆疊）、演算法（Double、Dueling、3-step）、探索與訓練開局、以及動作介面。"
        "獎勵規則兩版用的是同一份 reward.py，只是 B 版把總和乘 0.1 讓數值穩定。"
        "預期效果是：4 張堆疊讓模型看得出敵人往哪裡動、能提早閃；Double DQN 和 3-step 讓「死亡」的懲罰更快傳回起跳那一刻，學會起跳時機；卡住探索和卡住即死亡讓它不再頂著階梯發呆；跳鍵放開讓選跳就真的會跳；隨機開局和失敗點重來讓它見過不同的敵人時間點，並多練容易死的地方。測試的條件完全相同。")
title(s, "② A 版 vs B15 設定對照", "獎勵規則同一份 reward.py；測試條件完全相同")
rows = [["項目", "A 版（基準）", "B15（最終改良版）", "預期改善的遊戲行為"],
        ["輸入", "1×84×84 灰階，每格畫面 1 個決策", "4×84×84，跳幀 4（最後 2 格取最大值）", "看得出速度與方向，提早閃避移動的敵人"],
        ["網路", "起始程式 CNN（殘差區塊）", "同一個 CNN + Dueling 輸出頭", "Q 值估計較穩，動作選擇不亂跳"],
        ["演算法", "DQN，MSE，目標每 50 次更新同步", "Double DQN + 3-step TD，Huber，梯度裁切，目標每 1,000 次同步", "減少高估、死亡懲罰傳得快 → 學會起跳時機"],
        ["回放 / 學習率", "1 萬筆；lr 1e-5", "10 萬筆、暖身 1 萬步；lr 1e-4，50 萬步後降到 2.5e-5", "經驗較多樣，學得快又不震盪"],
        ["探索 ε", "固定 0.3", "1.0 → 0.05（50 萬步）；卡住 30 步時 ε ≥ 0.3", "前期多探索、後期穩定；卡住時試新動作"],
        ["獎勵", "reward.py 10 條", "同一份 reward.py ×0.1；訓練中卡住 100 步視為死亡（−25）", "不再原地發呆到超時"],
        ["動作介面", "7 個動作", "同 7 個動作；站在地面上連續選跳時，第一格放開 A", "選跳就真的會跳，不卡在階梯前"],
        ["訓練開局", "每回合相同", "隨機先不動 0～30 格；20% 從失敗點前的存檔開始", "見過不同敵人時間點；多練容易死的地方"],
        ["正式權重", "訓練結束的 model.pt", "訓練結束的 model.pt（EMA 平均權重，事先決定）", "權重較不抖動，測試表現較穩"]]
cc = {(i, 2): B_ORANGE for i in range(1, len(rows))}
cc.update({(i, 3): GOOD for i in range(1, len(rows))})
table(s, 0.6, 1.6, 12.1, rows, [1.35, 2.95, 4.55, 3.25], size=12, head_size=13, row_h=0.52, color_cells=cc)

# 8-9 改良階梯
for part, vs, note in [
        (0, ["A", "B1", "B2", "B3", "B4", "B5", "B6", "B7"],
         "B 版不是一次改完，而是每一版只比基底多一類改動，這樣才知道是哪個改動有效。表格中間那欄是我改之前預期它會改善的行為，右邊是實際結果。"
         "B1 加跳幀與堆疊、B2 加回放與 ε 遞減，都還沒通關；B3 換成 Double、Dueling 等，mean_max_x 從 400 多跳到 1700。"
         "B5 把卡住當成死亡，B6 修正「按住跳就不會再跳」，B6 是第一個在正式測試通關的版本。"),
        (1, ["B8", "B9", "B10", "B11", "B12", "B13", "B14", "B15"],
         "B8 讓訓練開局隨機等待，打亂敵人的時間點，正式通關變 4 次；B10 再加卡住探索變 5 次。"
         "B11、B12、B13 在正式測試都退步了。B14 的失敗點重來是最有效的單一改動：6/10，30 回合 15/30。"
         "B15 把 B12 的長跑設定、EMA 和失敗點重來合在一起，正式 9/10，但 30 回合只有 11/30。")]:
    s = new(note)
    title(s, f"② 改良過程：每版只改一類（{'A～B7' if part == 0 else 'B8～B15'}）",
          "每版 100 萬個決策、seed 42；正式通關與 mean_max_x 來自各自的 eval_summary.csv")
    rows = ladder_rows(vs)
    cc = {}
    for i, r in enumerate(rows[1:], 1):
        if r[0] == "B15":
            cc.update({(i, j): B_ORANGE for j in range(6)})
        elif r[0] == "A":
            cc.update({(i, j): A_BLUE for j in range(6)})
    table(s, 0.6, 1.65, 12.1, rows, [0.8, 4.6, 3.3, 1.1, 1.25, 1.05], size=13, head_size=13, row_h=0.56, color_cells=cc,
          bold_rows=tuple(i for i, r in enumerate(rows) if r[0] in ("B15", "B6", "B14")))

# 10 公平比較
s = new("比較要公平。兩版用同一關卡、同一份 reward.py、同一個訓練種子 42。"
        "訓練量用決策數對齊，都是 100 萬個決策，所以網路更新次數相同；B 因為跳幀看到約 400 萬格畫面，這是跳幀本身的效果。"
        "測試規則和 starter 的 eval.py 相同、同樣 10 組開局，而且每一版都用訓練結束時的最終權重，不從中間的存檔挑最好的。")
title(s, "② 公平比較：哪些條件兩版相同")
for i, (h, b) in enumerate([
        ("同一關卡與獎勵", ["SuperMarioBros-1-1-v0", "同一份 reward.py、--reward custom", "訓練 seed 42"]),
        ("訓練量：決策數對齊", ["A、B 都是 1,000,000 個決策", "網路更新次數相同", "B 跳幀 4 → 約 400 萬格畫面"]),
        ("相同測試規則", ["測試規則與 starter 的 eval.py 相同（A 用原檔；B 只多依權重重建輸入，已用 A 權重驗證逐回合一致）", "10 組開局：種子 1000+i、不動 i 格", "greedy；上限 5,000 格畫面"]),
        ("不挑模型", ["正式成績 = 訓練結束的 model.pt", "中途的定期評估只當觀察", "EMA 當正式權重是訓練前就決定"])]):
    card(s, 0.6 + (i % 2) * 6.15, 1.6 + (i // 2) * 2.65, 5.95, 2.45, h, b, size=15)

# 11 協作案例：背景
s = new("第三個問題：怎麼驗證 Coding Agent 的建議。我用的工具是 Claude Code。"
        "案例是 B6 的「跳躍自動放開」。起因是我在 B5 的測試錄影看到兩種卡法：在終點前的大階梯上往右頂住不動，以及在第一座階梯的凹槽裡一直往左頂，連跳都沒有。我不知道原因，就請 Agent 分析。"
        "Agent 查了卡住回合的最後 200 步，發現兩種卡法：4 回合在 x≈2206 的凹槽往左頂，2 回合一直選右加跳卻跳不起來。"
        "共同原因是模型在同樣的畫面會一直輸出同樣的動作，而 NES 的跳鍵要放開再按才會再跳。"
        "所以我同時跑了兩個實驗：B6 自動放開 A、B7 卡住時提高探索。結果 B6 一次超時都沒有，兩種卡法都消失；B7 還剩 1 回合。"
        "（以下為草稿，請改成自己的話）"+'我在 B5 的測試錄影看到兩種卡死：在最後的大階梯前一直往右頂，以及在第一組階梯中間的凹槽一直往左頂、連跳都沒有。我不知道原因，就請 Agent 逐格重播卡住的回合。它發現往右頂時模型一直選「右+跳」，但 NES 的跳鍵要放開再按才會再跳，一直按著就只會跳一次；往左頂則是模型在同樣的畫面一直輸出同樣的動作（往左），自己跳不出這個迴圈。這個解釋和我看到的畫面對得上。B6 只改代理人「怎麼按鍵」，不動測試規則，風險低，所以值得試；但它主要處理往右頂那一種，所以我同時跑 B7（卡住時提高探索）處理往左頂。')
title(s, "③ Coding Agent 協作案例：B6「跳鍵自動放開」", "工具：Claude Code（桌面版）")
rect(s, 0.6, 1.55, 5.95, 1.45, TINT)
text(s, 0.8, 1.65, 3.0, 0.4, "我看到的（B5 測試錄影）", size=16, color=DARK, bold=True)
text(s, 0.8, 2.02, 3.0, 0.98, ["「我看 Mario 一直卡在階梯間往左頂，不知道原因，連跳都沒有」", "「B5 有右頂卡住和左頂卡死在凹槽」"],
     size=12, bold=True, space=2)
image(s, FIG / "user_B5_stuck_right.png", 3.85, 1.6, 1.3, 1.08)
image(s, FIG / "user_B5_stuck_left.png", 5.2, 1.6, 1.3, 1.08)
boxed(s, 3.85, 2.7, 1.3, 0.28, "右頂卡住（大階梯）", size=9, color=WHITE, fill=DARK, align=PP_ALIGN.CENTER)
boxed(s, 5.2, 2.7, 1.3, 0.28, "左頂卡死在凹槽", size=9, color=WHITE, fill=DARK, align=PP_ALIGN.CENTER)
card(s, 0.6, 3.15, 5.95, 1.5, "我給 Agent 的指令（摘錄）",
     ["「B5 我看很常往右或往左卡死，就是在階梯內或階梯旁，原因是什麼」",
      "看完分析後，在決策卡選：「B6、B7 一起並行跑」"], size=13)
text(s, 6.75, 1.5, 5.95, 0.4, "Agent 查 B5 卡住回合的最後 200 步：兩種卡法", size=15, color=DARK, bold=True)
rows = [["卡法", "位置", "回合", "對應實驗", "結果"],
        ["往左頂在凹槽，不跳", "x≈2206", "4", "B7 卡住時提高探索", "超時 1 回合"],
        ["一直選 right+A，跳不起來", "x≈2354、2930", "2", "B6 自動放開 A", "超時 0 回合"]]
table(s, 6.75, 1.95, 5.95, rows, [1.95, 1.2, 0.55, 1.5, 1.55], size=12, head_size=12, row_h=0.62, head_h=0.4,
      color_cells={(1, 4): GOOD, (2, 4): GOOD})
card(s, 6.75, 3.7, 5.95, 0.95, "共同原因 → 建議",
     "同畫面 → 同動作；A 要放開再按才會再跳 → 連續選跳時，第一格放開 A", size=12)
card(s, 0.6, 4.75, 12.1, 0.88, "第一版實作：單元測試全部通過，開始 100 萬步訓練",
     "放開的對應（right+A → right…）、只改 4 格中的第一格、eval 依權重設定套用 —— 都通過", size=12)
todo(s, 0.6, 5.75, 12.1, 1.2, "（草稿，請改成自己的話）我在 B5 的測試錄影看到兩種卡死：在最後的大階梯前一直往右頂，以及在第一組階梯中間的凹槽一直往左頂、連跳都沒有。我不知道原因，就請 Agent 逐格重播卡住的回合。它發現往右頂時模型一直選「右+跳」，但 NES 的跳鍵要放開再按才會再跳，一直按著就只會跳一次；往左頂則是模型在同樣的畫面一直輸出同樣的動作（往左），自己跳不出這個迴圈。這個解釋和我看到的畫面對得上。B6 只改代理人「怎麼按鍵」，不動測試規則，風險低，所以值得試；但它主要處理往右頂那一種，所以我同時跑 B7（卡住時提高探索）處理往左頂。", size=11)

# 12 B5 卡住片段（協作案例的起點）
s = new("這是我當時在 B5 測試錄影看到的兩種卡法，用 B5 的權重、照 eval.py 原本的流程重新錄的，左上角是這一步模型選的動作。"
        "左邊是正式第 1 回合：Mario 在第一組階梯中間的凹槽，一直選 left，一次都不跳。"
        "中間是正式第 5 回合：在終點前的大階梯，一直選 right+A，但 A 一直按著，所以跳不起來。"
        "兩段都會這樣卡到 5,000 格時間上限，後面省略。"
        "右邊是同一個開局（第 5 回合）的最終版 B15，順利爬上階梯通關，可以當成改完之後的對照。")
title(s, "③ 協作起點：B5 的兩種卡法（測試錄影）", "用 B5 權重照 eval.py 重錄；左上角顯示這一步選的動作；卡住後段省略")
for i, (clip, idx, cap) in enumerate([
        ("B5_ep1_stuck_left.mp4", 700, "B5 正式第 1 回合：凹槽裡一直選 left，不跳（x=2206）"),
        ("B5_ep5_stuck_right.mp4", 500, "B5 正式第 5 回合：大階梯前一直選 right+A，跳不起來（x=2930）"),
        ("B15_ep5.mp4", 1000, "對照：同一開局的最終版 B15 第 5 回合，通關")]):
    x = 0.6 + i * 4.1
    movie(s, CLIP / clip, poster(CLIP / clip, idx), x, 1.75, 3.9, 3.66)
    boxed(s, x, 5.5, 3.9, 0.75, cap, size=13, color=WHITE, fill=GOOD if i == 2 else DARK, bold=True)
boxed(s, 0.6, 6.4, 12.1, 0.4, "B5 正式 10 回合中 6 回合這樣卡到超時：4 回合在 x≈2206 往左頂、2 回合按住 right+A；檔案在 report_assets/clips/",
     size=12)

# 13 預期 vs 實測
s = new("但第一版訓練到 44 萬步時，曲線明顯不對：最遠只到 x=798，也就是第四根水管前，每 10 萬步平均最遠只有 500 到 600 多，"
        "同期 B5 已經到 1290。所以我懷疑是新改的動作介面。"
        "我的假設是：NES 的跳躍高度取決於 A 按住多久，第一版在空中也會放開 A，把長跳切斷了。"
        "為了驗證，在真的遊戲環境裡從同一個開局連續選 right+A 24 次，量 Mario 離地的高度。"
        "一直按住是 64 像素，第一版只有 33 像素，證實假設。修正成只在站在地面上時放開以後，量到 68 像素，而且落地後還會再跳。")
title(s, "③ 先寫預期、再實測：第一版把長跳切斷了", "測試輸入：真環境 seed 0，開局等 10 格，連續 24 個決策都選 right+A")
image(s, FIG / "b6_jump_height.png", 0.6, 1.65, 7.0, 5.2, frame=True)
rows = [["動作介面", "預期最高", "實測最高", "落地後再跳"],
        ["一直按住（B5）", "約 64 px", "64 px", "不會"],
        ["第一版：每個決策都放開", "≈ 64 px", "33 px", "會（但很矮）"],
        ["修正版：只在地面上放開", "≥ 64 px", "68 px", "會"]]
table(s, 7.85, 1.75, 4.85, rows, [2.3, 1.0, 1.0, 1.2], size=13, head_size=13, row_h=0.55,
      color_cells={(2, 2): BAD, (3, 2): GOOD})
card(s, 7.85, 4.0, 4.85, 0.9, "症狀", "第一版 44 萬步最遠只到 x = 798（第四根水管前）", size=13)
lc = CategoryChartData()
lc.categories = ["0–10萬", "10–20萬", "20–30萬", "30–40萬", "40–50萬"]
lc.add_series("B5", (710, 838, 936, 1077, 1290))
lc.add_series("B6 第一版（bug）", (545, 586, 587, 623, 665))
lc.add_series("B6 修正版", (862, 1377, 1475, 1476, 1657))
rect(s, 7.85, 5.0, 4.85, 1.95, DARK)
gch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(7.85), Inches(5.0), Inches(4.85), Inches(1.95), lc).chart
gch.has_legend = True; gch.legend.position = XL_LEGEND_POSITION.RIGHT; gch.legend.include_in_layout = False
gch.legend.font.size = Pt(10); gch.legend.font.name = FONT
gch.has_title = True; gch.chart_title.text_frame.text = "每 10 萬步平均 max_x"
gch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(11); gch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = WHITE
gch.value_axis.tick_labels.font.size = Pt(9); gch.category_axis.tick_labels.font.size = Pt(9)
gch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0x2F, 0x5F, 0x60)
gch.font.color.rgb = WHITE
for ser, col in zip(gch.plots[0].series, (_lighten(MUTED), _lighten(BAD), _lighten(A_BLUE))):
    ser.format.line.color.rgb = col; ser.smooth = False
    ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = col; ser.marker.format.line.color.rgb = col

# 13 判斷
s = new("我的判斷是：採用這個建議，但要修正。"
        "修正的方法是只在 Mario 站在地面上時放開 A，地面判斷用 NES 記憶體 0x1D，地面是 0、跳躍中是 1，這也實測確認過。"
        "第一版訓練停在 466,161 步，紀錄保留在 B6_buggy_partial 當反例。修正版重新從頭訓練，B6 成為第一個在正式測試通關的版本，"
        "訓練中的通關也從 B5 的 23 次增加到 416 次。"
        "我也把跳躍高度的實測加進 test_b.py，以後改動作介面就能自動檢查。"
        "（以下為草稿，請改成自己的話）"+'第一版 B6 的單元測試全部通過，但訓練到 44 萬步，最遠只到 x=798，比 B5 還差。實測跳躍高度後發現：一直按住跳是 64 px，第一版只剩 33 px，因為 Mario 在空中也被放開跳鍵，長跳被切斷了。我沒有直接拒絕，因為「按住跳鍵不會再跳」這個判斷是對的，只是漏了「在空中不能放開」這個條件；也不能照單全收，因為單元測試只檢查規則有沒有照寫的做，沒有檢查它在遊戲裡的實際效果。所以我決定停掉第一版，改成只在地面上放開後重跑。修正版最高跳 68 px，B6 成為第一個正式通關的版本，訓練中通關次數從 23 次增加到 416 次。這次學到：Agent 的建議就算測試全過，也要在真實環境量化驗證，訓練曲線異常是很重要的警訊。')
title(s, "③ 我的判斷：採用，但修正後重跑")
rect(s, 0.6, 1.5, 6.1, 2.3, TINT)
text(s, 0.8, 1.58, 5.8, 0.4, "程式差異：B_version/utils.py（節錄）", size=15, color=DARK, bold=True)
_mono = lambda t, c=INK: [(t, {"color": c})]
_code = text(s, 0.8, 1.98, 5.8, 1.8, [
    [("第一版 0b18682", {"color": BAD, "bold": True})],
    _mono("def jump_release_first(prev, action):"),
    _mono("    if prev in RELEASE_A and action in RELEASE_A:", BAD),
    [("修正版 61532cb", {"color": GOOD, "bold": True})],
    _mono("def jump_release_first(prev, action, grounded):"),
    _mono("    if grounded and prev in RELEASE_A and action in RELEASE_A:", GOOD),
    _mono("grounded = RAM[0x1D] == 0（實測：地面 0、空中 1）", MUTED)], size=11, space=1)
for _p in _code.text_frame.paragraphs:
    for _r in _p.runs:
        if _r.text.startswith(("def", "    ", "grounded")): _r.font.name = "Consolas"
card(s, 6.9, 1.5, 2.85, 2.3, "處置", ["停掉第一版（466,161 步）", "紀錄留在 runs/B6_buggy_partial/ 當反例", "修正版從頭重跑 100 萬步"], size=12)
card(s, 9.95, 1.5, 2.75, 2.3, "結果", ["B6 第一次正式通關（1/10）", "訓練中通關：23 → 416 次",
                                     "test_b.py 新增兩項真環境檢查"], head_color=GOOD, size=12)
rect(s, 0.6, 3.95, 12.1, 0.75, TINT)
text(s, 0.8, 3.98, 11.7, 0.69, [[("重跑驗證　", {"bold": True, "color": DARK}),
                                ("cd B_version　→　python ../report_assets/scripts/b6_jump_check.py　（或 python test_b.py --env）", {})]],
     size=15, anchor=MSO_ANCHOR.MIDDLE)
todo(s, 0.6, 4.85, 12.1, 2.05, "（草稿，請改成自己的話）第一版 B6 的單元測試全部通過，但訓練到 44 萬步，最遠只到 x=798，比 B5 還差。實測跳躍高度後發現：一直按住跳是 64 px，第一版只剩 33 px，因為 Mario 在空中也被放開跳鍵，長跳被切斷了。我沒有直接拒絕，因為「按住跳鍵不會再跳」這個判斷是對的，只是漏了「在空中不能放開」這個條件；也不能照單全收，因為單元測試只檢查規則有沒有照寫的做，沒有檢查它在遊戲裡的實際效果。所以我決定停掉第一版，改成只在地面上放開後重跑。修正版最高跳 68 px，B6 成為第一個正式通關的版本，訓練中通關次數從 23 次增加到 416 次。這次學到：Agent 的建議就算測試全過，也要在真實環境量化驗證，訓練曲線異常是很重要的警訊。", size=14)

# 14 訓練曲線
s = new("第四個問題：目標完成度有沒有提高。這是 A 和 B15 的訓練曲線，橫軸是訓練的決策數，"
        "點是每回合最遠位置，線是 30 回合移動平均；B15 只畫從頭開始的回合，不含從失敗點重來的回合。"
        "A 一直在第一到第四根水管之間，從來沒有穩定越過；B15 在 50 萬步之後越過兩個坑，最後平均到 2200 以上，頂端那排點就是通關。")
title(s, "④ 訓練曲線：A vs B15", "橫軸 = 訓練決策數（A 每決策 = 1 個環境步；B 每決策 = 4 格畫面）；B15 只畫從頭開始的回合")
image(s, FIG / "curve_A_vs_B15.png", 0.6, 1.5, 8.3, 5.4, frame=True)
card(s, 9.15, 1.5, 3.55, 5.4, "讀圖",
     ["A：一直停在第 1～4 根水管之間（x < 900）", "B15：50 萬步後越過兩個坑",
      "B15 訓練最後 30 萬步，從頭開始的回合通關 26.5%", "頂端 x ≈ 3161 那排點 = 通關"], size=14)

# 15 逐回合
s = new("這是正式 10 回合的逐回合結果。A 前 7 回合在第一根水管前死掉，後 3 回合頂著水管直到超時。"
        "B15 只有第 1 回合在終點前撞怪，其餘 9 回合都通關，每回合大約 1,160 格畫面，也就是 20 秒左右。")
title(s, "④ 正式 10 回合：A 0/10 → B15 9/10")
ea = read(ROOT / "A_version/runs/A/eval_episodes.csv"); eb = read(ROOT / "B_version/runs/B15/eval_episodes.csv")
def _end(r):
    return "通關" if r["clear"] == "1" else ("超時" if r["truncated"] == "1" else "死亡")
rows = [["回合", "開局不動", "A max_x", "A 結果", "B15 max_x", "B15 結果"]]
cc = {}
for i, (ra, rb) in enumerate(zip(ea, eb), 1):
    rows.append([ra["episode"], ra["initial_noops"], ra["max_x"], _end(ra), rb["max_x"], _end(rb)])
    cc[(i, 5)] = GOOD if rb["clear"] == "1" else BAD
rows.append(["合計", "", "平均 271.8", "0/10", "平均 3120.1", "9/10"])
cc.update({(11, j): DARK for j in range(6)})
table(s, 0.6, 1.4, 7.6, rows, [0.9, 1.1, 1.3, 1.1, 1.5, 1.2], size=14, head_size=14, row_h=0.43, color_cells=cc, bold_rows=(11,))
boxed(s, 0.6, 6.58, 7.6, 0.36, "種子 1000+i、先不動 i 格、greedy、上限 5,000 格畫面", size=12, fit=True)
card(s, 8.5, 1.4, 4.2, 2.6, "A 版", ["7 回合在第一根水管前撞怪", "3 回合頂著水管到 5,000 格超時", "mean_max_x 271.8",
                                   "路線重複：第 4～6、8～10 回合各自結果完全相同"], head_color=A_BLUE, size=13)
card(s, 8.5, 4.15, 4.2, 2.75, "B15", ["9 回合通關（約 1,160 格畫面）", "第 1 回合在終點前 x = 2752 撞怪", "mean_max_x 3120.1",
                                    "路線重複：9 次通關都是 289～297 個決策，分數幾乎相同"], head_color=B_ORANGE, size=13)

# 16 影片對照
s = new("這兩段是用交出的權重、跑 eval.py 錄下的測試畫面。左邊 A 第 1 回合，右邊 B15 第 2 回合。"
        "左上角標了版本、回合和目前的 x。【錄影時：播放兩段，指出 A 在哪裡停住、B15 怎麼過坑】")
title(s, "④ 測試片段：同一套 eval，A 第 1 回合 vs B15 第 2 回合", "點影片播放；檔案在 report_assets/clips/")
pa, pb = poster(CLIP / "A_ep1.mp4", 150), poster(CLIP / "B15_ep2.mp4", 400)
movie(s, CLIP / "A_ep1.mp4", pa, 0.6, 1.65, 5.95, 4.6)
movie(s, CLIP / "B15_ep2.mp4", pb, 6.75, 1.65, 5.95, 4.6)
boxed(s, 0.6, 6.33, 5.95, 0.45, "A ep1：種子 1000，x 最遠 187，撞怪", size=14, color=WHITE, fill=A_BLUE, align=PP_ALIGN.CENTER, bold=True)
boxed(s, 6.75, 6.33, 5.95, 0.45, "B15 ep2：種子 1001，通關（1,155 格畫面）", size=14, color=WHITE, fill=B_ORANGE, align=PP_ALIGN.CENTER, bold=True)

# 17 30 回合（原生圖表）
s = new("10 回合的樣本很小，所以我另外用 30 個開局測試，開局等 0 到 29 格，前 10 個就是正式測試。這只是輔助數字，不取代正式成績。"
        "可以看到 B15 在正式 10 回合是 90%，但 30 回合只有 " + aux_clear("B15") + "；B14 和 B10 的兩個數字比較接近。"
        "原因是 NES 遊戲是決定性的，開局等幾格會改變敵人的位置，B15 在這 10 個開局剛好比較有利。"
        "依照事先定好的規則，正式成績最好的是 B15，但最穩定的單一改動是 B14 的失敗點重來。")
title(s, "④ 變異：30 個開局的輔助測試", "開局等 0～29 格各一回合（前 10 回合 = 正式 eval）；輔助數字，不取代正式成績")
vs = ["A", "B3", "B5", "B6", "B8", "B10", "B12", "B13", "B14", "B15"]
cd = CategoryChartData()
cd.categories = vs
cd.add_series("正式 10 回合通關率", [official[v][0] / 10 for v in vs])
cd.add_series("30 回合通關率（輔助）",
              [(sum(int(r["clear"]) for r in aux[v]) / 30) if v in aux else 0 for v in vs])
rect(s, 0.6, 1.6, 8.4, 5.2, DARK)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.6), Inches(8.4), Inches(5.2), cd)
ch = gf.chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(13)
ch.legend.font.name = FONT
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 1.0, 0
va.tick_labels.number_format = "0%"
va.tick_labels.number_format_is_linked = False
va.tick_labels.font.size = Pt(12)
va.major_gridlines.format.line.color.rgb = RGBColor(0x2F, 0x5F, 0x60)
ch.font.color.rgb = WHITE
va.format.line.fill.background()
ch.category_axis.tick_labels.font.size = Pt(13)
ch.category_axis.tick_labels.font.name = FONT
plot = ch.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = "0%"
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(11)
for ser, col in zip(plot.series, (RGBColor(0xFF, 0xB0, 0x7A), RGBColor(0x9C, 0xC9, 0xC9))):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
card(s, 9.25, 1.6, 3.45, 5.2, "怎麼解讀",
     ["B15：正式 9/10，另外 20 個開局只過 2 次", "B14、B10：兩個數字接近，較穩",
      "NES 是決定性的：開局等幾格 → 敵人位置不同", "正式最佳 = B15（依事先的規則）",
      "最穩的單一改動 = 失敗點重來（B14）"], size=14)

# 18 失敗分析
s = new("接著分析最終版還剩下的失敗：B15 正式第 1 回合。Mario 從水管上起跳，落地後立刻再跳去頂問號磚，"
        "頂到磚之後往下掉，剛好落在兩隻 Goomba 上，死在 x=2752，離旗子只差 400。"
        "在 30 回合裡，B15 的 19 次死亡有 13 次都在 x≈2752 這裡，另外 6 次在 x≈1818。"
        "這表示它學到一條全速的固定路線，敵人的時間點對上就通關，對不上就撞上去，還不太會看敵人調整跳的時機。"
        "【錄影時：播放這段影片，在第 3、4 張停格說明】")
title(s, "④ 失敗分析：B15 第 1 回合，終點前撞上 Goomba", "影片：report_assets/clips/B15_ep1.mp4（950 格畫面）")
image(s, FIG / "failure_B15_ep1.png", 0.6, 1.5, 12.1, 2.95, frame=True)
pb1 = poster(CLIP / "B15_ep1.mp4", 935)
movie(s, CLIP / "B15_ep1.mp4", pb1, 0.6, 4.6, 3.3, 2.3)
card(s, 4.15, 4.6, 8.55, 2.3, "原因與證據",
     ["頂完問號磚往下掉，落點正好是 Goomba；沒有等敵人走過再跳",
      "30 回合中 B15 的 19 次死亡：x≈2752 有 13 次、x≈1818 有 6 次",
      "像是背了一條全速路線：敵人時間點對上就通關，對不上就撞"], size=14)

# 19 下一步
s = new("根據這次的失敗，下一個可以測試的改法有三個。"
        "第一，針對終點前這一段加強練習：失敗點重來目前從整個池子隨機抽，可以提高 x≈2700 附近存檔的比例。"
        "第二，讓評估更穩：正式規則不能改，但可以在報告裡固定附上 30 回合的輔助數字。"
        "第三，多跑幾個種子，看 B14 和 B15 的差距是不是穩定存在。")
title(s, "④ 下一步可以測試的改法")
for i, (h, b) in enumerate([
        ("1 針對 x≈2752 加強", ["失敗點重來的池子中，提高終點前存檔的抽樣比例", "預期：x≈2752 的撞怪減少，30 回合通關上升"]),
        ("2 讓模型看到敵人的時間點", ["訓練時開局隨機等待的範圍加大（0～30 → 0～60）", "預期：不同敵人相位下都能過，30 回合與正式更一致"]),
        ("3 多種子重複", ["B14、B15 各用 3 個訓練種子重跑", "預期：確認「失敗點重來」與「EMA」的效果是否穩定"])]):
    card(s, 0.6 + i * 4.1, 1.6, 3.85, 3.4, h, b, size=15)
boxed(s, 0.6, 5.3, 12.1, 0.5, "每一項都只改一個設定，測試規則與 10 組開局不變。", size=14, fit=True)

# 20 可重現
s = new("最後是可重現性。所有程式、紀錄和權重都在 ZIP 裡，README 有安裝和重跑的指令。"
        "最終權重是 B_version/runs/B15/model.pt，用 eval.py 就能重現 9/10。"
        "協作案例可以用 b6_jump_check.py 或 test_b.py --env 重跑。謝謝大家。")
title(s, "可重現：權重、紀錄與重跑指令")
rows = [["項目", "路徑 / 指令"],
        ["最終權重", "A_version/runs/A/model.pt　　B_version/runs/B15/model.pt"],
        ["訓練紀錄", "runs/<版本>/train.csv"],
        ["逐回合 / 彙總", "runs/<版本>/eval_episodes.csv、eval_summary.csv"],
        ["重跑測試", "cd B_version　python eval.py --checkpoint runs/B15/model.pt"],
        ["獎勵規則檢查", "cd A_version　python check_reward.py --replay --expect-coin 0.25"],
        ["協作案例檢查", "cd B_version　python ../report_assets/scripts/b6_jump_check.py"],
        ["完整實驗紀錄", "README.md、experiments.md"]]
table(s, 0.6, 1.6, 12.1, rows, [2.2, 9.9], size=14, head_size=15, row_h=0.55)
todo(s, 0.6, 6.15, 12.1, 0.7, "【影片連結：上傳 Google 雲端後貼在 README.md 第 6 行】")

# 22 A 版的問題
s = new("先看基準版 A 的問題。A 照起始程式：DQN、只看當下 1 張灰階畫面、ε 固定 0.3，只改 reward.py。"
        "正式 10 回合一次都沒通關：7 回合在第一、二隻 Goomba 附近撞死，x 只有 186 到 284；另外 3 回合頂著水管不動，直到 5,000 格超時。"
        "訓練曲線也一直停在 x 小於 900。"
        "我判斷原因有幾個：只看 1 張畫面看不出 Goomba 往哪走、走多快；每格畫面都重新決策，加上 ε 固定 0.3，跳躍常常按不滿、訓練到最後還在亂按；"
        "回放只有 1 萬筆、學習率很小，學得慢；測試時同樣畫面就輸出同樣動作，所以會頂著水管一直不動。")
title(s, "② A 版的問題：0/10，停在第一根水管附近", "A ep1：種子 1000，x 最遠 187，撞上 Goomba")
pa1 = poster(CLIP / "A_ep1.mp4", 150)
movie(s, CLIP / "A_ep1.mp4", pa1, 0.6, 1.6, 4.6, 4.3)
card(s, 5.45, 1.55, 3.45, 2.45, "A 版設定（起始程式）",
     ["DQN，1×84×84 單張灰階", "每格畫面決策 1 次", "ε 固定 0.3；回放 1 萬；lr 1e-5", "reward.py 10 條規則"], head_color=A_BLUE, size=12)
card(s, 9.1, 1.55, 3.6, 2.45, "測試結果",
     ["7 回合撞 Goomba 死亡（x 186～284）", "3 回合頂著水管到超時（x = 435）", "mean_max_x 271.8，通關 0/10"], head_color=BAD, size=12)
card(s, 5.45, 4.15, 7.25, 2.75, "我判斷的原因",
     ["只看 1 張畫面：看不出 Goomba 往哪走、多快 → 來不及跳", "每格都重新決策、ε 固定 0.3：跳躍按不滿，訓練到最後還在亂按",
      "回放小、學習率小：學得慢，100 萬步仍停在 x < 900", "同畫面同動作：頂著水管不動，直到 5,000 格超時"], size=12)

# 23 改善方法
s = new("針對這些問題，我的改善方向是這樣對應的，每個方向都先寫下預期會改善的行為，再做成一個 B 版本來驗證。"
        "看不出敵人動向，就堆疊 4 張畫面；學不到起跳時機，就換成 Double DQN、3-step 這些比較穩的演算法；"
        "會卡住發呆，就把卡住當成死亡、卡住時多探索；選跳卻跳不起來，就是後面要講的 Coding Agent 協作案例；"
        "最後是避免背路線、多練容易死的地方。")
title(s, "② 改善方法：每個問題對應一個改法", "先寫下預期效果，再用一個 B 版本驗證（每版只改一類）")
rows = [["A 的問題", "改法", "版本", "預期效果"],
        ["看不出敵人動向", "跳幀 4 + 堆疊 4 張畫面", "B1", "提早閃避移動的敵人"],
        ["學得慢、學不到起跳時機", "大回放、ε 遞減、Double / Dueling / 3-step", "B2～B4", "死亡懲罰傳得快，學會起跳時機"],
        ["頂著障礙發呆到超時", "卡住 = 死亡；卡住時提高探索", "B5、B7", "不再發呆，試出新動作"],
        ["選跳卻跳不起來", "跳鍵自動放開（Coding Agent 協作）", "B6", "選跳就真的會跳"],
        ["背路線，敵人時間點一變就死", "訓練開局隨機等待", "B8、B10", "見過不同敵人時間點"],
        ["特定位置常死、權重不穩", "失敗點重來、EMA 權重、長跑設定", "B12～B15", "多練容易死的地方，表現較穩"]]
table(s, 0.6, 1.65, 12.1, rows, [3.1, 4.2, 1.4, 3.4], size=14, head_size=15, row_h=0.68,
      color_cells={(4, j): B_ORANGE for j in range(4)})

# ---- 依講解節奏重排 ----
ORDER = [1, 3, 4, 5, 6, 22, 23, 7, 8, 9, 10, 11, 12, 13, 14, 19, 15, 16, 17, 18, 2, 20, 21]
assert sorted(ORDER) == list(range(1, len(prs.slides) + 1))
lst = prs.slides._sldIdLst
ids = list(lst)
for el in ids:
    lst.remove(el)
for k in ORDER:
    lst.append(ids[k - 1])
import re as _re
for n, sl in enumerate(prs.slides, 1):
    seg = "【1 解說實驗設計】" if n <= 11 else "【2 解說一次協作】" if n <= 15 else "【3 播放測試片段】" if n <= 22 else "【結尾】"
    tf = sl.notes_slide.notes_text_frame
    tf.text = _re.sub(r"^【[^】]*】", seg, tf.text)
    for sh in sl.shapes:  # 頁碼
        if sh.has_text_frame and abs(sh.left - Inches(11.9)) < 1000 and abs(sh.top - Inches(7.02)) < 1000:
            sh.text_frame.paragraphs[0].runs[0].text = str(n)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
