"""從 B15_ep1.mp4 取死亡前 4 張畫面，做成失敗分析圖。在 report_assets 內執行。"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
cap = cv2.VideoCapture("clips/B15_ep1.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
sel = [(905, "① 從水管上起跳（x≈2610）"), (920, "② 還在空中，前方出現 Goomba"),
       (935, "③ 落地後立刻再跳，衝向問號磚"), (950, "④ 頂到磚塊後下墜，撞上 Goomba（x=2752）")]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), dpi=160)
for ax, (i, t) in zip(axes, sel):
    ax.imshow(frames[i][170:480, 60:512])
    ax.set_title(t, fontsize=13, color="white", loc="left", bbox=dict(boxstyle="round,pad=0.35", fc="#111827", ec="none"))
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle(f"B15 正式 eval 第 1 回合（種子 1000、開局不動 0 格），共 {len(frames) - 1} 格畫面；影片 clips/B15_ep1.mp4",
             fontsize=12, color="#1f2937", y=0.03, va="bottom", bbox=dict(boxstyle="round,pad=0.4", fc="#e5eef0", ec="none"))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig("figures/failure_B15_ep1.png")
print("saved")
