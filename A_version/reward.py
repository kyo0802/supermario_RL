"""方案一的獎勵規則。A 版保留金幣規則，再自行設計 9 項（共 10 項）。

注意：gym-super-mario-bros 9.1.0 的原始獎勵本身已包含
  前進新紀錄（每像素 +1，單步超過 5 視為傳送給 0）、時間流逝、score/100、
  金幣 ×5、powerup 升降 ±5、通關 +50、死亡 -25。
下列規則是在原始獎勵之上的「加強或補強」，custom_reward 只加一次原始獎勵。
"""

from math import isfinite

# ---- 可調整的分值（規則表請依此填寫） ----
# A 版每枚金幣加 0.25 分。若採用簡報第 15 頁的 B 版示例，只在 B 版改成 0.50。
COIN_VALUE = 0.25
PROGRESS_RATE = 0.10        # 規則 2：破紀錄每像素加分
SPRINT_RATE = 0.40          # 規則 2：衝刺（單步 dx >= SPRINT_DX）時每像素加分
SPRINT_DX = 3               # 實測：無跳幀，走路每步 dx <= 2，按住 B 衝刺為 3
PROGRESS_CAP = 15           # 規則 2：單步最多計 15 像素，防止位置暴增（SIMPLE_MOVEMENT 沒有「下」，實際上進不了水管，此為保險）
CLEAR_BONUS = 100.0         # 規則 3：通關
DEATH_PENALTY = -25.0       # 規則 4：死亡
STALL_PENALTY = -0.10       # 規則 5：本步沒有往右
POWERUP_BONUS = 2.0         # 規則 6：每升一級（原始已有 +5 與分數 +10）
DAMAGE_PENALTY = -16.0      # 規則 7：受傷降級（加原始 -5 共 -21，比吃蘑菇 +17 痛）
LAG_DISTANCE = 48           # 規則 8：允許退後 3 格（48 像素）助跑
LAG_PENALTY = -0.05         # 規則 8：落後超過 LAG_DISTANCE 時每步扣分
# 規則 9：障礙對岸座標（2026-12-15 實測：水管前被擋住的 x 為 434、594、722、898，
# 坑洞起跳失敗的 x 約 1100～1113、1380～1410；第三個坑依地圖推算）
MILESTONES = (490, 650, 780, 955, 1150, 1440, 2500)
MILESTONE_BONUS = 15.0
PIT_Y = 60                  # 規則 10：地面 y_pos = 79，掉坑時 y 一路下降，實測穿越 60 後約 12 格畫面才判死
PIT_PENALTY = -20.0


def _dying(info):
    return bool(info.get("is_dying", False) or info.get("is_dead", False))


def coin_bonus(prev_info, info):
    """規則 1。只獎勵這一步新取得的金幣。"""
    old = prev_info.get("coins")
    if old is None:
        return 0.0
    # 比較動作前後的計數，避免同一枚金幣在後續步驟重複加分。
    # 若換命或計數器重設使金幣數下降，本規則不扣分。
    gain = max(0, int(info["coins"]) - int(old))
    return COIN_VALUE * gain


def progress_bonus(prev_info, info):
    """規則 2 破紀錄前進（含衝刺加成）。
    觸發：x_pos 超過動作前的本回合最遠位置 x_pos_max。
    分值：+0.10 × 新增距離；單步 dx >= 3 時改為 +0.40 × 新增距離；新增距離最多計 15。
    """
    gain = int(info["x_pos"]) - int(prev_info["x_pos_max"])
    if gain <= 0:
        return 0.0
    gain = min(gain, PROGRESS_CAP)
    dx = int(info["x_pos"]) - int(prev_info["x_pos"])
    rate = SPRINT_RATE if dx >= SPRINT_DX else PROGRESS_RATE
    return rate * gain


def clear_bonus(prev_info, info):
    """規則 3 通關大獎。觸發：flag_get 由 False 變 True。分值：+100。"""
    if info["flag_get"] and not prev_info["flag_get"]:
        return CLEAR_BONUS
    return 0.0


def death_penalty(prev_info, info):
    """規則 4 死亡懲罰。觸發：is_dying 或 is_dead 由 False 變 True（撞怪、掉坑、時間用完）。分值：-25。"""
    if _dying(info) and not _dying(prev_info):
        return DEATH_PENALTY
    return 0.0


def stall_penalty(prev_info, info):
    """規則 5 停滯懲罰。觸發：x_pos 沒有增加，且未死亡、未通關。分值：-0.1。"""
    if _dying(info) or info["flag_get"]:
        return 0.0
    if int(info["x_pos"]) <= int(prev_info["x_pos"]):
        return STALL_PENALTY
    return 0.0


def powerup_bonus(prev_info, info):
    """規則 6 吃蘑菇或火之花。觸發：powerup_level 增加。分值：每升一級 +2。"""
    gain = int(info["powerup_level"]) - int(prev_info["powerup_level"])
    if gain > 0:
        return POWERUP_BONUS * gain
    return 0.0


def damage_penalty(prev_info, info):
    """規則 7 受傷降級。觸發：powerup_level 減少且未死亡。分值：-16。"""
    if _dying(info):
        return 0.0
    if int(info["powerup_level"]) < int(prev_info["powerup_level"]):
        return DAMAGE_PENALTY
    return 0.0


def lag_penalty(prev_info, info):
    """規則 8 落後懲罰。觸發：x_pos 落後動作前的最遠位置超過 48 像素，且未死亡。分值：每步 -0.05。"""
    if _dying(info):
        return 0.0
    if int(info["x_pos"]) < int(prev_info["x_pos_max"]) - LAG_DISTANCE:
        return LAG_PENALTY
    return 0.0


def milestone_bonus(prev_info, info):
    """規則 9 障礙里程碑。觸發：本回合最遠位置第一次越過某個障礙對岸座標 P。分值：每個 +15。"""
    before, after = int(prev_info["x_pos_max"]), int(info["x_pos_max"])
    passed = sum(1 for point in MILESTONES if before < point <= after)
    return MILESTONE_BONUS * passed


def pit_penalty(prev_info, info):
    """規則 10 掉坑預警。觸發：y_pos 由 >= 60 往下穿越到 < 60（只有掉進坑才會低於地面 79）。分值：-20。"""
    if int(prev_info["y_pos"]) >= PIT_Y > int(info["y_pos"]):
        return PIT_PENALTY
    return 0.0


# 新增或重新命名函式時，同步更新這份清單和 check_reward.py 的案例。
RULES = (coin_bonus, progress_bonus, clear_bonus, death_penalty,
         stall_penalty, powerup_bonus, damage_penalty, lag_penalty,
         milestone_bonus, pit_penalty)


def reward_terms(prev_info, info):
    """列出本步各項規則的增減量，方便逐項測試。"""
    terms = {}
    for rule in RULES:
        name = rule.__name__
        if name in terms:
            raise ValueError(f"RULES 重複列出 {name}，請檢查規則清單。")
        value = rule(prev_info, info)
        if value is NotImplemented:
            continue  # 保留起始程式的試跑能力，空白範本不計入已實作規則。
        if value is None:
            raise ValueError(f"{name} 沒有回傳數值。未觸發時也要 return 0.0。")
        if not isfinite(value):
            raise ValueError(f"{name} 回傳了無效的分值 {value}。")
        terms[name] = float(value)
    return terms


def custom_reward(env_reward, prev_info, info):
    """run.py 在每個環境步呼叫一次。同一步觸發多項規則時，加總所有增減量。"""
    terms = reward_terms(prev_info, info)
    return float(env_reward) + sum(terms.values())
