"""用可手算的案例檢查獎勵。預設只需 Python，使用 --replay 才需要安裝訓練套件。"""

import argparse
from math import isclose, isfinite

from reward import COIN_VALUE, RULES, custom_reward, reward_terms


# 這是手動建立的測試資料。若你的規則使用其他欄位，可參考 python utils.py 的輸出補齊。
# 只要在各案例寫出與這份資料不同的值即可。
BASE_INFO = {
    "coins": 2, "x_pos": 40, "x_pos_max": 40, "y_pos": 79,
    "score": 0, "time": 400, "life": 2, "status": "small",
    "flag_get": False, "is_dead": False, "is_dying": False, "powerup_level": 0,
}


def test_cases(coin):
    """每筆依序填入案例名稱、動作前的變動欄位、動作後的變動欄位、原始獎勵、各項預期增減值。"""
    # 先依成果簡報中的規則手算預期值。未列在最後一欄的規則，預期增減值為 0。
    # 若你新增的規則也會在以下案例觸發，請依設計更新測試資料或預期值。
    S = -0.1  # stall_penalty：x_pos 沒有增加時扣 0.1（BASE_INFO 的 x_pos 前後相同時會觸發）
    return [
        # ---- 規則 1 金幣（x_pos 不變，所以同時觸發停滯 -0.1）----
        ("取得一枚金幣", {"coins": 2}, {"coins": 3}, 1.0, {"coin_bonus": coin, "stall_penalty": S}),
        ("金幣數不變",   {"coins": 3}, {"coins": 3}, 1.0, {"stall_penalty": S}),
        ("金幣數減少",   {"coins": 3}, {"coins": 0}, 0.0, {"stall_penalty": S}),
        ("取得兩枚金幣", {"coins": 2}, {"coins": 4}, -1.0, {"coin_bonus": 2 * coin, "stall_penalty": S}),

        # ---- 規則 2 破紀錄前進 ----
        ("走路破紀錄 +2 像素", {"x_pos": 40, "x_pos_max": 40}, {"x_pos": 42, "x_pos_max": 42}, 2.0,
         {"progress_bonus": 0.1 * 2}),
        ("衝刺破紀錄 +3 像素", {"x_pos": 40, "x_pos_max": 40}, {"x_pos": 43, "x_pos_max": 43}, 3.0,
         {"progress_bonus": 0.4 * 3}),
        ("退後後往回走，未超過最遠點", {"x_pos": 30, "x_pos_max": 40}, {"x_pos": 32, "x_pos_max": 40}, 0.0, {}),
        ("走回來剛好超過最遠點 1 像素", {"x_pos": 39, "x_pos_max": 40}, {"x_pos": 41, "x_pos_max": 41}, 1.0,
         {"progress_bonus": 0.1 * 1}),
        ("位置暴增（理論上的傳送），最多計 15 像素", {"x_pos": 240, "x_pos_max": 912}, {"x_pos": 2616, "x_pos_max": 2616}, 0.0,
         {"progress_bonus": 0.4 * 15, "milestone_bonus": 4 * 15.0}),

        # ---- 規則 3 通關 ----
        ("碰到旗子", {"x_pos": 3160, "x_pos_max": 3160}, {"x_pos": 3161, "x_pos_max": 3161, "flag_get": True}, 51.0,
         {"clear_bonus": 100.0, "progress_bonus": 0.1}),
        ("已通關後持續回報 flag_get", {"flag_get": True}, {"flag_get": True}, 0.0, {}),

        # ---- 規則 4 死亡 ----
        ("撞怪開始死亡", {}, {"is_dying": True}, -25.0, {"death_penalty": -25.0}),
        ("死亡動畫持續中不重複扣", {"is_dying": True}, {"is_dying": True}, 0.0, {}),
        ("直接進入 is_dead", {}, {"is_dead": True}, -25.0, {"death_penalty": -25.0}),

        # ---- 規則 5 停滯 ----
        ("往右 1 像素不扣", {"x_pos": 50, "x_pos_max": 60}, {"x_pos": 51, "x_pos_max": 60}, 1.0, {}),
        ("往左退扣分", {"x_pos": 50, "x_pos_max": 60}, {"x_pos": 48, "x_pos_max": 60}, 0.0, {"stall_penalty": S}),
        ("頂著水管不動扣分", {"x_pos": 60, "x_pos_max": 60}, {"x_pos": 60, "x_pos_max": 60}, 0.0, {"stall_penalty": S}),

        # ---- 規則 6 吃蘑菇 / 規則 7 受傷 ----
        ("吃蘑菇 0→1", {"powerup_level": 0}, {"powerup_level": 1}, 5.0, {"powerup_bonus": 2.0, "stall_penalty": S}),
        ("吃火之花 1→2", {"powerup_level": 1}, {"powerup_level": 2}, 5.0, {"powerup_bonus": 2.0, "stall_penalty": S}),
        ("被撞降級 1→0", {"powerup_level": 1}, {"powerup_level": 0}, -5.0, {"damage_penalty": -16.0, "stall_penalty": S}),
        ("等級不變", {"powerup_level": 1}, {"powerup_level": 1}, 0.0, {"stall_penalty": S}),
        ("小瑪利歐死亡不另扣降級", {"powerup_level": 0}, {"powerup_level": 0, "is_dying": True}, -25.0,
         {"death_penalty": -25.0}),

        # ---- 規則 8 落後 ----
        ("退後 48 像素內不扣（助跑）", {"x_pos": 100, "x_pos_max": 100}, {"x_pos": 52, "x_pos_max": 100}, 0.0,
         {"stall_penalty": S}),
        ("落後超過 48 像素扣分", {"x_pos": 52, "x_pos_max": 100}, {"x_pos": 51, "x_pos_max": 100}, 0.0,
         {"stall_penalty": S, "lag_penalty": -0.05}),
        ("落後但往右走仍扣落後", {"x_pos": 40, "x_pos_max": 100}, {"x_pos": 41, "x_pos_max": 100}, 1.0,
         {"lag_penalty": -0.05}),

        # ---- 規則 9 里程碑 ----
        ("越過第一根水管對岸 490", {"x_pos": 489, "x_pos_max": 489}, {"x_pos": 491, "x_pos_max": 491}, 2.0,
         {"progress_bonus": 0.1 * 2, "milestone_bonus": 15.0}),
        ("剛好踩在 490 也算", {"x_pos": 488, "x_pos_max": 488}, {"x_pos": 490, "x_pos_max": 490}, 2.0,
         {"progress_bonus": 0.1 * 2, "milestone_bonus": 15.0}),
        ("已越過的點不重複給", {"x_pos": 470, "x_pos_max": 500}, {"x_pos": 492, "x_pos_max": 500}, 0.0, {}),

        # ---- 規則 10 掉坑 ----
        ("往下穿越 y=60", {"x_pos": 1110, "x_pos_max": 1110, "y_pos": 63}, {"x_pos": 1110, "x_pos_max": 1110, "y_pos": 57}, 0.0,
         {"stall_penalty": S, "pit_penalty": -20.0}),
        ("已在 60 以下繼續掉不重複扣", {"x_pos": 1110, "x_pos_max": 1110, "y_pos": 57}, {"x_pos": 1110, "x_pos_max": 1110, "y_pos": 42}, 0.0,
         {"stall_penalty": S}),
        ("跳躍落地回到 79 不扣", {"x_pos": 300, "x_pos_max": 300, "y_pos": 100}, {"x_pos": 302, "x_pos_max": 302, "y_pos": 79}, 2.0,
         {"progress_bonus": 0.1 * 2}),
        ("掉出畫面判死（y 繞回 253）只扣死亡", {"x_pos": 1110, "x_pos_max": 1110, "y_pos": 3}, {"x_pos": 1110, "x_pos_max": 1110, "y_pos": 253, "is_dying": True}, -25.0,
         {"death_penalty": -25.0}),

        # ---- 多項同時觸發 ----
        ("衝刺破紀錄同時吃金幣", {"x_pos": 100, "x_pos_max": 100, "coins": 2},
         {"x_pos": 103, "x_pos_max": 103, "coins": 3}, 8.0,
         {"progress_bonus": 0.4 * 3, "coin_bonus": coin}),
    ]


def compare(label, actual, expected):
    # 浮點數加總可能有微小誤差。超過容許範圍時，列出預期值與實測值。
    if not isfinite(actual) or not isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-8):
        raise ValueError(f"{label} 預期 {expected:g}，實測 {actual:g}")


def check_case(case, memory):
    name, before, after, raw, expected = case
    prev_info = {**BASE_INFO, **before}
    info = {**BASE_INFO, **after}
    terms = reward_terms(prev_info, info)

    # 分項測試可抓出兩項錯誤恰好互相抵銷的情形。
    for key in expected:
        if key not in terms:
            raise ValueError(f"{key} 沒有回傳分值，請核對函式名稱、RULES 清單與實作。")
    for key, delta in terms.items():
        compare(key, delta, expected.get(key, 0.0))

    # 從測試規格算出正確答案，並與訓練實際呼叫的 custom_reward 比較。
    expected_total = raw + sum(expected.values())
    actual_total = custom_reward(raw, prev_info, info)
    compare("自訂獎勵總和", actual_total, expected_total)

    if memory is not None:
        # 只查驗經驗中的 reward 欄位，無須建立影像或更新網路。
        for mode, value, target in [("base", raw, raw), ("custom", actual_total, expected_total)]:
            memory.push(None, 0, value, None, False)
            compare(f"{mode} 存入的獎勵", memory.memory[-1][2], target)

    print(f"[通過] {name}　原始 {raw:g}，預期 {expected_total:g}，實測 {actual_total:g}")
    return terms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-coin", type=float, default=COIN_VALUE,
                        help="以指定的每枚金幣分值驗證程式。省略時採用 reward.py 的 COIN_VALUE。")
    parser.add_argument("--replay", action="store_true", help="檢查寫入 ReplayMemory 的獎勵")
    args = parser.parse_args()
    if not isfinite(args.expect_coin):
        parser.error("--expect-coin 須為有限數值。")

    memory = None
    if args.replay:
        from DQN import ReplayMemory
        memory = ReplayMemory(2)

    print(f"每枚金幣的預期加分 {args.expect_coin:g}，程式設定 {COIN_VALUE:g}")
    failures = 0
    active, triggered = set(), set()
    cases = test_cases(args.expect_coin)
    for case in cases:
        try:
            terms = check_case(case, memory)
            active.update(terms)
            triggered.update(key for key, value in terms.items() if value != 0)
        except KeyError as exc:
            failures += 1
            print(f"[失敗] {case[0]}　缺少欄位 {exc}。請核對欄位名稱，並補齊 BASE_INFO 或此案例。")
        except (ValueError, TypeError) as exc:
            failures += 1
            print(f"[失敗] {case[0]}　{exc}")

    if failures:
        raise SystemExit(f"{failures} 個案例失敗。請對照設計規格檢查輸入、預期值與程式。")
    if not cases:
        raise SystemExit("尚未提供任何測試案例。")

    if memory is not None:
        print("[通過] base 與 custom 寫入 ReplayMemory 的獎勵符合預期。")
    skipped = [rule.__name__ for rule in RULES if rule.__name__ not in active]
    if skipped:
        print("尚未實作或未回傳分值的範本：" + "、".join(skipped))
    if active - triggered:
        print("尚無非零測試結果的規則：" + "、".join(sorted(active - triggered)))
    print(f"{len(cases)} 個案例通過。請另核對 A 版是否已實作至少 7 項不同規則，並逐項填寫成果簡報。")


if __name__ == "__main__":
    main()
