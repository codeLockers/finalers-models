# -*- coding: utf-8 -*-
"""record_create 数据完整性检查：标签纯净、与留出集零重叠、核心说法已覆盖。"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD_TRAIN = ROOT / "data" / "labeling" / "record_data.txt"
RECORD_PROBE = ROOT / "data" / "probe" / "record_data.txt"
UNKNOWN_TRAIN = ROOT / "data" / "labeling" / "unknown_data.txt"
UNKNOWN_PROBE = ROOT / "data" / "probe" / "unknown_data.txt"
LABEL = "__label__record_create"
OTHER_METRICS = ("体脂", "身高", "腰围", "血压", "血糖", "心率", "体温", "步数", "睡眠", "饮水", "喝水", "运动", "卡路里", "饮食", "健身", "体测")


def read_lines(path: Path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def text_of(line: str) -> str:
    return re.sub(r"^(?:__label__\S+\s+)+", "", line).strip()


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).strip("。！？!?，,；;：:")


class RecordIntentDataTests(unittest.TestCase):
    def test_record_files_contain_only_record_create_samples(self):
        for path in (RECORD_TRAIN, RECORD_PROBE):
            lines = read_lines(path)
            self.assertGreaterEqual(len(lines), 50, path)
            for line in lines:
                self.assertTrue(line.startswith(LABEL + " "), line)
                self.assertTrue(text_of(line), line)

    def test_core_record_phrasings_are_trained(self):
        texts = {normalize(text_of(line)) for line in read_lines(RECORD_TRAIN)}
        for phrase in ("记录体重100公斤", "记录今天的日报"):
            self.assertIn(normalize(phrase), texts)

    def test_record_scope_is_daily_report_or_weight_only(self):
        for path in (RECORD_TRAIN, RECORD_PROBE):
            for line in read_lines(path):
                text = text_of(line)
                if "日报" in text:
                    continue
                self.assertIn("体重", text, line)
                for metric in OTHER_METRICS:
                    self.assertNotIn(metric, text, line)

    def test_generic_record_requests_fall_back_to_unknown(self):
        unknown = {normalize(text_of(line)) for line in read_lines(UNKNOWN_TRAIN)}
        record = {normalize(text_of(line)) for line in read_lines(RECORD_TRAIN)}
        for phrase in ("记一下张三的电话", "记录一下血压120/80", "记录今天的会议纪要"):
            self.assertIn(normalize(phrase), unknown)
            self.assertNotIn(normalize(phrase), record)

    def test_record_probe_does_not_overlap_training(self):
        train = {normalize(text_of(line)) for line in read_lines(RECORD_TRAIN)}
        probe = {normalize(text_of(line)) for line in read_lines(RECORD_PROBE)}
        self.assertFalse(train & probe)

    def test_record_samples_do_not_contain_money_amounts(self):
        money = re.compile(r"[0-9零一二三四五六七八九十百千万]+(?:元|块|毛|角|￥|¥)")
        for line in read_lines(RECORD_TRAIN):
            self.assertIsNone(money.search(text_of(line)), line)


if __name__ == "__main__":
    unittest.main()
