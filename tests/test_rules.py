import unittest

import pandas as pd

from rules import apply_rules, apply_rules_frame, check_rules


class RuleTests(unittest.TestCase):
    def test_r1_and_no_rule(self):
        row = {"main_temp": 76, "backup_temp": 58, "load": .55}
        self.assertTrue(check_rules(row)["R1"]["triggered"])
        self.assertEqual(apply_rules(row, "normal"), ("sensor_drift", "R1"))
        self.assertEqual(apply_rules({"main_temp": 60, "backup_temp": 59, "load": .5}, "normal"), ("normal", None))

    def test_r2_and_frame_match(self):
        df = pd.DataFrame([{"main_temp": 92, "backup_temp": 91, "load": .88}])
        self.assertEqual(apply_rules_frame(df, ["normal"]).iloc[0], "overheat")
        self.assertEqual(apply_rules(df.iloc[0], "normal")[0], "overheat")

    def test_rule_precedence_and_thresholds(self):
        # R1 conditions and R2 conditions are mutually exclusive at thresholds.
        self.assertEqual(apply_rules({"main_temp": 85, "backup_temp": 85, "load": .75}, "normal"), ("overheat", "R2"))


if __name__ == "__main__":
    unittest.main()
