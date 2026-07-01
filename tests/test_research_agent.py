import unittest

from app.services.research_agent import _parse_router_classification


class TestRouterClassification(unittest.TestCase):
    def test_parse_medical_outputs(self):
        # Router tra ve medical dung format thi phai cho phep di research.
        self.assertTrue(_parse_router_classification("medical"))
        self.assertTrue(_parse_router_classification("Medical"))
        self.assertTrue(_parse_router_classification("This is medical."))

    def test_parse_non_medical_outputs(self):
        # Model nho co the viet non_medical theo nhieu kieu khac nhau.
        self.assertFalse(_parse_router_classification("non_medical"))
        self.assertFalse(_parse_router_classification("non-medical"))
        self.assertFalse(_parse_router_classification("non medical"))
        self.assertFalse(_parse_router_classification("This is non-medical."))

    def test_parse_unclear_outputs_fail_closed(self):
        # Output khong ro rang thi fail-closed: khong coi la cau hoi y te.
        self.assertFalse(_parse_router_classification(""))
        self.assertFalse(_parse_router_classification("not sure"))
        self.assertFalse(_parse_router_classification("I cannot classify this"))


if __name__ == "__main__":
    unittest.main()
