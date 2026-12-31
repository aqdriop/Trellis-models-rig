"""Regresiones estructurales del MHA limitado que reemplaza FlashAttention en T4."""

import ast
import unittest
from pathlib import Path

from support import ROOT


class SDPAFallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mha_path = ROOT / "colab" / "compat" / "flash_attn" / "modules" / "mha.py"
        cls.source = cls.mha_path.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source, filename=str(cls.mha_path))
        cls.classes = {node.name: node for node in cls.tree.body if isinstance(node, ast.ClassDef)}

    def test_fallback_exposes_the_mha_module_and_state_dict_layer_names(self):
        self.assertIn("MHA", self.classes)
        tree = self.classes["MHA"]
        attributes = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self"
        }
        self.assertTrue({"Wq", "Wkv", "Wqkv", "out_proj"}.issubset(attributes))

    def test_attention_calls_pytorch_sdpa_not_flashattention_cuda(self):
        self.assertIn("scaled_dot_product_attention", self.source)
        self.assertNotIn("flash_attn_func", self.source)
        self.assertNotIn("flash_attn_varlen", self.source)

    def test_fallback_rejects_unsupported_mask_and_special_modes(self):
        self.assertIn("key_padding_mask", self.source)
        self.assertIn("NotImplementedError", self.source)
        self.assertIn("fused_bias_fc", self.source)

    def test_t4_configs_disable_flash_and_select_sdpa(self):
        ar = (ROOT / "colab" / "unirig_configs" / "model_t4_ar.yaml").read_text(encoding="utf-8")
        skin = (ROOT / "colab" / "unirig_configs" / "model_t4_skin.yaml").read_text(encoding="utf-8")
        self.assertIn("_attn_implementation: sdpa", ar)
        self.assertIn("flash: False", ar)
        self.assertIn("enable_flash: False", skin)
        self.assertIn("flash: False", skin)


if __name__ == "__main__":
    unittest.main()
