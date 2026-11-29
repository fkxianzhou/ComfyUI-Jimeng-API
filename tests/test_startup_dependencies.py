import asyncio
import importlib.metadata
import locale
import logging
import os
from pathlib import Path
import sys
import traceback
import unittest
from unittest.mock import patch

COMFY_ROOT = os.environ.get("COMFYUI_ROOT", r"F:\ComfyUI")
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

import nodes

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
NODE_IDS = {"JimengAPIClient", "JimengSeedream5", "JimengSeedance2"}
SDK = "volcengine-python-sdk"


class StartupDependencyTests(unittest.TestCase):
    def load_plugin(self):
        # The plugin adjusts global logging hooks; restore them between test loads.
        with (
            patch.object(traceback, "format_exception", traceback.format_exception),
            patch.object(traceback, "print_exception", traceback.print_exception),
            patch.object(logging, "error", logging.error),
            patch.object(nodes, "NODE_CLASS_MAPPINGS", {}),
        ):
            if sys.platform == "win32":
                from asyncio.proactor_events import _ProactorBasePipeTransport

                with patch.object(_ProactorBasePipeTransport, "_call_connection_lost",
                                  _ProactorBasePipeTransport._call_connection_lost):
                    loaded = asyncio.run(nodes.load_custom_node(str(PLUGIN_ROOT)))
            else:
                loaded = asyncio.run(nodes.load_custom_node(str(PLUGIN_ROOT)))
            return loaded, set(nodes.NODE_CLASS_MAPPINGS)

    def check_repair_message(self, installed, expected, language="en_US"):
        actual_version = importlib.metadata.version

        def mock_version(name):
            if name != SDK:
                return actual_version(name)
            if installed is None:
                raise importlib.metadata.PackageNotFoundError(name)
            return installed

        with (
            patch("importlib.metadata.version", side_effect=mock_version),
            patch.object(locale, "getdefaultlocale", return_value=(language, "UTF-8")),
            patch("subprocess.check_call") as run,
            self.assertLogs(level="WARNING") as messages,
        ):
            loaded, registered = self.load_plugin()
        self.assertFalse(loaded)
        self.assertFalse(NODE_IDS & registered)
        run.assert_not_called()
        output = "\n".join(messages.output)
        self.assertIn(expected, output)
        self.assertIn(sys.executable, output)
        self.assertIn(str(PLUGIN_ROOT / "requirements.txt"), output)
        self.assertIn("-m pip install -r", output)
        self.assertIn("uv pip install --python", output)

    def test_missing_sdk(self):
        self.check_repair_message(None, "is not installed")

    def test_outdated_sdk(self):
        self.check_repair_message("5.0.40", "Ark SDK 5.0.40 is too old")

    def test_chinese_dependency_message(self):
        self.check_repair_message(None, "未安装 Ark SDK", language="zh_CN")

    def test_compatible_sdk_registers_nodes(self):
        loaded, registered = self.load_plugin()
        self.assertTrue(loaded)
        self.assertTrue(NODE_IDS <= registered, NODE_IDS - registered)
