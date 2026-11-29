import sys
import traceback
import logging
import shlex
import locale
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

from packaging.version import Version

from .nodes.constants import LOG_TRANSLATIONS

_original_print_exception = traceback.print_exception
_original_format_exception = traceback.format_exception
_original_logging_error = logging.error

def _jimeng_print_exception(*args, **kwargs):
    """
    自定义异常打印函数。
    如果是自定义异常且标记了 suppress_traceback，则只打印错误信息，不打印堆栈。
    """
    exc = None
    if len(args) > 0:
        if isinstance(args[0], BaseException):
            exc = args[0]
        elif isinstance(args[0], type) and issubclass(args[0], BaseException) and len(args) > 1:
            exc = args[1]

    if exc and getattr(exc, "jimeng_suppress_traceback", False):
        f = kwargs.get('file')
        if not f:
            f = sys.stderr
        
        print(f"{exc}", file=f)
        return

    return _original_print_exception(*args, **kwargs)

def _jimeng_format_exception(*args, **kwargs):
    """
    自定义异常格式化函数。
    如果是自定义异常且标记了 suppress_traceback，则只返回异常信息字符串。
    """
    exc = None
    if len(args) >= 2:
        exc = args[1]
    
    if exc and getattr(exc, "jimeng_suppress_traceback", False):
        return [f"{exc}\n"]
    
    return _original_format_exception(*args, **kwargs)

def _jimeng_logging_error(msg, *args, **kwargs):
    """
    自定义日志记录错误函数。
    如果遇到 "!!! Exception during processing !!!" 且是自定义异常，则抑制该日志。
    """
    if isinstance(msg, str) and msg.startswith("!!! Exception during processing !!!"):
        exc_type, exc_value, exc_tb = sys.exc_info()
        if exc_value and getattr(exc_value, "jimeng_suppress_traceback", False):
            return

    return _original_logging_error(msg, *args, **kwargs)

traceback.print_exception = _jimeng_print_exception
traceback.format_exception = _jimeng_format_exception
logging.error = _jimeng_logging_error

if sys.platform == 'win32':
    try:
        from asyncio import proactor_events
        
        _original_call_connection_lost = proactor_events._ProactorBasePipeTransport._call_connection_lost
        
        def _silenced_call_connection_lost(self, exc):
            """
            在 Windows 上抑制 asyncio 的 ConnectionResetError 和特定的 OSError (winerror 10054)。
            """
            try:
                _original_call_connection_lost(self, exc)
            except ConnectionResetError:
                pass
            except OSError as e:
                if getattr(e, 'winerror', None) == 10054:
                    pass
                else:
                    raise

        proactor_events._ProactorBasePipeTransport._call_connection_lost = _silenced_call_connection_lost
    except ImportError:
        pass

from comfy_api.latest import ComfyExtension

def get_init_text(key, **kwargs):
    """
    获取初始化过程中的本地化文本。
    根据系统语言自动选择中文或英文。
    """
    lang_code = "en"
    try:
        sys_lang, _ = locale.getdefaultlocale()
        if sys_lang and sys_lang.startswith("zh"):
            lang_code = "zh"
    except:
        pass

    mapping = LOG_TRANSLATIONS.get(lang_code, LOG_TRANSLATIONS["en"])
    msg = mapping.get(key, LOG_TRANSLATIONS["en"].get(key, key))

    try:
        return msg.format(**kwargs)
    except:
        return msg


def check_dependencies():
    distribution_name = "volcengine-python-sdk"
    minimum_version = "5.0.41"
    try:
        current_version = package_version(distribution_name)
    except PackageNotFoundError:
        reason = get_init_text("init_sdk_not_found", pkg=distribution_name)
    else:
        if Version(current_version) < Version(minimum_version):
            reason = get_init_text(
                "init_sdk_ver_low", current=current_version, min=minimum_version
            )
        else:
            try:
                from volcenginesdkarkruntime import Ark
            except ImportError as e:
                reason = get_init_text("init_dep_check_err", e=e)
            else:
                return

    requirements = str(Path(__file__).with_name("requirements.txt").resolve())
    if sys.platform == "win32":
        python, requirements = ("'" + value.replace("'", "''") + "'" for value in (sys.executable, requirements))
        pip_command = f"& {python} -m pip install -r {requirements}"
    else:
        python, requirements = map(shlex.quote, (sys.executable, requirements))
        pip_command = f"{python} -m pip install -r {requirements}"
    uv_command = f"uv pip install --python {python} -r {requirements}"
    raise ImportError(f"[Jimeng API] {reason}\n" + get_init_text(
        "init_sdk_repair", pip=pip_command, uv=uv_command
    ))


class JimengExtension(ComfyExtension):
    async def get_node_list(self) -> list[type]:
        check_dependencies()
        from .nodes.nodes_shared import JimengAPIClient
        from .nodes.nodes_image import JimengSeedream4, JimengSeedream5
        from .nodes.nodes_video import JimengSeedance2, JimengVideoQueryTasks, JimengProgressTest
        from .nodes.nodes_visual import JimengVisualUnderstanding
        from .nodes.quota import JimengQuotaSettings

        return [
            JimengAPIClient,
            JimengSeedream4,
            JimengSeedream5,
            JimengSeedance2,
            JimengVideoQueryTasks,
            JimengProgressTest,
            JimengVisualUnderstanding,
            JimengQuotaSettings,
        ]


async def comfy_entrypoint() -> ComfyExtension:
    return JimengExtension()


try:
    from .docs_generator import sync_web_docs_from_node_defs
    sync_web_docs_from_node_defs()
except Exception:
    pass


WEB_DIRECTORY = "./web"
__all__ = ["WEB_DIRECTORY"]
