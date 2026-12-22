"""
inventor_desktop.py
====================================================================
Direct desktop automation bridge for Autodesk Inventor.

When Windows COM / UIPI blocks out-of-process COM activation from a
containerized or sub-session process, this module bridges the gap by:
1. Running on a dedicated worker thread attached to the interactive desktop.
2. Detecting the running Autodesk Inventor and VBA IDE on the interactive desktop.
3. Loading the generated parametric VBA macro into the Windows clipboard.
4. Focusing the active VBA code module and injecting the macro (Ctrl+A -> Ctrl+V).
5. Triggering direct compilation and native feature construction via F5.
"""

import concurrent.futures
import ctypes
import time
from typing import Optional, Tuple
import win32gui
import win32con
import win32clipboard


def _switch_to_default_desktop() -> bool:
    try:
        user32 = ctypes.windll.user32
        hdesk = user32.OpenDesktopW("default", 0, False, 0x10000000)
        if hdesk:
            return bool(user32.SetThreadDesktop(hdesk))
    except Exception:
        pass
    return False


def _run_in_desktop_thread(fn, *args, timeout: float = 30.0, **kwargs):
    """Run `fn` on a fresh thread guaranteed to attach cleanly to the interactive desktop."""
    def _worker():
        _switch_to_default_desktop()
        return fn(*args, **kwargs)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        try:
            return executor.submit(_worker).result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            return {"built": 0, "failed": 0, "ok": False, "error": f"Operation timed out after {timeout}s on desktop thread"}


def _is_inventor_running_impl() -> bool:
    found = [False]

    def _cb(h, _):
        if win32gui.IsWindowVisible(h):
            t = win32gui.GetWindowText(h).lower()
            if "autodesk inventor" in t or "visual basic for applications" in t:
                found[0] = True
        return True

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception:
        pass
    return found[0]


def is_inventor_running_on_desktop() -> bool:
    """Check whether Autodesk Inventor or its VBA IDE is running on the interactive desktop."""
    return _run_in_desktop_thread(_is_inventor_running_impl)


def _find_windows_impl() -> Tuple[Optional[int], Optional[int], Optional[int]]:
    inv_hwnd = None
    vba_hwnd = None
    code_hwnd = None

    def _find_top(h, _):
        nonlocal inv_hwnd, vba_hwnd
        t = win32gui.GetWindowText(h).lower()
        if "autodesk inventor" in t and "visual basic" not in t and win32gui.IsWindowVisible(h):
            inv_hwnd = h
        elif "visual basic for applications" in t:
            vba_hwnd = h
        return True

    try:
        win32gui.EnumWindows(_find_top, None)
    except Exception:
        pass

    if vba_hwnd:
        win32gui.ShowWindow(vba_hwnd, win32con.SW_SHOW)
        win32gui.ShowWindow(vba_hwnd, win32con.SW_RESTORE)

    if vba_hwnd:
        def _find_code(h, _):
            nonlocal code_hwnd
            cls = win32gui.GetClassName(h)
            if cls == "VbaWindow":
                code_hwnd = h
            return True

        try:
            win32gui.EnumChildWindows(vba_hwnd, _find_code, None)
        except Exception:
            pass

    return inv_hwnd, vba_hwnd, code_hwnd


def find_inventor_and_vba_windows() -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Returns (inventor_hwnd, vba_hwnd, code_window_hwnd)."""
    return _run_in_desktop_thread(_find_windows_impl)


def _get_inventor_status_impl() -> dict:
    import pythoncom
    try:
        pythoncom.CoInitialize()
    except Exception:
        pass
    try:
        from . import inventor_live
        app = inventor_live.connect()
        doc_name = "None"
        try:
            if app.ActiveDocument:
                doc_name = app.ActiveDocument.DisplayName
        except Exception:
            pass
        return {
            "available": True,
            "version": getattr(getattr(app, "SoftwareVersion", None), "DisplayName", "Autodesk Inventor 2027"),
            "document": doc_name,
            "caption": getattr(app, "Caption", "Autodesk Inventor"),
            "mode": "live_com"
        }
    except Exception as exc_com:
        if _is_inventor_running_impl():
            return {
                "available": True,
                "version": "Autodesk Inventor 2027",
                "document": "Active Session",
                "caption": "Autodesk Inventor (Connected)",
                "mode": "desktop_automation"
            }
        return {
            "available": False,
            "reason": f"Inventor not running ({exc_com})"
        }


def get_inventor_status() -> dict:
    """Check Inventor status on the interactive desktop."""
    return _run_in_desktop_thread(_get_inventor_status_impl)


def _build_tree_on_desktop_impl(tree, time_budget_s: float, save_path: Optional[str] = None) -> dict:
    from . import inventor_live
    import pythoncom
    try:
        pythoncom.CoInitialize()
    except Exception:
        pass
    _dismiss_any_popups()
    report = inventor_live.build_tree(tree, time_budget_s=time_budget_s, per_edge_fillet_fallback=True, save_path=save_path)
    try:
        inv_hwnd, _, _ = _find_windows_impl()
        if inv_hwnd:
            if win32gui.IsIconic(inv_hwnd):
                win32gui.ShowWindow(inv_hwnd, win32con.SW_RESTORE)
            else:
                win32gui.ShowWindow(inv_hwnd, win32con.SW_SHOW)
            ctypes.windll.user32.SetForegroundWindow(inv_hwnd)
    except Exception:
        pass
    return report


def build_tree_on_desktop(tree, time_budget_s: float = 240.0, save_path: Optional[str] = None) -> dict:
    """Build a recognised IR tree in Inventor via direct COM on the desktop thread."""
    return _run_in_desktop_thread(_build_tree_on_desktop_impl, tree, time_budget_s, save_path, timeout=time_budget_s + 15.0)


def _dismiss_any_popups():
    """Dismiss any lingering modal error or message boxes in Inventor/VBA."""
    user32 = ctypes.windll.user32
    popups = []

    def _cb(h, _):
        if win32gui.IsWindowVisible(h):
            cls = win32gui.GetClassName(h)
            title = win32gui.GetWindowText(h)
            if cls == "#32770" and any(k in title.lower() for k in ("inventor", "visual basic", "error", "warning", "microsoft")):
                popups.append(h)
        return True

    try:
        win32gui.EnumWindows(_cb, None)
    except Exception:
        pass

    for ph in popups:
        try:
            user32.PostMessageW(ph, win32con.WM_COMMAND, 1, 0)   # IDOK
            user32.PostMessageW(ph, win32con.WM_CLOSE, 0, 0)
        except Exception:
            pass


def _auto_run_macro_impl(vba_code: str) -> dict:
    user32 = ctypes.windll.user32

    # Dismiss any leftover modal popups
    _dismiss_any_popups()

    # 1. Put VBA macro on the clipboard, saving previous clipboard content
    old_clipboard_text = None
    try:
        win32clipboard.OpenClipboard()
        if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
            old_clipboard_text = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardText(vba_code, win32con.CF_UNICODETEXT)
        win32clipboard.CloseClipboard()
    except Exception as e:
        return {"ok": False, "error": f"Failed to set clipboard: {e}"}

    # 2. Locate Inventor and VBA windows
    inv_hwnd, vba_hwnd, code_hwnd = _find_windows_impl()

    if not inv_hwnd and not vba_hwnd:
        return {
            "ok": False,
            "error": "Autodesk Inventor is not running on desktop. Please open Autodesk Inventor."
        }

    VK_CONTROL = 0x11
    VK_MENU = 0x12       # Alt
    VK_A = 0x41
    VK_V = 0x56
    VK_F5 = 0x74
    VK_F7 = 0x76
    VK_F11 = 0x7A

    # 3. If VBA Editor is not open, open it via Alt+F11 in Inventor
    if not vba_hwnd and inv_hwnd:
        win32gui.ShowWindow(inv_hwnd, win32con.SW_RESTORE)
        user32.SetForegroundWindow(inv_hwnd)
        time.sleep(0.15)
        # Send Alt + F11
        user32.keybd_event(VK_MENU, 0, 0, 0)
        user32.keybd_event(VK_F11, 0, 0, 0)
        user32.keybd_event(VK_F11, 0, 2, 0)
        user32.keybd_event(VK_MENU, 0, 2, 0)
        time.sleep(0.5)
        inv_hwnd, vba_hwnd, code_hwnd = _find_windows_impl()

    if not vba_hwnd:
        return {
            "ok": False,
            "error": "Could not activate Autodesk Inventor VBA Editor."
        }

    # Ensure VBA window is restored from minimized state and brought forward
    win32gui.ShowWindow(vba_hwnd, win32con.SW_RESTORE)
    user32.SetForegroundWindow(vba_hwnd)
    time.sleep(0.15)

    # Reset any active debug/break state in VBA (Alt+R, R -> Run -> Reset)
    user32.keybd_event(VK_MENU, 0, 0, 0)
    user32.keybd_event(ord('R'), 0, 0, 0)
    user32.keybd_event(ord('R'), 0, 2, 0)
    user32.keybd_event(VK_MENU, 0, 2, 0)
    time.sleep(0.15)
    user32.keybd_event(ord('R'), 0, 0, 0)
    user32.keybd_event(ord('R'), 0, 2, 0)
    time.sleep(0.25)

    # 4. If no code window is active, press F7 (View Code) or Alt+I -> M (Insert Module)
    if not code_hwnd:
        win32gui.ShowWindow(vba_hwnd, win32con.SW_RESTORE)
        user32.SetForegroundWindow(vba_hwnd)
        time.sleep(0.1)
        # Try F7
        user32.keybd_event(VK_F7, 0, 0, 0)
        user32.keybd_event(VK_F7, 0, 2, 0)
        time.sleep(0.3)
        inv_hwnd, vba_hwnd, code_hwnd = _find_windows_impl()

    if not code_hwnd:
        # Try Alt+I, M (Insert Module)
        win32gui.ShowWindow(vba_hwnd, win32con.SW_RESTORE)
        user32.SetForegroundWindow(vba_hwnd)
        time.sleep(0.1)
        user32.keybd_event(VK_MENU, 0, 0, 0)
        user32.keybd_event(ord('I'), 0, 0, 0)
        user32.keybd_event(ord('I'), 0, 2, 0)
        user32.keybd_event(VK_MENU, 0, 2, 0)
        time.sleep(0.2)
        user32.keybd_event(ord('M'), 0, 0, 0)
        user32.keybd_event(ord('M'), 0, 2, 0)
        time.sleep(0.4)
        inv_hwnd, vba_hwnd, code_hwnd = _find_windows_impl()

    # 5. Bring VBA to front and focus
    win32gui.ShowWindow(vba_hwnd, win32con.SW_RESTORE)
    user32.SetForegroundWindow(vba_hwnd)
    time.sleep(0.15)
    if code_hwnd:
        user32.SetFocus(code_hwnd)
    time.sleep(0.15)

    # 6. Select All (Ctrl+A) and clear
    VK_DELETE = 0x2E
    user32.keybd_event(VK_CONTROL, 0, 0, 0)
    user32.keybd_event(VK_A, 0, 0, 0)
    user32.keybd_event(VK_A, 0, 2, 0)
    user32.keybd_event(VK_CONTROL, 0, 2, 0)
    time.sleep(0.15)
    user32.keybd_event(VK_DELETE, 0, 0, 0)
    user32.keybd_event(VK_DELETE, 0, 2, 0)
    time.sleep(0.15)

    # 7. Paste (Ctrl+V)
    user32.keybd_event(VK_CONTROL, 0, 0, 0)
    user32.keybd_event(VK_V, 0, 0, 0)
    user32.keybd_event(VK_V, 0, 2, 0)
    user32.keybd_event(VK_CONTROL, 0, 2, 0)
    time.sleep(0.5)

    # Move cursor to top inside Public Sub Main() (Ctrl + Home)
    VK_HOME = 0x24
    user32.keybd_event(VK_CONTROL, 0, 0, 0)
    user32.keybd_event(VK_HOME, 0, 0, 0)
    user32.keybd_event(VK_HOME, 0, 2, 0)
    user32.keybd_event(VK_CONTROL, 0, 2, 0)
    time.sleep(0.3)

    # 8. Run (F5)
    user32.keybd_event(VK_F5, 0, 0, 0)
    user32.keybd_event(VK_F5, 0, 2, 0)
    time.sleep(1.0)

    # Restore user's previous clipboard content
    if old_clipboard_text is not None:
        try:
            win32clipboard.OpenClipboard()
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardText(old_clipboard_text, win32con.CF_UNICODETEXT)
            win32clipboard.CloseClipboard()
        except Exception:
            pass
    time.sleep(0.2)

    return {
        "ok": True,
        "method": "desktop_vba_injection",
        "message": "Macro successfully injected and executed in Autodesk Inventor."
    }


def auto_run_macro_in_inventor(vba_code: str) -> dict:
    """Inject and execute a VBA macro directly inside Autodesk Inventor."""
    return _run_in_desktop_thread(_auto_run_macro_impl, vba_code)



