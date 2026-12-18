"""Game capture and input control on Windows, Linux and macOS."""

import sys


def platform_modules():
    """Return this system's (desktop, input) backend modules."""
    if sys.platform == "win32":
        from lumine2_client.env import windows_desktop, windows_input
        return windows_desktop, windows_input
    if sys.platform.startswith("linux"):
        from lumine2_client.env import linux_desktop, linux_input
        return linux_desktop, linux_input
    if sys.platform == "darwin":
        from lumine2_client.env import macos_desktop, macos_input
        return macos_desktop, macos_input
    raise RuntimeError(f"The client controls games on Windows, Linux and macOS, not on {sys.platform!r}")
