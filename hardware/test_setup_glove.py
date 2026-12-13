"""Exercise the Windows installer without opening a serial port or invoking PlatformIO."""

import io
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from hardware import setup_glove


def device(identity="reference", vid=123):
    return SimpleNamespace(device="COM5", vid=vid, hwid=identity, description="DevKit")


class GloveSetupTests(TestCase):
    def check_setup(self, devices, answers, transport=None, upload_result=0):
        with (
            patch.object(setup_glove, "comports", side_effect=devices),
            patch("builtins.input", side_effect=answers),
            patch("sys.stdout", new_callable=io.StringIO),
            patch.dict("os.environ", {"LOCALAPPDATA": "mock"}),
            patch.object(setup_glove.subprocess, "run", return_value=Mock(returncode=upload_result)) as run,
        ):
            result = setup_glove.main()
            if transport is None:
                run.assert_not_called()
                self.assertNotEqual(result, 0)
            else:
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0][-6:],
                                 ["-e", transport, "-t", "upload", "--upload-port", "COM5"])
                self.assertEqual(result, upload_result)

    def test_no_usb(self):
        self.check_setup([[device(vid=None)]], [])

    def test_invalid_port(self):
        self.check_setup([[device()]], ["COM5 & dir"])

    def test_cancel(self):
        self.check_setup([[device()]], ["COM5", "1", ""])

    def test_replaced_device(self):
        self.check_setup([[device()], [device("new")]], ["COM5", "1", "UPLOAD"])

    def test_usb(self):
        self.check_setup([[device()], [device()]], ["com5", "1", "UPLOAD"], "usb")

    def test_bluetooth(self):
        self.check_setup([[device()], [device()]], ["COM5", "2", "UPLOAD"], "bluetooth")

    def test_upload_failure(self):
        self.check_setup([[device()], [device()]], ["COM5", "1", "UPLOAD"], "usb", 2)
