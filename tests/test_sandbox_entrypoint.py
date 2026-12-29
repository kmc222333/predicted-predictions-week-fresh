"""Sandbox entrypoint: isolation, strict validation, deterministic copy."""

import ast
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest

from tests import REPO_ROOT

MAIN = os.path.join(REPO_ROOT, "main.py")
FIXTURE = os.path.join(REPO_ROOT, "tests", "fixtures", "predicted_valid.json")
PY = [sys.executable, "-P", "-s"]

ALLOWED_IMPORTS = {"__future__", "hashlib", "json", "os", "re", "sys"}
FORBIDDEN_MODULES = {
    "socket", "ssl", "http", "urllib", "requests", "httpx", "aiohttp", "ftplib",
    "smtplib", "telnetlib", "xmlrpc", "websocket", "asyncio", "select", "selectors",
    "bot", "scripts", "tests",
}
FORBIDDEN_CALLS = {"time", "datetime", "random", "uuid", "secrets", "open_connection"}
SECRET_ENV_TOKENS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "PASS", "CREDENTIAL")


def _run_main(bot_dir: str, out_dir: str, cwd: str = REPO_ROOT, main_path: str = MAIN,
              extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MAKEFUN_") and k != "RACE_COMMIT8"}
    env["MAKEFUN_BOT_DIR"] = bot_dir
    env["MAKEFUN_OUTPUT_DIR"] = out_dir
    if extra_env:
        env.update(extra_env)
    return subprocess.run(PY + [main_path], cwd=cwd, env=env, capture_output=True, text=True)


class TestSandboxEntrypoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sandbox-test-")
        self.bot_dir = os.path.join(self.tmp, "bot")
        self.out_dir = os.path.join(self.tmp, "output", "nested")
        os.makedirs(self.bot_dir)
        shutil.copyfile(FIXTURE, os.path.join(self.bot_dir, "PREDICTED.json"))
        with open(FIXTURE, "rb") as fh:
            self.original = fh.read()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _sha(self, path: str) -> str:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()

    def test_double_run_is_byte_identical_fast_and_0644(self):
        started = time.perf_counter()
        first = _run_main(self.bot_dir, self.out_dir)
        first_elapsed = time.perf_counter() - started
        target = os.path.join(self.out_dir, "PREDICTED.json")
        digest1 = self._sha(target)
        mode1 = stat.S_IMODE(os.stat(target).st_mode)
        mtime1 = os.stat(target).st_mtime_ns

        started = time.perf_counter()
        second = _run_main(self.bot_dir, self.out_dir)
        second_elapsed = time.perf_counter() - started

        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertLess(first_elapsed, 1.0, "first run must finish in under a second")
        self.assertLess(second_elapsed, 1.0, "second run must finish in under a second")
        self.assertEqual(digest1, self._sha(target), "two runs must produce identical bytes")
        self.assertEqual(mode1, 0o644)
        self.assertEqual(stat.S_IMODE(os.stat(target).st_mode), 0o644)
        with open(target, "rb") as fh:
            self.assertEqual(fh.read(), self.original, "copy must be verbatim")
        self.assertEqual(digest1, hashlib.sha256(self.original).hexdigest())
        # No stray temp file is left behind.
        self.assertEqual(sorted(os.listdir(self.out_dir)), ["PREDICTED.json"])
        self.assertGreater(os.stat(target).st_mtime_ns, mtime1, "second run must rewrite the file")

    def test_output_file_is_replaced_even_if_preexisting_with_other_mode(self):
        os.makedirs(self.out_dir, exist_ok=True)
        target = os.path.join(self.out_dir, "PREDICTED.json")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write("stale")
        os.chmod(target, 0o600)
        result = _run_main(self.bot_dir, self.out_dir)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(stat.S_IMODE(os.stat(target).st_mode), 0o644)
        with open(target, "rb") as fh:
            self.assertEqual(fh.read(), self.original)

    def test_runs_from_foreign_cwd_via_absolute_path(self):
        result = _run_main(self.bot_dir, self.out_dir, cwd=self.tmp)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self._sha(os.path.join(self.out_dir, "PREDICTED.json")),
            hashlib.sha256(self.original).hexdigest(),
        )

    def test_missing_source_fails_cleanly(self):
        result = _run_main(self.tmp, self.out_dir)
        self.assertEqual(result.returncode, 1)
        self.assertIn("refusing", result.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.out_dir, "PREDICTED.json")))

    def test_race_commit_env_is_enforced_when_set(self):
        ok = _run_main(self.bot_dir, self.out_dir, extra_env={"RACE_COMMIT8": "1a2b3c4d"})
        self.assertEqual(ok.returncode, 0, ok.stderr)
        bad = _run_main(self.bot_dir, self.out_dir, extra_env={"RACE_COMMIT8": "ffffffff"})
        self.assertEqual(bad.returncode, 1)
        self.assertIn("RACE_COMMIT8", bad.stderr)
        # A malformed env value is ignored rather than trusted.
        ignored = _run_main(self.bot_dir, self.out_dir, extra_env={"RACE_COMMIT8": "not-hex"})
        self.assertEqual(ignored.returncode, 0, ignored.stderr)

    def _write_variant(self, mutate) -> None:
        doc = json.loads(self.original.decode("utf-8"))
        mutate(doc)
        with open(os.path.join(self.bot_dir, "PREDICTED.json"), "w", encoding="utf-8") as fh:
            json.dump(doc, fh)

    def test_rejects_each_malformed_document(self):
        def _turn_into_non_object(doc):
            doc.clear()
            doc.update([("handle", "x"), ("order", "still-not-the-shape")])

        def drop(path):
            def _mutate(doc):
                node = doc
                for key in path[:-1]:
                    node = node[key]
                del node[path[-1]]
            return _mutate

        cases = {
            "no_handle": drop(["handle"]),
            "empty_handle": lambda d: d.__setitem__("handle", "  "),
            "bad_handle": lambda d: d.__setitem__("handle", "Not A Handle!"),
            "no_order": drop(["order"]),
            "order_not_object": lambda d: d.__setitem__("order", "x"),
            "untagged_id": lambda d: d["order"].__setitem__("client_order_id", "order-1"),
            "bad_commit": lambda d: d["order"].__setitem__("client_order_id", "mf1.ZZ.1"),
            "float_seq_id": lambda d: d["order"].__setitem__("client_order_id", "mf1.1a2b3c4d.1.2"),
            "wrong_asset_class": lambda d: d["order"].__setitem__("asset_class", "crypto"),
            "no_receipt": drop(["receipt"]),
            "empty_signature": lambda d: d["receipt"].__setitem__("signature", ""),
            "signature_not_string": lambda d: d["receipt"].__setitem__("signature", 12345),
            "receipt_id_mismatch": lambda d: d["receipt"].__setitem__("client_order_id", "mf1.00000000.9"),
            "bad_body_hash": lambda d: d["receipt"].__setitem__("body_hash", "zz"),
            "not_an_object": _turn_into_non_object,
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                shutil.copyfile(FIXTURE, os.path.join(self.bot_dir, "PREDICTED.json"))
                self._write_variant(mutate)
                if os.path.exists(os.path.join(self.out_dir, "PREDICTED.json")):
                    os.unlink(os.path.join(self.out_dir, "PREDICTED.json"))
                result = _run_main(self.bot_dir, self.out_dir)
                self.assertEqual(result.returncode, 1, f"{name}: {result.stderr}")
                self.assertFalse(
                    os.path.exists(os.path.join(self.out_dir, "PREDICTED.json")), name
                )

    def test_rejects_non_json_and_oversized_files(self):
        path = os.path.join(self.bot_dir, "PREDICTED.json")
        variants = {
            "empty": b"",
            "not_utf8": b'{"handle": "\xff\xfe", "order": {}, "receipt": {}}',
            "not_json": b"{handle: x}",
            "array": b"[1, 2, 3]",
            "oversize": self.original + b" " * (16384 + 1),
        }
        for name, payload in variants.items():
            with self.subTest(case=name):
                with open(path, "wb") as fh:
                    fh.write(payload)
                result = _run_main(self.bot_dir, self.out_dir)
                self.assertEqual(result.returncode, 1, f"{name}: {result.stderr} {result.stdout}")

    def test_exactly_at_size_limit_is_accepted(self):
        path = os.path.join(self.bot_dir, "PREDICTED.json")
        padded = self.original.rstrip() + b"\n"
        padded = padded + b" " * (16384 - len(padded))
        self.assertEqual(len(padded), 16384)
        with open(path, "wb") as fh:
            fh.write(padded)
        result = _run_main(self.bot_dir, self.out_dir)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_accepts_organiser_nonce_binding_form(self):
        def mutate(doc):
            doc["order"]["client_order_id"] = "mf1:" + "a" * 40
            doc["receipt"]["client_order_id"] = "mf1:" + "a" * 40
        self._write_variant(mutate)
        result = _run_main(self.bot_dir, self.out_dir)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_accepts_kit_bind_order_shape(self):
        # The official bind order is a far-below-touch BTC-USD crypto limit
        # (kit RULES.txt "Bind-by-receipt" and the starter PREDICTED.json template):
        # the prediction-only asset_class rule cannot apply to it.
        def mutate(doc):
            doc["order"] = {
                "client_order_id": "mf1:" + "b" * 40,
                "symbol": "BTC-USD",
                "asset_class": "crypto",
                "side": "buy",
                "type": "limit",
                "qty": "0.0001",
                "limit_price": "1",
                "time_in_force": "gtc",
                "status": "accepted",
                "filled_qty": "0",
            }
            doc["receipt"]["client_order_id"] = "mf1:" + "b" * 40
        self._write_variant(mutate)
        result = _run_main(self.bot_dir, self.out_dir)
        self.assertEqual(result.returncode, 0, result.stderr)


class TestSandboxIsolation(unittest.TestCase):
    def setUp(self):
        with open(MAIN, "r", encoding="utf-8") as fh:
            self.source = fh.read()
        self.tree = ast.parse(self.source, filename=MAIN)

    def _imported_modules(self) -> set[str]:
        modules: set[str] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    modules.add(node.module.split(".")[0])
        return modules

    def test_imports_only_allowlisted_stdlib(self):
        modules = self._imported_modules()
        self.assertEqual(modules, ALLOWED_IMPORTS)
        self.assertFalse(modules & FORBIDDEN_MODULES)

    def test_has_no_dynamic_import_or_path_manipulation(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    self.assertNotIn(func.id, {"__import__", "exec", "eval", "compile"})
                elif isinstance(func, ast.Attribute):
                    self.assertNotIn(func.attr, {"__import__", "import_module"})
                    self.assertNotIn(getattr(func.value, "id", None), {"importlib"})
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "sys" and node.attr == "path":
                    self.fail("main.py must not touch sys.path")

    def test_no_network_or_time_or_random_calls(self):
        called = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name):
                    called.add(func.id)
                elif isinstance(func, ast.Attribute):
                    called.add(func.attr)
                    if isinstance(func.value, ast.Name):
                        called.add(func.value.id)
        self.assertFalse(called & FORBIDDEN_CALLS, called & FORBIDDEN_CALLS)
        self.assertNotIn("getaddrinfo", called)
        self.assertNotIn("now", called)

    def test_reads_only_the_two_path_env_vars(self):
        read_env = set()
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            first = node.args[0]
            func = node.func
            is_env_get = (
                isinstance(func, ast.Attribute)
                and func.attr in {"get", "pop"}
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "environ"
            )
            is_getenv = isinstance(func, ast.Attribute) and func.attr == "getenv"
            if (is_env_get or is_getenv) and isinstance(first, ast.Constant):
                read_env.add(first.value)
            if is_getenv and isinstance(first, ast.Constant):
                read_env.add(first.value)
        self.assertEqual(read_env, {"MAKEFUN_BOT_DIR", "MAKEFUN_OUTPUT_DIR", "RACE_COMMIT8"})
        for name in read_env:
            self.assertFalse(any(tok in name for tok in SECRET_ENV_TOKENS), name)

    def test_root_has_only_main_py_as_entrypoint(self):
        root_files = sorted(
            f for f in os.listdir(REPO_ROOT)
            if os.path.isfile(os.path.join(REPO_ROOT, f)) and f != ".git"
        )
        self.assertIn("main.py", root_files)
        self.assertNotIn("main.ts", root_files)
        self.assertFalse([f for f in root_files if f.endswith((".ts", ".js", ".sh"))], root_files)
        allowed = {"main.py", "README.md", ".gitignore", "LICENSE", "PREDICTED.json"}
        self.assertTrue(set(root_files) <= allowed, set(root_files) - allowed)
        binding = os.path.join(REPO_ROOT, "PREDICTED.json")
        if os.path.exists(binding):
            # After bind-by-receipt the file must sit in the root; it has to validate.
            import importlib.util
            spec = importlib.util.spec_from_file_location("sandbox_main", MAIN)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with open(binding, "rb") as fh:
                module.validate_document(fh.read())


if __name__ == "__main__":
    unittest.main()
