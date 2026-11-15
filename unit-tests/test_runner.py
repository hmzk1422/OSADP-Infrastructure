#!/usr/bin/env python3
"""UETS Production Unit Test Runner."""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class TestResult:
    name: str
    category: str
    passed: bool
    warning: bool = False
    message: str = ""
    duration_ms: float = 0.0


@dataclass
class CategorySummary:
    name: str
    results: list[TestResult] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed and not r.warning)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    @property
    def warned(self) -> int:
        return sum(1 for r in self.results if r.warning)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def all_passed(self) -> bool:
        return self.failed == 0


COLOR_PASS = "\033[92m"
COLOR_FAIL = "\033[91m"
COLOR_WARN = "\033[93m"
COLOR_RESET = "\033[0m"
COLOR_BOLD = "\033[1m"
USE_COLOR = sys.stdout.isatty()


def _color(text: str, code: str) -> str:
    return f"{code}{text}{COLOR_RESET}" if USE_COLOR else text


def pass_mark(passed: bool, warned: bool = False) -> str:
    if warned:
        return _color("WARN", COLOR_WARN)
    if passed:
        return _color("PASS", COLOR_PASS)
    return _color("FAIL", COLOR_FAIL)


def print_header(title: str) -> None:
    width = 78
    print()
    print("=" * width)
    print(_color(f"  {title}", COLOR_BOLD))
    print("=" * width)


def print_category_header(cat: CategorySummary) -> None:
    status = "ALL PASS" if cat.all_passed else f"{cat.failed} FAILURES"
    print(f"\n[{cat.name}] {status} ({cat.passed}/{cat.total} passed)")


def print_test_result(result: TestResult) -> None:
    mark = pass_mark(result.passed, result.warning)
    msg = f" - {result.message}" if result.message else ""
    dur = f" ({result.duration_ms:.1f} ms)" if result.duration_ms > 0 else ""
    print(f"  {mark}  {result.name}{dur}{msg}")


def print_final_summary(categories: list[CategorySummary]) -> None:
    total = sum(c.total for c in categories)
    passed = sum(c.passed for c in categories)
    failed = sum(c.failed for c in categories)
    warned = sum(c.warned for c in categories)

    print_header("UETS UNIT TEST FINAL SUMMARY")
    for cat in categories:
        status = "OK" if cat.all_passed else "BLOCKED"
        print(f"  {cat.name:<30} {pass_mark(cat.all_passed)}  {cat.passed:>3}/{cat.total:<3}  {status}")

    print("-" * 78)
    print(f"  TOTAL:  {total} tests")
    print(f"  PASS:   {passed}")
    print(f"  FAIL:   {_color(str(failed), COLOR_FAIL) if failed else '0'}")
    print(f"  WARN:   {warned}")
    print()

    if failed > 0:
        print(_color("  BLOCK: One or more critical tests FAILED. UETS must not start.", COLOR_FAIL + COLOR_BOLD))
        print(_color("  Fix the failing tests before deploying or running the live system.", COLOR_FAIL))
        sys.exit(1)
    else:
        print(_color("  CLEAR: All unit tests passed. UETS is safe to start.", COLOR_PASS + COLOR_BOLD))
        sys.exit(0)


def run_category(category_name: str, verbose: bool = False) -> CategorySummary:
    """Load a test category by file path (handles hyphenated directory names)."""
    category_dir = ROOT / "unit-tests" / category_name
    if not category_dir.is_dir():
        summary = CategorySummary(name=category_name)
        summary.results.append(TestResult(
            name="module_load", category=category_name, passed=False,
            message=f"category directory not found: {category_dir}",
        ))
        return summary

    test_files = sorted(category_dir.glob("test_*.py"))
    if not test_files:
        summary = CategorySummary(name=category_name)
        summary.results.append(TestResult(
            name="no_tests", category=category_name, passed=False,
            message=f"no test_*.py files found in {category_dir}",
        ))
        return summary

    summary = CategorySummary(name=category_name)
    for test_file in test_files:
        module_name = f"uetests_{category_name}_{test_file.stem}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, test_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as exc:
            summary.results.append(TestResult(
                name=test_file.stem, category=category_name, passed=False,
                message=f"failed to load {test_file.name}: {exc}",
            ))
            continue

        test_funcs = [
            (name, getattr(module, name))
            for name in dir(module)
            if name.startswith("test_") and callable(getattr(module, name))
        ]
        test_funcs.sort(key=lambda x: x[0])

        for name, func in test_funcs:
            start = time.perf_counter()
            try:
                if "verbose" in func.__code__.co_varnames:
                    result = func(verbose=verbose)
                else:
                    result = func()
                duration_ms = (time.perf_counter() - start) * 1000

                if isinstance(result, TestResult):
                    result.duration_ms = duration_ms
                    result.category = category_name
                    summary.results.append(result)
                elif isinstance(result, tuple) and len(result) == 2:
                    passed, message = result
                    summary.results.append(TestResult(
                        name=name, category=category_name, passed=passed,
                        message=message or "", duration_ms=duration_ms,
                    ))
                elif isinstance(result, bool):
                    summary.results.append(TestResult(
                        name=name, category=category_name, passed=result,
                        duration_ms=duration_ms,
                    ))
                elif isinstance(result, dict):
                    summary.results.append(TestResult(
                        name=name, category=category_name,
                        passed=result.get("passed", False),
                        warning=result.get("warning", False),
                        message=result.get("message", ""), duration_ms=duration_ms,
                    ))
                else:
                    summary.results.append(TestResult(
                        name=name, category=category_name, passed=bool(result),
                        duration_ms=duration_ms,
                    ))
            except Exception as exc:
                duration_ms = (time.perf_counter() - start) * 1000
                summary.results.append(TestResult(
                    name=name, category=category_name, passed=False,
                    message=f"raised {type(exc).__name__}: {exc}", duration_ms=duration_ms,
                ))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="UETS production unit test runner")
    parser.add_argument("--category", choices=[
        "live_test", "performance", "uds", "components",
        "crash_recovery", "db_partition", "paper_trading",
    ], help="Run only one category")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    args = parser.parse_args()

    print_header("UETS PRODUCTION UNIT TEST SUITE")
    print(f"  Root: {ROOT}")
    print(f"  Mode: {'single category' if args.category else 'full suite'}")
    print()

    categories = [args.category] if args.category else [
        "live_test", "performance", "uds", "components",
        "crash_recovery", "db_partition", "paper_trading",
    ]

    summaries = []
    for cat_name in categories:
        summary = run_category(cat_name, verbose=args.verbose)
        summaries.append(summary)
        print_category_header(summary)
        for result in summary.results:
            print_test_result(result)

    print_final_summary(summaries)
    return 0


if __name__ == "__main__":
    main()
