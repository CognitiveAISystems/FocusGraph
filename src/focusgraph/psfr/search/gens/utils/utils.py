import os
import math
import shutil
import pathlib
import typing as tp
import concurrent.futures

# numpy & related imports
import numpy as np


def get_cpu_cores_number() -> int:
    return os.cpu_count()


def default_for_none(value: tp.Any, default: tp.Any) -> tp.Any:
    if value is None: return default
    return value


def create_dir(dir_path: str) -> None:
    os.makedirs(dir_path, exist_ok=True)


def remove_dir(dir_path: str) -> None:
    p = pathlib.Path(dir_path)

    if not p.exists():
        return

    if not p.is_dir():
        raise NotADirectoryError(f"{dir_path} is not a directory")

    shutil.rmtree(p)


def touch_file(file_path: str) -> None:
    file_path = pathlib.Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.touch(exist_ok=True)


def read_file(file_path: str) -> str:
    with open(file_path, 'r', encoding="utf-8") as file:
        return file.read().strip()


def is_file_exist(file_path: str) -> bool:
    return pathlib.Path(file_path).exists()


def run_with_timeout(func: tp.Callable, args=(), kwargs={}, timeout: float = 5.0):
    """
    Run a function with a timeout using concurrent.futures

    Args:
        func: Function to run
        args: Arguments to pass to the function
        kwargs: Keyword arguments to pass to the function
        timeout_seconds: Timeout in seconds

    Returns:
        Result of the function or raises TimeoutError
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func, *args, **kwargs)
        try:
            result = future.result(timeout=timeout)
            return result
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"Function timed out after {timeout} seconds.")
