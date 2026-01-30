"""Code execution utilities for multi-language support.

Provides timeout-controlled execution for Python, R, and Bash code.
"""

import subprocess
import multiprocessing
import time
import sys
import io
import traceback
from typing import Callable, Any, List


def run_with_timeout(func: Callable, args: List[Any], timeout: int) -> str:
    """Run a function with a timeout.
    
    Args:
        func: The function to run
        args: Arguments to pass to the function
        timeout: Timeout in seconds
        
    Returns:
        The function result or timeout error message
    """
    def worker(func, args, result_queue):
        try:
            result = func(*args)
            result_queue.put(result)
        except Exception as e:
            result_queue.put(f"Error: {str(e)}\n{traceback.format_exc()}")

    result_queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=worker, args=(func, args, result_queue))
    process.start()
    process.join(timeout)

    if process.is_alive():
        process.terminate()
        process.join()
        return f"Execution timed out after {timeout} seconds"

    if not result_queue.empty():
        return result_queue.get()
    else:
        return "Process completed but returned no result"


def run_python_repl(code: str) -> str:
    """Execute Python code and return output.
    
    Args:
        code: Python code to execute
        
    Returns:
        Captured stdout/stderr output
    """
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    redirected_output = io.StringIO()
    redirected_error = io.StringIO()
    sys.stdout = redirected_output
    sys.stderr = redirected_error

    try:
        # Create a namespace for execution
        namespace = {}
        exec(code, namespace)
        output = redirected_output.getvalue()
        error = redirected_error.getvalue()
        result = output + error
        return result if result else "Code executed successfully (no output)"
    except Exception as e:
        error = redirected_error.getvalue()
        return f"Error: {str(e)}\n{error}\n{traceback.format_exc()}"
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


def run_r_code(code: str) -> str:
    """Execute R code using Rscript.
    
    Args:
        code: R code to execute
        
    Returns:
        Output from R execution
    """
    try:
        result = subprocess.run(
            ['Rscript', '-e', code],
            capture_output=True,
            text=True,
            timeout=300
        )
        output = result.stdout + result.stderr
        return output if output else "R code executed successfully (no output)"
    except subprocess.TimeoutExpired:
        return "R code execution timed out after 300 seconds"
    except FileNotFoundError:
        return "Error: Rscript not found. Please ensure R is installed and in PATH"
    except Exception as e:
        return f"Error executing R code: {str(e)}\n{traceback.format_exc()}"


def run_bash_script(script: str) -> str:
    """Execute Bash script or command.
    
    Args:
        script: Bash script or command to execute
        
    Returns:
        Output from Bash execution
    """
    try:
        # Use shell=True to support complex bash scripts with pipes, variables, etc.
        result = subprocess.run(
            script,
            shell=True,
            capture_output=True,
            text=True,
            timeout=300
        )
        output = result.stdout + result.stderr
        return output if output else "Bash script executed successfully (no output)"
    except subprocess.TimeoutExpired:
        return "Bash script execution timed out after 300 seconds"
    except Exception as e:
        return f"Error executing Bash script: {str(e)}\n{traceback.format_exc()}"
