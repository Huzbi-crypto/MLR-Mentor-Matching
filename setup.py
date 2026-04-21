import os
import platform
import subprocess
import sys


def run_command(command, shell=False):
    """Run a command and exit cleanly if it fails."""
    try:
        subprocess.check_call(command, shell=shell)
    except subprocess.CalledProcessError:
        print(f"Error executing command: {command}")
        sys.exit(1)


def main():
    print("Starting Mentor-Mentee Matching System Setup...")

    is_windows = platform.system() == "Windows"
    venv_dir = "venv"

    if is_windows:
        python_exe = os.path.join(venv_dir, "Scripts", "python.exe")
        pip_exe = os.path.join(venv_dir, "Scripts", "pip.exe")
        streamlit_exe = os.path.join(venv_dir, "Scripts", "streamlit.exe")
    else:
        python_exe = os.path.join(venv_dir, "bin", "python")
        pip_exe = os.path.join(venv_dir, "bin", "pip")
        streamlit_exe = os.path.join(venv_dir, "bin", "streamlit")

    if not os.path.exists(venv_dir):
        print(f"Creating virtual environment in '{venv_dir}'...")
        run_command([sys.executable, "-m", "venv", venv_dir])
    else:
        print("Virtual environment already exists.")

    print("Upgrading pip...")
    run_command([python_exe, "-m", "pip", "install", "--upgrade", "pip"])

    if os.path.exists("requirements.txt"):
        print("Installing dependencies from requirements.txt...")
        run_command([pip_exe, "install", "-r", "requirements.txt"])
    else:
        print("requirements.txt not found. Installing default dependencies...")
        run_command([pip_exe, "install", "pandas", "numpy", "scikit-learn", "openpyxl", "streamlit"])

    print("\nSetup complete.")
    print("Launching the web interface...")

    try:
        subprocess.check_call([streamlit_exe, "run", "app.py"])
    except KeyboardInterrupt:
        print("\nStopping the application...")
    except Exception as exc:
        print(f"\nAn error occurred while launching: {exc}")
        print("You can try running it manually with:")
        if is_windows:
            print(f".\\{venv_dir}\\Scripts\\activate && streamlit run app.py")
        else:
            print(f"source {venv_dir}/bin/activate && streamlit run app.py")


if __name__ == "__main__":
    main()
