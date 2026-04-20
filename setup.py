import os
import sys
import subprocess
import platform

def run_command(command, shell=False):
    """Runs a command and handles potential errors."""
    try:
        subprocess.check_call(command, shell=shell)
    except subprocess.CalledProcessError as e:
        print(f"Error executing command: {command}")
        sys.exit(1)

def main():
    print("🤝 Starting Mentor-Mentee Matching System Setup...")
    
    # 1. Determine OS and set venv paths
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

    # 2. Create Virtual Environment if it doesn't exist
    if not os.path.exists(venv_dir):
        print(f"Creating virtual environment in '{venv_dir}'...")
        run_command([sys.executable, "-m", "venv", venv_dir])
    else:
        print("Virtual environment already exists.")

    # 3. Upgrade pip
    print("Upgrading pip...")
    run_command([python_exe, "-m", "pip", "install", "--upgrade", "pip"])

    # 4. Install dependencies
    if os.path.exists("requirements.txt"):
        print("Installing dependencies from requirements.txt...")
        run_command([pip_exe, "install", "-r", "requirements.txt"])
    else:
        print("requirements.txt not found! Installing default dependencies...")
        run_command([pip_exe, "install", "pandas", "numpy", "scikit-learn", "openpyxl", "streamlit"])

    # 5. Launch the Web App
    print("\n✅ Setup complete!")
    print("🚀 Launching the Web Interface...")
    
    try:
        subprocess.check_call([streamlit_exe, "run", "app.py"])
    except KeyboardInterrupt:
        print("\nStopping the application...")
    except Exception as e:
        print(f"\nAn error occurred while launching: {e}")
        print("You can try running it manually with:")
        if is_windows:
            print(f".\\{venv_dir}\\Scripts\\activate && streamlit run app.py")
        else:
            print(f"source {venv_dir}/bin/activate && streamlit run app.py")

if __name__ == "__main__":
    main()
