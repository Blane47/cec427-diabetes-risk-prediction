@echo off
rem Opens Jupyter Notebook with this project folder as its home.
cd /d "%~dp0"
call "E:\Anaconda\Scripts\activate.bat" "E:\Anaconda"
jupyter notebook --notebook-dir="%~dp0."
