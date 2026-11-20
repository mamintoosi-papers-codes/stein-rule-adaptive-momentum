@echo off
setlocal
cd /d "%~dp0"

where pdflatex >nul 2>nul
if errorlevel 1 (
    echo ERROR: pdflatex was not found on PATH.
    exit /b 1
)

where bibtex >nul 2>nul
if errorlevel 1 (
    where bibtexu >nul 2>nul
    if errorlevel 1 (
        echo ERROR: neither bibtex nor bibtexu was found on PATH.
        exit /b 1
    )
    set "BIBTEX_CMD=bibtexu"
) else (
    set "BIBTEX_CMD=bibtex"
)

echo [1/4] First LaTeX pass
pdflatex -interaction=nonstopmode -halt-on-error cas-article.tex
if errorlevel 1 exit /b 1

echo [2/4] %BIBTEX_CMD%
%BIBTEX_CMD% cas-article
if errorlevel 1 exit /b 1

echo [3/4] Second LaTeX pass
pdflatex -interaction=nonstopmode -halt-on-error cas-article.tex
if errorlevel 1 exit /b 1

echo [4/4] Final LaTeX pass
pdflatex -interaction=nonstopmode -halt-on-error cas-article.tex
if errorlevel 1 exit /b 1

echo Build completed: cas-article.pdf
endlocal
